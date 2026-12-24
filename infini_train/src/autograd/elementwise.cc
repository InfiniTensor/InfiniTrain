#include "infini_train/include/autograd/elementwise.h"

#include <algorithm>
#include <compare>
#include <cstddef>
#include <map>
#include <mutex>
#include <ostream>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/storage_impl.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::autograd {

namespace {
constexpr size_t kMaxCudaElementwiseNdim = 8;

std::shared_ptr<Tensor> PrepareElementwiseTensor(
    const std::shared_ptr<Tensor> &tensor, const char *op_name,
    const char *role) {
  if (!tensor || tensor->IsContiguous()) {
    return tensor;
  }
  const auto device = tensor->GetDevice().type();
  if (device != Device::DeviceType::kCPU &&
      device != Device::DeviceType::kCUDA) {
    return FeedbackManager::Instance().EnsureContiguous(
        tensor, op_name, role, FallbackReason::kBackendUnsupportedLayout,
        "Elementwise backend kernel requires contiguous tensor");
  }
  if (device == Device::DeviceType::kCUDA &&
      tensor->Dims().size() > kMaxCudaElementwiseNdim) {
    return FeedbackManager::Instance().EnsureContiguous(
        tensor, op_name, role, FallbackReason::kRankOrDimExceedsKernelLimit,
        "CUDA elementwise strided kernel supports at most 8 dims");
  }
  FeedbackManager::Instance().RecordNativeStride(
      op_name, device, *tensor, role,
      "Native strided elementwise kernel execution");
  return tensor;
}

struct GradSkipFlags {
  bool skip_a = false;
  bool skip_b = false;
};

// When neither input has requires_grad, a caller may still invoke Backward()
// directly (e.g., unit tests); only prune/skip when exactly one side drives
// autograd and the other does not.
GradSkipFlags ComputeGradSkipFlags(const std::vector<bool> &needs) {
  const bool need_a = needs.empty() || needs[0];
  const bool need_b = needs.size() < 2 || needs[1];
  return {.skip_a = !need_a && need_b, .skip_b = !need_b && need_a};
}

std::shared_ptr<Tensor> AliasContiguousShape(const std::shared_ptr<Tensor> &t,
                                             const std::vector<int64_t> &dims) {
  if (t->Dims() == dims) {
    return t;
  }
  return std::make_shared<Tensor>(t->Storage(), t->StorageOffset(), dims,
                                  TensorImpl::ComputeContiguousStrides(dims),
                                  t->Dtype());
}

struct CoalescedBroadcastShapes {
  bool coalesced = false;
  std::vector<int64_t> a_dims;
  std::vector<int64_t> b_dims;
};

// Collapses adjacent non-broadcast and adjacent broadcast dimensions for
// contiguous one-way broadcast operands (b -> a). Reduces CalcOffset integer
// division rank in broadcast kernels (e.g., 4D->2D, 3D->2D) with zero copies.
CoalescedBroadcastShapes TryCoalesceOneWayBroadcast(
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  CoalescedBroadcastShapes res;
  if (a_dims.empty() || b_dims.empty() || b_dims.size() > a_dims.size()) {
    return res;
  }
  const size_t ndim = a_dims.size();
  std::vector<int64_t> b_pad(ndim, 1);
  std::copy_backward(b_dims.begin(), b_dims.end(), b_pad.end());

  std::vector<int64_t> ca;
  std::vector<int64_t> cb;
  ca.reserve(ndim);
  cb.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    const int64_t da = a_dims[i];
    const int64_t db = b_pad[i];
    if (da <= 0 || db <= 0 || (db != 1 && db != da)) {
      return res;
    }
    if (da == 1) {
      continue;
    }
    const bool is_bcast = (db == 1);
    if (!ca.empty() && ((cb.back() == 1) == is_bcast)) {
      ca.back() *= da;
      cb.back() *= db;
    } else {
      ca.push_back(da);
      cb.push_back(db);
    }
  }
  if (ca.empty()) {
    ca.push_back(1);
    cb.push_back(1);
  }
  if (ca.size() < ndim || cb.size() < b_dims.size()) {
    res.coalesced = true;
    res.a_dims = std::move(ca);
    res.b_dims = std::move(cb);
  }
  return res;
}

std::shared_ptr<Tensor> GetCachedOnesVector(int64_t len, DataType dtype,
                                            Device device) {
  struct Key {
    int64_t len;
    int dtype;
    int dev_type;
    int dev_idx;
    bool operator<(const Key &o) const {
      return std::tie(len, dtype, dev_type, dev_idx) <
             std::tie(o.len, o.dtype, o.dev_type, o.dev_idx);
    }
  };
  // Heap-allocated cache avoids static destruction order races with backend
  // runtime teardown.
  static auto *mu = new std::mutex();
  static auto *cache = new std::map<Key, std::shared_ptr<Tensor>>();
  const Key key{len, static_cast<int>(dtype), static_cast<int>(device.type()),
                device.index()};
  std::lock_guard<std::mutex> lock(*mu);
  auto it = cache->find(key);
  if (it != cache->end()) {
    return it->second;
  }
  auto ones =
      std::make_shared<Tensor>(std::vector<int64_t>{len, 1}, dtype, device);
  ones->Fill(1.0);
  cache->emplace(key, ones);
  return ones;
}

DataType PromoteFloatDtype(DataType a, DataType b) {
  if (a == b) {
    return a;
  }
  if (a == DataType::kFLOAT64 || b == DataType::kFLOAT64) {
    return DataType::kFLOAT64;
  }
  if (a == DataType::kFLOAT32 || b == DataType::kFLOAT32) {
    return DataType::kFLOAT32;
  }
  return a;
}

template <typename InvokeFn>
std::shared_ptr<Tensor> DispatchCompactPermUnary(
    const char *op_name, const std::shared_ptr<Tensor> &input,
    InvokeFn &&invoke_fn) {
  const auto device = input->GetDevice().type();
  if (device == Device::DeviceType::kPrivateUse1 && !input->IsContiguous() &&
      input->Impl()->IsCompactPermutation()) {
    const int64_t numel = static_cast<int64_t>(input->NumElements());
    auto flat_in = std::make_shared<Tensor>(
        input->Storage(), input->StorageOffset(), std::vector<int64_t>{numel},
        std::vector<int64_t>{1}, input->Dtype());
    FeedbackManager::Instance().RecordNativeStride(
        op_name, device, *input, "input",
        "Layout-preserving compact-permutation unary execution");
    auto flat_out = invoke_fn(flat_in);
    return std::make_shared<Tensor>(flat_out->Storage(),
                                    flat_out->StorageOffset(), input->Dims(),
                                    input->Strides(), flat_out->Dtype());
  }
  return invoke_fn(PrepareElementwiseTensor(input, op_name, "input"));
}

std::shared_ptr<Tensor> DispatchCoalescedBinaryForward(
    const char *op_name, const std::shared_ptr<Tensor> &a,
    const std::shared_ptr<Tensor> &b) {
  const auto device = a->GetDevice().type();
  // Layout-preserving compact-permutation fast path for layout-matched binary
  // ops on PrivateUse1 (e.g., two transposed [B, H, T, D] views): operates
  // directly on the compact 1D storage spans with zero copies and preserves
  // (dims, strides).
  if (device == Device::DeviceType::kPrivateUse1 &&
      (!a->IsContiguous() || !b->IsContiguous()) && a->Dims() == b->Dims() &&
      a->Strides() == b->Strides() && a->Impl()->IsCompactPermutation()) {
    const int64_t numel = static_cast<int64_t>(a->NumElements());
    auto flat_a = std::make_shared<Tensor>(a->Storage(), a->StorageOffset(),
                                           std::vector<int64_t>{numel},
                                           std::vector<int64_t>{1}, a->Dtype());
    auto flat_b = std::make_shared<Tensor>(b->Storage(), b->StorageOffset(),
                                           std::vector<int64_t>{numel},
                                           std::vector<int64_t>{1}, b->Dtype());
    FeedbackManager::Instance().RecordNativeStride(
        op_name, device, *a, "a",
        "Layout-preserving compact-permutation layout-matched binary");
    auto flat_out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, op_name}, flat_a, flat_b);
    return std::make_shared<Tensor>(flat_out->Storage(),
                                    flat_out->StorageOffset(), a->Dims(),
                                    a->Strides(), flat_out->Dtype());
  }

  auto pa = PrepareElementwiseTensor(a, op_name, "a");
  auto pb = PrepareElementwiseTensor(b, op_name, "b");
  if (device == Device::DeviceType::kPrivateUse1 && pa->IsContiguous() &&
      pb->IsContiguous() && pa->NumElements() >= pb->NumElements()) {
    const auto coal = TryCoalesceOneWayBroadcast(pa->Dims(), pb->Dims());
    if (coal.coalesced) {
      auto out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, op_name}, AliasContiguousShape(pa, coal.a_dims),
          AliasContiguousShape(pb, coal.b_dims));
      return AliasContiguousShape(out, pa->Dims());
    }
  }
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>({device, op_name},
                                                              pa, pb);
}

std::shared_ptr<Tensor> GetCachedPromotedConstTensor(
    const std::shared_ptr<Tensor> &src, DataType target_dtype) {
  if (src->Dtype() == target_dtype) {
    return src;
  }
  // Cache promoted copies only for immutable non-differentiable constant
  // tensors (e.g., RoPE trig tables) of bounded size to avoid repeated
  // BF16->FP32 casts during backward.
  if (src->requires_grad() || src->grad_fn() != nullptr ||
      !src->IsContiguous() || src->NumElements() > (16LL << 20)) {
    return src;
  }
  struct Key {
    uint64_t storage_id;
    int64_t storage_offset;
    int64_t numel;
    int src_dtype;
    int dst_dtype;
    int dev_type;
    int dev_idx;
    bool operator<(const Key &o) const {
      return std::tie(storage_id, storage_offset, numel, src_dtype, dst_dtype,
                      dev_type, dev_idx) <
             std::tie(o.storage_id, o.storage_offset, o.numel, o.src_dtype,
                      o.dst_dtype, o.dev_type, o.dev_idx);
    }
  };
  static auto *mu = new std::mutex();
  static auto *cache = new std::map<Key, std::shared_ptr<Tensor>>();
  const Device dev = src->GetDevice();
  const Key key{src->Storage()->UniqueId(),
                src->StorageOffset(),
                static_cast<int64_t>(src->NumElements()),
                static_cast<int>(src->Dtype()),
                static_cast<int>(target_dtype),
                static_cast<int>(dev.type()),
                dev.index()};
  {
    std::lock_guard<std::mutex> lock(*mu);
    auto it = cache->find(key);
    if (it != cache->end()) {
      return AliasContiguousShape(it->second, src->Dims());
    }
  }
  auto promoted = std::make_shared<Tensor>(src->To(target_dtype));
  std::lock_guard<std::mutex> lock(*mu);
  if (cache->size() >= 32) {
    cache->clear();
  }
  cache->emplace(key, promoted);
  return promoted;
}

std::shared_ptr<Tensor> ComputeSingleInputMulGrad(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &other,
    const std::vector<int64_t> &target_dims, DataType target_dtype) {
  const auto device = grad_output->GetDevice().type();
  std::shared_ptr<Tensor> other_aligned = other;
  if (other->Dtype() != grad_output->Dtype()) {
    if (device == Device::DeviceType::kCPU) {
      other_aligned = std::make_shared<Tensor>(other->To(grad_output->Dtype()));
    } else if (device == Device::DeviceType::kPrivateUse1 &&
               kDataTypeToSize.at(grad_output->Dtype()) >
                   kDataTypeToSize.at(other->Dtype())) {
      other_aligned = GetCachedPromotedConstTensor(other, grad_output->Dtype());
    }
  }
  auto grad =
      DispatchCoalescedBinaryForward("MulForward", grad_output, other_aligned);
  if (grad->Dims() != target_dims) {
    const int64_t out_rank = static_cast<int64_t>(grad->Dims().size());
    const int64_t target_rank = static_cast<int64_t>(target_dims.size());
    const int64_t lead_dims = out_rank - target_rank;
    CHECK_GE(lead_dims, 0);
    for (int64_t i = 0; i < lead_dims; ++i) {
      grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device, "SumForward"}, grad, static_cast<int64_t>(0), false);
    }
    for (int64_t i = 0; i < target_rank; ++i) {
      if (target_dims[i] == 1 && grad->Dims()[i] > 1) {
        grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "SumForward"}, grad, i, true);
      }
    }
  }
  // Preserve higher-precision FP32 gradients (avoid narrowing FP32->BF16 casts
  // and precision loss in mixed-precision autograd backward); only promote if
  // target_dtype is strictly wider.
  if (grad->Dtype() != target_dtype &&
      kDataTypeToSize.at(target_dtype) > kDataTypeToSize.at(grad->Dtype())) {
    grad = std::make_shared<Tensor>(grad->To(target_dtype));
  }
  return grad;
}
}  // namespace
std::vector<std::shared_ptr<Tensor>> Neg::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {DispatchCompactPermUnary(
      "NegForward", input, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "NegForward"}, t);
      })};
}

std::vector<std::shared_ptr<Tensor>> Neg::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto device = grad_output->GetDevice().type();
  return {DispatchCompactPermUnary(
      "NegBackward", grad_output, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "NegBackward"}, t);
      })};
}

std::vector<std::shared_ptr<Tensor>> Reciprocal::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {DispatchCompactPermUnary(
      "ReciprocalForward", input, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "ReciprocalForward"}, t);
      })};
}

void Reciprocal::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Reciprocal::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReciprocalBackward"},
      PrepareElementwiseTensor(grad_output, "ReciprocalBackward",
                               "grad_output"),
      PrepareElementwiseTensor(input, "ReciprocalBackward", "input"))};
}

std::vector<std::shared_ptr<Tensor>> Sin::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {DispatchCompactPermUnary(
      "SinForward", input, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "SinForward"}, t);
      })};
}

void Sin::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Sin::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SinBackward"},
      PrepareElementwiseTensor(grad_output, "SinBackward", "grad_output"),
      PrepareElementwiseTensor(input, "SinBackward", "input"))};
}

std::vector<std::shared_ptr<Tensor>> Cos::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {DispatchCompactPermUnary(
      "CosForward", input, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "CosForward"}, t);
      })};
}

void Cos::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Cos::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CosBackward"},
      PrepareElementwiseTensor(grad_output, "CosBackward", "grad_output"),
      PrepareElementwiseTensor(input, "CosBackward", "input"))};
}

std::vector<std::shared_ptr<Tensor>> Tanh::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {DispatchCompactPermUnary(
      "TanhForward", input, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "TanhForward"}, t);
      })};
}

void Tanh::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Tanh::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TanhBackward"},
      PrepareElementwiseTensor(grad_output, "TanhBackward", "grad_output"),
      PrepareElementwiseTensor(output, "TanhBackward", "output"))};
}

std::vector<std::shared_ptr<Tensor>> Pow::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "PowForward"},
      PrepareElementwiseTensor(input, "PowForward", "input"), exponent_,
      scalar_is_base_)};
}

void Pow::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Pow::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "PowBackward"},
      PrepareElementwiseTensor(grad_output, "PowBackward", "grad_output"),
      PrepareElementwiseTensor(input, "PowBackward", "input"), exponent_,
      scalar_is_base_)};
}

std::vector<std::shared_ptr<Tensor>> Rsqrt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RsqrtForward"},
      PrepareElementwiseTensor(input, "RsqrtForward", "input"))};
}

void Rsqrt::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Rsqrt::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RsqrtBackward"},
      PrepareElementwiseTensor(grad_output, "RsqrtBackward", "grad_output"),
      PrepareElementwiseTensor(input, "RsqrtBackward", "input"))};
}

std::vector<std::shared_ptr<Tensor>> Exp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ExpForward"},
      PrepareElementwiseTensor(input, "ExpForward", "input"))};
}

void Exp::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Exp::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ExpBackward"},
      PrepareElementwiseTensor(grad_output, "ExpBackward", "grad_output"),
      PrepareElementwiseTensor(output, "ExpBackward", "output"))};
}

std::vector<std::shared_ptr<Tensor>> Log::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LogForward"},
      PrepareElementwiseTensor(input, "LogForward", "input"))};
}

void Log::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Log::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LogBackward"},
      PrepareElementwiseTensor(grad_output, "LogBackward", "grad_output"),
      PrepareElementwiseTensor(input, "LogBackward", "input"))};
}

std::vector<std::shared_ptr<Tensor>> Equals::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &other = input_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EqualsForward"},
      PrepareElementwiseTensor(input, "EqualsForward", "input"),
      PrepareElementwiseTensor(other, "EqualsForward", "other"))};
}

std::vector<std::shared_ptr<Tensor>> Equals::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Equals::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> EqualsScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EqualsScalarForward"},
      PrepareElementwiseTensor(input, "EqualsScalarForward", "input"),
      scalar_)};
}

std::vector<std::shared_ptr<Tensor>> EqualsScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "EqualsScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Lt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LtForward"}, PrepareElementwiseTensor(a, "LtForward", "a"),
      PrepareElementwiseTensor(b, "LtForward", "b"))};
}

std::vector<std::shared_ptr<Tensor>> Lt::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Lt::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> LtScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LtScalarForward"},
      PrepareElementwiseTensor(input, "LtScalarForward", "input"), scalar_)};
}

std::vector<std::shared_ptr<Tensor>> LtScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "LtScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Le::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LeForward"}, PrepareElementwiseTensor(a, "LeForward", "a"),
      PrepareElementwiseTensor(b, "LeForward", "b"))};
}

std::vector<std::shared_ptr<Tensor>> Le::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Le::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> LeScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LeScalarForward"},
      PrepareElementwiseTensor(input, "LeScalarForward", "input"), scalar_)};
}

std::vector<std::shared_ptr<Tensor>> LeScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "LeScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Gt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "GtForward"}, PrepareElementwiseTensor(a, "GtForward", "a"),
      PrepareElementwiseTensor(b, "GtForward", "b"))};
}

std::vector<std::shared_ptr<Tensor>> Gt::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Gt::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> GtScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "GtScalarForward"},
      PrepareElementwiseTensor(input, "GtScalarForward", "input"), scalar_)};
}

std::vector<std::shared_ptr<Tensor>> GtScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "GtScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Ge::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "GeForward"}, PrepareElementwiseTensor(a, "GeForward", "a"),
      PrepareElementwiseTensor(b, "GeForward", "b"))};
}

std::vector<std::shared_ptr<Tensor>> Ge::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Ge::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> GeScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "GeScalarForward"},
      PrepareElementwiseTensor(input, "GeScalarForward", "input"), scalar_)};
}

std::vector<std::shared_ptr<Tensor>> GeScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "GeScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Or::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "OrForward"}, PrepareElementwiseTensor(a, "OrForward", "a"),
      PrepareElementwiseTensor(b, "OrForward", "b"))};
}

std::vector<std::shared_ptr<Tensor>> Or::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Or::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> And::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AndForward"}, PrepareElementwiseTensor(a, "AndForward", "a"),
      PrepareElementwiseTensor(b, "AndForward", "b"))};
}

std::vector<std::shared_ptr<Tensor>> And::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "And::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Add::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  return {DispatchCoalescedBinaryForward("AddForward", input_tensors[0],
                                         input_tensors[1])};
}

void Add::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  a_dims_ = input_tensors[0]->Dims();
  b_dims_ = input_tensors[1]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Add::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  const auto [skip_a, skip_b] = ComputeGradSkipFlags(ctx_.needs_input_grad());
  if (skip_b && grad_output->Dims() == a_dims_) {
    return {grad_output, nullptr};
  }
  if (skip_a && grad_output->Dims() == b_dims_) {
    return {nullptr, grad_output};
  }

  auto device = grad_output->GetDevice().type();
  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "AddBackward"},
              PrepareElementwiseTensor(grad_output, "AddBackward",
                                       "grad_output"),
              a_dims_, b_dims_);
  return {skip_a ? nullptr : grad_a, skip_b ? nullptr : grad_b};
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {DispatchCompactPermUnary(
      "AddScalarForward", input, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "AddScalarForward"}, t, scalar_);
      })};
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto device = grad_output->GetDevice().type();
  return {DispatchCompactPermUnary(
      "AddScalarBackward", grad_output, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "AddScalarBackward"}, t);
      })};
}

std::vector<std::shared_ptr<Tensor>> Sub::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  return {DispatchCoalescedBinaryForward("SubForward", input_tensors[0],
                                         input_tensors[1])};
}

void Sub::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  a_dims_ = input_tensors[0]->Dims();
  b_dims_ = input_tensors[1]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Sub::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  const auto [skip_a, skip_b] = ComputeGradSkipFlags(ctx_.needs_input_grad());
  if (skip_b && grad_output->Dims() == a_dims_) {
    return {grad_output, nullptr};
  }
  auto device = grad_output->GetDevice().type();
  if (skip_a && grad_output->Dims() == b_dims_) {
    auto neg_grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "NegForward"},
        PrepareElementwiseTensor(grad_output, "NegForward", "input"));
    return {nullptr, neg_grad};
  }

  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "SubBackward"},
              PrepareElementwiseTensor(grad_output, "SubBackward",
                                       "grad_output"),
              a_dims_, b_dims_);
  return {skip_a ? nullptr : grad_a, skip_b ? nullptr : grad_b};
}

std::vector<std::shared_ptr<Tensor>> Mul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  return {DispatchCoalescedBinaryForward("MulForward", input_tensors[0],
                                         input_tensors[1])};
}

void Mul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];
  const auto [prune_a, prune_b] = ComputeGradSkipFlags(ctx_.needs_input_grad());
  ctx_.SaveForBackward({prune_b ? nullptr : a, prune_a ? nullptr : b});
  a_dims_ = a->Dims();
  b_dims_ = b->Dims();
  a_dtype_ = a->Dtype();
  b_dtype_ = b->Dtype();
}

std::vector<std::shared_ptr<Tensor>> Mul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &a = saved_tensors[0];
  const auto &b = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  const auto [skip_a, skip_b] = ComputeGradSkipFlags(ctx_.needs_input_grad());
  if (skip_b) {
    return {ComputeSingleInputMulGrad(grad_output, b, a_dims_, a_dtype_),
            nullptr};
  }
  if (skip_a) {
    return {nullptr,
            ComputeSingleInputMulGrad(grad_output, a, b_dims_, b_dtype_)};
  }

  auto device = grad_output->GetDevice().type();
  auto prep_g =
      PrepareElementwiseTensor(grad_output, "MulBackward", "grad_output");
  auto prep_a = PrepareElementwiseTensor(a, "MulBackward", "a");
  auto prep_b = PrepareElementwiseTensor(b, "MulBackward", "b");

  if (device == Device::DeviceType::kPrivateUse1 && prep_g->IsContiguous() &&
      prep_a->IsContiguous() && prep_b->IsContiguous() &&
      prep_g->Dims() == a_dims_ &&
      prep_a->NumElements() >= prep_b->NumElements()) {
    const auto coal = TryCoalesceOneWayBroadcast(a_dims_, b_dims_);
    const auto &eff_a_dims = coal.coalesced ? coal.a_dims : a_dims_;
    const auto &eff_b_dims = coal.coalesced ? coal.b_dims : b_dims_;

    // Fast path for trailing-broadcast MulBackward ([M, N] * [M, 1], e.g.
    // RMSNorm x * rsqrt): avoids MACA's high-contention global atomicAdd
    // (varies_last == false) by computing grad_a = g * b and grad_b = (g * a) @
    // ones via BLAS GEMM. Leading-broadcast ([M, N] * [1, N], N <= 4096) stays
    // on MACA's fused shared-memory TwoPassHist kernel (~7 ms faster on C550).
    if (eff_a_dims.size() == 2 && eff_b_dims.size() == 2 &&
        eff_b_dims[0] == eff_a_dims[0] && eff_b_dims[1] == 1 &&
        eff_a_dims[1] >= 64 &&
        Dispatcher::Instance().HasKernel({device, "Gemm"})) {
      const DataType compute_dtype =
          PromoteFloatDtype(prep_a->Dtype(), prep_b->Dtype());
      if (compute_dtype == DataType::kFLOAT32 ||
          compute_dtype == DataType::kBFLOAT16) {
        auto promote = [&](const std::shared_ptr<Tensor> &t) {
          return t->Dtype() == compute_dtype
                     ? t
                     : std::make_shared<Tensor>(t->To(compute_dtype));
        };
        auto g_2d = AliasContiguousShape(promote(prep_g), eff_a_dims);
        auto a_2d = AliasContiguousShape(promote(prep_a), eff_a_dims);
        auto b_2d = AliasContiguousShape(promote(prep_b), eff_b_dims);
        auto grad_a_2d = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "MulForward"}, g_2d, b_2d);
        auto prod_2d = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "MulForward"}, g_2d, a_2d);
        const int64_t M = eff_a_dims[0];
        const int64_t N = eff_a_dims[1];
        const Device dev = grad_output->GetDevice();
        auto ones_n = GetCachedOnesVector(N, compute_dtype, dev);
        auto grad_b = std::make_shared<Tensor>(b_dims_, compute_dtype, dev);
        Dispatcher::Instance().Call<void>(
            {device, "Gemm"}, dev,
            kernels::GemmParams{
                .trans_a = kernels::GemmTranspose::kNoTranspose,
                .trans_b = kernels::GemmTranspose::kNoTranspose,
                .m = 1,
                .n = static_cast<int>(M),
                .k = static_cast<int>(N),
                .A = ones_n->DataPtr(),
                .lda = 1,
                .B = prod_2d->DataPtr(),
                .ldb = static_cast<int>(N),
                .C = grad_b->DataPtr(),
                .ldc = 1,
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = 1,
                .input_dtype = compute_dtype,
                .output_dtype = compute_dtype,
            });
        return {AliasContiguousShape(grad_a_2d, a_dims_), grad_b};
      }
    }

    if (coal.coalesced) {
      auto [grad_a, grad_b] =
          Dispatcher::Instance()
              .Call<
                  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                  {device, "MulBackward"},
                  AliasContiguousShape(prep_g, coal.a_dims),
                  AliasContiguousShape(prep_a, coal.a_dims),
                  AliasContiguousShape(prep_b, coal.b_dims));
      return {AliasContiguousShape(grad_a, a_dims_),
              AliasContiguousShape(grad_b, b_dims_)};
    }
  }

  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "MulBackward"}, prep_g, prep_a, prep_b);
  return {grad_a, grad_b};
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {DispatchCompactPermUnary(
      "MulScalarForward", input, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "MulScalarForward"}, t, scalar_);
      })};
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto device = grad_output->GetDevice().type();
  return {DispatchCompactPermUnary(
      "MulScalarBackward", grad_output, [&](const std::shared_ptr<Tensor> &t) {
        return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device, "MulScalarBackward"}, t, scalar_);
      })};
}

std::vector<std::shared_ptr<Tensor>> Div::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "DivForward"}, PrepareElementwiseTensor(a, "DivForward", "a"),
      PrepareElementwiseTensor(b, "DivForward", "b"))};
}

void Div::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];
  ctx_.SaveForBackward({a, b});
}

std::vector<std::shared_ptr<Tensor>> Div::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &a = saved_tensors[0];
  const auto &b = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "DivBackward"},
              PrepareElementwiseTensor(grad_output, "DivBackward",
                                       "grad_output"),
              PrepareElementwiseTensor(a, "DivBackward", "a"),
              PrepareElementwiseTensor(b, "DivBackward", "b"));
  return {grad_a, grad_b};
}
}  // namespace infini_train::autograd
