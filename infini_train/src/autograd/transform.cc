#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <compare>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::autograd {
namespace {
std::shared_ptr<Tensor> ReduceExpandedAxisSum(
    const std::shared_ptr<Tensor> &grad, int64_t dim, bool keep_dim) {
  const auto &dims = grad->Dims();
  const int64_t r = dims[dim];
  const Device dev = grad->GetDevice();
  const DataType dtype = grad->Dtype();
  if (dev.type() != Device::DeviceType::kPrivateUse1 || r <= 1 ||
      (dtype != DataType::kFLOAT32 && dtype != DataType::kBFLOAT16) ||
      !Dispatcher::Instance().HasKernel({dev.type(), "Gemm"})) {
    return grad->Sum(dim, keep_dim);
  }

  int64_t outer = 1;
  for (int64_t i = 0; i < dim; ++i) {
    outer *= dims[i];
  }
  int64_t inner = 1;
  for (size_t i = static_cast<size_t>(dim) + 1; i < dims.size(); ++i) {
    inner *= dims[i];
  }
  if (outer == 0 || inner < 64 || r > 64) {
    return grad->Sum(dim, keep_dim);
  }

  auto contig = grad->IsContiguous() ? grad : grad->Contiguous();
  auto get_cached_ones = [](int64_t len, DataType dt, Device d) {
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
    static auto *mu = new std::mutex();
    static auto *cache = new std::map<Key, std::shared_ptr<Tensor>>();
    const Key key{len, static_cast<int>(dt), static_cast<int>(d.type()),
                  static_cast<int>(d.index())};
    std::lock_guard<std::mutex> lock(*mu);
    auto it = cache->find(key);
    if (it != cache->end()) {
      return it->second;
    }
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{1, len}, dt, d);
    t->Fill(1.0);
    cache->emplace(key, t);
    return t;
  };
  auto ones = get_cached_ones(r, dtype, dev);

  std::vector<int64_t> out_dims = dims;
  if (keep_dim) {
    out_dims[dim] = 1;
  } else {
    out_dims.erase(out_dims.begin() + dim);
  }
  auto out = std::make_shared<Tensor>(out_dims, dtype, dev);
  Dispatcher::Instance().Call<void>(
      {dev.type(), "Gemm"}, dev,
      kernels::GemmParams{
          .trans_a = kernels::GemmTranspose::kNoTranspose,
          .trans_b = kernels::GemmTranspose::kNoTranspose,
          .m = static_cast<int>(inner),
          .n = 1,
          .k = static_cast<int>(r),
          .A = contig->DataPtr(),
          .lda = static_cast<int>(inner),
          .B = ones->DataPtr(),
          .ldb = static_cast<int>(r),
          .C = out->DataPtr(),
          .ldc = static_cast<int>(inner),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = static_cast<int>(outer),
          .stride_a = outer > 1 ? r * inner : 0,
          .stride_b = 0,
          .stride_c = outer > 1 ? inner : 0,
          .input_dtype = dtype,
          .output_dtype = dtype,
      });
  return out;
}

std::shared_ptr<GradDestinationHint> PropagateDestHintTranspose(
    const std::shared_ptr<Tensor> &input, int64_t d0, int64_t d1) {
  const auto &hint = input->grad_dest_hint();
  if (!hint || !hint->shared_dest || !hint->shared_dest->valid) {
    return nullptr;
  }
  auto next = std::make_shared<GradDestinationHint>(*hint);
  if (d0 >= 0 && d1 >= 0 && static_cast<size_t>(d0) < next->dims.size() &&
      static_cast<size_t>(d1) < next->dims.size()) {
    std::swap(next->dims[d0], next->dims[d1]);
    std::swap(next->strides[d0], next->strides[d1]);
    return next;
  }
  return nullptr;
}

std::shared_ptr<GradDestinationHint> PropagateDestHintPermute(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &norm_dims) {
  const auto &hint = input->grad_dest_hint();
  if (!hint || !hint->shared_dest || !hint->shared_dest->valid ||
      norm_dims.size() != hint->dims.size()) {
    return nullptr;
  }
  auto next = std::make_shared<GradDestinationHint>();
  next->shared_dest = hint->shared_dest;
  next->chunk_idx = hint->chunk_idx;
  next->storage_offset = hint->storage_offset;
  next->dims.resize(norm_dims.size());
  next->strides.resize(norm_dims.size());
  for (size_t i = 0; i < norm_dims.size(); ++i) {
    next->dims[i] = hint->dims[norm_dims[i]];
    next->strides[i] = hint->strides[norm_dims[i]];
  }
  return next;
}

std::shared_ptr<GradDestinationHint> PropagateDestHintView(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &new_dims) {
  const auto &hint = input->grad_dest_hint();
  if (!hint || !hint->shared_dest || !hint->shared_dest->valid) {
    return nullptr;
  }
  auto new_strides =
      TensorImpl::ComputeViewStrides(hint->dims, hint->strides, new_dims);
  if (!new_strides.has_value()) {
    return nullptr;
  }
  auto next = std::make_shared<GradDestinationHint>();
  next->shared_dest = hint->shared_dest;
  next->chunk_idx = hint->chunk_idx;
  next->storage_offset = hint->storage_offset;
  next->dims = new_dims;
  next->strides = std::move(*new_strides);
  return next;
}

bool MatchesExpectedDestinationSlice(
    const std::shared_ptr<Tensor> &chunk_grad,
    const std::shared_ptr<SharedGradDestination> &dest,
    int64_t expected_offset) {
  if (!chunk_grad || !dest || !dest->buffer) {
    return false;
  }
  if (!chunk_grad->IsSameStorage(*dest->buffer) ||
      chunk_grad->StorageOffset() != expected_offset ||
      chunk_grad->Dtype() != dest->buffer->Dtype() ||
      chunk_grad->Dims().size() != dest->full_strides.size()) {
    return false;
  }
  const auto &dims = chunk_grad->Dims();
  const auto &strides = chunk_grad->Strides();
  for (size_t d = 0; d < dims.size(); ++d) {
    if (dims[d] > 1 && strides[d] != dest->full_strides[d]) {
      return false;
    }
  }
  return true;
}
}  // namespace
std::vector<std::shared_ptr<Tensor>> Tril::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  auto prep_input = FeedbackManager::Instance().EnsureContiguous(
      input, "TrilForward", "input", FallbackReason::kKernelNotStrideAware,
      "Tril kernel requires contiguous input");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilForward"}, prep_input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Tril::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto prep_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "TrilBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "Tril backward requires contiguous grad_output");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilBackward"}, prep_grad, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  auto prep_input = FeedbackManager::Instance().EnsureContiguous(
      input, "TriuForward", "input", FallbackReason::kKernelNotStrideAware,
      "Triu kernel requires contiguous input");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuForward"}, prep_input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto prep_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "TriuBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "Triu backward requires contiguous grad_output");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuBackward"}, prep_grad, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();

  if (FeedbackManager::Instance().ShouldForceLegacy("Transpose")) {
    used_legacy_ = true;
    auto input_contig = FeedbackManager::Instance().EnsureContiguous(
        input, "TransposeForward", "input",
        FallbackReason::kForcedLegacyFallback, "Forced legacy Transpose");
    FeedbackManager::Instance().Record(FeedbackEvent{
        .op_name = "TransposeForward",
        .device_type = device,
        .status = StrideSupportStatus::kLegacyKernelFallback,
        .reason = FallbackReason::kForcedLegacyFallback,
        .tensor_role = "input",
        .dims = input->Dims(),
        .strides = input->Strides(),
        .storage_offset = input->StorageOffset(),
        .is_contiguous = input->IsContiguous(),
        .detail = "Forced legacy TransposeForward kernel",
    });
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "TransposeForward"}, input_contig, dim0_, dim1_)};
  }

  used_legacy_ = false;
  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  int64_t d0 = dim0_ < 0 ? dim0_ + ndim : dim0_;
  int64_t d1 = dim1_ < 0 ? dim1_ + ndim : dim1_;
  CHECK_GE(d0, 0);
  CHECK_LT(d0, ndim);
  CHECK_GE(d1, 0);
  CHECK_LT(d1, ndim);

  std::vector<int64_t> new_sizes = input->Dims();
  std::vector<int64_t> new_strides = input->Strides();
  std::swap(new_sizes[d0], new_sizes[d1]);
  std::swap(new_strides[d0], new_strides[d1]);

  auto output = std::make_shared<Tensor>(
      input->Storage(), input->StorageOffset(), std::move(new_sizes),
      std::move(new_strides), input->Dtype());
  if (auto next_hint = PropagateDestHintTranspose(input, d0, d1)) {
    output->set_grad_dest_hint(std::move(next_hint));
  }
  FeedbackManager::Instance().RecordZeroCopyView("Transpose", device, *output);
  return {output};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto device = grad_output->GetDevice().type();

  if (used_legacy_) {
    auto grad_contig = FeedbackManager::Instance().EnsureContiguous(
        grad_output, "TransposeBackward", "grad_output",
        FallbackReason::kForcedLegacyFallback,
        "Forced legacy TransposeBackward");
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "TransposeBackward"}, grad_contig, dim0_, dim1_)};
  }

  return {grad_output->Transpose(dim0_, dim1_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  auto prep_input = FeedbackManager::Instance().EnsureContiguous(
      input, "MaskForward", "input", FallbackReason::kKernelNotStrideAware,
      "Mask kernel requires contiguous input");
  auto prep_mask = FeedbackManager::Instance().EnsureContiguous(
      mask_, "MaskForward", "mask", FallbackReason::kKernelNotStrideAware,
      "Mask kernel requires contiguous mask");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, prep_input, prep_mask, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto prep_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "MaskBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "Mask backward requires contiguous grad_output");
  auto prep_mask = FeedbackManager::Instance().EnsureContiguous(
      mask_, "MaskBackward", "mask", FallbackReason::kKernelNotStrideAware,
      "Mask backward requires contiguous mask");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, prep_grad, prep_mask)};
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  auto prep_input = FeedbackManager::Instance().EnsureContiguous(
      input, "RepeatInterleaveForward", "input",
      FallbackReason::kKernelNotStrideAware,
      "RepeatInterleave kernel requires contiguous input");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveForward"}, prep_input, repeat_, dim_)};
}

void RepeatInterleave::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto prep_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "RepeatInterleaveBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "RepeatInterleave backward requires contiguous grad_output");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, prep_grad, input_dims_, dim_)};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &input_dims = input->Dims();
  const int64_t ndim = static_cast<int64_t>(input_dims.size());
  const int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, ndim);

  auto device = input->GetDevice().type();
  if (!use_sizes_list_ &&
      FeedbackManager::Instance().ShouldForceLegacy("Split")) {
    used_legacy_ = true;
    auto input_contig = FeedbackManager::Instance().EnsureContiguous(
        input, "SplitForward", "input", FallbackReason::kForcedLegacyFallback,
        "Forced legacy Split");
    FeedbackManager::Instance().Record(FeedbackEvent{
        .op_name = "SplitForward",
        .device_type = device,
        .status = StrideSupportStatus::kLegacyKernelFallback,
        .reason = FallbackReason::kForcedLegacyFallback,
        .tensor_role = "input",
        .dims = input->Dims(),
        .strides = input->Strides(),
        .storage_offset = input->StorageOffset(),
        .is_contiguous = input->IsContiguous(),
        .detail = "Forced legacy SplitForward kernel",
    });
    return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
        {device, "SplitForward"}, input_contig, split_size_,
        static_cast<int>(actual_dim));
  }

  used_legacy_ = false;
  chunk_sizes_.clear();
  const int64_t dim_size = input_dims[actual_dim];
  if (use_sizes_list_) {
    int64_t total = 0;
    for (int64_t sz : split_sizes_) {
      CHECK_GE(sz, 0) << "Split size must be non-negative.";
      total += sz;
      chunk_sizes_.push_back(sz);
    }
    CHECK_EQ(total, dim_size)
        << "Split sizes sum (" << total << ") must equal dimension size ("
        << dim_size << ").";
  } else {
    CHECK_GT(split_size_, 0) << "split_size must be > 0.";
    if (dim_size == 0) {
      chunk_sizes_.push_back(0);
    } else {
      for (int64_t start = 0; start < dim_size; start += split_size_) {
        chunk_sizes_.push_back(std::min(split_size_, dim_size - start));
      }
    }
  }

  std::vector<std::shared_ptr<Tensor>> outputs;
  outputs.reserve(chunk_sizes_.size());
  const auto &in_strides = input->Strides();
  const int64_t base_offset = input->StorageOffset();
  int64_t start = 0;
  for (int64_t len : chunk_sizes_) {
    auto out_dims = input_dims;
    out_dims[actual_dim] = len;
    const int64_t out_offset = base_offset + start * in_strides[actual_dim];
    auto chunk = std::make_shared<Tensor>(input->Storage(), out_offset,
                                          std::move(out_dims), in_strides,
                                          input->Dtype());
    FeedbackManager::Instance().RecordZeroCopyView("Split", device, *chunk);
    outputs.push_back(std::move(chunk));
    start += len;
  }
  return outputs;
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
  input_dtype_ = input->Dtype();
  input_device_ = input->GetDevice();

  // Attach lazy SharedGradDestination hints to output chunks so downstream
  // stride-aware producers (e.g., Matmul::Backward) can write gradients
  // directly into their final storage slices when all chunks participate.
  if (!used_legacy_ && output_tensors.size() >= 2 &&
      !ctx_.needs_input_grad().empty() && ctx_.needs_input_grad()[0] &&
      input_device_.type() != Device::DeviceType::kCPU) {
    const int64_t ndim = static_cast<int64_t>(input_dims_.size());
    const int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;
    auto dest = std::make_shared<SharedGradDestination>();
    dest->full_dims = input_dims_;
    dest->full_strides = TensorImpl::ComputeContiguousStrides(input_dims_);
    dest->device = input_device_;
    dest->total_chunks = chunk_sizes_.size();
    dest->chunk_claimed.assign(chunk_sizes_.size(), 0);
    int64_t start = 0;
    for (size_t i = 0; i < output_tensors.size(); ++i) {
      auto hint = std::make_shared<GradDestinationHint>();
      hint->shared_dest = dest;
      hint->chunk_idx = i;
      hint->storage_offset = start * dest->full_strides[actual_dim];
      hint->dims = output_tensors[i]->Dims();
      hint->strides = dest->full_strides;
      output_tensors[i]->set_grad_dest_hint(std::move(hint));
      start += chunk_sizes_[i];
    }
    shared_grad_dest_ = std::move(dest);
  }
}

bool Split::TryFusedBackwardDispatch(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  if (used_legacy_ || grad_outputs.size() < 2 ||
      grad_outputs.size() != chunk_sizes_.size() ||
      next_functions().size() != 1 || !next_functions()[0].first) {
    return false;
  }
  for (const auto &g : grad_outputs) {
    if (!g) {
      return false;
    }
  }
  const int64_t ndim = static_cast<int64_t>(input_dims_.size());
  const int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;

  // If all chunk gradients already landed directly in shared_grad_dest_ via
  // Destination-Aware direct writes (Part A), let Split::Backward return the
  // zero-copy buffer directly so Linear executes one single contiguous GEMM.
  if (shared_grad_dest_ && shared_grad_dest_->valid &&
      shared_grad_dest_->buffer) {
    bool all_in_place = true;
    int64_t start = 0;
    for (size_t i = 0; i < grad_outputs.size(); ++i) {
      const int64_t expected_offset =
          start * shared_grad_dest_->full_strides[actual_dim];
      if (!MatchesExpectedDestinationSlice(grad_outputs[i], shared_grad_dest_,
                                           expected_offset)) {
        all_in_place = false;
        break;
      }
      start += chunk_sizes_[i];
    }
    if (all_in_place) {
      return false;
    }
  }

  auto &[parent_fn, parent_out_idx] = next_functions()[0];
  if (!parent_fn->CanAcceptSplitGrad(parent_out_idx, actual_dim,
                                     grad_outputs.size())) {
    return false;
  }
  parent_fn->BackwardPartialSplitChunks(grad_outputs, actual_dim,
                                        parent_out_idx);
  return true;
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), chunk_sizes_.size());
  const int64_t ndim = static_cast<int64_t>(input_dims_.size());
  const int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;

  if (used_legacy_) {
    std::vector<std::shared_ptr<Tensor>> contig_grads;
    contig_grads.reserve(grad_outputs.size());
    for (size_t i = 0; i < grad_outputs.size(); ++i) {
      contig_grads.push_back(FeedbackManager::Instance().EnsureContiguous(
          grad_outputs[i], "SplitBackward", "grad_output",
          FallbackReason::kForcedLegacyFallback,
          "Forced legacy SplitBackward"));
    }
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {input_device_.type(), "SplitBackward"}, input_dims_, split_size_,
        static_cast<int>(actual_dim), contig_grads)};
  }

  bool any_null = false;
  for (const auto &g : grad_outputs) {
    if (!g) {
      any_null = true;
      break;
    }
  }

  // Destination-Aware Zero-Copy Fast Path: if all downstream producers wrote
  // their gradients directly into their planned slices of shared_grad_dest_,
  // return the assembled buffer in O(1) with zero copies and zero kernels.
  if (!any_null && shared_grad_dest_ && shared_grad_dest_->valid &&
      shared_grad_dest_->buffer) {
    bool all_in_place = true;
    int64_t start = 0;
    for (size_t i = 0; i < grad_outputs.size(); ++i) {
      const int64_t expected_offset =
          start * shared_grad_dest_->full_strides[actual_dim];
      if (!MatchesExpectedDestinationSlice(grad_outputs[i], shared_grad_dest_,
                                           expected_offset)) {
        all_in_place = false;
        break;
      }
      start += chunk_sizes_[i];
    }
    if (all_in_place) {
      auto assembled = shared_grad_dest_->buffer;
      FeedbackManager::Instance().RecordZeroCopyView(
          "SplitBackward(DestinationAware)", input_device_.type(), *assembled);
      return {assembled};
    }
  }

  if (!any_null && grad_outputs.size() >= 2 &&
      input_device_.type() == Device::DeviceType::kPrivateUse1 &&
      Dispatcher::Instance().HasKernel(
          {input_device_.type(), "ConcatForward"})) {
    bool same_dtype = true;
    const DataType first_dtype = grad_outputs[0]->Dtype();
    for (size_t i = 1; i < grad_outputs.size(); ++i) {
      if (grad_outputs[i]->Dtype() != first_dtype) {
        same_dtype = false;
        break;
      }
    }
    const DataType target_dtype = same_dtype ? first_dtype : input_dtype_;

    std::vector<std::shared_ptr<Tensor>> contig_grads;
    contig_grads.reserve(grad_outputs.size());
    for (const auto &g : grad_outputs) {
      auto normalized = (g->Dtype() == target_dtype)
                            ? g
                            : std::make_shared<Tensor>(g->To(target_dtype));
      contig_grads.push_back(FeedbackManager::Instance().EnsureContiguous(
          normalized, "SplitBackward(Concat)", "grad_output",
          FallbackReason::kBackendUnsupportedLayout,
          "PrivateUse1 ConcatForward requires contiguous chunks"));
    }
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {input_device_.type(), "ConcatForward"}, contig_grads, actual_dim)};
  }

  auto grad_input =
      std::make_shared<Tensor>(input_dims_, input_dtype_, input_device_);
  if (any_null) {
    grad_input->Fill(0.0);
  }
  int64_t start = 0;
  for (size_t i = 0; i < chunk_sizes_.size(); ++i) {
    const int64_t len = chunk_sizes_[i];
    if (grad_outputs[i] && len > 0) {
      auto chunk =
          (grad_outputs[i]->Dtype() == input_dtype_)
              ? grad_outputs[i]
              : std::make_shared<Tensor>(grad_outputs[i]->To(input_dtype_));
      grad_input->Narrow(actual_dim, start, len)->CopyFrom(*chunk);
    }
    start += len;
  }
  return {grad_input};
}

std::vector<std::shared_ptr<Tensor>> Stack::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  std::vector<std::shared_ptr<Tensor>> contig_inputs;
  contig_inputs.reserve(input_tensors.size());
  const auto reason = device == Device::DeviceType::kPrivateUse1
                          ? FallbackReason::kBackendUnsupportedLayout
                          : FallbackReason::kKernelNotStrideAware;
  for (const auto &t : input_tensors) {
    contig_inputs.push_back(FeedbackManager::Instance().EnsureContiguous(
        t, "StackForward", "input", reason,
        "StackForward currently requires contiguous inputs"));
  }

  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "StackForward"}, contig_inputs, dim_)};
}

void Stack::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Stack::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  if (device != Device::DeviceType::kPrivateUse1 &&
      !FeedbackManager::Instance().ShouldForceLegacy("Stack")) {
    const int64_t grad_ndim = static_cast<int64_t>(grad_output->Dims().size());
    const int64_t actual_dim = dim_ < 0 ? dim_ + grad_ndim : dim_;
    CHECK_GE(actual_dim, 0);
    CHECK_LT(actual_dim, grad_ndim);

    const int64_t num_inputs = grad_output->Dims()[actual_dim];
    const auto &grad_strides = grad_output->Strides();
    std::vector<int64_t> out_strides;
    out_strides.reserve(static_cast<size_t>(grad_ndim - 1));
    for (int64_t d = 0; d < grad_ndim; ++d) {
      if (d != actual_dim) {
        out_strides.push_back(grad_strides[d]);
      }
    }

    std::vector<std::shared_ptr<Tensor>> grads;
    grads.reserve(static_cast<size_t>(num_inputs));
    const int64_t base_offset = grad_output->StorageOffset();
    const int64_t dim_stride = grad_strides[actual_dim];
    for (int64_t i = 0; i < num_inputs; ++i) {
      auto grad_i = std::make_shared<Tensor>(
          grad_output->Storage(), base_offset + i * dim_stride, input_dims_,
          out_strides, grad_output->Dtype());
      FeedbackManager::Instance().RecordZeroCopyView("StackBackward", device,
                                                     *grad_i);
      grads.push_back(std::move(grad_i));
    }
    return grads;
  }

  const auto reason = device == Device::DeviceType::kPrivateUse1
                          ? FallbackReason::kBackendUnsupportedLayout
                          : FallbackReason::kKernelNotStrideAware;
  auto grad_contig = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "StackBackward", "grad_output", reason,
      "StackBackward currently requires contiguous grad_output");
  return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "StackBackward"}, input_dims_, dim_, grad_contig);
}

std::vector<std::shared_ptr<Tensor>> Concat::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  std::vector<std::shared_ptr<Tensor>> contig_inputs;
  contig_inputs.reserve(input_tensors.size());
  const auto reason = device == Device::DeviceType::kPrivateUse1
                          ? FallbackReason::kBackendUnsupportedLayout
                          : FallbackReason::kKernelNotStrideAware;
  for (const auto &t : input_tensors) {
    contig_inputs.push_back(FeedbackManager::Instance().EnsureContiguous(
        t, "ConcatForward", "input", reason,
        "ConcatForward currently requires contiguous inputs"));
  }

  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatForward"});
  return {kernel.Call<std::shared_ptr<Tensor>>(contig_inputs, dim_)};
}

void Concat::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  for (auto input : input_tensors) {
    input_dims_list_.push_back(input->Dims());
  }
}

std::vector<std::shared_ptr<Tensor>> Concat::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  const auto reason = device == Device::DeviceType::kPrivateUse1
                          ? FallbackReason::kBackendUnsupportedLayout
                          : FallbackReason::kKernelNotStrideAware;
  auto grad_contig = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "ConcatBackward", "grad_output", reason,
      "ConcatBackward currently requires contiguous grad_output");
  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatBackward"});
  return kernel.Call<std::vector<std::shared_ptr<Tensor>>>(
      grad_contig, input_dims_list_, dim_);
}

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &dims = input->Dims();
  CHECK_EQ(starts_.size(), dims.size());
  CHECK_EQ(ends_.size(), dims.size());
  CHECK_EQ(steps_.size(), dims.size());

  auto device = input->GetDevice().type();
  if (FeedbackManager::Instance().ShouldForceLegacy("Slice")) {
    used_legacy_ = true;
    auto input_contig = FeedbackManager::Instance().EnsureContiguous(
        input, "SliceForward", "input", FallbackReason::kForcedLegacyFallback,
        "Forced legacy Slice");
    FeedbackManager::Instance().Record(FeedbackEvent{
        .op_name = "SliceForward",
        .device_type = device,
        .status = StrideSupportStatus::kLegacyKernelFallback,
        .reason = FallbackReason::kForcedLegacyFallback,
        .tensor_role = "input",
        .dims = input->Dims(),
        .strides = input->Strides(),
        .storage_offset = input->StorageOffset(),
        .is_contiguous = input->IsContiguous(),
        .detail = "Forced legacy SliceForward kernel",
    });
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SliceForward"}, input_contig, starts_, ends_, steps_)};
  }

  used_legacy_ = false;
  std::vector<int64_t> new_dims(dims.size());
  std::vector<int64_t> new_strides(dims.size());
  const auto &old_strides = input->Strides();
  int64_t new_offset = input->StorageOffset();
  int64_t numel = 1;

  for (size_t i = 0; i < dims.size(); ++i) {
    CHECK_GE(starts_[i], 0);
    CHECK_LE(starts_[i], ends_[i]);
    CHECK_LE(ends_[i], dims[i]);
    CHECK_GT(steps_[i], 0);
    new_dims[i] = (ends_[i] - starts_[i] + steps_[i] - 1) / steps_[i];
    new_strides[i] = old_strides[i] * steps_[i];
    numel *= new_dims[i];
  }
  if (numel > 0) {
    for (size_t i = 0; i < dims.size(); ++i) {
      new_offset += starts_[i] * old_strides[i];
    }
  }

  auto output = std::make_shared<Tensor>(
      input->Storage(), new_offset, std::move(new_dims), std::move(new_strides),
      input->Dtype());
  FeedbackManager::Instance().RecordZeroCopyView("Slice", device, *output);
  return {output};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
  if (used_legacy_ ||
      input->GetDevice().type() == Device::DeviceType::kPrivateUse1) {
    ctx_.SaveForBackward({input});
  }
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto device = grad_output->GetDevice().type();

  if (used_legacy_ ||
      (device == Device::DeviceType::kPrivateUse1 &&
       Dispatcher::Instance().HasKernel({device, "SliceBackward"}))) {
    auto saved_tensors = ctx_.GetSavedTensors();
    CHECK_EQ(saved_tensors.size(), 1);
    const auto &input = saved_tensors[0];
    const auto reason = used_legacy_
                            ? FallbackReason::kForcedLegacyFallback
                            : FallbackReason::kBackendUnsupportedLayout;
    auto grad_contig = FeedbackManager::Instance().EnsureContiguous(
        grad_output, "SliceBackward", "grad_output", reason,
        "SliceBackward kernel requires contiguous grad_output");
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SliceBackward"}, grad_contig, input, starts_, ends_, steps_)};
  }

  auto grad_input = std::make_shared<Tensor>(input_dims_, grad_output->Dtype(),
                                             grad_output->GetDevice());
  grad_input->Fill(0.0);
  if (grad_output->NumElements() > 0) {
    grad_input->Slice(starts_, ends_, steps_)->CopyFrom(*grad_output);
  }
  return {grad_input};
}

std::vector<std::shared_ptr<Tensor>> Permute::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &old_dims = input->Dims();
  const auto &old_strides = input->Strides();
  const int64_t ndim = static_cast<int64_t>(old_dims.size());
  CHECK_EQ(static_cast<int64_t>(dims_.size()), ndim)
      << "Permute dims rank must match tensor rank.";

  std::vector<bool> seen(ndim, false);
  std::vector<int64_t> norm_dims(ndim);
  std::vector<int64_t> new_dims(ndim);
  std::vector<int64_t> new_strides(ndim);
  for (int64_t i = 0; i < ndim; ++i) {
    int64_t d = dims_[i] < 0 ? dims_[i] + ndim : dims_[i];
    CHECK_GE(d, 0);
    CHECK_LT(d, ndim);
    CHECK(!seen[d]) << "Duplicate dimension in Permute: " << d;
    seen[d] = true;
    norm_dims[i] = d;
    new_dims[i] = old_dims[d];
    new_strides[i] = old_strides[d];
  }
  dims_ = std::move(norm_dims);

  auto output = std::make_shared<Tensor>(
      input->Storage(), input->StorageOffset(), std::move(new_dims),
      std::move(new_strides), input->Dtype());
  if (auto next_hint = PropagateDestHintPermute(input, dims_)) {
    output->set_grad_dest_hint(std::move(next_hint));
  }
  FeedbackManager::Instance().RecordZeroCopyView(
      "Permute", input->GetDevice().type(), *output);
  return {output};
}

std::vector<std::shared_ptr<Tensor>> Permute::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  std::vector<int64_t> inv_perm(dims_.size());
  for (size_t i = 0; i < dims_.size(); ++i) {
    inv_perm[dims_[i]] = static_cast<int64_t>(i);
  }
  return {grad_output->Permute(inv_perm)};
}

std::vector<std::shared_ptr<Tensor>> View::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto inferred_dims = TensorImpl::InferViewShape(
      static_cast<int64_t>(input->NumElements()), output_dims_);
  auto new_strides = TensorImpl::ComputeViewStrides(
      input->Dims(), input->Strides(), inferred_dims);
  CHECK(new_strides.has_value())
      << "View size is not compatible with input tensor's size and stride "
         "(at least one dimension spans across two contiguous subspaces). "
         "Use Reshape() or Contiguous()->View() instead.";

  auto output = std::make_shared<Tensor>(
      input->Storage(), input->StorageOffset(), std::move(inferred_dims),
      std::move(*new_strides), input->Dtype());
  if (auto next_hint = PropagateDestHintView(input, output->Dims())) {
    output->set_grad_dest_hint(std::move(next_hint));
  }
  FeedbackManager::Instance().RecordZeroCopyView(
      "View", input->GetDevice().type(), *output);
  return {output};
}

void View::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> View::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {grad_outputs[0]->Reshape(input_dims_)};
}

std::vector<std::shared_ptr<Tensor>> Reshape::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto inferred_dims = TensorImpl::InferViewShape(
      static_cast<int64_t>(input->NumElements()), output_dims_);
  auto new_strides = TensorImpl::ComputeViewStrides(
      input->Dims(), input->Strides(), inferred_dims);
  if (new_strides.has_value()) {
    auto output = std::make_shared<Tensor>(
        input->Storage(), input->StorageOffset(), std::move(inferred_dims),
        std::move(*new_strides), input->Dtype());
    if (auto next_hint = PropagateDestHintView(input, output->Dims())) {
      output->set_grad_dest_hint(std::move(next_hint));
    }
    FeedbackManager::Instance().RecordZeroCopyView(
        "Reshape", input->GetDevice().type(), *output);
    return {output};
  }

  auto contig = FeedbackManager::Instance().EnsureContiguous(
      input, "Reshape", "input", FallbackReason::kKernelNotStrideAware,
      "Reshape materialized non-viewable tensor via Contiguous");
  auto output = std::make_shared<Tensor>(
      contig->Storage(), contig->StorageOffset(), std::move(inferred_dims),
      TensorImpl::ComputeContiguousStrides(inferred_dims), contig->Dtype());
  return {output};
}

void Reshape::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Reshape::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {grad_outputs[0]->Reshape(input_dims_)};
}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  auto [expanded_sizes, expanded_strides] =
      TensorImpl::ComputeExpandSizesAndStrides(input->Dims(), input->Strides(),
                                               target_dims_);
  auto output = std::make_shared<Tensor>(
      input->Storage(), input->StorageOffset(), std::move(expanded_sizes),
      std::move(expanded_strides), input->Dtype());
  FeedbackManager::Instance().RecordZeroCopyView(
      "Expand", input->GetDevice().type(), *output);
  return {output};
}

void Expand::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad = grad_outputs[0];
  const int64_t in_ndim = static_cast<int64_t>(input_dims_.size());
  while (static_cast<int64_t>(grad->Dims().size()) > in_ndim) {
    grad = ReduceExpandedAxisSum(grad, 0, /*keep_dim=*/false);
  }
  for (int64_t i = 0; i < in_ndim; ++i) {
    if (input_dims_[i] == 1 && grad->Dims()[i] > 1) {
      grad = ReduceExpandedAxisSum(grad, i, /*keep_dim=*/true);
    }
  }
  return {grad};
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  if (input->IsContiguous()) {
    return {std::make_shared<Tensor>(input->Impl(), false)};
  }
  if (auto on_dev = TryMaterializeContiguousOnDevice(*input)) {
    return {on_dev};
  }
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  output->CopyFrom(input);
  return {output};
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {grad_outputs[0]};
}

}  // namespace infini_train::autograd
