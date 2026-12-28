#include "infini_train/include/autograd/matmul.h"

#include <algorithm>
#include <optional>
#include <ostream>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/gemm_planner.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::autograd {
namespace {
bool CompatibleShapesAndOptions(const Tensor &a, const Tensor &b) {
  const auto &x = a.Dims();
  const auto &y = b.Dims();
  return x.size() >= 2 && x.size() == y.size() &&
         std::equal(x.begin(), x.end() - 2, y.begin()) &&
         x.back() == y[y.size() - 2] && a.GetDevice() == b.GetDevice() &&
         a.Dtype() == b.Dtype();
}

bool Compatible(const Tensor &a, const Tensor &b) {
  return CompatibleShapesAndOptions(a, b) &&
         (a.Dtype() == DataType::kFLOAT32 || a.Dtype() == DataType::kBFLOAT16);
}

std::shared_ptr<Tensor> Zeros(const std::vector<int64_t> &shape, DataType dtype,
                              Device device) {
  auto result = std::make_shared<Tensor>(shape, dtype, device);
  if (result->NumElements() != 0) {
    result->Fill(0.f);
  }
  return result;
}

// [batch, heads, rows, cols] may have a constant stride within one
// batch but a different distance between batches. This occurs when heads
// are interleaved with tokens. Reuse the regular planner for the first
// batch and let CUDA enumerate the outer offsets on the device.
bool TryNestedBatch(const Tensor &a, const Tensor &b, Tensor &c) {
  const auto &x = a.Dims();
  const auto &y = b.Dims();
  const auto &z = c.Dims();
  const auto device = c.GetDevice();
  if (!device.IsCUDA() || x.size() != 4 || y.size() != 4 || z.size() != 4 ||
      x[0] < 2 || x[1] < 2 || x[0] != y[0] || x[0] != z[0] || x[1] != y[1] ||
      x[1] != z[1] || !layout::IsNonOverlappingAndDense(z, c.Strides())) {
    return false;
  }
  // Keep the dense-cache fallback for small jobs, broadcast reads and
  // unaligned matrices. Each pointer list is bounded to 65535 entries.
  const auto count = layout::CheckedMul(x[0], x[1]);
  if (!count || *count < 32 || *count > 65535 ||
      std::min({x[2], x[3], y[3]}) < 64 || ((x[2] | x[3] | y[3]) & 7) != 0) {
    return false;
  }
  const auto &dispatch = Dispatcher::Instance();
  const Dispatcher::KeyView key{device.type(), "NestedBatchGemm"};
  if (!dispatch.HasKernel(key)) {
    return false;
  }
  auto aligned = [](const Tensor &t) {
    const auto &s = t.Strides();
    return s[0] > 0 && s[1] > 0 && ((s[0] | s[1]) & 7) == 0 &&
           (reinterpret_cast<uintptr_t>(t.DataPtr()) & 15) == 0;
  };
  if (!aligned(a) || !aligned(b) || !aligned(c)) {
    return false;
  }
  auto first = [](const Tensor &t) {
    auto dims = t.Dims();
    dims[0] = 1;
    return t.AsStridedInternal(dims, t.Strides(), t.StorageOffset());
  };
  // The complete output is non-overlapping and freshly allocated even
  // for interleaved heads. Check all three outer strides independently.
  const auto plan = layout::PlanGemm(*first(a), *first(b), *first(c), 1.f, 0.f);
  if (!plan.ok || plan.is_noop || plan.zero_output_only ||
      plan.scale_output_only || plan.params.batch_count != x[1] ||
      ((plan.params.lda | plan.params.ldb) & 7) != 0) {
    return false;
  }
  c.CheckWritable("NestedBatchGemm");
  core::DeviceGuard guard(device);
  // PlanGemm computes C^T = B^T A^T. Keep the outer strides in that order.
  if (!dispatch.Call<bool>(key, device, plan.params, static_cast<int>(*count),
                           b.Strides()[0], a.Strides()[0], c.Strides()[0])) {
    return false;
  }
  c.BumpVersion();
  return true;
}

std::shared_ptr<Tensor> TryGemm(const Tensor &a, const Tensor &b,
                                const std::vector<int64_t> &shape,
                                DataType dtype, bool interleave = false) {
  auto result = std::make_shared<Tensor>(shape, dtype, a.GetDevice());
  if (interleave && a.GetDevice().IsCUDA() && shape.size() == 4) {
    // [batch, heads, rows, cols] with physical order [batch, rows, heads,
    // cols]. The next transpose then exposes a contiguous, flattenable view.
    auto physical = shape;
    std::swap(physical[1], physical[2]);
    auto strides = layout::ContiguousStrides(physical);
    std::swap(strides[1], strides[2]);
    auto view = result->AsStridedInternal(shape, strides, 0);
    if (TryNestedBatch(a, b, *view)) {
      return view;
    }
  }
  if (layout::ExecuteGemm(a, b, *result, 1.f, 0.f) ||
      TryNestedBatch(a, b, *result)) {
    return result;
  }
  return nullptr;
}
}  // namespace

Matmul::Matmul() : Function(kType) {}

Matmul::Matmul(HeadLayout layout) : Function(kType), head_layout_(layout) {}

std::vector<std::shared_ptr<Tensor>> Matmul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  forward_dense1_.reset();
  forward_dense2_.reset();
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  CHECK(input1 && input2);
  if (input1->NumElements() == 0 || input2->NumElements() == 0) {
    CHECK(CompatibleShapesAndOptions(*input1, *input2))
        << "Matmul requires matching batch dimensions, inner dimension, device "
           "and dtype";
    auto shape = input1->Dims();
    shape.back() = input2->Dims().back();
    return {Zeros(shape, input1->Dtype(), input1->GetDevice())};
  }

  auto device = input1->GetDevice().type();
  const bool interleave = head_layout_ == HeadLayout::kValues &&
                          input1->GetDevice().IsCUDA() &&
                          input1->Dims().size() == 4;
  if (IsStridedViewMode() &&
      (interleave || !input1->IsContiguous() || !input2->IsContiguous()) &&
      Compatible(*input1, *input2) &&
      Dispatcher::Instance().HasKernel({device, "Gemm"})) {
    auto shape = input1->Dims();
    shape.back() = input2->Dims().back();
    if (auto out =
            TryGemm(*input1, *input2, shape, input1->Dtype(), interleave)) {
      return {out};
    }
  }
  forward_dense1_ =
      input1->IsContiguous()
          ? nullptr
          : layout::MaterializeContiguous(input1, LayoutEvent::kGateMaterialize,
                                          "MatmulForward", 0);
  forward_dense2_ =
      input2->IsContiguous()
          ? nullptr
          : layout::MaterializeContiguous(input2, LayoutEvent::kGateMaterialize,
                                          "MatmulForward", 1);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MatmulForward"}, forward_dense1_ ? forward_dense1_ : input1,
      forward_dense2_ ? forward_dense2_ : input2)};
}

void Matmul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  // grad_input1 = grad_output @ input2^T, so input2 is needed
  // grad_input2 = input1^T @ grad_output, so input1 is needed
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  ctx_.SaveForBackward({need_grad_input2 ? input1 : nullptr,
                        need_grad_input1 ? input2 : nullptr});
  input1_dims_ = input1->Dims();
  input2_dims_ = input2->Dims();
  gemm_compatible_ = IsStridedViewMode() && Compatible(*input1, *input2);
  cached_dense1_ = need_grad_input2 ? std::move(forward_dense1_) : nullptr;
  cached_dense2_ = need_grad_input1 ? std::move(forward_dense2_) : nullptr;
  forward_dense1_.reset();
  forward_dense2_.reset();
}

std::vector<std::shared_ptr<Tensor>> Matmul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input1 = saved_tensors[0];
  const auto &input2 = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Matmul::Backward";
  bool need_grad_input1 =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_grad_input2 =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  if (grad_output->NumElements() == 0 || input1_dims_.back() == 0) {
    if (!need_grad_input1 && !need_grad_input2) {
      return {nullptr, nullptr};
    }
    const auto &operand = need_grad_input1 ? input2 : input1;
    const auto dtype = operand->Dtype() == DataType::kBFLOAT16
                           ? DataType::kFLOAT32
                           : operand->Dtype();
    const auto device = operand->GetDevice();
    return {need_grad_input1 ? Zeros(input1_dims_, dtype, device) : nullptr,
            need_grad_input2 ? Zeros(input2_dims_, dtype, device) : nullptr};
  }

  auto device = grad_output->GetDevice().type();

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_other = nullptr;

  const auto cached1 = std::move(cached_dense1_);
  const auto cached2 = std::move(cached_dense2_);
  const auto &op1 = cached1 ? cached1 : input1;
  const auto &op2 = cached2 ? cached2 : input2;

  const bool heads =
      grad_output->GetDevice().IsCUDA() && input1_dims_.size() == 4;
  const bool dq = heads && head_layout_ == HeadLayout::kScores;
  const bool dv = heads && head_layout_ == HeadLayout::kValues;
  const bool try_input =
      need_grad_input1 && gemm_compatible_ &&
      (dq || !op2->IsContiguous() || !grad_output->IsContiguous());
  const bool try_other =
      need_grad_input2 && gemm_compatible_ &&
      (dv || !op1->IsContiguous() || !grad_output->IsContiguous());
  if ((try_input || try_other) && IsStridedViewMode() &&
      Dispatcher::Instance().HasKernel({device, "Gemm"})) {
    NoGradGuard guard;
    const auto dtype = (try_input ? op2 : op1)->Dtype();
    const auto grad =
        grad_output->Dtype() == dtype
            ? grad_output
            : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                  {device, "Cast"}, grad_output, dtype);
    const auto out_dtype =
        dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : dtype;
    if (try_input) {
      grad_input =
          TryGemm(*grad, *op2->Transpose(-2, -1), input1_dims_, out_dtype, dq);
    }
    if (try_other) {
      grad_other =
          TryGemm(*op1->Transpose(-2, -1), *grad, input2_dims_, out_dtype, dv);
    }
  }

  if (need_grad_input1 && !grad_input) {
    CHECK(op2 != nullptr) << "input2 not saved but need_grad_input1 is true";
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "MatmulBackwardInput"}, op2, grad_output, input1_dims_);
  }
  if (need_grad_input2 && !grad_other) {
    CHECK(op1 != nullptr) << "input1 not saved but need_grad_input2 is true";
    grad_other = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "MatmulBackwardOther"}, op1, grad_output, input2_dims_);
  }

  return {grad_input, grad_other};
}
}  // namespace infini_train::autograd
