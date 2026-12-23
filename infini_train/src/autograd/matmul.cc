#include "infini_train/include/autograd/matmul.h"

#include <algorithm>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/gemm_planner.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/view_mode.h"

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

std::shared_ptr<Tensor> TryGemm(const Tensor &a, const Tensor &b,
                                const std::vector<int64_t> &shape,
                                DataType dtype) {
  auto result = std::make_shared<Tensor>(shape, dtype, a.GetDevice());
  return layout::ExecuteGemm(a, b, *result, 1.f, 0.f) ? result : nullptr;
}
}  // namespace

Matmul::Matmul() : Function(kType) {}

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
  if (IsStridedViewMode() &&
      (!input1->IsContiguous() || !input2->IsContiguous()) &&
      Compatible(*input1, *input2) &&
      Dispatcher::Instance().HasKernel({device, "Gemm"})) {
    auto shape = input1->Dims();
    shape.back() = input2->Dims().back();
    if (auto out = TryGemm(*input1, *input2, shape, input1->Dtype())) {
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

  const bool try_input = need_grad_input1 && gemm_compatible_ &&
                         (!op2->IsContiguous() || !grad_output->IsContiguous());
  const bool try_other = need_grad_input2 && gemm_compatible_ &&
                         (!op1->IsContiguous() || !grad_output->IsContiguous());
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
          TryGemm(*grad, *op2->Transpose(-2, -1), input1_dims_, out_dtype);
    }
    if (try_other) {
      grad_other =
          TryGemm(*op1->Transpose(-2, -1), *grad, input2_dims_, out_dtype);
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
