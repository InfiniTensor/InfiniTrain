#include "infini_train/include/autograd/elementwise.h"

#include <stddef.h>

#include <ostream>
#include <stdexcept>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Neg::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "NegForward"}, input)};
}

std::vector<std::shared_ptr<Tensor>> Neg::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "NegBackward"}, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Reciprocal::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReciprocalForward"}, input)};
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
      {device, "ReciprocalBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Sin::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SinForward"}, input)};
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
      {device, "SinBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Cos::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CosForward"}, input)};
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
      {device, "CosBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Tanh::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TanhForward"}, input)};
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
      {device, "TanhBackward"}, grad_output, output)};
}

std::vector<std::shared_ptr<Tensor>> Pow::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "PowForward"}, input, exponent_, scalar_is_base_)};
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
      {device, "PowBackward"}, grad_output, input, exponent_, scalar_is_base_)};
}

std::vector<std::shared_ptr<Tensor>> Rsqrt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RsqrtForward"}, input)};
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
      {device, "RsqrtBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Exp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ExpForward"}, input)};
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
      {device, "ExpBackward"}, grad_output, output)};
}

std::vector<std::shared_ptr<Tensor>> Log::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "LogForward"}, input)};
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
      {device, "LogBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Equals::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &other = input_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EqualsForward"}, input, other)};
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
      {device, "EqualsScalarForward"}, input, scalar_)};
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
      {device, "LtForward"}, a, b)};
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
      {device, "LtScalarForward"}, input, scalar_)};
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
      {device, "LeForward"}, a, b)};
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
      {device, "LeScalarForward"}, input, scalar_)};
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
      {device, "GtForward"}, a, b)};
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
      {device, "GtScalarForward"}, input, scalar_)};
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
      {device, "GeForward"}, a, b)};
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
      {device, "GeScalarForward"}, input, scalar_)};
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
      {device, "OrForward"}, a, b)};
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
      {device, "AndForward"}, a, b)};
}

std::vector<std::shared_ptr<Tensor>> And::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "And::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Add::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  if (layout_options_.shared_views) {
    if (a->Dims() != b->Dims() || !a->NumElements() ||
        a->NumElements() > INT32_MAX || a->GetDevice() != b->GetDevice() ||
        a->Dtype() != DataType::kFLOAT32 || b->Dtype() != a->Dtype())
      throw std::invalid_argument(
          "shared views require same-shape nonempty FP32 Add");
    LayoutPlan plan("Add");
    plan.PlanLayout({{*a, LayoutRole::kRead}, {*b, LayoutRole::kRead}},
                    "AddForward", nullptr, true);
    auto left = plan.PrepareRead(a, 0);
    auto right = plan.PrepareRead(b, 1);
    LayoutRead lhs(*left);
    LayoutRead rhs(*right);
    using Ptr = std::shared_ptr<Tensor>;
    auto output = Dispatcher::Instance()
                      .GetKernel({a->GetDevice().type(), plan.Kernel()})
                      .Call<Ptr, const Ptr &, const Ptr &>(left, right);
    plan.Output(*output);
    return {output};
  }
  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AddForward"}, a, b)};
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

  // Shared Add accepts equal shapes only. Both input edges read the
  // same seed. The graph owns any writable accumulation buffers.
  if (layout_options_.shared_views) return {grad_output, grad_output};

  auto device = grad_output->GetDevice().type();
  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "AddBackward"}, grad_output, a_dims_, b_dims_);
  return {grad_a, grad_b};
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AddScalarForward"}, input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AddScalarBackward"}, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Sub::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SubForward"}, a, b)};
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

  auto device = grad_output->GetDevice().type();
  auto [grad_a, grad_b] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "SubBackward"}, grad_output, a_dims_, b_dims_);
  return {grad_a, grad_b};
}

namespace {
using TensorPtr = std::shared_ptr<Tensor>;

std::vector<TensorPtr> RunMul(const TensorPtr &a, const TensorPtr &b,
                              const TensorPtr &dy, bool stale = false) {
  const bool backward = dy != nullptr;
  const auto device = a->GetDevice();
  const bool same_shape = a->Dims() == b->Dims();
  const bool native =
      same_shape && device.IsCPU() && a->Dtype() == DataType::kFLOAT32;
  LayoutPlan plan("Mul", backward);
  if (backward) {
    plan.PlanLayout({{*a, LayoutRole::kRead},
                     {*b, LayoutRole::kRead},
                     {*dy, LayoutRole::kRead}},
                    "MulBackward", native ? "StridedMulBackward" : nullptr,
                    /*allow_legacy=*/true);
  } else {
    plan.PlanLayout({{*a, LayoutRole::kRead}, {*b, LayoutRole::kRead}},
                    "MulForward", native ? "StridedMulForward" : nullptr,
                    /*allow_legacy=*/true);
  }
  if (stale) plan.Reject("version_mismatch");
  if ((CurrentLayoutOptions().shared_views || !a->IsContiguous() ||
       !b->IsContiguous()) &&
      (a->requires_grad() || b->requires_grad()) &&
      (a->HasExternalWriter() || b->HasExternalWriter()))
    plan.Reject("external_writer");
  if (dy && dy->Dims() != a->Dims()) plan.Reject("gradient_shape_mismatch");
  if (device.IsCPU()) {
    if (a->Dtype() != DataType::kFLOAT32 || b->Dtype() != DataType::kFLOAT32 ||
        (dy && dy->Dtype() != DataType::kFLOAT32))
      plan.Reject("unsupported_dtype");
  } else if (device.IsCUDA()) {
    const auto promoted = PromoteDataTypes(a->Dtype(), b->Dtype());
    if (!IsFloatingPointDType(a->Dtype()) ||
        (promoted != DataType::kFLOAT32 && promoted != DataType::kBFLOAT16) ||
        (dy && !IsFloatingPointDType(dy->Dtype())))
      plan.Reject("unsupported_dtype");
    if (a->NumElements() > INT32_MAX ||
        (!same_shape && a->Dims().size() > kMaxCudaLayoutRank))
      plan.Reject("kernel_size_limit");
  } else if (!a->IsContiguous() || !b->IsContiguous() ||
             (dy && !dy->IsContiguous())) {
    plan.Reject("unsupported_layout");
  }
  // The original binary kernels only broadcast the right operand.
  if (!same_shape) {
    if (a->Dims().size() < b->Dims().size()) plan.Reject("incompatible_shape");
    const auto shift = a->Dims().size() - b->Dims().size();
    for (size_t i = 0; i < b->Dims().size(); ++i) {
      if (b->Dims()[i] != 1 && b->Dims()[i] != a->Dims()[i + shift])
        plan.Reject("incompatible_shape");
    }
  }
  if (!a->NumElements()) plan.Reject("empty_legacy_kernel");

  auto left = plan.PrepareRead(a, 0);
  auto right = plan.PrepareRead(b, 1);
  auto seed = dy ? plan.PrepareRead(dy, 2) : nullptr;
  LayoutRead read_left(*left);
  LayoutRead read_right(*right);
  if (!backward) {
    const auto &kernel =
        Dispatcher::Instance().GetKernel({device.type(), plan.Kernel()});
    auto output = kernel.Call<TensorPtr, const TensorPtr &, const TensorPtr &>(
        left, right);
    plan.Output(*output);
    return {output};
  }

  LayoutRead read_seed(*seed);
  const auto &kernel =
      Dispatcher::Instance().GetKernel({device.type(), plan.Kernel()});
  auto [da, db] =
      kernel.Call<std::pair<TensorPtr, TensorPtr>, const TensorPtr &,
                  const TensorPtr &, const TensorPtr &>(seed, left, right);
  plan.Output(*da);
  plan.Output(*db);
  // Preserve the compute dtype on intermediate edges. Only the leaf
  // accumulator knows the destination dtype for a parameter gradient.
  return {da, db};
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Mul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  return RunMul(input_tensors[0], input_tensors[1], nullptr);
}

void Mul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];
  saved_a_ = a;
  saved_b_ = b;
  version_a_ = a->StorageVersion();
  version_b_ = b->StorageVersion();
  ctx_.SaveForBackward({a, b});
}

std::vector<std::shared_ptr<Tensor>> Mul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  CHECK_EQ(grad_outputs.size(), 1);
  const bool stale = (saved_a_.lock().get() == saved[0].get() &&
                      version_a_ != saved[0]->StorageVersion()) ||
                     (saved_b_.lock().get() == saved[1].get() &&
                      version_b_ != saved[1]->StorageVersion());
  return RunMul(saved[0], saved[1], grad_outputs[0], stale);
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MulScalarForward"}, input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MulScalarBackward"}, grad_output, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> Div::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "DivForward"}, a, b)};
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
              {device, "DivBackward"}, grad_output, a, b);
  return {grad_a, grad_b};
}
}  // namespace infini_train::autograd
