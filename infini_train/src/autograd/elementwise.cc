#include "infini_train/include/autograd/elementwise.h"

#include <stddef.h>

#include <ostream>
#include <string>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {

template <typename T>
decltype(auto) GuardExternalArg(T &&arg, const char * /*op_name*/) {
  return std::forward<T>(arg);
}

std::shared_ptr<Tensor> GuardExternalArg(const std::shared_ptr<Tensor> &tensor,
                                         const char *op_name) {
  if (!tensor) {
    return tensor;
  }
  const auto dev_type = tensor->GetDevice().type();
  if (dev_type != Device::DeviceType::kCPU &&
      dev_type != Device::DeviceType::kCUDA) {
    return tensor->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);
  }
  if (!tensor->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit(op_name);
  }
  return tensor;
}

template <typename Ret, typename... Args>
Ret CallElementwise(const std::pair<Device::DeviceType, std::string> &key,
                    Args &&...args) {
  return Dispatcher::Instance().Call<Ret>(
      key, GuardExternalArg(std::forward<Args>(args), key.second.c_str())...);
}

}  // namespace
std::vector<std::shared_ptr<Tensor>> Neg::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "NegForward"}, input)};
}

std::vector<std::shared_ptr<Tensor>> Neg::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "NegBackward"},
                                                   grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Reciprocal::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {CallElementwise<std::shared_ptr<Tensor>>(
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
  return {CallElementwise<std::shared_ptr<Tensor>>(
      {device, "ReciprocalBackward"}, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Sin::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "SinForward"}, input)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "SinBackward"},
                                                   grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Cos::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "CosForward"}, input)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "CosBackward"},
                                                   grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Tanh::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "TanhForward"}, input)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "TanhBackward"},
                                                   grad_output, output)};
}

std::vector<std::shared_ptr<Tensor>> Pow::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {CallElementwise<std::shared_ptr<Tensor>>(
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
  return {CallElementwise<std::shared_ptr<Tensor>>(
      {device, "PowBackward"}, grad_output, input, exponent_, scalar_is_base_)};
}

std::vector<std::shared_ptr<Tensor>> Rsqrt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "RsqrtForward"},
                                                   input)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "RsqrtBackward"},
                                                   grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Exp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "ExpForward"}, input)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "ExpBackward"},
                                                   grad_output, output)};
}

std::vector<std::shared_ptr<Tensor>> Log::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "LogForward"}, input)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "LogBackward"},
                                                   grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Equals::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &other = input_tensors[1];

  auto device = input->GetDevice().type();
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "EqualsForward"},
                                                   input, other)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>(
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
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "LtForward"}, a, b)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "LtScalarForward"},
                                                   input, scalar_)};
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
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "LeForward"}, a, b)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "LeScalarForward"},
                                                   input, scalar_)};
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
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "GtForward"}, a, b)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "GtScalarForward"},
                                                   input, scalar_)};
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
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "GeForward"}, a, b)};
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
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "GeScalarForward"},
                                                   input, scalar_)};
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
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "OrForward"}, a, b)};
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
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "AndForward"}, a, b)};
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

  auto device = a->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "AddForward"}, a, b)};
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
  const auto &needs = ctx_.needs_input_grad();
  const bool single_a = needs.size() == 2 && needs[0] && !needs[1];
  const bool single_b = needs.size() == 2 && !needs[0] && needs[1];
  if (single_a && a_dims_ == grad_output->Dims()) {
    return {grad_output, nullptr};
  }
  if (single_b && b_dims_ == grad_output->Dims()) {
    return {nullptr, grad_output};
  }

  auto device = grad_output->GetDevice().type();
  auto [grad_a, grad_b] = CallElementwise<
      std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
      {device, "AddBackward"}, grad_output, a_dims_, b_dims_);
  return {single_b ? nullptr : grad_a, single_a ? nullptr : grad_b};
}

std::optional<DataType> Add::AuxGradOutputCastDtype(int output_idx) const {
  if (output_idx != 0 || a_dims_ != b_dims_) {
    return std::nullopt;
  }
  const auto &needs = ctx_.needs_input_grad();
  const bool need_a = needs.size() != 2 || needs[0];
  const bool need_b = needs.size() != 2 || needs[1];
  auto query = [&](size_t idx, bool needed) -> std::optional<DataType> {
    if (!needed) {
      return std::nullopt;
    }
    auto dt = ConsumerGradInputDtype(idx);
    if (dt.has_value() && *dt != DataType::kBFLOAT16 &&
        *dt != DataType::kFLOAT16) {
      return std::nullopt;
    }
    return dt;
  };
  if (auto dt_a = query(0, need_a); dt_a.has_value()) {
    return dt_a;
  }
  return query(1, need_b);
}

std::vector<std::shared_ptr<Tensor>> Add::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto cast_go = TakeGradOutputCast(0);
  const auto &needs = ctx_.needs_input_grad();
  const bool need_a = needs.size() != 2 || needs[0];
  const bool need_b = needs.size() != 2 || needs[1];
  if (!need_a && !need_b) {
    return {nullptr, nullptr};
  }
  if ((!need_a || a_dims_ == grad_output->Dims()) &&
      (!need_b || b_dims_ == grad_output->Dims())) {
    std::shared_ptr<Tensor> grad_a = need_a ? grad_output : nullptr;
    std::shared_ptr<Tensor> grad_b = need_b ? grad_output : nullptr;
    if (cast_go) {
      const DataType cast_dt = cast_go->Dtype();
      if (need_a && ConsumerGradInputDtype(0) == cast_dt) {
        grad_a = cast_go;
      }
      if (need_b && ConsumerGradInputDtype(1) == cast_dt) {
        grad_b = cast_go;
      }
    }
    return {std::move(grad_a), std::move(grad_b)};
  }
  return Backward(grad_outputs);
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "AddScalarForward"},
                                                   input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {CallElementwise<std::shared_ptr<Tensor>>(
      {device, "AddScalarBackward"}, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Sub::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "SubForward"}, a, b)};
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
  const auto &needs = ctx_.needs_input_grad();
  const bool single_a = needs.size() == 2 && needs[0] && !needs[1];
  const bool single_b = needs.size() == 2 && !needs[0] && needs[1];
  if (single_a && a_dims_ == grad_output->Dims()) {
    return {grad_output, nullptr};
  }
  auto device = grad_output->GetDevice().type();
  if (single_b && b_dims_ == grad_output->Dims()) {
    auto grad_b = CallElementwise<std::shared_ptr<Tensor>>(
        {device, "NegForward"}, grad_output);
    return {nullptr, grad_b};
  }

  auto [grad_a, grad_b] = CallElementwise<
      std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
      {device, "SubBackward"}, grad_output, a_dims_, b_dims_);
  return {single_b ? nullptr : grad_a, single_a ? nullptr : grad_b};
}

std::vector<std::shared_ptr<Tensor>> Sub::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  const auto &needs = ctx_.needs_input_grad();
  const bool need_a = needs.size() != 2 || needs[0];
  const bool need_b = needs.size() != 2 || needs[1];
  if (!need_a && !need_b) {
    return {nullptr, nullptr};
  }
  if (need_a && need_b && a_dims_ == grad_output->Dims() &&
      b_dims_ == grad_output->Dims()) {
    auto device = grad_output->GetDevice().type();
    auto grad_b = CallElementwise<std::shared_ptr<Tensor>>(
        {device, "NegForward"}, grad_output);
    return {grad_output, grad_b};
  }
  return Backward(grad_outputs);
}

std::vector<std::shared_ptr<Tensor>> Mul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "MulForward"}, a, b)};
}

void Mul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];
  ctx_.SaveForBackward({a, b});
}

std::vector<std::shared_ptr<Tensor>> Mul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &a = saved_tensors[0];
  const auto &b = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  const auto &needs = ctx_.needs_input_grad();
  const bool single_a = needs.size() == 2 && needs[0] && !needs[1];
  const bool single_b = needs.size() == 2 && !needs[0] && needs[1];

  auto device = grad_output->GetDevice().type();
  if ((single_a || single_b) &&
      grad_output->Dtype() == PromoteDataTypes(a->Dtype(), b->Dtype())) {
    if (single_a && a->Dims() == grad_output->Dims()) {
      auto grad_a = CallElementwise<std::shared_ptr<Tensor>>(
          {device, "MulForward"}, grad_output, b);
      return {grad_a, nullptr};
    }
    if (single_b && b->Dims() == grad_output->Dims()) {
      auto grad_b = CallElementwise<std::shared_ptr<Tensor>>(
          {device, "MulForward"}, grad_output, a);
      return {nullptr, grad_b};
    }
  }

  auto [grad_a, grad_b] = CallElementwise<
      std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
      {device, "MulBackward"}, grad_output, a, b);
  return {single_b ? nullptr : grad_a, single_a ? nullptr : grad_b};
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {CallElementwise<std::shared_ptr<Tensor>>({device, "MulScalarForward"},
                                                   input, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {CallElementwise<std::shared_ptr<Tensor>>(
      {device, "MulScalarBackward"}, grad_output, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> MulScalar::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  if (grad_output->Dtype() == DataType::kFLOAT32) {
    if (const auto target_dtype = ConsumerGradInputDtype(0);
        target_dtype.has_value() && (*target_dtype == DataType::kBFLOAT16 ||
                                     *target_dtype == DataType::kFLOAT16)) {
      const auto device = grad_output->GetDevice().type();
      if (Dispatcher::Instance().HasKernel(
              {device, "MulScalarBackwardWithDtype"})) {
        const DataType out_dtype = *target_dtype;
        return {CallElementwise<std::shared_ptr<Tensor>>(
            {device, "MulScalarBackwardWithDtype"}, grad_output, scalar_,
            out_dtype)};
      }
    }
  }
  return Backward(grad_outputs);
}

std::vector<std::shared_ptr<Tensor>> Div::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto device = a->GetDevice().type();
  return {
      CallElementwise<std::shared_ptr<Tensor>>({device, "DivForward"}, a, b)};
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
  const auto &needs = ctx_.needs_input_grad();
  const bool single_a = needs.size() == 2 && needs[0] && !needs[1];
  const bool single_b = needs.size() == 2 && !needs[0] && needs[1];

  auto device = grad_output->GetDevice().type();
  if (single_a && a->Dims() == grad_output->Dims() &&
      grad_output->Dtype() == PromoteDataTypes(a->Dtype(), b->Dtype())) {
    auto grad_a = CallElementwise<std::shared_ptr<Tensor>>(
        {device, "DivForward"}, grad_output, b);
    return {grad_a, nullptr};
  }

  auto [grad_a, grad_b] = CallElementwise<
      std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
      {device, "DivBackward"}, grad_output, a, b);
  return {single_b ? nullptr : grad_a, single_a ? nullptr : grad_b};
}
}  // namespace infini_train::autograd
