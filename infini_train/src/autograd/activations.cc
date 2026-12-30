#include "infini_train/include/autograd/activations.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Sigmoid::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SigmoidForward"}, input)};
}

void Sigmoid::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Sigmoid::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SigmoidBackward"}, output, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_GT(input->Dims().size(), 0);
  CHECK_EQ(input->Dims().back() % 2, 0)
      << "SwiGLU expects an even last dimension";

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SwiGLUForward"}, input)};
}

void SwiGLU::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({input_tensors[0]});
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SwiGLUBackward"}, input, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> ReLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReLUForward"}, input)};
}

void ReLU::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({input_tensors[0]});
}

std::vector<std::shared_ptr<Tensor>> ReLU::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1U);
  CHECK_EQ(grad_outputs.size(), 1U);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReLUBackward"}, input, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> ReLU6::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U);
  const auto &input = input_tensors[0];
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReLU6Forward"}, input)};
}

void ReLU6::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({input_tensors[0]});
}

std::vector<std::shared_ptr<Tensor>> ReLU6::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1U);
  CHECK_EQ(grad_outputs.size(), 1U);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReLU6Backward"}, input, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> AddReLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2U);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];
  CHECK(a->Dims() == b->Dims()) << "AddReLU requires matching input shapes";
  auto device = a->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AddReLUForward"}, a, b)};
}

void AddReLU::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 1U);
  can_alias_grad_ =
      !input_tensors[0]->is_leaf() && !input_tensors[1]->is_leaf();
  ctx_.SaveForBackward({output_tensors[0]});
}

std::vector<std::shared_ptr<Tensor>> AddReLU::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1U);
  CHECK_EQ(grad_outputs.size(), 1U);
  const auto &output = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];
  auto device = output->GetDevice().type();
  auto dx = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReLUBackward"}, output, grad_output);
  if (can_alias_grad_) {
    return {dx, dx};
  }
  auto dx_copy =
      std::make_shared<Tensor>(dx->Dims(), dx->Dtype(), dx->GetDevice());
  dx_copy->CopyFrom(dx);
  return {dx, dx_copy};
}
}  // namespace infini_train::autograd
