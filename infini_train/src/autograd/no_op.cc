#include "infini_train/include/autograd/no_op.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
StridedCopy::StridedCopy() : Function("StridedCopyFunction") {}

std::vector<std::shared_ptr<Tensor>> StridedCopy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = inputs.at(0);
  dims_ = input->Dims();
  if (!Dispatcher::Instance().HasStridedCopy(input->GetDevice().type()))
    return {stride::Copy(*input)};
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "StridedCopy"}, input)};
}

std::vector<std::shared_ptr<Tensor>> StridedCopy::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  const auto &grad = grads.at(0);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad->GetDevice().type(), "NoOpBackward"}, dims_, grad)};
}

std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  if (strides_)
    return {input->AsStrided(output_dims_, *strides_, input->StorageOffset())};

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "NoOpForward"}, input, output_dims_)};
}

void NoOp::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> NoOp::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  if (grad_output->UseViewPath()) return {grad_output->Reshape(input_dims_)};

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "NoOpBackward"}, input_dims_, grad_output)};
}

}  // namespace infini_train::autograd
