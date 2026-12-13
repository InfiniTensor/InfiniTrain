#include "infini_train/include/autograd/pooling.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
MaxPool2d::MaxPool2d(std::array<int64_t, 2> kernel_size,
                     std::array<int64_t, 2> stride,
                     std::array<int64_t, 2> padding)
    : Function(kType),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding) {}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto input =
      (inputs[0]->IsContiguous() ? inputs[0] : inputs[0]->Contiguous());
  return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {input->GetDevice().type(), "MaxPool2dForward"}, input, kernel_size_,
      stride_, padding_);
}

void MaxPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  input_dims_ = inputs[0]->Dims();
  ctx_.MarkNonDifferentiable({outputs[1]});
  ctx_.SaveForBackward({outputs[1]});
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_GE(grad_outputs.size(), 1);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_outputs[0]->GetDevice().type(), "MaxPool2dBackward"},
      (grad_outputs[0]->IsContiguous() ? grad_outputs[0]
                                       : grad_outputs[0]->Contiguous()),
      ctx_.GetSavedTensors()[0], input_dims_)};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::array<int64_t, 2> output_size)
    : Function(kType), output_size_(output_size) {}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto input =
      (inputs[0]->IsContiguous() ? inputs[0] : inputs[0]->Contiguous());
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "AdaptiveAvgPool2dForward"}, input,
      output_size_)};
}

void AdaptiveAvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = inputs[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_outputs[0]->GetDevice().type(), "AdaptiveAvgPool2dBackward"},
      (grad_outputs[0]->IsContiguous() ? grad_outputs[0]
                                       : grad_outputs[0]->Contiguous()),
      input_dims_)};
}
}  // namespace infini_train::autograd
