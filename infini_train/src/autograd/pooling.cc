#include "infini_train/include/autograd/pooling.h"

#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/vision_utils.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
MaxPool2d::MaxPool2d(std::pair<int64_t, int64_t> kernel_size,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding,
                     std::pair<int64_t, int64_t> dilation, bool ceil_mode)
    : Function(kType),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      ceil_mode_(ceil_mode) {}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = EnsureContiguousNCHW(input_tensors[0], "MaxPool2d");

  auto device = input->GetDevice().type();
  auto [output, indices] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "MaxPool2dForward"}, input, kernel_size_.first,
              kernel_size_.second, stride_.first, stride_.second,
              padding_.first, padding_.second, dilation_.first,
              dilation_.second, ceil_mode_);
  return {output, indices};
}

void MaxPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 2);
  const auto &indices = output_tensors[1];
  ctx_.MarkNonDifferentiable({indices});
  ctx_.SaveForBackward({indices});
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  CHECK_GE(grad_outputs.size(), 1);
  const auto &indices = saved_tensors[0];
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "MaxPool2dBackward");

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaxPool2dBackward"}, grad_output, indices, input_dims_,
      kernel_size_.first, kernel_size_.second, stride_.first, stride_.second,
      padding_.first, padding_.second, dilation_.first, dilation_.second)};
}

AvgPool2d::AvgPool2d(std::pair<int64_t, int64_t> kernel_size,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding, bool ceil_mode,
                     bool count_include_pad)
    : Function(kType),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      ceil_mode_(ceil_mode),
      count_include_pad_(count_include_pad) {}

std::vector<std::shared_ptr<Tensor>> AvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input = EnsureContiguousNCHW(input_tensors[0], "AvgPool2d");

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AvgPool2dForward"}, input, kernel_size_.first,
      kernel_size_.second, stride_.first, stride_.second, padding_.first,
      padding_.second, ceil_mode_, count_include_pad_)};
}

void AvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> AvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "AvgPool2dBackward");

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AvgPool2dBackward"}, grad_output, input_dims_,
      kernel_size_.first, kernel_size_.second, stride_.first, stride_.second,
      padding_.first, padding_.second, ceil_mode_, count_include_pad_)};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size)
    : Function(kType), output_size_(output_size) {}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto input =
      EnsureContiguousNCHW(input_tensors[0], "AdaptiveAvgPool2d");

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dForward"}, input, output_size_.first,
      output_size_.second)};
}

void AdaptiveAvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "AdaptiveAvgPool2dBackward");

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dBackward"}, grad_output, input_dims_)};
}
}  // namespace infini_train::autograd
