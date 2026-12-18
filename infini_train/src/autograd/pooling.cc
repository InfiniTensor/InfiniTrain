#include "infini_train/include/autograd/pooling.h"

#include <array>
#include <cstdint>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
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
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  const auto &input = input_tensors[0];
  CHECK(input != nullptr) << "MaxPool2d: input must not be null";
  CHECK(input->IsContiguous()) << "MaxPool2d requires contiguous 4D input";
  nn::ValidateAndComputePool2dOutputShape(input->Dims(), kernel_size_, stride_,
                                          padding_);

  const auto device = input->GetDevice().type();
  auto [output, indices] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "MaxPool2dForward"}, input, kernel_size_[0],
              kernel_size_[1], stride_[0], stride_[1], padding_[0],
              padding_[1]);
  return {output, indices};
}

void MaxPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  CHECK_EQ(output_tensors.size(), 2u);
  input_dims_ = input_tensors[0]->Dims();
  const auto &indices = output_tensors[1];
  ctx_.MarkNonDifferentiable({indices});
  ctx_.SaveForBackward({indices});
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1u);
  CHECK_GE(grad_outputs.size(), 1u);
  const auto &indices = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  const auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaxPool2dBackward"}, grad_output, indices, input_dims_,
      kernel_size_[0], kernel_size_[1], stride_[0], stride_[1], padding_[0],
      padding_[1])};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::array<int64_t, 2> output_size)
    : Function(kType), output_size_(output_size) {
  CHECK_GT(output_size_[0], 0)
      << "AdaptiveAvgPool2d: output_h must be positive";
  CHECK_GT(output_size_[1], 0)
      << "AdaptiveAvgPool2d: output_w must be positive";
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  const auto &input = input_tensors[0];
  CHECK(input != nullptr) << "AdaptiveAvgPool2d: input must not be null";
  CHECK(input->IsContiguous())
      << "AdaptiveAvgPool2d requires contiguous 4D input";
  nn::CheckPositive4DDims(input->Dims(), kType, "input");

  const auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dForward"}, input, output_size_[0],
      output_size_[1])};
}

void AdaptiveAvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  CHECK_EQ(input_tensors.size(), 1u);
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1u);
  const auto &grad_output = grad_outputs[0];

  const auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dBackward"}, grad_output, input_dims_)};
}

}  // namespace infini_train::autograd
