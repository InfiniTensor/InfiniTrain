#include "infini_train/include/autograd/pooling.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

MaxPool2d::MaxPool2d(int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
                     int64_t stride_w, int64_t padding_h, int64_t padding_w)
    : Function(kType),
      kernel_h_(kernel_h),
      kernel_w_(kernel_w),
      stride_h_(stride_h),
      stride_w_(stride_w),
      padding_h_(padding_h),
      padding_w_(padding_w) {}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U);
  auto input = nn::vision::EnsureContiguous(input_tensors[0]);
  auto device = input->GetDevice().type();
  auto [output, indices] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "MaxPool2dForward"}, input, kernel_h_, kernel_w_,
              stride_h_, stride_w_, padding_h_, padding_w_);
  return {output, indices};
}

void MaxPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 2U);
  input_dims_ = input_tensors[0]->Dims();
  input_dtype_ = input_tensors[0]->Dtype();
  ctx_.MarkNonDifferentiable({output_tensors[1]});
  ctx_.SaveForBackward({output_tensors[1]});
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1U);
  CHECK_GE(grad_outputs.size(), 1U);
  const auto &indices = saved_tensors[0];
  auto grad_output = nn::vision::EnsureContiguous(grad_outputs[0]);
  if (grad_output->Dtype() != input_dtype_) {
    grad_output = std::make_shared<Tensor>(grad_output->To(input_dtype_));
  }
  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaxPool2dBackward"}, grad_output, indices, input_dims_)};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_h, int64_t output_w)
    : Function(kType), output_h_(output_h), output_w_(output_w) {}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1U);
  auto input = nn::vision::EnsureContiguous(input_tensors[0]);
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dForward"}, input, output_h_, output_w_)};
}

void AdaptiveAvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
  input_dtype_ = input_tensors[0]->Dtype();
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1U);
  auto grad_output = nn::vision::EnsureContiguous(grad_outputs[0]);
  if (grad_output->Dtype() != input_dtype_) {
    grad_output = std::make_shared<Tensor>(grad_output->To(input_dtype_));
  }
  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dBackward"}, grad_output, input_dims_)};
}

}  // namespace infini_train::autograd
