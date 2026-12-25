#include "infini_train/include/autograd/pooling.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

MaxPool2d::MaxPool2d(Pool2dParams params) : Function(kType), params_(params) {
  CHECK_GT(params_.kernel_h, 0);
  CHECK_GT(params_.kernel_w, 0);
  if (params_.stride_h <= 0) {
    params_.stride_h = params_.kernel_h;
  }
  if (params_.stride_w <= 0) {
    params_.stride_w = params_.kernel_w;
  }
  CHECK_GE(params_.pad_h, 0);
  CHECK_GE(params_.pad_w, 0);
  CHECK_GT(params_.dilation_h, 0);
  CHECK_GT(params_.dilation_w, 0);
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  CHECK_NE(input_tensors[0], nullptr);
  auto input = input_tensors[0]->IsContiguous()
                   ? input_tensors[0]
                   : input_tensors[0]->Contiguous();

  const auto device = input->GetDevice().type();
  auto [output, indices] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "MaxPool2dForward"}, input, params_);
  return {output, indices};
}

void MaxPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 2);
  input_dims_ = input_tensors[0]->Dims();
  const auto &indices = output_tensors[1];
  ctx_.MarkNonDifferentiable({indices});
  ctx_.SaveForBackward({indices});
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &indices = saved_tensors[0];
  CHECK_GE(grad_outputs.size(), 1);
  CHECK_NE(grad_outputs[0], nullptr);
  auto grad_output = grad_outputs[0]->IsContiguous()
                         ? grad_outputs[0]
                         : grad_outputs[0]->Contiguous();

  const auto device = grad_output->GetDevice().type();
  auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaxPool2dBackward"}, grad_output, indices, input_dims_,
      params_);
  return {grad_input};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_h, int64_t output_w)
    : Function(kType), output_h_(output_h), output_w_(output_w) {
  CHECK_GT(output_h_, 0);
  CHECK_GT(output_w_, 0);
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  CHECK_NE(input_tensors[0], nullptr);
  auto input = input_tensors[0]->IsContiguous()
                   ? input_tensors[0]
                   : input_tensors[0]->Contiguous();

  const auto device = input->GetDevice().type();
  auto output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dForward"}, input, output_h_, output_w_);
  return {output};
}

void AdaptiveAvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_GE(grad_outputs.size(), 1);
  CHECK_NE(grad_outputs[0], nullptr);
  auto grad_output = grad_outputs[0]->IsContiguous()
                         ? grad_outputs[0]
                         : grad_outputs[0]->Contiguous();

  const auto device = grad_output->GetDevice().type();
  auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dBackward"}, grad_output, input_dims_,
      output_h_, output_w_);
  return {grad_input};
}

}  // namespace infini_train::autograd
