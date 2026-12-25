#include "infini_train/include/autograd/vision.h"

#include <memory>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

// ReLU
std::vector<std::shared_ptr<Tensor>> ReLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto input = input_tensors[0];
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
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  auto device = saved[0]->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReLUBackward"}, saved[0], grad_outputs[0])};
}

// ReLU6
std::vector<std::shared_ptr<Tensor>> ReLU6::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto input = input_tensors[0];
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
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  auto device = saved[0]->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ReLU6Backward"}, saved[0], grad_outputs[0])};
}

// Conv2d
std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), has_bias_ ? 3 : 2);
  auto input = input_tensors[0]->Contiguous();
  auto weight = input_tensors[1]->Contiguous();
  std::shared_ptr<Tensor> bias =
      has_bias_ ? input_tensors[2]->Contiguous() : nullptr;
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "Conv2dForward"}, input, weight, bias, stride_h_, stride_w_,
      pad_h_, pad_w_, groups_)};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward(input_tensors);
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), has_bias_ ? 3 : 2);
  CHECK_EQ(grad_outputs.size(), 1);
  auto input = saved[0]->Contiguous();
  auto weight = saved[1]->Contiguous();
  auto grad_out = grad_outputs[0]->Contiguous();
  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "Conv2dBackward"}, input, weight, grad_out, stride_h_,
              stride_w_, pad_h_, pad_w_, groups_, has_bias_);
  if (has_bias_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input, grad_weight};
}

// BatchNorm2d
std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3);
  auto input = input_tensors[0]->Contiguous();
  auto weight = input_tensors[1]->Contiguous();
  auto bias = input_tensors[2]->Contiguous();
  auto device = input->GetDevice().type();
  auto [output, mean, invstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dForward"}, input, weight, bias,
              running_mean_, running_var_, training_, momentum_, eps_);
  save_mean_ = mean;
  save_invstd_ = invstd;
  return {output};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({input_tensors[0], input_tensors[1], input_tensors[2]});
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 3);
  CHECK_EQ(grad_outputs.size(), 1);
  auto input = saved[0]->Contiguous();
  auto weight = saved[1]->Contiguous();
  auto grad_out = grad_outputs[0]->Contiguous();
  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dBackward"}, input, weight, grad_out,
              save_mean_, save_invstd_, running_mean_, running_var_, training_,
              eps_);
  return {grad_input, grad_weight, grad_bias};
}

// MaxPool2d
std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto input = input_tensors[0]->Contiguous();
  input_dims_ = input->Dims();
  auto device = input->GetDevice().type();
  auto [output, indices] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "MaxPool2dForward"}, input, kernel_h_, kernel_w_,
              stride_h_, stride_w_, pad_h_, pad_w_);
  indices_ = indices;
  return {output};
}

void MaxPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &) {}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad_out = grad_outputs[0]->Contiguous();
  auto device = grad_out->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaxPool2dBackward"}, grad_out, indices_, input_dims_)};
}

// AdaptiveAvgPool2d
std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto input = input_tensors[0]->Contiguous();
  input_dims_ = input->Dims();
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dForward"}, input, output_h_, output_w_)};
}

void AdaptiveAvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &) {}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad_out = grad_outputs[0]->Contiguous();
  auto device = grad_out->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "AdaptiveAvgPool2dBackward"}, grad_out, input_dims_)};
}

}  // namespace infini_train::autograd
