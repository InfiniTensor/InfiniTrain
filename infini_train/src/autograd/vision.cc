#include "infini_train/include/autograd/vision.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace vision {
std::shared_ptr<Tensor> ReluForward(const std::shared_ptr<Tensor> &input) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "ReluForward"}, input);
}

std::shared_ptr<Tensor> ReluBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &input) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "ReluBackward"}, grad_output, input);
}

std::shared_ptr<Tensor> Relu6Forward(const std::shared_ptr<Tensor> &input) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "Relu6Forward"}, input);
}

std::shared_ptr<Tensor> Relu6Backward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "Relu6Backward"}, grad_output, input);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel, int64_t stride,
    int64_t padding) {
  return Dispatcher::Instance()
      .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
          {input->GetDevice().type(), "MaxPool2dForward"}, input, kernel,
          stride, padding);
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims, int64_t kernel) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "MaxPool2dBackward"}, grad_output,
      indices, input_dims, kernel);
}
}  // namespace vision

std::vector<std::shared_ptr<Tensor>> Relu::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return {vision::ReluForward(input_tensors[0])};
}

void Relu::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({input_tensors[0]});
}

std::vector<std::shared_ptr<Tensor>> Relu::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  return {vision::ReluBackward(grad_outputs[0], saved[0])};
}

std::vector<std::shared_ptr<Tensor>> Relu6::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return {vision::Relu6Forward(input_tensors[0])};
}

void Relu6::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({input_tensors[0]});
}

std::vector<std::shared_ptr<Tensor>> Relu6::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  return {vision::Relu6Backward(grad_outputs[0], saved[0])};
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto [output, indices] =
      vision::MaxPool2dForward(input_tensors[0], kernel_, stride_, padding_);
  return {output, indices};
}

void MaxPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 2);
  ctx_.MarkNonDifferentiable({output_tensors[1]});
  ctx_.SaveForBackward({output_tensors[1]});
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 1);
  CHECK_EQ(grad_outputs.size(), 2);
  return {vision::MaxPool2dBackward(grad_outputs[0], saved[0], input_dims_,
                                    kernel_)};
}
}  // namespace infini_train::autograd
