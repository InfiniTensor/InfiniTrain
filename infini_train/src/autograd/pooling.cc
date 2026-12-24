#include "infini_train/include/autograd/pooling.h"

#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
void CheckInput(const std::shared_ptr<Tensor> &input) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(input->IsContiguous());
  CHECK_EQ(input->Dims().size(), 4) << "pooling expects NCHW";
  CHECK_GE(input->Dims()[0], 0);
  CHECK_GT(input->Dims()[1], 0);
  CHECK_GT(input->Dims()[2], 0);
  CHECK_GT(input->Dims()[3], 0);
}

void CheckGrad(const std::shared_ptr<Tensor> &input,
               const std::shared_ptr<Tensor> &grad, int64_t output_height,
               int64_t output_width) {
  CHECK(grad->Dtype() == DataType::kFLOAT32);
  CHECK(grad->GetDevice() == input->GetDevice());
  CHECK(grad->IsContiguous());
  CHECK(grad->Dims() ==
        (std::vector<int64_t>{input->Dims()[0], input->Dims()[1], output_height,
                              output_width}));
}
}  // namespace

MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : Function(kType),
      kernel_size_(kernel_size),
      stride_(stride == 0 ? kernel_size : stride),
      padding_(padding) {
  CHECK_GT(kernel_size_, 0);
  CHECK_GT(stride_, 0);
  CHECK_GE(padding_, 0);
  CHECK_LE(padding_, kernel_size_ / 2);
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = inputs[0];
  CheckInput(input);
  CHECK_GE(input->Dims()[2] + 2 * padding_, kernel_size_);
  CHECK_GE(input->Dims()[3] + 2 * padding_, kernel_size_);
  auto result =
      Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
          {input->GetDevice().type(), "MaxPool2dForward"}, input, kernel_size_,
          stride_, padding_);
  CHECK_EQ(result.size(), 2);
  indices_ = result[1];
  return {result[0]};
}

void MaxPool2d::SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                             const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({inputs[0], indices_});
  indices_.reset();
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &input = saved[0];
  const int64_t oh =
      (input->Dims()[2] + 2 * padding_ - kernel_size_) / stride_ + 1;
  const int64_t ow =
      (input->Dims()[3] + 2 * padding_ - kernel_size_) / stride_ + 1;
  CheckGrad(input, grad_outputs[0], oh, ow);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "MaxPool2dBackward"}, input, saved[1],
      grad_outputs[0], kernel_size_, stride_, padding_)};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_height,
                                     int64_t output_width)
    : Function(kType),
      output_height_(output_height),
      output_width_(output_width) {
  CHECK_GT(output_height_, 0);
  CHECK_GT(output_width_, 0);
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = inputs[0];
  CheckInput(input);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "AdaptiveAvgPool2dForward"}, input,
      output_height_, output_width_)};
}

void AdaptiveAvgPool2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({inputs[0]});
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &input = saved[0];
  CheckGrad(input, grad_outputs[0], output_height_, output_width_);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "AdaptiveAvgPool2dBackward"}, input,
      grad_outputs[0])};
}
}  // namespace infini_train::autograd
