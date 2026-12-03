#include "infini_train/include/autograd/pooling.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
namespace infini_train::autograd {
using Tensors = std::vector<std::shared_ptr<Tensor>>;
MaxPool2d::MaxPool2d(std::pair<int64_t, int64_t> kernel,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding)
    : Function("MaxPool2d"),
      kernel_(kernel),
      stride_(stride),
      padding_(padding) {}
Tensors MaxPool2d::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {inputs[0]->GetDevice().type(), "MaxPool2dForward"}, inputs[0], kernel_,
      stride_, padding_)};
}
void MaxPool2d::SetupContext(const Tensors &inputs, const Tensors &) {
  ctx_.SaveForBackward(inputs);
}
Tensors MaxPool2d::Backward(const Tensors &grads) {
  CHECK_EQ(grads.size(), 1);
  auto input = ctx_.GetSavedTensors().at(0);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "MaxPool2dBackward"}, input, grads[0],
      kernel_, stride_, padding_)};
}
AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size)
    : Function("AdaptiveAvgPool2d"), output_size_(output_size) {}
Tensors AdaptiveAvgPool2d::Forward(const Tensors &inputs) {
  CHECK_EQ(inputs.size(), 1);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {inputs[0]->GetDevice().type(), "AdaptiveAvgPool2dForward"}, inputs[0],
      output_size_)};
}
void AdaptiveAvgPool2d::SetupContext(const Tensors &inputs, const Tensors &) {
  ctx_.SaveForBackward(inputs);
}
Tensors AdaptiveAvgPool2d::Backward(const Tensors &grads) {
  CHECK_EQ(grads.size(), 1);
  auto input = ctx_.GetSavedTensors().at(0);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "AdaptiveAvgPool2dBackward"}, input, grads[0],
      output_size_)};
}
}  // namespace infini_train::autograd
