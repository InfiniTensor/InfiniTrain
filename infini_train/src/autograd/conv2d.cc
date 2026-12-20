#include "infini_train/include/autograd/conv2d.h"

#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors.size() == 3 ? input_tensors[2] : nullptr;
  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "Conv2dForward"}, input, weight, bias, stride_h_, stride_w_,
      padding_h_, padding_w_, dilation_h_, dilation_w_, groups_)};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const bool need_input = ctx_.needs_input_grad()[0];
  const bool need_weight = ctx_.needs_input_grad()[1];
  ctx_.SaveForBackward({need_weight ? input_tensors[0] : nullptr,
                        need_input ? input_tensors[1] : nullptr});
  input_dims_ = input_tensors[0]->Dims();
  weight_dims_ = input_tensors[1]->Dims();
  bias_ = input_tensors.size() == 3;
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  auto device = grad_output->GetDevice().type();

  std::shared_ptr<Tensor> grad_input;
  std::shared_ptr<Tensor> grad_weight;
  std::shared_ptr<Tensor> grad_bias;
  if (ctx_.needs_input_grad()[0]) {
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardInput"}, saved[1], grad_output, input_dims_,
        stride_h_, stride_w_, padding_h_, padding_w_, dilation_h_, dilation_w_,
        groups_);
  }
  if (ctx_.needs_input_grad()[1]) {
    grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardWeight"}, saved[0], grad_output, weight_dims_,
        stride_h_, stride_w_, padding_h_, padding_w_, dilation_h_, dilation_w_,
        groups_);
  }
  if (bias_ && ctx_.needs_input_grad()[2]) {
    grad_bias = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardBias"}, grad_output);
  }
  if (bias_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input, grad_weight};
}

}  // namespace infini_train::autograd
