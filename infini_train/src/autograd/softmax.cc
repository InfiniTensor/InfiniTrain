#include "infini_train/include/autograd/softmax.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Softmax::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  auto prepared_input = FeedbackManager::Instance().EnsureContiguous(
      input, "SoftmaxForward", "input", FallbackReason::kKernelNotStrideAware,
      "Softmax kernel requires contiguous input");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SoftmaxForward"}, prepared_input, dim_)};
}

void Softmax::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Softmax::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  auto prepared_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "SoftmaxBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "Softmax backward requires contiguous grad_output");
  auto prepared_output = FeedbackManager::Instance().EnsureContiguous(
      output, "SoftmaxBackward", "output",
      FallbackReason::kKernelNotStrideAware,
      "Softmax backward requires contiguous output");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SoftmaxBackward"}, prepared_grad, prepared_output, dim_)};
}
}  // namespace infini_train::autograd
