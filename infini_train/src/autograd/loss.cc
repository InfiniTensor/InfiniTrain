#include "infini_train/include/autograd/loss.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> CrossEntropy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &target = input_tensors[1];

  auto device = input->GetDevice().type();
  auto prep_input = FeedbackManager::Instance().EnsureContiguous(
      input, "CrossEntropyForward", "input",
      FallbackReason::kKernelNotStrideAware,
      "CrossEntropy kernel requires contiguous input");
  auto prep_target = FeedbackManager::Instance().EnsureContiguous(
      target, "CrossEntropyForward", "target",
      FallbackReason::kKernelNotStrideAware,
      "CrossEntropy kernel requires contiguous target");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CrossEntropyForward"}, prep_input, prep_target)};
}

void CrossEntropy::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &target = input_tensors[1];
  ctx_.SaveForBackward({input, target});
}

std::vector<std::shared_ptr<Tensor>> CrossEntropy::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input = saved_tensors[0];
  const auto &target = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  auto prep_input = FeedbackManager::Instance().EnsureContiguous(
      input, "CrossEntropyBackward", "input",
      FallbackReason::kKernelNotStrideAware,
      "CrossEntropy backward requires contiguous input");
  auto prep_target = FeedbackManager::Instance().EnsureContiguous(
      target, "CrossEntropyBackward", "target",
      FallbackReason::kKernelNotStrideAware,
      "CrossEntropy backward requires contiguous target");
  auto prep_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "CrossEntropyBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "CrossEntropy backward requires contiguous grad_output");
  auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CrossEntropyBackward"}, prep_input, prep_target, prep_grad);
  return {grad_input, nullptr};
}
}  // namespace infini_train::autograd
