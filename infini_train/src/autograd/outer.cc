#include "infini_train/include/autograd/outer.h"

#include <memory>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Outer::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];

  auto device = input1->GetDevice().type();
  auto prep1 = FeedbackManager::Instance().EnsureContiguous(
      input1, "OuterForward", "input1", FallbackReason::kKernelNotStrideAware,
      "Outer kernel requires contiguous input1");
  auto prep2 = FeedbackManager::Instance().EnsureContiguous(
      input2, "OuterForward", "input2", FallbackReason::kKernelNotStrideAware,
      "Outer kernel requires contiguous input2");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "OuterForward"}, prep1, prep2)};
}

void Outer::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input1 = input_tensors[0];
  const auto &input2 = input_tensors[1];
  ctx_.SaveForBackward({input1, input2});
}

std::vector<std::shared_ptr<Tensor>> Outer::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &input1 = saved_tensors[0];
  const auto &input2 = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input1->GetDevice().type();
  auto prep1 = FeedbackManager::Instance().EnsureContiguous(
      input1, "OuterBackward", "input1", FallbackReason::kKernelNotStrideAware,
      "Outer backward requires contiguous input1");
  auto prep2 = FeedbackManager::Instance().EnsureContiguous(
      input2, "OuterBackward", "input2", FallbackReason::kKernelNotStrideAware,
      "Outer backward requires contiguous input2");
  auto prep_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "OuterBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "Outer backward requires contiguous grad_output");
  auto [grad_input1, grad_input2] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "OuterBackward"}, prep1, prep2, prep_grad);
  return {grad_input1, grad_input2};
}
}  // namespace infini_train::autograd
