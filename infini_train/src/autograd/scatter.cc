#include "infini_train/include/autograd/scatter.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

std::vector<std::shared_ptr<Tensor>> Scatter::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &values = input_tensors[0];
  const auto &indices = input_tensors[1];
  auto device = values->GetDevice().type();
  auto prep_values = FeedbackManager::Instance().EnsureContiguous(
      values, "ScatterForward", "values", FallbackReason::kKernelNotStrideAware,
      "Scatter kernel requires contiguous values");
  auto prep_indices = FeedbackManager::Instance().EnsureContiguous(
      indices, "ScatterForward", "indices",
      FallbackReason::kKernelNotStrideAware,
      "Scatter kernel requires contiguous indices");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ScatterForward"}, prep_values, prep_indices, output_dims_)};
}

void Scatter::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({input_tensors[1]});
}

std::vector<std::shared_ptr<Tensor>> Scatter::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto saved_tensors = ctx_.GetSavedTensors();
  const auto &indices = saved_tensors[0];
  auto device = grad_output->GetDevice().type();
  auto prep_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "ScatterBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "Scatter backward requires contiguous grad_output");
  auto prep_indices = FeedbackManager::Instance().EnsureContiguous(
      indices, "ScatterBackward", "indices",
      FallbackReason::kKernelNotStrideAware,
      "Scatter backward requires contiguous indices");
  auto grad_values = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ScatterBackward"}, prep_grad, prep_indices);
  return {grad_values, nullptr};
}

}  // namespace infini_train::autograd
