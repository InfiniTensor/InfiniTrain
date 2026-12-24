#include "infini_train/include/autograd/sparse.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Embedding::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];

  auto device = input->GetDevice().type();
  auto prep_input = FeedbackManager::Instance().EnsureContiguous(
      input, "EmbeddingForward", "input", FallbackReason::kKernelNotStrideAware,
      "Embedding kernel requires contiguous input");
  auto prep_weight = FeedbackManager::Instance().EnsureContiguous(
      weight, "EmbeddingForward", "weight",
      FallbackReason::kKernelNotStrideAware,
      "Embedding kernel requires contiguous weight");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EmbeddingForward"}, prep_input, prep_weight)};
}

void Embedding::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  weight_dims_ = weight->Dims();
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Embedding::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto saved_tensors = ctx_.GetSavedTensors();
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  auto prep_input = FeedbackManager::Instance().EnsureContiguous(
      input, "EmbeddingBackward", "input",
      FallbackReason::kKernelNotStrideAware,
      "Embedding backward requires contiguous input");
  auto prep_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "EmbeddingBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "Embedding backward requires contiguous grad_output");
  auto grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EmbeddingBackward"}, prep_input, weight_dims_, prep_grad);
  return {nullptr, grad_weight};
}
}  // namespace infini_train::autograd
