#include "infini_train/include/autograd/gather.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Gather::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &index = input_tensors[1];

  auto device = input->GetDevice().type();
  auto prep_input = FeedbackManager::Instance().EnsureContiguous(
      input, "GatherForward", "input", FallbackReason::kKernelNotStrideAware,
      "Gather kernel requires contiguous input");
  auto prep_index = FeedbackManager::Instance().EnsureContiguous(
      index, "GatherForward", "index", FallbackReason::kKernelNotStrideAware,
      "Gather kernel requires contiguous index");
  auto kernel = Dispatcher::Instance().GetKernel({device, "GatherForward"});
  return {kernel.Call<std::shared_ptr<Tensor>>(prep_input, prep_index, dim_)};
}

void Gather::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &index = input_tensors[1];
  input_dims_ = input->Dims();
  ctx_.SaveForBackward({index});
}

std::vector<std::shared_ptr<Tensor>> Gather::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];
  auto saved_tensors = ctx_.GetSavedTensors();
  const auto &index = saved_tensors[0];

  auto device = grad_outputs[0]->GetDevice();
  auto prep_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "GatherBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "Gather backward requires contiguous grad_output");
  auto prep_index = FeedbackManager::Instance().EnsureContiguous(
      index, "GatherBackward", "index", FallbackReason::kKernelNotStrideAware,
      "Gather backward requires contiguous index");
  auto kernel =
      Dispatcher::Instance().GetKernel({device.type(), "GatherBackward"});
  return {kernel.Call<std::shared_ptr<Tensor>>(prep_grad, prep_index, dim_,
                                               input_dims_),
          nullptr};
}

}  // namespace infini_train::autograd
