#include "infini_train/include/autograd/sparse.h"

#include <cstdlib>
#include <limits>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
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
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EmbeddingForward"}, input, weight)};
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
  auto &dispatcher = Dispatcher::Instance();
  const bool ordered =
      device == Device::DeviceType::kPrivateUse1 &&
      input->GetDevice() == grad_output->GetDevice() &&
      input->Dtype() == DataType::kINT64 &&
      grad_output->Dtype() == DataType::kFLOAT32 &&
      input->NumElements() <= std::numeric_limits<int>::max() &&
      weight_dims_.size() == 2 &&
      weight_dims_[0] <= std::numeric_limits<int>::max() &&
      !dispatcher.HasKernel({device, "StridedCopy"}) &&
      dispatcher.HasKernel({device, "OrderedEmbeddingBackward"}) &&
      std::getenv("INFINI_TRAIN_DISABLE_ORDERED_EMBEDDING") == nullptr;
  if (ordered) {
    constexpr auto kOp = "EmbeddingBackward";
    feedback::StrideFeedback::Instance().RecordDecision(kOp,
                                                        "ordered token rows");
    auto ids = input->ContiguousForOp(kOp);
    auto dy = grad_output->ContiguousForOp(kOp);
    return {nullptr, dispatcher.GetKernel({device, "OrderedEmbeddingBackward"})
                         .Call<std::shared_ptr<Tensor>>(ids, weight_dims_, dy)};
  }
  auto grad_weight = dispatcher.Call<std::shared_ptr<Tensor>>(
      {device, "EmbeddingBackward"}, input, weight_dims_, grad_output);
  return {nullptr, grad_weight};
}
}  // namespace infini_train::autograd
