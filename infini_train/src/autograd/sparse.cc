#include "infini_train/include/autograd/sparse.h"

#include <stddef.h>

#include <limits>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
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
  const auto tokens = input->NumElements();
  const auto vocab = static_cast<size_t>(weight_dims_[0]);
  const auto width = static_cast<size_t>(weight_dims_[1]);
  // One int32 index per vocabulary row and at most one FP32 row per token.
  // Use indexed storage only when its worst-case footprint is smaller.
  if (grad_output->Dtype() == DataType::kFLOAT32 && tokens && width &&
      tokens < vocab && tokens <= std::numeric_limits<int>::max() &&
      vocab / width + (vocab % width != 0) < vocab - tokens &&
      Dispatcher::Instance().HasKernel({device, "EmbeddingIndexedRows"}) &&
      Dispatcher::Instance().HasKernel({device, "MaterializeIndexedRows"})) {
    auto rows = Dispatcher::Instance().Call<IndexedRows>(
        {device, "EmbeddingIndexedRows"}, input, weight_dims_, grad_output);
    return {nullptr, Tensor::FromIndexedRows(rows.first, rows.second)};
  }
  auto grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EmbeddingBackward"}, input, weight_dims_, grad_output);
  return {nullptr, grad_weight};
}
}  // namespace infini_train::autograd
