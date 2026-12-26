#include "infini_train/include/autograd/sparse.h"

#include <limits>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_access.h"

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
  const auto &dispatcher = Dispatcher::Instance();
  auto target = LayoutConfig::EmbeddingAccumulate()
                    ? TryGetInPlaceLeafGradTarget(grad_outputs, 1)
                    : LeafGradTarget{};
  const auto &grad_weight = target.grad;
  const Dispatcher::LookupKey key{device, "EmbeddingBackwardAccumulate"};
  if (grad_weight && grad_weight->Dims() == weight_dims_ &&
      input->Dtype() == DataType::kINT64 &&
      grad_output->Dtype() == grad_weight->Dtype() &&
      IsFloatingPointDType(grad_output->Dtype()) &&
      input->GetDevice() == grad_weight->GetDevice() &&
      grad_output->GetDevice() == grad_weight->GetDevice() &&
      input->NumElements() <= std::numeric_limits<int>::max() &&
      !grad_output->HasInternalOverlap() &&
      !TensorAccess::StorageRangesOverlap(*input, *grad_weight) &&
      !TensorAccess::StorageRangesOverlap(*grad_output, *grad_weight) &&
      dispatcher.HasKernel(key)) {
    const auto &kernel = dispatcher.GetKernel(key);
    const auto &caps = kernel.Capabilities();
    if (caps.MutatesArgument(2) && caps.SupportsDtype(input->Dtype()) &&
        caps.SupportsDtype(grad_output->Dtype()) &&
        caps.SupportsDtype(grad_weight->Dtype())) {
      std::vector<std::shared_ptr<Tensor>> result(2);
      kernel.Call<void>(input, grad_output, grad_weight);
      result[1] = target.Commit();
      return result;
    }
  }
  return {nullptr,
          dispatcher.Call<std::shared_ptr<Tensor>>(
              {device, "EmbeddingBackward"}, input, weight_dims_, grad_output)};
}
}  // namespace infini_train::autograd
