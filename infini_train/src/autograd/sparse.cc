#include "infini_train/include/autograd/sparse.h"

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

  const auto device = grad_output->GetDevice();
  const auto expected_dtype = device.type() == Device::DeviceType::kCPU
                                  ? DataType::kFLOAT32
                                  : grad_output->Dtype();
  bool overwrite = false;
  std::shared_ptr<Tensor> direct_target;
  if (Dispatcher::Instance().HasKernel(
          {device.type(), "EmbeddingBackwardInto"})) {
    direct_target = TryAcquireDirectLeafGradTarget(
        /*input_idx=*/1, expected_dtype, weight_dims_, device,
        {input.get(), grad_output.get()}, &overwrite);
  }
  if (direct_target) {
    Dispatcher::Instance().Call<void>({device.type(), "EmbeddingBackwardInto"},
                                      input, grad_output, direct_target,
                                      overwrite);
    MarkInputGradDirectlyAccumulated(/*input_idx=*/1);
    return {nullptr, nullptr};
  }
  auto grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "EmbeddingBackward"}, input, weight_dims_, grad_output);
  return {nullptr, grad_weight};
}
}  // namespace infini_train::autograd
