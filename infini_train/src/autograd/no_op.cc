#include "infini_train/include/autograd/no_op.h"

#include <memory>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

namespace infini_train::autograd {
namespace {
// Only the in-tree CPU and CUDA kernels understand strided layouts.
bool DeviceSupportsStridedKernels(Device::DeviceType type) {
  return type == Device::DeviceType::kCPU || type == Device::DeviceType::kCUDA;
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto device_type = input->GetDevice().type();

  if (input->IsContiguous()) {
    utils::RecordZeroCopyView(kType, *input);
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device_type, "NoOpForward"}, input, output_dims_)};
  }

  utils::RecordMaterialized(kType, *input, "gathered into a dense tensor");
  if (!DeviceSupportsStridedKernels(device_type)) {
    // This backend has no stride-aware NoOp kernel, so the framework fallback
    // gathers the view on the host and the dense result is reinterpreted.
    auto dense = input->ContiguousCopy();
    return {std::make_shared<Tensor>(*dense, 0, output_dims_)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device_type, "NoOpForward"}, input, output_dims_)};
}

void NoOp::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> NoOp::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad_output = grad_outputs[0];

  // The reshape backward kernels reinterpret a dense buffer, so a strided
  // gradient is materialized first.
  if (!grad_output->IsContiguous()) {
    utils::RecordMaterialized(kType, *grad_output,
                              "backward kernel assumes a dense layout");
    grad_output = grad_output->ContiguousCopy();
  }

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "NoOpBackward"}, input_dims_, grad_output)};
}

bool NoOp::AllowsNonContiguousInputs() const { return true; }
}  // namespace infini_train::autograd
