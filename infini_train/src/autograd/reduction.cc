#include "infini_train/include/autograd/reduction.h"

#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
constexpr size_t kMaxCudaReductionNdim = 8;

std::shared_ptr<Tensor> PrepareReductionTensor(
    const std::shared_ptr<Tensor> &tensor, const char *op_name,
    const char *role) {
  if (!tensor || tensor->IsContiguous()) {
    return tensor;
  }
  const auto device = tensor->GetDevice().type();
  if (device != Device::DeviceType::kCPU &&
      device != Device::DeviceType::kCUDA) {
    return FeedbackManager::Instance().EnsureContiguous(
        tensor, op_name, role, FallbackReason::kBackendUnsupportedLayout,
        "Reduction backend kernel requires contiguous tensor");
  }
  if (device == Device::DeviceType::kCUDA &&
      tensor->Dims().size() > kMaxCudaReductionNdim) {
    return FeedbackManager::Instance().EnsureContiguous(
        tensor, op_name, role, FallbackReason::kRankOrDimExceedsKernelLimit,
        "CUDA reduction strided kernel supports at most 8 dims");
  }
  FeedbackManager::Instance().RecordNativeStride(
      op_name, device, *tensor, role,
      "Native strided reduction kernel execution");
  return tensor;
}
}  // namespace
std::vector<std::shared_ptr<Tensor>> Mean::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MeanForward"},
      PrepareReductionTensor(input, "MeanForward", "input"), dim_, keep_dim_)};
}

void Mean::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Mean::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MeanBackward"},
      PrepareReductionTensor(grad_output, "MeanBackward", "grad_output"),
      input_dims_, dim_, keep_dim_)};
}

std::vector<std::shared_ptr<Tensor>> Sum::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SumForward"},
      PrepareReductionTensor(input, "SumForward", "input"), dim_, keep_dim_)};
}

void Sum::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Sum::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SumBackward"},
      PrepareReductionTensor(grad_output, "SumBackward", "grad_output"),
      input_dims_, dim_, keep_dim_)};
}

std::vector<std::shared_ptr<Tensor>> Max::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaxForward"},
      PrepareReductionTensor(input, "MaxForward", "input"), dim_, keep_dim_)};
}

void Max::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({input, output});
}

std::vector<std::shared_ptr<Tensor>> Max::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &grad_output = grad_outputs[0];
  const auto &input = saved_tensors[0];
  const auto &reduced = saved_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaxBackward"},
      PrepareReductionTensor(grad_output, "MaxBackward", "grad_output"),
      PrepareReductionTensor(input, "MaxBackward", "input"),
      PrepareReductionTensor(reduced, "MaxBackward", "reduced"), dim_,
      keep_dim_)};
}

std::vector<std::shared_ptr<Tensor>> Min::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MinForward"},
      PrepareReductionTensor(input, "MinForward", "input"), dim_, keep_dim_)};
}

void Min::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({input, output});
}

std::vector<std::shared_ptr<Tensor>> Min::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &grad_output = grad_outputs[0];
  const auto &input = saved_tensors[0];
  const auto &reduced = saved_tensors[1];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MinBackward"},
      PrepareReductionTensor(grad_output, "MinBackward", "grad_output"),
      PrepareReductionTensor(input, "MinBackward", "input"),
      PrepareReductionTensor(reduced, "MinBackward", "reduced"), dim_,
      keep_dim_)};
}
}  // namespace infini_train::autograd
