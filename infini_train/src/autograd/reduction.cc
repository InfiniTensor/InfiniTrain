#include "infini_train/include/autograd/reduction.h"

#include <stddef.h>

#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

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

std::shared_ptr<Tensor> TryInnerContiguousCompactReduction(
    const char *op_name, const std::shared_ptr<Tensor> &input, int64_t dim,
    bool keep_dim) {
  const auto device = input->GetDevice().type();
  if (device != Device::DeviceType::kPrivateUse1 || input->IsContiguous() ||
      !input->Impl()->IsInnerContiguousCompactPermutation(dim)) {
    return nullptr;
  }
  const int64_t ndim = static_cast<int64_t>(input->Dims().size());
  const int64_t actual_dim = dim < 0 ? dim + ndim : dim;
  const int64_t k = input->Dims()[actual_dim];
  const int64_t outer = static_cast<int64_t>(input->NumElements()) / k;
  auto flat_2d = std::make_shared<Tensor>(
      input->Storage(), input->StorageOffset(), std::vector<int64_t>{outer, k},
      std::vector<int64_t>{k, 1}, input->Dtype());
  FeedbackManager::Instance().RecordNativeStride(
      op_name, device, *input, "input",
      "Layout-preserving inner-contiguous compact-permutation reduction");
  auto out_1d = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, op_name}, flat_2d, int64_t{-1}, false);
  std::vector<int64_t> out_dims;
  std::vector<int64_t> out_strides;
  out_dims.reserve(ndim);
  out_strides.reserve(ndim);
  for (int64_t i = 0; i < ndim; ++i) {
    if (i == actual_dim) {
      if (keep_dim) {
        out_dims.push_back(1);
        out_strides.push_back(1);
      }
    } else {
      out_dims.push_back(input->Dims()[i]);
      out_strides.push_back(input->Dims()[i] > 1 ? input->Strides()[i] / k : 1);
    }
  }
  return std::make_shared<Tensor>(out_1d->Storage(), out_1d->StorageOffset(),
                                  std::move(out_dims), std::move(out_strides),
                                  out_1d->Dtype());
}
}  // namespace
std::vector<std::shared_ptr<Tensor>> Mean::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  if (auto fast = TryInnerContiguousCompactReduction("MeanForward", input, dim_,
                                                     keep_dim_)) {
    return {fast};
  }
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
  if (auto fast = TryInnerContiguousCompactReduction("SumForward", input, dim_,
                                                     keep_dim_)) {
    return {fast};
  }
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
  if (auto fast = TryInnerContiguousCompactReduction("MaxForward", input, dim_,
                                                     keep_dim_)) {
    return {fast};
  }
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
  if (auto fast = TryInnerContiguousCompactReduction("MinForward", input, dim_,
                                                     keep_dim_)) {
    return {fast};
  }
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
