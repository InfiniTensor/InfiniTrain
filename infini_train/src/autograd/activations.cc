#include "infini_train/include/autograd/activations.h"

#include <stdint.h>

#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

namespace infini_train::autograd {
namespace {
std::shared_ptr<Tensor> EnsureContiguousAct(
    const std::shared_ptr<Tensor> &tensor, const char *op_name,
    const char *role) {
  return FeedbackManager::Instance().EnsureContiguous(
      tensor, op_name, role, FallbackReason::kKernelNotStrideAware,
      "Activation kernel requires contiguous tensor");
}
}  // namespace
std::vector<std::shared_ptr<Tensor>> Sigmoid::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  if (device == Device::DeviceType::kPrivateUse1 && !input->IsContiguous() &&
      input->Impl()->IsCompactPermutation()) {
    const int64_t numel = static_cast<int64_t>(input->NumElements());
    auto flat_in = std::make_shared<Tensor>(
        input->Storage(), input->StorageOffset(), std::vector<int64_t>{numel},
        std::vector<int64_t>{1}, input->Dtype());
    FeedbackManager::Instance().RecordNativeStride(
        "SigmoidForward", device, *input, "input",
        "Layout-preserving compact-permutation SigmoidForward");
    auto flat_out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SigmoidForward"}, flat_in);
    return {std::make_shared<Tensor>(flat_out->Storage(),
                                     flat_out->StorageOffset(), input->Dims(),
                                     input->Strides(), flat_out->Dtype())};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SigmoidForward"},
      EnsureContiguousAct(input, "SigmoidForward", "input"))};
}

void Sigmoid::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Sigmoid::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  if (device == Device::DeviceType::kPrivateUse1 &&
      (!output->IsContiguous() || !grad_output->IsContiguous()) &&
      output->Dims() == grad_output->Dims() &&
      output->Strides() == grad_output->Strides() &&
      output->Impl()->IsCompactPermutation()) {
    const int64_t numel = static_cast<int64_t>(output->NumElements());
    auto flat_out = std::make_shared<Tensor>(
        output->Storage(), output->StorageOffset(), std::vector<int64_t>{numel},
        std::vector<int64_t>{1}, output->Dtype());
    auto flat_grad = std::make_shared<Tensor>(
        grad_output->Storage(), grad_output->StorageOffset(),
        std::vector<int64_t>{numel}, std::vector<int64_t>{1},
        grad_output->Dtype());
    FeedbackManager::Instance().RecordNativeStride(
        "SigmoidBackward", device, *output, "output",
        "Layout-preserving compact-permutation SigmoidBackward");
    auto flat_res = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SigmoidBackward"}, flat_out, flat_grad);
    return {std::make_shared<Tensor>(flat_res->Storage(),
                                     flat_res->StorageOffset(), output->Dims(),
                                     output->Strides(), flat_res->Dtype())};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SigmoidBackward"},
      EnsureContiguousAct(output, "SigmoidBackward", "output"),
      EnsureContiguousAct(grad_output, "SigmoidBackward", "grad_output"))};
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_GT(input->Dims().size(), 0);
  CHECK_EQ(input->Dims().back() % 2, 0)
      << "SwiGLU expects an even last dimension";

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SwiGLUForward"},
      EnsureContiguousAct(input, "SwiGLUForward", "input"))};
}

void SwiGLU::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({input_tensors[0]});
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SwiGLUBackward"},
      EnsureContiguousAct(input, "SwiGLUBackward", "input"),
      EnsureContiguousAct(grad_output, "SwiGLUBackward", "grad_output"))};
}
}  // namespace infini_train::autograd
