#include "infini_train/include/autograd/softmax.h"

#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Softmax::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto input = input_tensors[0];

  auto device = input->GetDevice().type();
  const bool force_contig =
      StrideFeedback::Instance().ForceContiguousFallback();
  if ((device != Device::DeviceType::kCPU &&
       device != Device::DeviceType::kCUDA) ||
      force_contig) {
    input = input->EnsureContiguous(
        "SoftmaxForward", force_contig ? FallbackReason::kForcedByEnv
                                       : FallbackReason::kUnadaptedOp);
  } else if (!input->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit("SoftmaxForward");
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SoftmaxForward"}, input, dim_)};
}

void Softmax::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Softmax::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  auto output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  const bool force_contig =
      StrideFeedback::Instance().ForceContiguousFallback();
  if ((device != Device::DeviceType::kCPU &&
       device != Device::DeviceType::kCUDA) ||
      force_contig) {
    const auto reason = force_contig ? FallbackReason::kForcedByEnv
                                     : FallbackReason::kUnadaptedOp;
    grad_output = grad_output->EnsureContiguous("SoftmaxBackward", reason);
    output = output->EnsureContiguous("SoftmaxBackward", reason);
  } else if (!grad_output->IsContiguous() || !output->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit("SoftmaxBackward");
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SoftmaxBackward"}, grad_output, output, dim_)};
}

std::vector<std::shared_ptr<Tensor>> ScaledMaskedSoftmax::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 1 || input_tensors.size() == 2);
  auto input = input_tensors[0];
  std::shared_ptr<Tensor> mask =
      input_tensors.size() == 2 ? input_tensors[1] : nullptr;
  CHECK(!is_causal_ || !mask)
      << "ScaledMaskedSoftmax: is_causal cannot be combined with explicit mask";
  CHECK(!mask || !mask->requires_grad())
      << "ScaledMaskedSoftmax does not support gradients for mask";
  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    input = input->EnsureContiguous("ScaledMaskedSoftmaxForward",
                                    FallbackReason::kForcedByEnv);
    if (mask) {
      mask = mask->EnsureContiguous("ScaledMaskedSoftmaxForward",
                                    FallbackReason::kForcedByEnv);
    }
  } else if (mask && !mask->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit("ScaledMaskedSoftmaxForward");
  }
  const auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ScaledMaskedSoftmaxForward"}, input, mask, scale_, fill_value_,
      invert_mask_, is_causal_)};
}

void ScaledMaskedSoftmax::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  has_mask_ = input_tensors.size() == 2;
  std::shared_ptr<Tensor> mask =
      (!is_causal_ && has_mask_) ? input_tensors[1] : nullptr;
  ctx_.SaveForBackward({output_tensors[0], mask});
}

std::vector<std::shared_ptr<Tensor>> ScaledMaskedSoftmax::BackwardImpl(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
    std::optional<DataType> requested_out_dtype) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  CHECK_EQ(grad_outputs.size(), 1);
  auto output = saved[0];
  auto mask = saved[1];
  auto grad_output = grad_outputs[0];

  if (StrideFeedback::Instance().ForceContiguousFallback()) {
    grad_output = grad_output->EnsureContiguous("ScaledMaskedSoftmaxBackward",
                                                FallbackReason::kForcedByEnv);
    output = output->EnsureContiguous("ScaledMaskedSoftmaxBackward",
                                      FallbackReason::kForcedByEnv);
    if (mask) {
      mask = mask->EnsureContiguous("ScaledMaskedSoftmaxBackward",
                                    FallbackReason::kForcedByEnv);
    }
  } else if (mask && !mask->IsContiguous()) {
    StrideFeedback::Instance().RecordZeroCopyHit("ScaledMaskedSoftmaxBackward");
  }

  DataType out_dtype = PromoteDataTypes(grad_output->Dtype(), output->Dtype());
  if (requested_out_dtype.has_value() &&
      (*requested_out_dtype == DataType::kBFLOAT16 ||
       *requested_out_dtype == DataType::kFLOAT16)) {
    out_dtype = *requested_out_dtype;
  }
  const auto device = output->GetDevice().type();
  auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "ScaledMaskedSoftmaxBackward"}, grad_output, output, mask,
      scale_, invert_mask_, out_dtype, is_causal_);
  if (has_mask_) {
    return {grad_input, nullptr};
  }
  return {grad_input};
}

std::vector<std::shared_ptr<Tensor>> ScaledMaskedSoftmax::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, std::nullopt);
}

std::vector<std::shared_ptr<Tensor>> ScaledMaskedSoftmax::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return BackwardImpl(grad_outputs, ConsumerGradInputDtype(0));
}
}  // namespace infini_train::autograd
