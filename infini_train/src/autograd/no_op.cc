#include "infini_train/include/autograd/no_op.h"

#include <optional>
#include <ostream>
#include <string>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  const auto target_dims = InferViewShape(input->Dims(), output_dims_);
  const auto new_strides =
      ComputeViewStrides(input->Dims(), input->Strides(), target_dims);
  CHECK(new_strides.has_value())
      << "View size is not compatible with input tensor's size and stride "
         "(at least one dimension spans across two contiguous subspaces). "
         "Use Reshape() or Contiguous()->View() instead. input_dims="
      << FormatInt64Vector(input->Dims())
      << ", input_strides=" << FormatInt64Vector(input->Strides())
      << ", requested_dims=" << FormatInt64Vector(target_dims);

  StrideFeedback::Instance().RecordZeroCopyHit("View");
  return {input->AsStrided(target_dims, *new_strides)};
}

void NoOp::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> NoOp::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  const auto grad_strides = ComputeViewStrides(
      grad_output->Dims(), grad_output->Strides(), input_dims_);
  if (grad_strides.has_value()) {
    StrideFeedback::Instance().RecordZeroCopyHit("ViewBackward");
    return {grad_output->AsStrided(input_dims_, *grad_strides)};
  }

  auto contig_grad = grad_output->EnsureContiguous(
      "ViewBackward", FallbackReason::kUnadaptedOp,
      "grad_output layout incompatible with input_dims");
  return {contig_grad->AsStrided(input_dims_,
                                 ComputeContiguousStrides(input_dims_))};
}

std::vector<std::shared_ptr<Tensor>> NoOp::BackwardForEngine(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  const auto grad_strides = ComputeViewStrides(
      grad_output->Dims(), grad_output->Strides(), input_dims_);
  if (grad_strides.has_value()) {
    StrideFeedback::Instance().RecordZeroCopyHit("ViewBackward");
    return {grad_output->AsStrided(input_dims_, *grad_strides)};
  }

  if (!StrideFeedback::Instance().ForceContiguousFallback() &&
      ConsumerAcceptsReshapedGradInput(0, grad_output->Dims())) {
    StrideFeedback::Instance().RecordZeroCopyHit("ViewBackward");
    return {grad_output};
  }

  auto contig_grad = grad_output->EnsureContiguous(
      "ViewBackward", FallbackReason::kUnadaptedOp,
      "grad_output layout incompatible with input_dims");
  return {contig_grad->AsStrided(input_dims_,
                                 ComputeContiguousStrides(input_dims_))};
}

std::optional<DataType> NoOp::RequiredGradOutputDtype(int output_idx,
                                                      int depth) const {
  if (output_idx != 0) {
    return std::nullopt;
  }
  return ConsumerGradInputDtype(0, depth + 1);
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  if (input->IsContiguous()) {
    return {input};
  }
  auto device = input->GetDevice().type();
  if (Dispatcher::Instance().HasKernel({device, "Contiguous"})) {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Contiguous"}, input)};
  }
  return {input->EnsureContiguous("Contiguous", FallbackReason::kUnadaptedOp,
                                  "backend lacks Contiguous kernel")};
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {grad_outputs[0]};
}

std::optional<DataType> Contiguous::RequiredGradOutputDtype(int output_idx,
                                                            int depth) const {
  if (output_idx != 0) {
    return std::nullopt;
  }
  return ConsumerGradInputDtype(0, depth + 1);
}

}  // namespace infini_train::autograd
