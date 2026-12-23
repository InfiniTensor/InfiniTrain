#include "infini_train/include/autograd/no_op.h"

#include "glog/logging.h"

#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  if (core::ForceLegacyView() && input->IsContiguous()) {
    const auto target_dims =
        Tensor::InferViewShape(input->NumElements(), output_dims_);
    auto device = input->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "NoOpForward"}, input, target_dims)};
  }

  return {Tensor::MakeViewNoGrad(input, output_dims_)};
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

  if (core::ForceLegacyView() && grad_output->IsContiguous()) {
    auto device = grad_output->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "NoOpBackward"}, input_dims_, grad_output)};
  }

  if (!Tensor::ComputeViewStrides(grad_output->Dims(), grad_output->Strides(),
                                  input_dims_)
           .has_value()) {
    grad_output = core::EnsureContiguous(
        grad_output, "NoOpBackward", "view_backward_incompatible_stride");
  }
  return {Tensor::MakeViewNoGrad(grad_output, input_dims_)};
}

bool NoOp::AcceptsNonContiguousInputs(Device::DeviceType) const {
  return !core::ForceLegacyView();
}

bool NoOp::AcceptsNonContiguousGradOutputs(Device::DeviceType) const {
  return !core::ForceLegacyView();
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto device_type = input->GetDevice().type();
  CHECK(Dispatcher::Instance().HasKernel({device_type, "Contiguous"}))
      << "Backend " << input->GetDevice().ToString()
      << " does not register a 'Contiguous' kernel; refusing silent "
         "non-contiguous fallback (see ISS-001).";
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device_type, "Contiguous"}, input)};
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return {grad_outputs[0]};
}

}  // namespace infini_train::autograd
