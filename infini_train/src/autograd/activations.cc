#include "infini_train/include/autograd/activations.h"

#include <stdexcept>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Sigmoid::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SigmoidForward"}, input)};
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
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SigmoidBackward"}, output, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  if (input_tensors.size() != 1 || !input_tensors[0]) {
    throw std::invalid_argument("SwiGLU expects one input");
  }
  const auto &input = input_tensors[0];
  if (input->Dims().empty() || input->Dims().back() % 2 != 0) {
    throw std::invalid_argument("SwiGLU expects an even last dimension");
  }

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SwiGLUForward"}, input)};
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
  if (grad_outputs.size() != 1) {
    throw std::invalid_argument("SwiGLU backward expects one gradient");
  }
  const auto &input = saved_tensors[0];
  const auto grad_output = grad_outputs[0];
  if (!grad_output || input->GetDevice() != grad_output->GetDevice()) {
    throw std::invalid_argument(
        "SwiGLU backward expects input and grad_output on the same device");
  }

  auto expected = input->Dims();
  expected.back() /= 2;
  if (grad_output->Dims() != expected) {
    throw std::invalid_argument("SwiGLU backward gradient shape mismatch");
  }

  auto device = input->GetDevice().type();
  auto &dispatcher = Dispatcher::Instance();
  if (input->Dtype() == grad_output->Dtype() && input->IsContiguous() &&
      input->StorageOffset() == 0 && input->Storage() != nullptr &&
      input->SizeInBytes() == input->Storage()->Size() &&
      !LayoutConfig::Forced() && !LayoutConfig::LegacyViews() &&
      LayoutConfig::InPlaceActivationBackward() &&
      CanReuseSavedInput(grad_outputs, 0, input) &&
      dispatcher.HasKernel({device, "SwiGLUBackwardInPlace"})) {
    const auto &kernel =
        dispatcher.GetKernel({device, "SwiGLUBackwardInPlace"});
    const auto &caps = kernel.Capabilities();
    if (caps.MutatesArgument(0) && caps.SupportsDtype(input->Dtype()) &&
        caps.SupportsDtype(grad_output->Dtype())) {
      auto scratch = input->Detach();
      ReleaseBackwardInputs(grad_outputs);
      saved_tensors.clear();
      return {kernel.Call<std::shared_ptr<Tensor>>(scratch, grad_output)};
    }
  }
  return {dispatcher.Call<std::shared_ptr<Tensor>>({device, "SwiGLUBackward"},
                                                   input, grad_output)};
}
}  // namespace infini_train::autograd
