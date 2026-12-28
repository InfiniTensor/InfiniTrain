#include "infini_train/include/autograd/activations.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/autograd/cuda_options.h"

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

bool FusedNewGELU::Supports(const Tensor &input) {
  static const bool enabled = ReadCudaOption("INFINITRAIN_CUDA_FUSED_GELU");
  const auto device = input.GetDevice().type();
  if (!enabled || !IsStridedViewMode() || device != Device::DeviceType::kCUDA ||
      !input.IsContiguous()) {
    return false;
  }

  // Autocast promotes Pow and Tanh to FP32. Native BF16 follows a
  // different sequence of rounded operations and keeps the original graph.
  const auto ac = GetCurrentAutocastContext();
  const bool promoted = input.Dtype() == DataType::kBFLOAT16 && ac.enabled &&
                        ac.device_type == device &&
                        ac.autocast_dtype == DataType::kBFLOAT16;
  const auto &dispatcher = Dispatcher::Instance();
  return (input.Dtype() == DataType::kFLOAT32 || promoted) &&
         dispatcher.HasKernel({device, "NewGELUForward"}) &&
         dispatcher.HasKernel({device, "NewGELUBackward"});
}

std::vector<std::shared_ptr<Tensor>> FusedNewGELU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &x = inputs[0];
  CHECK(Supports(*x));
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {x->GetDevice().type(), "NewGELUForward"}, x)};
}

void FusedNewGELU::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({inputs[0]});
}

std::vector<std::shared_ptr<Tensor>> FusedNewGELU::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 1);
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &x = saved[0];
  const auto &dy = grad_outputs[0];
  CHECK(dy->GetDevice() == x->GetDevice());
  CHECK(dy->Dims() == x->Dims());
  // MulBackward promotes the upstream gradient to the saved operands'
  // common FP32 type, including when a BF16 branch supplies the gradient.
  auto grad = dy->Dtype() == DataType::kFLOAT32
                  ? dy
                  : std::make_shared<Tensor>(dy->To(DataType::kFLOAT32));
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {x->GetDevice().type(), "NewGELUBackward"}, x, grad)};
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
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  if (device == Device::DeviceType::kCUDA &&
      input->Dtype() == DataType::kBFLOAT16 &&
      grad_output->Dtype() == DataType::kFLOAT32 &&
      Linear::CanFuseBfloat16Cast(ExclusiveGradientDestination(0)) &&
      Dispatcher::Instance().HasKernel({device, "SwiGLUBackwardToBfloat16"})) {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SwiGLUBackwardToBfloat16"}, input, grad_output)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SwiGLUBackward"}, input, grad_output)};
}
}  // namespace infini_train::autograd
