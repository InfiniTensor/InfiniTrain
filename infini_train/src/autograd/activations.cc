#include "infini_train/include/autograd/activations.h"

#include <cstdlib>
#include <ostream>
#include <string>
#include <string_view>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/autograd/cuda_options.h"
#include "infini_train/src/autograd/tensor_observers.h"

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
  static const bool fused_maca = [] {
    const auto *flag = std::getenv("INFINITRAIN_MACA_FUSED_GELU");
    return flag && std::string_view(flag) == "1";
  }();
  const bool supported =
      (device == Device::DeviceType::kCUDA && enabled) ||
      (input.GetDevice().IsPrivateUse1() && fused_maca &&
       core::GetPrivateUse1BackendName() == "maca" && !HasTensorObservers() &&
       !input.pre_accumulate_grad_hook() &&
       !input.post_accumulate_grad_hook() &&
       utils::PrecisionCheckEnv::Instance().GetConfig().level ==
           utils::PrecisionCheckLevel::kOff);
  if (!supported || !IsStridedViewMode() || !input.IsContiguous()) {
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

namespace {
bool PackedSwiGLU(const Tensor &x) {
  static const bool active = [] {
    const auto *value = std::getenv("INFINITRAIN_MACA_PACKED_SWIGLU");
    return value && std::string_view(value) == "1";
  }();
  if (!active || !x.GetDevice().IsPrivateUse1() || !IsStridedViewMode() ||
      !x.IsContiguous() || x.Dtype() != DataType::kBFLOAT16 ||
      x.Dims().empty() || x.Dims().back() <= 0 || x.Dims().back() % 2 ||
      !x.NumElements() || core::GetPrivateUse1BackendName() != "maca")
    return false;
  const auto kind = x.GetDevice().type();
  return Dispatcher::Instance().HasKernel({kind, "MacaPackedSwiGLUForward"}) &&
         Dispatcher::Instance().HasKernel({kind, "MacaPackedSwiGLUBackward"});
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> SwiGLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_GT(input->Dims().size(), 0);
  CHECK_EQ(input->Dims().back() % 2, 0)
      << "SwiGLU expects an even last dimension";

  auto device = input->GetDevice().type();
  if (PackedSwiGLU(*input))
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "MacaPackedSwiGLUForward"}, input)};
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
  // Only a unique bias-free BF16 linear consumer may receive the rounded
  // gradient. Other consumers, branches and hooks still observe FP32.
  if (PackedSwiGLU(*input) && grad_output->Dtype() == DataType::kFLOAT32 &&
      grad_output->GetDevice() == input->GetDevice() &&
      grad_output->IsContiguous() &&
      Linear::CanFuseBfloat16Cast(ExclusiveGradientDestination(0)))
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "MacaPackedSwiGLUBackward"}, input, grad_output)};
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
