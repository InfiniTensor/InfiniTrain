#include "infini_train/include/autograd/normalization.h"

#include <cstdlib>
#include <string_view>
#include <tuple>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/view_mode.h"

#include "infini_train/src/autograd/cuda_options.h"

namespace infini_train::autograd {
namespace {
bool UseMacaNorm() {
  static const bool enabled = [] {
    const char *value = std::getenv("INFINITRAIN_MACA_RMSNORM");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

const char *RmsForwardName(Device device) {
  return device.IsPrivateUse1() ? "MacaStridedRMSNormForward"
                                : "StridedRMSNormForward";
}

const char *RmsBackwardName(Device device) {
  return device.IsPrivateUse1() ? "MacaStridedRMSNormBackward"
                                : "StridedRMSNormBackward";
}
}  // namespace

StridedRMSNorm::StridedRMSNorm(float eps) : Function(kType), eps_(eps) {}

bool StridedRMSNorm::Supports(const Tensor &input, const Tensor &weight) {
  static const bool enabled = ReadCudaOption("INFINITRAIN_CUDA_RMSNORM");
  const auto device = input.GetDevice();
  const auto &shape = input.Dims();
  return ((device.IsCUDA() && enabled) ||
          (device.IsPrivateUse1() && UseMacaNorm())) &&
         device == weight.GetDevice() && IsStridedViewMode() &&
         input.Dtype() == DataType::kFLOAT32 &&
         weight.Dtype() == DataType::kFLOAT32 && input.NumElements() != 0 &&
         !shape.empty() && shape.size() <= kMaxRank &&
         weight.Dims().size() == 1 && weight.Dims()[0] == shape.back() &&
         Dispatcher::Instance().HasKernel(
             {device.type(), RmsForwardName(device)}) &&
         Dispatcher::Instance().HasKernel(
             {device.type(), RmsBackwardName(device)});
}

std::vector<std::shared_ptr<Tensor>> StridedRMSNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 2);
  using Pair = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  const auto device = inputs[0]->GetDevice();
  const auto [output, mean_eps] = Dispatcher::Instance().Call<Pair>(
      {device.type(), RmsForwardName(device)}, inputs[0], inputs[1], eps_);
  return {output, mean_eps};
}

void StridedRMSNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  ctx_.MarkNonDifferentiable({outputs[1]});
  ctx_.SaveForBackward({inputs[0], inputs[1], outputs[1]});
}

std::vector<std::shared_ptr<Tensor>> StridedRMSNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 3);
  const auto device = saved[0]->GetDevice();
  auto dy = grad_outputs.at(0);
  CHECK(dy);
  if (dy->Dtype() != DataType::kFLOAT32) {
    dy = std::make_shared<Tensor>(dy->To(DataType::kFLOAT32));
  }
  using Pair = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  const auto [dx, dw] = Dispatcher::Instance().Call<Pair>(
      {device.type(), RmsBackwardName(device)}, saved[0], saved[1], saved[2],
      dy);
  return {dx, dw};
}

std::vector<std::shared_ptr<Tensor>> LayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];

  auto device = input->GetDevice().type();
  auto [output, mean, rstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormForward"}, input, weight, bias, eps_);
  return {output, mean, rstd};
}

void LayerNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];
  const auto &mean = output_tensors[1];
  const auto &rstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({mean, rstd});
  ctx_.SaveForBackward({input, weight, bias, mean, rstd});
}

std::vector<std::shared_ptr<Tensor>> LayerNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 5);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &bias = saved_tensors[2];
  const auto &mean = saved_tensors[3];
  const auto &rstd = saved_tensors[4];
  CHECK_GE(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormBackward"}, input, weight, bias, mean, rstd,
              grad_output);
  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::autograd
