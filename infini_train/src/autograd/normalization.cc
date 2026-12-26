#include "infini_train/include/autograd/normalization.h"

#include <tuple>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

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
  // Apply leaves this empty when no backward context is being recorded.
  if (ctx_.needs_input_grad().empty()) return;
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
  auto grad_output = grad_outputs[0];
  if (grad_output->Dtype() != input->Dtype())
    grad_output = std::make_shared<Tensor>(grad_output->To(input->Dtype()));

  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormBackward"}, input, weight, bias, mean, rstd,
              grad_output);
  return {grad_input, grad_weight, grad_bias};
}

std::vector<std::shared_ptr<Tensor>> RMSNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 2);
  const auto device = inputs[0]->GetDevice().type();
  auto [output, stats] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "RMSNormForward"}, inputs[0], inputs[1], eps_);
  return {output, stats};
}

void RMSNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  const auto &needs = ctx_.needs_input_grad();
  if (needs.empty()) return;
  ctx_.MarkNonDifferentiable({outputs[1]});
  if (needs[0] || needs[1])
    ctx_.SaveForBackward({inputs[0], inputs[1], outputs[1]});
}

std::vector<std::shared_ptr<Tensor>> RMSNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 3);
  const auto &needs = ctx_.needs_input_grad();
  const auto &input = saved[0];
  auto dy = grad_outputs.at(0);
  if (dy->Dtype() != input->Dtype())
    dy = std::make_shared<Tensor>(dy->To(input->Dtype()));
  auto [dx, dw] =
      Dispatcher::Instance()
          .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {input->GetDevice().type(), "RMSNormBackward"}, input, saved[1],
              saved[2], dy, static_cast<bool>(needs[0]),
              static_cast<bool>(needs[1]));
  return {dx, dw};
}
}  // namespace infini_train::autograd
