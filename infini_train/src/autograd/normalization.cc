#include "infini_train/include/autograd/normalization.h"

#include <memory>
#include <tuple>
#include <utility>
#include <vector>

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

BatchNorm2d::BatchNorm2d(std::shared_ptr<Tensor> running_mean,
                         std::shared_ptr<Tensor> running_var, bool training,
                         float momentum, float eps)
    : Function(kType),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      training_(training),
      momentum_(momentum),
      eps_(eps) {
  CHECK_GT(eps_, 0.0f);
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 1 || input_tensors.size() == 3);
  CHECK_NE(input_tensors[0], nullptr);
  auto input = input_tensors[0]->IsContiguous()
                   ? input_tensors[0]
                   : input_tensors[0]->Contiguous();
  std::shared_ptr<Tensor> weight = nullptr;
  std::shared_ptr<Tensor> bias = nullptr;
  if (input_tensors.size() == 3) {
    if (input_tensors[1] != nullptr) {
      weight = input_tensors[1]->IsContiguous()
                   ? input_tensors[1]
                   : input_tensors[1]->Contiguous();
    }
    if (input_tensors[2] != nullptr) {
      bias = input_tensors[2]->IsContiguous() ? input_tensors[2]
                                              : input_tensors[2]->Contiguous();
    }
  }

  const auto device = input->GetDevice().type();
  auto [output, save_mean, save_invstd, cudnn_bn_mode] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, int>>(
              {device, "BatchNorm2dForward"}, input, weight, bias,
              running_mean_, running_var_, static_cast<bool>(training_),
              static_cast<float>(momentum_), static_cast<float>(eps_));
  forward_cudnn_bn_mode_ = cudnn_bn_mode;
  return {output, save_mean, save_invstd};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  input_arity_ = input_tensors.size();
  has_weight_ = (input_tensors.size() >= 2 && input_tensors[1] != nullptr);
  has_bias_ = (input_tensors.size() >= 3 && input_tensors[2] != nullptr);

  auto input = input_tensors[0]->IsContiguous()
                   ? input_tensors[0]
                   : input_tensors[0]->Contiguous();
  std::shared_ptr<Tensor> weight = nullptr;
  if (has_weight_) {
    weight = input_tensors[1]->IsContiguous() ? input_tensors[1]
                                              : input_tensors[1]->Contiguous();
  }
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  ctx_.SaveForBackward({input, weight, save_mean, save_invstd});
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 4);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &save_mean = saved_tensors[2];
  const auto &save_invstd = saved_tensors[3];
  CHECK_GE(grad_outputs.size(), 1);
  CHECK_NE(grad_outputs[0], nullptr);
  auto grad_output = grad_outputs[0]->IsContiguous()
                         ? grad_outputs[0]
                         : grad_outputs[0]->Contiguous();

  const auto &needs = ctx_.needs_input_grad();
  const bool need_input_grad = needs.empty() || needs[0];
  const bool need_weight_grad = has_weight_ && (needs.size() <= 1 || needs[1]);
  const bool need_bias_grad = has_bias_ && (needs.size() <= 2 || needs[2]);

  const auto device = grad_output->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias, bwd_mode] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, int>>(
              {device, "BatchNorm2dBackward"}, input, grad_output, weight,
              save_mean, save_invstd, static_cast<bool>(training_),
              static_cast<bool>(need_input_grad),
              static_cast<bool>(need_weight_grad),
              static_cast<bool>(need_bias_grad), static_cast<float>(eps_),
              static_cast<int>(forward_cudnn_bn_mode_));
  (void)bwd_mode;

  if (input_arity_ == 3) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input};
}

}  // namespace infini_train::autograd
