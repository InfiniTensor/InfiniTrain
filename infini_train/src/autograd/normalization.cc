#include "infini_train/include/autograd/normalization.h"

#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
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
                         std::shared_ptr<Tensor> running_var,
                         std::shared_ptr<Tensor> num_batches_tracked,
                         bool training, float momentum, float eps,
                         int64_t num_features)
    : Function(kType),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      num_batches_tracked_(std::move(num_batches_tracked)),
      training_(training),
      momentum_(momentum),
      eps_(eps),
      num_features_(num_features) {}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 1u || input_tensors.size() == 3u)
      << "BatchNorm2d expects 1 (non-affine) or 3 (affine) inputs, got "
      << input_tensors.size();
  const auto &input = input_tensors[0];
  CHECK(input != nullptr) << "BatchNorm2d: input must not be null";
  CHECK(input->IsContiguous()) << "BatchNorm2d requires contiguous 4D input";

  const bool has_affine = (input_tensors.size() == 3u);
  const std::shared_ptr<Tensor> weight =
      has_affine ? input_tensors[1] : nullptr;
  const std::shared_ptr<Tensor> bias = has_affine ? input_tensors[2] : nullptr;

  nn::ValidateBatchNorm2dArgs(input, weight, bias, running_mean_, running_var_,
                              training_, eps_, num_features_,
                              num_batches_tracked_);

  const auto device = input->GetDevice().type();
  auto [output, save_mean, save_invstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dForward"}, input, weight, bias,
              running_mean_, running_var_, num_batches_tracked_, training_,
              momentum_, eps_);
  return {output, save_mean, save_invstd};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK(input_tensors.size() == 1u || input_tensors.size() == 3u);
  CHECK_EQ(output_tensors.size(), 3u);
  has_affine_ = (input_tensors.size() == 3u);

  const auto &needs_grad = ctx_.needs_input_grad();
  need_grad_input_ = !needs_grad.empty() && needs_grad[0];
  need_grad_weight_ = has_affine_ && needs_grad.size() > 1u && needs_grad[1];
  need_grad_bias_ = has_affine_ && needs_grad.size() > 2u && needs_grad[2];

  const auto &input = input_tensors[0];
  const std::shared_ptr<Tensor> weight =
      has_affine_ ? input_tensors[1] : nullptr;
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];

  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  // Eval-mode grad_input depends only on running stats and weight, so input is
  // saved only when training or when grad_weight is needed.
  const std::shared_ptr<Tensor> saved_input =
      (training_ || need_grad_weight_) ? input : nullptr;
  ctx_.SaveForBackward({saved_input, weight, save_mean, save_invstd});
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 4u);
  CHECK_GE(grad_outputs.size(), 1u);

  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &save_mean = saved_tensors[2];
  const auto &save_invstd = saved_tensors[3];
  const auto &grad_output = grad_outputs[0];

  const auto device = grad_output->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dBackward"}, grad_output, input, weight,
              save_mean, save_invstd, running_mean_, running_var_, training_,
              eps_, need_grad_input_, need_grad_weight_, need_grad_bias_);

  if (has_affine_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input};
}
}  // namespace infini_train::autograd
