#include "infini_train/include/autograd/normalization.h"

#include <memory>
#include <ostream>
#include <tuple>
#include <utility>

#include "glog/logging.h"

#ifdef USE_CUDNN_VISION
#include <cstdint>

#include "infini_train/include/datatype.h"
#endif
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
                         bool training, bool track_running_stats,
                         float momentum, double eps, int activation)
    : Function(kType),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      num_batches_tracked_(std::move(num_batches_tracked)),
      training_(training),
      track_running_stats_(track_running_stats),
      momentum_(momentum),
      eps_(eps),
      activation_(activation) {}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 1U || input_tensors.size() == 3U)
      << "BatchNorm2d expects 1 (non-affine) or 3 (affine) input tensors";
  auto input = nn::vision::EnsureContiguous(input_tensors[0]);
  std::shared_ptr<Tensor> weight =
      input_tensors.size() == 3U
          ? nn::vision::EnsureContiguous(input_tensors[1])
          : nullptr;
  std::shared_ptr<Tensor> bias =
      input_tensors.size() == 3U
          ? nn::vision::EnsureContiguous(input_tensors[2])
          : nullptr;

  const bool use_batch_stats = training_ || !track_running_stats_;
  const bool update_running_stats = training_ && track_running_stats_;

  auto device = input->GetDevice().type();
  if (activation_ != 0) {
    auto [output, save_mean, save_invstd] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dActForward"}, input, weight, bias,
                running_mean_, running_var_, num_batches_tracked_,
                use_batch_stats, update_running_stats, momentum_, eps_,
                activation_);
    return {output, save_mean, save_invstd};
  }
  auto [output, save_mean, save_invstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dForward"}, input, weight, bias,
              running_mean_, running_var_, num_batches_tracked_,
              use_batch_stats, update_running_stats, momentum_, eps_);
  return {output, save_mean, save_invstd};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3U);
  has_affine_ = input_tensors.size() == 3U;
  const auto &input = input_tensors[0];
  std::shared_ptr<Tensor> weight = has_affine_ ? input_tensors[1] : nullptr;
  std::shared_ptr<Tensor> bias = has_affine_ ? input_tensors[2] : nullptr;
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  if (activation_ != 0) {
    ctx_.SaveForBackward({input, weight, bias, save_mean, save_invstd});
  } else {
    ctx_.SaveForBackward({input, weight, save_mean, save_invstd});
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_GE(grad_outputs.size(), 1U);
  auto grad_output = nn::vision::EnsureContiguous(grad_outputs[0]);
  const bool use_batch_stats = training_ || !track_running_stats_;

  if (activation_ != 0) {
    CHECK_EQ(saved_tensors.size(), 5U);
    auto input = nn::vision::EnsureContiguous(saved_tensors[0]);
    std::shared_ptr<Tensor> weight =
        saved_tensors[1] != nullptr
            ? nn::vision::EnsureContiguous(saved_tensors[1])
            : nullptr;
    std::shared_ptr<Tensor> bias =
        saved_tensors[2] != nullptr
            ? nn::vision::EnsureContiguous(saved_tensors[2])
            : nullptr;
    const auto &save_mean = saved_tensors[3];
    const auto &save_invstd = saved_tensors[4];
    auto device = input->GetDevice().type();
    auto [grad_input, grad_weight, grad_bias] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dActBackward"}, grad_output, input, weight,
                bias, save_mean, save_invstd, use_batch_stats, activation_);
    if (has_affine_) {
      return {grad_input, grad_weight, grad_bias};
    }
    return {grad_input};
  }

  CHECK_EQ(saved_tensors.size(), 4U);
  auto input = nn::vision::EnsureContiguous(saved_tensors[0]);
  std::shared_ptr<Tensor> weight =
      saved_tensors[1] != nullptr
          ? nn::vision::EnsureContiguous(saved_tensors[1])
          : nullptr;
  const auto &save_mean = saved_tensors[2];
  const auto &save_invstd = saved_tensors[3];

  auto device = input->GetDevice().type();
#ifdef USE_CUDNN_VISION
  if (nn::vision::GetCudnnVisionMode() ==
          nn::vision::CudnnVisionMode::kDeterministic &&
      input->GetDevice().IsCUDA() && training_ && track_running_stats_ &&
      has_affine_ && input->Dtype() == DataType::kFLOAT32 &&
      input->NumElements() > weight->NumElements() &&
      input->NumElements() <= INT32_MAX) {
    auto [dx, dw, db] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "CudnnBatchNorm2dBackward"}, grad_output, input,
                weight, save_mean, save_invstd, static_cast<float>(eps_));
    return {dx, dw, db};
  }
#endif
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dBackward"}, grad_output, input, weight,
              save_mean, save_invstd, use_batch_stats);
  if (has_affine_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input};
}
}  // namespace infini_train::autograd
