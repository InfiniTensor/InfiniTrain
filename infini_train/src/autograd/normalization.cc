#include "infini_train/include/autograd/normalization.h"

#include <cstdint>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/layout_utils.h"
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
                         float momentum, float eps, BatchNormAct act)
    : Function(kType),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      training_(training),
      momentum_(momentum),
      eps_(eps),
      act_(act) {}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 1U || input_tensors.size() == 3U);
  auto input = nn::EnsureContiguous(input_tensors[0]);
  const auto shape = nn::ValidateNCHW(input, "BatchNorm2d");
  const int64_t channels = shape.c;
  const auto &weight = input_tensors.size() == 3U ? input_tensors[1] : nullptr;
  const auto &bias = input_tensors.size() == 3U ? input_tensors[2] : nullptr;

  auto validate_channel_tensor = [&](const std::shared_ptr<Tensor> &t,
                                     const char *name) {
    if (t == nullptr) {
      return;
    }
    CHECK_EQ(t->Dims().size(), 1U)
        << "BatchNorm2d " << name
        << " must be 1D, got ndim=" << t->Dims().size();
    CHECK_EQ(t->Dims()[0], channels)
        << "BatchNorm2d " << name << " length mismatch: expected " << channels
        << " channels, got " << t->Dims()[0];
  };
  validate_channel_tensor(running_mean_, "running_mean");
  validate_channel_tensor(running_var_, "running_var");
  validate_channel_tensor(weight, "weight");
  validate_channel_tensor(bias, "bias");
  if (!training_) {
    CHECK(running_mean_ != nullptr && running_var_ != nullptr)
        << "BatchNorm2d eval mode requires running_mean and running_var";
  }

  auto device = input->GetDevice().type();
  if (act_ != BatchNormAct::kNone) {
    auto [output, save_mean, save_invstd] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dActForward"}, input, weight, bias,
                running_mean_, running_var_, training_, momentum_, eps_,
                static_cast<int>(act_));
    return {output, save_mean, save_invstd};
  }
  auto [output, save_mean, save_invstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dForward"}, input, weight, bias,
              running_mean_, running_var_, training_, momentum_, eps_);
  return {output, save_mean, save_invstd};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3U);
  affine_ = (input_tensors.size() == 3U);
  auto input = nn::EnsureContiguous(input_tensors[0]);
  const auto &weight = affine_ ? input_tensors[1] : nullptr;
  const auto &bias = affine_ ? input_tensors[2] : nullptr;
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  if (act_ != BatchNormAct::kNone) {
    ctx_.SaveForBackward({input, weight, bias, save_mean, save_invstd});
  } else {
    ctx_.SaveForBackward({input, weight, save_mean, save_invstd});
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_GE(grad_outputs.size(), 1U);
  auto grad_output = nn::EnsureContiguous(grad_outputs[0]);

  if (act_ != BatchNormAct::kNone) {
    CHECK_EQ(saved.size(), 5U);
    const auto &input = saved[0];
    CHECK(grad_output->Dims() == input->Dims())
        << "BatchNorm2d backward grad_output shape mismatch";
    const auto &weight = saved[1];
    const auto &bias = saved[2];
    const auto &save_mean = saved[3];
    const auto &save_invstd = saved[4];
    auto device = input->GetDevice().type();
    auto [grad_input, grad_weight, grad_bias] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dActBackward"}, grad_output, input, weight,
                bias, save_mean, save_invstd, training_,
                static_cast<int>(act_));
    if (affine_) {
      return {grad_input, grad_weight, grad_bias};
    }
    return {grad_input};
  }

  CHECK_EQ(saved.size(), 4U);
  const auto &input = saved[0];
  CHECK(grad_output->Dims() == input->Dims())
      << "BatchNorm2d backward grad_output shape mismatch";
  const auto &weight = saved[1];
  const auto &save_mean = saved[2];
  const auto &save_invstd = saved[3];

  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dBackward"}, grad_output, input, weight,
              save_mean, save_invstd, training_);
  if (affine_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input};
}
}  // namespace infini_train::autograd
