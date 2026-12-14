#include "infini_train/include/autograd/normalization.h"

#include <tuple>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/vision_utils.h"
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

BatchNorm2d::BatchNorm2d(bool training, float momentum, float eps,
                         std::shared_ptr<Tensor> running_mean,
                         std::shared_ptr<Tensor> running_var,
                         std::shared_ptr<Tensor> num_batches_tracked,
                         int32_t act_type, bool has_add)
    : Function(kType),
      training_(training),
      momentum_(momentum),
      eps_(eps),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      num_batches_tracked_(std::move(num_batches_tracked)),
      act_type_(act_type),
      has_add_(has_add) {}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  const auto input = EnsureContiguousNCHW(input_tensors[0], "BatchNorm2d");
  auto device = input->GetDevice().type();
  if (!has_add_) {
    CHECK(input_tensors.size() == 1 || input_tensors.size() == 3);
    const std::shared_ptr<Tensor> weight =
        input_tensors.size() == 3 ? input_tensors[1] : nullptr;
    const std::shared_ptr<Tensor> bias =
        input_tensors.size() == 3 ? input_tensors[2] : nullptr;
    auto [output, save_mean, save_invstd] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dForward"}, input, weight, bias,
                running_mean_, running_var_, num_batches_tracked_, training_,
                momentum_, eps_, act_type_);
    return {output, save_mean, save_invstd};
  }

  CHECK(input_tensors.size() == 2 || input_tensors.size() == 4);
  auto add_input = EnsureContiguousNCHW(input_tensors[1], "BatchNorm2dAdd");
  if (add_input->Dtype() != input->Dtype()) {
    add_input = std::make_shared<Tensor>(add_input->To(input->Dtype()));
  }
  const std::shared_ptr<Tensor> weight =
      input_tensors.size() == 4 ? input_tensors[2] : nullptr;
  const std::shared_ptr<Tensor> bias =
      input_tensors.size() == 4 ? input_tensors[3] : nullptr;
  auto [output, save_mean, save_invstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dAddForward"}, input, add_input, weight, bias,
              running_mean_, running_var_, num_batches_tracked_, training_,
              momentum_, eps_, act_type_);
  return {output, save_mean, save_invstd};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  if (!has_add_) {
    affine_ = input_tensors.size() == 3;
    const std::shared_ptr<Tensor> weight = affine_ ? input_tensors[1] : nullptr;
    const std::shared_ptr<Tensor> bias = affine_ ? input_tensors[2] : nullptr;
    ctx_.SaveForBackward({input, weight, bias, save_mean, save_invstd});
    return;
  }
  affine_ = input_tensors.size() == 4;
  const std::shared_ptr<Tensor> weight = affine_ ? input_tensors[2] : nullptr;
  const std::shared_ptr<Tensor> bias = affine_ ? input_tensors[3] : nullptr;
  if (act_type_ == 0) {
    ctx_.SaveForBackward({input, weight, bias, save_mean, save_invstd});
  } else {
    ctx_.SaveForBackward(
        {input, weight, bias, save_mean, save_invstd, output_tensors[0]});
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &bias = saved_tensors[2];
  const auto &save_mean = saved_tensors[3];
  const auto &save_invstd = saved_tensors[4];
  CHECK_GE(grad_outputs.size(), 1);
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "BatchNorm2dBackward");

  auto device = input->GetDevice().type();
  if (!has_add_) {
    CHECK_EQ(saved_tensors.size(), 5);
    auto [grad_input, grad_weight, grad_bias] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dBackward"}, input, weight, bias, save_mean,
                save_invstd, grad_output, training_, eps_, act_type_);
    if (affine_) {
      return {grad_input, grad_weight, grad_bias};
    }
    return {grad_input};
  }

  const bool need_grad_add =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
  if (act_type_ == 0) {
    CHECK_EQ(saved_tensors.size(), 5);
    auto [grad_input, grad_weight, grad_bias] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device, "BatchNorm2dBackward"}, input, weight, bias, save_mean,
                save_invstd, grad_output, training_, eps_, 0);
    const std::shared_ptr<Tensor> grad_add =
        need_grad_add ? grad_output : nullptr;
    if (affine_) {
      return {grad_input, grad_add, grad_weight, grad_bias};
    }
    return {grad_input, grad_add};
  }

  CHECK_EQ(saved_tensors.size(), 6);
  const auto &output = saved_tensors[5];
  auto [grad_input, grad_add, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dAddActBackward"}, input, output, weight,
              bias, save_mean, save_invstd, grad_output, training_, eps_,
              act_type_, need_grad_add);
  if (affine_) {
    return {grad_input, grad_add, grad_weight, grad_bias};
  }
  return {grad_input, grad_add};
}
}  // namespace infini_train::autograd
