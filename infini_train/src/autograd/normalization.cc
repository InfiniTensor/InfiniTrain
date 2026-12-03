#include "infini_train/include/autograd/normalization.h"

#include <ostream>
#include <tuple>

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

BatchNorm2d::BatchNorm2d(float eps, float momentum, bool training)
    : Function(kType), eps_(eps), momentum_(momentum), training_(training) {}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  // The five slots are a positional contract shared with the module and the
  // kernels: disabled entries must be nullptr instead of dropping the slot.
  CHECK_EQ(input_tensors.size(), 5)
      << "BatchNorm2d expects five inputs "
         "(input, weight, bias, running_mean, running_var); use nullptr for "
         "disabled entries.";
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];
  const auto &running_mean = input_tensors[3];
  const auto &running_var = input_tensors[4];
  CHECK(input != nullptr) << "BatchNorm2d input must not be null";
  CHECK_EQ(weight != nullptr, bias != nullptr)
      << "weight and bias must either both be present (affine = true) or both "
         "be nullptr (affine = false)";
  CHECK_EQ(running_mean != nullptr, running_var != nullptr)
      << "running_mean and running_var must either both be present "
         "(track_running_stats = true) or both be nullptr";
  CHECK(training_ || running_mean != nullptr)
      << "evaluation mode requires running_mean and running_var";

  auto device = input->GetDevice().type();
  auto outputs =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dForward"}, input, weight, bias, running_mean,
              running_var, training_, momentum_, eps_);
  return {std::get<0>(outputs), std::get<1>(outputs), std::get<2>(outputs)};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(input_tensors.size(), 5);
  CHECK_EQ(output_tensors.size(), 3);

  // Batch statistics are forward intermediates, not differentiable outputs.
  ctx_.MarkNonDifferentiable({output_tensors[1], output_tensors[2]});
  ctx_.SaveForBackward({input_tensors[0], input_tensors[1], input_tensors[2],
                        output_tensors[1], output_tensors[2]});
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 3);
  CHECK(grad_outputs[0] != nullptr)
      << "BatchNorm2d output gradient must not be null";

  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 5);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &bias = saved_tensors[2];
  const auto &save_mean = saved_tensors[3];
  const auto &save_invstd = saved_tensors[4];

  const auto &grad_output = grad_outputs[0];
  auto device = grad_output->GetDevice().type();
  auto grads =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dBackward"}, grad_output, input, weight, bias,
              save_mean, save_invstd, training_, eps_);

  // One gradient slot per input slot. running_mean / running_var are buffers,
  // so they never receive a gradient and their slots stay nullptr.
  return {std::get<0>(grads), std::get<1>(grads), std::get<2>(grads), nullptr,
          nullptr};
}
}  // namespace infini_train::autograd
