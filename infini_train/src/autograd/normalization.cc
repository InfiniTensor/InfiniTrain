#include "infini_train/include/autograd/normalization.h"

#include <tuple>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd {

std::vector<std::shared_ptr<Tensor>> LayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];

  auto device = input->GetDevice().type();
  const bool strided =
      !input->IsContiguous() &&
      Dispatcher::Instance().HasKernel({device, "LayerNormStridedForward"});
  if (strided) layout::Report("LayerNorm", *input, "direct strided input");
  auto [output, mean, rstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device,
               strided ? "LayerNormStridedForward" : "LayerNormForward"},
              input, weight, bias, eps_);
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

  // An empty batch contributes zero to every affine parameter. Avoid a
  // zero-block launch, including when the normalized dimension itself is empty.
  if (!input->NumElements()) {
    auto zeros = [](const std::shared_ptr<Tensor> &t) {
      auto result =
          std::make_shared<Tensor>(t->Dims(), t->Dtype(), t->GetDevice());
      result->Fill(0.f);
      return result;
    };
    return {zeros(input), zeros(weight), zeros(bias)};
  }
  auto device = input->GetDevice().type();
  const bool strided =
      (!input->IsContiguous() || !grad_output->IsContiguous()) &&
      Dispatcher::Instance().HasKernel({device, "LayerNormStridedBackward"});
  if (strided) {
    layout::Report("LayerNormBackward",
                   input->IsContiguous() ? *grad_output : *input,
                   "direct strided input or upstream gradient");
  }
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device,
               strided ? "LayerNormStridedBackward" : "LayerNormBackward"},
              input, weight, bias, mean, rstd, grad_output);
  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::autograd
