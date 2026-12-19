#include "infini_train/include/autograd/batchnorm2d.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace batchnorm2d {

std::vector<std::shared_ptr<Tensor>> Forward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    float eps, float momentum, bool training) {
  return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {input->GetDevice().type(), "BatchNorm2dForward"}, input, weight, bias,
      running_mean, running_var, eps, momentum, training);
}

std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &mean,
    const std::shared_ptr<Tensor> &rstd_or_var,
    float eps, bool training) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "BatchNorm2dBackwardInput"},
      grad_output, weight, input, mean, rstd_or_var, eps, training);
}

std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &mean,
    const std::shared_ptr<Tensor> &rstd_or_var,
    float eps, bool training) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "BatchNorm2dBackwardWeight"},
      grad_output, input, mean, rstd_or_var, eps, training);
}

std::shared_ptr<Tensor> BackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {grad_output->GetDevice().type(), "BatchNorm2dBackwardBias"},
      grad_output);
}

}  // namespace batchnorm2d

// ---------------------------------------------------------------------------
// BatchNorm2d Function: Forward / SetupContext / Backward
//
// Input tensors (5): {input, weight, bias, running_mean, running_var}
//   index 0: input          (N,C,H,W)  requires_grad
//   index 1: weight (gamma) (C,)       requires_grad  (parameter)
//   index 2: bias   (beta)  (C,)       requires_grad  (parameter)
//   index 3: running_mean   (C,)       no grad         (buffer)
//   index 4: running_var    (C,)       no grad         (buffer)
//
// Output tensors:
//   training: {output, mean, rstd}  -- mean/rstd marked non-differentiable
//   eval:     {output}
// ---------------------------------------------------------------------------

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 5);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];
  const auto &running_mean = input_tensors[3];
  const auto &running_var = input_tensors[4];

  auto outputs = batchnorm2d::Forward(input, weight, bias, running_mean,
                                      running_var, eps_, momentum_,
                                      training_);
  // Mark mean / rstd as non-differentiable so the autograd engine does
  // not wait for their gradients before releasing Backward().  The CUDA
  // kernel also returns these slots in eval mode (unwritten), while the CPU
  // kernel returns nullptr there; both must be treated the same way.
  // Same pattern as LayerNorm.
  if (outputs.size() >= 3) {
    if (outputs[1] && outputs[2]) {
      ctx_.MarkNonDifferentiable({outputs[1], outputs[2]});
    } else if (outputs[1]) {
      ctx_.MarkNonDifferentiable({outputs[1]});
    } else if (outputs[2]) {
      ctx_.MarkNonDifferentiable({outputs[2]});
    }
  }
  return outputs;
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];

  bool need_input =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  bool need_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  // Save tensors needed for backward, in a fixed 4-slot layout:
  //   [0] input   (needed by grad_input and grad_weight)
  //   [1] weight  (needed by grad_input)
  //   [2] mean    (training: output_tensors[1]; eval: running_mean from input)
  //   [3] rstd_or_var (training: output_tensors[2]; eval: running_var from input)
  std::shared_ptr<Tensor> mean;
  std::shared_ptr<Tensor> rstd_or_var;
  if (training_) {
    mean = output_tensors.size() > 1 ? output_tensors[1] : nullptr;
    rstd_or_var = output_tensors.size() > 2 ? output_tensors[2] : nullptr;
  } else {
    mean = input_tensors[3];        // running_mean
    rstd_or_var = input_tensors[4]; // running_var
  }

  ctx_.SaveForBackward({
      (need_input || need_weight) ? input : nullptr,
      need_input ? weight : nullptr,
      mean,
      rstd_or_var,
  });
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 4);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &mean = saved_tensors[2];
  const auto &rstd_or_var = saved_tensors[3];

  CHECK_GE(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in BatchNorm2d::Backward";
  bool need_grad_input = ctx_.needs_input_grad()[0];
  bool need_grad_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
  bool need_grad_bias =
      ctx_.needs_input_grad().size() > 2 && ctx_.needs_input_grad()[2];

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  if (need_grad_input) {
    grad_input = batchnorm2d::BackwardInput(grad_output, weight, input, mean,
                                            rstd_or_var, eps_, training_);
  }
  if (need_grad_weight) {
    grad_weight = batchnorm2d::BackwardWeight(grad_output, input, mean,
                                              rstd_or_var, eps_, training_);
  }
  if (need_grad_bias) {
    grad_bias = batchnorm2d::BackwardBias(grad_output);
  }

  // Return gradients for all 5 inputs: {input, weight, bias, running_mean,
  // running_var}. running_mean/running_var are buffers (no grad) → nullptr.
  return {grad_input, grad_weight, grad_bias, nullptr, nullptr};
}

}  // namespace infini_train::autograd
