#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

// Raw dispatcher operations for BatchNorm2d. These calls do not create
// autograd nodes. Mirrors the conv2d:: namespace pattern.
//
// input:        (N, C, H, W)
// weight:       (C,)   -- learnable scale (gamma)
// bias:         (C,)   -- learnable shift  (beta)
// running_mean: (C,)   -- buffer, updated as side-effect in training
// running_var:  (C,)   -- buffer, updated as side-effect in training
// output:       (N, C, H, W)
//
// Training forward returns {output, mean, rstd} where mean/rstd are (C,)
// intermediate statistics needed for backward (marked non-differentiable).
// Eval forward returns {output, nullptr, nullptr}.
namespace batchnorm2d {
// Returns {output, mean, rstd} (training) or {output, nullptr, nullptr} (eval).
// In training mode, running_mean/running_var are updated in-place.
std::vector<std::shared_ptr<Tensor>> Forward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    float eps, float momentum, bool training);

// Backward for input.  mean is batch-mean (training) or running_mean (eval).
// rstd_or_var is rstd (training) or running_var (eval).
std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &mean,
    const std::shared_ptr<Tensor> &rstd_or_var,
    float eps, bool training);

// Backward for weight (gamma).  Same tensor convention as BackwardInput.
std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &mean,
    const std::shared_ptr<Tensor> &rstd_or_var,
    float eps, bool training);

// Backward for bias (beta).  Sum grad_output over (N, H, W) per channel.
std::shared_ptr<Tensor> BackwardBias(
    const std::shared_ptr<Tensor> &grad_output);
}  // namespace batchnorm2d

// BatchNorm2d autograd Function.
//
// The Function holds eps_, momentum_, and training_ so the kernel knows
// which code path to take.  In training mode the kernel returns three
// tensors {output, mean, rstd}; mean and rstd are marked non-differentiable
// via ctx_.MarkNonDifferentiable() (same multi-output pattern as LayerNorm).
class BatchNorm2d : public Function {
 public:
  static constexpr char kType[] = "BatchNorm2dFunction";

  BatchNorm2d() : Function(kType) {}
  BatchNorm2d(float eps, float momentum, bool training)
      : Function(kType), eps_(eps), momentum_(momentum),
        training_(training) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  float eps_ = 1e-5f;
  float momentum_ = 0.1f;
  bool training_ = true;
};
}  // namespace infini_train::autograd
