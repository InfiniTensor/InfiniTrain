#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class LayerNorm : public Function {
 public:
  static constexpr char kType[] = "LayerNormFunction";

  explicit LayerNorm(float eps) : Function(kType), eps_(eps) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float eps_ = 1e-5f;
};

// Channel-wise batch normalization over NCHW tensors.
//
// Inputs are positional and ALWAYS five slots, mirroring torch.nn.BatchNorm2d:
//   input        [N, C, H, W]   required
//   weight       [C]            affine = true,  nullptr otherwise
//   bias         [C]            affine = true,  nullptr otherwise
//   running_mean [C]            track_running_stats = true,  nullptr otherwise
//   running_var  [C]            track_running_stats = true,  nullptr otherwise
// Missing entries are represented by nullptr, never by a shorter vector: the
// autograd engine wires exactly one edge per input slot and Backward must
// return exactly one gradient (possibly nullptr) per slot.
//
// Outputs:
//   output    [N, C, H, W]
//   save_mean [C]  batch (training) or running (evaluation) mean
//   save_std  [C]  inverse standard deviation used by the forward pass
//
// The last two outputs are forward intermediates saved for Backward; they are
// marked non-differentiable and the owning Module never exposes them.
//
// In training mode the kernel normalizes with the statistics of the current
// batch and updates running_mean / running_var in place using
//   running = (1 - momentum) * running + momentum * batch_statistic
// where the variance statistic is unbiased (N / (N - 1) correction) while the
// normalization itself uses the biased variance, matching PyTorch.
//
// In evaluation mode the kernel reads running_mean / running_var and leaves
// them untouched.
class BatchNorm2d : public Function {
 public:
  static constexpr char kType[] = "BatchNorm2dFunction";

  BatchNorm2d(float eps, float momentum, bool training);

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
