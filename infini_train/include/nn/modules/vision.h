#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
// Opt in for a single forward during which parameters stay constant.
// Each invocation, including a CUDA graph replay, reads the current weights.
class ConvWeightCastGuard {
 public:
  explicit ConvWeightCastGuard(
      const std::vector<std::shared_ptr<Tensor>> &params);
  ~ConvWeightCastGuard();
  ConvWeightCastGuard(const ConvWeightCastGuard &) = delete;
  ConvWeightCastGuard &operator=(const ConvWeightCastGuard &) = delete;

 private:
  using Map = std::unordered_map<const Tensor *, std::shared_ptr<Tensor>>;
  std::vector<std::shared_ptr<Tensor>> originals_;
  Map weights_;
  const Map *previous_;
};

class BatchNorm2d;

class Conv2d : public CloneableModule<Conv2d> {
 public:
  Conv2d(int in_channels, int out_channels, int kernel_size, int stride = 1,
         int padding = 0, int groups = 1, bool bias = true);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

  // Apply this convolution to ReLU6(bn(x)). When supplied, output_bn
  // normalizes the result and is followed by a second ReLU6.
  std::shared_ptr<Tensor> ForwardAfterBatchNormReLU6(
      const std::shared_ptr<Tensor> &x, const std::shared_ptr<BatchNorm2d> &bn,
      const std::shared_ptr<BatchNorm2d> &output_bn = nullptr);

 private:
  int stride_, padding_, groups_;
};

class BatchNorm2d : public CloneableModule<BatchNorm2d> {
 public:
  explicit BatchNorm2d(int channels, double eps = 1e-5, float momentum = 0.1f);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  double eps() const;
  float momentum() const;
  std::shared_ptr<Tensor> RunningMean() const;
  std::shared_ptr<Tensor> RunningVar() const;
  std::shared_ptr<Tensor> NumBatchesTracked() const;

 private:
  double eps_;
  float momentum_;
};

class ReLU : public CloneableModule<ReLU> {
 public:
  explicit ReLU(bool capped_at_six = false);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  bool capped_;
};

class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  explicit MaxPool2d(int kernel_size, int stride, int padding = 0);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  int kernel_, stride_, padding_;
};

class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  AdaptiveAvgPool2d();
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};

// Fused operator entry points (preserve exact Module StateDict keys).
std::shared_ptr<Tensor> FusedAddReLU(const std::shared_ptr<Tensor> &a,
                                     const std::shared_ptr<Tensor> &b);
std::shared_ptr<Tensor> FusedBatchNorm2dReLU(
    const std::shared_ptr<Tensor> &x, const std::shared_ptr<BatchNorm2d> &bn,
    bool capped_at_six);
std::shared_ptr<Tensor> FusedBatchNorm2dAdd(
    const std::shared_ptr<Tensor> &x, const std::shared_ptr<BatchNorm2d> &bn,
    const std::shared_ptr<Tensor> &residual, bool relu);
}  // namespace infini_train::nn
