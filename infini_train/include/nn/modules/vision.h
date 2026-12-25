#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {

// FP32 NCHW cross-correlation with square kernels, symmetric padding and unit
// dilation.
class Conv2d : public CloneableModule<Conv2d> {
 public:
  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
         int64_t stride = 1, int64_t padding = 0, int64_t groups = 1,
         bool bias = true, Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  int64_t stride_;
  int64_t padding_;
  int64_t groups_;
};

class BatchNorm2d : public CloneableModule<BatchNorm2d> {
 public:
  explicit BatchNorm2d(int64_t channels, float eps = 1e-5f,
                       float momentum = 0.1f, Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  float eps_;
  float momentum_;
};

class ReLU : public CloneableModule<ReLU> {
 public:
  ReLU();
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};

class ReLU6 : public CloneableModule<ReLU6> {
 public:
  ReLU6();
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};

class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  explicit MaxPool2d(int64_t kernel_size, int64_t stride = -1,
                     int64_t padding = 0);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  int64_t kernel_size_;
  int64_t stride_;
  int64_t padding_;
};

class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  explicit AdaptiveAvgPool2d(int64_t output_size = 1);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  int64_t output_size_;
};

}  // namespace infini_train::nn
