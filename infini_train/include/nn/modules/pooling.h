#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {
class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  static constexpr char kType[] = "MaxPool2d";

  MaxPool2d(int64_t kernel_size, int64_t stride = 0, int64_t padding = 0,
            Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t kernel_size_ = 1;
  int64_t stride_ = 1;
  int64_t padding_ = 0;
};

// Global average pooling for the MVP: output_size is fixed to 1, producing
// [N, C, 1, 1]. Composed from differentiable Mean ops (no custom kernel).
class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2d";

  AdaptiveAvgPool2d() : CloneableModule(kType) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};

// Flattens all dimensions after `start` (default 1) into one dimension.
class Flatten : public CloneableModule<Flatten> {
 public:
  static constexpr char kType[] = "Flatten";

  explicit Flatten(int64_t start = 1) : CloneableModule(kType), start_(start) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t start_ = 1;
};
}  // namespace infini_train::nn
