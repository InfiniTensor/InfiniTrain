#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {
class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  static constexpr char kType[] = "MaxPool2d";
  explicit MaxPool2d(int64_t kernel_size, int64_t stride = 0,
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
  static constexpr char kType[] = "AdaptiveAvgPool2d";
  explicit AdaptiveAvgPool2d(int64_t output_size = 1);
  AdaptiveAvgPool2d(int64_t output_height, int64_t output_width);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  int64_t output_height_;
  int64_t output_width_;
};
}  // namespace infini_train::nn
