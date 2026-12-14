#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {

// FP32 NCHW, square kernel, floor output size, and unit dilation.
class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  explicit MaxPool2d(int64_t kernel_size, int64_t stride = 0,
                     int64_t padding = 0);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

 private:
  int64_t kernel_size_;
  int64_t stride_;
  int64_t padding_;
};

// Global average pooling. The supported output size is 1 x 1.
class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  explicit AdaptiveAvgPool2d(int64_t output_size = 1);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};

}  // namespace infini_train::nn
