#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

// MobileNetV2 for CIFAR-10 (3x32x32 input, 10 classes).
// width_mult=1.0, ~2.24M params.
// Architecture: Conv-BN-ReLU6 stem → InvertedResidual blocks → 1x1 conv → GAP →
// Linear.
class MobileNetV2 : public infini_train::nn::Module {
 public:
  MobileNetV2();

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>> &x) override;
};
