#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {

// Residual Add module: out = a + b (elementwise).
// No learnable parameters. Used in ResNet residual connections.
class Add : public CloneableModule<Add> {
 public:
  static constexpr char kType[] = "Add";

  Add() : CloneableModule(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};
}  // namespace infini_train::nn
