#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {
// ReLU activation. Element-wise max(0, x). No learnable parameters.
// Mirrors torch.nn.ReLU.
class ReLU : public CloneableModule<ReLU> {
 public:
  static constexpr char kType[] = "ReLU";

  ReLU() : CloneableModule(kType) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};
}  // namespace infini_train::nn
