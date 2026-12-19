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
// ReLU6 activation. Element-wise min(max(x, 0), 6). No learnable parameters.
// Mirrors torch.nn.ReLU6.
class ReLU6 : public CloneableModule<ReLU6> {
 public:
  static constexpr char kType[] = "ReLU6";

  ReLU6() : CloneableModule(kType) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};
}  // namespace infini_train::nn
