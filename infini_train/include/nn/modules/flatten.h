#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {

// Flatten module: (N, C, H, W) -> (N, C*H*W).
// No learnable parameters. Used to transition from conv to FC layers.
class Flatten : public CloneableModule<Flatten> {
 public:
  static constexpr char kType[] = "Flatten";

  Flatten() : CloneableModule(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};
}  // namespace infini_train::nn
