#pragma once
#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {
class ReLU : public CloneableModule<ReLU> {
 public:
  ReLU() : CloneableModule("ReLU") {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;
};
class ReLU6 : public CloneableModule<ReLU6> {
 public:
  ReLU6() : CloneableModule("ReLU6") {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;
};
}  // namespace infini_train::nn
