#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {

class GlobalAvgPool2d : public CloneableModule<GlobalAvgPool2d> {
 public:
  static constexpr char kType[] = "GlobalAvgPool2d";
  GlobalAvgPool2d() : CloneableModule(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};

}  // namespace infini_train::nn
