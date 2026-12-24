#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::example::cifar10 {

class CifarResNet18 : public nn::CloneableModule<CifarResNet18> {
 public:
  CifarResNet18();

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};

}  // namespace infini_train::example::cifar10
