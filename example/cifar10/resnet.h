#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train::example {
class CIFARResNet18 : public nn::CloneableModule<CIFARResNet18> {
 public:
  explicit CIFARResNet18(Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};
}  // namespace infini_train::example
