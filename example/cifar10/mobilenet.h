#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train::example {
class CIFARMobileNetV2 : public nn::CloneableModule<CIFARMobileNetV2> {
 public:
  explicit CIFARMobileNetV2(Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
};
}  // namespace infini_train::example
