#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  BasicBlock(int64_t in, int64_t out, int64_t stride, Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;
};
}  // namespace infini_train::cifar10
