#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
class Device;
}

namespace infini_train::cifar10 {
class ResNet18 : public nn::CloneableModule<ResNet18> {
 public:
  using Ptr = std::shared_ptr<Tensor>;
  using Observer = std::function<void(const std::string &, const Ptr &)>;
  explicit ResNet18(Device device);
  std::vector<Ptr> Forward(const std::vector<Ptr> &inputs) override;
  Ptr ForwardObserved(const Ptr &x, const Observer &observe);
};
}  // namespace infini_train::cifar10
