#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Device;
class Tensor;
}  // namespace infini_train

namespace infini_train::cifar10 {
class MobileNetV2 : public nn::CloneableModule<MobileNetV2> {
 public:
  using Ptr = std::shared_ptr<Tensor>;
  using Observer = std::function<void(const std::string &, const Ptr &)>;

  explicit MobileNetV2(Device device);

  std::vector<Ptr> Forward(const std::vector<Ptr> &inputs) override;
  Ptr ForwardObserved(const Ptr &input, const Observer &observe);

 private:
  int feature_count_ = 0;
};
}  // namespace infini_train::cifar10
