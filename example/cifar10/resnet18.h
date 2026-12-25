#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

// ResNet-18 for CIFAR-10 (3×32×32 input, 10 classes).
// CIFAR stem: Conv2d(3,64,3,s1,p1,no bias)+BN+ReLU (keeps 32×32).
// 4 stages × 2 BasicBlocks, GAP, Linear(512,10).
class ResNet18 : public infini_train::nn::Module {
 public:
  ResNet18();

  std::vector<std::shared_ptr<infini_train::Tensor>> Forward(
      const std::vector<std::shared_ptr<infini_train::Tensor>> &x) override;
};
