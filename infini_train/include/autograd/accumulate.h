#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class AccumulateGrad final : public Function {
 public:
  AccumulateGrad(std::shared_ptr<Tensor> tensor, float learning_rate = 1.0f);

  // Check before copying the shared_ptr. A caller's seed, a sibling edge
  // or a broadcast alias cannot serve as a writable accumulation buffer.
  static bool CanReuseBuffer(const std::shared_ptr<Tensor> &gradient);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &) override;

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &) override;

 private:
  std::shared_ptr<Tensor> tensor_ = nullptr;
  float learning_rate_ = 1.0f;
};
}  // namespace infini_train::autograd
