#pragma once

#include <cstdint>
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

  // A single producer may finish gradient accumulation in its own kernel.
  // On success it must add into this buffer and return no edge for the leaf.
  std::shared_ptr<Tensor> TryAcquireGradBuffer(
      const Tensor &source, const std::vector<int64_t> &shape);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &) override;

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &) override;

 private:
  std::shared_ptr<Tensor> tensor_ = nullptr;
  float learning_rate_ = 1.0f;
};
}  // namespace infini_train::autograd
