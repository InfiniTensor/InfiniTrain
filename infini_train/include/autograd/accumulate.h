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

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &) override;

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &) override;

 private:
  friend class Function;
  std::shared_ptr<Tensor> tensor_ = nullptr;
  std::shared_ptr<void> alias_binding_;
  float learning_rate_ = 1.0f;
};
}  // namespace infini_train::autograd
