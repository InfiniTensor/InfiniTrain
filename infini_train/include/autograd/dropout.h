#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
uint64_t NextDropoutSeed();
uint64_t GetDropoutSeedCounter();
void SetDropoutSeedCounter(uint64_t value);

class Dropout : public Function {
 public:
  static constexpr char kType[] = "DropoutFunction";

  explicit Dropout(float p = 0.5f);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float p_ = 0.5f;
};
}  // namespace infini_train::autograd
