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
// Thread-local CUDA Graph capture hooks: during capture, Dropout kernels read
// a dynamic base seed from `seed_device_tensor` (1-element INT64 tensor) plus
// their per-call capture offset so replayed steps stay bit-exact with eager.
void BeginDropoutGraphCapture(
    const std::shared_ptr<Tensor> &seed_device_tensor);
uint64_t EndDropoutGraphCapture();
std::shared_ptr<Tensor> GetDropoutGraphSeedTensor();
uint64_t NextDropoutGraphSeedOffset();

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
