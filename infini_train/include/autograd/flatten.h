#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

// Raw dispatcher operations for Flatten. These calls do not create
// autograd nodes. Mirrors the conv2d:: namespace pattern.
//
// input:  (N, C, H, W) or any shape
// output: (N, *) flattened from dim 1 onward
namespace flatten {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input);
std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &grad_output,
                                 const std::vector<int64_t> &input_dims);
}  // namespace flatten

// Autograd Function for Flatten (N,C,H,W) -> (N, C*H*W).
// Forward({input}) -> {flattened}
// Backward({grad_out}) -> {grad_out reshaped back to input_dims}
class Flatten : public Function {
 public:
  static constexpr char kType[] = "FlattenFunction";

  Flatten() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<int64_t> input_dims_;
};
}  // namespace infini_train::autograd
