#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

// Raw dispatcher operations for ReLU. These calls do not create autograd
// nodes. Mirrors the conv2d:: namespace pattern.
//
// input:  arbitrary shape, FP32
// output: same shape as input
namespace relu {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input);
std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &grad_output,
                                 const std::shared_ptr<Tensor> &input);
}  // namespace relu

class ReLU : public Function {
 public:
  static constexpr char kType[] = "ReLUFunction";

  ReLU() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};
}  // namespace infini_train::autograd
