#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

// Raw dispatcher operations for ReLU6. These calls do not create autograd
// nodes. Mirrors the relu:: namespace pattern.
//
// input:  arbitrary shape, FP32
// output: same shape as input
namespace relu6 {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input);
std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &grad_output,
                                 const std::shared_ptr<Tensor> &input);
}  // namespace relu6

class ReLU6 : public Function {
 public:
  static constexpr char kType[] = "ReLU6Function";

  ReLU6() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};
}  // namespace infini_train::autograd
