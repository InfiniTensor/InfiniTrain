#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
// Keeps logits in their storage dtype and computes loss and normalization
// statistics in FP32. Public CrossEntropy below retains the reference path.
class CompactCrossEntropy : public Function {
 public:
  static constexpr char kType[] = "CompactCrossEntropyFunction";
  CompactCrossEntropy();
  static bool Supports(const Tensor &logits, const Tensor &target);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class CrossEntropy : public Function {
 public:
  static constexpr char kType[] = "CrossEntropyFunction";

  CrossEntropy() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};
}  // namespace infini_train::autograd
