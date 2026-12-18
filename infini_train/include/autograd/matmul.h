#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class Matmul : public Function {
 public:
  static constexpr char kType[] = "MatmulFunction";

  Matmul() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  // The CPU kernels read strided operands directly; Forward()/Backward()
  // materialize them for the backends that still assume a dense layout.
  bool AllowsNonContiguousInputs() const override { return true; }

 private:
  int64_t out_features_ = 0;
  std::vector<int64_t> input1_dims_;
  std::vector<int64_t> input2_dims_;
};
}  // namespace infini_train::autograd
