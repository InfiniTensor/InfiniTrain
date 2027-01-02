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

  // An optional storage preference. Both layouts keep logical [B,H,T,D]
  // and the same backward; unsupported backends use the default layout.
  enum class OutputLayout { kContiguous, kInterleavedHeads };
  explicit Matmul(OutputLayout layout = OutputLayout::kContiguous)
      : Function(kType, GradPolicy::kStrided), layout_(layout) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  OutputLayout layout_;
  bool use_shared_gemm_ = false;
  std::shared_ptr<Tensor> prepared_input1_;
  std::shared_ptr<Tensor> prepared_input2_;
  std::vector<int64_t> input1_dims_;
  std::vector<int64_t> input2_dims_;
};
}  // namespace infini_train::autograd
