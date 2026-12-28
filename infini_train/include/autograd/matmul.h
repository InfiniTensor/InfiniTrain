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

  // Optional storage order for attention. Logical dimensions and gradients
  // are identical to ordinary Matmul on every backend.
  enum class HeadLayout { kDefault, kScores, kValues };

  Matmul();
  explicit Matmul(HeadLayout layout);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  HeadLayout head_layout_ = HeadLayout::kDefault;
  bool gemm_compatible_ = false;
  std::vector<int64_t> input1_dims_;
  std::vector<int64_t> input2_dims_;
  // Cached contiguous copies when Forward had to materialize irregular strided
  // operands for the fallback kernel, avoiding duplicate Stage-A copies in
  // Backward while still validating the original saved tensor versions.
  std::shared_ptr<Tensor> forward_dense1_;
  std::shared_ptr<Tensor> forward_dense2_;
  std::shared_ptr<Tensor> cached_dense1_;
  std::shared_ptr<Tensor> cached_dense2_;
};
}  // namespace infini_train::autograd
