#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class Softmax : public Function {
 public:
  static constexpr char kType[] = "SoftmaxFunction";

  explicit Softmax(int64_t dim = -1)
      : Function(kType, StrideSupport::kDenseOnly, AutocastGrad::kFloat32),
        dim_(dim){};

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const int64_t dim_ = -1;
};
}  // namespace infini_train::autograd
