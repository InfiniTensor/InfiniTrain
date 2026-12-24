#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

class NoOp : public Function {
 public:
  static constexpr char kType[] = "NoOpFunction";

  explicit NoOp(const std::vector<int64_t> &output_dims,
                bool make_contiguous = false)
      : Function(kType),
        output_dims_(output_dims),
        make_contiguous_(make_contiguous) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::vector<int64_t> output_dims_;
  const bool make_contiguous_;
  std::vector<int64_t> input_dims_;
};

}  // namespace infini_train::autograd
