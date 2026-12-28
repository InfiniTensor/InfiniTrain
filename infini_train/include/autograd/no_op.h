#pragma once

#include <stdint.h>

#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

class NoOp : public Function {
 public:
  static constexpr char kType[] = "NoOpFunction";

  explicit NoOp(const std::vector<int64_t> &output_dims)
      : Function(kType), output_dims_(output_dims) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 protected:
  std::vector<std::shared_ptr<Tensor>> BackwardForEngine(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
  std::optional<DataType> RequiredGradOutputDtype(int output_idx,
                                                  int depth) const override;

 private:
  const std::vector<int64_t> output_dims_;
  std::vector<int64_t> input_dims_;
};

class Contiguous : public Function {
 public:
  static constexpr char kType[] = "ContiguousFunction";

  Contiguous() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 protected:
  std::optional<DataType> RequiredGradOutputDtype(int output_idx,
                                                  int depth) const override;
};

}  // namespace infini_train::autograd
