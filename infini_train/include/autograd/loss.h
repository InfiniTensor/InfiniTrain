#pragma once

#include <stdint.h>

#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::autograd {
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

 protected:
  std::vector<std::shared_ptr<Tensor>> BackwardForEngine(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<std::shared_ptr<Tensor>> BackwardImpl(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
      std::optional<DataType> out_dtype);
  std::shared_ptr<Tensor> casted_input_;
  std::shared_ptr<Tensor> logsumexp_;
};
}  // namespace infini_train::autograd
