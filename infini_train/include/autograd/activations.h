#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class Sigmoid : public Function {
 public:
  static constexpr char kType[] = "SigmoidFunction";

  Sigmoid() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class SwiGLU : public Function {
 public:
  static constexpr char kType[] = "SwiGLUFunction";

  SwiGLU() : Function(kType) {}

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
  std::vector<std::shared_ptr<Tensor>> BackwardImpl(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
      std::optional<DataType> out_dtype);

  std::optional<DataType> grad_output_cast_dtype_;
};

class NewGELU : public Function {
 public:
  static constexpr char kType[] = "NewGELUFunction";

  explicit NewGELU(std::optional<DataType> out_dtype = std::nullopt)
      : Function(kType), out_dtype_(out_dtype) {}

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
  std::vector<std::shared_ptr<Tensor>> BackwardImpl(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
      std::optional<DataType> out_dtype);

  std::optional<DataType> out_dtype_;
  std::optional<DataType> grad_output_cast_dtype_;
};
}  // namespace infini_train::autograd
