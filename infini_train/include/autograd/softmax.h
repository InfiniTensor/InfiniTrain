#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::autograd {
class Softmax : public Function {
 public:
  static constexpr char kType[] = "SoftmaxFunction";

  explicit Softmax(int64_t dim = -1) : Function(kType), dim_(dim){};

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

class ScaledMaskedSoftmax : public Function {
 public:
  static constexpr char kType[] = "ScaledMaskedSoftmaxFunction";

  ScaledMaskedSoftmax(float scale, float fill_value, bool invert_mask,
                      bool is_causal = false)
      : Function(kType),
        scale_(scale),
        fill_value_(fill_value),
        invert_mask_(invert_mask),
        is_causal_(is_causal) {}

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
      std::optional<DataType> requested_out_dtype);

  const float scale_ = 1.0f;
  const float fill_value_ = 0.0f;
  const bool invert_mask_ = false;
  const bool is_causal_ = false;
  bool has_mask_ = false;
};
}  // namespace infini_train::autograd
