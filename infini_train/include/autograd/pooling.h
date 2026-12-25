#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class MaxPool2d : public Function {
 public:
  static constexpr char kType[] = "MaxPool2dFunction";

  MaxPool2d(std::pair<int64_t, int64_t> kernel_size,
            std::pair<int64_t, int64_t> stride,
            std::pair<int64_t, int64_t> padding,
            std::pair<int64_t, int64_t> dilation = {1, 1},
            bool ceil_mode = false);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::pair<int64_t, int64_t> kernel_size_;
  const std::pair<int64_t, int64_t> stride_;
  const std::pair<int64_t, int64_t> padding_;
  const std::pair<int64_t, int64_t> dilation_;
  const bool ceil_mode_ = false;
  std::vector<int64_t> input_dims_;
};

class AvgPool2d : public Function {
 public:
  static constexpr char kType[] = "AvgPool2dFunction";

  AvgPool2d(std::pair<int64_t, int64_t> kernel_size,
            std::pair<int64_t, int64_t> stride,
            std::pair<int64_t, int64_t> padding, bool ceil_mode = false,
            bool count_include_pad = true);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::pair<int64_t, int64_t> kernel_size_;
  const std::pair<int64_t, int64_t> stride_;
  const std::pair<int64_t, int64_t> padding_;
  const bool ceil_mode_ = false;
  const bool count_include_pad_ = true;
  std::vector<int64_t> input_dims_;
};

class AdaptiveAvgPool2d : public Function {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2dFunction";

  explicit AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::pair<int64_t, int64_t> output_size_;
  std::vector<int64_t> input_dims_;
};
}  // namespace infini_train::autograd
