#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;

struct Pool2dParams {
  int64_t kernel_h = 1;
  int64_t kernel_w = 1;
  int64_t stride_h = 1;
  int64_t stride_w = 1;
  int64_t pad_h = 0;
  int64_t pad_w = 0;
  int64_t dilation_h = 1;
  int64_t dilation_w = 1;
  bool ceil_mode = false;
};
}  // namespace infini_train

namespace infini_train::autograd {

class MaxPool2d : public Function {
 public:
  static constexpr char kType[] = "MaxPool2dFunction";

  explicit MaxPool2d(Pool2dParams params);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  Pool2dParams params_;
  std::vector<int64_t> input_dims_;
};

class AdaptiveAvgPool2d : public Function {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2dFunction";

  AdaptiveAvgPool2d(int64_t output_h, int64_t output_w);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t output_h_ = 1;
  int64_t output_w_ = 1;
  std::vector<int64_t> input_dims_;
};

}  // namespace infini_train::autograd
