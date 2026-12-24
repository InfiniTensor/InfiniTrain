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
  explicit MaxPool2d(std::pair<int64_t, int64_t> kernel,
                     std::pair<int64_t, int64_t> stride,
                     std::pair<int64_t, int64_t> padding);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override;

 private:
  std::pair<int64_t, int64_t> kernel_;
  std::pair<int64_t, int64_t> stride_;
  std::pair<int64_t, int64_t> padding_;
};
class AdaptiveAvgPool2d : public Function {
 public:
  explicit AdaptiveAvgPool2d(std::pair<int64_t, int64_t> output_size);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override;

 private:
  std::pair<int64_t, int64_t> output_size_;
};
}  // namespace infini_train::autograd
