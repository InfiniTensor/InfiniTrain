#pragma once

#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Device;
class Tensor;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::autograd {
class AccumulateGrad final : public Function {
 public:
  AccumulateGrad(std::shared_ptr<Tensor> tensor, float learning_rate = 1.0f);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &) override;

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &) override;

  std::shared_ptr<Tensor> TryDirectGradTarget(
      DataType expected_dtype, const std::vector<int64_t> &expected_dims,
      const Device &expected_device,
      std::initializer_list<const Tensor *> forbidden_aliases,
      bool *out_overwrite);

  void CompleteDirectAccumulate();

 private:
  std::shared_ptr<Tensor> tensor_ = nullptr;
  float learning_rate_ = 1.0f;
};
}  // namespace infini_train::autograd
