#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";

  explicit Conv2d(std::array<int64_t, 2> stride = {1, 1},
                  std::array<int64_t, 2> padding = {0, 0}, int64_t groups = 1);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::array<int64_t, 2> stride_;
  std::array<int64_t, 2> padding_;
  int64_t groups_;
  bool has_bias_ = false;
};
}  // namespace infini_train::autograd
