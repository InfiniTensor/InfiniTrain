#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train::autograd {
struct Conv2dGeometry {
  std::vector<int64_t> input;
  std::vector<int64_t> weight;
  std::vector<int64_t> output;
  int64_t stride;
  int64_t padding;
  int64_t groups;
};

class Conv2d : public Function {
 public:
  Conv2d(int64_t stride, int64_t padding, int64_t groups);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  Conv2dGeometry geometry_;
};
}  // namespace infini_train::autograd
