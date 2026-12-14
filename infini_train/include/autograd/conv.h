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
class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";

  explicit Conv2d(std::pair<int64_t, int64_t> stride = {1, 1},
                  std::pair<int64_t, int64_t> padding = {0, 0},
                  std::pair<int64_t, int64_t> dilation = {1, 1},
                  int64_t groups = 1);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
  bool SupportsInPlaceGradInputAccum() const override;
  std::vector<std::shared_ptr<Tensor>> BackwardWithAccum(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
      const std::shared_ptr<Tensor> &accum_grad_input0) override;

 private:
  std::vector<std::shared_ptr<Tensor>> BackwardImpl(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
      const std::shared_ptr<Tensor> &accum_grad_input0);
  const std::pair<int64_t, int64_t> stride_;
  const std::pair<int64_t, int64_t> padding_;
  const std::pair<int64_t, int64_t> dilation_;
  const int64_t groups_ = 1;
  bool bias_ = false;
  std::vector<int64_t> input_dims_;
  std::vector<int64_t> weight_dims_;
  std::shared_ptr<Tensor> cached_winograd_v_;
};
}  // namespace infini_train::autograd
