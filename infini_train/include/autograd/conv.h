#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {
// NCHW 2-D convolution with optional groups / bias.
//
// Inputs (in order, bias is optional):
//   input  [N, in_channels, H, W]
//   weight [out_channels, in_channels / groups, kh, kw]
//   bias   [out_channels]
// Output:
//   output [N, out_channels, H_out, W_out]
//
// Backward returns gradients in the same order as the inputs. Gradient of the
// weight is always accumulated across the batch, which matches PyTorch.
class Conv2d : public Function {
 public:
  explicit Conv2d(std::vector<int64_t> stride,
                  std::vector<int64_t> padding = std::vector<int64_t>{0, 0},
                  int64_t groups = 1);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<int64_t> stride_;
  std::vector<int64_t> padding_;
  int64_t groups_ = 1;
};
}  // namespace infini_train::autograd
