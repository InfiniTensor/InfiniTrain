#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

// Raw dispatcher operations for AdaptiveAvgPool2d. These calls do not create
// autograd nodes. Mirrors the conv2d:: namespace pattern.
//
// input:  (N, C, H, W)
// output: (N, C, output_size, output_size)
//
// For output_size=1 (Global Average Pooling):
//   Forward:  out(n,c,0,0) = mean over H*W of input(n,c,*,*)
//   Backward: grad_input(n,c,h,w) = grad_output(n,c,0,0) / (H*W)
//
// For general output_size, uses PyTorch adaptive pooling windows:
//   start = floor(i * H / output_size)
//   end   = ceil((i + 1) * H / output_size)
namespace adaptive_avg_pool2d {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                int64_t output_size);

std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &grad_output,
                                 const std::vector<int64_t> &input_dims,
                                 int64_t output_size);
}  // namespace adaptive_avg_pool2d

class AdaptiveAvgPool2d : public Function {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2dFunction";

  AdaptiveAvgPool2d() : Function(kType) {}
  explicit AdaptiveAvgPool2d(int64_t output_size)
      : Function(kType), output_size_(output_size) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t output_size_ = 1;
  std::vector<int64_t> input_dims_;
};
}  // namespace infini_train::autograd
