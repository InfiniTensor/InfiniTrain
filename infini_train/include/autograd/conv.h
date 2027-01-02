#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

// Raw dispatcher operations for Conv2d. These calls do not create autograd
// nodes. The weight layout is PyTorch-style
// [out_channels, in_channels / groups, kernel_h, kernel_w].
namespace conv {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &weight,
                                const std::shared_ptr<Tensor> &bias,
                                int64_t stride, int64_t padding,
                                int64_t dilation, int64_t groups);
std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t stride, int64_t padding,
    int64_t dilation, int64_t groups);
std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t stride, int64_t padding,
    int64_t dilation, int64_t groups);
std::shared_ptr<Tensor> BackwardBias(
    const std::shared_ptr<Tensor> &grad_output);
}  // namespace conv

class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";

  Conv2d(int64_t stride, int64_t padding, int64_t dilation, int64_t groups)
      : Function(kType),
        stride_(stride),
        padding_(padding),
        dilation_(dilation),
        groups_(groups) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  bool bias_ = false;
  int64_t stride_ = 1;
  int64_t padding_ = 0;
  int64_t dilation_ = 1;
  int64_t groups_ = 1;
  std::vector<int64_t> input_dims_;
  std::vector<int64_t> weight_dims_;
};
}  // namespace infini_train::autograd
