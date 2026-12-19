#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

// Raw dispatcher operations for Conv2d. These calls do not create autograd
// nodes. Mirrors the linear:: namespace pattern.
//
// input:  (N, C_in, H, W)
// weight: (C_out, C_in/groups, kH, kW)   [same layout as torch.nn.Conv2d]
// bias:   (C_out,) or nullptr
// output: (N, C_out, H_out, W_out),  H_out = (H + 2*padding - kH)/stride + 1
// dilation is fixed to 1 (per the competition MVP scope).
namespace conv2d {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &weight,
                                int64_t stride, int64_t padding,
                                int64_t groups,
                                const std::shared_ptr<Tensor> &bias = nullptr);

std::shared_ptr<Tensor> BackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, int64_t stride,
    int64_t padding, int64_t groups,
    const std::vector<int64_t> &input_dims);

std::shared_ptr<Tensor> BackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, int64_t stride,
    int64_t padding, int64_t groups,
    const std::vector<int64_t> &weight_dims);

std::shared_ptr<Tensor> BackwardBias(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t out_channels);
}  // namespace conv2d

class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";

  Conv2d() : Function(kType) {}
  Conv2d(int64_t stride, int64_t padding, int64_t groups)
      : Function(kType), stride_(stride), padding_(padding), groups_(groups) {}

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
  int64_t groups_ = 1;
  std::vector<int64_t> input_dims_;
  std::vector<int64_t> weight_dims_;
};
}  // namespace infini_train::autograd
