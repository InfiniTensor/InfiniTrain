#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

// Raw dispatcher operations for MaxPool2d. These calls do not create autograd
// nodes. Mirrors the conv2d:: namespace pattern.
//
// input:  (N, C, H, W)
// output: (N, C, H_out, W_out), H_out = (H + 2*padding - kH)/stride + 1
// dilation is fixed to 1 (per the competition MVP scope).
namespace maxpool2d {
std::shared_ptr<Tensor> Forward(const std::shared_ptr<Tensor> &input,
                                int64_t kH, int64_t kW, int64_t stride,
                                int64_t padding);

// Backward recomputes argmax from the saved input, then scatters grad_output
// to the max position of each pooling window. All non-max positions get 0.
std::shared_ptr<Tensor> Backward(const std::shared_ptr<Tensor> &input,
                                 const std::shared_ptr<Tensor> &grad_output,
                                 int64_t kH, int64_t kW, int64_t stride,
                                 int64_t padding);
}  // namespace maxpool2d

class MaxPool2d : public Function {
 public:
  static constexpr char kType[] = "MaxPool2dFunction";

  MaxPool2d() : Function(kType) {}
  MaxPool2d(int64_t kH, int64_t kW, int64_t stride, int64_t padding)
      : Function(kType), kH_(kH), kW_(kW), stride_(stride), padding_(padding) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t kH_ = 1;
  int64_t kW_ = 1;
  int64_t stride_ = 1;
  int64_t padding_ = 0;
  std::vector<int64_t> input_dims_;
};
}  // namespace infini_train::autograd
