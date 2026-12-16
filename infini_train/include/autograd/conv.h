#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::autograd {

class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";

  Conv2d(int64_t stride_h, int64_t stride_w, int64_t padding_h,
         int64_t padding_w, int64_t groups = 1);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t stride_h_ = 1;
  int64_t stride_w_ = 1;
  int64_t padding_h_ = 0;
  int64_t padding_w_ = 0;
  int64_t groups_ = 1;
  bool bias_ = false;
  std::vector<int64_t> input_dims_;
  std::vector<int64_t> weight_dims_;
};

}  // namespace infini_train::autograd
