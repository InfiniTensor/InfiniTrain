#pragma once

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

  Conv2d(int64_t stride_h, int64_t stride_w, int64_t padding_h,
         int64_t padding_w, int64_t dilation_h, int64_t dilation_w,
         int64_t groups)
      : Function(kType),
        stride_h_(stride_h),
        stride_w_(stride_w),
        padding_h_(padding_h),
        padding_w_(padding_w),
        dilation_h_(dilation_h),
        dilation_w_(dilation_w),
        groups_(groups) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t stride_h_;
  int64_t stride_w_;
  int64_t padding_h_;
  int64_t padding_w_;
  int64_t dilation_h_;
  int64_t dilation_w_;
  int64_t groups_;
  bool bias_ = false;
  std::vector<int64_t> input_dims_;
  std::vector<int64_t> weight_dims_;
};

}  // namespace infini_train::autograd
