#pragma once

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

// max(x, 0)
class ReLU : public Function {
 public:
  static constexpr char kType[] = "ReLUFunction";

  ReLU() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

// Hardtanh in [0, 6]; the activation used by MobileNetV2.
class ReLU6 : public Function {
 public:
  static constexpr char kType[] = "ReLU6Function";

  ReLU6() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

// 2D max pooling over an NCHW tensor. Pads with -inf so padding never wins.
class MaxPool2d : public Function {
 public:
  static constexpr char kType[] = "MaxPool2dFunction";

  MaxPool2d(int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
            int64_t stride_w, int64_t pad_h, int64_t pad_w)
      : Function(kType),
        kernel_h_(kernel_h),
        kernel_w_(kernel_w),
        stride_h_(stride_h),
        stride_w_(stride_w),
        pad_h_(pad_h),
        pad_w_(pad_w) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t kernel_h_ = 1;
  int64_t kernel_w_ = 1;
  int64_t stride_h_ = 1;
  int64_t stride_w_ = 1;
  int64_t pad_h_ = 0;
  int64_t pad_w_ = 0;
  std::vector<int64_t> input_dims_;
  // Argmax positions returned by the forward kernel; not an autograd output.
  std::shared_ptr<Tensor> indices_;
};

// Adaptive average pooling; the competition only requires output_size = 1,
// which is global average pooling. Other output sizes use PyTorch's start/end
// window rule.
class AdaptiveAvgPool2d : public Function {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2dFunction";

  AdaptiveAvgPool2d(int64_t output_h, int64_t output_w)
      : Function(kType), output_h_(output_h), output_w_(output_w) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t output_h_ = 1;
  int64_t output_w_ = 1;
  std::vector<int64_t> input_dims_;
};

// NCHW convolution supporting stride, padding, bias and groups. Dilation is
// always 1 as required by the competition; the kernels assert this.
class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";

  Conv2d(int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
         int64_t dilation_h, int64_t dilation_w, int64_t groups)
      : Function(kType),
        stride_h_(stride_h),
        stride_w_(stride_w),
        pad_h_(pad_h),
        pad_w_(pad_w),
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
  int64_t stride_h_ = 1;
  int64_t stride_w_ = 1;
  int64_t pad_h_ = 0;
  int64_t pad_w_ = 0;
  int64_t dilation_h_ = 1;
  int64_t dilation_w_ = 1;
  int64_t groups_ = 1;

  // Saved for backward.
  std::vector<int64_t> input_dims_;
  std::vector<int64_t> weight_dims_;
  bool has_bias_ = false;
  // Number of tensors passed to Apply(); Backward() must return one gradient
  // per input, so this drives the size of the returned vector.
  size_t num_inputs_ = 0;
};

// BatchNorm over the channel dimension of an NCHW tensor.
// running_mean / running_var are updated in place while training and are
// ignored while evaluating.
class BatchNorm2d : public Function {
 public:
  static constexpr char kType[] = "BatchNorm2dFunction";

  BatchNorm2d(bool training, float momentum, float eps)
      : Function(kType), training_(training), momentum_(momentum), eps_(eps) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  bool training_ = true;
  float momentum_ = 0.1f;
  float eps_ = 1e-5f;
  // save_mean / save_invstd come from the forward kernels and are needed by the
  // backward pass when training.
  std::shared_ptr<Tensor> save_mean_;
  std::shared_ptr<Tensor> save_invstd_;
  std::vector<int64_t> input_dims_;
  bool has_weight_ = false;
  bool has_bias_ = false;
  // Apply() receives input, weight, bias, running_mean and running_var; the
  // latter two are buffers and only need a null gradient slot.
  size_t num_inputs_ = 0;
};

}  // namespace infini_train::autograd
