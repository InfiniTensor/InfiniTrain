#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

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

class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";
  Conv2d(int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
         int64_t groups, bool has_bias)
      : Function(kType),
        stride_h_(stride_h),
        stride_w_(stride_w),
        pad_h_(pad_h),
        pad_w_(pad_w),
        groups_(groups),
        has_bias_(has_bias) {}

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
  int64_t pad_h_;
  int64_t pad_w_;
  int64_t groups_;
  bool has_bias_;
};

class BatchNorm2d : public Function {
 public:
  static constexpr char kType[] = "BatchNorm2dFunction";
  BatchNorm2d(std::shared_ptr<Tensor> running_mean,
              std::shared_ptr<Tensor> running_var, bool training,
              float momentum, float eps)
      : Function(kType),
        running_mean_(std::move(running_mean)),
        running_var_(std::move(running_var)),
        training_(training),
        momentum_(momentum),
        eps_(eps) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::shared_ptr<Tensor> running_mean_;
  std::shared_ptr<Tensor> running_var_;
  std::shared_ptr<Tensor> save_mean_;
  std::shared_ptr<Tensor> save_invstd_;
  bool training_;
  float momentum_;
  float eps_;
};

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
  int64_t kernel_h_;
  int64_t kernel_w_;
  int64_t stride_h_;
  int64_t stride_w_;
  int64_t pad_h_;
  int64_t pad_w_;
  std::vector<int64_t> input_dims_;
  std::shared_ptr<Tensor> indices_;
};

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
  int64_t output_h_;
  int64_t output_w_;
  std::vector<int64_t> input_dims_;
};

}  // namespace infini_train::autograd
