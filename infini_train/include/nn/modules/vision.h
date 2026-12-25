#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {

class ReLU : public CloneableModule<ReLU> {
 public:
  static constexpr char kType[] = "ReLU";
  ReLU() : CloneableModule(kType) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};

class ReLU6 : public CloneableModule<ReLU6> {
 public:
  static constexpr char kType[] = "ReLU6";
  ReLU6() : CloneableModule(kType) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};

class Flatten : public CloneableModule<Flatten> {
 public:
  static constexpr char kType[] = "Flatten";
  explicit Flatten(int64_t start_dim = 1, int64_t end_dim = -1)
      : CloneableModule(kType), start_dim_(start_dim), end_dim_(end_dim) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t start_dim_;
  int64_t end_dim_;
};

class Conv2d : public CloneableModule<Conv2d> {
 public:
  static constexpr char kType[] = "Conv2d";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";

  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_h,
         int64_t kernel_w, int64_t stride_h, int64_t stride_w,
         int64_t pad_h, int64_t pad_w, int64_t groups, bool bias,
         Device device = Device());

  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
         int64_t stride = 1, int64_t padding = 0, int64_t groups = 1,
         bool bias = true, Device device = Device())
      : Conv2d(in_channels, out_channels, kernel_size, kernel_size, stride,
               stride, padding, padding, groups, bias, device) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  void ResetParameters();

  int64_t in_channels_;
  int64_t out_channels_;
  int64_t kernel_h_;
  int64_t kernel_w_;
  int64_t stride_h_;
  int64_t stride_w_;
  int64_t pad_h_;
  int64_t pad_w_;
  int64_t groups_;
  bool bias_;
};

class BatchNorm2d : public CloneableModule<BatchNorm2d> {
 public:
  static constexpr char kType[] = "BatchNorm2d";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";
  static constexpr char kBufferRunningMeanName[] = "running_mean";
  static constexpr char kBufferRunningVarName[] = "running_var";
  static constexpr char kBufferNumBatchesTrackedName[] = "num_batches_tracked";

  explicit BatchNorm2d(int64_t num_features, float eps = 1e-5f,
                       float momentum = 0.1f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t num_features_;
  float eps_;
  float momentum_;
};

class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  static constexpr char kType[] = "MaxPool2d";
  MaxPool2d(int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
            int64_t stride_w, int64_t pad_h, int64_t pad_w)
      : CloneableModule(kType),
        kernel_h_(kernel_h),
        kernel_w_(kernel_w),
        stride_h_(stride_h),
        stride_w_(stride_w),
        pad_h_(pad_h),
        pad_w_(pad_w) {}

  explicit MaxPool2d(int64_t kernel_size, int64_t stride = -1,
                     int64_t padding = 0)
      : MaxPool2d(kernel_size, kernel_size,
                  stride > 0 ? stride : kernel_size,
                  stride > 0 ? stride : kernel_size, padding, padding) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t kernel_h_;
  int64_t kernel_w_;
  int64_t stride_h_;
  int64_t stride_w_;
  int64_t pad_h_;
  int64_t pad_w_;
};

class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2d";
  AdaptiveAvgPool2d(int64_t output_h, int64_t output_w)
      : CloneableModule(kType), output_h_(output_h), output_w_(output_w) {}

  explicit AdaptiveAvgPool2d(int64_t output_size)
      : AdaptiveAvgPool2d(output_size, output_size) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t output_h_;
  int64_t output_w_;
};

}  // namespace infini_train::nn
