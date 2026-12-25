#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class LayerNorm : public Function {
 public:
  static constexpr char kType[] = "LayerNormFunction";

  explicit LayerNorm(float eps) : Function(kType), eps_(eps) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float eps_ = 1e-5f;
};

class BatchNorm2d : public Function {
 public:
  static constexpr char kType[] = "BatchNorm2dFunction";

  BatchNorm2d(bool training, float momentum, float eps,
              std::shared_ptr<Tensor> running_mean,
              std::shared_ptr<Tensor> running_var,
              std::shared_ptr<Tensor> num_batches_tracked = nullptr,
              int32_t act_type = 0, bool has_add = false,
              std::shared_ptr<Tensor> pre_mean = nullptr,
              std::shared_ptr<Tensor> pre_invstd = nullptr);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const bool training_ = true;
  const float momentum_ = 0.1f;
  const float eps_ = 1e-5f;
  std::shared_ptr<Tensor> running_mean_;
  std::shared_ptr<Tensor> running_var_;
  std::shared_ptr<Tensor> num_batches_tracked_;
  std::shared_ptr<Tensor> pre_mean_;
  std::shared_ptr<Tensor> pre_invstd_;
  const int32_t act_type_ = 0;  // 0=None, 1=ReLU, 2=ReLU6
  const bool has_add_ = false;
  bool affine_ = true;
};

class FusedDepthwiseConv3x3BatchNorm2d : public Function {
 public:
  static constexpr char kType[] = "FusedDepthwiseConv3x3BatchNorm2dFunction";

  FusedDepthwiseConv3x3BatchNorm2d(
      int64_t stride, bool training, float momentum, float eps,
      std::shared_ptr<Tensor> running_mean, std::shared_ptr<Tensor> running_var,
      std::shared_ptr<Tensor> num_batches_tracked = nullptr,
      int32_t act_type = 0);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const int64_t stride_ = 1;
  const bool training_ = true;
  const float momentum_ = 0.1f;
  const float eps_ = 1e-5f;
  std::shared_ptr<Tensor> running_mean_;
  std::shared_ptr<Tensor> running_var_;
  std::shared_ptr<Tensor> num_batches_tracked_;
  const int32_t act_type_ = 0;  // 0=None, 1=ReLU, 2=ReLU6
  bool affine_ = true;
};

class FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d : public Function {
 public:
  static constexpr char kType[] =
      "FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2dFunction";

  FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d(
      int64_t stride, bool training, float momentum1, float eps1,
      std::shared_ptr<Tensor> running_mean1,
      std::shared_ptr<Tensor> running_var1,
      std::shared_ptr<Tensor> num_batches_tracked1, int32_t act1_type,
      bool affine1, float momentum2, float eps2,
      std::shared_ptr<Tensor> running_mean2,
      std::shared_ptr<Tensor> running_var2,
      std::shared_ptr<Tensor> num_batches_tracked2, int32_t act2_type,
      bool affine2, std::shared_ptr<Tensor> pre_mean1 = nullptr,
      std::shared_ptr<Tensor> pre_invstd1 = nullptr);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const int64_t stride_ = 1;
  const bool training_ = true;
  const float momentum1_ = 0.1f;
  const float eps1_ = 1e-5f;
  std::shared_ptr<Tensor> running_mean1_;
  std::shared_ptr<Tensor> running_var1_;
  std::shared_ptr<Tensor> num_batches_tracked1_;
  const int32_t act1_type_ = 0;  // 0=None, 1=ReLU, 2=ReLU6
  const bool affine1_ = true;
  const float momentum2_ = 0.1f;
  const float eps2_ = 1e-5f;
  std::shared_ptr<Tensor> running_mean2_;
  std::shared_ptr<Tensor> running_var2_;
  std::shared_ptr<Tensor> num_batches_tracked2_;
  const int32_t act2_type_ = 0;  // 0=None, 1=ReLU, 2=ReLU6
  const bool affine2_ = true;
  std::shared_ptr<Tensor> pre_mean1_;
  std::shared_ptr<Tensor> pre_invstd1_;
};

class FusedBatchNorm2dReLUConv3x3 : public Function {
 public:
  static constexpr char kType[] = "FusedBatchNorm2dReLUConv3x3Function";

  FusedBatchNorm2dReLUConv3x3(
      bool training, float momentum, float eps,
      std::shared_ptr<Tensor> running_mean, std::shared_ptr<Tensor> running_var,
      std::shared_ptr<Tensor> num_batches_tracked = nullptr,
      std::shared_ptr<Tensor> pre_mean = nullptr,
      std::shared_ptr<Tensor> pre_invstd = nullptr,
      std::shared_ptr<Tensor> post_running_mean = nullptr,
      std::shared_ptr<Tensor> post_running_var = nullptr,
      std::shared_ptr<Tensor> post_num_batches_tracked = nullptr,
      float post_momentum = 0.1f, float post_eps = 1e-5f,
      bool fuse_post_bn_stats = false);

  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> TakePostBnStats();

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const bool training_ = true;
  const float momentum_ = 0.1f;
  const float eps_ = 1e-5f;
  std::shared_ptr<Tensor> running_mean_;
  std::shared_ptr<Tensor> running_var_;
  std::shared_ptr<Tensor> num_batches_tracked_;
  std::shared_ptr<Tensor> cached_v_;
  std::shared_ptr<Tensor> active_conv_weight_;
  std::shared_ptr<Tensor> pre_mean_;
  std::shared_ptr<Tensor> pre_invstd_;
  std::shared_ptr<Tensor> post_running_mean_;
  std::shared_ptr<Tensor> post_running_var_;
  std::shared_ptr<Tensor> post_num_batches_tracked_;
  float post_momentum_ = 0.1f;
  float post_eps_ = 1e-5f;
  bool fuse_post_bn_stats_ = false;
  std::shared_ptr<Tensor> post_save_mean_;
  std::shared_ptr<Tensor> post_save_invstd_;
  bool affine_ = true;
};
}  // namespace infini_train::autograd
