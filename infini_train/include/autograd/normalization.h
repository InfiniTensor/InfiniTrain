#pragma once

#include <cstdint>
#include <memory>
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
              int32_t act_type = 0, bool has_add = false);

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

class FusedBatchNorm2dReLUConv3x3 : public Function {
 public:
  static constexpr char kType[] = "FusedBatchNorm2dReLUConv3x3Function";

  FusedBatchNorm2dReLUConv3x3(
      bool training, float momentum, float eps,
      std::shared_ptr<Tensor> running_mean, std::shared_ptr<Tensor> running_var,
      std::shared_ptr<Tensor> num_batches_tracked = nullptr);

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
  bool affine_ = true;
};
}  // namespace infini_train::autograd
