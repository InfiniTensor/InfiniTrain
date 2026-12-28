#pragma once

#include <stdint.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {
class LayerNorm : public CloneableModule<LayerNorm> {
 public:
  static constexpr char kType[] = "LayerNorm";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";

  LayerNorm(const std::vector<int64_t> &normalized_shape, float eps = 1e-5f,
            Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  void ResetParameters();

  const float eps_ = 1e-5f;
};

class RMSNorm : public CloneableModule<RMSNorm> {
 public:
  static constexpr char kType[] = "RMSNorm";
  static constexpr char kParamWeightName[] = "weight";

  explicit RMSNorm(int64_t dim, float eps = 1e-6f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &x) override;

 private:
  float eps_ = 1e-5f;
};

class BatchNorm2d : public CloneableModule<BatchNorm2d> {
 public:
  static constexpr char kType[] = "BatchNorm2d";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";
  static constexpr char kBufferRunningMeanName[] = "running_mean";
  static constexpr char kBufferRunningVarName[] = "running_var";
  static constexpr char kBufferNumBatchesTrackedName[] = "num_batches_tracked";

  BatchNorm2d(int64_t num_features, float eps = 1e-5f, float momentum = 0.1f,
              bool affine = true, bool track_running_stats = true,
              Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  // Fused BatchNorm2d + Activation (act_type: 0=None, 1=ReLU, 2=ReLU6).
  std::vector<std::shared_ptr<Tensor>> ForwardWithActivation(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      int32_t act_type, const std::shared_ptr<Tensor> &pre_mean = nullptr,
      const std::shared_ptr<Tensor> &pre_invstd = nullptr);

  // Fused BatchNorm2d + residual Add + Activation (act_type: 0=None, 1=ReLU,
  // 2=ReLU6). input_tensors = {x, add_input}.
  std::vector<std::shared_ptr<Tensor>> ForwardWithAddActivation(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      int32_t act_type, const std::shared_ptr<Tensor> &pre_mean = nullptr,
      const std::shared_ptr<Tensor> &pre_invstd = nullptr);

  // Fused 3x3 Depthwise Conv2d (no bias, groups=C, padding=1, dilation=1) +
  // BatchNorm2d + Activation (act_type: 0=None, 1=ReLU, 2=ReLU6).
  // input_tensors = {x, dw_weight}.
  std::vector<std::shared_ptr<Tensor>> ForwardWithDepthwiseConv3x3Activation(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors, int64_t stride,
      int32_t act_type);

  // Fused pre_bn (BatchNorm2d + act1) + 3x3 Depthwise Conv2d (no bias,
  // groups=C, padding=1, dilation=1) + this BatchNorm2d + act2.
  // input_tensors = {x, dw_weight}.
  std::vector<std::shared_ptr<Tensor>>
  ForwardWithPreBatchNormDepthwiseConv3x3Activation(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      BatchNorm2d *pre_bn, int64_t stride, int32_t act1_type, int32_t act2_type,
      const std::shared_ptr<Tensor> &pre_mean1 = nullptr,
      const std::shared_ptr<Tensor> &pre_invstd1 = nullptr);

  // Fused BatchNorm2d + ReLU + 3x3 Conv2d (no bias, stride=1, padding=1,
  // dilation=1, groups=1). input_tensors = {x, conv_weight}.
  std::vector<std::shared_ptr<Tensor>> ForwardWithConv3x3ReLU(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::shared_ptr<Tensor> &pre_mean = nullptr,
      const std::shared_ptr<Tensor> &pre_invstd = nullptr,
      BatchNorm2d *post_bn = nullptr,
      std::shared_ptr<Tensor> *out_post_mean = nullptr,
      std::shared_ptr<Tensor> *out_post_invstd = nullptr);

  std::shared_ptr<Tensor> running_mean_buffer() const;
  std::shared_ptr<Tensor> running_var_buffer() const;
  std::shared_ptr<Tensor> num_batches_tracked_buffer() const;
  float momentum() const;
  float eps() const;

  void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>>
          &state_dict) override;

 private:
  void ResetParameters();
  void ResetRunningStats();

  const int64_t num_features_ = 0;
  const float eps_ = 1e-5f;
  const float momentum_ = 0.1f;
  const bool affine_ = true;
  const bool track_running_stats_ = true;
  int64_t num_batches_tracked_ = 0;
};
}  // namespace infini_train::nn
