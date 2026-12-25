#pragma once

#include <stdint.h>

#include <memory>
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
  static constexpr int kActivationNone = 0;
  static constexpr int kActivationReLU = 1;
  static constexpr int kActivationReLU6 = 2;

  explicit BatchNorm2d(int64_t num_features, double eps = 1e-5,
                       float momentum = 0.1f, bool affine = true,
                       bool track_running_stats = true,
                       Device device = Device(),
                       int fused_activation = kActivationNone);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  void ResetRunningStats();
  void ResetParameters();

 private:
  int64_t num_features_ = 0;
  double eps_ = 1e-5;
  float momentum_ = 0.1f;
  bool affine_ = true;
  bool track_running_stats_ = true;
  int fused_activation_ = kActivationNone;
};
}  // namespace infini_train::nn
