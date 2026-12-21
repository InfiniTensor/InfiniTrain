#pragma once

#include <stdint.h>

#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/shard_spec.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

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

// Flatten[start_dim, end_dim] into a single dimension; start_dim defaults to 1
// so the batch dimension is preserved.
class Flatten : public CloneableModule<Flatten> {
 public:
  static constexpr char kType[] = "Flatten";
  explicit Flatten(int64_t start_dim = 1, int64_t end_dim = -1)
      : CloneableModule(kType), start_dim_(start_dim), end_dim_(end_dim) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t start_dim_ = 1;
  int64_t end_dim_ = -1;
};

class MaxPool2d : public CloneableModule<MaxPool2d> {
 public:
  static constexpr char kType[] = "MaxPool2d";

  // Accepts int or (h, w) for kernel_size / stride / padding, like PyTorch.
  explicit MaxPool2d(std::tuple<int64_t, int64_t> kernel_size,
                     std::tuple<int64_t, int64_t> stride = {0, 0},
                     std::tuple<int64_t, int64_t> padding = {0, 0},
                     bool ceil_mode = false);
  explicit MaxPool2d(int64_t kernel_size, int64_t stride = 0,
                     int64_t padding = 0, bool ceil_mode = false);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  int64_t kernel_h() const;
  int64_t kernel_w() const;

 private:
  int64_t kernel_h_ = 1;
  int64_t kernel_w_ = 1;
  int64_t stride_h_ = 1;
  int64_t stride_w_ = 1;
  int64_t pad_h_ = 0;
  int64_t pad_w_ = 0;
  bool ceil_mode_ = false;
};

class AdaptiveAvgPool2d : public CloneableModule<AdaptiveAvgPool2d> {
 public:
  static constexpr char kType[] = "AdaptiveAvgPool2d";
  explicit AdaptiveAvgPool2d(std::tuple<int64_t, int64_t> output_size);
  explicit AdaptiveAvgPool2d(int64_t output_size);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  int64_t output_h_ = 1;
  int64_t output_w_ = 1;
};

// NCHW convolution. Dilation is fixed at 1 per the competition requirements.
class Conv2d : public CloneableModule<Conv2d> {
 public:
  static constexpr char kType[] = "Conv2d";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";

  Conv2d(int64_t in_channels, int64_t out_channels,
         std::tuple<int64_t, int64_t> kernel_size,
         std::tuple<int64_t, int64_t> stride = {1, 1},
         std::tuple<int64_t, int64_t> padding = {0, 0},
         std::tuple<int64_t, int64_t> dilation = {1, 1}, bool bias = true,
         int64_t groups = 1, Device device = Device());
  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
         int64_t stride = 1, int64_t padding = 0, int64_t dilation = 1,
         bool bias = true, int64_t groups = 1, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  bool has_bias() const;
  int64_t in_channels() const;
  int64_t out_channels() const;

 private:
  void ResetParameters();

  int64_t in_channels_ = 0;
  int64_t out_channels_ = 0;
  int64_t kernel_h_ = 1;
  int64_t kernel_w_ = 1;
  int64_t stride_h_ = 1;
  int64_t stride_w_ = 1;
  int64_t pad_h_ = 0;
  int64_t pad_w_ = 0;
  int64_t dilation_h_ = 1;
  int64_t dilation_w_ = 1;
  int64_t groups_ = 1;
  bool bias_ = true;
};

class BatchNorm2d : public CloneableModule<BatchNorm2d> {
 public:
  static constexpr char kType[] = "BatchNorm2d";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";
  static constexpr char kBufferRunningMeanName[] = "running_mean";
  static constexpr char kBufferRunningVarName[] = "running_var";
  static constexpr char kBufferNumBatchesName[] = "num_batches_tracked";

  BatchNorm2d(int64_t num_features, float eps = 1e-5f, float momentum = 0.1f,
              bool affine = true, bool track_running_stats = true,
              Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  // num_batches_tracked counts training forwards. Updates are accumulated on
  // the host so each step avoids device synchronisation, and flushed into the
  // buffer tensor whenever StateDict() or BuildShardedStateDict() is called.
  std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict()
      const override;
  using Module::BuildShardedStateDict;
  ShardedStateDict BuildShardedStateDict(
      const ShardedStateDictBuildContext &context) const override;

  int64_t num_features() const;
  float eps() const;
  float momentum() const;

 private:
  void ResetParameters();
  void FlushNumBatchesTracked() const;

  int64_t num_features_ = 0;
  float eps_ = 1e-5f;
  float momentum_ = 0.1f;
  bool affine_ = true;
  bool track_running_stats_ = true;
  mutable int64_t pending_batches_tracked_ = 0;
};

}  // namespace infini_train::nn
