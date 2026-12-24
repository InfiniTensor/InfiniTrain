#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {

// Global switch used by the example models to build synchronized BN layers.
// Set once before model construction; DDP training with --sync_bn=true uses it.
void SetSyncBatchNormEnabled(bool enabled);
bool GetSyncBatchNormEnabled();

// Construct a BN layer: SyncBatchNorm2d when the global switch is on,
// otherwise the original BatchNorm2d. Both share identical parameter/buffer
// names so checkpoint loading and InitWeights are unaffected.
std::shared_ptr<Module> MakeBatchNorm2d(int64_t num_features, float eps,
                                        float momentum, Device device);

// Drop-in replacement for BatchNorm2d whose statistics are synchronized
// across the whole data-parallel group. API (type name, parameter/buffer
// names, init) matches BatchNorm2d so checkpoint loading and the example
// models' InitWeights logic keep working unchanged.
class SyncBatchNorm2d : public CloneableModule<SyncBatchNorm2d> {
 public:
  static constexpr char kType[] = "SyncBatchNorm2d";  // used by InitWeights
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";
  static constexpr char kBufferRunningMeanName[] = "running_mean";
  static constexpr char kBufferRunningVarName[] = "running_var";

  explicit SyncBatchNorm2d(int64_t num_features, float eps = 1e-5f,
                           float momentum = 0.1f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  void ResetParameters();

  int64_t num_features_ = 0;
  float eps_ = 1e-5f;
  float momentum_ = 0.1f;
};
}  // namespace infini_train::nn
