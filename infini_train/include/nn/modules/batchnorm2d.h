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

// BatchNorm2d: applies per-channel normalization over (N, C, H, W).
//   weight (gamma):       (C,) parameter  -- updated by Optimizer
//   bias (beta):          (C,) parameter  -- updated by Optimizer
//   running_mean:         (C,) buffer     -- NOT updated by Optimizer
//   running_var:          (C,) buffer     -- NOT updated by Optimizer
//
// training mode: uses batch statistics, updates running_mean/running_var
//   as a side effect (no autograd graph for the update).
// eval mode: uses running_mean/running_var for normalization.
//
// train()/eval() are provided by the Module base class (see
// module_train_eval_patch.md).  BatchNorm2d reads base-class training_.
class BatchNorm2d : public CloneableModule<BatchNorm2d> {
 public:
  static constexpr char kType[] = "BatchNorm2d";

  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";
  static constexpr char kBufferRunningMeanName[] = "running_mean";
  static constexpr char kBufferRunningVarName[] = "running_var";

  BatchNorm2d(int64_t num_features, float eps = 1e-5f,
              float momentum = 0.1f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  void ResetParameters();

  int64_t num_features_;
  float eps_;
  float momentum_;
};

}  // namespace infini_train::nn
