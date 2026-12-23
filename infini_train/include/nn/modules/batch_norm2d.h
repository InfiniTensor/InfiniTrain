#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::nn {

// NCHW BatchNorm for FP32 tensors. Running statistics and the batch counter are
// persistent buffers. Other floating-point dtypes are currently unsupported.
class BatchNorm2d : public CloneableModule<BatchNorm2d> {
 public:
  static constexpr char kType[] = "BatchNorm2d";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";
  static constexpr char kRunningMeanName[] = "running_mean";
  static constexpr char kRunningVarName[] = "running_var";
  static constexpr char kNumBatchesTrackedName[] = "num_batches_tracked";

  explicit BatchNorm2d(int64_t num_features, float eps = 1e-5f,
                       float momentum = 0.1f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  // Preserve the integral counter when a parent converts module dtypes.
  using Module::To;
  void To(DataType dtype) override;

 private:
  int64_t num_features_;
  float eps_;
  float momentum_;
};

}  // namespace infini_train::nn
