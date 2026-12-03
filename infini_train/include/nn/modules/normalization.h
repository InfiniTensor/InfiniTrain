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

// Batch normalization over NCHW tensors.
//
// Semantics follow torch.nn.BatchNorm2d:
//
//   input  [N, C, H, W]
//   weight [C]                  (affine = true)
//   bias   [C]                  (affine = true)
//   output [N, C, H, W]
//
// running_mean / running_var / num_batches_tracked are registered as buffers,
// so they are part of StateDict() (checkpoint compatible) but never handed to
// the Optimizer, which only consumes Parameters().
//
// num_batches_tracked is a 0-dim int64 tensor, exactly like PyTorch, because
// LoadStateDict() validates both shape and dtype. It is incremented once per
// training forward while track_running_stats is enabled.
//
// The training / evaluation switch is driven by Module::is_training(); the
// caller is expected to call Train() / Eval() on the root module, which
// recurses through the whole submodule tree.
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

  bool has_affine() const;
  bool track_running_stats() const;
  int64_t num_features() const;
  float eps() const;
  float momentum() const;

 private:
  void ResetParameters();

  int64_t num_features_ = 0;
  float eps_ = 1e-5f;
  float momentum_ = 0.1f;
  bool affine_ = true;
  bool track_running_stats_ = true;
};
}  // namespace infini_train::nn