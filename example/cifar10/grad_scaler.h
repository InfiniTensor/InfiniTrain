#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace infini_train {
class Device;
class Optimizer;
class Tensor;
namespace nn::parallel {
class ProcessGroup;
}  // namespace nn::parallel
}  // namespace infini_train

namespace infini_train::vision {

// Dynamic loss scaler for FP16 mixed-precision training.
// Scales the root loss gradient before Backward(), unscales parameter gradients
// in-place while checking for Inf/NaN (with DDP AllReduce synchronization), and
// skips optimizer/scheduler steps on overflow while adapting the scale factor.
class GradScaler {
 public:
  explicit GradScaler(bool enabled, float init_scale = 65536.0f,
                      float growth_factor = 2.0f, float backoff_factor = 0.5f,
                      int64_t growth_interval = 2000, float min_scale = 1.0f,
                      float max_scale = 65536.0f * 65536.0f);

  void ScaleAndBackward(const std::shared_ptr<Tensor> &loss);

  // Unscales all gradients of `optimizer` in-place, checks for non-finite
  // values across DDP ranks, and calls `optimizer.Step()` iff all gradients are
  // finite. Returns true when the optimizer step was applied.
  bool UnscaleAndStep(Optimizer &optimizer, Device device, int ddp_world_size,
                      const nn::parallel::ProcessGroup *ddp_pg);

  bool enabled() const;
  float scale() const;
  int64_t growth_tracker() const;
  int64_t skipped_steps() const;

  void LoadState(float scale, int64_t growth_tracker, int64_t skipped_steps);

 private:
  bool enabled_ = false;
  float scale_ = 65536.0f;
  float growth_factor_ = 2.0f;
  float backoff_factor_ = 0.5f;
  int64_t growth_interval_ = 2000;
  float min_scale_ = 1.0f;
  float max_scale_ = 65536.0f * 65536.0f;
  int64_t growth_tracker_ = 0;
  int64_t skipped_steps_ = 0;

  std::shared_ptr<Tensor> scale_tensor_;
  float cached_scale_value_ = -1.0f;
  std::shared_ptr<Tensor> found_inf_;
  std::vector<std::shared_ptr<Tensor>> active_grads_;
};

}  // namespace infini_train::vision
