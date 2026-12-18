#pragma once

#include <cstdint>
#include <memory>

namespace infini_train {
class Optimizer;
class Tensor;

namespace amp {

struct GradScalerOptions {
  float init_scale = 65536.0f;
  float growth_factor = 2.0f;
  float backoff_factor = 0.5f;
  int64_t growth_interval = 2000;
  float min_scale = 1e-6f;
  float max_scale = 16777216.0f;
  bool enabled = false;
};

struct GradScalerState {
  float scale = 65536.0f;
  int64_t growth_tracker = 0;
  int64_t skipped_steps = 0;
};

// Dynamic loss scaler for FP16 mixed-precision training. Scales loss before
// Backward(), unscales parameter gradients and checks for Inf/NaN before
// Optimizer::Step(), and skips/backs off the scale factor on overflow.
// Supports plain Optimizer instances (e.g., SGD, Adam); DistributedOptimizer /
// ZeRO sharded optimizers are not supported.
class GradScaler {
 public:
  explicit GradScaler(GradScalerOptions options = {});

  std::shared_ptr<Tensor> Scale(const std::shared_ptr<Tensor> &loss) const;

  // Unscales all non-null parameter gradients in place by 1 / scale().
  // Returns true if all gradients are finite, false if any Inf/NaN was found.
  bool UnscaleGrads(Optimizer *optimizer);

  // Unscales gradients (if not already unscaled this step) and invokes
  // optimizer->Step() only when all gradients are finite.
  // Returns true if optimizer->Step() ran, false if skipped due to overflow.
  bool Step(Optimizer *optimizer);

  // Updates the dynamic loss scale based on the most recent step outcome and
  // resets per-step state.
  void Update();

  GradScalerState StateDict() const;
  void LoadStateDict(const GradScalerState &state);

  bool enabled() const;
  float scale() const;
  int64_t growth_tracker() const;
  int64_t skipped_steps() const;

 private:
  GradScalerOptions options_;
  float scale_ = 65536.0f;
  int64_t growth_tracker_ = 0;
  int64_t skipped_steps_ = 0;
  bool unscaled_this_step_ = false;
  bool stepped_this_step_ = false;
  bool found_inf_this_step_ = false;
  const Optimizer *unscaled_optimizer_ = nullptr;
  std::shared_ptr<Tensor> found_inf_;
};

}  // namespace amp
}  // namespace infini_train
