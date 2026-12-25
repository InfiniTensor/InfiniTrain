#pragma once

#include <stdint.h>

#include <iosfwd>
#include <memory>
#include <vector>

namespace infini_train {
class Tensor;

// Dynamic loss scaler for FP16 mixed-precision training, modeled after
// torch.amp.GradScaler. Scaling the loss before backward keeps small gradients
// above FP16 subnormal underflow; gradients are unscaled in-place and checked
// for NaN/Inf before the optimizer step.
class GradScaler {
 public:
  explicit GradScaler(bool enabled = true, float init_scale = 65536.0f,
                      float growth_factor = 2.0f, float backoff_factor = 0.5f,
                      int64_t growth_interval = 2000);

  std::shared_ptr<Tensor> Scale(const std::shared_ptr<Tensor> &loss) const;

  // Unscales gradients of `params` in-place by `1 / scale_` and returns true if
  // any gradient element is NaN or Inf. When running under DDP, callers should
  // reduce the returned boolean across ranks before calling Update().
  bool UnscaleAndCheckInf(
      const std::vector<std::shared_ptr<Tensor>> &params) const;

  void Update(bool found_inf);
  void Save(std::ostream &out) const;
  void Load(std::istream &in);

  bool enabled() const;
  float scale() const;
  int64_t growth_tracker() const;
  int64_t skipped_steps() const;

 private:
  bool enabled_ = false;
  float scale_ = 65536.0f;
  float growth_factor_ = 2.0f;
  float backoff_factor_ = 0.5f;
  int64_t growth_interval_ = 2000;
  int64_t growth_tracker_ = 0;
  int64_t skipped_steps_ = 0;
};

}  // namespace infini_train
