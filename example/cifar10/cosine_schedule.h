#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>

#include "glog/logging.h"

#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/optimizer.h"

namespace cifar10 {

// Equivalent of the former inline cosine_lr(epoch, step, total_steps, lr):
// lr = 0.5 * base_lr * (1 + cos(pi * global_step /
//                                      (epochs * steps_per_epoch))).
// LambdaLR::GetClosedFormLR() multiplies this factor by the optimizer's
// initial learning rate (base_lr), so no scheduler subclass is needed.
// The epoch overload Step(global_step) is used by the training loops to keep
// the closed-form lr exactly aligned with the global step counter on resume.
inline std::shared_ptr<infini_train::LRScheduler> MakeCosineLRScheduler(
    const std::shared_ptr<infini_train::Optimizer> &optimizer, int64_t epochs,
    int64_t steps_per_epoch) {
  CHECK_GT(epochs, 0);
  CHECK_GT(steps_per_epoch, 0);
  const int64_t total_steps = epochs * steps_per_epoch;
  return infini_train::LRScheduler::Create<
      infini_train::lr_schedulers::LambdaLR>(
      optimizer, infini_train::lr_schedulers::LambdaLR::LambdaFunc{
                     [total_steps](int64_t step) {
                       const double progress = static_cast<double>(step) /
                                               static_cast<double>(total_steps);
                       const double clamped = std::min(progress, 1.0);
                       return static_cast<float>(
                           0.5 * (1.0 + std::cos(std::numbers::pi * clamped)));
                     }});
}

}  // namespace cifar10
