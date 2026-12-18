#include "infini_train/include/amp/grad_scaler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/ddp/distributed_optimizer.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace infini_train::amp {
namespace {

void CheckSupportedOptimizer(const Optimizer *optimizer) {
  CHECK(dynamic_cast<const nn::parallel::DistributedOptimizer *>(optimizer) ==
        nullptr)
      << "GradScaler supports plain Optimizer instances only "
         "(DistributedOptimizer/ZeRO is not supported)";
}

}  // namespace

GradScaler::GradScaler(GradScalerOptions options) : options_(options) {
  CHECK(std::isfinite(options_.init_scale) && options_.init_scale > 0.0f)
      << "GradScaler init_scale must be finite and positive";
  CHECK(std::isfinite(options_.growth_factor) && options_.growth_factor > 1.0f)
      << "GradScaler growth_factor must be finite and > 1.0";
  CHECK(std::isfinite(options_.backoff_factor) &&
        options_.backoff_factor > 0.0f && options_.backoff_factor < 1.0f)
      << "GradScaler backoff_factor must be finite and in (0.0, 1.0)";
  CHECK_GE(options_.growth_interval, 1)
      << "GradScaler growth_interval must be >= 1";
  CHECK(std::isfinite(options_.min_scale) && options_.min_scale > 0.0f)
      << "GradScaler min_scale must be finite and positive";
  CHECK(std::isfinite(options_.max_scale) &&
        options_.max_scale >= options_.min_scale)
      << "GradScaler max_scale must be finite and >= min_scale";
  scale_ =
      std::clamp(options_.init_scale, options_.min_scale, options_.max_scale);
}

std::shared_ptr<Tensor> GradScaler::Scale(
    const std::shared_ptr<Tensor> &loss) const {
  CHECK(loss != nullptr);
  if (!options_.enabled) {
    return loss;
  }
  return loss * scale_;
}

bool GradScaler::UnscaleGrads(Optimizer *optimizer) {
  CHECK(optimizer != nullptr);
  if (!options_.enabled) {
    return true;
  }
  CheckSupportedOptimizer(optimizer);
  CHECK(!unscaled_this_step_)
      << "GradScaler::UnscaleGrads called more than once before Update()";

  struct GradGroup {
    Device device;
    DataType dtype = DataType::kFLOAT32;
    std::vector<std::shared_ptr<Tensor>> grads;
  };

  std::vector<GradGroup> groups;
  for (const auto &param : optimizer->params()) {
    if (!param) {
      continue;
    }
    const auto grad = param->grad();
    if (!grad || grad->NumElements() == 0) {
      continue;
    }
    const Device dev = grad->GetDevice();
    const DataType dt = grad->Dtype();
    GradGroup *target = nullptr;
    for (auto &group : groups) {
      if (group.device == dev && group.dtype == dt) {
        target = &group;
        break;
      }
    }
    if (target == nullptr) {
      groups.push_back(GradGroup{dev, dt, {grad}});
    } else {
      target->grads.push_back(grad);
    }
  }

  if (groups.empty()) {
    unscaled_this_step_ = true;
    found_inf_this_step_ = false;
    unscaled_optimizer_ = optimizer;
    return true;
  }

  const float inv_scale = 1.0f / scale_;
  bool any_inf = false;

  for (size_t i = 0; i < groups.size(); ++i) {
    const Device dev = groups[i].device;
    // Process each distinct device once, sharing a single found_inf flag across
    // all dtype groups on that device.
    bool seen_device = false;
    for (size_t prev = 0; prev < i; ++prev) {
      if (groups[prev].device == dev) {
        seen_device = true;
        break;
      }
    }
    if (seen_device) {
      continue;
    }

    core::DeviceGuard guard(dev);
    std::shared_ptr<Tensor> found_inf_dev;
    if (found_inf_ && found_inf_->GetDevice() == dev) {
      found_inf_dev = found_inf_;
    } else {
      found_inf_dev = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                               DataType::kINT32, dev);
      if (!found_inf_) {
        found_inf_ = found_inf_dev;
      }
    }
    found_inf_dev->Fill(0);

    auto kernel = Dispatcher::Instance().GetKernel(
        {dev.type(), "AmpUnscaleAndCheckFinite"});
    for (size_t j = i; j < groups.size(); ++j) {
      if (groups[j].device != dev) {
        continue;
      }
      kernel.Call<void, const std::vector<std::shared_ptr<Tensor>> &,
                  const std::shared_ptr<Tensor> &, float>(
          groups[j].grads, found_inf_dev, inv_scale);
    }

    const Tensor flag_cpu = (dev.type() == Device::DeviceType::kCPU)
                                ? *found_inf_dev
                                : found_inf_dev->To(Device());
    if (*static_cast<const int32_t *>(flag_cpu.DataPtr()) != 0) {
      any_inf = true;
    }
  }

  unscaled_this_step_ = true;
  found_inf_this_step_ = any_inf;
  unscaled_optimizer_ = optimizer;
  return !any_inf;
}

bool GradScaler::Step(Optimizer *optimizer) {
  CHECK(optimizer != nullptr);
  if (!options_.enabled) {
    optimizer->Step();
    return true;
  }
  CheckSupportedOptimizer(optimizer);
  CHECK(!stepped_this_step_)
      << "GradScaler::Step() called more than once before Update()";
  if (!unscaled_this_step_) {
    UnscaleGrads(optimizer);
  } else {
    CHECK_EQ(unscaled_optimizer_, optimizer)
        << "GradScaler::Step() called with a different optimizer than "
           "UnscaleGrads()";
  }
  stepped_this_step_ = true;
  if (found_inf_this_step_) {
    ++skipped_steps_;
    return false;
  }
  optimizer->Step();
  return true;
}

void GradScaler::Update() {
  if (!options_.enabled) {
    return;
  }
  CHECK(unscaled_this_step_)
      << "GradScaler::Update() called before UnscaleGrads() or Step()";
  if (found_inf_this_step_) {
    scale_ = std::max(options_.min_scale, scale_ * options_.backoff_factor);
    growth_tracker_ = 0;
  } else {
    ++growth_tracker_;
    if (growth_tracker_ >= options_.growth_interval) {
      scale_ = std::min(options_.max_scale, scale_ * options_.growth_factor);
      growth_tracker_ = 0;
    }
  }
  unscaled_this_step_ = false;
  stepped_this_step_ = false;
  found_inf_this_step_ = false;
  unscaled_optimizer_ = nullptr;
}

GradScalerState GradScaler::StateDict() const {
  return GradScalerState{scale_, growth_tracker_, skipped_steps_};
}

void GradScaler::LoadStateDict(const GradScalerState &state) {
  CHECK(std::isfinite(state.scale) && state.scale > 0.0f)
      << "GradScaler loaded scale must be finite and positive";
  CHECK_GE(state.growth_tracker, 0)
      << "GradScaler loaded growth_tracker must be non-negative";
  CHECK_GE(state.skipped_steps, 0)
      << "GradScaler loaded skipped_steps must be non-negative";
  scale_ = std::clamp(state.scale, options_.min_scale, options_.max_scale);
  growth_tracker_ = state.growth_tracker;
  skipped_steps_ = state.skipped_steps;
  unscaled_this_step_ = false;
  stepped_this_step_ = false;
  found_inf_this_step_ = false;
  unscaled_optimizer_ = nullptr;
}

bool GradScaler::enabled() const { return options_.enabled; }

float GradScaler::scale() const { return scale_; }

int64_t GradScaler::growth_tracker() const { return growth_tracker_; }

int64_t GradScaler::skipped_steps() const { return skipped_steps_; }

}  // namespace infini_train::amp
