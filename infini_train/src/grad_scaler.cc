#include "infini_train/include/grad_scaler.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <istream>
#include <ostream>
#include <string>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train {

GradScaler::GradScaler(bool enabled, float init_scale, float growth_factor,
                       float backoff_factor, int64_t growth_interval)
    : enabled_(enabled),
      scale_(init_scale),
      growth_factor_(growth_factor),
      backoff_factor_(backoff_factor),
      growth_interval_(growth_interval) {
  CHECK(std::isfinite(init_scale) && init_scale > 0.0f);
  CHECK(std::isfinite(growth_factor) && growth_factor > 1.0f);
  CHECK(std::isfinite(backoff_factor) && backoff_factor > 0.0f &&
        backoff_factor < 1.0f);
  CHECK_GT(growth_interval, 0);
}

std::shared_ptr<Tensor> GradScaler::Scale(
    const std::shared_ptr<Tensor> &loss) const {
  if (!enabled_) {
    return loss;
  }
  return loss * scale_;
}

bool GradScaler::UnscaleAndCheckInf(
    const std::vector<std::shared_ptr<Tensor>> &params) const {
  if (!enabled_) {
    return false;
  }
  struct DeviceGroup {
    Device device;
    std::vector<std::shared_ptr<Tensor>> grads;
  };
  std::vector<DeviceGroup> groups;
  for (const auto &param : params) {
    if (!param || !param->grad()) {
      continue;
    }
    const auto grad = param->grad();
    const auto dev = grad->GetDevice();
    DeviceGroup *group = nullptr;
    for (auto &candidate : groups) {
      if (candidate.device == dev) {
        group = &candidate;
        break;
      }
    }
    if (group == nullptr) {
      groups.push_back(DeviceGroup{.device = dev});
      group = &groups.back();
    }
    group->grads.push_back(grad);
  }
  if (groups.empty()) {
    return false;
  }

  const float inv_scale = 1.0f / scale_;
  bool any_inf = false;
  for (const auto &group : groups) {
    core::DeviceGuard guard(group.device);
    auto found_inf = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                              DataType::kFLOAT32, group.device);
    found_inf->Fill(0.0f);
    auto kernel = Dispatcher::Instance().GetKernel(
        {group.device.type(), "UnscaleAndCheckInf"});
    for (const auto &grad : group.grads) {
      kernel.Call<void>(grad, inv_scale, found_inf);
    }
    auto host_flag = found_inf->To(Device());
    const float flag_val = static_cast<const float *>(host_flag.DataPtr())[0];
    if (!std::isfinite(flag_val) || flag_val > 0.0f) {
      any_inf = true;
    }
  }
  return any_inf;
}

void GradScaler::Update(bool found_inf) {
  if (!enabled_) {
    return;
  }
  if (found_inf) {
    scale_ = std::max(scale_ * backoff_factor_, 1.0f);
    growth_tracker_ = 0;
    ++skipped_steps_;
    return;
  }
  ++growth_tracker_;
  if (growth_tracker_ >= growth_interval_) {
    const float candidate = scale_ * growth_factor_;
    if (std::isfinite(candidate)) {
      scale_ = candidate;
    }
    growth_tracker_ = 0;
  }
}

void GradScaler::Save(std::ostream &out) const {
  out << std::format("{} {} {} {} {} {}\n", scale_, growth_factor_,
                     backoff_factor_, growth_interval_, growth_tracker_,
                     skipped_steps_);
  CHECK(out.good()) << "Failed to save GradScaler state";
}

void GradScaler::Load(std::istream &in) {
  float scale, growth, backoff;
  int64_t interval, tracker, skipped;
  CHECK(in >> scale >> growth >> backoff >> interval >> tracker >> skipped)
      << "Invalid GradScaler state";
  CHECK(std::isfinite(growth) && tracker >= 0 && tracker < interval &&
        skipped >= 0);
  *this = GradScaler(enabled_, scale, growth, backoff, interval);
  growth_tracker_ = tracker;
  skipped_steps_ = skipped;
}

bool GradScaler::enabled() const { return enabled_; }

float GradScaler::scale() const { return scale_; }

int64_t GradScaler::growth_tracker() const { return growth_tracker_; }

int64_t GradScaler::skipped_steps() const { return skipped_steps_; }

}  // namespace infini_train
