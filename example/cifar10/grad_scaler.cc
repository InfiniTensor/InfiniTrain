#include "example/cifar10/grad_scaler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {

GradScaler::GradScaler(bool enabled, float init_scale, float growth_factor,
                       float backoff_factor, int64_t growth_interval,
                       float min_scale, float max_scale)
    : enabled_(enabled),
      scale_(init_scale),
      growth_factor_(growth_factor),
      backoff_factor_(backoff_factor),
      growth_interval_(growth_interval),
      min_scale_(min_scale),
      max_scale_(max_scale) {
  CHECK_GT(scale_, 0.0f) << "GradScaler: init_scale must be > 0";
  CHECK_GT(growth_factor_, 1.0f) << "GradScaler: growth_factor must be > 1";
  CHECK_GT(backoff_factor_, 0.0f) << "GradScaler: backoff_factor must be > 0";
  CHECK_LT(backoff_factor_, 1.0f) << "GradScaler: backoff_factor must be < 1";
  CHECK_GT(growth_interval_, 0) << "GradScaler: growth_interval must be > 0";
  CHECK_GT(min_scale_, 0.0f) << "GradScaler: min_scale must be > 0";
  CHECK_GE(max_scale_, min_scale_) << "GradScaler: max_scale must >= min_scale";
}

void GradScaler::ScaleAndBackward(const std::shared_ptr<Tensor> &loss) {
  CHECK(loss != nullptr) << "GradScaler: loss must not be null";
  if (!enabled_) {
    loss->Backward();
    return;
  }
  const auto device = loss->GetDevice();
  if (scale_tensor_ == nullptr || scale_tensor_->GetDevice() != device ||
      scale_tensor_->Dtype() != loss->Dtype()) {
    scale_tensor_ =
        std::make_shared<Tensor>(std::vector<int64_t>{}, loss->Dtype(), device);
    cached_scale_value_ = -1.0f;
  }
  if (cached_scale_value_ != scale_) {
    scale_tensor_->Fill(scale_);
    cached_scale_value_ = scale_;
  }
  loss->Backward(scale_tensor_);
}

bool GradScaler::UnscaleAndStep(Optimizer &optimizer, Device device,
                                int ddp_world_size,
                                const nn::parallel::ProcessGroup *ddp_pg) {
  if (!enabled_) {
    optimizer.Step();
    return true;
  }

  if (found_inf_ == nullptr || found_inf_->GetDevice() != device) {
    found_inf_ = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                          DataType::kFLOAT32, device);
  }
  found_inf_->Fill(0.0f);

  const float inv_scale = 1.0f / scale_;
  active_grads_.clear();
  const auto &params = optimizer.Parameters();
  if (active_grads_.capacity() < params.size()) {
    active_grads_.reserve(params.size());
  }
  bool can_batch = true;
  DataType batch_dtype = DataType::kFLOAT32;
  for (const auto &param : params) {
    const auto &grad = param->grad();
    if (grad == nullptr) {
      continue;
    }
    if (active_grads_.empty()) {
      batch_dtype = grad->Dtype();
    } else if (grad->Dtype() != batch_dtype) {
      can_batch = false;
    }
    if (grad->GetDevice() != device) {
      can_batch = false;
    }
    active_grads_.push_back(grad);
  }

  if (!active_grads_.empty()) {
    core::DeviceGuard guard(device);
    if (can_batch && active_grads_.size() > 1 &&
        Dispatcher::Instance().HasKernel(
            {device.type(), "UnscaleGradsAndCheckInfBatch"})) {
      auto batch_kernel = Dispatcher::Instance().GetKernel(
          {device.type(), "UnscaleGradsAndCheckInfBatch"});
      const auto *grads_ptr = &active_grads_;
      batch_kernel.Call<void>(grads_ptr, inv_scale, found_inf_);
    } else {
      auto unscale_kernel = Dispatcher::Instance().GetKernel(
          {device.type(), "UnscaleGradAndCheckInf"});
      for (const auto &grad : active_grads_) {
        unscale_kernel.Call<void>(grad, inv_scale, found_inf_);
      }
    }
  }

  if (ddp_world_size > 1 && ddp_pg != nullptr) {
    nn::parallel::comm::AllReduce(
        found_inf_, nn::parallel::comm::ReduceOpType::kSum, ddp_pg);
  }

  float found_inf_val = 0.0f;
  if (device.IsCPU()) {
    found_inf_val = static_cast<const float *>(found_inf_->DataPtr())[0];
  } else {
    core::DeviceGuard guard(device);
    auto *impl = core::GetDeviceGuardImpl(device.type());
    auto *stream = impl->GetStream(device);
    impl->MemcpyAsync(&found_inf_val, found_inf_->DataPtr(), sizeof(float),
                      core::MemcpyKind::kD2H, stream);
    impl->SynchronizeStream(stream);
  }

  if (found_inf_val > 0.0f) {
    scale_ = std::max(min_scale_, scale_ * backoff_factor_);
    growth_tracker_ = 0;
    ++skipped_steps_;
    return false;
  }

  optimizer.Step();
  ++growth_tracker_;
  if (growth_tracker_ >= growth_interval_) {
    scale_ = std::min(max_scale_, scale_ * growth_factor_);
    growth_tracker_ = 0;
  }
  return true;
}

bool GradScaler::enabled() const { return enabled_; }

float GradScaler::scale() const { return scale_; }

int64_t GradScaler::growth_tracker() const { return growth_tracker_; }

int64_t GradScaler::skipped_steps() const { return skipped_steps_; }

void GradScaler::LoadState(float scale, int64_t growth_tracker,
                           int64_t skipped_steps) {
  CHECK(std::isfinite(scale) && scale > 0.0f)
      << "GradScaler: loaded scale must be positive and finite";
  CHECK_GE(growth_tracker, 0)
      << "GradScaler: loaded growth_tracker must be >= 0";
  CHECK_GE(skipped_steps, 0) << "GradScaler: loaded skipped_steps must be >= 0";
  scale_ = std::clamp(scale, min_scale_, max_scale_);
  growth_tracker_ = growth_tracker;
  skipped_steps_ = skipped_steps;
  cached_scale_value_ = -1.0f;
}

}  // namespace infini_train::vision
