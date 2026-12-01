#include "infini_train/include/stride_feedback.h"

#include <cstdlib>
#include <sstream>
#include <string_view>

#include "glog/logging.h"

#include "infini_train/include/utils/string_utils.h"

namespace infini_train {
namespace {
bool Enabled(const char *name) {
  const char *value = std::getenv(name);
  return value && std::string_view(value) == "1";
}
}  // namespace

StrideFeedback &StrideFeedback::Instance() {
  static StrideFeedback feedback;
  static const bool registered = [] {
    for (auto device : {Device::DeviceType::kCPU, Device::DeviceType::kCUDA}) {
      feedback.RegisterWrites({device, "Fill"}, {0});
      feedback.RegisterWrites({device, "StridedCopyInto"}, {1});
      feedback.RegisterWrites({device, "AccumulateGrad"}, {2});
      feedback.RegisterWrites({device, "AdamAccumulateGrad"}, {1, 2, 3});
    }
    return true;
  }();
  return feedback;
}

void StrideFeedback::RegisterWrites(const Key &key, std::set<size_t> indices) {
  std::lock_guard lock(mutex_);
  writes_[key] = std::move(indices);
}

bool StrideFeedback::MayWrite(const Key &key, size_t index) const {
  std::lock_guard lock(mutex_);
  const auto it = writes_.find(key);
  return it == writes_.end() || it->second.contains(index);
}

void StrideFeedback::RegisterStrideAware(const Key &key) {
  std::lock_guard lock(mutex_);
  aware_.insert(key);
}

bool StrideFeedback::ForceContiguous() {
  return Enabled("INFINI_TRAIN_FORCE_CONTIGUOUS");
}

bool StrideFeedback::IsStrideAware(const Key &key) const {
  std::lock_guard lock(mutex_);
  return !ForceContiguous() && aware_.contains(key);
}

void StrideFeedback::RecordFallback(const std::string &name,
                                   const std::string &reason,
                                   const std::vector<int64_t> &dims,
                                   const std::vector<int64_t> &strides) {
  std::lock_guard lock(mutex_);
  auto &[count, last] = stats_[name];
  ++count;
  last = reason;
  if (Enabled("INFINI_TRAIN_STRIDE_FEEDBACK")) {
    LOG(INFO) << name << ": " << reason << " dims=" << utils::DimsToString(dims)
              << " strides=" << utils::DimsToString(strides);
  }
}

std::string StrideFeedback::Summary() const {
  std::lock_guard lock(mutex_);
  std::ostringstream result;
  for (const auto &[name, stat] : stats_) {
    result << name << ": " << stat.first << " (" << stat.second << ")\n";
  }
  return result.str();
}

void StrideFeedback::Reset() {
  std::lock_guard lock(mutex_);
  stats_.clear();
  copies_ = 0;
}
}  // namespace infini_train
