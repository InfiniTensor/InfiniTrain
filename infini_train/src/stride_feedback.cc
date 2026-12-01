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
  return feedback;
}

void StrideFeedback::RegisterStrideAware(const std::string &name) {
  std::lock_guard lock(mutex_);
  aware_.insert(name);
}

bool StrideFeedback::IsStrideAware(const std::string &name) const {
  std::lock_guard lock(mutex_);
  return !Enabled("INFINI_TRAIN_FORCE_CONTIGUOUS") && aware_.contains(name);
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
}
}  // namespace infini_train
