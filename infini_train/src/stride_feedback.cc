#include "infini_train/include/stride_feedback.h"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string_view>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/stride_utils.h"

namespace infini_train {

namespace {

bool ParseEnvBool(const char *name) {
  const char *val = std::getenv(name);
  if (val == nullptr) {
    return false;
  }
  const std::string_view sv(val);
  return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON";
}

}  // namespace

std::string FallbackReasonToString(FallbackReason reason) {
  switch (reason) {
    case FallbackReason::kNone:
      return "None";
    case FallbackReason::kUnadaptedOp:
      return "UnadaptedOp";
    case FallbackReason::kInnerDimNonContiguous:
      return "InnerDimNonContiguous";
    case FallbackReason::kNonUniformBatchStride:
      return "NonUniformBatchStride";
    case FallbackReason::kUnsupportedRank:
      return "UnsupportedRank";
    case FallbackReason::kUnsupportedDtype:
      return "UnsupportedDtype";
    case FallbackReason::kInternalOverlap:
      return "InternalOverlap";
    case FallbackReason::kCollectiveBoundary:
      return "CollectiveBoundary";
    case FallbackReason::kForcedByEnv:
      return "ForcedByEnv";
  }
  return "Unknown";
}

StrideFeedback::StrideFeedback() {
  const bool env_enabled = ParseEnvBool("INFINITRAIN_STRIDE_FEEDBACK");
  enabled_.store(env_enabled, std::memory_order_relaxed);
  verbose_log_.store(ParseEnvBool("INFINITRAIN_STRIDE_FEEDBACK_VERBOSE"),
                     std::memory_order_relaxed);
  force_contiguous_fallback_.store(ParseEnvBool("INFINITRAIN_FORCE_CONTIGUOUS"),
                                   std::memory_order_relaxed);
  pure_view_only_.store(ParseEnvBool("INFINITRAIN_PURE_VIEW_ONLY"),
                        std::memory_order_relaxed);
  print_on_exit_ = env_enabled;
}

StrideFeedback::~StrideFeedback() {
  if (!print_on_exit_ || !enabled_.load(std::memory_order_relaxed)) {
    return;
  }
  bool has_stats = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    has_stats = !stats_.empty();
  }
  if (has_stats) {
    std::fprintf(stderr, "\n%s", FormatReport().c_str());
    std::fflush(stderr);
  }
}

StrideFeedback &StrideFeedback::Instance() {
  static StrideFeedback instance;
  return instance;
}

bool StrideFeedback::Enabled() const {
  return enabled_.load(std::memory_order_relaxed);
}

void StrideFeedback::SetEnabled(bool enabled) {
  enabled_.store(enabled, std::memory_order_relaxed);
}

bool StrideFeedback::VerboseLog() const {
  return verbose_log_.load(std::memory_order_relaxed);
}

void StrideFeedback::SetVerboseLog(bool verbose) {
  verbose_log_.store(verbose, std::memory_order_relaxed);
}

bool StrideFeedback::ForceContiguousFallback() const {
  return force_contiguous_fallback_.load(std::memory_order_relaxed);
}

void StrideFeedback::SetForceContiguousFallback(bool force) {
  force_contiguous_fallback_.store(force, std::memory_order_relaxed);
}

bool StrideFeedback::PureViewOnly() const {
  return pure_view_only_.load(std::memory_order_relaxed);
}

void StrideFeedback::SetPureViewOnly(bool pure_view_only) {
  pure_view_only_.store(pure_view_only, std::memory_order_relaxed);
}

void StrideFeedback::RecordZeroCopyHit(const std::string &op_name) {
  if (!enabled_.load(std::memory_order_relaxed)) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  stats_[op_name].zero_copy_hits += 1;
}

void StrideFeedback::RecordFallback(const std::string &op_name,
                                    FallbackReason reason,
                                    const std::vector<int64_t> &dims,
                                    const std::vector<int64_t> &strides,
                                    const std::string &detail,
                                    const std::string &dtype,
                                    const std::string &device) {
  if (!enabled_.load(std::memory_order_relaxed)) {
    return;
  }
  std::vector<FallbackCallback> callbacks_copy;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto &entry = stats_[op_name];
    entry.fallback_copies += 1;
    entry.reason_counts[reason] += 1;
    callbacks_copy = callbacks_;
  }
  if (!callbacks_copy.empty()) {
    FallbackEvent event{
        .op_name = op_name,
        .reason = reason,
        .dims = dims,
        .strides = strides,
        .dtype = dtype,
        .device = device,
        .detail = detail,
    };
    for (const auto &cb : callbacks_copy) {
      if (cb) {
        cb(event);
      }
    }
  }
  if (verbose_log_.load(std::memory_order_relaxed)) {
    LOG(INFO) << "[StrideFeedback] op=" << op_name
              << " fallback_reason=" << FallbackReasonToString(reason)
              << " dims=" << FormatInt64Vector(dims)
              << " strides=" << FormatInt64Vector(strides)
              << (dtype.empty() ? "" : (" dtype=" + dtype))
              << (device.empty() ? "" : (" device=" + device))
              << (detail.empty() ? "" : (" detail=" + detail));
  }
}

void StrideFeedback::RegisterCallback(FallbackCallback callback) {
  std::lock_guard<std::mutex> lock(mutex_);
  callbacks_.push_back(std::move(callback));
}

void StrideFeedback::ClearCallbacks() {
  std::lock_guard<std::mutex> lock(mutex_);
  callbacks_.clear();
}

std::unordered_map<std::string, OpFeedbackStats> StrideFeedback::GetStats()
    const {
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

void StrideFeedback::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  stats_.clear();
}

std::string StrideFeedback::FormatReport() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::ostringstream oss;
  oss << "=== InfiniTrain StrideFeedback Report ===\n";
  for (const auto &[op_name, stat] : stats_) {
    oss << "  op=" << op_name << " zero_copy_hits=" << stat.zero_copy_hits
        << " fallback_copies=" << stat.fallback_copies;
    if (!stat.reason_counts.empty()) {
      oss << " reasons={";
      bool first = true;
      for (const auto &[reason, count] : stat.reason_counts) {
        if (!first) {
          oss << ", ";
        }
        oss << FallbackReasonToString(reason) << ":" << count;
        first = false;
      }
      oss << "}";
    }
    oss << "\n";
  }
  return oss.str();
}

}  // namespace infini_train
