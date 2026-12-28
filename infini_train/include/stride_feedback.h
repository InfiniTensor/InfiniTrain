#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace infini_train {

enum class FallbackReason {
  kNone,
  kUnadaptedOp,
  kInnerDimNonContiguous,
  kNonUniformBatchStride,
  kUnsupportedRank,
  kUnsupportedDtype,
  kInternalOverlap,
  kCollectiveBoundary,
  kForcedByEnv,
};

struct FallbackEvent {
  std::string op_name;
  FallbackReason reason = FallbackReason::kNone;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;
  std::string dtype;
  std::string device;
  std::string detail;
};

struct OpFeedbackStats {
  uint64_t zero_copy_hits = 0;
  uint64_t fallback_copies = 0;
  std::unordered_map<FallbackReason, uint64_t> reason_counts;
};

std::string FallbackReasonToString(FallbackReason reason);

// Lightweight, extensible feedback registry tracking strided operator support
// and contiguous() fallback reasons, plus an environment/runtime switch to
// force legacy contiguous fallback during debugging or regression triage.
class StrideFeedback {
 public:
  using FallbackCallback = std::function<void(const FallbackEvent &)>;

  static StrideFeedback &Instance();

  bool Enabled() const;
  void SetEnabled(bool enabled);

  bool VerboseLog() const;
  void SetVerboseLog(bool verbose);

  bool ForceContiguousFallback() const;
  void SetForceContiguousFallback(bool force);

  bool PureViewOnly() const;
  void SetPureViewOnly(bool pure_view_only);

  void RecordZeroCopyHit(const std::string &op_name);
  void RecordFallback(const std::string &op_name, FallbackReason reason,
                      const std::vector<int64_t> &dims,
                      const std::vector<int64_t> &strides,
                      const std::string &detail = "",
                      const std::string &dtype = "",
                      const std::string &device = "");

  void RegisterCallback(FallbackCallback callback);
  void ClearCallbacks();

  std::unordered_map<std::string, OpFeedbackStats> GetStats() const;
  void Reset();
  std::string FormatReport() const;

 private:
  StrideFeedback();
  ~StrideFeedback();

  bool print_on_exit_{false};
  std::atomic<bool> enabled_{false};
  std::atomic<bool> verbose_log_{false};
  std::atomic<bool> force_contiguous_fallback_{false};
  std::atomic<bool> pure_view_only_{false};

  mutable std::mutex mutex_;
  std::unordered_map<std::string, OpFeedbackStats> stats_;
  std::vector<FallbackCallback> callbacks_;
};

}  // namespace infini_train
