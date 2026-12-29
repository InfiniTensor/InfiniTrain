#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "infini_train/include/device.h"

namespace infini_train::utils {

enum class StrideSupportStatus {
  kDirectStrided = 0,
  kMaterializedFallback = 1,
  kLegacyOpFallback = 2,
  kContiguousCopy = 3,
};

enum class StrideFallbackMode {
  kNone = 0,
  kOpsOnly = 1,
  kAll = 2,
};

struct StrideOpCapability {
  bool forward_strided = false;
  bool backward_strided = false;
};

struct StrideFeedbackRecord {
  std::string op_type;
  std::string phase;
  Device::DeviceType device_type = Device::DeviceType::kCPU;
  StrideSupportStatus status = StrideSupportStatus::kMaterializedFallback;
  std::string reason;
  size_t count = 0;
  std::vector<int64_t> sample_dims;
  std::vector<int64_t> sample_strides;
  size_t sample_offset = 0;
  // Logical bytes written by explicit contiguous conversions in this group.
  size_t copy_bytes = 0;
};

// Centralized, extensible registry and runtime feedback tracker for strided
// tensor execution. Supports:
//   1. Declarative registration of per-(op, device) strided capabilities.
//   2. Structured recording of direct-strided hits, materialization fallbacks,
//      and legacy-op fallbacks with layout diagnostics.
//   3. Runtime fallback controls (via env vars or programmatic API) to revert
//      selected or all operators back to contiguous / legacy execution paths.
class StrideFeedback {
 public:
  static StrideFeedback &Instance();

  // Extensible capability registration for built-in and third-party backends.
  void RegisterOpSupport(const std::string &op_type,
                         Device::DeviceType device_type, bool forward_strided,
                         bool backward_strided);

  // Query whether an operator accepts non-contiguous inputs/gradients on the
  // given device under the current fallback configuration.
  bool AcceptsStridedForward(const std::string &op_type,
                             Device::DeviceType device_type) const;
  bool AcceptsStridedBackward(const std::string &op_type,
                              Device::DeviceType device_type) const;
  const char *FallbackReason(const std::string &op_type) const;

  // Query whether a zero-copy View operator (e.g., Slice/Transpose/Split)
  // should fall back to its legacy eager copy kernel.
  bool ShouldUseLegacyViewOp(const std::string &op_type,
                             Device::DeviceType device_type) const;

  // Record a strided execution or fallback event. Callers typically invoke this
  // only when a tensor is non-contiguous or a legacy fallback is taken so the
  // contiguous fast path pays zero overhead.
  void Record(const std::string &op_type, const std::string &phase,
              Device::DeviceType device_type, StrideSupportStatus status,
              const std::string &reason, const std::vector<int64_t> &dims,
              const std::vector<int64_t> &strides, size_t storage_offset,
              size_t copy_bytes = 0);

  // Runtime configuration helpers (primarily for tests and CLI diagnostics).
  void SetFallbackMode(StrideFallbackMode mode);
  StrideFallbackMode fallback_mode() const;
  void SetFallbackOps(std::unordered_set<std::string> ops);
  std::unordered_set<std::string> fallback_ops() const;
  void SetVerboseLogging(bool enabled);
  void SetEnabled(bool enabled);
  bool enabled() const;

  // Inspection & reporting.
  void ResetStats();
  std::vector<StrideFeedbackRecord> SnapshotRecords() const;
  std::string FormatSummary() const;

 private:
  StrideFeedback();
  ~StrideFeedback();

  void RegisterDefaultCapabilities();
  void LoadEnvironmentConfig();
  bool IsOpForcedFallbackLocked(const std::string &op_type) const;

  mutable std::mutex mutex_;
  std::atomic<bool> enabled_{true};
  std::atomic<bool> verbose_logging_{false};
  std::atomic<bool> dump_on_exit_{false};
  std::atomic<int> fallback_mode_{static_cast<int>(StrideFallbackMode::kNone)};
  std::unordered_set<std::string> fallback_ops_;
  std::unordered_map<std::string, StrideOpCapability> capabilities_;
  std::unordered_map<std::string, StrideFeedbackRecord> records_;
};

const char *StrideSupportStatusToString(StrideSupportStatus status);

}  // namespace infini_train::utils
