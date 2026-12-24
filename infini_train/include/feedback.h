#pragma once

#include <cstdint>
#include <iosfwd>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "infini_train/include/device.h"

namespace infini_train {

class Tensor;

enum class StrideSupportStatus : int8_t {
  kNativeSupported = 0,
  kMetadataZeroCopy = 1,
  kGemmTransposedOrStrided = 2,
  kFallbackContiguous = 3,
  kLegacyKernelFallback = 4,
  kMaterializationCacheHit = 5,
  kPlannerDecision = 6,
};

enum class FallbackReason : int8_t {
  kNone = 0,
  kKernelNotStrideAware = 1,
  kBackendUnsupportedLayout = 2,
  kBroadcastOrZeroStrideUnsupported = 3,
  kNonUniformBatchStride = 4,
  kRankOrDimExceedsKernelLimit = 5,
  kCommunicationRequiresContiguous = 6,
  kForcedLegacyFallback = 7,
};

const char *StrideSupportStatusToString(StrideSupportStatus status);
const char *FallbackReasonToString(FallbackReason reason);

struct FeedbackEvent {
  std::string op_name;
  Device::DeviceType device_type = Device::DeviceType::kCPU;
  StrideSupportStatus status = StrideSupportStatus::kNativeSupported;
  FallbackReason reason = FallbackReason::kNone;
  std::string tensor_role;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;
  int64_t storage_offset = 0;
  bool is_contiguous = true;
  uint64_t storage_id = 0;
  uint64_t num_bytes = 0;
  std::string detail;
};

struct FeedbackAggregateEntry {
  std::string op_name;
  Device::DeviceType device_type = Device::DeviceType::kCPU;
  StrideSupportStatus status = StrideSupportStatus::kNativeSupported;
  FallbackReason reason = FallbackReason::kNone;
  std::string tensor_role;
  uint64_t count = 0;
  uint64_t total_bytes = 0;
  uint64_t unique_storage_count = 0;
  std::vector<int64_t> sample_dims;
  std::vector<int64_t> sample_strides;
  int64_t sample_offset = 0;
  std::string sample_detail;
};

/**
 * @brief Tracks operator stride support, contiguous materialization fallbacks,
 *        and optional legacy-kernel fallback toggles for debugging & profiling.
 */
class FeedbackManager {
 public:
  static FeedbackManager &Instance();

  void SetEnabled(bool enabled);
  bool IsEnabled() const;

  void SetVerboseLogging(bool verbose);
  bool IsVerboseLogging() const;

  void SetForceLegacyFallback(bool force);
  bool ForceLegacyFallback() const;

  void SetOpForceLegacyFallback(const std::string &op_name, bool force);
  bool ShouldForceLegacy(const std::string &op_name) const;

  void Record(const FeedbackEvent &event);

  void RecordZeroCopyView(const std::string &op_name,
                          Device::DeviceType device_type, const Tensor &tensor,
                          const std::string &detail = "");

  void RecordNativeStride(const std::string &op_name,
                          Device::DeviceType device_type, const Tensor &tensor,
                          const std::string &tensor_role = "input",
                          const std::string &detail = "");

  void RecordGemmFastPath(const std::string &op_name,
                          Device::DeviceType device_type, const Tensor &tensor,
                          const std::string &tensor_role = "input",
                          const std::string &detail = "");

  void RecordPlannerDecision(const std::string &op_name,
                             Device::DeviceType device_type,
                             const std::string &decision_role,
                             uint64_t num_bytes, const std::string &detail);

  std::shared_ptr<Tensor> EnsureContiguous(
      const std::shared_ptr<Tensor> &tensor, const std::string &op_name,
      const std::string &tensor_role, FallbackReason reason,
      const std::string &detail = "");

  std::vector<FeedbackAggregateEntry> GetSummary() const;
  uint64_t GetFallbackCount(const std::string &op_name = "") const;
  uint64_t GetStatusCount(StrideSupportStatus status,
                          const std::string &op_name = "") const;
  uint64_t GetTotalFallbackBytes() const;
  uint64_t GetMaterializationCacheHits() const;
  void ClearMaterializationCache();

  std::string FormatReport() const;
  void Report(std::ostream &os) const;
  void ReportToFile(const std::string &file_path) const;
  void Reset();

 private:
  FeedbackManager();

  struct Key {
    std::string op_name;
    Device::DeviceType device_type;
    StrideSupportStatus status;
    FallbackReason reason;
    std::string tensor_role;

    bool operator<(const Key &other) const;
  };

  mutable std::mutex mutex_;
  bool enabled_ = true;
  bool verbose_logging_ = false;
  bool force_legacy_fallback_ = false;
  std::unordered_set<std::string> forced_legacy_ops_;
  struct AggregateRecord {
    FeedbackAggregateEntry entry;
    std::unordered_set<uint64_t> seen_storages;
  };
  std::map<Key, AggregateRecord> aggregates_;
};

}  // namespace infini_train
