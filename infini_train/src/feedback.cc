#include "infini_train/include/feedback.h"

#include <atomic>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/storage_impl.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {

std::string FormatIntVec(const std::vector<int64_t> &vec) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < vec.size(); ++i) {
    if (i > 0) {
      oss << ",";
    }
    oss << vec[i];
  }
  oss << "]";
  return oss.str();
}

std::string DeviceTypeToString(Device::DeviceType type) {
  switch (type) {
    case Device::DeviceType::kCPU:
      return "cpu";
    case Device::DeviceType::kCUDA:
      return "cuda";
    case Device::DeviceType::kPrivateUse1:
      return "privateuse1";
    default:
      break;
  }
  return "unknown";
}

std::atomic<bool> &FeedbackManagerAliveFlag() {
  static std::atomic<bool> alive{false};
  return alive;
}

struct FeedbackLifetimeGuard {
  ~FeedbackLifetimeGuard() { FeedbackManagerAliveFlag().store(false); }
};

void DumpFeedbackReportOnExit() {
  if (!FeedbackManagerAliveFlag().load()) {
    return;
  }
  const char *report_path = std::getenv("INFINITRAIN_FEEDBACK_REPORT_PATH");
  if (report_path != nullptr && report_path[0] != '\0') {
    FeedbackManager::Instance().ReportToFile(report_path);
  }
}

struct MatCacheKey {
  uint64_t storage_id;
  uint64_t storage_version;
  int64_t storage_offset;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;
  int dtype;
  int dev_type;
  int dev_idx;
  bool operator<(const MatCacheKey &o) const {
    return std::tie(storage_id, storage_version, storage_offset, dims, strides,
                    dtype, dev_type, dev_idx) <
           std::tie(o.storage_id, o.storage_version, o.storage_offset, o.dims,
                    o.strides, o.dtype, o.dev_type, o.dev_idx);
  }
};

struct MaterializationReuseCache {
  static constexpr size_t kMaxCacheBytes = 32ULL << 20;   // 32 MB budget
  static constexpr size_t kMaxEntryBytes = 8ULL << 20;    // <= 8 MB per entry
  std::mutex mu;
  std::map<MatCacheKey, std::shared_ptr<Tensor>> entries;
  std::deque<MatCacheKey> fifo;
  size_t cached_bytes = 0;
};

MaterializationReuseCache &GetMaterializationCache() {
  // Heap-allocated to prevent static teardown races with backend streams.
  static auto *cache = new MaterializationReuseCache();
  return *cache;
}

}  // namespace

const char *StrideSupportStatusToString(StrideSupportStatus status) {
  switch (status) {
    case StrideSupportStatus::kNativeSupported:
      return "NativeSupported";
    case StrideSupportStatus::kMetadataZeroCopy:
      return "MetadataZeroCopy";
    case StrideSupportStatus::kGemmTransposedOrStrided:
      return "GemmTransposedOrStrided";
    case StrideSupportStatus::kFallbackContiguous:
      return "FallbackContiguous";
    case StrideSupportStatus::kLegacyKernelFallback:
      return "LegacyKernelFallback";
    case StrideSupportStatus::kMaterializationCacheHit:
      return "MaterializationCacheHit";
    case StrideSupportStatus::kPlannerDecision:
      return "PlannerDecision";
  }
  return "Unknown";
}

const char *FallbackReasonToString(FallbackReason reason) {
  switch (reason) {
    case FallbackReason::kNone:
      return "None";
    case FallbackReason::kKernelNotStrideAware:
      return "KernelNotStrideAware";
    case FallbackReason::kBackendUnsupportedLayout:
      return "BackendUnsupportedLayout";
    case FallbackReason::kBroadcastOrZeroStrideUnsupported:
      return "BroadcastOrZeroStrideUnsupported";
    case FallbackReason::kNonUniformBatchStride:
      return "NonUniformBatchStride";
    case FallbackReason::kRankOrDimExceedsKernelLimit:
      return "RankOrDimExceedsKernelLimit";
    case FallbackReason::kCommunicationRequiresContiguous:
      return "CommunicationRequiresContiguous";
    case FallbackReason::kForcedLegacyFallback:
      return "ForcedLegacyFallback";
  }
  return "Unknown";
}

bool FeedbackManager::Key::operator<(const Key &other) const {
  return std::tie(op_name, device_type, status, reason, tensor_role) <
         std::tie(other.op_name, other.device_type, other.status, other.reason,
                  other.tensor_role);
}

FeedbackManager::FeedbackManager() {
  const char *verbose_env = std::getenv("INFINITRAIN_FEEDBACK_VERBOSE");
  verbose_logging_ =
      verbose_env != nullptr && std::string(verbose_env) == "1";

  const char *legacy_env = std::getenv("INFINITRAIN_FORCE_LEGACY_VIEW");
  force_legacy_fallback_ =
      legacy_env != nullptr && std::string(legacy_env) == "1";
}

FeedbackManager &FeedbackManager::Instance() {
  static FeedbackManager instance;
  static FeedbackLifetimeGuard lifetime_guard;
  static const bool registered = []() {
    FeedbackManagerAliveFlag().store(true);
    std::atexit(DumpFeedbackReportOnExit);
    return true;
  }();
  (void)registered;
  (void)lifetime_guard;
  return instance;
}

void FeedbackManager::SetEnabled(bool enabled) {
  std::lock_guard<std::mutex> lock(mutex_);
  enabled_ = enabled;
}

bool FeedbackManager::IsEnabled() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return enabled_;
}

void FeedbackManager::SetVerboseLogging(bool verbose) {
  std::lock_guard<std::mutex> lock(mutex_);
  verbose_logging_ = verbose;
}

bool FeedbackManager::IsVerboseLogging() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return verbose_logging_;
}

void FeedbackManager::SetForceLegacyFallback(bool force) {
  std::lock_guard<std::mutex> lock(mutex_);
  force_legacy_fallback_ = force;
}

bool FeedbackManager::ForceLegacyFallback() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return force_legacy_fallback_;
}

void FeedbackManager::SetOpForceLegacyFallback(const std::string &op_name,
                                               bool force) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (force) {
    forced_legacy_ops_.insert(op_name);
  } else {
    forced_legacy_ops_.erase(op_name);
  }
}

bool FeedbackManager::ShouldForceLegacy(const std::string &op_name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return force_legacy_fallback_ || forced_legacy_ops_.contains(op_name);
}

void FeedbackManager::Record(const FeedbackEvent &event) {
  bool should_log = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_) {
      return;
    }
    Key key{event.op_name, event.device_type, event.status, event.reason,
            event.tensor_role};
    auto &rec = aggregates_[key];
    auto &entry = rec.entry;
    if (entry.count == 0) {
      entry.op_name = event.op_name;
      entry.device_type = event.device_type;
      entry.status = event.status;
      entry.reason = event.reason;
      entry.tensor_role = event.tensor_role;
      entry.sample_dims = event.dims;
      entry.sample_strides = event.strides;
      entry.sample_offset = event.storage_offset;
      entry.sample_detail = event.detail;
    }
    ++entry.count;
    entry.total_bytes += event.num_bytes;
    if (event.storage_id != 0 && rec.seen_storages.size() < 4096) {
      rec.seen_storages.insert(event.storage_id);
      entry.unique_storage_count = rec.seen_storages.size();
    }
    should_log = verbose_logging_;
  }

  if (should_log) {
    LOG(INFO) << "[StrideFeedback] op=" << event.op_name
              << " device=" << DeviceTypeToString(event.device_type)
              << " status=" << StrideSupportStatusToString(event.status)
              << " reason=" << FallbackReasonToString(event.reason)
              << " role=" << event.tensor_role
              << " dims=" << FormatIntVec(event.dims)
              << " strides=" << FormatIntVec(event.strides)
              << " offset=" << event.storage_offset
              << " detail=" << event.detail;
  }
}

void FeedbackManager::RecordZeroCopyView(const std::string &op_name,
                                         Device::DeviceType device_type,
                                         const Tensor &tensor,
                                         const std::string &detail) {
  Record(FeedbackEvent{
      .op_name = op_name,
      .device_type = device_type,
      .status = StrideSupportStatus::kMetadataZeroCopy,
      .reason = FallbackReason::kNone,
      .tensor_role = "output",
      .dims = tensor.Dims(),
      .strides = tensor.Strides(),
      .storage_offset = tensor.StorageOffset(),
      .is_contiguous = tensor.IsContiguous(),
      .storage_id = tensor.Storage()->UniqueId(),
      .num_bytes = tensor.SizeInBytes(),
      .detail = detail,
  });
}

void FeedbackManager::RecordNativeStride(const std::string &op_name,
                                         Device::DeviceType device_type,
                                         const Tensor &tensor,
                                         const std::string &tensor_role,
                                         const std::string &detail) {
  if (tensor.IsContiguous()) {
    return;
  }
  Record(FeedbackEvent{
      .op_name = op_name,
      .device_type = device_type,
      .status = StrideSupportStatus::kNativeSupported,
      .reason = FallbackReason::kNone,
      .tensor_role = tensor_role,
      .dims = tensor.Dims(),
      .strides = tensor.Strides(),
      .storage_offset = tensor.StorageOffset(),
      .is_contiguous = false,
      .storage_id = tensor.Storage()->UniqueId(),
      .num_bytes = tensor.SizeInBytes(),
      .detail = detail,
  });
}

void FeedbackManager::RecordGemmFastPath(const std::string &op_name,
                                         Device::DeviceType device_type,
                                         const Tensor &tensor,
                                         const std::string &tensor_role,
                                         const std::string &detail) {
  if (tensor.IsContiguous()) {
    return;
  }
  Record(FeedbackEvent{
      .op_name = op_name,
      .device_type = device_type,
      .status = StrideSupportStatus::kGemmTransposedOrStrided,
      .reason = FallbackReason::kNone,
      .tensor_role = tensor_role,
      .dims = tensor.Dims(),
      .strides = tensor.Strides(),
      .storage_offset = tensor.StorageOffset(),
      .is_contiguous = false,
      .storage_id = tensor.Storage()->UniqueId(),
      .num_bytes = tensor.SizeInBytes(),
      .detail = detail,
  });
}

void FeedbackManager::RecordPlannerDecision(const std::string &op_name,
                                            Device::DeviceType device_type,
                                            const std::string &decision_role,
                                            uint64_t num_bytes,
                                            const std::string &detail) {
  Record(FeedbackEvent{
      .op_name = op_name,
      .device_type = device_type,
      .status = StrideSupportStatus::kPlannerDecision,
      .reason = FallbackReason::kNone,
      .tensor_role = decision_role,
      .is_contiguous = false,
      .num_bytes = num_bytes,
      .detail = detail,
  });
}

std::shared_ptr<Tensor> FeedbackManager::EnsureContiguous(
    const std::shared_ptr<Tensor> &tensor, const std::string &op_name,
    const std::string &tensor_role, FallbackReason reason,
    const std::string &detail) {
  if (!tensor || tensor->IsContiguous()) {
    return tensor;
  }
  const auto &storage = tensor->Storage();
  const size_t nbytes = tensor->SizeInBytes();
  const Device dev = tensor->GetDevice();

  // Storage-version-guarded Materialization Reuse Cache for immutable
  // non-grad views (e.g., repeated causal mask slices such as GPT-2 mask==0).
  const bool cache_eligible =
      !tensor->requires_grad() && nbytes > 0 &&
      nbytes <= MaterializationReuseCache::kMaxEntryBytes &&
      dev.type() != Device::DeviceType::kCPU;
  MatCacheKey cache_key{};
  if (cache_eligible) {
    cache_key = MatCacheKey{
        storage->UniqueId(),
        storage->Version(),
        tensor->StorageOffset(),
        tensor->Dims(),
        tensor->Strides(),
        static_cast<int>(tensor->Dtype()),
        static_cast<int>(dev.type()),
        dev.index(),
    };
    auto &mc = GetMaterializationCache();
    std::lock_guard<std::mutex> lock(mc.mu);
    auto it = mc.entries.find(cache_key);
    if (it != mc.entries.end()) {
      Record(FeedbackEvent{
          .op_name = op_name,
          .device_type = dev.type(),
          .status = StrideSupportStatus::kMaterializationCacheHit,
          .reason = FallbackReason::kNone,
          .tensor_role = tensor_role,
          .dims = tensor->Dims(),
          .strides = tensor->Strides(),
          .storage_offset = tensor->StorageOffset(),
          .is_contiguous = false,
          .storage_id = storage->UniqueId(),
          .num_bytes = nbytes,
          .detail = "Reused version-validated contiguous materialization",
      });
      return it->second;
    }
  }

  Record(FeedbackEvent{
      .op_name = op_name,
      .device_type = dev.type(),
      .status = StrideSupportStatus::kFallbackContiguous,
      .reason = reason,
      .tensor_role = tensor_role,
      .dims = tensor->Dims(),
      .strides = tensor->Strides(),
      .storage_offset = tensor->StorageOffset(),
      .is_contiguous = false,
      .storage_id = storage->UniqueId(),
      .num_bytes = nbytes,
      .detail = detail,
  });
  auto materialized = tensor->Contiguous();

  if (cache_eligible && storage->Version() == cache_key.storage_version) {
    auto &mc = GetMaterializationCache();
    std::lock_guard<std::mutex> lock(mc.mu);
    while (!mc.fifo.empty() &&
           mc.cached_bytes + nbytes >
               MaterializationReuseCache::kMaxCacheBytes) {
      const auto &evict_key = mc.fifo.front();
      auto evict_it = mc.entries.find(evict_key);
      if (evict_it != mc.entries.end()) {
        mc.cached_bytes -= evict_it->second->SizeInBytes();
        mc.entries.erase(evict_it);
      }
      mc.fifo.pop_front();
    }
    if (mc.entries.emplace(cache_key, materialized).second) {
      mc.fifo.push_back(cache_key);
      mc.cached_bytes += nbytes;
    }
  }
  return materialized;
}

std::vector<FeedbackAggregateEntry> FeedbackManager::GetSummary() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<FeedbackAggregateEntry> result;
  result.reserve(aggregates_.size());
  for (const auto &kv : aggregates_) {
    result.push_back(kv.second.entry);
  }
  return result;
}

uint64_t FeedbackManager::GetFallbackCount(const std::string &op_name) const {
  return GetStatusCount(StrideSupportStatus::kFallbackContiguous, op_name) +
         GetStatusCount(StrideSupportStatus::kLegacyKernelFallback, op_name);
}

uint64_t FeedbackManager::GetStatusCount(StrideSupportStatus status,
                                         const std::string &op_name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  uint64_t total = 0;
  for (const auto &[key, rec] : aggregates_) {
    if (key.status == status &&
        (op_name.empty() || key.op_name == op_name)) {
      total += rec.entry.count;
    }
  }
  return total;
}

uint64_t FeedbackManager::GetTotalFallbackBytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  uint64_t total = 0;
  for (const auto &[key, rec] : aggregates_) {
    if (key.status == StrideSupportStatus::kFallbackContiguous ||
        key.status == StrideSupportStatus::kLegacyKernelFallback) {
      total += rec.entry.total_bytes;
    }
  }
  return total;
}

uint64_t FeedbackManager::GetMaterializationCacheHits() const {
  return GetStatusCount(StrideSupportStatus::kMaterializationCacheHit);
}

void FeedbackManager::ClearMaterializationCache() {
  auto &mc = GetMaterializationCache();
  std::lock_guard<std::mutex> lock(mc.mu);
  mc.entries.clear();
  mc.fifo.clear();
  mc.cached_bytes = 0;
}

std::string FeedbackManager::FormatReport() const {
  const auto entries = GetSummary();
  std::ostringstream oss;
  oss << "=== InfiniTrain Stride & View Feedback Report ===\n";
  if (entries.empty()) {
    oss << "(no stride/view feedback events recorded)\n";
    return oss.str();
  }
  uint64_t fallback_cnt = 0;
  uint64_t fallback_bytes = 0;
  uint64_t cache_hits = 0;
  uint64_t cache_saved_bytes = 0;
  oss << std::left << std::setw(30) << "OpName" << std::setw(13) << "Device"
      << std::setw(25) << "Status" << std::setw(30) << "Reason" << std::setw(14)
      << "Role" << std::setw(9) << "Count" << std::setw(12) << "MB"
      << std::setw(9) << "Storages"
      << "Sample(dims/strides/offset)\n";
  for (const auto &e : entries) {
    if (e.status == StrideSupportStatus::kFallbackContiguous ||
        e.status == StrideSupportStatus::kLegacyKernelFallback) {
      fallback_cnt += e.count;
      fallback_bytes += e.total_bytes;
    } else if (e.status == StrideSupportStatus::kMaterializationCacheHit) {
      cache_hits += e.count;
      cache_saved_bytes += e.total_bytes;
    }
    const double mb = static_cast<double>(e.total_bytes) / (1024.0 * 1024.0);
    oss << std::left << std::setw(30) << e.op_name << std::setw(13)
        << DeviceTypeToString(e.device_type) << std::setw(25)
        << StrideSupportStatusToString(e.status) << std::setw(30)
        << FallbackReasonToString(e.reason) << std::setw(14) << e.tensor_role
        << std::setw(9) << e.count << std::setw(12) << std::fixed
        << std::setprecision(2) << mb << std::setw(9)
        << e.unique_storage_count << "dims=" << FormatIntVec(e.sample_dims)
        << " strides=" << FormatIntVec(e.sample_strides)
        << " offset=" << e.sample_offset;
    if (!e.sample_detail.empty()) {
      oss << " (" << e.sample_detail << ")";
    }
    oss << "\n";
  }
  oss << "--- Summary: fallbacks=" << fallback_cnt << " (" << std::fixed
      << std::setprecision(2)
      << static_cast<double>(fallback_bytes) / (1024.0 * 1024.0)
      << " MB), materialization_cache_hits=" << cache_hits << " ("
      << static_cast<double>(cache_saved_bytes) / (1024.0 * 1024.0)
      << " MB saved) ---\n";
  return oss.str();
}

void FeedbackManager::Report(std::ostream &os) const { os << FormatReport(); }

void FeedbackManager::ReportToFile(const std::string &file_path) const {
  const std::string report = FormatReport();
  std::ofstream ofs(file_path);
  if (!ofs) {
    LOG(ERROR) << "Failed to open feedback report file: " << file_path;
    return;
  }
  ofs << report;
}

void FeedbackManager::Reset() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    aggregates_.clear();
  }
  ClearMaterializationCache();
}

}  // namespace infini_train
