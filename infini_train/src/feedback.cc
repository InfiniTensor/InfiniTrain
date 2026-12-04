#include "infini_train/include/feedback.h"

#include <atomic>
#include <cstdlib>
#include <fstream>
#include <iomanip>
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
    auto &entry = aggregates_[key];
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
  Record(FeedbackEvent{
      .op_name = op_name,
      .device_type = tensor->GetDevice().type(),
      .status = StrideSupportStatus::kFallbackContiguous,
      .reason = reason,
      .tensor_role = tensor_role,
      .dims = tensor->Dims(),
      .strides = tensor->Strides(),
      .storage_offset = tensor->StorageOffset(),
      .is_contiguous = false,
      .detail = detail,
  });
  return tensor->Contiguous();
}

std::vector<FeedbackAggregateEntry> FeedbackManager::GetSummary() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<FeedbackAggregateEntry> result;
  result.reserve(aggregates_.size());
  for (const auto &kv : aggregates_) {
    result.push_back(kv.second);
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
  for (const auto &[key, entry] : aggregates_) {
    if (key.status == status &&
        (op_name.empty() || key.op_name == op_name)) {
      total += entry.count;
    }
  }
  return total;
}

std::string FeedbackManager::FormatReport() const {
  const auto entries = GetSummary();
  std::ostringstream oss;
  oss << "=== InfiniTrain Stride & View Feedback Report ===\n";
  if (entries.empty()) {
    oss << "(no stride/view feedback events recorded)\n";
    return oss.str();
  }
  oss << std::left << std::setw(26) << "OpName" << std::setw(13) << "Device"
      << std::setw(24) << "Status" << std::setw(32) << "Reason" << std::setw(12)
      << "Role" << std::setw(10) << "Count"
      << "Sample(dims/strides/offset)\n";
  for (const auto &e : entries) {
    oss << std::left << std::setw(26) << e.op_name << std::setw(13)
        << DeviceTypeToString(e.device_type) << std::setw(24)
        << StrideSupportStatusToString(e.status) << std::setw(32)
        << FallbackReasonToString(e.reason) << std::setw(12) << e.tensor_role
        << std::setw(10) << e.count << "dims=" << FormatIntVec(e.sample_dims)
        << " strides=" << FormatIntVec(e.sample_strides)
        << " offset=" << e.sample_offset;
    if (!e.sample_detail.empty()) {
      oss << " (" << e.sample_detail << ")";
    }
    oss << "\n";
  }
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
  std::lock_guard<std::mutex> lock(mutex_);
  aggregates_.clear();
}

}  // namespace infini_train
