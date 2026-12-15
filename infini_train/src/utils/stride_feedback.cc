#include "infini_train/include/utils/stride_feedback.h"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/view_utils.h"

namespace infini_train::utils {

namespace {

bool ReadEnvBool(const char *name, bool default_val) {
  const char *val = std::getenv(name);
  if (val == nullptr || val[0] == '\0') {
    return default_val;
  }
  const std::string s(val);
  if (s == "0" || s == "false" || s == "FALSE" || s == "off" || s == "OFF") {
    return false;
  }
  if (s == "1" || s == "true" || s == "TRUE" || s == "on" || s == "ON") {
    return true;
  }
  return default_val;
}

const char *DeviceTypeName(Device::DeviceType type) {
  switch (type) {
    case Device::DeviceType::kCPU:
      return "CPU";
    case Device::DeviceType::kCUDA:
      return "CUDA";
    case Device::DeviceType::kPrivateUse1:
      return "PrivateUse1";
    default:
      return "Unknown";
  }
}

thread_local bool tls_stride_mode_initialized = false;
thread_local bool tls_stride_mode_enabled = true;

StrideSupportLevel EffectiveLevel(StrideSupportLevel registered,
                                  StrideSupportLevel requested) {
  return static_cast<int>(registered) < static_cast<int>(requested) ? registered
                                                                    : requested;
}

}  // namespace

StrideCapabilityRegistry &StrideCapabilityRegistry::Instance() {
  static StrideCapabilityRegistry instance;
  return instance;
}

void StrideCapabilityRegistry::Register(Device::DeviceType device,
                                        const std::string &op_name,
                                        StrideSupportLevel level) {
  std::lock_guard<std::mutex> lock(mutex_);
  registry_[{device, op_name}] = level;
}

StrideSupportLevel StrideCapabilityRegistry::Query(
    Device::DeviceType device, const std::string &op_name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = registry_.find({device, op_name});
  if (it == registry_.end()) {
    return StrideSupportLevel::kContiguousOnly;
  }
  return it->second;
}

StrideFeedback &StrideFeedback::Instance() {
  static StrideFeedback instance;
  return instance;
}

StrideFeedback::StrideFeedback()
    : dump_on_exit_(ReadEnvBool("INFINITRAIN_STRIDE_FEEDBACK", false)) {}

StrideFeedback::~StrideFeedback() {
  if (dump_on_exit_) {
    LOG(INFO) << "\n" << FormatSummary();
  }
}

void StrideFeedback::Record(Device::DeviceType device,
                            const std::string &op_name, StrideEventKind kind,
                            const std::string &reason) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto &entry = stats_[{device, op_name}];
  switch (kind) {
    case StrideEventKind::kZeroCopyHit:
      ++entry.zero_copy_hits;
      break;
    case StrideEventKind::kContiguousFallback:
      ++entry.contiguous_fallbacks;
      if (!reason.empty()) {
        entry.last_fallback_reason = reason;
      }
      break;
    case StrideEventKind::kLegacyOpFallback:
      ++entry.legacy_fallbacks;
      if (!reason.empty()) {
        entry.last_fallback_reason = reason;
      }
      break;
  }
}

void StrideFeedback::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  stats_.clear();
}

std::string StrideFeedback::FormatSummary() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::ostringstream oss;
  oss << "=== InfiniTrain StrideFeedback Summary ===\n";
  if (stats_.empty()) {
    oss << "  (no stride events recorded)\n";
    return oss.str();
  }
  for (const auto &[key, st] : stats_) {
    oss << "  [" << DeviceTypeName(key.first) << "] " << key.second
        << ": zero_copy_hits=" << st.zero_copy_hits
        << ", contiguous_fallbacks=" << st.contiguous_fallbacks
        << ", legacy_fallbacks=" << st.legacy_fallbacks;
    if (!st.last_fallback_reason.empty()) {
      oss << ", last_reason=\"" << st.last_fallback_reason << "\"";
    }
    oss << "\n";
  }
  return oss.str();
}

StrideOpStats StrideFeedback::GetStats(Device::DeviceType device,
                                       const std::string &op_name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = stats_.find({device, op_name});
  if (it == stats_.end()) {
    return StrideOpStats{};
  }
  return it->second;
}

StrideModeGuard::StrideModeGuard(bool enabled) : prev_enabled_(IsEnabled()) {
  tls_stride_mode_enabled = enabled;
}

StrideModeGuard::~StrideModeGuard() { tls_stride_mode_enabled = prev_enabled_; }

bool StrideModeGuard::IsEnabled() {
  if (!tls_stride_mode_initialized) {
    tls_stride_mode_enabled =
        ReadEnvBool("INFINITRAIN_STRIDE_VIEW_ENABLE", true);
    tls_stride_mode_initialized = true;
  }
  return tls_stride_mode_enabled;
}

std::shared_ptr<Tensor> EnsureLayout(const std::string &op_name,
                                     const std::shared_ptr<Tensor> &tensor,
                                     StrideSupportLevel required_level) {
  if (!tensor || tensor->IsContiguous()) {
    return tensor;
  }

  const auto device = tensor->GetDevice().type();
  const auto registered =
      StrideCapabilityRegistry::Instance().Query(device, op_name);
  const auto effective = EffectiveLevel(registered, required_level);

  switch (effective) {
    case StrideSupportLevel::kFullStride:
      StrideFeedback::Instance().Record(device, op_name,
                                        StrideEventKind::kZeroCopyHit);
      return tensor;

    case StrideSupportLevel::kInnerContiguous: {
      const auto &strides = tensor->Strides();
      if (strides.empty() || strides.back() == 1) {
        StrideFeedback::Instance().Record(device, op_name,
                                          StrideEventKind::kZeroCopyHit);
        return tensor;
      }
      StrideFeedback::Instance().Record(device, op_name,
                                        StrideEventKind::kContiguousFallback,
                                        "innermost dimension stride != 1");
      return tensor->Contiguous();
    }

    case StrideSupportLevel::kBlasStrided: {
      if (TryExtractBlasLayout(*tensor).valid) {
        StrideFeedback::Instance().Record(device, op_name,
                                          StrideEventKind::kZeroCopyHit);
        return tensor;
      }
      StrideFeedback::Instance().Record(device, op_name,
                                        StrideEventKind::kContiguousFallback,
                                        "non-BLAS strided matrix/batch layout");
      return tensor->Contiguous();
    }

    case StrideSupportLevel::kContiguousOnly:
    default:
      StrideFeedback::Instance().Record(
          device, op_name, StrideEventKind::kContiguousFallback,
          "op/backend requires contiguous layout");
      return tensor->Contiguous();
  }
}

}  // namespace infini_train::utils
