#include "infini_train/include/utils/stride_feedback.h"

#include <algorithm>
#include <compare>
#include <cstdlib>
#include <initializer_list>
#include <sstream>
#include <utility>

#include "glog/logging.h"
#include "glog/vlog_is_on.h"

#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/transform.h"

namespace infini_train::utils {
namespace {

std::string MakeCapabilityKey(const std::string &op_type,
                              Device::DeviceType device_type) {
  return op_type + "|" + std::to_string(static_cast<int>(device_type));
}

std::string MakeRecordKey(const std::string &op_type, const std::string &phase,
                          Device::DeviceType device_type,
                          StrideSupportStatus status,
                          const std::string &reason) {
  return op_type + "|" + phase + "|" +
         std::to_string(static_cast<int>(device_type)) + "|" +
         std::to_string(static_cast<int>(status)) + "|" + reason;
}

std::string FormatInt64Vec(const std::vector<int64_t> &values) {
  std::ostringstream oss;
  oss << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      oss << ',';
    }
    oss << values[i];
  }
  oss << ']';
  return oss.str();
}

const char *DeviceTypeShortName(Device::DeviceType device_type) {
  switch (device_type) {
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

bool IsViewFunction(const std::string &op_type) {
  return op_type == autograd::Slice::kType ||
         op_type == autograd::Transpose::kType ||
         op_type == autograd::Permute::kType ||
         op_type == autograd::Expand::kType ||
         op_type == autograd::Split::kType ||
         op_type == autograd::NoOp::kType ||
         op_type == autograd::MakeContiguous::kType;
}

}  // namespace

const char *StrideSupportStatusToString(StrideSupportStatus status) {
  switch (status) {
    case StrideSupportStatus::kDirectStrided:
      return "direct_strided";
    case StrideSupportStatus::kMaterializedFallback:
      return "materialized_fallback";
    case StrideSupportStatus::kLegacyOpFallback:
      return "legacy_op_fallback";
    case StrideSupportStatus::kContiguousCopy:
      return "contiguous_copy";
  }
  return "unknown";
}

StrideFeedback &StrideFeedback::Instance() {
  static StrideFeedback instance;
  return instance;
}

StrideFeedback::StrideFeedback() {
  RegisterDefaultCapabilities();
  LoadEnvironmentConfig();
}

StrideFeedback::~StrideFeedback() {
  if (dump_on_exit_.load(std::memory_order_relaxed)) {
    const std::string summary = FormatSummary();
    if (!summary.empty()) {
      LOG(INFO) << "\n" << summary;
    }
  }
}

void StrideFeedback::RegisterDefaultCapabilities() {
  constexpr Device::DeviceType kDevices[] = {
      Device::DeviceType::kCPU,
      Device::DeviceType::kCUDA,
      Device::DeviceType::kPrivateUse1,
  };

  // Device-agnostic view / metadata operators.
  for (const auto device : kDevices) {
    RegisterOpSupport(autograd::Slice::kType, device, /*forward=*/true,
                      /*backward=*/device == Device::DeviceType::kCUDA);
    RegisterOpSupport(autograd::Transpose::kType, device, /*forward=*/true,
                      /*backward=*/true);
    RegisterOpSupport(autograd::Permute::kType, device, /*forward=*/true,
                      /*backward=*/true);
    RegisterOpSupport(autograd::Expand::kType, device, /*forward=*/true,
                      /*backward=*/false);
    RegisterOpSupport(autograd::Split::kType, device, /*forward=*/true,
                      /*backward=*/device == Device::DeviceType::kCUDA);
    RegisterOpSupport(autograd::NoOp::kType, device, /*forward=*/true,
                      /*backward=*/true);
    RegisterOpSupport(autograd::MakeContiguous::kType, device, /*forward=*/true,
                      /*backward=*/true);
  }

  // CUDA native strided compute operators.
  const auto kCuda = Device::DeviceType::kCUDA;
  RegisterOpSupport(autograd::Matmul::kType, kCuda, true, true);
  RegisterOpSupport(autograd::Linear::kType, kCuda, true, true);
  RegisterOpSupport(autograd::LayerNorm::kType, kCuda, true, true);
  RegisterOpSupport(autograd::RMSNorm::kType, kCuda, true, true);
  RegisterOpSupport(autograd::RepeatInterleave::kType, kCuda, true, true);
  RegisterOpSupport(autograd::Stack::kType, kCuda, false, true);
  RegisterOpSupport("InterleavedRotaryFunction", kCuda, true, true);
  RegisterOpSupport("FoldQueryHeadsFunction", kCuda, true, true);
  RegisterOpSupport("ScaledMaskedSoftmaxFunction", kCuda, true, false);

  // CUDA strided elementwise unary operators (forward & backward).
  for (const char *op : {
           autograd::Neg::kType,
           autograd::Reciprocal::kType,
           autograd::Sin::kType,
           autograd::Cos::kType,
           autograd::Tanh::kType,
           autograd::Pow::kType,
           autograd::Rsqrt::kType,
           autograd::Exp::kType,
           autograd::Log::kType,
           autograd::AddScalar::kType,
           autograd::MulScalar::kType,
       }) {
    RegisterOpSupport(op, kCuda, true, true);
  }
  for (const char *op : {
           autograd::EqualsScalar::kType,
           autograd::LtScalar::kType,
           autograd::LeScalar::kType,
           autograd::GtScalar::kType,
           autograd::GeScalar::kType,
       }) {
    RegisterOpSupport(op, kCuda, true, false);
  }

  // CUDA strided elementwise binary operators.
  // Forward reads strided inputs directly via BroadcastMeta; backward handles
  // strided saved inputs (and requires contiguous grad_output in current
  // kernels, so backward_strided stays false for grad_output entry check while
  // saved strided forward inputs are consumed directly inside the kernel).
  for (const char *op : {
           autograd::Add::kType,
           autograd::Sub::kType,
           autograd::Mul::kType,
           autograd::Div::kType,
           autograd::Equals::kType,
           autograd::Lt::kType,
           autograd::Le::kType,
           autograd::Gt::kType,
           autograd::Ge::kType,
           autograd::And::kType,
           autograd::Or::kType,
       }) {
    RegisterOpSupport(op, kCuda, true, false);
  }
}

void StrideFeedback::LoadEnvironmentConfig() {
  if (const char *feedback_env = std::getenv("INFINI_TRAIN_STRIDE_FEEDBACK")) {
    const std::string val(feedback_env);
    if (val == "0" || val == "off" || val == "false") {
      enabled_.store(false, std::memory_order_relaxed);
    } else if (val == "summary") {
      enabled_.store(true, std::memory_order_relaxed);
      dump_on_exit_.store(true, std::memory_order_relaxed);
    } else if (!val.empty()) {
      enabled_.store(true, std::memory_order_relaxed);
      verbose_logging_.store(true, std::memory_order_relaxed);
      dump_on_exit_.store(true, std::memory_order_relaxed);
    }
  }

  if (const char *fallback_env = std::getenv("INFINI_TRAIN_STRIDE_FALLBACK")) {
    const std::string val(fallback_env);
    if (val == "all") {
      fallback_mode_.store(static_cast<int>(StrideFallbackMode::kAll),
                           std::memory_order_relaxed);
    } else if (val == "ops") {
      fallback_mode_.store(static_cast<int>(StrideFallbackMode::kOpsOnly),
                           std::memory_order_relaxed);
    } else if (!val.empty() && val != "none" && val != "0") {
      std::lock_guard<std::mutex> lock(mutex_);
      std::istringstream iss(val);
      std::string token;
      while (std::getline(iss, token, ',')) {
        if (!token.empty()) {
          fallback_ops_.insert(token);
        }
      }
    }
  }
}

void StrideFeedback::RegisterOpSupport(const std::string &op_type,
                                       Device::DeviceType device_type,
                                       bool forward_strided,
                                       bool backward_strided) {
  std::lock_guard<std::mutex> lock(mutex_);
  capabilities_[MakeCapabilityKey(op_type, device_type)] =
      StrideOpCapability{forward_strided, backward_strided};
}

bool StrideFeedback::IsOpForcedFallbackLocked(
    const std::string &op_type) const {
  return fallback_ops_.contains(op_type);
}

bool StrideFeedback::AcceptsStridedForward(
    const std::string &op_type, Device::DeviceType device_type) const {
  // Materialization itself must never recursively request materialization,
  // even if its name appears in the explicit list of fallback operators.
  if (op_type == autograd::MakeContiguous::kType) {
    return true;
  }
  const auto mode = static_cast<StrideFallbackMode>(
      fallback_mode_.load(std::memory_order_relaxed));
  const bool is_view = IsViewFunction(op_type);
  if (mode == StrideFallbackMode::kAll) {
    return false;
  }
  if (mode == StrideFallbackMode::kOpsOnly && !is_view) {
    return false;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (IsOpForcedFallbackLocked(op_type)) {
    return false;
  }
  const auto it = capabilities_.find(MakeCapabilityKey(op_type, device_type));
  return it != capabilities_.end() && it->second.forward_strided;
}

bool StrideFeedback::AcceptsStridedBackward(
    const std::string &op_type, Device::DeviceType device_type) const {
  const auto mode = static_cast<StrideFallbackMode>(
      fallback_mode_.load(std::memory_order_relaxed));
  const bool is_view = IsViewFunction(op_type);
  if (mode == StrideFallbackMode::kAll &&
      op_type != autograd::MakeContiguous::kType) {
    return false;
  }
  if (mode == StrideFallbackMode::kOpsOnly && !is_view) {
    return false;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (IsOpForcedFallbackLocked(op_type)) {
    return false;
  }
  const auto it = capabilities_.find(MakeCapabilityKey(op_type, device_type));
  return it != capabilities_.end() && it->second.backward_strided;
}

bool StrideFeedback::ShouldUseLegacyViewOp(
    const std::string &op_type, Device::DeviceType /*device_type*/) const {
  const auto mode = static_cast<StrideFallbackMode>(
      fallback_mode_.load(std::memory_order_relaxed));
  if (mode == StrideFallbackMode::kAll) {
    return true;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  return IsOpForcedFallbackLocked(op_type);
}

const char *StrideFeedback::FallbackReason(const std::string &op_type) const {
  const auto mode = fallback_mode();
  if (mode == StrideFallbackMode::kAll ||
      (mode == StrideFallbackMode::kOpsOnly && !IsViewFunction(op_type))) {
    return "fallback_mode_enabled";
  }
  std::lock_guard<std::mutex> lock(mutex_);
  return IsOpForcedFallbackLocked(op_type) ? "operator_forced_fallback"
                                           : "op_not_strided_enabled";
}

void StrideFeedback::Record(const std::string &op_type,
                            const std::string &phase,
                            Device::DeviceType device_type,
                            StrideSupportStatus status,
                            const std::string &reason,
                            const std::vector<int64_t> &dims,
                            const std::vector<int64_t> &strides,
                            size_t storage_offset, size_t copy_bytes) {
  if (!enabled_.load(std::memory_order_relaxed)) {
    return;
  }

  const bool verbose = verbose_logging_.load(std::memory_order_relaxed);
  if (verbose || VLOG_IS_ON(1)) {
    const std::string msg =
        "[StrideFeedback] op=" + op_type + " phase=" + phase +
        " device=" + DeviceTypeShortName(device_type) +
        " status=" + StrideSupportStatusToString(status) + " reason=" + reason +
        " dims=" + FormatInt64Vec(dims) +
        " strides=" + FormatInt64Vec(strides) +
        " offset=" + std::to_string(storage_offset) +
        (copy_bytes ? " copy_bytes=" + std::to_string(copy_bytes) : "");
    if (verbose) {
      LOG(INFO) << msg;
    } else {
      VLOG(1) << msg;
    }
  }

  const std::string key =
      MakeRecordKey(op_type, phase, device_type, status, reason);
  std::lock_guard<std::mutex> lock(mutex_);
  auto &entry = records_[key];
  if (entry.count == 0) {
    entry.op_type = op_type;
    entry.phase = phase;
    entry.device_type = device_type;
    entry.status = status;
    entry.reason = reason;
    entry.sample_dims = dims;
    entry.sample_strides = strides;
    entry.sample_offset = storage_offset;
  }
  ++entry.count;
  entry.copy_bytes += copy_bytes;
}

void StrideFeedback::SetFallbackMode(StrideFallbackMode mode) {
  fallback_mode_.store(static_cast<int>(mode), std::memory_order_relaxed);
}

StrideFallbackMode StrideFeedback::fallback_mode() const {
  return static_cast<StrideFallbackMode>(
      fallback_mode_.load(std::memory_order_relaxed));
}

void StrideFeedback::SetFallbackOps(std::unordered_set<std::string> ops) {
  std::lock_guard<std::mutex> lock(mutex_);
  fallback_ops_ = std::move(ops);
}

std::unordered_set<std::string> StrideFeedback::fallback_ops() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return fallback_ops_;
}

void StrideFeedback::SetVerboseLogging(bool enabled) {
  verbose_logging_.store(enabled, std::memory_order_relaxed);
}

void StrideFeedback::SetEnabled(bool enabled) {
  enabled_.store(enabled, std::memory_order_relaxed);
}

bool StrideFeedback::enabled() const {
  return enabled_.load(std::memory_order_relaxed);
}

void StrideFeedback::ResetStats() {
  std::lock_guard<std::mutex> lock(mutex_);
  records_.clear();
}

std::vector<StrideFeedbackRecord> StrideFeedback::SnapshotRecords() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<StrideFeedbackRecord> result;
  result.reserve(records_.size());
  for (const auto &[key, record] : records_) {
    (void)key;
    result.push_back(record);
  }
  std::sort(result.begin(), result.end(),
            [](const StrideFeedbackRecord &a, const StrideFeedbackRecord &b) {
              if (a.count != b.count) {
                return a.count > b.count;
              }
              if (a.op_type != b.op_type) {
                return a.op_type < b.op_type;
              }
              return a.phase < b.phase;
            });
  return result;
}

std::string StrideFeedback::FormatSummary() const {
  const auto snapshot = SnapshotRecords();
  if (snapshot.empty()) {
    return "";
  }
  std::ostringstream oss;
  oss << "=== InfiniTrain StrideFeedback Summary (" << snapshot.size()
      << " distinct entries) ===\n";
  for (const auto &rec : snapshot) {
    oss << "  op=" << rec.op_type << " phase=" << rec.phase
        << " device=" << DeviceTypeShortName(rec.device_type)
        << " status=" << StrideSupportStatusToString(rec.status)
        << " count=" << rec.count << " reason=" << rec.reason
        << " sample_dims=" << FormatInt64Vec(rec.sample_dims)
        << " sample_strides=" << FormatInt64Vec(rec.sample_strides)
        << " sample_offset=" << rec.sample_offset;
    if (rec.status == StrideSupportStatus::kContiguousCopy) {
      oss << " copy_bytes=" << rec.copy_bytes;
    }
    oss << "\n";
  }
  return oss.str();
}

}  // namespace infini_train::utils
