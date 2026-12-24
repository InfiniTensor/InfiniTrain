#include "infini_train/include/core/stride_feedback.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>

#include "glog/logging.h"

#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::core {
namespace {

constexpr size_t kMaxStoredRecords = 10000;

std::string ToLowerCopy(const char *raw) {
  if (!raw) {
    return "";
  }
  std::string out(raw);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

StrideFeedbackMode ParseModeFromEnv() {
  const std::string val = ToLowerCopy(std::getenv("INFINITRAIN_STRIDE_FEEDBACK"));
  if (val == "verbose" || val == "2") {
    return StrideFeedbackMode::kVerbose;
  }
  if (val == "summary" || val == "1" || val == "true" || val == "on") {
    return StrideFeedbackMode::kSummary;
  }
  return StrideFeedbackMode::kOff;
}

std::string FormatInt64Vec(const std::vector<int64_t> &vec) {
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

}  // namespace

StrideFeedback::StrideFeedback() : mode_(ParseModeFromEnv()) {}

StrideFeedback &StrideFeedback::Instance() {
  static StrideFeedback instance;
  return instance;
}

void StrideFeedback::Record(StrideFeedbackRecord record) {
  const auto mode = GetMode();
  if (mode == StrideFeedbackMode::kOff) {
    return;
  }

  if (mode == StrideFeedbackMode::kVerbose) {
    LOG(INFO) << "[StrideFeedback] op=" << record.op_name
              << " dir=" << (record.is_backward ? "bwd" : "fwd")
              << " kind=" << static_cast<int>(record.kind)
              << " backend=" << record.backend_name
              << " dims=" << FormatInt64Vec(record.dims)
              << " strides=" << FormatInt64Vec(record.strides)
              << " offset=" << record.storage_offset
              << " native_stride=" << (record.native_stride_supported ? 1 : 0)
              << " alloc_storage=" << (record.allocated_new_storage ? 1 : 0)
              << " materialized=" << (record.materialized ? 1 : 0)
              << " reason=" << record.fallback_reason
              << " copied_bytes=" << record.copied_bytes
              << " dev_xfer_bytes=" << record.device_transfer_bytes
              << " grad_traffic_bytes=" << record.grad_traffic_bytes
              << (record.debug_info.empty() ? "" : (" info=" + record.debug_info));
  }

  std::lock_guard<std::mutex> lock(mutex_);
  ++stats_.total_events;
  if (record.materialized) {
    ++stats_.materialized_events;
    stats_.total_copied_bytes += record.copied_bytes;
    ++stats_.op_materializations[record.op_name];
  }
  if (record.kind == StrideFeedbackEventKind::kNativeStridedHit) {
    ++stats_.native_strided_hits;
  } else if (record.kind == StrideFeedbackEventKind::kGradientScatter) {
    ++stats_.gradient_scatter_events;
  } else if (record.kind == StrideFeedbackEventKind::kGradientAccum) {
    ++stats_.gradient_accum_events;
  }
  stats_.total_device_transfer_bytes += record.device_transfer_bytes;
  stats_.total_grad_traffic_bytes += record.grad_traffic_bytes;
  if (!record.fallback_reason.empty()) {
    ++stats_.reason_counts[record.fallback_reason];
  }
  if (records_.size() < kMaxStoredRecords) {
    records_.push_back(std::move(record));
  }
}

void StrideFeedback::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  stats_ = StrideFeedbackStats{};
  records_.clear();
}

StrideFeedbackStats StrideFeedback::GetStats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

std::vector<StrideFeedbackRecord> StrideFeedback::GetRecords() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return records_;
}

std::string StrideFeedback::FormatSummary() const {
  auto stats = GetStats();
  std::ostringstream oss;
  oss << "StrideFeedback Summary: total_events=" << stats.total_events
      << ", materialized_events=" << stats.materialized_events
      << ", native_strided_hits=" << stats.native_strided_hits
      << ", gradient_scatter_events=" << stats.gradient_scatter_events
      << ", gradient_accum_events=" << stats.gradient_accum_events
      << ", total_copied_bytes=" << stats.total_copied_bytes
      << ", total_device_transfer_bytes=" << stats.total_device_transfer_bytes
      << ", total_grad_traffic_bytes=" << stats.total_grad_traffic_bytes;
  if (!stats.op_materializations.empty()) {
    oss << ", by_op={";
    bool first = true;
    for (const auto &[op, cnt] : stats.op_materializations) {
      if (!first) {
        oss << ", ";
      }
      first = false;
      oss << op << ":" << cnt;
    }
    oss << "}";
  }
  return oss.str();
}

bool ForceLegacyView() {
  const std::string val = ToLowerCopy(std::getenv("INFINITRAIN_FORCE_LEGACY_VIEW"));
  return val == "1" || val == "true" || val == "on" || val == "yes";
}

bool ForceLegacyStridedOps() {
  const std::string val =
      ToLowerCopy(std::getenv("INFINITRAIN_FORCE_LEGACY_STRIDED_OPS"));
  return val == "1" || val == "true" || val == "on" || val == "yes";
}

bool ForceLegacyBackwardOpt() {
  const std::string val =
      ToLowerCopy(std::getenv("INFINITRAIN_FORCE_LEGACY_BACKWARD_OPT"));
  return val == "1" || val == "true" || val == "on" || val == "yes";
}

SliceBackwardMode GetSliceBackwardMode() {
  if (ForceLegacyBackwardOpt() || ForceLegacyStridedOps()) {
    return SliceBackwardMode::kLegacy;
  }
  const std::string val =
      ToLowerCopy(std::getenv("INFINITRAIN_SLICE_BWD_MODE"));
  if (val == "legacy" || val == "a" || val == "0") {
    return SliceBackwardMode::kLegacy;
  }
  if (val == "pod" || val == "b" || val == "1") {
    return SliceBackwardMode::kPod;
  }
  if (val == "shared" || val == "c" || val == "2") {
    return SliceBackwardMode::kShared;
  }
  // Default: Layer 3 provably-disjoint fused scatter with automatic fallback
  // to Layer 2 safe shared-buffer scatter-add.
  return SliceBackwardMode::kFused;
}

bool BackendSupportsContiguous(Device::DeviceType device_type) {
  return Dispatcher::Instance().HasKernel({device_type, "Contiguous"});
}

bool CanUseZeroCopyView(Device::DeviceType device_type) {
  if (ForceLegacyView()) {
    return false;
  }
  return BackendSupportsContiguous(device_type);
}

bool BackendSupportsStridedOp(Device::DeviceType device_type, StridedOp op) {
  if (ForceLegacyStridedOps()) {
    return false;
  }
  const bool is_cpu_or_cuda = (device_type == Device::DeviceType::kCPU ||
                               device_type == Device::DeviceType::kCUDA);
  switch (op) {
    case StridedOp::kCast:
    case StridedOp::kFill:
    case StridedOp::kElementwiseUnary:
    case StridedOp::kElementwiseBinary:
    case StridedOp::kMatmul:
    case StridedOp::kLinear:
    case StridedOp::kLayerNorm:
    case StridedOp::kReduction:
    case StridedOp::kRepeatInterleave:
      return is_cpu_or_cuda;
    case StridedOp::kStackBackward:
    case StridedOp::kSliceBackward:
      return is_cpu_or_cuda && !ForceLegacyBackwardOpt();
    default:
      return false;
  }
}

std::string GetBackendName(Device::DeviceType device_type) {
  switch (device_type) {
    case Device::DeviceType::kCPU:
      return "cpu";
    case Device::DeviceType::kCUDA:
      return "cuda";
    case Device::DeviceType::kPrivateUse1:
      return GetPrivateUse1BackendName();
    default:
      return "unknown";
  }
}

void RecordMaterialization(const Tensor &src, const std::string &op_name,
                           const std::string &fallback_reason,
                           const std::string &debug_info) {
  auto &fb = StrideFeedback::Instance();
  if (!fb.IsEnabled()) {
    return;
  }
  const auto device_type = src.GetDevice().type();
  StrideFeedbackRecord rec;
  rec.op_name = op_name;
  rec.kind = StrideFeedbackEventKind::kMaterialization;
  rec.is_backward =
      (fallback_reason.find("backward") != std::string::npos ||
       fallback_reason.find("grad") != std::string::npos ||
       op_name.find("Backward") != std::string::npos);
  rec.device_type = device_type;
  rec.backend_name = GetBackendName(device_type);
  rec.dims = src.Dims();
  rec.strides = src.Strides();
  rec.storage_offset = src.StorageOffset();
  rec.native_stride_supported = false;
  rec.allocated_new_storage = true;
  rec.materialized = true;
  rec.fallback_reason = fallback_reason;
  rec.copied_bytes = src.SizeInBytes();
  rec.debug_info = debug_info;
  fb.Record(std::move(rec));
}

void RecordNativeStridedHit(const Tensor &src, const std::string &op_name,
                            const std::string &debug_info) {
  auto &fb = StrideFeedback::Instance();
  if (!fb.IsEnabled()) {
    return;
  }
  const auto device_type = src.GetDevice().type();
  StrideFeedbackRecord rec;
  rec.op_name = op_name;
  rec.kind = StrideFeedbackEventKind::kNativeStridedHit;
  rec.is_backward =
      (debug_info.find("backward") != std::string::npos ||
       debug_info.find("grad") != std::string::npos ||
       op_name.find("Backward") != std::string::npos);
  rec.device_type = device_type;
  rec.backend_name = GetBackendName(device_type);
  rec.dims = src.Dims();
  rec.strides = src.Strides();
  rec.storage_offset = src.StorageOffset();
  rec.native_stride_supported = true;
  rec.allocated_new_storage = false;
  rec.materialized = false;
  rec.fallback_reason = "";
  rec.copied_bytes = 0;
  rec.debug_info = debug_info;
  fb.Record(std::move(rec));
}

void RecordGradientScatter(const Tensor &grad_out, const Tensor &grad_in,
                           const std::string &op_name,
                           bool allocated_new_storage,
                           size_t device_transfer_bytes,
                           const std::string &debug_info) {
  auto &fb = StrideFeedback::Instance();
  if (!fb.IsEnabled()) {
    return;
  }
  const auto device_type = grad_out.GetDevice().type();
  StrideFeedbackRecord rec;
  rec.op_name = op_name;
  rec.kind = StrideFeedbackEventKind::kGradientScatter;
  rec.is_backward = true;
  rec.device_type = device_type;
  rec.backend_name = GetBackendName(device_type);
  rec.dims = grad_out.Dims();
  rec.strides = grad_out.Strides();
  rec.storage_offset = grad_out.StorageOffset();
  rec.out_dims = grad_in.Dims();
  rec.out_strides = grad_in.Strides();
  rec.native_stride_supported = true;
  rec.allocated_new_storage = allocated_new_storage;
  rec.materialized = false;
  rec.fallback_reason = "";
  rec.copied_bytes = 0;
  rec.device_transfer_bytes = device_transfer_bytes;
  // Scatter reads grad_out and writes/updates slice elements in grad_in
  // (plus full grad_in zero-init when newly allocated).
  rec.grad_traffic_bytes =
      2 * grad_out.SizeInBytes() +
      (allocated_new_storage ? grad_in.SizeInBytes() : 0);
  rec.debug_info = debug_info;
  fb.Record(std::move(rec));
}

void RecordGradientAccum(const Tensor &grad, const std::string &op_name,
                         bool allocated_new_storage,
                         const std::string &debug_info) {
  auto &fb = StrideFeedback::Instance();
  if (!fb.IsEnabled()) {
    return;
  }
  const auto device_type = grad.GetDevice().type();
  StrideFeedbackRecord rec;
  rec.op_name = op_name;
  rec.kind = StrideFeedbackEventKind::kGradientAccum;
  rec.is_backward = true;
  rec.device_type = device_type;
  rec.backend_name = GetBackendName(device_type);
  rec.dims = grad.Dims();
  rec.strides = grad.Strides();
  rec.storage_offset = grad.StorageOffset();
  rec.native_stride_supported = grad.IsContiguous();
  rec.allocated_new_storage = allocated_new_storage;
  rec.materialized = false;
  rec.fallback_reason = "";
  rec.copied_bytes = 0;
  // Read src + read dst + write dst = 3x tensor bytes.
  rec.grad_traffic_bytes = 3 * grad.SizeInBytes();
  rec.debug_info = debug_info;
  fb.Record(std::move(rec));
}

std::shared_ptr<Tensor> EnsureContiguous(const std::shared_ptr<Tensor> &tensor,
                                         const std::string &op_name,
                                         const std::string &fallback_reason,
                                         const std::string &debug_info) {
  if (!tensor || tensor->IsContiguous()) {
    return tensor;
  }

  const auto device = tensor->GetDevice();
  const auto device_type = device.type();
  CHECK(BackendSupportsContiguous(device_type))
      << "EnsureContiguous(" << op_name << "): backend " << device.ToString()
      << " does not register a 'Contiguous' kernel; refusing silent "
         "non-contiguous execution (see ISS-001).";

  core::DeviceGuard guard(device);
  auto materialized = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device_type, "Contiguous"}, tensor);
  materialized->set_requires_grad(tensor->requires_grad());
  materialized->set_sequence_parallel(tensor->sequence_parallel());
  materialized->set_is_expert_parallel(tensor->is_expert_parallel());

  RecordMaterialization(*tensor, op_name, fallback_reason, debug_info);
  return materialized;
}

}  // namespace infini_train::core
