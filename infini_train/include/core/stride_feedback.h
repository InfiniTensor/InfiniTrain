#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;

namespace core {

enum class StrideFeedbackMode : int {
  kOff = 0,
  kSummary = 1,
  kVerbose = 2,
};

enum class StrideFeedbackEventKind : int {
  kMaterialization = 0,
  kNativeStridedHit = 1,
  kGradientScatter = 2,
  kGradientAccum = 3,
  kZeroCopyView = 4,
};

struct StrideFeedbackRecord {
  std::string op_name;
  StrideFeedbackEventKind kind = StrideFeedbackEventKind::kMaterialization;
  bool is_backward = false;
  Device::DeviceType device_type = Device::DeviceType::kCPU;
  std::string backend_name;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;
  int64_t storage_offset = 0;
  std::vector<int64_t> out_dims;
  std::vector<int64_t> out_strides;
  bool native_stride_supported = false;
  bool allocated_new_storage = false;
  bool materialized = false;
  std::string fallback_reason;
  // Logical tensor copy bytes for materialization (preserved name for compat).
  size_t copied_bytes = 0;
  // Explicit host/device transfer bytes (e.g. H2D metadata or cross-device copy).
  size_t device_transfer_bytes = 0;
  // Gradient scatter / accumulation compute traffic bytes (distinct from copy).
  size_t grad_traffic_bytes = 0;
  std::string debug_info;
};

struct StrideFeedbackStats {
  uint64_t total_events = 0;
  uint64_t materialized_events = 0;
  uint64_t native_strided_hits = 0;
  uint64_t gradient_scatter_events = 0;
  uint64_t gradient_accum_events = 0;
  uint64_t total_copied_bytes = 0;
  uint64_t total_device_transfer_bytes = 0;
  uint64_t total_grad_traffic_bytes = 0;
  std::unordered_map<std::string, uint64_t> op_materializations;
  std::unordered_map<std::string, uint64_t> reason_counts;
};

class StrideFeedback {
 public:
  static StrideFeedback &Instance();

  StrideFeedbackMode GetMode() const {
    return mode_.load(std::memory_order_relaxed);
  }
  void SetMode(StrideFeedbackMode mode) {
    mode_.store(mode, std::memory_order_relaxed);
  }
  bool IsEnabled() const {
    return GetMode() != StrideFeedbackMode::kOff;
  }

  void Record(StrideFeedbackRecord record);
  void Reset();

  StrideFeedbackStats GetStats() const;
  std::vector<StrideFeedbackRecord> GetRecords() const;
  std::string FormatSummary() const;

 private:
  StrideFeedback();

  std::atomic<StrideFeedbackMode> mode_{StrideFeedbackMode::kOff};
  mutable std::mutex mutex_;
  StrideFeedbackStats stats_;
  std::vector<StrideFeedbackRecord> records_;
};

// Returns true if INFINITRAIN_FORCE_LEGACY_VIEW is enabled via environment
// variable ("1", "true", "on", "yes").
bool ForceLegacyView();

// Returns true if INFINITRAIN_FORCE_LEGACY_STRIDED_OPS is enabled via
// environment variable ("1", "true", "on", "yes"). Allows isolating zero-copy
// View gains from native strided kernel gains in A/B/C benchmarks.
bool ForceLegacyStridedOps();

// Returns true if INFINITRAIN_FORCE_LEGACY_BACKWARD_OPT is enabled via
// environment variable ("1", "true", "on", "yes"). Allows isolating Phase 8
// backward optimizations (zero-copy StackBackward, optimized SliceBackward,
// etc.) from Phase 7 strided forward/backward ops in ablation benchmarks.
bool ForceLegacyBackwardOpt();

// Controls the SliceBackward execution tier for A/B/C/D evaluation:
//   kLegacy (A): original SliceBackward (alloc + Fill(0) + H2D meta + Accum)
//   kPod    (B): Layer 1 POD metadata + native strided grad_output + fast index
//   kShared (C): Layer 2 safe shared parent grad buffer + direct scatter-add
//   kFused  (D): Layer 3 provably disjoint full-cover fused scatter (falls back
//                to kShared for partial/overlapping slices)
enum class SliceBackwardMode : int {
  kLegacy = 0,
  kPod = 1,
  kShared = 2,
  kFused = 3,
};

SliceBackwardMode GetSliceBackwardMode();

// Returns true if the backend registers a "Contiguous" materialization kernel.
bool BackendSupportsContiguous(Device::DeviceType device_type);

// Centralized capability gate for zero-copy View ops (`Transpose`, `Slice`,
// `Split`, etc.): enabled only when `INFINITRAIN_FORCE_LEGACY_VIEW` is false
// AND the backend registers a verified `Contiguous` materialization kernel
// (protecting read-only native MACA / PrivateUse1 backends per ISS-001).
bool CanUseZeroCopyView(Device::DeviceType device_type);

// Fine-grained per-operator, per-backend native stride capability gate.
// Never unconditionally enables unverified backends (e.g. read-only MACA
// kPrivateUse1).
enum class StridedOp {
  kCast = 0,
  kFill,
  kElementwiseUnary,
  kElementwiseBinary,
  kMatmul,
  kLinear,
  kLayerNorm,
  kReduction,
  kStackBackward,
  kSliceBackward,
  kRepeatInterleave,
};

bool BackendSupportsStridedOp(Device::DeviceType device_type, StridedOp op);

// Returns human-readable backend name ("cpu", "cuda", or PrivateUse1 name).
std::string GetBackendName(Device::DeviceType device_type);

// Records a materialization event when StrideFeedback is enabled (fast no-op
// when mode == kOff).
void RecordMaterialization(const Tensor &src, const std::string &op_name,
                           const std::string &fallback_reason,
                           const std::string &debug_info = "");

// Records a native strided execution hit (materialized=false, copied_bytes=0)
// when StrideFeedback is enabled (fast no-op when mode == kOff).
void RecordNativeStridedHit(const Tensor &src, const std::string &op_name,
                            const std::string &debug_info = "");

// Records a gradient scatter event (e.g. SliceBackward), strictly separating
// gradient compute traffic and device metadata transfer bytes from logical
// materialization copy bytes.
void RecordGradientScatter(const Tensor &grad_out, const Tensor &grad_in,
                           const std::string &op_name,
                           bool allocated_new_storage,
                           size_t device_transfer_bytes,
                           const std::string &debug_info = "");

// Records a gradient accumulation event (e.g. BackwardPartial / AccumulateGrad).
void RecordGradientAccum(const Tensor &grad, const std::string &op_name,
                         bool allocated_new_storage,
                         const std::string &debug_info = "");

// Non-recursive, autograd-safe guardrail for operators that require contiguous
// input tensors.
// - Fast path: if `!tensor || tensor->IsContiguous()`, returns `tensor` with
//   zero allocation, zero lock, and zero kernel launch.
// - Slow path: invokes `{device, "Contiguous"}` directly through Dispatcher
//   (bypassing autograd::Function::Apply to prevent recursion and preserve the
//   caller's autograd graph) and records a StrideFeedback event if enabled.
// - ISS-001 safety: fails loudly if the backend does not register "Contiguous".
std::shared_ptr<Tensor> EnsureContiguous(
    const std::shared_ptr<Tensor> &tensor, const std::string &op_name,
    const std::string &fallback_reason = "op_requires_contiguous",
    const std::string &debug_info = "");

}  // namespace core
}  // namespace infini_train
