#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"

namespace infini_train {

enum class StrideFallbackReason {
  kDirect,
  kRequestedContiguous,
  kKernelRequiresContiguous,
  kForcedContiguous,
  kLegacyViewCopy,
  kNonAffineMatrix,
  kNonAffineMatrixRows,
  kCommBoundary,
  kMissingLayoutKernels,
  kMatrixPanelPacking,
};

std::string_view StrideFallbackReasonToString(StrideFallbackReason reason);

struct StrideEvent {
  std::string op;
  Device backend;
  std::vector<int64_t> sizes, strides;
  size_t offset = 0;
  size_t materialized_bytes = 0;
  std::string reason;
  DataType dtype = DataType::kFLOAT32;
  unsigned arg_index = 0;
};

// Counts tensor arguments by handling path, grouped by operation and device.
struct StrideSummaryEntry {
  std::string op;
  Device backend;
  DataType dtype = DataType::kFLOAT32;
  uint64_t contiguous = 0, strided_direct = 0, fallback = 0;
  size_t materialized_bytes = 0;
  uint64_t strided_accepted = 0;
};

struct StrideSummary {
  uint64_t kernel_calls = 0;
  std::vector<StrideSummaryEntry> entries;
};

// Per-thread capture avoids global contention. Disabled in normal execution.
class StrideFeedback {
 public:
  // Enabled modes retain counters. kFallbacks adds fallback events, while
  // kFull retains events for every tensor argument.
  enum class Mode { kDisabled, kSummary, kFallbacks, kFull };

  static void SetMode(Mode mode);
  static Mode GetMode();
  static void Enable(bool enabled);
  static bool Enabled();

  // Compatibility accessors for the process-wide LayoutConfig settings.
  static void SetForceContiguous(bool enabled);
  static void ForceContiguous(bool enabled);
  static bool Forced();
  static void SetLegacyViews(bool enabled);
  static bool LegacyViews();

  static void Reset();
  static std::vector<StrideEvent> Events();

  // Dispatcher invocations, counted while capture is enabled.
  static uint64_t KernelCalls();

  static StrideSummary Summary();
  static void WriteSummary(std::ostream &stream);

  static void WriteLog(std::ostream &stream);
};

}  // namespace infini_train
