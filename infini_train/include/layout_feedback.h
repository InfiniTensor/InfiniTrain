#pragma once

#include <array>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace infini_train {

// Kinds of layout-driven work the framework performs on behalf of kernels.
// Every event is something a reviewer may want to eliminate later, so each one
// is counted and can be streamed as JSON lines for offline analysis.
enum class LayoutEvent : int {
  // The kernel guard materialized a non-contiguous argument before a kernel
  // that only understands contiguous memory.
  kGateMaterialize = 0,
  // A void kernel received a materialized argument; the (possibly modified)
  // values were written back into the original strided view.
  kGateWriteBack,
  // Tensor::Contiguous() had to copy.
  kContiguousCopy,
  // Reshape/Flatten could not alias the input and copied it.
  kReshapeCopy,
  // The device copy engine fell back to per-run memcpy (no slice/permute
  // decomposition was possible).
  kSpanCopyFallback,
  // CopyFrom detected overlapping source/destination and staged a temporary.
  kOverlapStaged,
  // A strided view was written through (Fill/CopyFrom into a view).
  kViewWrite,
  kNumEvents,
};

const char *LayoutEventName(LayoutEvent event);

struct LayoutEventRecord {
  LayoutEvent event = LayoutEvent::kGateMaterialize;
  std::string kernel;
  int arg_index = -1;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  int64_t storage_offset = 0;
  int64_t bytes = 0;
  // Counts framework dispatches or memcpy runs for this layout event.
  // A single dispatch can launch multiple hardware kernels.
  int64_t dispatches = 0;
};

class LayoutFeedback {
 public:
  static LayoutFeedback &Instance();

  void Record(const LayoutEventRecord &record);

  int64_t Count(LayoutEvent event) const;
  int64_t Bytes(LayoutEvent event) const;
  int64_t Dispatches(LayoutEvent event) const;
  int64_t TotalCount() const;

  void Reset();

  // Writes one JSON object with per-event totals.
  void DumpSummaryJson(std::ostream &os) const;

  // When enabled (env INFINITRAIN_LAYOUT_FEEDBACK=1 or SetStreaming(true)),
  // every record is printed to stderr as a single JSON line prefixed by
  // "[LayoutFeedback] ", keeping stdout clean for log parsers.
  void SetStreaming(bool enabled);
  bool streaming() const;

 private:
  LayoutFeedback();

  std::array<int64_t, static_cast<int>(LayoutEvent::kNumEvents)> counts_{};
  std::array<int64_t, static_cast<int>(LayoutEvent::kNumEvents)> bytes_{};
  std::array<int64_t, static_cast<int>(LayoutEvent::kNumEvents)> dispatches_{};
  bool streaming_ = false;
};

}  // namespace infini_train
