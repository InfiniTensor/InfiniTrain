#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace infini_train {
class Tensor;

namespace utils {

// How an operator dealt with the layout of one of its inputs.
enum class StrideHandling {
  kZeroCopyView,  // only layout metadata changed, no element was moved
  kMaterialized,  // the input was copied into a dense tensor before the kernel
};

// One observation about a strided input.
struct StrideRecord {
  std::string op_name;
  StrideHandling handling = StrideHandling::kZeroCopyView;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;
  // Why a dense copy was needed. Empty for zero-copy views.
  std::string reason;
};

// Sinks observe every record, which keeps the mechanism extensible without
// touching the recording sites.
using StrideSink = std::function<void(const StrideRecord &)>;

// Collects how operators handle strided inputs and owns the global switch that
// falls back to the original materializing implementations.
//
// Environment variables (read once, on first use):
//   INFINI_TRAIN_STRIDE_MODE=view|legacy  layout mode, default "view"
//   INFINI_TRAIN_STRIDE_FEEDBACK=0|1      collect records, default 0
//
// Recording is off by default: Record() is only reached after an atomic flag
// check, so a disabled registry costs one load per strided input.
class StrideFeedback {
 public:
  static StrideFeedback &Instance();

  // True when records must be built, i.e. feedback is enabled or a sink is
  // registered. Call sites check this before filling in a record.
  bool active() const;

  void Record(StrideRecord record);

  void RegisterSink(StrideSink sink);
  void ClearSinks();

  bool enabled() const;
  void set_enabled(bool enabled);

  const std::vector<StrideRecord> &records() const;
  void Clear();

  // Per-operator counts, one line per operator, e.g.
  // "TransposeFunction: 4 zero-copy view, 0 materialized".
  std::string Summary() const;

  // Per-operator counts broken down by handling, reason and layout, one line
  // per distinct signature, e.g.
  // "MulFunction: 8 materialized dims=[4,64,32,32] strides=[131072,2048,64,1]"
  // " (forward kernel assumes a dense layout)".
  std::string DetailedSummary() const;

 private:
  StrideFeedback();

  std::atomic<bool> enabled_{false};
  std::atomic<bool> active_{false};
  std::vector<StrideSink> sinks_;
  std::vector<StrideRecord> records_;
};

// True when the original implementations must be used, i.e. view operations
// materialize their result instead of returning a zero-copy view.
bool LegacyStrideMode();

void RecordZeroCopyView(const std::string &op_name, const Tensor &input);
void RecordMaterialized(const std::string &op_name, const Tensor &input,
                        const std::string &reason);

}  // namespace utils
}  // namespace infini_train
