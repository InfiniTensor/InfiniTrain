#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace infini_train {
namespace utils {

// A lightweight, process-wide diagnostic + fallback controller for the
// zero-copy strided-view optimisations (View / Transpose / Slice / Expand /
// Matmul / Elementwise / Concat / Stack).
//
// Controlled by environment variables (read once at first use):
//   INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK=1
//       Force every strided fast-path to fall back to the original
//       contiguous-copy behaviour (for A/B comparison and fault isolation).
//   INFINI_TRAIN_STRIDED_FEEDBACK_LOG=1 | summary
//       Record zero-copy hits and contiguous fallbacks per operator; with
//       "summary" a human-readable summary is printed on process exit (and
//       can also be dumped explicitly via DumpSummary()).
//
// The class is header-light: all state lives in a single instance protected
// by a mutex so it is safe to call concurrently from host threads.
class StridedFeedback {
 public:
  static StridedFeedback &Instance();

  StridedFeedback(const StridedFeedback &) = delete;
  StridedFeedback &operator=(const StridedFeedback &) = delete;

  // Whether the global one-click contiguous fallback is enabled.
  bool ShouldForceFallback() const;

  // Whether diagnostics recording is enabled.
  bool LogEnabled() const;

  // Record a zero-copy fast-path hit for `op`. `dims`/`strides` are only
  // retained (as a snapshot string) when logging is enabled.
  void RecordHit(const std::string &op, const std::vector<int64_t> &dims,
                 const std::vector<int64_t> &strides);

  // Record a contiguous-copy fallback for `op` with a machine-readable
  // `reason` (e.g. "non_blas_batch_stride", "elementwise_non_contiguous").
  void RecordFallback(const std::string &op, const std::string &reason,
                      const std::vector<int64_t> &dims,
                      const std::vector<int64_t> &strides);

  // Print a summary of all counters to stdout. Safe to call multiple times.
  void DumpSummary() const;

  // Testing helpers: reset all counters and environment-derived flags.
  void ResetForTest();

  struct Counter {
    int64_t hits = 0;
    int64_t fallbacks = 0;
  };

  // Returns a thread-safe snapshot copy of all per-operator counters.
  std::unordered_map<std::string, Counter> Counters() const;
  int64_t TotalHits() const;
  int64_t TotalFallbacks() const;

  ~StridedFeedback();

 private:
  StridedFeedback();
  void LoadEnv();

  std::atomic<bool> force_fallback_{false};
  std::atomic<bool> log_enabled_{false};
  mutable std::mutex mu_;
  std::unordered_map<std::string, Counter> counters_;
  std::unordered_map<std::string, std::string> last_reason_;
  std::unordered_map<std::string, std::string> last_shape_snapshot_;
};

// Convenience wrappers used at call sites.
inline bool StridedForceFallback() {
  return StridedFeedback::Instance().ShouldForceFallback();
}

}  // namespace utils
}  // namespace infini_train
