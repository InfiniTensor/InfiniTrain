#include "infini_train/include/stride_feedback.h"

#include <stdint.h>

#include <map>
#include <mutex>
#include <sstream>
#include <tuple>
#include <utility>

namespace infini_train {
namespace {
using Key = std::tuple<std::string, StrideFeedback::Support, std::string>;
struct Counters {
  std::mutex mutex;
  std::map<Key, uint64_t> counts;
};

Counters &GetCounters() {
  static Counters counters;
  return counters;
}
}  // namespace

void StrideFeedback::SetEnabled(bool enabled) {
  enabled_.store(enabled, std::memory_order_relaxed);
}

bool StrideFeedback::Enabled() {
  return enabled_.load(std::memory_order_relaxed);
}

void StrideFeedback::Record(std::string_view operation, Support support,
                            std::string_view reason) {
  if (!Enabled()) {
    return;
  }
  auto &counters = GetCounters();
  std::lock_guard guard(counters.mutex);
  ++counters.counts[Key(operation, support, reason)];
}

std::string StrideFeedback::Summary() {
  auto &counters = GetCounters();
  std::lock_guard guard(counters.mutex);
  std::ostringstream out;
  for (const auto &[key, count] : counters.counts) {
    const auto &[op, support, reason] = key;
    out << "StrideFeedback op=" << op
        << " support=" << (support == Support::kNative ? "native" : "fallback")
        << " count=" << count << " reason=" << reason << '\n';
  }
  return out.str();
}

void StrideFeedback::Reset() {
  auto &counters = GetCounters();
  std::lock_guard guard(counters.mutex);
  counters.counts.clear();
}
}  // namespace infini_train
