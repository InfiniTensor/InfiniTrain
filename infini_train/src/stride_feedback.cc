#include "infini_train/include/stride_feedback.h"

#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/stride_feedback_internal.h"

namespace infini_train {

std::string_view StrideFallbackReasonToString(StrideFallbackReason reason) {
  switch (reason) {
    case StrideFallbackReason::kDirect:
      return "direct";
    case StrideFallbackReason::kRequestedContiguous:
      return "requested_contiguous";
    case StrideFallbackReason::kKernelRequiresContiguous:
      return "kernel_requires_contiguous";
    case StrideFallbackReason::kForcedContiguous:
      return "forced_contiguous";
    case StrideFallbackReason::kLegacyViewCopy:
      return "legacy_view_copy";
    case StrideFallbackReason::kNonAffineMatrix:
      return "non_affine_matrix";
    case StrideFallbackReason::kNonAffineMatrixRows:
      return "non_affine_matrix_rows";
    case StrideFallbackReason::kCommBoundary:
      return "comm_boundary";
    case StrideFallbackReason::kMissingLayoutKernels:
      return "missing_layout_kernels";
    case StrideFallbackReason::kMatrixPanelPacking:
      return "matrix_panel_packing";
  }
  throw std::invalid_argument("Unknown stride fallback reason");
}

namespace {

using Mode = StrideFeedback::Mode;

std::string_view Env(const char *name) {
  const char *value = std::getenv(name);
  return value ? value : "";
}

Mode InitialMode() {
  auto value = Env("INFINITRAIN_STRIDE_FEEDBACK");
  if (value == "summary") return Mode::kSummary;
  if (value == "fallbacks") return Mode::kFallbacks;
  if (value == "full" || value == "1") return Mode::kFull;
  return Mode::kDisabled;
}

std::atomic<Mode> mode{InitialMode()};
std::atomic<uint64_t> full_mode_generation{0};

// Preparing records arguments, then Running marks invocation. A matrix kernel
// can enter Packing and dispatch a nested StridedCopy (Copying). Keep that copy
// in the same sequence so later packing reports still match the outer call.
struct Dispatch {
  enum class Phase { kPreparing, kRunning, kPacking, kCopying };
  Phase phase = Phase::kPreparing;
  uint64_t sequence = 0;

  void Prepare(bool is_materialization_kernel) {
    if ((phase == Phase::kPacking || phase == Phase::kCopying) &&
        is_materialization_kernel) {
      phase = Phase::kCopying;
    } else if (phase != Phase::kPreparing) {
      ++sequence;
      phase = Phase::kPreparing;
    }
  }

  void Invoke() {
    // A call without tensor arguments has no Prepare step.
    if (phase == Phase::kRunning || phase == Phase::kPacking) ++sequence;
    phase = Phase::kRunning;
  }
};
thread_local Dispatch dispatch;

struct RecordedEvent {
  StrideEvent event;
  uint64_t generation;
  uint64_t sequence;
  bool upgrade;
};

// Dispatch and kernel packing can land in different banks. Keep both counts
// additive until the snapshot has merged all workers and epochs.
struct EntryCounters {
  std::string op;
  Device backend;
  DataType dtype;
  uint64_t contiguous = 0, strided_accepted = 0;
  uint64_t dispatch_fallback = 0, internal_fallback = 0;
  size_t materialized_bytes = 0;
};

struct Counters {
  uint64_t kernel_calls = 0;
  std::vector<EntryCounters> entries;
};

struct Capture {
  Counters summary;
  std::vector<RecordedEvent> events;

  // Replace the matching direct event in place so a packed argument is counted
  // once. Never match across calls or feedback mode changes.
  bool UpgradeDirect(RecordedEvent &record) {
    auto &fallback = record.event;
    for (auto it = events.rbegin(); it != events.rend(); ++it) {
      if (it->sequence != record.sequence ||
          it->generation != record.generation)
        break;
      auto &event = it->event;
      if (event.op == fallback.op && event.arg_index == fallback.arg_index &&
          event.reason == "direct" && event.backend == fallback.backend &&
          event.dtype == fallback.dtype && event.sizes == fallback.sizes &&
          event.strides == fallback.strides &&
          event.offset == fallback.offset) {
        event.reason = std::move(fallback.reason);
        event.materialized_bytes = fallback.materialized_bytes;
        return true;
      }
    }
    return false;
  }

  void AddEvent(const std::string &op, const Tensor &t,
                StrideFallbackReason reason, size_t bytes, unsigned arg_index,
                bool upgrade = false) {
    StrideEvent event{op,
                      t.GetDevice(),
                      t.Dims(),
                      t.Strides(),
                      t.StorageOffset(),
                      bytes,
                      std::string(StrideFallbackReasonToString(reason)),
                      t.Dtype(),
                      arg_index};
    RecordedEvent record{std::move(event),
                         full_mode_generation.load(std::memory_order_relaxed),
                         dispatch.sequence, upgrade};
    if (upgrade && UpgradeDirect(record)) return;
    // A snapshot may already have moved the matching argument to history.
    // Only the collector can retry the upgrade there.
    events.push_back(std::move(record));
  }
};

EntryCounters &Entry(Counters &summary, const std::string &op,
                     const Device &device, DataType dtype) {
  for (auto &entry : summary.entries) {
    if (entry.op == op && entry.backend == device && entry.dtype == dtype)
      return entry;
  }
  return summary.entries.emplace_back(EntryCounters{op, device, dtype});
}

void Merge(Counters &dst, const Counters &src) {
  dst.kernel_calls += src.kernel_calls;
  for (const auto &e : src.entries) {
    auto &target = Entry(dst, e.op, e.backend, e.dtype);
    target.contiguous += e.contiguous;
    target.strided_accepted += e.strided_accepted;
    target.dispatch_fallback += e.dispatch_fallback;
    target.internal_fallback += e.internal_fallback;
    target.materialized_bytes += e.materialized_bytes;
  }
}

// Each worker writes to banks[epoch % 2] after publishing and rechecking its
// epoch. Collect flips the epoch, waits for old writers, then drains the sealed
// bank while new events go to the other bank.
struct Bucket {
  Capture banks[2];
  // Only the collector touches history, after transferring a sealed bank.
  Capture history;
  std::atomic<uint64_t> writing_epoch{0};
  std::atomic<bool> exited{false};
};

std::atomic<uint64_t> epoch{1};

struct Registry {
  std::mutex mutex;
  std::vector<std::unique_ptr<Bucket>> buckets;
  pthread_key_t key;

  Registry() {
    // Keep the bucket live through C++ thread_local destruction. Reset can
    // reclaim it after the pthread exit notification publishes the last write.
    if (pthread_key_create(&key, [](void *ptr) {
          static_cast<Bucket *>(ptr)->exited.store(true,
                                                   std::memory_order_release);
        }) != 0)
      throw std::runtime_error("Cannot create stride feedback thread key");
  }

  Bucket &LocalBucket() {
    if (auto *bucket = static_cast<Bucket *>(pthread_getspecific(key)))
      return *bucket;
    std::lock_guard lock(mutex);
    auto &bucket = buckets.emplace_back(std::make_unique<Bucket>());
    if (pthread_setspecific(key, bucket.get()) != 0) {
      buckets.pop_back();
      throw std::runtime_error("Cannot register stride feedback bucket");
    }
    return *bucket;
  }
};

Registry &GetRegistry() {
  // ExitReport and late thread-local destructors can outlive static objects.
  static Registry *instance = new Registry();
  return *instance;
}

struct Writing {
  Bucket &bucket;
  ~Writing() { bucket.writing_epoch.store(0, std::memory_order_release); }
};

template <typename F>
void Record(F update) {
  auto &bucket = GetRegistry().LocalBucket();
  Writing writing{bucket};
  uint64_t current;
  do {
    current = epoch.load(std::memory_order_acquire);
    bucket.writing_epoch.store(current, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
  } while (current != epoch.load(std::memory_order_acquire));
  update(bucket.banks[current % 2]);
}

template <typename F>
void Collect(F visit, bool reset = false) {
  auto &registry = GetRegistry();
  std::lock_guard lock(registry.mutex);
  const auto sealed = epoch.load(std::memory_order_relaxed);
  epoch.store(sealed + 1, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  // Finish every sealed writer before any allocation can interrupt Collect
  // and allow a later rotation to reuse the same bank.
  for (const auto &bucket : registry.buckets) {
    while (bucket->writing_epoch.load(std::memory_order_acquire) == sealed)
      std::this_thread::yield();
  }
  for (auto &bucket : registry.buckets) {
    auto &bank = bucket->banks[sealed % 2];
    auto &history = bucket->history;
    if (reset) {
      bank = {};
      history = {};
    } else {
      Merge(history.summary, bank.summary);
      bank.summary = {};
      for (auto &record : bank.events) {
        if (record.upgrade) {
          if (history.UpgradeDirect(record)) continue;
          // A standalone fallback must not cancel another call's direct read.
          const auto &e = record.event;
          auto &entry = Entry(history.summary, e.op, e.backend, e.dtype);
          --entry.internal_fallback;
          ++entry.dispatch_fallback;
        }
        history.events.push_back(std::move(record));
      }
      bank.events.clear();
      visit(history);
    }
  }
  if (reset) {
    std::erase_if(registry.buckets, [sealed](const auto &bucket) {
      // An exited worker may have recorded after the epoch rotation.
      return bucket->exited.load(std::memory_order_acquire) &&
             bucket->banks[(sealed + 1) % 2].summary.kernel_calls == 0 &&
             bucket->banks[(sealed + 1) % 2].summary.entries.empty();
    });
  }
}

// Preserve dispatch order within each worker. Order worker streams by content
// so scheduling and thread ID reuse cannot change the log of a completed run.
auto EventKey(const StrideEvent &e) {
  return std::tuple_cat(
      std::tie(e.op, e.reason, e.dtype, e.arg_index),
      std::tuple(e.backend.type(), e.backend.index()),
      std::tie(e.sizes, e.strides, e.offset, e.materialized_bytes));
}

std::vector<StrideEvent> SnapshotEvents(uint64_t &calls) {
  std::vector<std::vector<StrideEvent>> streams;
  size_t size = 0;
  Collect([&](const Capture &c) {
    calls += c.summary.kernel_calls;
    if (!c.events.empty()) {
      auto &stream = streams.emplace_back();
      stream.reserve(c.events.size());
      for (const auto &record : c.events) stream.push_back(record.event);
      size += c.events.size();
    }
  });
  if (streams.size() == 1) return std::move(streams.front());
  std::sort(streams.begin(), streams.end(), [](const auto &a, const auto &b) {
    return std::lexicographical_compare(
        a.begin(), a.end(), b.begin(), b.end(),
        [](const auto &x, const auto &y) { return EventKey(x) < EventKey(y); });
  });
  std::vector<StrideEvent> events;
  events.reserve(size);
  for (auto &stream : streams)
    for (auto &event : stream) events.push_back(std::move(event));
  return events;
}

struct ExitReport {
  ~ExitReport() {
    const auto path = Env("INFINITRAIN_STRIDE_FEEDBACK_FILE");
    const auto current = StrideFeedback::GetMode();
    if (current == Mode::kDisabled || path.empty()) return;
    std::string filename(path);
    const auto rank = Env("RANK");
    const auto world_size = Env("WORLD_SIZE");
    if (!rank.empty() || !Env("LOCAL_RANK").empty() ||
        (!world_size.empty() && world_size != "1")) {
      if (!rank.empty() &&
          rank.find_first_not_of("0123456789") == std::string_view::npos) {
        filename += ".rank" + std::string(rank);
      }
      filename += ".pid" + std::to_string(getpid());
    }
    std::ofstream out(filename);
    if (current == Mode::kSummary)
      StrideFeedback::WriteSummary(out);
    else
      StrideFeedback::WriteLog(out);
  }
} exit_report;

}  // namespace

void StrideFeedback::SetMode(Mode value) {
  full_mode_generation.fetch_add(1, std::memory_order_relaxed);
  mode.store(value, std::memory_order_relaxed);
}

StrideFeedback::Mode StrideFeedback::GetMode() {
  return mode.load(std::memory_order_relaxed);
}

void StrideFeedback::Enable(bool enabled) {
  SetMode(enabled ? Mode::kFull : Mode::kDisabled);
}

bool StrideFeedback::Enabled() { return GetMode() != Mode::kDisabled; }

void StrideFeedback::SetForceContiguous(bool enabled) {
  LayoutConfig::SetForceContiguous(enabled);
}

void StrideFeedback::ForceContiguous(bool enabled) {
  LayoutConfig::ForceContiguous(enabled);
}

bool StrideFeedback::Forced() { return LayoutConfig::Forced(); }

void StrideFeedback::SetLegacyViews(bool enabled) {
  LayoutConfig::SetLegacyViews(enabled);
}

bool StrideFeedback::LegacyViews() { return LayoutConfig::LegacyViews(); }

void StrideFeedback::Reset() {
  Collect([](const Capture &) {}, true);
}

std::vector<StrideEvent> StrideFeedback::Events() {
  uint64_t calls = 0;
  return SnapshotEvents(calls);
}

uint64_t StrideFeedback::KernelCalls() {
  uint64_t calls = 0;
  Collect([&](const Capture &c) { calls += c.summary.kernel_calls; });
  return calls;
}

StrideSummary StrideFeedback::Summary() {
  Counters totals;
  Collect([&](const Capture &c) { Merge(totals, c.summary); });
  StrideSummary result;
  result.kernel_calls = totals.kernel_calls;
  result.entries.reserve(totals.entries.size());
  for (auto &total : totals.entries) {
    auto &entry = result.entries.emplace_back(
        StrideSummaryEntry{std::move(total.op), total.backend, total.dtype});
    entry.contiguous = total.contiguous;
    entry.strided_accepted = total.strided_accepted;
    entry.strided_direct =
        total.strided_accepted > total.internal_fallback
            ? total.strided_accepted - total.internal_fallback
            : 0;
    entry.fallback = total.dispatch_fallback + total.internal_fallback;
    entry.materialized_bytes = total.materialized_bytes;
  }
  auto key = [](const StrideSummaryEntry &e) {
    return std::tuple(std::string_view(e.op), e.backend.type(),
                      e.backend.index(), e.dtype);
  };
  std::sort(result.entries.begin(), result.entries.end(),
            [&](const auto &a, const auto &b) { return key(a) < key(b); });
  return result;
}

void StrideFeedback::WriteSummary(std::ostream &stream) {
  const auto summary = Summary();
  stream << "dispatcher_kernel_calls=" << summary.kernel_calls << '\n';
  for (const auto &e : summary.entries)
    stream << "op=" << e.op << " backend=" << e.backend.ToString()
           << " dtype=" << kDataTypeToDesc.at(e.dtype)
           << " contiguous=" << e.contiguous
           << " strided_direct=" << e.strided_direct
           << " fallback=" << e.fallback
           << " materialized_bytes=" << e.materialized_bytes
           << " strided_accepted=" << e.strided_accepted << '\n';
}

void StrideFeedback::WriteLog(std::ostream &stream) {
  uint64_t calls = 0;
  const auto events = SnapshotEvents(calls);
  stream << "dispatcher_kernel_calls=" << calls << '\n';
  for (const auto &event : events) {
    stream << "op=" << event.op << " backend=" << event.backend.ToString();
    stream << " sizes=[";
    for (size_t i = 0; i < event.sizes.size(); ++i)
      stream << (i ? "," : "") << event.sizes[i];
    stream << "] strides=[";
    for (size_t i = 0; i < event.strides.size(); ++i)
      stream << (i ? "," : "") << event.strides[i];
    stream << "] offset=" << event.offset << " execution="
           << (event.reason == "direct" ? "direct" : "fallback")
           << " reason=" << event.reason
           << " materialized_bytes=" << event.materialized_bytes
           << " dtype=" << kDataTypeToDesc.at(event.dtype)
           << " arg_index=" << event.arg_index << '\n';
  }
}

namespace detail {

size_t StrideFeedbackBucketCount() {
  size_t count = 0;
  Collect([&](const Capture &) { ++count; });
  return count;
}

void RecordKernelCall() {
  if (StrideFeedback::Enabled()) [[unlikely]] {
    dispatch.Invoke();
    Record([](Capture &capture) { ++capture.summary.kernel_calls; });
  }
}

void RecordStrideEvent(const std::string &op, const Tensor &t,
                       StrideFallbackReason reason, size_t bytes,
                       unsigned arg_index, bool is_materialization_kernel) {
  const auto current = StrideFeedback::GetMode();
  if (current == Mode::kDisabled) return;
  dispatch.Prepare(is_materialization_kernel);
  Record([&](Capture &c) {
    auto &entry = Entry(c.summary, op, t.GetDevice(), t.Dtype());
    const bool direct = reason == StrideFallbackReason::kDirect;
    if (!direct) {
      ++entry.dispatch_fallback;
      entry.materialized_bytes += bytes;
    } else if (t.IsContiguous()) {
      ++entry.contiguous;
    } else {
      ++entry.strided_accepted;
    }
    if (current == Mode::kFull || (current == Mode::kFallbacks && !direct))
      c.AddEvent(op, t, reason, bytes, arg_index);
  });
}

void RecordKernelStrideFallback(const std::string &op, const Tensor &t,
                                StrideFallbackReason reason, size_t bytes,
                                unsigned arg_index) {
  const auto current = StrideFeedback::GetMode();
  if (current == Mode::kDisabled) return;
  if (reason == StrideFallbackReason::kNonAffineMatrix ||
      reason == StrideFallbackReason::kNonAffineMatrixRows)
    dispatch.phase = Dispatch::Phase::kPacking;
  Record([&](Capture &c) {
    auto &entry = Entry(c.summary, op, t.GetDevice(), t.Dtype());
    ++entry.internal_fallback;
    entry.materialized_bytes += bytes;
    if (current == Mode::kFull || current == Mode::kFallbacks)
      c.AddEvent(op, t, reason, bytes, arg_index, current == Mode::kFull);
  });
}

}  // namespace detail
}  // namespace infini_train
