#include "infini_train/include/layout_feedback.h"

#include <cstdlib>
#include <iostream>
#include <mutex>
#include <ostream>
#include <string_view>

namespace infini_train {
namespace {

std::mutex &FeedbackMutex() {
  static std::mutex mutex;
  return mutex;
}

void WriteIntArray(std::ostream &os, const std::vector<int64_t> &values) {
  os << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    os << (i ? "," : "") << values[i];
  }
  os << ']';
}

}  // namespace

const char *LayoutEventName(LayoutEvent event) {
  switch (event) {
    case LayoutEvent::kGateMaterialize:
      return "gate_materialize";
    case LayoutEvent::kGateWriteBack:
      return "gate_write_back";
    case LayoutEvent::kContiguousCopy:
      return "contiguous_copy";
    case LayoutEvent::kReshapeCopy:
      return "reshape_copy";
    case LayoutEvent::kSpanCopyFallback:
      return "span_copy_fallback";
    case LayoutEvent::kOverlapStaged:
      return "overlap_staged";
    case LayoutEvent::kViewWrite:
      return "view_write";
    case LayoutEvent::kNumEvents:
      break;
  }
  return "unknown";
}

LayoutFeedback::LayoutFeedback() {
  const char *value = std::getenv("INFINITRAIN_LAYOUT_FEEDBACK");
  streaming_ = value != nullptr && std::string_view(value) == "1";
}

LayoutFeedback &LayoutFeedback::Instance() {
  static LayoutFeedback instance;
  return instance;
}

void LayoutFeedback::Record(const LayoutEventRecord &record) {
  const int idx = static_cast<int>(record.event);
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  counts_[idx] += 1;
  bytes_[idx] += record.bytes;
  dispatches_[idx] += record.dispatches;
  if (!streaming_) {
    return;
  }
  std::cerr << "[LayoutFeedback] {\"event\":\"" << LayoutEventName(record.event)
            << "\",\"kernel\":\"" << record.kernel
            << "\",\"arg\":" << record.arg_index << ",\"sizes\":";
  WriteIntArray(std::cerr, record.sizes);
  std::cerr << ",\"strides\":";
  WriteIntArray(std::cerr, record.strides);
  std::cerr << ",\"offset\":" << record.storage_offset
            << ",\"bytes\":" << record.bytes
            << ",\"dispatches\":" << record.dispatches << "}\n";
}

int64_t LayoutFeedback::Count(LayoutEvent event) const {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  return counts_[static_cast<int>(event)];
}

int64_t LayoutFeedback::Bytes(LayoutEvent event) const {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  return bytes_[static_cast<int>(event)];
}

int64_t LayoutFeedback::Dispatches(LayoutEvent event) const {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  return dispatches_[static_cast<int>(event)];
}

int64_t LayoutFeedback::TotalCount() const {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  int64_t total = 0;
  for (int64_t c : counts_) {
    total += c;
  }
  return total;
}

void LayoutFeedback::Reset() {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  counts_.fill(0);
  bytes_.fill(0);
  dispatches_.fill(0);
}

void LayoutFeedback::DumpSummaryJson(std::ostream &os) const {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  os << '{';
  for (int i = 0; i < static_cast<int>(LayoutEvent::kNumEvents); ++i) {
    os << (i ? "," : "") << '"' << LayoutEventName(static_cast<LayoutEvent>(i))
       << "\":{\"count\":" << counts_[i] << ",\"bytes\":" << bytes_[i]
       << ",\"dispatches\":" << dispatches_[i] << '}';
  }
  os << '}';
}

namespace {

struct LayoutFeedbackReporter {
  bool enabled = false;

  LayoutFeedbackReporter() {
    // Construct the singleton first so it outlives this reporter at exit.
    (void)LayoutFeedback::Instance();
    const char *value = std::getenv("INFINITRAIN_LAYOUT_FEEDBACK");
    enabled = value != nullptr && std::string_view(value) == "1";
    if (enabled) {
      std::cerr << "[LayoutFeedbackStatus] enabled=1\n";
    }
  }

  ~LayoutFeedbackReporter() {
    if (enabled) {
      const auto &fb = LayoutFeedback::Instance();
      std::cerr << "[LayoutFeedbackSummary] total=" << fb.TotalCount() << " ";
      fb.DumpSummaryJson(std::cerr);
      std::cerr << '\n';
    }
  }
};

LayoutFeedbackReporter g_layout_feedback_reporter;

}  // namespace

void LayoutFeedback::SetStreaming(bool enabled) {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  streaming_ = enabled;
}

bool LayoutFeedback::streaming() const {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  return streaming_;
}

}  // namespace infini_train
