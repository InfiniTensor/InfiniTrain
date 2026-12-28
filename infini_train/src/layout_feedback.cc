#include "infini_train/include/layout_feedback.h"

#include <cstdlib>
#include <iostream>
#include <mutex>
#include <ostream>
#include <sstream>
#include <string_view>

#include <locale>

namespace infini_train {
namespace {

std::mutex &FeedbackMutex() {
  static std::mutex mutex;
  return mutex;
}

// JSON uses plain decimal integers even when the caller sets a locale
// or changes the base of std::cerr. Emit each completed record in one write.
std::ostringstream JsonLine() {
  std::ostringstream line;
  line.imbue(std::locale::classic());
  return line;
}

void WriteIntArray(std::ostream &os, const std::vector<int64_t> &values) {
  os << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    os << (i ? "," : "") << values[i];
  }
  os << ']';
}

void WriteJsonText(std::ostream &os, std::string_view text) {
  constexpr char kHex[] = "0123456789abcdef";
  os << '"';
  for (unsigned char ch : text) {
    if (ch == '"' || ch == '\\') {
      os << '\\' << ch;
    } else if (ch < 0x20) {
      os << "\\u00" << kHex[ch >> 4] << kHex[ch & 15];
    } else {
      os << ch;
    }
  }
  os << '"';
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
  auto line = JsonLine();
  line << "[LayoutFeedback] {\"event\":\"" << LayoutEventName(record.event)
       << "\",\"kernel\":";
  WriteJsonText(line, record.kernel);
  line << ",\"arg\":" << record.arg_index << ",\"sizes\":";
  WriteIntArray(line, record.sizes);
  line << ",\"strides\":";
  WriteIntArray(line, record.strides);
  line << ",\"offset\":" << record.storage_offset
       << ",\"bytes\":" << record.bytes
       << ",\"dispatches\":" << record.dispatches << "}\n";
  std::cerr << line.str();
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
  auto line = JsonLine();
  line << '{';
  for (int i = 0; i < static_cast<int>(LayoutEvent::kNumEvents); ++i) {
    line << (i ? "," : "") << '"'
         << LayoutEventName(static_cast<LayoutEvent>(i))
         << "\":{\"count\":" << counts_[i] << ",\"bytes\":" << bytes_[i]
         << ",\"dispatches\":" << dispatches_[i] << '}';
  }
  line << '}';
  os << line.str();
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

void LayoutFeedback::TraceDecision(const LayoutDecisionRecord &r) {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  if (!LayoutDecisionStreaming()) {
    return;
  }
  auto line = JsonLine();
  line << "[LayoutDecision] {\"kernel\":";
  WriteJsonText(line, r.kernel);
  line << ",\"arg\":" << r.arg_index << ",\"sizes\":";
  WriteIntArray(line, r.sizes);
  line << ",\"strides\":";
  WriteIntArray(line, r.strides);
  line << ",\"offset\":" << r.storage_offset
       << ",\"device_type\":" << r.device_type << ",\"dtype\":" << r.dtype
       << ",\"writable\":" << (r.writable ? "true" : "false")
       << ",\"direct\":" << (r.direct ? "true" : "false") << ",\"reason\":";
  WriteJsonText(line, r.reason);
  line << "}\n";
  std::cerr << line.str();
}

void LayoutFeedback::SetStreaming(bool enabled) {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  streaming_ = enabled;
}

bool LayoutFeedback::streaming() const {
  std::lock_guard<std::mutex> lock(FeedbackMutex());
  return streaming_;
}

}  // namespace infini_train
