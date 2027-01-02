#include "infini_train/include/feedback.h"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <utility>

#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::feedback {
namespace {

constexpr const char *kFeedbackEnvName = "INFINI_TRAIN_FEEDBACK";

bool ParseEnvFlag(const char *value) {
  if (value == nullptr) {
    return false;
  }
  const std::string text(value);
  return !(text.empty() || text == "0" || text == "false" || text == "off" ||
           text == "OFF" || text == "False");
}

}  // namespace

const char *StrideSupportName(StrideSupport support) {
  switch (support) {
    case StrideSupport::kNative:
      return "native";
    case StrideSupport::kFallbackMaterialize:
      return "fallback";
    case StrideSupport::kViolation:
      return "violation";
  }
  return "unknown";
}

bool FeedbackEnabledFromEnv() {
  return ParseEnvFlag(std::getenv(kFeedbackEnvName));
}

StrideFeedback::StrideFeedback() : enabled_(FeedbackEnabledFromEnv()) {
  if (enabled_.load(std::memory_order_relaxed)) {
    // 退出时自动打印，便于 runner / profile 流程收集结论
    std::atexit([]() { StrideFeedback::DumpReportIfEnabled(); });
  }
}

StrideFeedback &StrideFeedback::Instance() {
  // 故意不析构：进程退出时 atexit 钩子仍需要读取统计，若交给静态析构
  // 处理会出现“先析构后使用”的未定义行为（实测会抛 std::bad_alloc）。
  static StrideFeedback *instance = new StrideFeedback();
  return *instance;
}

bool StrideFeedback::enabled() const {
  return enabled_.load(std::memory_order_relaxed);
}

void StrideFeedback::SetEnabled(bool enabled) {
  enabled_.store(enabled, std::memory_order_relaxed);
}

void StrideFeedback::Record(const std::string &op, StrideSupport support,
                            const std::string &reason,
                            const std::string &layout) {
  if (!enabled()) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  auto &record = records_[op];
  record.op = op;
  ++record.calls;
  switch (support) {
    case StrideSupport::kNative:
      ++record.native;
      break;
    case StrideSupport::kFallbackMaterialize:
      ++record.fallback;
      break;
    case StrideSupport::kViolation:
      ++record.violation;
      break;
  }
  if (!reason.empty()) {
    record.last_reason = reason;
  }
  if (!layout.empty()) {
    record.last_layout = layout;
  }
}

void StrideFeedback::RecordCopy(const char *op, const Tensor &source,
                                const char *reason) {
  if (!enabled()) {
    return;
  }
  auto layout = DescribeLayout(source);
  std::lock_guard<std::mutex> lock(mutex_);
  auto &record = records_[op];
  record.op = op;
  ++record.copies;
  record.copy_bytes += source.SizeInBytes();
  record.last_reason = reason;
  record.last_layout = std::move(layout);
}

void StrideFeedback::RecordDecision(const char *op, const char *reason) {
  if (!enabled()) {
    return;
  }
  const auto key = std::string(op) + ": " + reason;
  std::lock_guard<std::mutex> lock(mutex_);
  ++decisions_[key];
}

std::map<std::string, uint64_t> StrideFeedback::Decisions() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return decisions_;
}

std::vector<OpStrideRecord> StrideFeedback::Snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<OpStrideRecord> snapshot;
  snapshot.reserve(records_.size());
  for (const auto &[op, record] : records_) {
    snapshot.push_back(record);
  }
  return snapshot;
}

std::string StrideFeedback::Report() const {
  const auto snapshot = Snapshot();
  const auto decisions = Decisions();
  std::ostringstream os;
  if (snapshot.empty() && decisions.empty()) {
    os << "[StrideFeedback] no record. Enable with INFINI_TRAIN_FEEDBACK=1 or "
          "SetEnabled(true).\n";
    return os.str();
  }

  uint64_t total_calls = 0;
  uint64_t total_fallback = 0;
  uint64_t total_violation = 0;
  uint64_t total_copies = 0;
  uint64_t total_bytes = 0;
  for (const auto &record : snapshot) {
    total_calls += record.calls;
    total_fallback += record.fallback;
    total_violation += record.violation;
    total_copies += record.copies;
    total_bytes += record.copy_bytes;
  }

  os << "[StrideFeedback] ops=" << snapshot.size() << " calls=" << total_calls
     << " native=" << (total_calls - total_fallback - total_violation)
     << " fallback=" << total_fallback << " violation=" << total_violation
     << " copies=" << total_copies << " copy_bytes=" << total_bytes << "\n";
  for (const auto &record : snapshot) {
    os << "  - " << record.op << ": calls=" << record.calls
       << " native=" << record.native << " fallback=" << record.fallback
       << " violation=" << record.violation << " copies=" << record.copies
       << " copy_bytes=" << record.copy_bytes;
    if (!record.last_reason.empty()) {
      os << " | reason: " << record.last_reason;
    }
    if (!record.last_layout.empty()) {
      os << " | layout: " << record.last_layout;
    }
    os << "\n";
  }
  for (const auto &[key, count] : decisions) {
    os << "[StrideDecision] " << key << " count=" << count << "\n";
  }
  return os.str();
}

void StrideFeedback::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  records_.clear();
  decisions_.clear();
}

void StrideFeedback::DumpReportIfEnabled() {
  auto &instance = Instance();
  if (!instance.enabled()) {
    return;
  }
  // 退出阶段 glog 可能已经销毁，直接用 stderr 输出，保证报告不丢。
  const std::string report = instance.Report();
  std::fputs(report.c_str(), stderr);
  std::fflush(stderr);
}

std::string DescribeLayout(const Tensor &tensor) {
  auto join = [](const std::vector<int64_t> &values) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < values.size(); ++i) {
      if (i > 0) {
        os << ",";
      }
      os << values[i];
    }
    os << "]";
    return os.str();
  };
  std::ostringstream os;
  os << "dims=" << join(tensor.Dims()) << " strides=" << join(tensor.Strides())
     << " offset=" << tensor.StorageOffset()
     << " device=" << tensor.GetDevice().ToString()
     << " contiguous=" << static_cast<int>(tensor.IsContiguous());
  return os.str();
}

}  // namespace infini_train::feedback
