#include "infini_train/include/utils/stride_feedback.h"

#include <compare>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sstream>
#include <tuple>
#include <utility>

#include "infini_train/include/tensor.h"

namespace infini_train::utils {
namespace {

std::mutex g_mutex;

std::string EnvString(const char *name) {
  const char *value = std::getenv(name);
  return value == nullptr ? std::string() : std::string(value);
}

bool EnvFlag(const char *name) {
  const std::string value = EnvString(name);
  return value == "1" || value == "true";
}

}  // namespace

StrideFeedback &StrideFeedback::Instance() {
  static StrideFeedback instance;
  return instance;
}

StrideFeedback::StrideFeedback() {
  enabled_.store(EnvFlag("INFINI_TRAIN_STRIDE_FEEDBACK"));
  active_.store(enabled_.load());
}

bool StrideFeedback::active() const { return active_.load(); }

bool StrideFeedback::enabled() const { return enabled_.load(); }

void StrideFeedback::set_enabled(bool enabled) {
  std::lock_guard<std::mutex> lock(g_mutex);
  enabled_.store(enabled);
  active_.store(enabled || !sinks_.empty());
}

void StrideFeedback::Record(StrideRecord record) {
  if (!active()) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  for (const auto &sink : sinks_) {
    sink(record);
  }
  records_.push_back(std::move(record));
}

void StrideFeedback::RegisterSink(StrideSink sink) {
  std::lock_guard<std::mutex> lock(g_mutex);
  sinks_.push_back(std::move(sink));
  active_.store(true);
}

void StrideFeedback::ClearSinks() {
  std::lock_guard<std::mutex> lock(g_mutex);
  sinks_.clear();
  active_.store(enabled_.load());
}

const std::vector<StrideRecord> &StrideFeedback::records() const {
  return records_;
}

void StrideFeedback::Clear() {
  std::lock_guard<std::mutex> lock(g_mutex);
  records_.clear();
}

std::string StrideFeedback::Summary() const {
  std::lock_guard<std::mutex> lock(g_mutex);
  std::map<std::string, std::pair<int64_t, int64_t>> counts;
  for (const auto &record : records_) {
    auto &entry = counts[record.op_name];
    if (record.handling == StrideHandling::kZeroCopyView) {
      ++entry.first;
    } else {
      ++entry.second;
    }
  }

  std::ostringstream os;
  for (const auto &[op_name, entry] : counts) {
    os << op_name << ": " << entry.first << " zero-copy view, " << entry.second
       << " materialized\n";
  }
  return os.str();
}

std::string StrideFeedback::DetailedSummary() const {
  std::lock_guard<std::mutex> lock(g_mutex);
  struct Key {
    std::string op_name;
    StrideHandling handling;
    std::string reason;
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    bool operator<(const Key &other) const {
      return std::tie(op_name, handling, reason, dims, strides) <
             std::tie(other.op_name, other.handling, other.reason, other.dims,
                      other.strides);
    }
  };
  std::map<Key, int64_t> counts;
  for (const auto &record : records_) {
    ++counts[Key{record.op_name, record.handling, record.reason, record.dims,
                 record.strides}];
  }

  auto format_vector = [](const std::vector<int64_t> &values) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < values.size(); ++i) {
      os << (i == 0 ? "" : ",") << values[i];
    }
    os << "]";
    return os.str();
  };

  std::ostringstream os;
  for (const auto &[key, count] : counts) {
    os << key.op_name << ": " << count << " "
       << (key.handling == StrideHandling::kZeroCopyView ? "zero-copy view"
                                                         : "materialized")
       << " dims=" << format_vector(key.dims)
       << " strides=" << format_vector(key.strides);
    if (!key.reason.empty()) {
      os << " (" << key.reason << ")";
    }
    os << "\n";
  }
  return os.str();
}

bool LegacyStrideMode() {
  static const bool legacy = EnvString("INFINI_TRAIN_STRIDE_MODE") == "legacy";
  return legacy;
}

void RecordZeroCopyView(const std::string &op_name, const Tensor &input) {
  auto &feedback = StrideFeedback::Instance();
  if (!feedback.active()) {
    return;
  }
  feedback.Record(StrideRecord{op_name, StrideHandling::kZeroCopyView,
                               input.Dims(), input.Strides(), ""});
}

void RecordMaterialized(const std::string &op_name, const Tensor &input,
                        const std::string &reason) {
  auto &feedback = StrideFeedback::Instance();
  if (!feedback.active()) {
    return;
  }
  feedback.Record(StrideRecord{op_name, StrideHandling::kMaterialized,
                               input.Dims(), input.Strides(), reason});
}

}  // namespace infini_train::utils
