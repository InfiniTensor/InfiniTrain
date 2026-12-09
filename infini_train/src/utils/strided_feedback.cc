#include "infini_train/include/utils/strided_feedback.h"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <utility>

namespace infini_train {
namespace utils {

namespace {
std::string ShapeSnapshot(const std::vector<int64_t> &dims,
                          const std::vector<int64_t> &strides) {
  std::ostringstream os;
  os << "dims=[";
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i) os << ",";
    os << dims[i];
  }
  os << "] strides=[";
  for (size_t i = 0; i < strides.size(); ++i) {
    if (i) os << ",";
    os << strides[i];
  }
  os << "]";
  return os.str();
}
}  // namespace

StridedFeedback &StridedFeedback::Instance() {
  static StridedFeedback instance;
  return instance;
}

StridedFeedback::StridedFeedback() { LoadEnv(); }

StridedFeedback::~StridedFeedback() {
  if (log_enabled_) {
    DumpSummary();
  }
}

void StridedFeedback::LoadEnv() {
  const char *fb = std::getenv("INFINI_TRAIN_FORCE_CONTIGUOUS_FALLBACK");
  force_fallback_ = (fb != nullptr && std::string(fb) == "1");
  const char *log = std::getenv("INFINI_TRAIN_STRIDED_FEEDBACK_LOG");
  log_enabled_ = (log != nullptr &&
                  (std::string(log) == "1" || std::string(log) == "summary"));
}

bool StridedFeedback::ShouldForceFallback() const { return force_fallback_; }

bool StridedFeedback::LogEnabled() const { return log_enabled_; }

void StridedFeedback::RecordHit(const std::string &op,
                                const std::vector<int64_t> &dims,
                                const std::vector<int64_t> &strides) {
  auto &counter = counters_[op];
  counter.hits.fetch_add(1, std::memory_order_relaxed);
  if (log_enabled_) {
    std::lock_guard<std::mutex> lock(mu_);
    last_shape_snapshot_[op] = ShapeSnapshot(dims, strides);
  }
}

void StridedFeedback::RecordFallback(const std::string &op,
                                     const std::string &reason,
                                     const std::vector<int64_t> &dims,
                                     const std::vector<int64_t> &strides) {
  auto &counter = counters_[op];
  counter.fallbacks.fetch_add(1, std::memory_order_relaxed);
  if (log_enabled_) {
    std::lock_guard<std::mutex> lock(mu_);
    last_reason_[op] = reason;
    last_shape_snapshot_[op] = ShapeSnapshot(dims, strides);
  }
}

void StridedFeedback::DumpSummary() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::cout << "========== InfiniTrain StridedFeedback Summary ==========\n";
  if (force_fallback_) {
    std::cout << "FORCE_CONTIGUOUS_FALLBACK: ON\n";
  }
  if (counters_.empty()) {
    std::cout << "  (no strided fast-path events recorded)\n";
  }
  int64_t total_hits = 0;
  int64_t total_fb = 0;
  for (const auto &kv : counters_) {
    const int64_t h = kv.second.hits.load(std::memory_order_relaxed);
    const int64_t f = kv.second.fallbacks.load(std::memory_order_relaxed);
    total_hits += h;
    total_fb += f;
    std::cout << "  [" << kv.first << "] zero_copy_hits=" << h
              << " contiguous_fallbacks=" << f;
    auto r = last_reason_.find(kv.first);
    if (r != last_reason_.end() && !r->second.empty()) {
      std::cout << " last_reason=" << r->second;
    }
    auto s = last_shape_snapshot_.find(kv.first);
    if (s != last_shape_snapshot_.end() && !s->second.empty()) {
      std::cout << " " << s->second;
    }
    std::cout << "\n";
  }
  std::cout << "  TOTAL hits=" << total_hits << " fallbacks=" << total_fb
            << "\n";
  std::cout << "=========================================================\n";
}

void StridedFeedback::ResetForTest() {
  std::lock_guard<std::mutex> lock(mu_);
  counters_.clear();
  last_reason_.clear();
  last_shape_snapshot_.clear();
  LoadEnv();
}

const std::unordered_map<std::string, StridedFeedback::Counter> &
StridedFeedback::Counters() const {
  return counters_;
}

int64_t StridedFeedback::TotalHits() const {
  int64_t total = 0;
  for (const auto &kv : counters_) {
    total += kv.second.hits.load(std::memory_order_relaxed);
  }
  return total;
}

int64_t StridedFeedback::TotalFallbacks() const {
  int64_t total = 0;
  for (const auto &kv : counters_) {
    total += kv.second.fallbacks.load(std::memory_order_relaxed);
  }
  return total;
}

}  // namespace utils
}  // namespace infini_train
