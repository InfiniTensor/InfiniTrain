#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/common/common.h"

namespace infini_train {
class StrideFeedback {
 public:
  static StrideFeedback &Instance();
  void RegisterStrideAware(const std::string &name);
  bool IsStrideAware(const std::string &name) const;
  void RecordFallback(const std::string &name, const std::string &reason,
                      const std::vector<int64_t> &dims,
                      const std::vector<int64_t> &strides);
  std::string Summary() const;
  void Reset();

 private:
  mutable std::mutex mutex_;
  std::set<std::string> aware_;
  std::map<std::string, std::pair<size_t, std::string>> stats_;
};
}  // namespace infini_train

#define REGISTER_STRIDE_AWARE(name)                                       \
  [[maybe_unused]] static const bool CAT(stride_aware_, name) = [] {       \
    infini_train::StrideFeedback::Instance().RegisterStrideAware(#name);  \
    return true;                                                          \
  }();
