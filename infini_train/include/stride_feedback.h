#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/common/common.h"
#include "infini_train/include/device.h"

namespace infini_train {
class Tensor;
class StrideFeedback {
 public:
  using Key = std::pair<Device::DeviceType, std::string>;
  static StrideFeedback &Instance();
  void RegisterStrideAware(const Key &key);
  static bool ForceContiguous();
  bool IsStrideAware(const Key &key) const;
  void RegisterWrites(const Key &key, std::set<size_t> indices);
  bool MayWrite(const Key &key, size_t index) const;
  void RecordFallback(const std::string &name, const std::string &reason,
                      const std::vector<int64_t> &dims,
                      const std::vector<int64_t> &strides);
  std::string Summary() const;
  void Reset();
  void RecordCopy(const Tensor &input) {
    ++copies_;
    if (trace_copies_) TraceCopy(input);
  }
  size_t Copies() const { return copies_.load(); }

 private:
  StrideFeedback();
  void TraceCopy(const Tensor &input);
  const bool trace_copies_;
  mutable std::mutex mutex_;
  std::atomic<size_t> copies_{0};
  std::set<Key> aware_;
  std::map<Key, std::set<size_t>> writes_;
  std::map<std::string, std::pair<size_t, std::string>> stats_;
};
}  // namespace infini_train

#define REGISTER_STRIDE_AWARE(device, name)                          \
  [[maybe_unused]] static const bool CAT(stride_aware_, name) = [] { \
    infini_train::StrideFeedback::Instance().RegisterStrideAware(    \
        {device, #name});                                            \
    return true;                                                     \
  }();
