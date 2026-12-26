#pragma once
#include <cstdint>

namespace infini_train::layout {
// Passed by value to accelerator kernels; more dimensions use the generic
// iterator.
constexpr int kDeviceLayoutRank = 12;
struct IndexMap {
  int rank = 0;
  int64_t size[kDeviceLayoutRank]{};
  int64_t left[kDeviceLayoutRank]{};
  int64_t right[kDeviceLayoutRank]{};
  int64_t count = 0;
};
enum class Pointwise { kAdd, kSub, kMul, kDiv, kNeg };
}  // namespace infini_train::layout
