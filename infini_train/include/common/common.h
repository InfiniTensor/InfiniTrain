#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"

/**
 * General Utility Macros
 */
#define EXPAND(X) X
// This macro lets you pass an arbitrary expression that may contain internal
// commas to another macro without having the commas causing the expression
// to be interpreted as being multiple arguments
// Basically an alternative for __VA_OPTS__ before C++20
// ref: https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/Dispatch_v2.h
#define WRAP(...) __VA_ARGS__
#define CAT(a, b) CAT_(a, b)
#define CAT_(a, b) a##b

#define CEIL_DIV(x, y) (((x) + (y)-1) / (y))
#define LOG_LOC(LEVEL, MSG) \
  LOG(LEVEL) << MSG << " at " << __FILE__ << ":" << __LINE__

inline std::vector<int64_t> ComputeStrides(const std::vector<int64_t> &dims) {
  std::vector<int64_t> strides(dims.size(), 1);
  for (int i = dims.size() - 2; i >= 0; --i) {
    const auto extent = std::max<int64_t>(1, dims[i + 1]);
    CHECK_LE(strides[i + 1], std::numeric_limits<int64_t>::max() / extent);
    strides[i] = strides[i + 1] * extent;
  }
  return strides;
}

inline size_t StridedOffset(size_t index, const std::vector<int64_t> &dims,
                            const std::vector<int64_t> &strides) {
  size_t offset = 0;
  for (size_t i = dims.size(); i-- > 0;) {
    offset += (index % dims[i]) * strides[i];
    index /= dims[i];
  }
  return offset;
}
