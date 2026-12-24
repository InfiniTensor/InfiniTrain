#pragma once

#include <cstdint>

namespace infini_train::common {

constexpr int kMaxTensorDims = 8;

struct StrideMeta {
  int ndim = 0;
  int64_t sizes[kMaxTensorDims] = {};
  int64_t strides[kMaxTensorDims] = {};
  int64_t out_strides[kMaxTensorDims] = {};
};

struct StridedCopyMeta {
  int ndim = 0;
  int64_t sizes[kMaxTensorDims] = {};
  int64_t dst_strides[kMaxTensorDims] = {};
  int64_t src_strides[kMaxTensorDims] = {};
  int64_t linear_strides[kMaxTensorDims] = {};
};

}  // namespace infini_train::common
