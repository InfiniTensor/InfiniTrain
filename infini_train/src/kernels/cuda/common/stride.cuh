#pragma once
#include <cstdint>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {
// Kernel parameter memory, no device allocation or H2D metadata copy.
struct StrideIndex {
  int rank = 0;
  int64_t sizes[16]{};
  int64_t strides[16]{};
  __device__ size_t Offset(size_t index) const {
    if (!rank) return index;
    size_t result = 0;
    for (int i = rank - 1; i > 0; --i) {
      result += (index % sizes[i]) * strides[i];
      index /= sizes[i];
    }
    return result + index * strides[0];
  }
};
inline StrideIndex IndexOf(const Tensor &x) {
  StrideIndex idx;
  if (x.IsContiguous()) return idx;
  for (size_t i = 0; i < x.Dims().size(); ++i) {
    if (x.Dims()[i] == 1) continue;
    CHECK_LT(idx.rank, 16);
    idx.sizes[idx.rank] = x.Dims()[i];
    idx.strides[idx.rank++] = x.Strides()[i];
  }
  return idx;
}
}  // namespace infini_train::kernels::cuda
