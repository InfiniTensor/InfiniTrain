#pragma once

#include <cstddef>
#include <cstdint>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {

inline constexpr size_t kMaxStridedRank = 16;

struct StridedIndex {
  size_t rank = 0;
  int64_t sizes[kMaxStridedRank]{};
  int64_t strides[kMaxStridedRank]{};

  __device__ size_t Offset(size_t index) const {
    if (rank == 0) {
      return index;
    }
    size_t offset = 0;
    for (size_t axis = rank; axis-- > 0;) {
      offset += (index % sizes[axis]) * strides[axis];
      index /= sizes[axis];
    }
    return offset;
  }
};

inline StridedIndex MakeStridedIndex(const Tensor &tensor) {
  StridedIndex index{};
  if (!tensor.IsContiguous()) {
    index.rank = tensor.Dims().size();
    CHECK_LE(index.rank, kMaxStridedRank);
    for (size_t axis = 0; axis < index.rank; ++axis) {
      index.sizes[axis] = tensor.Dims()[axis];
      index.strides[axis] = tensor.Strides()[axis];
    }
  }
  return index;
}

}  // namespace infini_train::kernels::cuda
