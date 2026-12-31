#pragma once

#include <cstddef>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/strided_layout.h"

namespace infini_train::kernels::cuda {

struct DenseIndex {
  __device__ size_t Offset(size_t index) const { return index; }
};

struct StridedIndex : StridedLayout {
  __device__ size_t Offset(size_t index) const {
    if (rank == 0) {
      return index;
    }
    size_t offset = 0;
    for (size_t axis = rank; axis-- > 1;) {
      offset += (index % sizes[axis]) * strides[axis];
      index /= sizes[axis];
    }
    return offset + index * strides[0];
  }
};

inline StridedIndex MakeStridedIndex(const Tensor &tensor,
                                     bool coalesce = true) {
  StridedIndex index{};
  if (!tensor.IsContiguous()) {
    CHECK(PackStrides(tensor, index,
                      coalesce || tensor.Dims().size() > kMaxStridedRank));
  }
  return index;
}

}  // namespace infini_train::kernels::cuda
