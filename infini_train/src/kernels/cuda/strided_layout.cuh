#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cuda {
// Pass by value. Pointers already include the storage offset. A zero rank
// represents a linear mapping, including the scalar case.
struct StridedLayout {
  size_t rank;
  size_t dims[kMaxCudaLayoutRank];
  size_t strides[kMaxCudaLayoutRank];
};

inline StridedLayout MakeLayout(const std::vector<int64_t> &dims,
                                const std::vector<int64_t> &strides) {
  StridedLayout layout{};
  layout.rank = dims.size();
  if (layout.rank > kMaxCudaLayoutRank)
    throw std::invalid_argument("CUDA layout rank exceeds limit");
  for (size_t d = 0; d < layout.rank; ++d) {
    layout.dims[d] = dims[d];
    layout.strides[d] = strides[d];
  }
  return layout;
}

__device__ inline size_t RelativeOffset(const StridedLayout &layout,
                                        size_t index) {
  if (!layout.rank) return index;
  size_t relative = 0;
  for (size_t d = layout.rank; d-- > 0;) {
    relative += (index % layout.dims[d]) * layout.strides[d];
    index /= layout.dims[d];
  }
  return relative;
}
}  // namespace infini_train::kernels::cuda
