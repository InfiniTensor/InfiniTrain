#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "infini_train/include/tensor.h"

namespace infini_train::kernels {

// Binary broadcast kernels store both operands in one fixed-rank descriptor.
inline constexpr int kMaxBroadcastDims = 8;

// Pointwise kernels using a flat logical index can pack each operand
// independently. Merging preserves the mapping for every logical index.
inline constexpr size_t kMaxStridedRank = 16;

struct StridedLayout {
  size_t rank = 0;
  int64_t sizes[kMaxStridedRank]{};
  int64_t strides[kMaxStridedRank]{};
};

inline bool PackStrides(const Tensor &tensor, StridedLayout &out,
                        bool coalesce = true) {
  out.rank = 0;
  const auto &sizes = tensor.Dims();
  const auto &strides = tensor.Strides();
  for (size_t axis = 0; axis < sizes.size(); ++axis) {
    const auto size = sizes[axis];
    const auto stride = strides[axis];
    if (coalesce && size == 1) {
      continue;
    }
    if (coalesce && out.rank && size > 0 &&
        stride <= std::numeric_limits<int64_t>::max() / size &&
        out.strides[out.rank - 1] == size * stride &&
        out.sizes[out.rank - 1] <= std::numeric_limits<int64_t>::max() / size) {
      out.sizes[out.rank - 1] *= size;
      out.strides[out.rank - 1] = stride;
      continue;
    }
    if (out.rank == kMaxStridedRank) {
      return false;
    }
    out.sizes[out.rank] = size;
    out.strides[out.rank++] = stride;
  }
  return true;
}

inline bool FitsStridedIndex(const Tensor &tensor) {
  if (tensor.Dims().size() <= kMaxStridedRank || tensor.IsContiguous()) {
    return true;
  }
  StridedLayout layout;
  return PackStrides(tensor, layout);
}

}  // namespace infini_train::kernels
