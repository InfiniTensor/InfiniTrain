#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {
inline std::shared_ptr<Tensor> LeadingSlice(
    const std::shared_ptr<Tensor> &tensor, int64_t index) {
  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  return tensor->AsStrided({dims.begin() + 1, dims.end()},
                           {strides.begin() + 1, strides.end()},
                           tensor->StorageOffset() + index * strides.front());
}

struct StrideLayout {
  int rank;
  int64_t sizes[8];
  int64_t strides[8];

  template <typename Index>
  __device__ size_t PhysicalOffset(Index index) const {
    size_t offset = 0;
    for (int axis = rank - 1; axis > 0; --axis) {
      const Index size = static_cast<Index>(sizes[axis]);
      offset += index % size * strides[axis];
      index /= size;
    }
    return offset + index * strides[0];
  }

  bool small;
  __device__ size_t Offset(size_t index) const {
    if (!rank) return index;
    return small ? PhysicalOffset(static_cast<uint32_t>(index))
                 : PhysicalOffset(index);
  }
};

inline StrideLayout LayoutOf(const std::shared_ptr<Tensor> &tensor) {
  StrideLayout layout{};
  if (!tensor || tensor->IsContiguous()) return layout;
  const auto &dims = tensor->Dims();
  CHECK_LE(dims.size(), 8);
  layout.small = tensor->NumElements() <= INT32_MAX;
  const auto &strides = tensor->Strides();
  for (size_t axis = 0; axis < dims.size(); ++axis) {
    if (dims[axis] == 1) continue;
    const int previous = layout.rank - 1;
    if (previous >= 0 && dims[axis] &&
        layout.strides[previous] / dims[axis] == strides[axis] &&
        layout.strides[previous] % dims[axis] == 0) {
      layout.sizes[previous] *= dims[axis];
      layout.strides[previous] = strides[axis];
    } else {
      layout.sizes[layout.rank] = dims[axis];
      layout.strides[layout.rank++] = strides[axis];
    }
  }
  return layout;
}

}  // namespace infini_train::kernels::cuda
