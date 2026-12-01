#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {
struct StrideLayout {
  int rank;
  int64_t sizes[8];
  int64_t strides[8];

  __device__ size_t Offset(size_t index) const {
    if (!rank) return index;
    size_t offset = 0;
    for (int axis = rank - 1; axis >= 0; --axis) {
      offset += index % sizes[axis] * strides[axis];
      index /= sizes[axis];
    }
    return offset;
  }
};

inline StrideLayout LayoutOf(const std::shared_ptr<Tensor> &tensor) {
  StrideLayout layout{};
  if (!tensor || tensor->IsContiguous()) return layout;
  const auto &dims = tensor->Dims();
  CHECK_LE(dims.size(), 8);
  layout.rank = static_cast<int>(dims.size());
  std::copy(dims.begin(), dims.end(), layout.sizes);
  const auto &strides = tensor->Strides();
  std::copy(strides.begin(), strides.end(), layout.strides);
  return layout;
}

}  // namespace infini_train::kernels::cuda
