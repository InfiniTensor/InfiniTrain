#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {

// Passed by value: building an index does not allocate or copy device buffers.
// Merge adjacent physical runs on the host before paying for GPU division.
struct StridedIndex {
  static constexpr int kMaxRank = 32;
  int rank = 0;
  int64_t extent[kMaxRank] = {};
  int64_t stride[kMaxRank] = {};
};

inline StridedIndex MakeIndex(const Tensor *tensor) {
  StridedIndex result;
  if (!tensor || tensor->IsContiguous()) {
    return result;
  }
  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  for (size_t i = dims.size(); i-- > 0;) {
    if (dims[i] <= 1) {
      continue;
    }
    const int last = result.rank - 1;
    if (last >= 0 && result.extent[last] * result.stride[last] == strides[i]) {
      result.extent[last] *= dims[i];
    } else {
      if (result.rank == StridedIndex::kMaxRank) {
        throw std::invalid_argument(
            "CUDA strided indexing supports at most 32 physical runs");
      }
      result.extent[result.rank] = dims[i];
      result.stride[result.rank++] = strides[i];
    }
  }
  return result;
}

__device__ __forceinline__ size_t PhysicalIndex(size_t index,
                                                const StridedIndex &meta) {
  if (!meta.rank) {
    return index;
  }
  size_t offset = 0;
  for (int i = 0; i < meta.rank - 1; ++i) {
    offset += index % meta.extent[i] * meta.stride[i];
    index /= meta.extent[i];
  }
  return offset + index * meta.stride[meta.rank - 1];
}
}  // namespace infini_train::kernels::cuda
