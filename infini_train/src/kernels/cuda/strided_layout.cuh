#pragma once

#include <cstdint>
#include <limits>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::kernels::cuda {

// Tensor pointers include StorageOffset. Consecutive dimensions are
// coalesced on the host. A dense layout needs no coordinate arithmetic.
struct StridedLayout {
  int64_t sizes[layout::kMaxFastStridedCopyRank]{};
  int64_t strides[layout::kMaxFastStridedCopyRank]{};
  int rank = 0;
  bool small_indices = false;

  // A small logical view may span a large backing allocation. Only
  // coordinates use the compact type. Physical offsets stay 64-bit.
  template <typename Index>
  __device__ int64_t OffsetImpl(Index index) const {
    int64_t offset = 0;
    for (int i = rank - 1; i > 0; --i) {
      const auto size = static_cast<Index>(sizes[i]);
      offset += (index % size) * strides[i];
      index /= size;
    }
    return offset + index * strides[0];
  }

  __device__ int64_t Offset(int64_t index) const {
    if (!rank) {
      return index;
    }
    return small_indices ? OffsetImpl(static_cast<uint32_t>(index))
                         : OffsetImpl(index);
  }
};

inline StridedLayout DescribeLayout(const std::shared_ptr<Tensor> &input) {
  StridedLayout source{};
  if (input && !input->IsContiguous()) {
    const auto compact =
        layout::CoalesceDims(input->Dims(), {input->Strides()});
    CHECK_LE(compact.sizes.size(), layout::kMaxFastStridedCopyRank);
    source.rank = static_cast<int>(compact.sizes.size());
    source.small_indices =
        input->NumElements() <= std::numeric_limits<uint32_t>::max();
    for (int i = 0; i < source.rank; ++i) {
      source.sizes[i] = compact.sizes[i];
      source.strides[i] = compact.strides[0][i];
    }
  }

  return source;
}

}  // namespace infini_train::kernels::cuda
