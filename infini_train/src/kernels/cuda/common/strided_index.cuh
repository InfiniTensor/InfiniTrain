#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

namespace infini_train::kernels::cuda {

// Unsigned 32-bit Barrett/Granlund-Montgomery fast divmod replacing emulated
// 64-bit GPU integer division/modulo (~60 cycles) with one __umulhi + shifts
// (~6 cycles). Exact for all uint32_t dividends and all divisors >= 1.
struct FastDivmod32 {
  uint32_t divisor = 1;
  uint32_t multiplier = 0;
  uint32_t shift = 0;

  void Init(uint32_t d) {
    divisor = d;
    if (d <= 1) {
      multiplier = 0;
      shift = 0;
      return;
    }
    uint32_t l = 0;
    while ((uint64_t{1} << l) < static_cast<uint64_t>(d)) {
      ++l;
    }
    const uint64_t m = ((uint64_t{1} << (32 + l)) + d - 1) / d;
    multiplier = static_cast<uint32_t>(m - (uint64_t{1} << 32));
    shift = l - 1;
  }

  __device__ __forceinline__ uint32_t Divmod(uint32_t n, uint32_t &rem) const {
    if (divisor == 1) {
      rem = 0;
      return n;
    }
    const uint32_t t = __umulhi(n, multiplier);
    const uint32_t q = (t + ((n - t) >> 1)) >> shift;
    rem = n - q * divisor;
    return q;
  }
};

// Passed in kernel parameters so ordinary strided reads need no device
// allocation or upload for shape and stride metadata.
struct StridedIndex {
  static constexpr int kMaxRank = 8;
  int rank = 0;
  bool use_fast_divmod = false;
  int64_t sizes[kMaxRank] = {};
  int64_t strides[kMaxRank] = {};
  FastDivmod32 divmod[kMaxRank] = {};

  __device__ __forceinline__ int64_t Offset(int64_t index) const {
    if (rank == 0) {
      return index;
    }
    if (use_fast_divmod) {
      uint32_t rem = static_cast<uint32_t>(index);
      int64_t offset = 0;
      for (int d = rank - 1; d > 0; --d) {
        uint32_t coord = 0;
        rem = divmod[d].Divmod(rem, coord);
        offset += static_cast<int64_t>(coord) * strides[d];
      }
      offset += static_cast<int64_t>(rem) * strides[0];
      return offset;
    }
    int64_t offset = 0;
    for (int d = rank - 1; d > 0; --d) {
      const auto size = sizes[d];
      offset += (index % size) * strides[d];
      index /= size;
    }
    offset += index * strides[0];
    return offset;
  }
};

// Collapse singleton dimensions and merge adjacent contiguous dimensions to
// minimize integer division/modulo work inside GPU kernels. Returns false only
// when the collapsed rank still exceeds StridedIndex::kMaxRank.
inline bool BuildCoalescedStridedIndex(const Tensor &tensor,
                                       StridedIndex *layout) {
  *layout = StridedIndex{};
  if (tensor.IsContiguous()) {
    return true;
  }

  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  int collapsed = 0;
  int64_t tmp_sizes[StridedIndex::kMaxRank] = {};
  int64_t tmp_strides[StridedIndex::kMaxRank] = {};

  for (size_t i = 0; i < dims.size(); ++i) {
    const int64_t dim_size = dims[i];
    if (dim_size == 1) {
      continue;
    }
    const int64_t dim_stride = strides[i];
    const bool can_merge =
        collapsed > 0 &&
        (dim_stride == 0
             ? tmp_strides[collapsed - 1] == 0
             : (tmp_strides[collapsed - 1] % dim_size == 0 &&
                tmp_strides[collapsed - 1] / dim_size == dim_stride));
    if (can_merge) {
      tmp_sizes[collapsed - 1] *= dim_size;
      tmp_strides[collapsed - 1] = dim_stride;
    } else {
      if (collapsed >= StridedIndex::kMaxRank) {
        return false;
      }
      tmp_sizes[collapsed] = dim_size;
      tmp_strides[collapsed] = dim_stride;
      ++collapsed;
    }
  }

  if (collapsed == 0 || (collapsed == 1 && tmp_strides[0] == 1)) {
    return true;
  }

  layout->rank = collapsed;
  bool fast_ok = tensor.NumElements() <= std::numeric_limits<uint32_t>::max();
  for (int i = 0; i < collapsed; ++i) {
    layout->sizes[i] = tmp_sizes[i];
    layout->strides[i] = tmp_strides[i];
    if (tmp_sizes[i] <= 0 ||
        tmp_sizes[i] > std::numeric_limits<uint32_t>::max()) {
      fast_ok = false;
    } else {
      layout->divmod[i].Init(static_cast<uint32_t>(tmp_sizes[i]));
    }
  }
  layout->use_fast_divmod = fast_ok;
  return true;
}

inline StridedIndex PrepareStridedIndex(std::shared_ptr<Tensor> &input,
                                        const char *op_name = "StridedKernel") {
  StridedIndex layout;
  if (!input || input->IsContiguous()) {
    return layout;
  }
  if (!BuildCoalescedStridedIndex(*input, &layout)) {
    utils::StrideFeedback::Instance().Record(
        op_name, "kernel", Device::DeviceType::kCUDA,
        utils::StrideSupportStatus::kMaterializedFallback,
        "rank_exceeds_inline_limit", input->Dims(), input->Strides(),
        input->StorageOffset());
    input = input->Detach()->Contiguous();
    layout = StridedIndex{};
  }
  return layout;
}
}  // namespace infini_train::kernels::cuda
