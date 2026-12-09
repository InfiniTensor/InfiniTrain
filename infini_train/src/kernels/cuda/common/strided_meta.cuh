#pragma once

#include <cstdint>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"

namespace infini_train::kernels::cuda::common_strided {

constexpr int kMaxStridedDims = 8;

struct CudaStridedMeta {
  int ndim;
  int64_t in_strides[kMaxStridedDims];
  int64_t out_strides[kMaxStridedDims];
};

inline CudaStridedMeta MakeCudaStridedMeta(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &in_strides) {
  CudaStridedMeta m{};
  const int ndim = static_cast<int>(dims.size());
  CHECK_LE(ndim, kMaxStridedDims)
      << "Strided tensor ndim exceeds " << kMaxStridedDims;
  m.ndim = ndim;
  const auto out_str = ComputeStrides(dims);
  for (int i = 0; i < ndim; ++i) {
    m.in_strides[i] = in_strides[i];
    m.out_strides[i] = out_str[i];
  }
  return m;
}

__device__ __forceinline__ int64_t CalcStridedIndex(int64_t linear_idx,
                                                    const CudaStridedMeta &m) {
  int64_t rem = linear_idx;
  int64_t off = 0;
  for (int d = 0; d < m.ndim; ++d) {
    const int64_t coord = rem / m.out_strides[d];
    rem %= m.out_strides[d];
    off += coord * m.in_strides[d];
  }
  return off;
}

}  // namespace infini_train::kernels::cuda::common_strided
