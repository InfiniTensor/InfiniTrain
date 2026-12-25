#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"

namespace infini_train::kernels::cuda::common_strided {

constexpr int kMaxStridedDims = 8;

struct FastDivU32 {
  uint32_t d;
  uint32_t mul;
  uint8_t shift;
  uint8_t mode;  // 0: pow2 shift, 1: umulhi >> shift, 2: Hacker's Delight add
};

inline FastDivU32 MakeFastDivU32(uint32_t d) {
  FastDivU32 fd{d, 0u, 0u, 0u};
  if ((d & (d - 1u)) == 0u) {
    fd.mode = 0u;
    fd.shift = static_cast<uint8_t>(__builtin_ctz(d));
    return fd;
  }
  // Hacker's Delight Ch 10 magicu2: exact for all uint32_t n and d >= 2.
  uint32_t p = 31u;
  uint32_t nc = 0xFFFFFFFFu - (0xFFFFFFFFu % d);
  uint32_t q1 = 0x80000000u / nc;
  uint32_t r1 = 0x80000000u - q1 * nc;
  uint32_t q2 = 0x7FFFFFFFu / d;
  uint32_t r2 = 0x7FFFFFFFu - q2 * d;
  bool add = false;
  uint32_t delta = 0u;
  do {
    ++p;
    if (r1 >= nc - r1) {
      q1 = 2u * q1 + 1u;
      r1 = 2u * r1 - nc;
    } else {
      q1 = 2u * q1;
      r1 = 2u * r1;
    }
    if (r2 + 1u >= d - r2) {
      if (q2 >= 0x7FFFFFFFu) {
        add = true;
      }
      q2 = 2u * q2 + 1u;
      r2 = 2u * r2 + 1u - d;
    } else {
      if (q2 >= 0x80000000u) {
        add = true;
      }
      q2 = 2u * q2;
      r2 = 2u * r2 + 1u;
    }
    delta = d - 1u - r2;
  } while (p < 64u && (q1 < delta || (q1 == delta && r1 == 0u)));
  fd.mul = q2 + 1u;
  fd.shift = static_cast<uint8_t>(p - 32u);
  fd.mode = add ? 2u : 1u;
  return fd;
}

__device__ __forceinline__ uint32_t FastDivmodU32(uint32_t n,
                                                  const FastDivU32 &fd) {
  if (fd.mode == 0u) {
    return n >> fd.shift;
  }
  const uint32_t t = __umulhi(n, fd.mul);
  if (fd.mode == 1u) {
    return t >> fd.shift;
  }
  const uint32_t q = ((n - t) >> 1) + t;
  return q >> (fd.shift - 1u);
}

struct CudaStridedMeta {
  int ndim;
  int use_fast_div;
  int64_t in_strides[kMaxStridedDims];
  int64_t out_strides[kMaxStridedDims];
  FastDivU32 out_div[kMaxStridedDims];
};

inline CudaStridedMeta MakeCudaStridedMeta(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &in_strides) {
  CudaStridedMeta m{};
  const int ndim = static_cast<int>(dims.size());
  CHECK_LE(ndim, kMaxStridedDims)
      << "Strided tensor ndim exceeds " << kMaxStridedDims;
  m.ndim = ndim;
  const auto out_str = ComputeStrides(dims);
  bool fast_ok = ndim > 0;
  for (int i = 0; i < ndim; ++i) {
    m.in_strides[i] = in_strides[i];
    m.out_strides[i] = out_str[i];
    if (out_str[i] < 1 || out_str[i] > std::numeric_limits<uint32_t>::max()) {
      fast_ok = false;
    }
  }
  if (fast_ok && dims[0] > 0) {
    const uint64_t max_u32 = std::numeric_limits<uint32_t>::max();
    if (static_cast<uint64_t>(dims[0]) >
        max_u32 / static_cast<uint64_t>(out_str[0])) {
      fast_ok = false;
    }
  }
  m.use_fast_div = fast_ok ? 1 : 0;
  if (fast_ok) {
    for (int i = 0; i < ndim; ++i) {
      m.out_div[i] = MakeFastDivU32(static_cast<uint32_t>(out_str[i]));
    }
  }
  return m;
}

__device__ __forceinline__ int64_t CalcStridedIndex(int64_t linear_idx,
                                                    const CudaStridedMeta &m) {
  if (m.use_fast_div && linear_idx >= 0 &&
      static_cast<uint64_t>(linear_idx) <= 0xFFFFFFFFULL) {
    uint32_t rem = static_cast<uint32_t>(linear_idx);
    int64_t off = 0;
    const int last = m.ndim - 1;
    for (int d = 0; d < last; ++d) {
      const FastDivU32 &fd = m.out_div[d];
      const uint32_t coord = FastDivmodU32(rem, fd);
      rem -= coord * fd.d;
      off += static_cast<int64_t>(coord) * m.in_strides[d];
    }
    off += static_cast<int64_t>(rem) * m.in_strides[last];
    return off;
  }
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
