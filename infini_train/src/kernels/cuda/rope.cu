#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/fast_divmod.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using infini_train::common::cuda::Cast;
using infini_train::common::cuda::DivMod;
using infini_train::common::cuda::FastDivMod;
using infini_train::common::cuda::MakeFastDivMod;

constexpr int64_t kMaxRopeGrid = 65535;

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 16ULL) == 0ULL;
}

template <typename VecT>
inline bool IsAlignedTo(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % alignof(VecT)) == 0ULL;
}

template <typename T>
inline bool IsStrideAligned16(int64_t stride) {
  return stride >= 0 &&
         ((static_cast<uint64_t>(stride) * sizeof(T)) % 16ULL) == 0ULL;
}

template <typename T, int N>
inline bool IsStrideAlignedTo(int64_t stride) {
  return stride >= 0 && ((static_cast<uint64_t>(stride) * sizeof(T)) %
                         alignof(AlignedVec<T, N>)) == 0ULL;
}

template <typename T>
__device__ __forceinline__ void LoadFloat4(const T *ptr, float (&out)[4]) {
  const auto v = *reinterpret_cast<const AlignedVec<T, 4> *>(ptr);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = Cast<float>(v.val[i]);
  }
}

template <typename T>
__device__ __forceinline__ void StoreFloat4(T *ptr, const float (&in)[4]) {
  AlignedVec<T, 4> v;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v.val[i] = Cast<T>(in[i]);
  }
  *reinterpret_cast<AlignedVec<T, 4> *>(ptr) = v;
}

inline dim3 Pick2DBlock(int64_t cols) {
  int tx = 1;
  while (tx < 256 && tx < cols) {
    tx <<= 1;
  }
  if (tx < 4 && cols >= 4) {
    tx = 4;
  }
  return dim3(static_cast<unsigned int>(tx),
              static_cast<unsigned int>(256 / tx));
}

template <typename T>
__device__ __forceinline__ void LoadFloat8(const T *ptr, float (&out)[8]) {
  if constexpr (std::is_same_v<T, float>) {
    const auto v0 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
    const auto v1 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr + 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[i] = v0.val[i];
      out[i + 4] = v1.val[i];
    }
  } else {
    const auto v = *reinterpret_cast<const AlignedVec<T, 8> *>(ptr);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out[i] = Cast<float>(v.val[i]);
    }
  }
}

template <typename T>
__device__ __forceinline__ void StoreFloat8(T *ptr, const float (&in)[8]) {
  if constexpr (std::is_same_v<T, float>) {
    AlignedVec<float, 4> v0;
    AlignedVec<float, 4> v1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v0.val[i] = in[i];
      v1.val[i] = in[i + 4];
    }
    *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v0;
    *reinterpret_cast<AlignedVec<float, 4> *>(ptr + 4) = v1;
  } else {
    AlignedVec<T, 8> v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v.val[i] = Cast<T>(in[i]);
    }
    *reinterpret_cast<AlignedVec<T, 8> *>(ptr) = v;
  }
}

__device__ __forceinline__ void DecodeTH(int64_t th, int64_t h_dim,
                                         bool use_fast_div, FastDivMod h_divmod,
                                         int64_t &t, int64_t &h) {
  if (use_fast_div) {
    uint32_t q = 0;
    uint32_t r = 0;
    DivMod(h_divmod, static_cast<uint32_t>(th), q, r);
    t = static_cast<int64_t>(q);
    h = static_cast<int64_t>(r);
  } else {
    t = th / h_dim;
    h = th - t * h_dim;
  }
}

template <bool kBackward, bool kInterleaved, typename Tx, typename Tfreq,
          typename Tout>
__global__ void RotaryEmbeddingVec8Kernel(
    const Tx *__restrict__ x_ptr, const Tfreq *__restrict__ freqs_ptr,
    Tout *__restrict__ out_ptr, int64_t B, int64_t T, int64_t H, int64_t half_d,
    int64_t sx_b, int64_t sx_t, int64_t sx_h, int64_t so_t, int64_t so_h,
    bool use_fast_div, FastDivMod h_divmod) {
  const int64_t th_total = T * H;
  const int64_t d = half_d * 2;
  const int64_t num_vecs = half_d / 8;

  for (int64_t b = blockIdx.y; b < B; b += gridDim.y) {
    const int64_t x_b_off = b * sx_b;
    const int64_t o_b_off = b * th_total * d;
    for (int64_t th =
             static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
         th < th_total; th += static_cast<int64_t>(gridDim.x) * blockDim.y) {
      int64_t t = 0;
      int64_t h = 0;
      DecodeTH(th, H, use_fast_div, h_divmod, t, h);
      const Tx *x_row = x_ptr + x_b_off + t * sx_t + h * sx_h;
      const Tfreq *f_row = freqs_ptr + t * d;
      Tout *o_row = out_ptr + o_b_off + t * so_t + h * so_h;

      for (int64_t v = threadIdx.x; v < num_vecs; v += blockDim.x) {
        const int64_t p = v * 8;
        float cs0[8];
        float cs1[8];
        LoadFloat8(f_row + p * 2, cs0);
        LoadFloat8(f_row + p * 2 + 8, cs1);

        if constexpr (kInterleaved) {
          float xv0[8];
          float xv1[8];
          LoadFloat8(x_row + p * 2, xv0);
          LoadFloat8(x_row + p * 2 + 8, xv1);
          float ov0[8];
          float ov1[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float l0 = xv0[2 * i];
            const float r0 = xv0[2 * i + 1];
            const float c0 = cs0[2 * i];
            const float s0 = cs0[2 * i + 1];
            const float l1 = xv1[2 * i];
            const float r1 = xv1[2 * i + 1];
            const float c1 = cs1[2 * i];
            const float s1 = cs1[2 * i + 1];
            if constexpr (kBackward) {
              ov0[2 * i] = l0 * c0 + r0 * s0;
              ov0[2 * i + 1] = r0 * c0 - l0 * s0;
              ov1[2 * i] = l1 * c1 + r1 * s1;
              ov1[2 * i + 1] = r1 * c1 - l1 * s1;
            } else {
              ov0[2 * i] = l0 * c0 - r0 * s0;
              ov0[2 * i + 1] = l0 * s0 + r0 * c0;
              ov1[2 * i] = l1 * c1 - r1 * s1;
              ov1[2 * i + 1] = l1 * s1 + r1 * c1;
            }
          }
          StoreFloat8(o_row + p * 2, ov0);
          StoreFloat8(o_row + p * 2 + 8, ov1);
        } else {
          float lv[8];
          float rv[8];
          LoadFloat8(x_row + p, lv);
          LoadFloat8(x_row + half_d + p, rv);
          float ol[8];
          float orv[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float c0 = cs0[2 * i];
            const float s0 = cs0[2 * i + 1];
            const float c1 = cs1[2 * i];
            const float s1 = cs1[2 * i + 1];
            if constexpr (kBackward) {
              ol[i] = lv[i] * c0 + rv[i] * s0;
              orv[i] = rv[i] * c0 - lv[i] * s0;
              ol[i + 4] = lv[i + 4] * c1 + rv[i + 4] * s1;
              orv[i + 4] = rv[i + 4] * c1 - lv[i + 4] * s1;
            } else {
              ol[i] = lv[i] * c0 - rv[i] * s0;
              orv[i] = lv[i] * s0 + rv[i] * c0;
              ol[i + 4] = lv[i + 4] * c1 - rv[i + 4] * s1;
              orv[i + 4] = lv[i + 4] * s1 + rv[i + 4] * c1;
            }
          }
          StoreFloat8(o_row + p, ol);
          StoreFloat8(o_row + half_d + p, orv);
        }
      }
    }
  }
}

template <bool kBackward, bool kInterleaved, typename Tx, typename Tfreq,
          typename Tout>
__global__ void RotaryEmbeddingVec4Kernel(
    const Tx *__restrict__ x_ptr, const Tfreq *__restrict__ freqs_ptr,
    Tout *__restrict__ out_ptr, int64_t B, int64_t T, int64_t H, int64_t half_d,
    int64_t sx_b, int64_t sx_t, int64_t sx_h, int64_t so_t, int64_t so_h,
    bool use_fast_div, FastDivMod h_divmod) {
  const int64_t th_total = T * H;
  const int64_t d = half_d * 2;
  const int64_t num_vecs = kInterleaved ? (half_d / 2) : (half_d / 4);

  for (int64_t b = blockIdx.y; b < B; b += gridDim.y) {
    const int64_t x_b_off = b * sx_b;
    const int64_t o_b_off = b * th_total * d;
    for (int64_t th =
             static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
         th < th_total; th += static_cast<int64_t>(gridDim.x) * blockDim.y) {
      int64_t t = 0;
      int64_t h = 0;
      DecodeTH(th, H, use_fast_div, h_divmod, t, h);
      const Tx *x_row = x_ptr + x_b_off + t * sx_t + h * sx_h;
      const Tfreq *f_row = freqs_ptr + t * d;
      Tout *o_row = out_ptr + o_b_off + t * so_t + h * so_h;

      for (int64_t v = threadIdx.x; v < num_vecs; v += blockDim.x) {
        if constexpr (kInterleaved) {
          const int64_t elem_off = v * 4;
          float cs[4];
          float xv[4];
          LoadFloat4(f_row + elem_off, cs);
          LoadFloat4(x_row + elem_off, xv);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const float l = xv[2 * i];
            const float r = xv[2 * i + 1];
            const float c = cs[2 * i];
            const float s = cs[2 * i + 1];
            if constexpr (kBackward) {
              xv[2 * i] = l * c + r * s;
              xv[2 * i + 1] = r * c - l * s;
            } else {
              xv[2 * i] = l * c - r * s;
              xv[2 * i + 1] = l * s + r * c;
            }
          }
          StoreFloat4(o_row + elem_off, xv);
        } else {
          const int64_t p = v * 4;
          float cs0[4];
          float cs1[4];
          float lv[4];
          float rv[4];
          LoadFloat4(f_row + p * 2, cs0);
          LoadFloat4(f_row + p * 2 + 4, cs1);
          LoadFloat4(x_row + p, lv);
          LoadFloat4(x_row + half_d + p, rv);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const float c0 = cs0[2 * i];
            const float s0 = cs0[2 * i + 1];
            const float c1 = cs1[2 * i];
            const float s1 = cs1[2 * i + 1];
            const float l0 = lv[i];
            const float r0 = rv[i];
            const float l1 = lv[i + 2];
            const float r1 = rv[i + 2];
            if constexpr (kBackward) {
              lv[i] = l0 * c0 + r0 * s0;
              rv[i] = r0 * c0 - l0 * s0;
              lv[i + 2] = l1 * c1 + r1 * s1;
              rv[i + 2] = r1 * c1 - l1 * s1;
            } else {
              lv[i] = l0 * c0 - r0 * s0;
              rv[i] = l0 * s0 + r0 * c0;
              lv[i + 2] = l1 * c1 - r1 * s1;
              rv[i + 2] = l1 * s1 + r1 * c1;
            }
          }
          StoreFloat4(o_row + p, lv);
          StoreFloat4(o_row + half_d + p, rv);
        }
      }
    }
  }
}

// 32x32 (+1 padded) shared-memory tiled RoPE kernel for inputs contiguous along
// the sequence axis T (xs[1] == 1, e.g. transposed K gradient views produced by
// attention Q @ K^T backward). Reads x coalesced along T, transposes in shared
// memory, then reads freqs_cis and writes output coalesced along D.
template <bool kBackward, bool kInterleaved, typename Tx, typename Tfreq,
          typename Tout>
__global__ __launch_bounds__(256) void RotaryEmbeddingTransposedTKernel(
    const Tx *__restrict__ x_ptr, const Tfreq *__restrict__ freqs_ptr,
    Tout *__restrict__ out_ptr, int64_t B, int64_t T, int64_t H, int64_t half_d,
    int64_t sx_b, int64_t sx_h, int64_t sx_d, int64_t so_t, int64_t so_h,
    bool use_fast_div_bh, FastDivMod h_divmod, bool out_vec2) {
  constexpr int kTile = 32;
  constexpr int kBlockRows = 8;
  __shared__ float tile_l[kTile][kTile + 1];
  __shared__ float tile_r[kTile][kTile + 1];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int64_t bh_total = B * H;
  const int64_t d = half_d * 2;
  const int64_t d_step = static_cast<int64_t>(gridDim.x) * kTile;
  const int64_t t_step = static_cast<int64_t>(gridDim.y) * kTile;
  const int64_t bh_step = static_cast<int64_t>(gridDim.z);

  for (int64_t bh = static_cast<int64_t>(blockIdx.z); bh < bh_total;
       bh += bh_step) {
    int64_t b = 0;
    int64_t h = 0;
    DecodeTH(bh, H, use_fast_div_bh, h_divmod, b, h);
    const Tx *x_bh = x_ptr + b * sx_b + h * sx_h;
    Tout *o_bh = out_ptr + b * (T * H * d) + h * so_h;

    for (int64_t t0 = static_cast<int64_t>(blockIdx.y) * kTile; t0 < T;
         t0 += t_step) {
      const int64_t t_load = t0 + tx;
      for (int64_t d0 = static_cast<int64_t>(blockIdx.x) * kTile; d0 < half_d;
           d0 += d_step) {
        const bool full_tile = (t0 + kTile <= T) && (d0 + kTile <= half_d);
        if (full_tile) {
#pragma unroll
          for (int i = 0; i < kTile; i += kBlockRows) {
            const int64_t d_load = d0 + ty + i;
            const int64_t idx_l = kInterleaved ? (2 * d_load) : d_load;
            const int64_t idx_r =
                kInterleaved ? (2 * d_load + 1) : (d_load + half_d);
            tile_l[tx][ty + i] = Cast<float>(x_bh[idx_l * sx_d + t_load]);
            tile_r[tx][ty + i] = Cast<float>(x_bh[idx_r * sx_d + t_load]);
          }
        } else if (t_load < T) {
#pragma unroll
          for (int i = 0; i < kTile; i += kBlockRows) {
            const int64_t d_load = d0 + ty + i;
            if (d_load < half_d) {
              const int64_t idx_l = kInterleaved ? (2 * d_load) : d_load;
              const int64_t idx_r =
                  kInterleaved ? (2 * d_load + 1) : (d_load + half_d);
              tile_l[tx][ty + i] = Cast<float>(x_bh[idx_l * sx_d + t_load]);
              tile_r[tx][ty + i] = Cast<float>(x_bh[idx_r * sx_d + t_load]);
            }
          }
        }
        __syncthreads();

        const int64_t d_store = d0 + tx;
        if (full_tile) {
#pragma unroll
          for (int i = 0; i < kTile; i += kBlockRows) {
            const int64_t t_store = t0 + ty + i;
            const float l = tile_l[ty + i][tx];
            const float r = tile_r[ty + i][tx];
            const Tfreq *fp = freqs_ptr + (t_store * half_d + d_store) * 2;
            const float c = Cast<float>(fp[0]);
            const float s = Cast<float>(fp[1]);
            float ol = 0.0f;
            float orv = 0.0f;
            if constexpr (kBackward) {
              ol = l * c + r * s;
              orv = r * c - l * s;
            } else {
              ol = l * c - r * s;
              orv = l * s + r * c;
            }
            Tout *o_row = o_bh + t_store * so_t;
            if constexpr (kInterleaved) {
              if (out_vec2) {
                AlignedVec<Tout, 2> ov;
                ov.val[0] = Cast<Tout>(ol);
                ov.val[1] = Cast<Tout>(orv);
                *reinterpret_cast<AlignedVec<Tout, 2> *>(o_row + 2 * d_store) =
                    ov;
              } else {
                o_row[2 * d_store] = Cast<Tout>(ol);
                o_row[2 * d_store + 1] = Cast<Tout>(orv);
              }
            } else {
              o_row[d_store] = Cast<Tout>(ol);
              o_row[d_store + half_d] = Cast<Tout>(orv);
            }
          }
        } else if (d_store < half_d) {
#pragma unroll
          for (int i = 0; i < kTile; i += kBlockRows) {
            const int64_t t_store = t0 + ty + i;
            if (t_store < T) {
              const float l = tile_l[ty + i][tx];
              const float r = tile_r[ty + i][tx];
              const Tfreq *fp = freqs_ptr + (t_store * half_d + d_store) * 2;
              const float c = Cast<float>(fp[0]);
              const float s = Cast<float>(fp[1]);
              float ol = 0.0f;
              float orv = 0.0f;
              if constexpr (kBackward) {
                ol = l * c + r * s;
                orv = r * c - l * s;
              } else {
                ol = l * c - r * s;
                orv = l * s + r * c;
              }
              Tout *o_row = o_bh + t_store * so_t;
              if constexpr (kInterleaved) {
                o_row[2 * d_store] = Cast<Tout>(ol);
                o_row[2 * d_store + 1] = Cast<Tout>(orv);
              } else {
                o_row[d_store] = Cast<Tout>(ol);
                o_row[d_store + half_d] = Cast<Tout>(orv);
              }
            }
          }
        }
        if (d0 + d_step < half_d || t0 + t_step < T ||
            bh + bh_step < bh_total) {
          __syncthreads();
        }
      }
    }
  }
}

template <bool kBackward, bool kInterleaved, typename Tx, typename Tfreq,
          typename Tout>
__global__ void RotaryEmbeddingScalarKernel(
    const Tx *__restrict__ x_ptr, const Tfreq *__restrict__ freqs_ptr,
    Tout *__restrict__ out_ptr, int64_t B, int64_t T, int64_t H, int64_t half_d,
    int64_t sx_b, int64_t sx_t, int64_t sx_h, int64_t sx_d, int64_t so_t,
    int64_t so_h, int64_t sf_t, int64_t sf_d, int64_t sf_2, bool use_fast_div,
    FastDivMod h_divmod) {
  const int64_t th_total = T * H;
  const int64_t d = half_d * 2;

  for (int64_t b = blockIdx.y; b < B; b += gridDim.y) {
    const int64_t x_b_off = b * sx_b;
    const int64_t o_b_off = b * th_total * d;
    for (int64_t th =
             static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
         th < th_total; th += static_cast<int64_t>(gridDim.x) * blockDim.y) {
      int64_t t = 0;
      int64_t h = 0;
      DecodeTH(th, H, use_fast_div, h_divmod, t, h);
      const Tx *x_row = x_ptr + x_b_off + t * sx_t + h * sx_h;
      const Tfreq *f_row = freqs_ptr + t * sf_t;
      Tout *o_row = out_ptr + o_b_off + t * so_t + h * so_h;

      for (int64_t i = threadIdx.x; i < half_d; i += blockDim.x) {
        const int64_t f_off = i * sf_d;
        const float c = Cast<float>(f_row[f_off]);
        const float s = Cast<float>(f_row[f_off + sf_2]);
        const int64_t idx_l = kInterleaved ? (2 * i) : i;
        const int64_t idx_r = kInterleaved ? (2 * i + 1) : (i + half_d);
        const float l = Cast<float>(x_row[idx_l * sx_d]);
        const float r = Cast<float>(x_row[idx_r * sx_d]);
        float ol = 0.0f;
        float orv = 0.0f;
        if constexpr (kBackward) {
          ol = l * c + r * s;
          orv = r * c - l * s;
        } else {
          ol = l * c - r * s;
          orv = l * s + r * c;
        }
        o_row[idx_l] = Cast<Tout>(ol);
        o_row[idx_r] = Cast<Tout>(orv);
      }
    }
  }
}

template <bool kBackward, typename Tx, typename Tfreq, typename Tout>
void LaunchRotaryEmbedding(const Tx *x_ptr, const Tfreq *f_ptr, Tout *out_ptr,
                           int64_t B, int64_t T, int64_t H, int64_t half_d,
                           const std::vector<int64_t> &xs,
                           const std::vector<int64_t> &fs, int64_t so_t,
                           int64_t so_h, bool interleaved,
                           cudaStream_t stream) {
  const int64_t th_total = T * H;
  const bool use_fast_div =
      H > 0 &&
      H <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
      th_total <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
  const FastDivMod h_divmod =
      use_fast_div ? MakeFastDivMod(static_cast<uint32_t>(H)) : FastDivMod{};

  const bool freqs_contig = (fs[2] == 1 && fs[1] == 2 && fs[0] == half_d * 2);
  const bool can_vec8 =
      freqs_contig && (half_d % 8 == 0) && xs[3] == 1 && IsAligned16(x_ptr) &&
      IsAligned16(f_ptr) && IsAligned16(out_ptr) &&
      IsStrideAligned16<Tx>(xs[0]) && IsStrideAligned16<Tx>(xs[1]) &&
      IsStrideAligned16<Tx>(xs[2]) && IsStrideAligned16<Tout>(so_t) &&
      IsStrideAligned16<Tout>(so_h);
  const int64_t vec4_half_d_div = interleaved ? 2 : 4;
  const bool can_vec4 =
      freqs_contig && (half_d % vec4_half_d_div == 0) && xs[3] == 1 &&
      IsAlignedTo<AlignedVec<Tx, 4>>(x_ptr) &&
      IsAlignedTo<AlignedVec<Tfreq, 4>>(f_ptr) &&
      IsAlignedTo<AlignedVec<Tout, 4>>(out_ptr) &&
      IsStrideAlignedTo<Tx, 4>(xs[0]) && IsStrideAlignedTo<Tx, 4>(xs[1]) &&
      IsStrideAlignedTo<Tx, 4>(xs[2]) && IsStrideAlignedTo<Tout, 4>(so_t) &&
      IsStrideAlignedTo<Tout, 4>(so_h);

  auto launch_vec8 = [&]() {
    const dim3 block = Pick2DBlock(half_d / 8);
    const dim3 grid(
        static_cast<unsigned int>(std::min<int64_t>(
            (th_total + block.y - 1) / block.y, kMaxRopeGrid)),
        static_cast<unsigned int>(std::min<int64_t>(B, kMaxRopeGrid)));
    if (interleaved) {
      RotaryEmbeddingVec8Kernel<kBackward, true><<<grid, block, 0, stream>>>(
          x_ptr, f_ptr, out_ptr, B, T, H, half_d, xs[0], xs[1], xs[2], so_t,
          so_h, use_fast_div, h_divmod);
    } else {
      RotaryEmbeddingVec8Kernel<kBackward, false><<<grid, block, 0, stream>>>(
          x_ptr, f_ptr, out_ptr, B, T, H, half_d, xs[0], xs[1], xs[2], so_t,
          so_h, use_fast_div, h_divmod);
    }
  };
  auto launch_vec4 = [&]() {
    const dim3 block = Pick2DBlock(half_d / vec4_half_d_div);
    const dim3 grid(
        static_cast<unsigned int>(std::min<int64_t>(
            (th_total + block.y - 1) / block.y, kMaxRopeGrid)),
        static_cast<unsigned int>(std::min<int64_t>(B, kMaxRopeGrid)));
    if (interleaved) {
      RotaryEmbeddingVec4Kernel<kBackward, true><<<grid, block, 0, stream>>>(
          x_ptr, f_ptr, out_ptr, B, T, H, half_d, xs[0], xs[1], xs[2], so_t,
          so_h, use_fast_div, h_divmod);
    } else {
      RotaryEmbeddingVec4Kernel<kBackward, false><<<grid, block, 0, stream>>>(
          x_ptr, f_ptr, out_ptr, B, T, H, half_d, xs[0], xs[1], xs[2], so_t,
          so_h, use_fast_div, h_divmod);
    }
  };

  // Prefer Vec4 whenever any operand is 32-bit to halve register pressure vs
  // Vec8 (92 regs -> ~40 regs) while keeping full 128-bit FP32 transactions.
  constexpr bool kAll16Bit =
      sizeof(Tx) == 2 && sizeof(Tfreq) == 2 && sizeof(Tout) == 2;
  if (kAll16Bit && can_vec8) {
    launch_vec8();
    return;
  }
  if (can_vec4) {
    launch_vec4();
    return;
  }
  if (can_vec8) {
    launch_vec8();
    return;
  }

  if (freqs_contig && xs[1] == 1 && xs[3] != 1 && T >= 2) {
    constexpr int64_t kTile = 32;
    const int64_t bh_total = B * H;
    const bool use_fast_div_bh =
        H > 0 &&
        H <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
        bh_total <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    const bool out_vec2 = IsAlignedTo<AlignedVec<Tout, 2>>(out_ptr) &&
                          IsStrideAlignedTo<Tout, 2>(so_t) &&
                          IsStrideAlignedTo<Tout, 2>(so_h);
    const dim3 grid(
        static_cast<unsigned int>(
            std::min<int64_t>((half_d + kTile - 1) / kTile, kMaxRopeGrid)),
        static_cast<unsigned int>(
            std::min<int64_t>((T + kTile - 1) / kTile, kMaxRopeGrid)),
        static_cast<unsigned int>(std::min<int64_t>(bh_total, kMaxRopeGrid)));
    const dim3 block(32, 8);
    if (interleaved) {
      RotaryEmbeddingTransposedTKernel<kBackward, true>
          <<<grid, block, 0, stream>>>(x_ptr, f_ptr, out_ptr, B, T, H, half_d,
                                       xs[0], xs[2], xs[3], so_t, so_h,
                                       use_fast_div_bh, h_divmod, out_vec2);
    } else {
      RotaryEmbeddingTransposedTKernel<kBackward, false>
          <<<grid, block, 0, stream>>>(x_ptr, f_ptr, out_ptr, B, T, H, half_d,
                                       xs[0], xs[2], xs[3], so_t, so_h,
                                       use_fast_div_bh, h_divmod, out_vec2);
    }
    return;
  }

  const dim3 block = Pick2DBlock(half_d);
  const dim3 grid(
      static_cast<unsigned int>(
          std::min<int64_t>((th_total + block.y - 1) / block.y, kMaxRopeGrid)),
      static_cast<unsigned int>(std::min<int64_t>(B, kMaxRopeGrid)));
  if (interleaved) {
    RotaryEmbeddingScalarKernel<kBackward, true><<<grid, block, 0, stream>>>(
        x_ptr, f_ptr, out_ptr, B, T, H, half_d, xs[0], xs[1], xs[2], xs[3],
        so_t, so_h, fs[0], fs[1], fs[2], use_fast_div, h_divmod);
  } else {
    RotaryEmbeddingScalarKernel<kBackward, false><<<grid, block, 0, stream>>>(
        x_ptr, f_ptr, out_ptr, B, T, H, half_d, xs[0], xs[1], xs[2], xs[3],
        so_t, so_h, fs[0], fs[1], fs[2], use_fast_div, h_divmod);
  }
}

template <bool kBackward>
std::shared_ptr<Tensor> RotaryEmbeddingImpl(
    const std::shared_ptr<Tensor> &x, const std::shared_ptr<Tensor> &freqs_cis,
    bool rotary_interleaved, DataType out_dtype, bool transpose_th,
    const char *op_name) {
  const auto &dims = x->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t B = dims[0];
  const int64_t T = dims[1];
  const int64_t H = dims[2];
  const int64_t D = dims[3];
  CHECK_GE(D, 2);
  CHECK_EQ(D % 2, 0);
  const int64_t half_d = D / 2;

  const std::vector<int64_t> out_dims =
      transpose_th ? std::vector<int64_t>{B, H, T, D} : dims;
  const int64_t so_t = transpose_th ? D : (H * D);
  const int64_t so_h = transpose_th ? (T * D) : D;
  auto output = std::make_shared<Tensor>(out_dims, out_dtype, x->GetDevice());
  if (B == 0 || T == 0 || H == 0) {
    return output;
  }

  std::shared_ptr<Tensor> f_ref = freqs_cis;
  std::vector<int64_t> f_strides;
  auto f_view = ComputeViewStrides(freqs_cis->Dims(), freqs_cis->Strides(),
                                   {T, half_d, 2});
  if (f_view.has_value()) {
    f_strides = std::move(*f_view);
  } else {
    f_ref = freqs_cis->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);
    CHECK_EQ(f_ref->NumElements(), T * half_d * 2);
    f_strides = {half_d * 2, 2, 1};
  }

  const auto device = x->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const auto &x_strides = x->Strides();
  using RopeTypes =
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16>;
  core::cuda::DispatchCudaFunc<RopeTypes, RopeTypes, RopeTypes>(
      {x->Dtype(), f_ref->Dtype(), out_dtype},
      [&]<typename Tx, typename Tfreq, typename Tout>() {
        LaunchRotaryEmbedding<kBackward>(
            static_cast<const Tx *>(x->DataPtr()),
            static_cast<const Tfreq *>(f_ref->DataPtr()),
            static_cast<Tout *>(output->DataPtr()), B, T, H, half_d, x_strides,
            f_strides, so_t, so_h, rotary_interleaved, cuda_stream);
      },
      op_name);
  CUDA_CHECK(cudaGetLastError());
  return output;
}

constexpr int kRopeNormBlockSize = 256;
constexpr int kMaxRopeNormBwdBlocksBase = 256;

int GetMaxRopeNormBwdBlocks(int device_idx) {
  constexpr int kMaxCachedDevices = 64;
  static std::atomic<int> cached[kMaxCachedDevices] = {};
  if (device_idx >= 0 && device_idx < kMaxCachedDevices) {
    const int val = cached[device_idx].load(std::memory_order_relaxed);
    if (val > 0) {
      return val;
    }
  }
  int sm_count = 0;
  if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                             device_idx) != cudaSuccess ||
      sm_count <= 0) {
    return kMaxRopeNormBwdBlocksBase;
  }
  const int blocks = std::clamp(sm_count * 4, kMaxRopeNormBwdBlocksBase, 1024);
  if (device_idx >= 0 && device_idx < kMaxCachedDevices) {
    cached[device_idx].store(blocks, std::memory_order_relaxed);
  }
  return blocks;
}

template <int kWidth>
__device__ __forceinline__ float RopeSubWarpAllReduceSum(float val) {
  static_assert(kWidth > 0 && kWidth <= 32 && (kWidth & (kWidth - 1)) == 0,
                "kWidth must be a power of two <= 32");
  using WarpMask = decltype(__ballot_sync(~uint64_t{0}, true));
  const WarpMask full_mask = ~WarpMask{0};
#pragma unroll
  for (int offset = kWidth / 2; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(full_mask, val, offset, kWidth);
  }
  return val;
}

template <bool kInterleaved, typename T>
__device__ __forceinline__ void LoadPair4(const T *row, int64_t p0,
                                          int64_t half_d, float (&l)[4],
                                          float (&r)[4]) {
  if constexpr (kInterleaved) {
    float v0[4];
    float v1[4];
    LoadFloat4(row + 2 * p0, v0);
    LoadFloat4(row + 2 * p0 + 4, v1);
    l[0] = v0[0];
    r[0] = v0[1];
    l[1] = v0[2];
    r[1] = v0[3];
    l[2] = v1[0];
    r[2] = v1[1];
    l[3] = v1[2];
    r[3] = v1[3];
  } else {
    LoadFloat4(row + p0, l);
    LoadFloat4(row + p0 + half_d, r);
  }
}

template <bool kInterleaved, typename T>
__device__ __forceinline__ void StorePair4(T *row, int64_t p0, int64_t half_d,
                                           const float (&l)[4],
                                           const float (&r)[4]) {
  if constexpr (kInterleaved) {
    float v0[4] = {l[0], r[0], l[1], r[1]};
    float v1[4] = {l[2], r[2], l[3], r[3]};
    StoreFloat4(row + 2 * p0, v0);
    StoreFloat4(row + 2 * p0 + 4, v1);
  } else {
    StoreFloat4(row + p0, l);
    StoreFloat4(row + p0 + half_d, r);
  }
}

__device__ __forceinline__ void LoadFreqPair4(const float *freqs_ptr, int64_t t,
                                              int64_t p0, int64_t half_d,
                                              float (&c)[4], float (&s)[4]) {
  float fv[8];
  LoadFloat8(freqs_ptr + (t * half_d + p0) * 2, fv);
  c[0] = fv[0];
  s[0] = fv[1];
  c[1] = fv[2];
  s[1] = fv[3];
  c[2] = fv[4];
  s[2] = fv[5];
  c[3] = fv[6];
  s[3] = fv[7];
}

// Fused RMSNorm + RoPE forward (4 complex pairs = 8 elems per lane per iter).
template <int kWidth, int kMaxIters, bool kInterleaved, typename Tx,
          typename Tout>
__global__ void RMSNormRotaryFwdSubWarpVecKernel(
    const Tx *__restrict__ x_ptr, const float *__restrict__ w_ptr,
    const float *__restrict__ freqs_ptr, Tout *__restrict__ out_ptr,
    float *__restrict__ rstd_ptr, int64_t B, int64_t T, int64_t H,
    int64_t half_d, int64_t sx_b, int64_t sx_t, int64_t sx_h, int64_t so_t,
    int64_t so_h, float eps, float inv_d, bool use_fast_div_h,
    FastDivMod h_divmod) {
  constexpr int kRowsPerBlock = kRopeNormBlockSize / kWidth;
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_id = tid / kWidth;
  const int lane = tid % kWidth;
  const int64_t th_total = T * H;
  const int64_t d = half_d * 2;
  const int64_t num_chunks = half_d / 4;

  float wl[kMaxIters][4];
  float wr[kMaxIters][4];
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t c_idx = lane + it * kWidth;
    if (c_idx < num_chunks) {
      LoadPair4<kInterleaved>(w_ptr, c_idx * 4, half_d, wl[it], wr[it]);
    }
  }

  for (int64_t b = blockIdx.y; b < B; b += gridDim.y) {
    const Tx *x_b = x_ptr + b * sx_b;
    Tout *o_b = out_ptr + b * (th_total * d);
    float *rstd_b = rstd_ptr + b * th_total;
    for (int64_t th_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
         th_base < th_total;
         th_base += static_cast<int64_t>(gridDim.x) * kRowsPerBlock) {
      const int64_t th = th_base + sub_id;
      const bool valid_row = th < th_total;
      int64_t t = 0;
      int64_t h = 0;
      float xl[kMaxIters][4];
      float xr[kMaxIters][4];
      float sum_sq = 0.0f;
      if (valid_row) {
        DecodeTH(th, H, use_fast_div_h, h_divmod, t, h);
        const Tx *x_row = x_b + t * sx_t + h * sx_h;
#pragma unroll
        for (int it = 0; it < kMaxIters; ++it) {
          const int64_t c_idx = lane + it * kWidth;
          if (c_idx < num_chunks) {
            LoadPair4<kInterleaved>(x_row, c_idx * 4, half_d, xl[it], xr[it]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              sum_sq += xl[it][j] * xl[it][j] + xr[it][j] * xr[it][j];
            }
          }
        }
      }
      const float total_sq = RopeSubWarpAllReduceSum<kWidth>(sum_sq);
      if (valid_row) {
        const float rs = rsqrtf(total_sq * inv_d + eps);
        if (lane == 0) {
          rstd_b[th] = rs;
        }
        Tout *o_row = o_b + t * so_t + h * so_h;
#pragma unroll
        for (int it = 0; it < kMaxIters; ++it) {
          const int64_t c_idx = lane + it * kWidth;
          if (c_idx < num_chunks) {
            const int64_t p0 = c_idx * 4;
            float c[4];
            float s[4];
            LoadFreqPair4(freqs_ptr, t, p0, half_d, c, s);
            float ol[4];
            float orv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float yl = xl[it][j] * rs * wl[it][j];
              const float yr = xr[it][j] * rs * wr[it][j];
              ol[j] = yl * c[j] - yr * s[j];
              orv[j] = yl * s[j] + yr * c[j];
            }
            StorePair4<kInterleaved>(o_row, p0, half_d, ol, orv);
          }
        }
      }
    }
  }
}

template <bool kInterleaved, typename Tx, typename Tout>
__global__ void RMSNormRotaryFwdGeneralKernel(
    const Tx *__restrict__ x_ptr, const float *__restrict__ w_ptr,
    const float *__restrict__ freqs_ptr, Tout *__restrict__ out_ptr,
    float *__restrict__ rstd_ptr, int64_t B, int64_t T, int64_t H,
    int64_t half_d, int64_t sx_b, int64_t sx_t, int64_t sx_h, int64_t sx_d,
    int64_t sf_t, int64_t sf_d, int64_t sf_c, int64_t so_t, int64_t so_h,
    float eps, float inv_d) {
  using BlockReduce = cub::BlockReduce<float, kRopeNormBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float shared_rs;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t th_total = T * H;
  const int64_t total_rows = B * th_total;
  const int64_t d = half_d * 2;

  for (int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
    const int64_t b = row / th_total;
    const int64_t th = row - b * th_total;
    const int64_t t = th / H;
    const int64_t h = th - t * H;
    const Tx *x_row = x_ptr + b * sx_b + t * sx_t + h * sx_h;
    float sum_sq = 0.0f;
    for (int64_t p = tid; p < half_d; p += kRopeNormBlockSize) {
      const int64_t il = kInterleaved ? (2 * p) : p;
      const int64_t ir = kInterleaved ? (2 * p + 1) : (p + half_d);
      const float xl = Cast<float>(x_row[il * sx_d]);
      const float xr = Cast<float>(x_row[ir * sx_d]);
      sum_sq += xl * xl + xr * xr;
    }
    const float total_sq = BlockReduce(temp_storage).Sum(sum_sq);
    if (tid == 0) {
      shared_rs = rsqrtf(total_sq * inv_d + eps);
      rstd_ptr[row] = shared_rs;
    }
    __syncthreads();
    const float rs = shared_rs;
    Tout *o_row = out_ptr + b * (th_total * d) + t * so_t + h * so_h;
    for (int64_t p = tid; p < half_d; p += kRopeNormBlockSize) {
      const int64_t il = kInterleaved ? (2 * p) : p;
      const int64_t ir = kInterleaved ? (2 * p + 1) : (p + half_d);
      const float yl = Cast<float>(x_row[il * sx_d]) * rs * w_ptr[il];
      const float yr = Cast<float>(x_row[ir * sx_d]) * rs * w_ptr[ir];
      const int64_t f_off = t * sf_t + p * sf_d;
      const float c = freqs_ptr[f_off];
      const float s = freqs_ptr[f_off + sf_c];
      o_row[il] = Cast<Tout>(yl * c - yr * s);
      o_row[ir] = Cast<Tout>(yl * s + yr * c);
    }
    if (row + static_cast<int64_t>(gridDim.x) < total_rows) {
      __syncthreads();
    }
  }
}

template <int kWidth, int kMaxIters, bool kInterleaved, typename Tx,
          typename Tg, typename TOut>
__global__ void RMSNormRotaryBwdSubWarpVecKernel(
    const Tg *__restrict__ g_ptr, const Tx *__restrict__ x_ptr,
    const float *__restrict__ w_ptr, const float *__restrict__ freqs_ptr,
    const float *__restrict__ rstd_ptr, TOut *__restrict__ gx_ptr,
    float *__restrict__ partial_gw, int64_t B, int64_t T, int64_t H,
    int64_t half_d, int64_t sg_b, int64_t sg_t, int64_t sg_h, int64_t sx_b,
    int64_t sx_t, int64_t sx_h, float inv_d, bool use_fast_div_th,
    FastDivMod th_divmod, bool use_fast_div_h, FastDivMod h_divmod) {
  constexpr int kRowsPerBlock = kRopeNormBlockSize / kWidth;
  __shared__ float smem_gw[kRowsPerBlock][kWidth * 4];

  const int tid = static_cast<int>(threadIdx.x);
  const int sub_id = tid / kWidth;
  const int lane = tid % kWidth;
  const int64_t th_total = T * H;
  const int64_t total_rows = B * th_total;
  const int64_t d = half_d * 2;
  const int64_t num_chunks = half_d / 4;

  float wl[kMaxIters][4];
  float wr[kMaxIters][4];
  float gw_l[kMaxIters][4];
  float gw_r[kMaxIters][4];
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t c_idx = lane + it * kWidth;
    if (c_idx < num_chunks) {
      LoadPair4<kInterleaved>(w_ptr, c_idx * 4, half_d, wl[it], wr[it]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      gw_l[it][j] = 0.0f;
      gw_r[it][j] = 0.0f;
    }
  }

  for (int64_t row_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < total_rows;
       row_base += static_cast<int64_t>(gridDim.x) * kRowsPerBlock) {
    const int64_t row = row_base + sub_id;
    const bool valid_row = row < total_rows;
    float xhat_l[kMaxIters][4];
    float xhat_r[kMaxIters][4];
    float dy_l[kMaxIters][4];
    float dy_r[kMaxIters][4];
    float rs = 0.0f;
    float dot = 0.0f;
    if (valid_row) {
      int64_t b = 0;
      int64_t th = 0;
      int64_t t = 0;
      int64_t h = 0;
      DecodeTH(row, th_total, use_fast_div_th, th_divmod, b, th);
      DecodeTH(th, H, use_fast_div_h, h_divmod, t, h);
      rs = rstd_ptr[row];
      const Tg *g_row = g_ptr + b * sg_b + t * sg_t + h * sg_h;
      const Tx *x_row = x_ptr + b * sx_b + t * sx_t + h * sx_h;
#pragma unroll
      for (int it = 0; it < kMaxIters; ++it) {
        const int64_t c_idx = lane + it * kWidth;
        if (c_idx < num_chunks) {
          const int64_t p0 = c_idx * 4;
          float gl[4];
          float gr[4];
          float xl[4];
          float xr[4];
          float c[4];
          float s[4];
          LoadPair4<kInterleaved>(g_row, p0, half_d, gl, gr);
          LoadPair4<kInterleaved>(x_row, p0, half_d, xl, xr);
          LoadFreqPair4(freqs_ptr, t, p0, half_d, c, s);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float dl = gl[j] * c[j] + gr[j] * s[j];
            const float dr = gr[j] * c[j] - gl[j] * s[j];
            const float xhl = xl[j] * rs;
            const float xhr = xr[j] * rs;
            dy_l[it][j] = dl;
            dy_r[it][j] = dr;
            xhat_l[it][j] = xhl;
            xhat_r[it][j] = xhr;
            gw_l[it][j] += dl * xhl;
            gw_r[it][j] += dr * xhr;
            dot += dl * wl[it][j] * xhl + dr * wr[it][j] * xhr;
          }
        }
      }
    }
    const float scale_dot = RopeSubWarpAllReduceSum<kWidth>(dot) * inv_d;
    if (valid_row) {
      TOut *gx_row = gx_ptr + row * d;
#pragma unroll
      for (int it = 0; it < kMaxIters; ++it) {
        const int64_t c_idx = lane + it * kWidth;
        if (c_idx < num_chunks) {
          float dxl[4];
          float dxr[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dxl[j] = (dy_l[it][j] * wl[it][j] - xhat_l[it][j] * scale_dot) * rs;
            dxr[j] = (dy_r[it][j] * wr[it][j] - xhat_r[it][j] * scale_dot) * rs;
          }
          StorePair4<kInterleaved>(gx_row, c_idx * 4, half_d, dxl, dxr);
        }
      }
    }
  }

  float *pgw = partial_gw + static_cast<size_t>(blockIdx.x) * d;
  auto reduce_half = [&](const float(&acc)[kMaxIters][4], bool is_right) {
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        smem_gw[sub_id][lane * 4 + j] = acc[it][j];
      }
      __syncthreads();
      const int64_t c_idx = lane + it * kWidth;
      if (sub_id == 0 && c_idx < num_chunks) {
        const int64_t p0 = c_idx * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float sum = 0.0f;
#pragma unroll
          for (int r = 0; r < kRowsPerBlock; ++r) {
            sum += smem_gw[r][lane * 4 + j];
          }
          const int64_t col = kInterleaved ? (2 * (p0 + j) + (is_right ? 1 : 0))
                                           : (p0 + j + (is_right ? half_d : 0));
          pgw[col] = sum;
        }
      }
      __syncthreads();
    }
  };
  reduce_half(gw_l, false);
  reduce_half(gw_r, true);
}

// Persistent tiled backward for transposed-T grad_output (gs[1] == 1, gs[3] !=
// 1).
template <int kWidth, bool kInterleaved, typename Tx, typename Tg,
          typename TOut>
__global__ void RMSNormRotaryBwdTransposedTKernel(
    const Tg *__restrict__ g_ptr, const Tx *__restrict__ x_ptr,
    const float *__restrict__ w_ptr, const float *__restrict__ freqs_ptr,
    const float *__restrict__ rstd_ptr, TOut *__restrict__ gx_ptr,
    float *__restrict__ partial_gw, int64_t B, int64_t T, int64_t H,
    int64_t half_d, int64_t t_blocks, int64_t sg_b, int64_t sg_h, int64_t sg_d,
    int64_t sx_b, int64_t sx_t, int64_t sx_h, float inv_d,
    bool use_fast_div_htb, FastDivMod htb_divmod, bool use_fast_div_tb,
    FastDivMod tb_divmod) {
  constexpr int kRowsPerBlock = kRopeNormBlockSize / kWidth;
  constexpr int kTileT = (kWidth <= 16) ? 32 : 16;
  constexpr int kMaxD = kWidth * 8;
  __shared__ union {
    float g[kTileT][kMaxD + 1];
    float gw[kRowsPerBlock][kWidth * 4];
  } smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int sub_id = tid / kWidth;
  const int lane = tid % kWidth;
  const int lt = tid % kTileT;
  const int ld_base = tid / kTileT;
  constexpr int kLoadStride = kRopeNormBlockSize / kTileT;
  const int64_t d = half_d * 2;
  const int64_t num_chunks = half_d / 4;
  const bool valid_lane = lane < num_chunks;
  const int64_t htb_total = H * t_blocks;
  const int64_t tiles_total = B * htb_total;
  const int64_t th_total = T * H;

  float wl[4] = {};
  float wr[4] = {};
  float gw_l[4] = {};
  float gw_r[4] = {};
  if (valid_lane) {
    LoadPair4<kInterleaved>(w_ptr, lane * 4, half_d, wl, wr);
  }

  for (int64_t tile_id = blockIdx.x; tile_id < tiles_total;
       tile_id += gridDim.x) {
    int64_t b = 0;
    int64_t htb = 0;
    int64_t h = 0;
    int64_t tb = 0;
    DecodeTH(tile_id, htb_total, use_fast_div_htb, htb_divmod, b, htb);
    DecodeTH(htb, t_blocks, use_fast_div_tb, tb_divmod, h, tb);
    const int64_t t0 = tb * kTileT;

    const int64_t t_load = t0 + lt;
    if (t_load < T) {
      const Tg *g_bht = g_ptr + b * sg_b + h * sg_h + t_load;
      for (int64_t d_idx = ld_base; d_idx < d; d_idx += kLoadStride) {
        smem.g[lt][d_idx] = Cast<float>(g_bht[d_idx * sg_d]);
      }
    }
    __syncthreads();

    const Tx *x_bh = x_ptr + b * sx_b + h * sx_h;
    TOut *gx_bh = gx_ptr + (b * th_total + h) * d;
    const float *rstd_bh = rstd_ptr + b * th_total + h;
    const int64_t gx_t_stride = H * d;

    for (int t_off = 0; t_off < kTileT; t_off += kRowsPerBlock) {
      const int local_t = t_off + sub_id;
      const int64_t t = t0 + local_t;
      const bool valid_row = (local_t < kTileT) && (t < T);
      float xhat_l[4];
      float xhat_r[4];
      float dy_l[4];
      float dy_r[4];
      float rs = 0.0f;
      float dot = 0.0f;
      if (valid_row && valid_lane) {
        const int64_t p0 = lane * 4;
        rs = rstd_bh[t * H];
        float gl[4];
        float gr[4];
        if constexpr (kInterleaved) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            gl[j] = smem.g[local_t][2 * (p0 + j)];
            gr[j] = smem.g[local_t][2 * (p0 + j) + 1];
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            gl[j] = smem.g[local_t][p0 + j];
            gr[j] = smem.g[local_t][p0 + half_d + j];
          }
        }
        float xl[4];
        float xr[4];
        float c[4];
        float s[4];
        LoadPair4<kInterleaved>(x_bh + t * sx_t, p0, half_d, xl, xr);
        LoadFreqPair4(freqs_ptr, t, p0, half_d, c, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float dl = gl[j] * c[j] + gr[j] * s[j];
          const float dr = gr[j] * c[j] - gl[j] * s[j];
          const float xhl = xl[j] * rs;
          const float xhr = xr[j] * rs;
          dy_l[j] = dl;
          dy_r[j] = dr;
          xhat_l[j] = xhl;
          xhat_r[j] = xhr;
          gw_l[j] += dl * xhl;
          gw_r[j] += dr * xhr;
          dot += dl * wl[j] * xhl + dr * wr[j] * xhr;
        }
      }
      const float scale_dot = RopeSubWarpAllReduceSum<kWidth>(dot) * inv_d;
      if (valid_row && valid_lane) {
        float dxl[4];
        float dxr[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dxl[j] = (dy_l[j] * wl[j] - xhat_l[j] * scale_dot) * rs;
          dxr[j] = (dy_r[j] * wr[j] - xhat_r[j] * scale_dot) * rs;
        }
        StorePair4<kInterleaved>(gx_bh + t * gx_t_stride, lane * 4, half_d, dxl,
                                 dxr);
      }
    }
    __syncthreads();
  }

  float *pgw = partial_gw + static_cast<size_t>(blockIdx.x) * d;
  auto reduce_half = [&](const float(&acc)[4], bool is_right) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      smem.gw[sub_id][lane * 4 + j] = acc[j];
    }
    __syncthreads();
    if (sub_id == 0 && valid_lane) {
      const int64_t p0 = lane * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < kRowsPerBlock; ++r) {
          sum += smem.gw[r][lane * 4 + j];
        }
        const int64_t col = kInterleaved ? (2 * (p0 + j) + (is_right ? 1 : 0))
                                         : (p0 + j + (is_right ? half_d : 0));
        pgw[col] = sum;
      }
    }
    __syncthreads();
  };
  reduce_half(gw_l, false);
  reduce_half(gw_r, true);
}

template <bool kInterleaved, typename Tx, typename Tg, typename TOut>
__global__ void RMSNormRotaryBwdGeneralKernel(
    const Tg *__restrict__ g_ptr, const Tx *__restrict__ x_ptr,
    const float *__restrict__ w_ptr, const float *__restrict__ freqs_ptr,
    const float *__restrict__ rstd_ptr, TOut *__restrict__ gx_ptr,
    float *__restrict__ partial_gw, int64_t B, int64_t T, int64_t H,
    int64_t half_d, int64_t sg_b, int64_t sg_t, int64_t sg_h, int64_t sg_d,
    int64_t sx_b, int64_t sx_t, int64_t sx_h, int64_t sx_d, int64_t sf_t,
    int64_t sf_d, int64_t sf_c, float inv_d) {
  using BlockReduce = cub::BlockReduce<float, kRopeNormBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float shared_scale_dot;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t th_total = T * H;
  const int64_t total_rows = B * th_total;
  const int64_t d = half_d * 2;
  float *pgw = partial_gw + static_cast<size_t>(blockIdx.x) * d;

  for (int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
    const int64_t b = row / th_total;
    const int64_t th = row - b * th_total;
    const int64_t t = th / H;
    const int64_t h = th - t * H;
    const float rs = rstd_ptr[row];
    const Tg *g_row = g_ptr + b * sg_b + t * sg_t + h * sg_h;
    const Tx *x_row = x_ptr + b * sx_b + t * sx_t + h * sx_h;
    float dot = 0.0f;
    for (int64_t p = tid; p < half_d; p += kRopeNormBlockSize) {
      const int64_t il = kInterleaved ? (2 * p) : p;
      const int64_t ir = kInterleaved ? (2 * p + 1) : (p + half_d);
      const float gl = Cast<float>(g_row[il * sg_d]);
      const float gr = Cast<float>(g_row[ir * sg_d]);
      const int64_t f_off = t * sf_t + p * sf_d;
      const float c = freqs_ptr[f_off];
      const float s = freqs_ptr[f_off + sf_c];
      const float dl = gl * c + gr * s;
      const float dr = gr * c - gl * s;
      const float xhl = Cast<float>(x_row[il * sx_d]) * rs;
      const float xhr = Cast<float>(x_row[ir * sx_d]) * rs;
      pgw[il] += dl * xhl;
      pgw[ir] += dr * xhr;
      dot += dl * w_ptr[il] * xhl + dr * w_ptr[ir] * xhr;
    }
    const float total_dot = BlockReduce(temp_storage).Sum(dot);
    if (tid == 0) {
      shared_scale_dot = total_dot * inv_d;
    }
    __syncthreads();
    const float scale_dot = shared_scale_dot;
    TOut *gx_row = gx_ptr + row * d;
    for (int64_t p = tid; p < half_d; p += kRopeNormBlockSize) {
      const int64_t il = kInterleaved ? (2 * p) : p;
      const int64_t ir = kInterleaved ? (2 * p + 1) : (p + half_d);
      const float gl = Cast<float>(g_row[il * sg_d]);
      const float gr = Cast<float>(g_row[ir * sg_d]);
      const int64_t f_off = t * sf_t + p * sf_d;
      const float c = freqs_ptr[f_off];
      const float s = freqs_ptr[f_off + sf_c];
      const float dl = gl * c + gr * s;
      const float dr = gr * c - gl * s;
      const float xhl = Cast<float>(x_row[il * sx_d]) * rs;
      const float xhr = Cast<float>(x_row[ir * sx_d]) * rs;
      gx_row[il] = Cast<TOut>((dl * w_ptr[il] - xhl * scale_dot) * rs);
      gx_row[ir] = Cast<TOut>((dr * w_ptr[ir] - xhr * scale_dot) * rs);
    }
    if (row + static_cast<int64_t>(gridDim.x) < total_rows) {
      __syncthreads();
    }
  }
}

template <typename TOut>
__global__ void RopeNormReducePartialGradWeight1DKernel(
    const float *__restrict__ partial_gw, TOut *__restrict__ grad_weight,
    int num_parts, int64_t d) {
  const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                      static_cast<int64_t>(threadIdx.x);
  if (col >= d) {
    return;
  }
  float sum = 0.0f;
  for (int p = 0; p < num_parts; ++p) {
    sum += partial_gw[static_cast<size_t>(p) * d + col];
  }
  grad_weight[col] = Cast<TOut>(sum);
}

template <int kTileX, int kTileY, typename TOut>
__global__ void RopeNormReducePartialGradWeight2DKernel(
    const float *__restrict__ partial_gw, TOut *__restrict__ grad_weight,
    int num_parts, int64_t d) {
  __shared__ float smem[kTileY][kTileX];
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int64_t col = static_cast<int64_t>(blockIdx.x) * kTileX + tx;
  float sum = 0.0f;
  if (col < d) {
    for (int p = ty; p < num_parts; p += kTileY) {
      sum += partial_gw[static_cast<size_t>(p) * d + col];
    }
  }
  smem[ty][tx] = sum;
  __syncthreads();
  if (ty == 0 && col < d) {
    float total = 0.0f;
#pragma unroll
    for (int y = 0; y < kTileY; ++y) {
      total += smem[y][tx];
    }
    grad_weight[col] = Cast<TOut>(total);
  }
}

template <typename TOut>
void LaunchRopeNormReducePartialGradWeight(const float *partial_gw,
                                           TOut *grad_weight, int num_parts,
                                           int64_t d, cudaStream_t stream) {
  if (num_parts >= 32) {
    constexpr int kTileX = 32;
    constexpr int kTileY = 16;
    const int grid = static_cast<int>((d + kTileX - 1) / kTileX);
    RopeNormReducePartialGradWeight2DKernel<kTileX, kTileY>
        <<<grid, dim3(kTileX, kTileY), 0, stream>>>(partial_gw, grad_weight,
                                                    num_parts, d);
    return;
  }
  const int grid =
      static_cast<int>((d + kRopeNormBlockSize - 1) / kRopeNormBlockSize);
  RopeNormReducePartialGradWeight1DKernel<<<grid, kRopeNormBlockSize, 0,
                                            stream>>>(partial_gw, grad_weight,
                                                      num_parts, d);
}

template <typename Tx, typename Tout>
void LaunchRMSNormRotaryForward(const Tx *x_ptr, const float *w_ptr,
                                const float *f_ptr, Tout *out_ptr,
                                float *rstd_ptr, int64_t B, int64_t T,
                                int64_t H, int64_t half_d,
                                const std::vector<int64_t> &xs,
                                const std::vector<int64_t> &fs, int64_t so_t,
                                int64_t so_h, float eps, bool interleaved,
                                cudaStream_t stream) {
  const float inv_d = 1.0f / static_cast<float>(half_d * 2);
  const int64_t th_total = T * H;
  const bool freqs_contig = (fs[2] == 1 && fs[1] == 2 && fs[0] == half_d * 2);
  const bool can_vec4 =
      freqs_contig && (half_d % 4 == 0) && half_d <= 256 && xs[3] == 1 &&
      IsAlignedTo<AlignedVec<Tx, 4>>(x_ptr) && IsAligned16(w_ptr) &&
      IsAligned16(f_ptr) && IsAlignedTo<AlignedVec<Tout, 4>>(out_ptr) &&
      IsStrideAlignedTo<Tx, 4>(xs[0]) && IsStrideAlignedTo<Tx, 4>(xs[1]) &&
      IsStrideAlignedTo<Tx, 4>(xs[2]) && IsStrideAlignedTo<Tout, 4>(so_t) &&
      IsStrideAlignedTo<Tout, 4>(so_h);
  if (can_vec4) {
    const bool use_fast_div_h =
        H > 0 &&
        H <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
        th_total <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    const FastDivMod h_divmod = use_fast_div_h
                                    ? MakeFastDivMod(static_cast<uint32_t>(H))
                                    : FastDivMod{};
    auto launch = [&]<int kWidth, int kMaxIters>() {
      constexpr int kR = kRopeNormBlockSize / kWidth;
      const dim3 grid(
          static_cast<unsigned int>(
              std::min<int64_t>((th_total + kR - 1) / kR, kMaxRopeGrid)),
          static_cast<unsigned int>(std::min<int64_t>(B, kMaxRopeGrid)));
      if (interleaved) {
        RMSNormRotaryFwdSubWarpVecKernel<kWidth, kMaxIters, true>
            <<<grid, kRopeNormBlockSize, 0, stream>>>(
                x_ptr, w_ptr, f_ptr, out_ptr, rstd_ptr, B, T, H, half_d, xs[0],
                xs[1], xs[2], so_t, so_h, eps, inv_d, use_fast_div_h, h_divmod);
      } else {
        RMSNormRotaryFwdSubWarpVecKernel<kWidth, kMaxIters, false>
            <<<grid, kRopeNormBlockSize, 0, stream>>>(
                x_ptr, w_ptr, f_ptr, out_ptr, rstd_ptr, B, T, H, half_d, xs[0],
                xs[1], xs[2], so_t, so_h, eps, inv_d, use_fast_div_h, h_divmod);
      }
    };
    const int64_t num_chunks = half_d / 4;
    if (num_chunks <= 4) {
      launch.template operator()<4, 1>();
    } else if (num_chunks <= 8) {
      launch.template operator()<8, 1>();
    } else if (num_chunks <= 16) {
      launch.template operator()<16, 1>();
    } else if (num_chunks <= 32) {
      launch.template operator()<32, 1>();
    } else {
      launch.template operator()<32, 2>();
    }
    return;
  }
  const int64_t total_rows = B * th_total;
  const int grid =
      static_cast<int>(std::min<int64_t>(total_rows, kMaxRopeGrid));
  if (interleaved) {
    RMSNormRotaryFwdGeneralKernel<true>
        <<<grid, kRopeNormBlockSize, 0, stream>>>(
            x_ptr, w_ptr, f_ptr, out_ptr, rstd_ptr, B, T, H, half_d, xs[0],
            xs[1], xs[2], xs[3], fs[0], fs[1], fs[2], so_t, so_h, eps, inv_d);
  } else {
    RMSNormRotaryFwdGeneralKernel<false>
        <<<grid, kRopeNormBlockSize, 0, stream>>>(
            x_ptr, w_ptr, f_ptr, out_ptr, rstd_ptr, B, T, H, half_d, xs[0],
            xs[1], xs[2], xs[3], fs[0], fs[1], fs[2], so_t, so_h, eps, inv_d);
  }
}

template <typename Tx, typename Tg, typename TOut, typename TOutW = TOut>
void LaunchRMSNormRotaryBackward(
    const Tg *g_ptr, const Tx *x_ptr, const float *w_ptr, const float *f_ptr,
    const float *rstd_ptr, TOut *gx_ptr, TOutW *gw_ptr, int64_t B, int64_t T,
    int64_t H, int64_t half_d, const std::vector<int64_t> &gs,
    const std::vector<int64_t> &xs, const std::vector<int64_t> &fs,
    bool interleaved, int max_bwd_blocks,
    infini_train::core::DeviceGuardImpl *guard_impl,
    infini_train::core::Stream *device_stream, cudaStream_t stream) {
  const int64_t d = half_d * 2;
  const float inv_d = 1.0f / static_cast<float>(d);
  const int64_t th_total = T * H;
  const int64_t total_rows = B * th_total;
  const bool freqs_contig = (fs[2] == 1 && fs[1] == 2 && fs[0] == half_d * 2);
  const bool x_vec_ok =
      (half_d % 4 == 0) && xs[3] == 1 &&
      IsAlignedTo<AlignedVec<Tx, 4>>(x_ptr) && IsAligned16(w_ptr) &&
      IsAligned16(f_ptr) && IsAlignedTo<AlignedVec<TOut, 4>>(gx_ptr) &&
      IsStrideAlignedTo<Tx, 4>(xs[0]) && IsStrideAlignedTo<Tx, 4>(xs[1]) &&
      IsStrideAlignedTo<Tx, 4>(xs[2]);
  const bool g_vec_ok = gs[3] == 1 && IsAlignedTo<AlignedVec<Tg, 4>>(g_ptr) &&
                        IsStrideAlignedTo<Tg, 4>(gs[0]) &&
                        IsStrideAlignedTo<Tg, 4>(gs[1]) &&
                        IsStrideAlignedTo<Tg, 4>(gs[2]);
  auto can_u32_div = [](int64_t n, int64_t div) {
    return div > 0 &&
           div <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
           n <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
  };

  if (freqs_contig && x_vec_ok && g_vec_ok && half_d <= 256) {
    const bool use_fd_th = can_u32_div(total_rows, th_total);
    const bool use_fd_h = can_u32_div(th_total, H);
    const FastDivMod th_dm =
        use_fd_th ? MakeFastDivMod(static_cast<uint32_t>(th_total))
                  : FastDivMod{};
    const FastDivMod h_dm =
        use_fd_h ? MakeFastDivMod(static_cast<uint32_t>(H)) : FastDivMod{};
    auto launch = [&]<int kWidth, int kMaxIters>() {
      constexpr int kR = kRopeNormBlockSize / kWidth;
      const int num_parts = static_cast<int>(std::max<int64_t>(
          1, std::min<int64_t>((total_rows + kR - 1) / kR, max_bwd_blocks)));
      void *tmp = nullptr;
      guard_impl->MallocAsync(
          &tmp, static_cast<size_t>(num_parts) * d * sizeof(float),
          device_stream);
      auto *partial = static_cast<float *>(tmp);
      if (interleaved) {
        RMSNormRotaryBwdSubWarpVecKernel<kWidth, kMaxIters, true>
            <<<num_parts, kRopeNormBlockSize, 0, stream>>>(
                g_ptr, x_ptr, w_ptr, f_ptr, rstd_ptr, gx_ptr, partial, B, T, H,
                half_d, gs[0], gs[1], gs[2], xs[0], xs[1], xs[2], inv_d,
                use_fd_th, th_dm, use_fd_h, h_dm);
      } else {
        RMSNormRotaryBwdSubWarpVecKernel<kWidth, kMaxIters, false>
            <<<num_parts, kRopeNormBlockSize, 0, stream>>>(
                g_ptr, x_ptr, w_ptr, f_ptr, rstd_ptr, gx_ptr, partial, B, T, H,
                half_d, gs[0], gs[1], gs[2], xs[0], xs[1], xs[2], inv_d,
                use_fd_th, th_dm, use_fd_h, h_dm);
      }
      LaunchRopeNormReducePartialGradWeight(partial, gw_ptr, num_parts, d,
                                            stream);
      guard_impl->FreeAsync(tmp, device_stream);
    };
    const int64_t num_chunks = half_d / 4;
    if (num_chunks <= 4) {
      launch.template operator()<4, 1>();
    } else if (num_chunks <= 8) {
      launch.template operator()<8, 1>();
    } else if (num_chunks <= 16) {
      launch.template operator()<16, 1>();
    } else if (num_chunks <= 32) {
      launch.template operator()<32, 1>();
    } else {
      launch.template operator()<32, 2>();
    }
    return;
  }

  if (freqs_contig && x_vec_ok && half_d <= 128 && gs[1] == 1 && gs[3] != 1 &&
      T >= 2) {
    auto launch_t = [&]<int kWidth>() {
      constexpr int kTileT = (kWidth <= 16) ? 32 : 16;
      const int64_t t_blocks = (T + kTileT - 1) / kTileT;
      const int64_t htb_total = H * t_blocks;
      const int64_t tiles_total = B * htb_total;
      const int num_parts = static_cast<int>(
          std::max<int64_t>(1, std::min<int64_t>(tiles_total, max_bwd_blocks)));
      const bool use_fd_htb = can_u32_div(tiles_total, htb_total);
      const bool use_fd_tb = can_u32_div(htb_total, t_blocks);
      const FastDivMod htb_dm =
          use_fd_htb ? MakeFastDivMod(static_cast<uint32_t>(htb_total))
                     : FastDivMod{};
      const FastDivMod tb_dm =
          use_fd_tb ? MakeFastDivMod(static_cast<uint32_t>(t_blocks))
                    : FastDivMod{};
      void *tmp = nullptr;
      guard_impl->MallocAsync(
          &tmp, static_cast<size_t>(num_parts) * d * sizeof(float),
          device_stream);
      auto *partial = static_cast<float *>(tmp);
      if (interleaved) {
        RMSNormRotaryBwdTransposedTKernel<kWidth, true>
            <<<num_parts, kRopeNormBlockSize, 0, stream>>>(
                g_ptr, x_ptr, w_ptr, f_ptr, rstd_ptr, gx_ptr, partial, B, T, H,
                half_d, t_blocks, gs[0], gs[2], gs[3], xs[0], xs[1], xs[2],
                inv_d, use_fd_htb, htb_dm, use_fd_tb, tb_dm);
      } else {
        RMSNormRotaryBwdTransposedTKernel<kWidth, false>
            <<<num_parts, kRopeNormBlockSize, 0, stream>>>(
                g_ptr, x_ptr, w_ptr, f_ptr, rstd_ptr, gx_ptr, partial, B, T, H,
                half_d, t_blocks, gs[0], gs[2], gs[3], xs[0], xs[1], xs[2],
                inv_d, use_fd_htb, htb_dm, use_fd_tb, tb_dm);
      }
      LaunchRopeNormReducePartialGradWeight(partial, gw_ptr, num_parts, d,
                                            stream);
      guard_impl->FreeAsync(tmp, device_stream);
    };
    const int64_t num_chunks = half_d / 4;
    if (num_chunks <= 4) {
      launch_t.template operator()<4>();
    } else if (num_chunks <= 8) {
      launch_t.template operator()<8>();
    } else if (num_chunks <= 16) {
      launch_t.template operator()<16>();
    } else {
      launch_t.template operator()<32>();
    }
    return;
  }

  const int64_t mem_cap_parts =
      std::max<int64_t>(1, (64LL * 1024LL * 1024LL) / (d * 4));
  const int num_parts = static_cast<int>(std::max<int64_t>(
      1, std::min<int64_t>({total_rows, max_bwd_blocks, mem_cap_parts})));
  const size_t tmp_bytes = static_cast<size_t>(num_parts) * d * sizeof(float);
  void *tmp = nullptr;
  guard_impl->MallocAsync(&tmp, tmp_bytes, device_stream);
  CUDA_CHECK(cudaMemsetAsync(tmp, 0, tmp_bytes, stream));
  auto *partial = static_cast<float *>(tmp);
  if (interleaved) {
    RMSNormRotaryBwdGeneralKernel<true>
        <<<num_parts, kRopeNormBlockSize, 0, stream>>>(
            g_ptr, x_ptr, w_ptr, f_ptr, rstd_ptr, gx_ptr, partial, B, T, H,
            half_d, gs[0], gs[1], gs[2], gs[3], xs[0], xs[1], xs[2], xs[3],
            fs[0], fs[1], fs[2], inv_d);
  } else {
    RMSNormRotaryBwdGeneralKernel<false>
        <<<num_parts, kRopeNormBlockSize, 0, stream>>>(
            g_ptr, x_ptr, w_ptr, f_ptr, rstd_ptr, gx_ptr, partial, B, T, H,
            half_d, gs[0], gs[1], gs[2], gs[3], xs[0], xs[1], xs[2], xs[3],
            fs[0], fs[1], fs[2], inv_d);
  }
  LaunchRopeNormReducePartialGradWeight(partial, gw_ptr, num_parts, d, stream);
  guard_impl->FreeAsync(tmp, device_stream);
}

std::pair<std::shared_ptr<Tensor>, std::vector<int64_t>> PrepareFreqsFloat32(
    const std::shared_ptr<Tensor> &freqs_cis, int64_t T, int64_t half_d,
    const char *op_name) {
  std::shared_ptr<Tensor> f_ref = freqs_cis;
  std::vector<int64_t> f_strides;
  auto f_view = ComputeViewStrides(freqs_cis->Dims(), freqs_cis->Strides(),
                                   {T, half_d, 2});
  if (f_view.has_value()) {
    f_strides = std::move(*f_view);
  } else {
    f_ref = freqs_cis->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);
    CHECK_EQ(f_ref->NumElements(), static_cast<size_t>(T * half_d * 2));
    f_strides = {half_d * 2, 2, 1};
  }
  if (f_ref->Dtype() != DataType::kFLOAT32) {
    f_ref = f_ref->EnsureContiguous(op_name, FallbackReason::kUnadaptedOp);
    f_ref = std::make_shared<Tensor>(f_ref->To(DataType::kFLOAT32));
    f_strides = {half_d * 2, 2, 1};
  }
  return {std::move(f_ref), std::move(f_strides)};
}

}  // namespace

std::shared_ptr<Tensor> RotaryEmbeddingForward(
    const std::shared_ptr<Tensor> &x, const std::shared_ptr<Tensor> &freqs_cis,
    bool rotary_interleaved) {
  const DataType out_dtype = PromoteDataTypes(x->Dtype(), freqs_cis->Dtype());
  return RotaryEmbeddingImpl<false>(x, freqs_cis, rotary_interleaved, out_dtype,
                                    /*transpose_th=*/false,
                                    "CUDA RotaryEmbeddingForward");
}

std::shared_ptr<Tensor> RotaryEmbeddingForwardWithOptions(
    const std::shared_ptr<Tensor> &x, const std::shared_ptr<Tensor> &freqs_cis,
    bool rotary_interleaved, DataType out_dtype, bool transpose_th) {
  return RotaryEmbeddingImpl<false>(x, freqs_cis, rotary_interleaved, out_dtype,
                                    transpose_th,
                                    "CUDA RotaryEmbeddingForwardWithOptions");
}

std::shared_ptr<Tensor> RotaryEmbeddingBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &freqs_cis, bool rotary_interleaved,
    DataType out_dtype) {
  return RotaryEmbeddingImpl<true>(grad_output, freqs_cis, rotary_interleaved,
                                   out_dtype, /*transpose_th=*/false,
                                   "CUDA RotaryEmbeddingBackward");
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
RMSNormRotaryEmbeddingForward(const std::shared_ptr<Tensor> &x,
                              const std::shared_ptr<Tensor> &weight,
                              const std::shared_ptr<Tensor> &freqs_cis,
                              float eps, bool rotary_interleaved,
                              DataType out_dtype, bool transpose_th) {
  const auto &dims = x->Dims();
  CHECK_EQ(dims.size(), 4U);
  const int64_t B = dims[0];
  const int64_t T = dims[1];
  const int64_t H = dims[2];
  const int64_t D = dims[3];
  CHECK_GE(D, 2);
  CHECK_EQ(D % 2, 0);
  CHECK_EQ(weight->Dims().size(), 1U);
  CHECK_EQ(weight->Dims()[0], D);
  const int64_t half_d = D / 2;
  const auto device = x->GetDevice();

  const std::vector<int64_t> out_dims =
      transpose_th ? std::vector<int64_t>{B, H, T, D} : dims;
  const int64_t so_t = transpose_th ? D : (H * D);
  const int64_t so_h = transpose_th ? (T * D) : D;
  auto output = std::make_shared<Tensor>(out_dims, out_dtype, device);
  auto rstd = std::make_shared<Tensor>(std::vector<int64_t>{B, T, H},
                                       DataType::kFLOAT32, device);
  if (B == 0 || T == 0 || H == 0) {
    return {std::move(output), std::move(rstd)};
  }

  auto w_ref = weight->EnsureContiguous("RMSNormRotaryEmbeddingForward",
                                        FallbackReason::kUnadaptedOp);
  if (w_ref->Dtype() != DataType::kFLOAT32) {
    w_ref = std::make_shared<Tensor>(w_ref->To(DataType::kFLOAT32));
  }
  auto [f_ref, f_strides] = PrepareFreqsFloat32(
      freqs_cis, T, half_d, "RMSNormRotaryEmbeddingForward");
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  using FpTypes =
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16>;
  core::cuda::DispatchCudaFunc<FpTypes, FpTypes>(
      {x->Dtype(), out_dtype},
      [&]<typename Tx, typename Tout>() {
        LaunchRMSNormRotaryForward(static_cast<const Tx *>(x->DataPtr()),
                                   static_cast<const float *>(w_ref->DataPtr()),
                                   static_cast<const float *>(f_ref->DataPtr()),
                                   static_cast<Tout *>(output->DataPtr()),
                                   static_cast<float *>(rstd->DataPtr()), B, T,
                                   H, half_d, x->Strides(), f_strides, so_t,
                                   so_h, eps, rotary_interleaved, cuda_stream);
      },
      "CUDA RMSNormRotaryEmbeddingForward");
  CUDA_CHECK(cudaGetLastError());
  return {std::move(output), std::move(rstd)};
}

namespace {
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
RMSNormRotaryEmbeddingBackwardImpl(const std::shared_ptr<Tensor> &grad_output,
                                   const std::shared_ptr<Tensor> &x,
                                   const std::shared_ptr<Tensor> &weight,
                                   const std::shared_ptr<Tensor> &freqs_cis,
                                   const std::shared_ptr<Tensor> &rstd,
                                   bool rotary_interleaved,
                                   DataType grad_x_dtype,
                                   DataType grad_w_dtype) {
  const auto &dims = x->Dims();
  CHECK_EQ(dims.size(), 4U);
  CHECK(grad_output->Dims() == dims);
  const int64_t B = dims[0];
  const int64_t T = dims[1];
  const int64_t H = dims[2];
  const int64_t D = dims[3];
  CHECK_GE(D, 2);
  CHECK_EQ(D % 2, 0);
  CHECK_EQ(weight->Dims().size(), 1U);
  CHECK_EQ(weight->Dims()[0], D);
  const int64_t half_d = D / 2;
  const auto device = x->GetDevice();

  auto grad_x = std::make_shared<Tensor>(dims, grad_x_dtype, device);
  auto grad_weight =
      std::make_shared<Tensor>(std::vector<int64_t>{D}, grad_w_dtype, device);
  if (B == 0 || T == 0 || H == 0) {
    if (D > 0) {
      grad_weight->Fill(0.0f);
    }
    return {std::move(grad_x), std::move(grad_weight)};
  }

  auto w_ref = weight->EnsureContiguous("RMSNormRotaryEmbeddingBackward",
                                        FallbackReason::kUnadaptedOp);
  if (w_ref->Dtype() != DataType::kFLOAT32) {
    w_ref = std::make_shared<Tensor>(w_ref->To(DataType::kFLOAT32));
  }
  auto rstd_ref = rstd->EnsureContiguous("RMSNormRotaryEmbeddingBackward",
                                         FallbackReason::kUnadaptedOp);
  if (rstd_ref->Dtype() != DataType::kFLOAT32) {
    rstd_ref = std::make_shared<Tensor>(rstd_ref->To(DataType::kFLOAT32));
  }
  auto [f_ref, f_strides] = PrepareFreqsFloat32(
      freqs_cis, T, half_d, "RMSNormRotaryEmbeddingBackward");

  auto *guard_impl = infini_train::core::GetDeviceGuardImpl(device.type());
  auto *device_stream = guard_impl->GetStream(device);
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(device_stream)
          ->cuda_stream();
  const int max_bwd_blocks = GetMaxRopeNormBwdBlocks(device.index());

  // Normalize exotic mixed-precision combinations (e.g. bf16 + fp16) to FP32
  // so template instantiations stay bounded while standard paths are zero-copy.
  auto x_ref = x;
  auto g_ref = grad_output;
  auto gx_buf = grad_x;
  auto gw_buf = grad_weight;
  const DataType xd = x_ref->Dtype();
  const DataType gd = g_ref->Dtype();
  const bool fast_combo =
      (grad_x_dtype == DataType::kFLOAT32 &&
       (xd == gd || xd == DataType::kFLOAT32 || gd == DataType::kFLOAT32)) ||
      (grad_x_dtype == DataType::kBFLOAT16 && xd == DataType::kBFLOAT16 &&
       (gd == DataType::kBFLOAT16 || gd == DataType::kFLOAT32)) ||
      (grad_x_dtype == DataType::kFLOAT16 && xd == DataType::kFLOAT16 &&
       (gd == DataType::kFLOAT16 || gd == DataType::kFLOAT32));
  DataType run_out_x_dtype = grad_x_dtype;
  DataType run_out_w_dtype = grad_w_dtype;
  if (!fast_combo) {
    if (xd != DataType::kFLOAT32) {
      x_ref = std::make_shared<Tensor>(x_ref->To(DataType::kFLOAT32));
    }
    if (gd != DataType::kFLOAT32) {
      g_ref = std::make_shared<Tensor>(g_ref->To(DataType::kFLOAT32));
    }
    if (grad_x_dtype != DataType::kFLOAT32) {
      gx_buf = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
      run_out_x_dtype = DataType::kFLOAT32;
    }
  }
  if (run_out_w_dtype != DataType::kFLOAT32 &&
      run_out_w_dtype != run_out_x_dtype) {
    gw_buf = std::make_shared<Tensor>(std::vector<int64_t>{D},
                                      DataType::kFLOAT32, device);
    run_out_w_dtype = DataType::kFLOAT32;
  }

  auto run = [&]<typename Tx, typename Tg, typename TOutX>() {
    if (run_out_w_dtype == DataType::kFLOAT32) {
      LaunchRMSNormRotaryBackward<Tx, Tg, TOutX, float>(
          static_cast<const Tg *>(g_ref->DataPtr()),
          static_cast<const Tx *>(x_ref->DataPtr()),
          static_cast<const float *>(w_ref->DataPtr()),
          static_cast<const float *>(f_ref->DataPtr()),
          static_cast<const float *>(rstd_ref->DataPtr()),
          static_cast<TOutX *>(gx_buf->DataPtr()),
          static_cast<float *>(gw_buf->DataPtr()), B, T, H, half_d,
          g_ref->Strides(), x_ref->Strides(), f_strides, rotary_interleaved,
          max_bwd_blocks, guard_impl, device_stream, cuda_stream);
    } else {
      LaunchRMSNormRotaryBackward<Tx, Tg, TOutX, TOutX>(
          static_cast<const Tg *>(g_ref->DataPtr()),
          static_cast<const Tx *>(x_ref->DataPtr()),
          static_cast<const float *>(w_ref->DataPtr()),
          static_cast<const float *>(f_ref->DataPtr()),
          static_cast<const float *>(rstd_ref->DataPtr()),
          static_cast<TOutX *>(gx_buf->DataPtr()),
          static_cast<TOutX *>(gw_buf->DataPtr()), B, T, H, half_d,
          g_ref->Strides(), x_ref->Strides(), f_strides, rotary_interleaved,
          max_bwd_blocks, guard_impl, device_stream, cuda_stream);
    }
  };
  const DataType rxd = x_ref->Dtype();
  const DataType rgd = g_ref->Dtype();
  if (run_out_x_dtype == DataType::kFLOAT32) {
    if (rxd == DataType::kFLOAT32 && rgd == DataType::kFLOAT32) {
      run.template operator()<float, float, float>();
    } else if (rxd == DataType::kBFLOAT16 && rgd == DataType::kFLOAT32) {
      run.template operator()<nv_bfloat16, float, float>();
    } else if (rxd == DataType::kFLOAT32 && rgd == DataType::kBFLOAT16) {
      run.template operator()<float, nv_bfloat16, float>();
    } else if (rxd == DataType::kBFLOAT16 && rgd == DataType::kBFLOAT16) {
      run.template operator()<nv_bfloat16, nv_bfloat16, float>();
    } else if (rxd == DataType::kFLOAT16 && rgd == DataType::kFLOAT32) {
      run.template operator()<half, float, float>();
    } else if (rxd == DataType::kFLOAT32 && rgd == DataType::kFLOAT16) {
      run.template operator()<float, half, float>();
    } else if (rxd == DataType::kFLOAT16 && rgd == DataType::kFLOAT16) {
      run.template operator()<half, half, float>();
    } else {
      LOG(FATAL) << "CUDA RMSNormRotaryEmbeddingBackward: unsupported dtype";
    }
  } else if (run_out_x_dtype == DataType::kBFLOAT16) {
    if (rgd == DataType::kBFLOAT16) {
      run.template operator()<nv_bfloat16, nv_bfloat16, nv_bfloat16>();
    } else {
      run.template operator()<nv_bfloat16, float, nv_bfloat16>();
    }
  } else if (run_out_x_dtype == DataType::kFLOAT16) {
    if (rgd == DataType::kFLOAT16) {
      run.template operator()<half, half, half>();
    } else {
      run.template operator()<half, float, half>();
    }
  } else {
    LOG(FATAL) << "CUDA RMSNormRotaryEmbeddingBackward: unsupported out dtype";
  }
  CUDA_CHECK(cudaGetLastError());
  if (gx_buf.get() != grad_x.get()) {
    grad_x = std::make_shared<Tensor>(gx_buf->To(grad_x_dtype));
  }
  if (gw_buf.get() != grad_weight.get()) {
    grad_weight = std::make_shared<Tensor>(gw_buf->To(grad_w_dtype));
  }
  return {std::move(grad_x), std::move(grad_weight)};
}
}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
RMSNormRotaryEmbeddingBackward(const std::shared_ptr<Tensor> &grad_output,
                               const std::shared_ptr<Tensor> &x,
                               const std::shared_ptr<Tensor> &weight,
                               const std::shared_ptr<Tensor> &freqs_cis,
                               const std::shared_ptr<Tensor> &rstd,
                               bool rotary_interleaved, DataType grad_dtype) {
  return RMSNormRotaryEmbeddingBackwardImpl(grad_output, x, weight, freqs_cis,
                                            rstd, rotary_interleaved,
                                            grad_dtype, grad_dtype);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
RMSNormRotaryEmbeddingBackwardWithDtype(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &x, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &freqs_cis,
    const std::shared_ptr<Tensor> &rstd, bool rotary_interleaved,
    DataType grad_x_dtype, DataType grad_w_dtype) {
  return RMSNormRotaryEmbeddingBackwardImpl(grad_output, x, weight, freqs_cis,
                                            rstd, rotary_interleaved,
                                            grad_x_dtype, grad_w_dtype);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ROPE_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ROPE_KERNEL(RotaryEmbeddingForward)
REGISTER_CUDA_ROPE_KERNEL(RotaryEmbeddingForwardWithOptions)
REGISTER_CUDA_ROPE_KERNEL(RotaryEmbeddingBackward)
REGISTER_CUDA_ROPE_KERNEL(RMSNormRotaryEmbeddingForward)
REGISTER_CUDA_ROPE_KERNEL(RMSNormRotaryEmbeddingBackward)
REGISTER_CUDA_ROPE_KERNEL(RMSNormRotaryEmbeddingBackwardWithDtype)

#undef REGISTER_CUDA_ROPE_KERNEL
