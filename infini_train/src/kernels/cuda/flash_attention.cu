#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if defined(__HPCC__)
#include <mma.h>
#endif

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#if defined(__HPCC__)

namespace infini_train::kernels::cuda {
namespace {

using namespace nvcuda;
static constexpr float kLog2e = 1.44269504088896340736f;

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 16ULL) == 0ULL;
}

__device__ __forceinline__ float ShflXor64(float v, int mask) {
  return __shfl_xor_sync(0xffffffffffffffffULL, v, mask, 64);
}

__device__ __forceinline__ float ShflMax4(float v) {
  v = fmaxf(v, ShflXor64(v, 16));
  v = fmaxf(v, ShflXor64(v, 32));
  return v;
}

__device__ __forceinline__ float ShflSum4(float v) {
  v += ShflXor64(v, 16);
  v += ShflXor64(v, 32);
  return v;
}

// HPCC 16x16x16 BF16 accumulator and matrix_b col_major share identical
// per-lane element coordinates: row = (lane >> 4) * 4 + i, col = lane & 15.
__device__ __forceinline__ void Pack4Bf16ToFrag(
    const float v[4],
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
        &fb) {
  __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v[0], v[1]));
  __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v[2], v[3]));
  uint32_t u[2];
  memcpy(&u[0], &b0, 4);
  memcpy(&u[1], &b1, 4);
  memcpy(&fb.x, u, 8);
}

__device__ __forceinline__ void StoreFragCSmemBf16(
    const wmma::fragment<wmma::accumulator, 16, 16, 16, float> &fc,
    __nv_bfloat16 *smem, int ld, int r_local0, int d0, int lane, float scale) {
  const int r = r_local0 + (lane & 15);
  const int c = d0 + ((lane >> 4) << 2);
  __nv_bfloat162 b0 =
      __float22bfloat162_rn(make_float2(fc.x[0] * scale, fc.x[1] * scale));
  __nv_bfloat162 b1 =
      __float22bfloat162_rn(make_float2(fc.x[2] * scale, fc.x[3] * scale));
  uint32_t u[2];
  memcpy(&u[0], &b0, 4);
  memcpy(&u[1], &b1, 4);
  uint64_t val;
  memcpy(&val, u, 8);
  *reinterpret_cast<uint64_t *>(smem + r * ld + c) = val;
}

template <int R, int D, int LD_S, int NT>
__device__ __forceinline__ void LoadTileRm(const __nv_bfloat16 *__restrict__ b,
                                           int64_t st, int T, int r0,
                                           __nv_bfloat16 *__restrict__ smem) {
  constexpr int kDvCnt = D / 8;
  constexpr int kTotal = R * kDvCnt;
#pragma unroll
  for (int idx = threadIdx.x; idx < kTotal; idx += NT) {
    const int r = idx / kDvCnt;
    const int dv = idx - r * kDvCnt;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r0 + r < T) {
      v = *reinterpret_cast<const uint4 *>(
          b + static_cast<int64_t>(r0 + r) * st + dv * 8);
    }
    *reinterpret_cast<uint4 *>(smem + r * LD_S + dv * 8) = v;
  }
}

template <int R, int D, int LD_S, int NT>
__device__ __forceinline__ void StoreTileRm(
    const __nv_bfloat16 *__restrict__ smem, __nv_bfloat16 *__restrict__ b,
    int64_t st, int T, int r0) {
  constexpr int kDvCnt = D / 8;
  constexpr int kTotal = R * kDvCnt;
#pragma unroll
  for (int idx = threadIdx.x; idx < kTotal; idx += NT) {
    const int r = idx / kDvCnt;
    const int dv = idx - r * kDvCnt;
    if (r0 + r < T) {
      const uint4 v =
          *reinterpret_cast<const uint4 *>(smem + r * LD_S + dv * 8);
      *reinterpret_cast<uint4 *>(b + static_cast<int64_t>(r0 + r) * st +
                                 dv * 8) = v;
    }
  }
}

template <int D, int NWARPS, int BC, bool REUSE_SMEM>
__global__ __launch_bounds__(NWARPS * 64) void FA2FwdZeroSpKernel(
    const __nv_bfloat16 *__restrict__ Q, int64_t qsb, int64_t qst, int64_t qsh,
    const __nv_bfloat16 *__restrict__ K, int64_t ksb, int64_t kst, int64_t ksh,
    const __nv_bfloat16 *__restrict__ V, int64_t vsb, int64_t vst, int64_t vsh,
    __nv_bfloat16 *__restrict__ O, int64_t osb, int64_t ost, int64_t osh,
    float *__restrict__ LSE, int H, int G, int T, float scale) {
  constexpr int NT = NWARPS * 64;
  constexpr int BR = NWARPS * 16;
  constexpr int DT = D / 16;
  constexpr int KT = BC / 16;
  constexpr int LD = D + 8;

  constexpr int SZ_KV = REUSE_SMEM ? (BC * LD) : (2 * BC * LD);
  constexpr int SZ_STAGE = BR * LD;
  __shared__ __align__(16)
      __nv_bfloat16 smem[SZ_KV > SZ_STAGE ? SZ_KV : SZ_STAGE];
  __nv_bfloat16 *sK = smem;
  __nv_bfloat16 *sV = REUSE_SMEM ? smem : (smem + BC * LD);

  const int q_blk = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int kvh = h / G;
  const int wid = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;

  const int q_blk0 = q_blk * BR;
  const int q0 = q_blk0 + wid * 16;
  const int q_idx = q0 + (lane & 15);
  const int k_sub = (lane >> 4) << 2;

  const __nv_bfloat16 *Qb = Q + b * qsb + h * qsh;
  const __nv_bfloat16 *Kb = K + b * ksb + kvh * ksh;
  const __nv_bfloat16 *Vb = V + b * vsb + kvh * vsh;
  __nv_bfloat16 *Ob = O + b * osb + h * osh;

  LoadTileRm<BR, D, LD, NT>(Qb, qst, T, q_blk0, smem);
  __syncthreads();
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
      fq[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::load_matrix_sync(fq[dt], smem + (wid * 16) * LD + dt * 16, LD);
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> ot[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::fill_fragment(ot[dt], 0.0f);
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  const float sc_log2 = scale * kLog2e;
  const int k_end = min(T, q_blk0 + BR);
  const int q_warp_max = q0 + 15;
  const int k_lim = min(T - 1, q_idx);

  for (int k0 = 0; k0 < k_end; k0 += BC) {
    LoadTileRm<BC, D, LD, NT>(Kb, kst, T, k0, sK);
    if constexpr (!REUSE_SMEM) {
      LoadTileRm<BC, D, LD, NT>(Vb, vst, T, k0, sV);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> st[KT];
    const bool warp_active = (k0 <= q_warp_max);
    if (warp_active) {
#pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
        if (k0 + kt * 16 <= q_warp_max) {
          wmma::fill_fragment(st[kt], 0.0f);
#pragma unroll
          for (int dt = 0; dt < DT; ++dt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                           wmma::row_major>
                fk;
            wmma::load_matrix_sync(fk, sK + (kt * 16) * LD + dt * 16, LD);
            wmma::mma_sync(st[kt], fk, fq[dt], st[kt]);
          }
        }
      }
    }

    if constexpr (REUSE_SMEM) {
      __syncthreads();
      LoadTileRm<BC, D, LD, NT>(Vb, vst, T, k0, sV);
      __syncthreads();
    }

    if (warp_active) {
      float m_new = m_i;
      const bool need_mask = (k0 + BC > q0) || (k0 + BC > T);
#pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
        if (k0 + kt * 16 <= q_warp_max) {
          const int kb = k0 + kt * 16 + k_sub;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (need_mask && (kb + i > k_lim)) {
              st[kt].x[i] = -1e30f;
            } else {
              m_new = fmaxf(m_new, st[kt].x[i]);
            }
          }
        }
      }
      m_new = ShflMax4(m_new);

      if (k0 > 0) {
        const float alpha = exp2f((m_i - m_new) * sc_log2);
        l_i *= alpha;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            ot[dt].x[i] *= alpha;
          }
        }
      }
      m_i = m_new;

      float l_blk = 0.0f;
#pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
        if (k0 + kt * 16 <= q_warp_max) {
          const int kb = k0 + kt * 16 + k_sub;
          float pv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (need_mask && (kb + i > k_lim)) {
              pv[i] = 0.0f;
            } else {
              pv[i] = exp2f((st[kt].x[i] - m_new) * sc_log2);
            }
            l_blk += pv[i];
          }
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                         wmma::col_major>
              fp;
          Pack4Bf16ToFrag(pv, fp);
#pragma unroll
          for (int dt = 0; dt < DT; ++dt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                           wmma::col_major>
                fv;
            wmma::load_matrix_sync(fv, sV + (kt * 16) * LD + dt * 16, LD);
            wmma::mma_sync(ot[dt], fv, fp, ot[dt]);
          }
        }
      }
      l_i += ShflSum4(l_blk);
    }
    __syncthreads();
  }

  const float inv_l = (q_idx < T && l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    StoreFragCSmemBf16(ot[dt], smem, LD, wid * 16, dt * 16, lane, inv_l);
  }
  __syncthreads();
  StoreTileRm<BR, D, LD, NT>(smem, Ob, ost, T, q_blk0);
  if (LSE && q_idx < T && (lane < 16)) {
    LSE[(static_cast<int64_t>(b) * H + h) * T + q_idx] =
        m_i * sc_log2 + log2f(l_i);
  }
}

template <int D, int NWARPS, int BC>
__global__ __launch_bounds__(NWARPS * 64) void FA2BwdDqZeroSpKernel(
    const __nv_bfloat16 *__restrict__ Q, int64_t qsb, int64_t qst, int64_t qsh,
    const __nv_bfloat16 *__restrict__ K, int64_t ksb, int64_t kst, int64_t ksh,
    const __nv_bfloat16 *__restrict__ V, int64_t vsb, int64_t vst, int64_t vsh,
    const __nv_bfloat16 *__restrict__ O, int64_t osb, int64_t ost, int64_t osh,
    const __nv_bfloat16 *__restrict__ dO, int64_t dosb, int64_t dost,
    int64_t dosh, const float *__restrict__ LSE, float *__restrict__ Dvec,
    __nv_bfloat16 *__restrict__ dQ, int64_t dqsb, int64_t dqst, int64_t dqsh,
    int H, int G, int T, float scale) {
  constexpr int NT = NWARPS * 64;
  constexpr int BR = NWARPS * 16;
  constexpr int DT = D / 16;
  constexpr int KT = BC / 16;
  constexpr int LD = D + 8;

  constexpr int SZ_KV = 2 * BC * LD;
  constexpr int SZ_STAGE = BR * LD;
  __shared__ __align__(16)
      __nv_bfloat16 smem[SZ_KV > SZ_STAGE ? SZ_KV : SZ_STAGE];
  __nv_bfloat16 *sK = smem;
  __nv_bfloat16 *sV = smem + BC * LD;

  const int q_blk = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int kvh = h / G;
  const int wid = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;

  const int q_blk0 = q_blk * BR;
  const int q0 = q_blk0 + wid * 16;
  const int q_idx = q0 + (lane & 15);
  const int k_sub = (lane >> 4) << 2;

  const __nv_bfloat16 *Qb = Q + b * qsb + h * qsh;
  const __nv_bfloat16 *dOb = dO + b * dosb + h * dosh;
  const __nv_bfloat16 *Ob = O + b * osb + h * osh;
  const __nv_bfloat16 *Kb = K + b * ksb + kvh * ksh;
  const __nv_bfloat16 *Vb = V + b * vsb + kvh * vsh;
  __nv_bfloat16 *dQb = dQ + b * dqsb + h * dqsh;

  LoadTileRm<BR, D, LD, NT>(Qb, qst, T, q_blk0, smem);
  __syncthreads();
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
      fq[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::load_matrix_sync(fq[dt], smem + (wid * 16) * LD + dt * 16, LD);
  }
  __syncthreads();

  LoadTileRm<BR, D, LD, NT>(dOb, dost, T, q_blk0, smem);
  __syncthreads();
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
      fdo[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::load_matrix_sync(fdo[dt], smem + (wid * 16) * LD + dt * 16, LD);
  }
  __syncthreads();

  LoadTileRm<BR, D, LD, NT>(Ob, ost, T, q_blk0, smem);
  __syncthreads();
  float dv_sum = 0.0f;
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    const int r = wid * 16 + (lane & 15);
    const int c = dt * 16 + k_sub;
    const uint64_t ov = *reinterpret_cast<const uint64_t *>(smem + r * LD + c);
    uint64_t dov;
    memcpy(&dov, &fdo[dt].x, 8);
    __nv_bfloat162 o0, o1, d0, d1;
    memcpy(&o0, &ov, 4);
    memcpy(&o1, reinterpret_cast<const char *>(&ov) + 4, 4);
    memcpy(&d0, &dov, 4);
    memcpy(&d1, reinterpret_cast<const char *>(&dov) + 4, 4);
    const float2 fo0 = __bfloat1622float2(o0);
    const float2 fo1 = __bfloat1622float2(o1);
    const float2 fd0 = __bfloat1622float2(d0);
    const float2 fd1 = __bfloat1622float2(d1);
    dv_sum += fo0.x * fd0.x + fo0.y * fd0.y + fo1.x * fd1.x + fo1.y * fd1.y;
  }
  __syncthreads();

  const float Di = ShflSum4(dv_sum);
  const float lse_i =
      (q_idx < T) ? LSE[(static_cast<int64_t>(b) * H + h) * T + q_idx] : 0.0f;
  if (q_idx < T && lane < 16) {
    Dvec[(static_cast<int64_t>(b) * H + h) * T + q_idx] = Di;
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> dqt[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::fill_fragment(dqt[dt], 0.0f);
  }

  const float sc_log2 = scale * kLog2e;
  const int k_end = min(T, q_blk0 + BR);
  const int q_warp_max = q0 + 15;
  const int k_lim = min(T - 1, q_idx);

  for (int k0 = 0; k0 < k_end; k0 += BC) {
    LoadTileRm<BC, D, LD, NT>(Kb, kst, T, k0, sK);
    LoadTileRm<BC, D, LD, NT>(Vb, vst, T, k0, sV);
    __syncthreads();

    if (k0 <= q_warp_max) {
      const bool need_mask = (k0 + BC > q0) || (k0 + BC > T);
#pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
        if (k0 + kt * 16 <= q_warp_max) {
          wmma::fragment<wmma::accumulator, 16, 16, 16, float> st, dpt;
          wmma::fill_fragment(st, 0.0f);
          wmma::fill_fragment(dpt, 0.0f);
#pragma unroll
          for (int dt = 0; dt < DT; ++dt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                           wmma::row_major>
                fk, fv;
            wmma::load_matrix_sync(fk, sK + (kt * 16) * LD + dt * 16, LD);
            wmma::mma_sync(st, fk, fq[dt], st);
            wmma::load_matrix_sync(fv, sV + (kt * 16) * LD + dt * 16, LD);
            wmma::mma_sync(dpt, fv, fdo[dt], dpt);
          }
          const int kb = k0 + kt * 16 + k_sub;
          float dsv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (need_mask && (kb + i > k_lim)) {
              dsv[i] = 0.0f;
            } else {
              dsv[i] = exp2f(st.x[i] * sc_log2 - lse_i) * (dpt.x[i] - Di);
            }
          }
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                         wmma::col_major>
              fds;
          Pack4Bf16ToFrag(dsv, fds);
#pragma unroll
          for (int dt = 0; dt < DT; ++dt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                           wmma::col_major>
                fkt;
            wmma::load_matrix_sync(fkt, sK + (kt * 16) * LD + dt * 16, LD);
            wmma::mma_sync(dqt[dt], fkt, fds, dqt[dt]);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    StoreFragCSmemBf16(dqt[dt], smem, LD, wid * 16, dt * 16, lane, scale);
  }
  __syncthreads();
  StoreTileRm<BR, D, LD, NT>(smem, dQb, dqst, T, q_blk0);
}

template <int D, int NWARPS, int BR>
__global__ __launch_bounds__(NWARPS * 64) void FA2BwdDkvZeroSpKernel(
    const __nv_bfloat16 *__restrict__ Q, int64_t qsb, int64_t qst, int64_t qsh,
    const __nv_bfloat16 *__restrict__ K, int64_t ksb, int64_t kst, int64_t ksh,
    const __nv_bfloat16 *__restrict__ V, int64_t vsb, int64_t vst, int64_t vsh,
    const __nv_bfloat16 *__restrict__ dO, int64_t dosb, int64_t dost,
    int64_t dosh, const float *__restrict__ LSE, const float *__restrict__ Dvec,
    __nv_bfloat16 *__restrict__ dK, int64_t dksb, int64_t dkst, int64_t dksh,
    __nv_bfloat16 *__restrict__ dV, int64_t dvsb, int64_t dvst, int64_t dvsh,
    int H, int G, int T, float scale) {
  constexpr int NT = NWARPS * 64;
  constexpr int BC = NWARPS * 16;
  constexpr int DT = D / 16;
  constexpr int QT = BR / 16;
  constexpr int LD = D + 8;

  constexpr int SZ_Q = 2 * BR * LD;
  constexpr int SZ_STAGE = BC * LD;
  __shared__ __align__(16)
      __nv_bfloat16 smem[SZ_Q > SZ_STAGE ? SZ_Q : SZ_STAGE];
  __nv_bfloat16 *sQ = smem;
  __nv_bfloat16 *sdO = smem + BR * LD;
  __shared__ float sLSE[BR];
  __shared__ float sD[BR];

  const int k_blk = blockIdx.x;
  const int kvh = blockIdx.y;
  const int b = blockIdx.z;
  const int wid = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;

  const int k_blk0 = k_blk * BC;
  const int k0 = k_blk0 + wid * 16;
  const int k_idx = k0 + (lane & 15);
  const int q_sub = (lane >> 4) << 2;

  const __nv_bfloat16 *Kb = K + b * ksb + kvh * ksh;
  const __nv_bfloat16 *Vb = V + b * vsb + kvh * vsh;
  __nv_bfloat16 *dKb = dK + b * dksb + kvh * dksh;
  __nv_bfloat16 *dVb = dV + b * dvsb + kvh * dvsh;

  LoadTileRm<BC, D, LD, NT>(Kb, kst, T, k_blk0, smem);
  __syncthreads();
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
      fk[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::load_matrix_sync(fk[dt], smem + (wid * 16) * LD + dt * 16, LD);
  }
  __syncthreads();

  LoadTileRm<BC, D, LD, NT>(Vb, vst, T, k_blk0, smem);
  __syncthreads();
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
      fv[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::load_matrix_sync(fv[dt], smem + (wid * 16) * LD + dt * 16, LD);
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> dkt[DT];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> dvt[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::fill_fragment(dkt[dt], 0.0f);
    wmma::fill_fragment(dvt[dt], 0.0f);
  }

  const float sc_log2 = scale * kLog2e;
  const int q_start = (k_blk0 / BR) * BR;
  const int h0 = kvh * G;

  for (int g = 0; g < G; ++g) {
    const int h = h0 + g;
    const __nv_bfloat16 *Qb = Q + b * qsb + h * qsh;
    const __nv_bfloat16 *dOb = dO + b * dosb + h * dosh;
    const float *lse_b = LSE + (static_cast<int64_t>(b) * H + h) * T;
    const float *d_b = Dvec + (static_cast<int64_t>(b) * H + h) * T;

    for (int q0 = q_start; q0 < T; q0 += BR) {
      LoadTileRm<BR, D, LD, NT>(Qb, qst, T, q0, sQ);
      LoadTileRm<BR, D, LD, NT>(dOb, dost, T, q0, sdO);
      if (threadIdx.x < BR) {
        const int qi = q0 + threadIdx.x;
        sLSE[threadIdx.x] = (qi < T) ? lse_b[qi] : 0.0f;
        sD[threadIdx.x] = (qi < T) ? d_b[qi] : 0.0f;
      }
      __syncthreads();

      if (q0 + BR > k0) {
        const bool need_mask = (q0 < k0 + 16) || (q0 + BR > T);
#pragma unroll
        for (int qt = 0; qt < QT; ++qt) {
          if (q0 + qt * 16 + 15 >= k0) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc, dp_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            wmma::fill_fragment(dp_acc, 0.0f);
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
              wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                             wmma::row_major>
                  fq, fdo;
              wmma::load_matrix_sync(fq, sQ + (qt * 16) * LD + dt * 16, LD);
              wmma::mma_sync(s_acc, fq, fk[dt], s_acc);
              wmma::load_matrix_sync(fdo, sdO + (qt * 16) * LD + dt * 16, LD);
              wmma::mma_sync(dp_acc, fdo, fv[dt], dp_acc);
            }
            const int qr_local = qt * 16 + q_sub;
            const int qb = q0 + qr_local;
            float pv[4], dsv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int qi = qb + i;
              if (need_mask && (qi < k_idx || qi >= T)) {
                pv[i] = 0.0f;
                dsv[i] = 0.0f;
              } else {
                const float p =
                    exp2f(s_acc.x[i] * sc_log2 - sLSE[qr_local + i]);
                pv[i] = p;
                dsv[i] = p * (dp_acc.x[i] - sD[qr_local + i]);
              }
            }
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                           wmma::col_major>
                fp, fds;
            Pack4Bf16ToFrag(pv, fp);
            Pack4Bf16ToFrag(dsv, fds);
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
              wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                             wmma::col_major>
                  fdot, fqt;
              wmma::load_matrix_sync(fdot, sdO + (qt * 16) * LD + dt * 16, LD);
              wmma::mma_sync(dvt[dt], fdot, fp, dvt[dt]);
              wmma::load_matrix_sync(fqt, sQ + (qt * 16) * LD + dt * 16, LD);
              wmma::mma_sync(dkt[dt], fqt, fds, dkt[dt]);
            }
          }
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    StoreFragCSmemBf16(dkt[dt], smem, LD, wid * 16, dt * 16, lane, scale);
  }
  __syncthreads();
  StoreTileRm<BC, D, LD, NT>(smem, dKb, dkst, T, k_blk0);
  __syncthreads();

#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    StoreFragCSmemBf16(dvt[dt], smem, LD, wid * 16, dt * 16, lane, 1.0f);
  }
  __syncthreads();
  StoreTileRm<BC, D, LD, NT>(smem, dVb, dvst, T, k_blk0);
}

template <int D, bool REUSE_SMEM = true>
__global__ void __launch_bounds__(256) FA2FwdSingleTileKernel(
    const __nv_bfloat16 *__restrict__ Q, int64_t qsb, int64_t qst, int64_t qsh,
    const __nv_bfloat16 *__restrict__ K, int64_t ksb, int64_t kst, int64_t ksh,
    const __nv_bfloat16 *__restrict__ V, int64_t vsb, int64_t vst, int64_t vsh,
    __nv_bfloat16 *__restrict__ O, int64_t osb, int64_t ost, int64_t osh,
    float *__restrict__ LSE, int H, int G, int T, float scale) {
  constexpr int NT = 256;
  constexpr int BR = 64;
  constexpr int BC = 64;
  constexpr int DT = D / 16;
  constexpr int LD = D + 8;
  constexpr int SZ = REUSE_SMEM ? (BC * LD) : (2 * BC * LD);
  __shared__ __align__(16) __nv_bfloat16 smem[SZ];
  __nv_bfloat16 *sK = smem;
  __nv_bfloat16 *sV = REUSE_SMEM ? smem : (smem + BC * LD);

  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int kvh = h / G;
  const int wid = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int q0 = wid * 16;
  const int q_idx = q0 + (lane & 15);
  const int k_sub = (lane >> 4) << 2;

  const __nv_bfloat16 *Qb = Q + b * qsb + h * qsh;
  const __nv_bfloat16 *Kb = K + b * ksb + kvh * ksh;
  const __nv_bfloat16 *Vb = V + b * vsb + kvh * vsh;
  __nv_bfloat16 *Ob = O + b * osb + h * osh;

  LoadTileRm<BR, D, LD, NT>(Qb, qst, T, 0, smem);
  __syncthreads();
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
      fq[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::load_matrix_sync(fq[dt], smem + q0 * LD + dt * 16, LD);
  }
  __syncthreads();

  LoadTileRm<BC, D, LD, NT>(Kb, kst, T, 0, sK);
  if constexpr (!REUSE_SMEM) {
    LoadTileRm<BC, D, LD, NT>(Vb, vst, T, 0, sV);
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> st[4];
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    if (kt <= wid) {
      wmma::fill_fragment(st[kt], 0.0f);
#pragma unroll
      for (int dt = 0; dt < DT; ++dt) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                       wmma::row_major>
            fk;
        wmma::load_matrix_sync(fk, sK + (kt * 16) * LD + dt * 16, LD);
        wmma::mma_sync(st[kt], fk, fq[dt], st[kt]);
      }
    }
  }
  if constexpr (REUSE_SMEM) {
    __syncthreads();
    LoadTileRm<BC, D, LD, NT>(Vb, vst, T, 0, sV);
    __syncthreads();
  }

  const float sc_log2 = scale * kLog2e;
  const int k_lim = min(T - 1, q_idx);
  float m_new = -1e30f;
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    if (kt <= wid) {
      const int kb = kt * 16 + k_sub;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (kb + i > k_lim) {
          st[kt].x[i] = -1e30f;
        } else {
          m_new = fmaxf(m_new, st[kt].x[i]);
        }
      }
    }
  }
  m_new = ShflMax4(m_new);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> ot[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::fill_fragment(ot[dt], 0.0f);
  }
  float l_blk = 0.0f;
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    if (kt <= wid) {
      const int kb = kt * 16 + k_sub;
      float pv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (kb + i > k_lim) {
          pv[i] = 0.0f;
        } else {
          pv[i] = exp2f((st[kt].x[i] - m_new) * sc_log2);
        }
        l_blk += pv[i];
      }
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
          fp;
      Pack4Bf16ToFrag(pv, fp);
#pragma unroll
      for (int dt = 0; dt < DT; ++dt) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                       wmma::col_major>
            fv;
        wmma::load_matrix_sync(fv, sV + (kt * 16) * LD + dt * 16, LD);
        wmma::mma_sync(ot[dt], fv, fp, ot[dt]);
      }
    }
  }
  const float l_i = ShflSum4(l_blk);
  __syncthreads();

  const float inv_l = (q_idx < T && l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    StoreFragCSmemBf16(ot[dt], smem, LD, q0, dt * 16, lane, inv_l);
  }
  __syncthreads();
  StoreTileRm<BR, D, LD, NT>(smem, Ob, ost, T, 0);
  if (LSE && q_idx < T && lane < 16) {
    LSE[(static_cast<int64_t>(b) * H + h) * T + q_idx] =
        m_new * sc_log2 + log2f(l_i);
  }
}

template <int D>
__global__ void __launch_bounds__(256) FA2BwdFusedShortKernel(
    const __nv_bfloat16 *__restrict__ Q, int64_t qsb, int64_t qst, int64_t qsh,
    const __nv_bfloat16 *__restrict__ K, int64_t ksb, int64_t kst, int64_t ksh,
    const __nv_bfloat16 *__restrict__ V, int64_t vsb, int64_t vst, int64_t vsh,
    const __nv_bfloat16 *__restrict__ O, int64_t osb, int64_t ost, int64_t osh,
    const __nv_bfloat16 *__restrict__ dO, int64_t dosb, int64_t dost,
    int64_t dosh, const float *__restrict__ LSE, __nv_bfloat16 *__restrict__ dQ,
    int64_t dqsb, int64_t dqst, int64_t dqsh, __nv_bfloat16 *__restrict__ dK,
    int64_t dksb, int64_t dkst, int64_t dksh, __nv_bfloat16 *__restrict__ dV,
    int64_t dvsb, int64_t dvst, int64_t dvsh, int H, int G, int T,
    float scale) {
  constexpr int NT = 256;
  constexpr int BR = 64;
  constexpr int BC = 64;
  constexpr int DT = D / 16;
  constexpr int LD = D + 8;
  constexpr int LD_DS = 72;
  __shared__ __align__(16) __nv_bfloat16 sQ[BR * LD];
  __shared__ __align__(16) __nv_bfloat16 sdO[BR * LD];
  __shared__ __align__(16) __nv_bfloat16 sdS[BC * LD_DS];
  __shared__ float sLSE[BR];
  __shared__ float sD[BR];

  const int kvh = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;

  const int k0 = wid * 16;
  const int k_idx = k0 + (lane & 15);
  const int sub = (lane >> 4) << 2;

  const __nv_bfloat16 *Kb = K + b * ksb + kvh * ksh;
  const __nv_bfloat16 *Vb = V + b * vsb + kvh * vsh;
  __nv_bfloat16 *dKb = dK + b * dksb + kvh * dksh;
  __nv_bfloat16 *dVb = dV + b * dvsb + kvh * dvsh;

  LoadTileRm<BC, D, LD, NT>(Kb, kst, T, 0, sQ);
  LoadTileRm<BC, D, LD, NT>(Vb, vst, T, 0, sdO);
  __syncthreads();

  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
      fk[DT];
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>
      fv[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::load_matrix_sync(fk[dt], sQ + k0 * LD + dt * 16, LD);
    wmma::load_matrix_sync(fv[dt], sdO + k0 * LD + dt * 16, LD);
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> dkt[DT];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> dvt[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    wmma::fill_fragment(dkt[dt], 0.0f);
    wmma::fill_fragment(dvt[dt], 0.0f);
  }

  const float sc_log2 = scale * kLog2e;
  const int h0 = kvh * G;

  for (int g = 0; g < G; ++g) {
    const int h = h0 + g;
    const __nv_bfloat16 *Qb = Q + b * qsb + h * qsh;
    const __nv_bfloat16 *Ob = O + b * osb + h * osh;
    const __nv_bfloat16 *dOb = dO + b * dosb + h * dosh;
    __nv_bfloat16 *dQb = dQ + b * dqsb + h * dqsh;
    const float *lse_b = LSE + (static_cast<int64_t>(b) * H + h) * T;

    LoadTileRm<BR, D, LD, NT>(Ob, ost, T, 0, sQ);
    LoadTileRm<BR, D, LD, NT>(dOb, dost, T, 0, sdO);
    if (tid < BR) {
      sLSE[tid] = (tid < T) ? lse_b[tid] : 0.0f;
    }
    __syncthreads();

    {
      const int r = tid >> 2;
      const int c_grp = tid & 3;
      float acc = 0.0f;
      if (r < T) {
        constexpr int kVecsPerThr = (D / 8) / 4;
#pragma unroll
        for (int v = 0; v < kVecsPerThr; ++v) {
          const int c = (c_grp * kVecsPerThr + v) * 8;
          const uint4 uo = *reinterpret_cast<const uint4 *>(sQ + r * LD + c);
          const uint4 ud = *reinterpret_cast<const uint4 *>(sdO + r * LD + c);
          __nv_bfloat162 o0, o1, o2, o3, d0, d1, d2, d3;
          memcpy(&o0, &uo.x, 4);
          memcpy(&o1, &uo.y, 4);
          memcpy(&o2, &uo.z, 4);
          memcpy(&o3, &uo.w, 4);
          memcpy(&d0, &ud.x, 4);
          memcpy(&d1, &ud.y, 4);
          memcpy(&d2, &ud.z, 4);
          memcpy(&d3, &ud.w, 4);
          const float2 fo0 = __bfloat1622float2(o0),
                       fd0 = __bfloat1622float2(d0);
          const float2 fo1 = __bfloat1622float2(o1),
                       fd1 = __bfloat1622float2(d1);
          const float2 fo2 = __bfloat1622float2(o2),
                       fd2 = __bfloat1622float2(d2);
          const float2 fo3 = __bfloat1622float2(o3),
                       fd3 = __bfloat1622float2(d3);
          acc += fo0.x * fd0.x + fo0.y * fd0.y + fo1.x * fd1.x + fo1.y * fd1.y +
                 fo2.x * fd2.x + fo2.y * fd2.y + fo3.x * fd3.x + fo3.y * fd3.y;
        }
      }
      acc += ShflXor64(acc, 1);
      acc += ShflXor64(acc, 2);
      if (c_grp == 0) {
        sD[r] = acc;
      }
    }
    __syncthreads();

    LoadTileRm<BR, D, LD, NT>(Qb, qst, T, 0, sQ);
    __syncthreads();

#pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
      if (qt >= wid) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc, dp_acc;
        wmma::fill_fragment(s_acc, 0.0f);
        wmma::fill_fragment(dp_acc, 0.0f);
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                         wmma::row_major>
              fq, fdo;
          wmma::load_matrix_sync(fq, sQ + (qt * 16) * LD + dt * 16, LD);
          wmma::mma_sync(s_acc, fq, fk[dt], s_acc);
          wmma::load_matrix_sync(fdo, sdO + (qt * 16) * LD + dt * 16, LD);
          wmma::mma_sync(dp_acc, fdo, fv[dt], dp_acc);
        }
        const int qr_local = qt * 16 + sub;
        const bool need_mask = (qt == wid) || (qt * 16 + 16 > T);
        float pv[4], dsv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int qi = qr_local + i;
          if (need_mask && (qi < k_idx || qi >= T)) {
            pv[i] = 0.0f;
            dsv[i] = 0.0f;
          } else {
            const float p = exp2f(s_acc.x[i] * sc_log2 - sLSE[qi]);
            pv[i] = p;
            dsv[i] = p * (dp_acc.x[i] - sD[qi]);
          }
        }
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                       wmma::col_major>
            fp, fds;
        Pack4Bf16ToFrag(pv, fp);
        Pack4Bf16ToFrag(dsv, fds);
        uint64_t dsv_u64;
        memcpy(&dsv_u64, &fds.x, 8);
        *reinterpret_cast<uint64_t *>(sdS + k_idx * LD_DS + qr_local) = dsv_u64;

#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                         wmma::col_major>
              fdot, fqt;
          wmma::load_matrix_sync(fdot, sdO + (qt * 16) * LD + dt * 16, LD);
          wmma::mma_sync(dvt[dt], fdot, fp, dvt[dt]);
          wmma::load_matrix_sync(fqt, sQ + (qt * 16) * LD + dt * 16, LD);
          wmma::mma_sync(dkt[dt], fqt, fds, dkt[dt]);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
      uint64_t kv_u64;
      memcpy(&kv_u64, &fk[dt].x, 8);
      *reinterpret_cast<uint64_t *>(sQ + k_idx * LD + dt * 16 + sub) = kv_u64;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dqt[DT];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
      wmma::fill_fragment(dqt[dt], 0.0f);
    }
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      if (kt <= wid) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16,
                       wmma::row_major>
            fds_b;
        wmma::load_matrix_sync(fds_b, sdS + (kt * 16) * LD_DS + wid * 16,
                               LD_DS);
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16,
                         wmma::col_major>
              fkt;
          wmma::load_matrix_sync(fkt, sQ + (kt * 16) * LD + dt * 16, LD);
          wmma::mma_sync(dqt[dt], fkt, fds_b, dqt[dt]);
        }
      }
    }
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
      StoreFragCSmemBf16(dqt[dt], sdO, LD, wid * 16, dt * 16, lane, scale);
    }
    __syncthreads();
    StoreTileRm<BR, D, LD, NT>(sdO, dQb, dqst, T, 0);
    __syncthreads();
  }

#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    StoreFragCSmemBf16(dkt[dt], sQ, LD, wid * 16, dt * 16, lane, scale);
    StoreFragCSmemBf16(dvt[dt], sdO, LD, wid * 16, dt * 16, lane, 1.0f);
  }
  __syncthreads();
  StoreTileRm<BC, D, LD, NT>(sQ, dKb, dkst, T, 0);
  StoreTileRm<BC, D, LD, NT>(sdO, dVb, dvst, T, 0);
}

void LaunchFA2Fwd(const __nv_bfloat16 *q, int64_t qsb, int64_t qst, int64_t qsh,
                  const __nv_bfloat16 *k, int64_t ksb, int64_t kst, int64_t ksh,
                  const __nv_bfloat16 *v, int64_t vsb, int64_t vst, int64_t vsh,
                  __nv_bfloat16 *o, int64_t osb, int64_t ost, int64_t osh,
                  float *lse, int B, int H, int KV, int T, int D, float scale,
                  cudaStream_t stream) {
  const int G = H / KV;
  if (T <= 64) {
    const dim3 grid_short(static_cast<unsigned int>(H),
                          static_cast<unsigned int>(B));
    if (D == 64) {
      FA2FwdSingleTileKernel<64, true><<<grid_short, 256, 0, stream>>>(
          q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost,
          osh, lse, H, G, T, scale);
    } else {
      CHECK_EQ(D, 128);
      FA2FwdSingleTileKernel<128, true><<<grid_short, 256, 0, stream>>>(
          q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost,
          osh, lse, H, G, T, scale);
    }
    return;
  }
  const dim3 grid(static_cast<unsigned int>((T + 63) / 64),
                  static_cast<unsigned int>(H), static_cast<unsigned int>(B));
  if (D == 64) {
    if (G >= 4) {
      FA2FwdZeroSpKernel<64, 4, 64, true><<<grid, 256, 0, stream>>>(
          q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost,
          osh, lse, H, G, T, scale);
    } else {
      FA2FwdZeroSpKernel<64, 4, 64, false><<<grid, 256, 0, stream>>>(
          q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost,
          osh, lse, H, G, T, scale);
    }
  } else {
    CHECK_EQ(D, 128);
    FA2FwdZeroSpKernel<128, 4, 32, false><<<grid, 256, 0, stream>>>(
        q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost, osh,
        lse, H, G, T, scale);
  }
}

void LaunchFA2Bwd(const __nv_bfloat16 *q, int64_t qsb, int64_t qst, int64_t qsh,
                  const __nv_bfloat16 *k, int64_t ksb, int64_t kst, int64_t ksh,
                  const __nv_bfloat16 *v, int64_t vsb, int64_t vst, int64_t vsh,
                  const __nv_bfloat16 *o, int64_t osb, int64_t ost, int64_t osh,
                  const __nv_bfloat16 *dout, int64_t dosb, int64_t dost,
                  int64_t dosh, const float *lse, float *dvec,
                  __nv_bfloat16 *dq, int64_t dqsb, int64_t dqst, int64_t dqsh,
                  __nv_bfloat16 *dk, int64_t dksb, int64_t dkst, int64_t dksh,
                  __nv_bfloat16 *dv, int64_t dvsb, int64_t dvst, int64_t dvsh,
                  int B, int H, int KV, int T, int D, float scale,
                  cudaStream_t stream) {
  const int G = H / KV;
  if (T <= 64) {
    const dim3 grid_short(static_cast<unsigned int>(KV),
                          static_cast<unsigned int>(B));
    if (D == 64) {
      FA2BwdFusedShortKernel<64><<<grid_short, 256, 0, stream>>>(
          q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost,
          osh, dout, dosb, dost, dosh, lse, dq, dqsb, dqst, dqsh, dk, dksb,
          dkst, dksh, dv, dvsb, dvst, dvsh, H, G, T, scale);
    } else {
      CHECK_EQ(D, 128);
      FA2BwdFusedShortKernel<128><<<grid_short, 256, 0, stream>>>(
          q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost,
          osh, dout, dosb, dost, dosh, lse, dq, dqsb, dqst, dqsh, dk, dksb,
          dkst, dksh, dv, dvsb, dvst, dvsh, H, G, T, scale);
    }
    return;
  }
  const dim3 grid_q(static_cast<unsigned int>((T + 63) / 64),
                    static_cast<unsigned int>(H), static_cast<unsigned int>(B));
  const dim3 grid_kv(static_cast<unsigned int>((T + 63) / 64),
                     static_cast<unsigned int>(KV),
                     static_cast<unsigned int>(B));
  if (D == 64) {
    if (G >= 4) {
      FA2BwdDqZeroSpKernel<64, 4, 32><<<grid_q, 256, 0, stream>>>(
          q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost,
          osh, dout, dosb, dost, dosh, lse, dvec, dq, dqsb, dqst, dqsh, H, G, T,
          scale);
    } else {
      FA2BwdDqZeroSpKernel<64, 4, 64><<<grid_q, 256, 0, stream>>>(
          q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost,
          osh, dout, dosb, dost, dosh, lse, dvec, dq, dqsb, dqst, dqsh, H, G, T,
          scale);
    }
    FA2BwdDkvZeroSpKernel<64, 4, 64><<<grid_kv, 256, 0, stream>>>(
        q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, dout, dosb, dost,
        dosh, lse, dvec, dk, dksb, dkst, dksh, dv, dvsb, dvst, dvsh, H, G, T,
        scale);
  } else {
    CHECK_EQ(D, 128);
    FA2BwdDqZeroSpKernel<128, 4, 32><<<grid_q, 256, 0, stream>>>(
        q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, o, osb, ost, osh,
        dout, dosb, dost, dosh, lse, dvec, dq, dqsb, dqst, dqsh, H, G, T,
        scale);
    FA2BwdDkvZeroSpKernel<128, 4, 16><<<grid_kv, 256, 0, stream>>>(
        q, qsb, qst, qsh, k, ksb, kst, ksh, v, vsb, vst, vsh, dout, dosb, dost,
        dosh, lse, dvec, dk, dksb, dkst, dksh, dv, dvsb, dvst, dvsh, H, G, T,
        scale);
  }
}

void CheckAligned4D(const std::shared_ptr<Tensor> &t, const char *name) {
  CHECK_EQ(t->Dims().size(), 4U) << name;
  CHECK(t->Dtype() == DataType::kBFLOAT16) << name;
  CHECK_EQ(t->Strides()[3], 1) << name;
  CHECK_EQ(t->Strides()[0] % 8, 0) << name;
  CHECK_EQ(t->Strides()[1] % 8, 0) << name;
  CHECK_EQ(t->Strides()[2] % 8, 0) << name;
  CHECK(IsAligned16(t->DataPtr())) << name;
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FlashAttentionForward(const std::shared_ptr<Tensor> &q,
                      const std::shared_ptr<Tensor> &k,
                      const std::shared_ptr<Tensor> &v, float scale,
                      bool is_causal) {
  CHECK(is_causal);
  CheckAligned4D(q, "FlashAttentionForward q");
  CheckAligned4D(k, "FlashAttentionForward k");
  CheckAligned4D(v, "FlashAttentionForward v");
  const int64_t B = q->Dims()[0];
  const int64_t H = q->Dims()[1];
  const int64_t T = q->Dims()[2];
  const int64_t D = q->Dims()[3];
  const int64_t KV = k->Dims()[1];
  CHECK(D == 64 || D == 128);
  CHECK_EQ(H % KV, 0);
  const auto dev = q->GetDevice();
  auto out = std::make_shared<Tensor>(std::vector<int64_t>{B, T, H, D},
                                      DataType::kBFLOAT16, dev);
  auto lse = std::make_shared<Tensor>(std::vector<int64_t>{B, H, T},
                                      DataType::kFLOAT32, dev);
  if (B == 0 || T == 0 || H == 0) {
    return {std::move(out), std::move(lse)};
  }
  const auto stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
          ->cuda_stream();
  LaunchFA2Fwd(static_cast<const __nv_bfloat16 *>(q->DataPtr()),
               q->Strides()[0], q->Strides()[2], q->Strides()[1],
               static_cast<const __nv_bfloat16 *>(k->DataPtr()),
               k->Strides()[0], k->Strides()[2], k->Strides()[1],
               static_cast<const __nv_bfloat16 *>(v->DataPtr()),
               v->Strides()[0], v->Strides()[2], v->Strides()[1],
               static_cast<__nv_bfloat16 *>(out->DataPtr()), out->Strides()[0],
               out->Strides()[1], out->Strides()[2],
               static_cast<float *>(lse->DataPtr()), static_cast<int>(B),
               static_cast<int>(H), static_cast<int>(KV), static_cast<int>(T),
               static_cast<int>(D), scale, stream);
  return {std::move(out), std::move(lse)};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
FlashAttentionBackward(const std::shared_ptr<Tensor> &q,
                       const std::shared_ptr<Tensor> &k,
                       const std::shared_ptr<Tensor> &v,
                       const std::shared_ptr<Tensor> &out,
                       const std::shared_ptr<Tensor> &lse,
                       const std::shared_ptr<Tensor> &grad_out, float scale,
                       bool is_causal) {
  CHECK(is_causal);
  CheckAligned4D(q, "FlashAttentionBackward q");
  CheckAligned4D(k, "FlashAttentionBackward k");
  CheckAligned4D(v, "FlashAttentionBackward v");
  auto go_ref = grad_out->EnsureContiguous("FlashAttentionBackward",
                                           FallbackReason::kUnadaptedOp);
  if (go_ref->Dtype() != DataType::kBFLOAT16) {
    go_ref = std::make_shared<Tensor>(go_ref->To(DataType::kBFLOAT16));
  }
  const int64_t B = q->Dims()[0];
  const int64_t H = q->Dims()[1];
  const int64_t T = q->Dims()[2];
  const int64_t D = q->Dims()[3];
  const int64_t KV = k->Dims()[1];
  const auto dev = q->GetDevice();
  // dQ, dK in BHTD (contiguous) so RoPE/RMSNormRotary backward stays Vec4.
  auto dq = std::make_shared<Tensor>(std::vector<int64_t>{B, H, T, D},
                                     DataType::kBFLOAT16, dev);
  auto dk = std::make_shared<Tensor>(std::vector<int64_t>{B, KV, T, D},
                                     DataType::kBFLOAT16, dev);
  // dV backed by contiguous BTHD buffer returned as [B, KV, T, D] view so
  // downstream SplitBackward reads contiguous rows without a transpose kernel.
  auto dv_buf = std::make_shared<Tensor>(std::vector<int64_t>{B, T, KV, D},
                                         DataType::kBFLOAT16, dev);
  auto dv = std::make_shared<Tensor>(
      dv_buf->GetStorage(), 0, std::vector<int64_t>{B, KV, T, D},
      std::vector<int64_t>{T * KV * D, D, KV * D, 1}, DataType::kBFLOAT16);
  if (B == 0 || T == 0 || H == 0) {
    return {std::move(dq), std::move(dk), std::move(dv)};
  }
  std::shared_ptr<Tensor> dvec;
  if (T > 64) {
    dvec = std::make_shared<Tensor>(std::vector<int64_t>{B, H, T},
                                    DataType::kFLOAT32, dev);
  }
  const auto stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
          ->cuda_stream();
  LaunchFA2Bwd(static_cast<const __nv_bfloat16 *>(q->DataPtr()),
               q->Strides()[0], q->Strides()[2], q->Strides()[1],
               static_cast<const __nv_bfloat16 *>(k->DataPtr()),
               k->Strides()[0], k->Strides()[2], k->Strides()[1],
               static_cast<const __nv_bfloat16 *>(v->DataPtr()),
               v->Strides()[0], v->Strides()[2], v->Strides()[1],
               static_cast<const __nv_bfloat16 *>(out->DataPtr()),
               out->Strides()[0], out->Strides()[1], out->Strides()[2],
               static_cast<const __nv_bfloat16 *>(go_ref->DataPtr()),
               go_ref->Strides()[0], go_ref->Strides()[1], go_ref->Strides()[2],
               static_cast<const float *>(lse->DataPtr()),
               dvec ? static_cast<float *>(dvec->DataPtr()) : nullptr,
               static_cast<__nv_bfloat16 *>(dq->DataPtr()), dq->Strides()[0],
               dq->Strides()[2], dq->Strides()[1],
               static_cast<__nv_bfloat16 *>(dk->DataPtr()), dk->Strides()[0],
               dk->Strides()[2], dk->Strides()[1],
               static_cast<__nv_bfloat16 *>(dv_buf->DataPtr()),
               dv_buf->Strides()[0], dv_buf->Strides()[1], dv_buf->Strides()[2],
               static_cast<int>(B), static_cast<int>(H), static_cast<int>(KV),
               static_cast<int>(T), static_cast<int>(D), scale, stream);
  return {std::move(dq), std::move(dk), std::move(dv)};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FlashAttentionForwardPacked(const std::shared_ptr<Tensor> &qkv, int64_t H,
                            int64_t KV, int64_t D, float scale,
                            bool is_causal) {
  CHECK(is_causal);
  CHECK_EQ(qkv->Dims().size(), 3U);
  CHECK(qkv->IsContiguous());
  CHECK(qkv->Dtype() == DataType::kBFLOAT16);
  CHECK(IsAligned16(qkv->DataPtr()));
  CHECK(D == 64 || D == 128);
  CHECK_EQ(H % KV, 0);
  const int64_t B = qkv->Dims()[0];
  const int64_t T = qkv->Dims()[1];
  const int64_t qkv_dim = (H + 2 * KV) * D;
  CHECK_EQ(qkv->Dims()[2], qkv_dim);
  const auto dev = qkv->GetDevice();
  auto out = std::make_shared<Tensor>(std::vector<int64_t>{B, T, H, D},
                                      DataType::kBFLOAT16, dev);
  auto lse = std::make_shared<Tensor>(std::vector<int64_t>{B, H, T},
                                      DataType::kFLOAT32, dev);
  if (B == 0 || T == 0 || H == 0) {
    return {std::move(out), std::move(lse)};
  }
  const auto *base = static_cast<const __nv_bfloat16 *>(qkv->DataPtr());
  const int64_t sb = T * qkv_dim;
  const int64_t st = qkv_dim;
  const int64_t sh = D;
  const auto stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
          ->cuda_stream();
  LaunchFA2Fwd(base, sb, st, sh, base + H * D, sb, st, sh, base + (H + KV) * D,
               sb, st, sh, static_cast<__nv_bfloat16 *>(out->DataPtr()),
               out->Strides()[0], out->Strides()[1], out->Strides()[2],
               static_cast<float *>(lse->DataPtr()), static_cast<int>(B),
               static_cast<int>(H), static_cast<int>(KV), static_cast<int>(T),
               static_cast<int>(D), scale, stream);
  return {std::move(out), std::move(lse)};
}

std::shared_ptr<Tensor> FlashAttentionBackwardPacked(
    const std::shared_ptr<Tensor> &qkv, const std::shared_ptr<Tensor> &out,
    const std::shared_ptr<Tensor> &lse, const std::shared_ptr<Tensor> &grad_out,
    int64_t H, int64_t KV, int64_t D, float scale, bool is_causal) {
  CHECK(is_causal);
  CHECK_EQ(qkv->Dims().size(), 3U);
  CHECK(qkv->IsContiguous());
  auto go_ref = grad_out->EnsureContiguous("FlashAttentionBackwardPacked",
                                           FallbackReason::kUnadaptedOp);
  if (go_ref->Dtype() != DataType::kBFLOAT16) {
    go_ref = std::make_shared<Tensor>(go_ref->To(DataType::kBFLOAT16));
  }
  const int64_t B = qkv->Dims()[0];
  const int64_t T = qkv->Dims()[1];
  const int64_t qkv_dim = (H + 2 * KV) * D;
  const auto dev = qkv->GetDevice();
  auto dqkv = std::make_shared<Tensor>(qkv->Dims(), DataType::kBFLOAT16, dev);
  if (B == 0 || T == 0 || H == 0) {
    return dqkv;
  }
  std::shared_ptr<Tensor> dvec;
  if (T > 64) {
    dvec = std::make_shared<Tensor>(std::vector<int64_t>{B, H, T},
                                    DataType::kFLOAT32, dev);
  }
  const auto *base = static_cast<const __nv_bfloat16 *>(qkv->DataPtr());
  auto *dbase = static_cast<__nv_bfloat16 *>(dqkv->DataPtr());
  const int64_t sb = T * qkv_dim;
  const int64_t st = qkv_dim;
  const int64_t sh = D;
  const auto stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
          ->cuda_stream();
  LaunchFA2Bwd(base, sb, st, sh, base + H * D, sb, st, sh, base + (H + KV) * D,
               sb, st, sh, static_cast<const __nv_bfloat16 *>(out->DataPtr()),
               out->Strides()[0], out->Strides()[1], out->Strides()[2],
               static_cast<const __nv_bfloat16 *>(go_ref->DataPtr()),
               go_ref->Strides()[0], go_ref->Strides()[1], go_ref->Strides()[2],
               static_cast<const float *>(lse->DataPtr()),
               dvec ? static_cast<float *>(dvec->DataPtr()) : nullptr, dbase,
               sb, st, sh, dbase + H * D, sb, st, sh, dbase + (H + KV) * D, sb,
               st, sh, static_cast<int>(B), static_cast<int>(H),
               static_cast<int>(KV), static_cast<int>(T), static_cast<int>(D),
               scale, stream);
  return dqkv;
}

namespace {

__device__ __forceinline__ void UnpackBf16x8(uint4 u, float (&out)[8]) {
  __nv_bfloat162 b0, b1, b2, b3;
  memcpy(&b0, &u.x, 4);
  memcpy(&b1, &u.y, 4);
  memcpy(&b2, &u.z, 4);
  memcpy(&b3, &u.w, 4);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  const float2 f2 = __bfloat1622float2(b2);
  const float2 f3 = __bfloat1622float2(b3);
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
  out[4] = f2.x;
  out[5] = f2.y;
  out[6] = f3.x;
  out[7] = f3.y;
}

__device__ __forceinline__ uint4 PackBf16x8(const float (&in)[8]) {
  __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(in[0], in[1]));
  __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(in[2], in[3]));
  __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(in[4], in[5]));
  __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(in[6], in[7]));
  uint4 u;
  memcpy(&u.x, &b0, 4);
  memcpy(&u.y, &b1, 4);
  memcpy(&u.z, &b2, 4);
  memcpy(&u.w, &b3, 4);
  return u;
}

__device__ __forceinline__ void UnpackBf16x4(uint2 u, float (&out)[4]) {
  __nv_bfloat162 b0, b1;
  memcpy(&b0, &u.x, 4);
  memcpy(&b1, &u.y, 4);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
}

__device__ __forceinline__ uint2 PackBf16x4(const float (&in)[4]) {
  __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(in[0], in[1]));
  __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(in[2], in[3]));
  uint2 u;
  memcpy(&u.x, &b0, 4);
  memcpy(&u.y, &b1, 4);
  return u;
}

template <bool kInterleaved>
__device__ __forceinline__ void LoadPair4Bf16(const __nv_bfloat16 *row, int p0,
                                              int half_d, float (&lv)[4],
                                              float (&rv)[4]) {
  if constexpr (kInterleaved) {
    const uint4 u = *reinterpret_cast<const uint4 *>(row + 2 * p0);
    float tmp[8];
    UnpackBf16x8(u, tmp);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      lv[j] = tmp[2 * j];
      rv[j] = tmp[2 * j + 1];
    }
  } else {
    UnpackBf16x4(*reinterpret_cast<const uint2 *>(row + p0), lv);
    UnpackBf16x4(*reinterpret_cast<const uint2 *>(row + half_d + p0), rv);
  }
}

template <bool kInterleaved>
__device__ __forceinline__ void StorePair4Bf16(__nv_bfloat16 *row, int p0,
                                               int half_d, const float (&lv)[4],
                                               const float (&rv)[4]) {
  if constexpr (kInterleaved) {
    float tmp[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      tmp[2 * j] = lv[j];
      tmp[2 * j + 1] = rv[j];
    }
    *reinterpret_cast<uint4 *>(row + 2 * p0) = PackBf16x8(tmp);
  } else {
    *reinterpret_cast<uint2 *>(row + p0) = PackBf16x4(lv);
    *reinterpret_cast<uint2 *>(row + half_d + p0) = PackBf16x4(rv);
  }
}

template <int D, int kNT, bool kInterleaved, bool kBackward>
__global__ __launch_bounds__(kNT) void RopeQKFusedKernel(
    const __nv_bfloat16 *in, __nv_bfloat16 *out,
    const float *__restrict__ freqs, int B, int T, int HK, int64_t in_stride_t,
    int64_t out_stride_t) {
  constexpr int kTPH = D / 16;
  constexpr int kHeadsPerIter = kNT / kTPH;
  __shared__ __align__(16) float s_fr[D];
  const int tid = threadIdx.x;
  const int t = blockIdx.x;
  if (tid < D / 4) {
    *reinterpret_cast<float4 *>(s_fr + tid * 4) =
        *reinterpret_cast<const float4 *>(freqs + static_cast<int64_t>(t) * D +
                                          tid * 4);
  }
  __syncthreads();

  const int h_sub = tid / kTPH;
  const int lane = tid % kTPH;
  const int p0 = lane * 8;
  float c[8];
  float s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    c[j] = s_fr[2 * (p0 + j)];
    s[j] = s_fr[2 * (p0 + j) + 1];
  }

  for (int b = blockIdx.y; b < B; b += gridDim.y) {
    const int64_t tok = static_cast<int64_t>(b) * T + t;
    const __nv_bfloat16 *in_tok = in + tok * in_stride_t;
    __nv_bfloat16 *out_tok = out + tok * out_stride_t;
    for (int h = h_sub; h < HK; h += kHeadsPerIter) {
      const __nv_bfloat16 *x_row = in_tok + static_cast<int64_t>(h) * D;
      __nv_bfloat16 *o_row = out_tok + static_cast<int64_t>(h) * D;
      if constexpr (kInterleaved) {
        float xv0[8];
        float xv1[8];
        UnpackBf16x8(*reinterpret_cast<const uint4 *>(x_row + 2 * p0), xv0);
        UnpackBf16x8(*reinterpret_cast<const uint4 *>(x_row + 2 * p0 + 8), xv1);
        float ov0[8];
        float ov1[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float l0 = xv0[2 * j];
          const float r0 = xv0[2 * j + 1];
          const float l1 = xv1[2 * j];
          const float r1 = xv1[2 * j + 1];
          if constexpr (kBackward) {
            ov0[2 * j] = l0 * c[j] + r0 * s[j];
            ov0[2 * j + 1] = r0 * c[j] - l0 * s[j];
            ov1[2 * j] = l1 * c[j + 4] + r1 * s[j + 4];
            ov1[2 * j + 1] = r1 * c[j + 4] - l1 * s[j + 4];
          } else {
            ov0[2 * j] = l0 * c[j] - r0 * s[j];
            ov0[2 * j + 1] = l0 * s[j] + r0 * c[j];
            ov1[2 * j] = l1 * c[j + 4] - r1 * s[j + 4];
            ov1[2 * j + 1] = l1 * s[j + 4] + r1 * c[j + 4];
          }
        }
        *reinterpret_cast<uint4 *>(o_row + 2 * p0) = PackBf16x8(ov0);
        *reinterpret_cast<uint4 *>(o_row + 2 * p0 + 8) = PackBf16x8(ov1);
      } else {
        float lv[8];
        float rv[8];
        UnpackBf16x8(*reinterpret_cast<const uint4 *>(x_row + p0), lv);
        UnpackBf16x8(*reinterpret_cast<const uint4 *>(x_row + D / 2 + p0), rv);
        float ol[8];
        float orv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if constexpr (kBackward) {
            ol[j] = lv[j] * c[j] + rv[j] * s[j];
            orv[j] = rv[j] * c[j] - lv[j] * s[j];
          } else {
            ol[j] = lv[j] * c[j] - rv[j] * s[j];
            orv[j] = lv[j] * s[j] + rv[j] * c[j];
          }
        }
        *reinterpret_cast<uint4 *>(o_row + p0) = PackBf16x8(ol);
        *reinterpret_cast<uint4 *>(o_row + D / 2 + p0) = PackBf16x8(orv);
      }
    }
  }
}

template <int D, int kNT, bool kInterleaved>
__global__ __launch_bounds__(kNT) void RmsNormRopeQKFwdKernel(
    const __nv_bfloat16 *__restrict__ qkv, const float *__restrict__ qw,
    const float *__restrict__ kw, const float *__restrict__ freqs,
    __nv_bfloat16 *__restrict__ qk_rot, float *__restrict__ rstd_qk, int B,
    int T, int H, int HK, int64_t qkv_dim, float eps) {
  constexpr int kTPH = 8;
  constexpr int kHalfD = D / 2;
  constexpr int kIters = D / 64;
  constexpr int kHeadsPerIter = kNT / kTPH;
  constexpr float kInvD = 1.0f / static_cast<float>(D);
  __shared__ __align__(16) float s_fr[D];
  __shared__ __align__(16) float s_qw[D];
  __shared__ __align__(16) float s_kw[D];
  const int tid = threadIdx.x;
  const int t = blockIdx.x;
  if (tid < D / 4) {
    *reinterpret_cast<float4 *>(s_fr + tid * 4) =
        *reinterpret_cast<const float4 *>(freqs + static_cast<int64_t>(t) * D +
                                          tid * 4);
    *reinterpret_cast<float4 *>(s_qw + tid * 4) =
        *reinterpret_cast<const float4 *>(qw + tid * 4);
    *reinterpret_cast<float4 *>(s_kw + tid * 4) =
        *reinterpret_cast<const float4 *>(kw + tid * 4);
  }
  __syncthreads();

  const int h_sub = tid / kTPH;
  const int lane = tid % kTPH;
  float c[kIters][4];
  float s[kIters][4];
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int p0 = (it * kTPH + lane) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      c[it][j] = s_fr[2 * (p0 + j)];
      s[it][j] = s_fr[2 * (p0 + j) + 1];
    }
  }

  const int64_t qk_dim = static_cast<int64_t>(HK) * D;
  for (int b = blockIdx.y; b < B; b += gridDim.y) {
    const int64_t tok = static_cast<int64_t>(b) * T + t;
    const __nv_bfloat16 *in_tok = qkv + tok * qkv_dim;
    __nv_bfloat16 *out_tok = qk_rot + tok * qk_dim;
    float *rs_tok = rstd_qk + tok * HK;
    for (int h_base = 0; h_base < HK; h_base += kHeadsPerIter) {
      const int h = h_base + h_sub;
      const bool valid_h = (h < HK);
      float xl[kIters][4];
      float xr[kIters][4];
      float ss = 0.0f;
      if (valid_h) {
        const __nv_bfloat16 *x_row = in_tok + static_cast<int64_t>(h) * D;
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
          const int p0 = (it * kTPH + lane) * 4;
          LoadPair4Bf16<kInterleaved>(x_row, p0, kHalfD, xl[it], xr[it]);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            ss += xl[it][j] * xl[it][j] + xr[it][j] * xr[it][j];
          }
        }
      }
      ss += ShflXor64(ss, 1);
      ss += ShflXor64(ss, 2);
      ss += ShflXor64(ss, 4);
      if (valid_h) {
        const float rs = rsqrtf(ss * kInvD + eps);
        if (lane == 0) {
          rs_tok[h] = rs;
        }
        const float *w_s = (h < H) ? s_qw : s_kw;
        __nv_bfloat16 *o_row = out_tok + static_cast<int64_t>(h) * D;
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
          const int p0 = (it * kTPH + lane) * 4;
          float ol[4];
          float orv[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int p = p0 + j;
            const float wl = kInterleaved ? w_s[2 * p] : w_s[p];
            const float wr = kInterleaved ? w_s[2 * p + 1] : w_s[kHalfD + p];
            const float yl = xl[it][j] * rs * wl;
            const float yr = xr[it][j] * rs * wr;
            ol[j] = yl * c[it][j] - yr * s[it][j];
            orv[j] = yl * s[it][j] + yr * c[it][j];
          }
          StorePair4Bf16<kInterleaved>(o_row, p0, kHalfD, ol, orv);
        }
      }
    }
  }
}

constexpr int kRmsRopeCounterStride = 32;

template <int D, int kNT, bool kInterleaved>
__global__ __launch_bounds__(kNT) void RmsNormRopeQKBwdKernel(
    const __nv_bfloat16 *__restrict__ qkv, __nv_bfloat16 *__restrict__ dqkv,
    const float *__restrict__ qw, const float *__restrict__ kw,
    const float *__restrict__ freqs, const float *__restrict__ rstd_qk,
    float *__restrict__ partial_w, unsigned int *__restrict__ counters,
    float *__restrict__ dqw, float *__restrict__ dkw, int64_t BT, int T, int H,
    int HK, int64_t qkv_dim, int np, int np_mod_t, int reduce_k, bool write_dx,
    bool want_dw) {
  constexpr int kTPH = 8;
  constexpr int kHalfD = D / 2;
  constexpr int kIters = D / 64;
  constexpr int kHeadsPerIter = kNT / kTPH;
  constexpr int kNumWarps = kNT / 64;
  constexpr int kTwoD = 2 * D;
  constexpr float kInvD = 1.0f / static_cast<float>(D);
  __shared__ __align__(16) float s_fr[D];
  __shared__ __align__(16) float s_qw[D];
  __shared__ __align__(16) float s_kw[D];
  __shared__ __align__(16) float s_w[kNumWarps][kTwoD];
  __shared__ __align__(16) float s_red[kNT * 4];
  __shared__ unsigned int s_ticket;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int wlane = tid & 63;
  const int h_sub = tid / kTPH;
  const int lane = tid % kTPH;

  if (tid < D / 4) {
    *reinterpret_cast<float4 *>(s_qw + tid * 4) =
        *reinterpret_cast<const float4 *>(qw + tid * 4);
    *reinterpret_cast<float4 *>(s_kw + tid * 4) =
        *reinterpret_cast<const float4 *>(kw + tid * 4);
  }
  __syncthreads();

  float gw_ql[kIters][4];
  float gw_qr[kIters][4];
  float gw_kl[kIters][4];
  float gw_kr[kIters][4];
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      gw_ql[it][j] = 0.0f;
      gw_qr[it][j] = 0.0f;
      gw_kl[it][j] = 0.0f;
      gw_kr[it][j] = 0.0f;
    }
  }

  int t = static_cast<int>(blockIdx.x) % T;
  for (int64_t tok = blockIdx.x; tok < BT; tok += np) {
    if (tid < D / 4) {
      *reinterpret_cast<float4 *>(s_fr + tid * 4) =
          *reinterpret_cast<const float4 *>(
              freqs + static_cast<int64_t>(t) * D + tid * 4);
    }
    __syncthreads();

    const __nv_bfloat16 *x_tok = qkv + tok * qkv_dim;
    __nv_bfloat16 *g_tok = dqkv + tok * qkv_dim;
    const float *rs_tok = rstd_qk + tok * HK;
    for (int h_base = 0; h_base < HK; h_base += kHeadsPerIter) {
      const int h = h_base + h_sub;
      const bool valid_h = (h < HK);
      const bool is_q = (h < H);
      const float *w_s = is_q ? s_qw : s_kw;
      float xhat_l[kIters][4];
      float xhat_r[kIters][4];
      float dy_l[kIters][4];
      float dy_r[kIters][4];
      float rs = 0.0f;
      float dot = 0.0f;
      if (valid_h) {
        rs = rs_tok[h];
        const __nv_bfloat16 *x_row = x_tok + static_cast<int64_t>(h) * D;
        const __nv_bfloat16 *g_row = g_tok + static_cast<int64_t>(h) * D;
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
          const int p0 = (it * kTPH + lane) * 4;
          float xl[4];
          float xr[4];
          float gl[4];
          float gr[4];
          LoadPair4Bf16<kInterleaved>(x_row, p0, kHalfD, xl, xr);
          LoadPair4Bf16<kInterleaved>(g_row, p0, kHalfD, gl, gr);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int p = p0 + j;
            const float cc = s_fr[2 * p];
            const float ss = s_fr[2 * p + 1];
            const float dl = gl[j] * cc + gr[j] * ss;
            const float dr = gr[j] * cc - gl[j] * ss;
            const float xhl = xl[j] * rs;
            const float xhr = xr[j] * rs;
            dy_l[it][j] = dl;
            dy_r[it][j] = dr;
            xhat_l[it][j] = xhl;
            xhat_r[it][j] = xhr;
            if (is_q) {
              gw_ql[it][j] += dl * xhl;
              gw_qr[it][j] += dr * xhr;
            } else {
              gw_kl[it][j] += dl * xhl;
              gw_kr[it][j] += dr * xhr;
            }
            const float wl = kInterleaved ? w_s[2 * p] : w_s[p];
            const float wr = kInterleaved ? w_s[2 * p + 1] : w_s[kHalfD + p];
            dot += dl * wl * xhl + dr * wr * xhr;
          }
        }
      }
      dot += ShflXor64(dot, 1);
      dot += ShflXor64(dot, 2);
      dot += ShflXor64(dot, 4);
      if (valid_h && write_dx) {
        const float scale_dot = dot * kInvD;
        __nv_bfloat16 *o_row = g_tok + static_cast<int64_t>(h) * D;
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
          const int p0 = (it * kTPH + lane) * 4;
          float dxl[4];
          float dxr[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int p = p0 + j;
            const float wl = kInterleaved ? w_s[2 * p] : w_s[p];
            const float wr = kInterleaved ? w_s[2 * p + 1] : w_s[kHalfD + p];
            dxl[j] = rs * (dy_l[it][j] * wl - scale_dot * xhat_l[it][j]);
            dxr[j] = rs * (dy_r[it][j] * wr - scale_dot * xhat_r[it][j]);
          }
          StorePair4Bf16<kInterleaved>(o_row, p0, kHalfD, dxl, dxr);
        }
      }
    }
    __syncthreads();
    t += np_mod_t;
    if (t >= T) {
      t -= T;
    }
  }

  if (!want_dw) {
    return;
  }

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float ql = gw_ql[it][j];
      float qr = gw_qr[it][j];
      float kl = gw_kl[it][j];
      float kr = gw_kr[it][j];
#pragma unroll
      for (int off = 8; off <= 32; off <<= 1) {
        ql += ShflXor64(ql, off);
        qr += ShflXor64(qr, off);
        kl += ShflXor64(kl, off);
        kr += ShflXor64(kr, off);
      }
      if (wlane < kTPH) {
        const int p = (it * kTPH + wlane) * 4 + j;
        const int cl = kInterleaved ? (2 * p) : p;
        const int cr = kInterleaved ? (2 * p + 1) : (kHalfD + p);
        s_w[wid][cl] = ql;
        s_w[wid][cr] = qr;
        s_w[wid][D + cl] = kl;
        s_w[wid][D + cr] = kr;
      }
    }
  }
  __syncthreads();

  if (tid < kTwoD / 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[j] += s_w[w][tid * 4 + j];
      }
    }
    *reinterpret_cast<float4 *>(
        partial_w + static_cast<size_t>(blockIdx.x) * kTwoD + tid * 4) =
        make_float4(acc[0], acc[1], acc[2], acc[3]);
  }
  __threadfence();
  __syncthreads();

  if (counters == nullptr) {
    return;
  }

  if (tid == 0) {
    s_ticket = atomicAdd(&counters[0], 1u);
  }
  __syncthreads();

  const unsigned int ticket = s_ticket;
  const unsigned int threshold = static_cast<unsigned int>(np - reduce_k);
  if (ticket < threshold) {
    return;
  }
  if (tid == 0) {
    unsigned int cur = ticket + 1u;
    while (cur < static_cast<unsigned int>(np)) {
      cur = atomicAdd(&counters[0], 0u);
    }
  }
  __syncthreads();

  const int rank = static_cast<int>(ticket - threshold);
  const int total_vec4 = kTwoD / 4;
  const int vec_per_blk = total_vec4 / reduce_k;
  const int py_stride = kNT / vec_per_blk;
  const int c_local = tid % vec_per_blk;
  const int py = tid / vec_per_blk;
  const int v4 = rank * vec_per_blk + c_local;
  float4 sum4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int p = py; p < np; p += py_stride) {
    const float4 v = __ldcg(reinterpret_cast<const float4 *>(
        partial_w + static_cast<size_t>(p) * kTwoD + v4 * 4));
    sum4.x += v.x;
    sum4.y += v.y;
    sum4.z += v.z;
    sum4.w += v.w;
  }
  const int cols_per_blk = vec_per_blk * 4;
  s_red[py * cols_per_blk + c_local * 4 + 0] = sum4.x;
  s_red[py * cols_per_blk + c_local * 4 + 1] = sum4.y;
  s_red[py * cols_per_blk + c_local * 4 + 2] = sum4.z;
  s_red[py * cols_per_blk + c_local * 4 + 3] = sum4.w;
  __syncthreads();

  if (tid < cols_per_blk) {
    float total = 0.0f;
    for (int y = 0; y < py_stride; ++y) {
      total += s_red[y * cols_per_blk + tid];
    }
    const int col = rank * cols_per_blk + tid;
    if (col < D) {
      if (dqw != nullptr) {
        dqw[col] = total;
      }
    } else if (dkw != nullptr) {
      dkw[col - D] = total;
    }
  }
  __syncthreads();
  if (tid == 0) {
    const unsigned int done = atomicAdd(&counters[kRmsRopeCounterStride], 1u);
    if (done + 1u == static_cast<unsigned int>(reduce_k)) {
      counters[0] = 0u;
      counters[kRmsRopeCounterStride] = 0u;
      __threadfence();
    }
  }
}

template <int D>
__global__ void RmsNormRopeQKReducePartialKernel(
    const float *__restrict__ partial_w, float *__restrict__ dqw,
    float *__restrict__ dkw, int np) {
  const int is_k = blockIdx.x;
  float *out = is_k ? dkw : dqw;
  if (out == nullptr) {
    return;
  }
  const int col = threadIdx.x;
  if (col < D) {
    float sum = 0.0f;
    const int off = is_k ? D : 0;
    for (int p = 0; p < np; ++p) {
      sum += partial_w[static_cast<size_t>(p) * (2 * D) + off + col];
    }
    out[col] = sum;
  }
}

int GetSmCount(int device_idx) {
  constexpr int kMaxDevices = 64;
  static std::atomic<int> cached[kMaxDevices] = {};
  if (device_idx >= 0 && device_idx < kMaxDevices) {
    const int v = cached[device_idx].load(std::memory_order_relaxed);
    if (v > 0) {
      return v;
    }
  }
  int sm = 0;
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device_idx) !=
          cudaSuccess ||
      sm <= 0) {
    return 64;
  }
  if (device_idx >= 0 && device_idx < kMaxDevices) {
    cached[device_idx].store(sm, std::memory_order_relaxed);
  }
  return sm;
}

struct RmsRopeScratchKey {
  int device_idx = -1;
  cudaStream_t stream = nullptr;
  bool operator==(const RmsRopeScratchKey &o) const {
    return device_idx == o.device_idx && stream == o.stream;
  }
};

struct RmsRopeScratch {
  float *partial_w = nullptr;
  unsigned int *counters = nullptr;
  size_t partial_elems = 0;
};

struct RmsRopeScratchCache {
  std::mutex mu;
  std::vector<std::pair<RmsRopeScratchKey, RmsRopeScratch>> entries;
};

RmsRopeScratchCache &GetRmsRopeScratchCache() {
  static auto *cache = new RmsRopeScratchCache();
  return *cache;
}

RmsRopeScratch AcquireRmsRopeScratch(int device_idx, cudaStream_t stream,
                                     size_t need_elems) {
  constexpr size_t kCounterElems =
      static_cast<size_t>(kRmsRopeCounterStride) * 2;
  auto &cache = GetRmsRopeScratchCache();
  const RmsRopeScratchKey key{device_idx, stream};
  std::lock_guard<std::mutex> lock(cache.mu);
  for (auto &entry : cache.entries) {
    if (entry.first == key) {
      auto &sc = entry.second;
      if (sc.partial_elems < need_elems) {
        if (sc.partial_w != nullptr) {
          CUDA_CHECK(cudaStreamSynchronize(stream));
          CUDA_CHECK(cudaFree(sc.partial_w));
        }
        const size_t alloc_elems = std::max(need_elems, sc.partial_elems * 2);
        CUDA_CHECK(cudaMalloc(&sc.partial_w, alloc_elems * sizeof(float)));
        sc.partial_elems = alloc_elems;
      }
      return sc;
    }
  }
  RmsRopeScratch sc;
  CUDA_CHECK(cudaMalloc(&sc.partial_w, need_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&sc.counters, kCounterElems * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemsetAsync(sc.counters, 0,
                             kCounterElems * sizeof(unsigned int), stream));
  sc.partial_elems = need_elems;
  cache.entries.emplace_back(key, sc);
  return sc;
}

template <bool kBackward>
void LaunchRopeQKFused(const __nv_bfloat16 *in, __nv_bfloat16 *out,
                       const float *freqs, int B, int T, int HK, int D,
                       int64_t in_stride_t, int64_t out_stride_t,
                       bool interleaved, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(T),
                  static_cast<unsigned int>(std::min(B, 65535)));
  auto launch = [&]<int kD, int kNT>() {
    if (interleaved) {
      RopeQKFusedKernel<kD, kNT, true, kBackward><<<grid, kNT, 0, stream>>>(
          in, out, freqs, B, T, HK, in_stride_t, out_stride_t);
    } else {
      RopeQKFusedKernel<kD, kNT, false, kBackward><<<grid, kNT, 0, stream>>>(
          in, out, freqs, B, T, HK, in_stride_t, out_stride_t);
    }
  };
  if (D == 64) {
    if (HK * 4 <= 192) {
      launch.template operator()<64, 192>();
    } else {
      launch.template operator()<64, 256>();
    }
  } else {
    CHECK_EQ(D, 128);
    if (HK * 8 <= 192) {
      launch.template operator()<128, 192>();
    } else {
      launch.template operator()<128, 256>();
    }
  }
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
RotaryFlashAttentionForward(const std::shared_ptr<Tensor> &qkv,
                            const std::shared_ptr<Tensor> &freqs_cis,
                            const std::shared_ptr<Tensor> &qw,
                            const std::shared_ptr<Tensor> &kw, int64_t H,
                            int64_t KV, int64_t D, float scale, float norm_eps,
                            bool rotary_interleaved, bool is_causal) {
  CHECK(is_causal);
  CHECK_EQ(qkv->Dims().size(), 3U);
  CHECK(qkv->IsContiguous());
  CHECK(qkv->Dtype() == DataType::kBFLOAT16);
  CHECK(IsAligned16(qkv->DataPtr()));
  CHECK(D == 64 || D == 128);
  CHECK_EQ(H % KV, 0);
  CHECK(freqs_cis->Dtype() == DataType::kFLOAT32);
  CHECK(IsAligned16(freqs_cis->DataPtr()));
  const bool has_norm = (qw != nullptr || kw != nullptr);
  if (has_norm) {
    CHECK(qw != nullptr && kw != nullptr);
    CHECK(qw->IsContiguous() && kw->IsContiguous());
    CHECK(qw->Dtype() == DataType::kFLOAT32 &&
          kw->Dtype() == DataType::kFLOAT32);
    CHECK(IsAligned16(qw->DataPtr()) && IsAligned16(kw->DataPtr()));
    CHECK_EQ(qw->Dims().size(), 1U);
    CHECK_EQ(kw->Dims().size(), 1U);
    CHECK_EQ(qw->Dims()[0], D);
    CHECK_EQ(kw->Dims()[0], D);
  }
  const int64_t B = qkv->Dims()[0];
  const int64_t T = qkv->Dims()[1];
  const int64_t HK = H + KV;
  const int64_t qkv_dim = (H + 2 * KV) * D;
  CHECK_EQ(qkv->Dims()[2], qkv_dim);
  const auto dev = qkv->GetDevice();
  auto out = std::make_shared<Tensor>(std::vector<int64_t>{B, T, H, D},
                                      DataType::kBFLOAT16, dev);
  auto lse = std::make_shared<Tensor>(std::vector<int64_t>{B, H, T},
                                      DataType::kFLOAT32, dev);
  auto qk_rot = std::make_shared<Tensor>(std::vector<int64_t>{B, T, HK, D},
                                         DataType::kBFLOAT16, dev);
  std::shared_ptr<Tensor> rstd_qk;
  if (has_norm) {
    rstd_qk = std::make_shared<Tensor>(std::vector<int64_t>{B, T, HK},
                                       DataType::kFLOAT32, dev);
  }
  if (B == 0 || T == 0 || H == 0) {
    return {std::move(out), std::move(lse), std::move(qk_rot),
            std::move(rstd_qk)};
  }
  const auto stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
          ->cuda_stream();
  const auto *qkv_ptr = static_cast<const __nv_bfloat16 *>(qkv->DataPtr());
  auto *qk_ptr = static_cast<__nv_bfloat16 *>(qk_rot->DataPtr());
  const auto *f_ptr = static_cast<const float *>(freqs_cis->DataPtr());
  if (has_norm) {
    const dim3 grid(static_cast<unsigned int>(T),
                    static_cast<unsigned int>(std::min<int64_t>(B, 65535)));
    const auto *qw_ptr = static_cast<const float *>(qw->DataPtr());
    const auto *kw_ptr = static_cast<const float *>(kw->DataPtr());
    auto *rs_ptr = static_cast<float *>(rstd_qk->DataPtr());
    auto launch = [&]<int kD, int kNT>() {
      if (rotary_interleaved) {
        RmsNormRopeQKFwdKernel<kD, kNT, true><<<grid, kNT, 0, stream>>>(
            qkv_ptr, qw_ptr, kw_ptr, f_ptr, qk_ptr, rs_ptr, static_cast<int>(B),
            static_cast<int>(T), static_cast<int>(H), static_cast<int>(HK),
            qkv_dim, norm_eps);
      } else {
        RmsNormRopeQKFwdKernel<kD, kNT, false><<<grid, kNT, 0, stream>>>(
            qkv_ptr, qw_ptr, kw_ptr, f_ptr, qk_ptr, rs_ptr, static_cast<int>(B),
            static_cast<int>(T), static_cast<int>(H), static_cast<int>(HK),
            qkv_dim, norm_eps);
      }
    };
    if (D == 64) {
      if (HK <= 24) {
        launch.template operator()<64, 192>();
      } else {
        launch.template operator()<64, 256>();
      }
    } else {
      if (HK <= 24) {
        launch.template operator()<128, 192>();
      } else {
        launch.template operator()<128, 256>();
      }
    }
  } else {
    LaunchRopeQKFused<false>(qkv_ptr, qk_ptr, f_ptr, static_cast<int>(B),
                             static_cast<int>(T), static_cast<int>(HK),
                             static_cast<int>(D), qkv_dim, HK * D,
                             rotary_interleaved, stream);
  }
  const int64_t qk_st = HK * D;
  const int64_t qk_sb = T * qk_st;
  const int64_t v_st = qkv_dim;
  const int64_t v_sb = T * v_st;
  LaunchFA2Fwd(qk_ptr, qk_sb, qk_st, D, qk_ptr + H * D, qk_sb, qk_st, D,
               qkv_ptr + HK * D, v_sb, v_st, D,
               static_cast<__nv_bfloat16 *>(out->DataPtr()), out->Strides()[0],
               out->Strides()[1], out->Strides()[2],
               static_cast<float *>(lse->DataPtr()), static_cast<int>(B),
               static_cast<int>(H), static_cast<int>(KV), static_cast<int>(T),
               static_cast<int>(D), scale, stream);
  CUDA_CHECK(cudaGetLastError());
  return {std::move(out), std::move(lse), std::move(qk_rot),
          std::move(rstd_qk)};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
RotaryFlashAttentionBackward(
    const std::shared_ptr<Tensor> &qkv,
    const std::shared_ptr<Tensor> &freqs_cis, const std::shared_ptr<Tensor> &qw,
    const std::shared_ptr<Tensor> &kw, const std::shared_ptr<Tensor> &out,
    const std::shared_ptr<Tensor> &lse, const std::shared_ptr<Tensor> &qk_rot,
    const std::shared_ptr<Tensor> &rstd_qk,
    const std::shared_ptr<Tensor> &grad_out, int64_t H, int64_t KV, int64_t D,
    float scale, bool rotary_interleaved, bool is_causal, bool need_qkv_grad,
    bool need_qw_grad, bool need_kw_grad) {
  CHECK(is_causal);
  const bool has_norm = (qw != nullptr);
  const int64_t B = qkv->Dims()[0];
  const int64_t T = qkv->Dims()[1];
  const int64_t HK = H + KV;
  const int64_t qkv_dim = (H + 2 * KV) * D;
  const auto dev = qkv->GetDevice();
  std::shared_ptr<Tensor> dqw;
  std::shared_ptr<Tensor> dkw;
  if (has_norm && need_qw_grad) {
    dqw = std::make_shared<Tensor>(std::vector<int64_t>{D}, DataType::kFLOAT32,
                                   dev);
  }
  if (has_norm && need_kw_grad) {
    dkw = std::make_shared<Tensor>(std::vector<int64_t>{D}, DataType::kFLOAT32,
                                   dev);
  }
  if (B == 0 || T == 0 || H == 0) {
    auto dqkv = need_qkv_grad ? std::make_shared<Tensor>(
                                    qkv->Dims(), DataType::kBFLOAT16, dev)
                              : nullptr;
    if (dqw) {
      dqw->Fill(0.0f);
    }
    if (dkw) {
      dkw->Fill(0.0f);
    }
    return {std::move(dqkv), std::move(dqw), std::move(dkw)};
  }
  auto go_ref = grad_out->EnsureContiguous("RotaryFlashAttentionBackward",
                                           FallbackReason::kUnadaptedOp);
  if (go_ref->Dtype() != DataType::kBFLOAT16) {
    go_ref = std::make_shared<Tensor>(go_ref->To(DataType::kBFLOAT16));
  }
  if (!IsAligned16(go_ref->DataPtr())) {
    auto tmp =
        std::make_shared<Tensor>(go_ref->Dims(), DataType::kBFLOAT16, dev);
    tmp->CopyFrom(*go_ref);
    go_ref = std::move(tmp);
  }
  auto dqkv = std::make_shared<Tensor>(qkv->Dims(), DataType::kBFLOAT16, dev);
  std::shared_ptr<Tensor> dvec;
  if (T > 64) {
    dvec = std::make_shared<Tensor>(std::vector<int64_t>{B, H, T},
                                    DataType::kFLOAT32, dev);
  }
  auto *guard_impl = infini_train::core::GetDeviceGuardImpl(dev.type());
  auto *device_stream = guard_impl->GetStream(dev);
  const auto stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(device_stream)
          ->cuda_stream();
  const auto *qkv_ptr = static_cast<const __nv_bfloat16 *>(qkv->DataPtr());
  const auto *qk_ptr = static_cast<const __nv_bfloat16 *>(qk_rot->DataPtr());
  auto *dqkv_ptr = static_cast<__nv_bfloat16 *>(dqkv->DataPtr());
  const int64_t qk_st = HK * D;
  const int64_t qk_sb = T * qk_st;
  const int64_t st = qkv_dim;
  const int64_t sb = T * st;
  LaunchFA2Bwd(qk_ptr, qk_sb, qk_st, D, qk_ptr + H * D, qk_sb, qk_st, D,
               qkv_ptr + HK * D, sb, st, D,
               static_cast<const __nv_bfloat16 *>(out->DataPtr()),
               out->Strides()[0], out->Strides()[1], out->Strides()[2],
               static_cast<const __nv_bfloat16 *>(go_ref->DataPtr()),
               go_ref->Strides()[0], go_ref->Strides()[1], go_ref->Strides()[2],
               static_cast<const float *>(lse->DataPtr()),
               dvec ? static_cast<float *>(dvec->DataPtr()) : nullptr, dqkv_ptr,
               sb, st, D, dqkv_ptr + H * D, sb, st, D, dqkv_ptr + HK * D, sb,
               st, D, static_cast<int>(B), static_cast<int>(H),
               static_cast<int>(KV), static_cast<int>(T), static_cast<int>(D),
               scale, stream);

  const auto *f_ptr = static_cast<const float *>(freqs_cis->DataPtr());
  if (has_norm) {
    const int64_t BT = B * T;
    const int dev_idx = dev.index();
    const int sm_count = GetSmCount(dev_idx);
    const int max_blocks = std::clamp(sm_count * 4, 64, 512);
    const int np = static_cast<int>(std::min<int64_t>(BT, max_blocks));
    const int np_mod_t = np % static_cast<int>(T);
    const bool want_dw = need_qw_grad || need_kw_grad;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool not_capturing =
        cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone;
    float *partial_w = nullptr;
    unsigned int *counters = nullptr;
    void *cap_tmp = nullptr;
    int reduce_k = 1;
    if (want_dw) {
      const size_t need_elems =
          static_cast<size_t>(np) * static_cast<size_t>(2 * D);
      if (not_capturing) {
        const auto sc = AcquireRmsRopeScratch(dev_idx, stream, need_elems);
        partial_w = sc.partial_w;
        counters = sc.counters;
        reduce_k = (np >= 8 && sm_count >= 16) ? 8 : 1;
      } else {
        guard_impl->MallocAsync(&cap_tmp, need_elems * sizeof(float),
                                device_stream);
        partial_w = static_cast<float *>(cap_tmp);
      }
    }
    const auto *qw_ptr = static_cast<const float *>(qw->DataPtr());
    const auto *kw_ptr = static_cast<const float *>(kw->DataPtr());
    const auto *rs_ptr = static_cast<const float *>(rstd_qk->DataPtr());
    float *dqw_ptr = dqw ? static_cast<float *>(dqw->DataPtr()) : nullptr;
    float *dkw_ptr = dkw ? static_cast<float *>(dkw->DataPtr()) : nullptr;
    auto launch = [&]<int kD, int kNT>() {
      if (rotary_interleaved) {
        RmsNormRopeQKBwdKernel<kD, kNT, true><<<np, kNT, 0, stream>>>(
            qkv_ptr, dqkv_ptr, qw_ptr, kw_ptr, f_ptr, rs_ptr, partial_w,
            counters, dqw_ptr, dkw_ptr, BT, static_cast<int>(T),
            static_cast<int>(H), static_cast<int>(HK), qkv_dim, np, np_mod_t,
            reduce_k, need_qkv_grad, want_dw);
      } else {
        RmsNormRopeQKBwdKernel<kD, kNT, false><<<np, kNT, 0, stream>>>(
            qkv_ptr, dqkv_ptr, qw_ptr, kw_ptr, f_ptr, rs_ptr, partial_w,
            counters, dqw_ptr, dkw_ptr, BT, static_cast<int>(T),
            static_cast<int>(H), static_cast<int>(HK), qkv_dim, np, np_mod_t,
            reduce_k, need_qkv_grad, want_dw);
      }
    };
    if (D == 64) {
      if (HK <= 24) {
        launch.template operator()<64, 192>();
      } else {
        launch.template operator()<64, 256>();
      }
      if (want_dw && counters == nullptr) {
        RmsNormRopeQKReducePartialKernel<64>
            <<<2, 64, 0, stream>>>(partial_w, dqw_ptr, dkw_ptr, np);
      }
    } else {
      if (HK <= 24) {
        launch.template operator()<128, 192>();
      } else {
        launch.template operator()<128, 256>();
      }
      if (want_dw && counters == nullptr) {
        RmsNormRopeQKReducePartialKernel<128>
            <<<2, 128, 0, stream>>>(partial_w, dqw_ptr, dkw_ptr, np);
      }
    }
    if (cap_tmp != nullptr) {
      guard_impl->FreeAsync(cap_tmp, device_stream);
    }
  } else if (need_qkv_grad) {
    LaunchRopeQKFused<true>(dqkv_ptr, dqkv_ptr, f_ptr, static_cast<int>(B),
                            static_cast<int>(T), static_cast<int>(HK),
                            static_cast<int>(D), qkv_dim, qkv_dim,
                            rotary_interleaved, stream);
  }
  CUDA_CHECK(cudaGetLastError());
  return {need_qkv_grad ? std::move(dqkv) : nullptr, std::move(dqw),
          std::move(dkw)};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FA_KERNEL(kernel_name)                            \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FA_KERNEL(FlashAttentionForward)
REGISTER_CUDA_FA_KERNEL(FlashAttentionBackward)
REGISTER_CUDA_FA_KERNEL(FlashAttentionForwardPacked)
REGISTER_CUDA_FA_KERNEL(FlashAttentionBackwardPacked)
REGISTER_CUDA_FA_KERNEL(RotaryFlashAttentionForward)
REGISTER_CUDA_FA_KERNEL(RotaryFlashAttentionBackward)

#undef REGISTER_CUDA_FA_KERNEL

#endif  // defined(__HPCC__)
