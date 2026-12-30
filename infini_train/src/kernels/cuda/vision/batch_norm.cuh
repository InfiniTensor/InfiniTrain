#pragma once

// FP32 and mixed-precision normalization with optional residual and activation.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>

#include <cuda_runtime.h>

#include "infini_train/src/kernels/cuda/vision/alignment.cuh"
#include "infini_train/src/kernels/cuda/vision/common.cuh"
#include "infini_train/src/vision_layout.h"

namespace infini_train::kernels::cuda {
namespace {

// Upper bound for the general channel-reduction grid.
constexpr int kMaxBnSplits = 512;

// Fixed-point span for the half-open row intervals [floor(i*M/splits),
// floor((i+1)*M/splits)). The upward rounding error after multiplication
// is at most 512/2^32, smaller than the smallest nonzero gap 1/512.
// This keeps the same rows in each split without dividing in every thread.
uint64_t BnSplitSpan(int m, int splits) {
  return ((static_cast<uint64_t>(m) << 32) + splits - 1) / splits;
}

// Forward reduces (x, x*x), backward reduces (dy, dy*(x-mean)). Keep
// related channels together for vector loads, but pad neither C nor the data.
// Width is 32 (forward or linear backward) or 64 (masked backward).
template <typename T16, bool Bwd, bool Mask>
__global__ void BnChannelStats(const T16 *__restrict__ x,
                               const T16 *__restrict__ dy,
                               const uint8_t *__restrict__ mask,
                               const float *__restrict__ mean,
                               float2 *__restrict__ parts, uint64_t span, int C,
                               int split) {
  constexpr int V = Bwd && !Mask ? 2 : 4;
  constexpr int Width = Mask ? 64 : 32;
  constexpr int Threads = 256, U = Mask ? 2 : 4;
  using Pair = typename Vec2Type<T16>::type;
  struct alignas(2 * V) Vec {
    unsigned int words[V / 2];
  };
  constexpr int warps = Threads / 32, stride = Width / V,
                rows = Threads / stride;
  int tid = threadIdx.x, tx = tid % stride, ty = tid / stride;
  int sp = blockIdx.y;
  int c = blockIdx.x * Width + tx * V;
  float a[V] = {}, b[V] = {};
  if (c < C) {
    int m0 = (sp * span) >> 32, m1 = ((sp + 1) * span) >> 32;
    float mu[V] = {};
    if constexpr (Bwd) {
#pragma unroll
      for (int j = 0; j < V; ++j) mu[j] = mean[c + j];
    }
#pragma unroll U
    for (int m = m0 + ty; m < m1; m += rows) {
      int64_t off = int64_t(m) * C + c;
      auto xv = *reinterpret_cast<const Vec *>(x + off);
      Vec gv{};
      if constexpr (Bwd) gv = *reinterpret_cast<const Vec *>(dy + off);
      int bits = Mask ? mask[off >> 3] >> (c & 7) : 0;
#pragma unroll
      for (int p = 0; p < V / 2; ++p) {
        float2 xf = Vec2Type<T16>::ToFloat2(
            *reinterpret_cast<const Pair *>(&xv.words[p]));
        float2 gf = xf;
        if constexpr (Bwd)
          gf = Vec2Type<T16>::ToFloat2(
              *reinterpret_cast<const Pair *>(&gv.words[p]));
        if constexpr (Mask) {
          gf.x = (bits & (1 << (2 * p))) ? gf.x : 0.f;
          gf.y = (bits & (2 << (2 * p))) ? gf.y : 0.f;
        }
        a[2 * p] += gf.x;
        b[2 * p] = fmaf(xf.x - mu[2 * p], gf.x, b[2 * p]);
        a[2 * p + 1] += gf.y;
        b[2 * p + 1] = fmaf(xf.y - mu[2 * p + 1], gf.y, b[2 * p + 1]);
      }
    }
  }
  __shared__ float sa[warps][Width], sb[warps][Width];
  int warp = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int j = 0; j < V; ++j) {
#pragma unroll
    for (int d = 16; d >= stride; d >>= 1) {
      a[j] += __shfl_down_sync(0xffffffff, a[j], d);
      b[j] += __shfl_down_sync(0xffffffff, b[j], d);
    }
    if (lane < stride) {
      sa[warp][j * stride + tx] = a[j];
      sb[warp][j * stride + tx] = b[j];
    }
  }
  __syncthreads();
  if (tid < Width) {
    int ch = blockIdx.x * Width + (tid % stride) * V + tid / stride;
    if (ch < C) {
      float g = 0.f, t = 0.f;
#pragma unroll
      for (int k = 0; k < warps; ++k) {
        g += sa[k][tid];
        t += sb[k][tid];
      }
      parts[ch * split + sp] = make_float2(g, t);
    }
  }
}

__device__ __forceinline__ float2 SumChannelParts(const float2 *parts, int lane,
                                                  int splits) {
  float2 total = {};
  constexpr int kUnrolled = 128;
#pragma unroll
  for (int sp = lane; sp < kUnrolled; sp += 32) {
    if (sp < splits) {
      float2 v = parts[sp];
      total.x += v.x;
      total.y += v.y;
    }
  }
  // A fused depthwise pass emits one partial per eight columns. With
  // images of width 32 and a batch of 256 this can reach 1024 parts.
  for (int sp = lane + kUnrolled; sp < splits; sp += 32) {
    float2 v = parts[sp];
    total.x += v.x;
    total.y += v.y;
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    total.x += __shfl_down_sync(0xffffffff, total.x, d);
    total.y += __shfl_down_sync(0xffffffff, total.y, d);
  }
  return total;
}

// Each warp reduces a single channel. Small blocks keep the final
// warps distributed across SMs even for the narrow projection layers.
constexpr int kChannelsPerBlock = 2;

__global__ void BnFwdNhwcFinalizeWarpKernel(
    const float2 *__restrict__ parts, const float *__restrict__ gamma,
    const float *__restrict__ beta, float *__restrict__ rm,
    float *__restrict__ rv, float *__restrict__ out_mean,
    float *__restrict__ out_inv, float *__restrict__ scale_eff,
    float *__restrict__ bias_eff, int64_t *__restrict__ counter, int C, int M,
    int split_m, float inv_m, float eps, float momentum) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int c = blockIdx.x * kChannelsPerBlock + warp;
  if (blockIdx.x == 0 && threadIdx.x == 0 && counter) ++(*counter);
  if (c >= C) return;
  // Overlap the parameter and partial loads with the warp reduction.
  const float weight = gamma[c], offset = beta[c];
  const float old_mean = rm[c], old_var = rv[c];
  float2 sums = SumChannelParts(parts + c * split_m, lane, split_m);
  const float s = sums.x, q = sums.y;
  __syncwarp();
  if (lane == 0) {
    const float mf = s * inv_m;
    const float m2 = fmaxf(0.f, fmaf(-s, mf, q));
    const float var = m2 * inv_m;
    const float invf = rsqrtf(var + eps);
    const float var_unbiased = (M > 1) ? (m2 / static_cast<float>(M - 1)) : var;
    out_mean[c] = mf;
    out_inv[c] = invf;
    const float one_m = 1.f - momentum;
    rm[c] = fmaf(one_m, old_mean, momentum * mf);
    rv[c] = fmaf(one_m, old_var, momentum * var_unbiased);
    const float se = weight * invf;
    scale_eff[c] = se;
    bias_eff[c] = fmaf(-mf, se, offset);
  }
}

__global__ void BnEvalPrepKernel(
    const float *__restrict__ gamma, const float *__restrict__ beta,
    const float *__restrict__ rm, const float *__restrict__ rv,
    float *__restrict__ out_mean, float *__restrict__ out_inv,
    float *__restrict__ scale_eff, float *__restrict__ bias_eff, int C,
    double eps) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const float mf = rm[c];
  const float invf = rsqrtf(rv[c] + static_cast<float>(eps));
  out_mean[c] = mf;
  out_inv[c] = invf;
  const float se = gamma[c] * invf;
  scale_eff[c] = se;
  bias_eff[c] = beta[c] - mf * se;
}

template <typename T16, bool FuseRelu>
__global__ void BnFwdNhwcApplyVec8Kernel(const T16 *__restrict__ x,
                                         const float *__restrict__ scale_eff,
                                         const float *__restrict__ bias_eff,
                                         T16 *__restrict__ y, int M, int C8,
                                         float cap, uint8_t *__restrict__ mask,
                                         const T16 *residual) {
  using T2 = typename Vec2Type<T16>::type;
  const int64_t total = int64_t(M) * C8;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c8 = static_cast<int>(idx % C8);
  const int c0 = c8 << 3;
  const uint4 xv = reinterpret_cast<const uint4 *>(x)[idx];
  const float4 s0 = reinterpret_cast<const float4 *>(scale_eff + c0)[0];
  const float4 s1 = reinterpret_cast<const float4 *>(scale_eff + c0)[1];
  const float4 b0 = reinterpret_cast<const float4 *>(bias_eff + c0)[0];
  const float4 b1 = reinterpret_cast<const float4 *>(bias_eff + c0)[1];
  uint4 sv = residual ? reinterpret_cast<const uint4 *>(residual)[idx]
                      : make_uint4(0, 0, 0, 0);
  unsigned int active = 0;
  auto apply2 = [cap, &active, residual](int lane, unsigned int bits,
                                         unsigned int skip, float sa, float sb,
                                         float ba, float bb) -> unsigned int {
    float2 v = Vec2Type<T16>::ToFloat2(*reinterpret_cast<const T2 *>(&bits));
    v.x = fmaf(v.x, sa, ba);
    v.y = fmaf(v.y, sb, bb);
    // Round the BN result at the same boundary as the unfused add.
    if (residual) {
      v = Vec2Type<T16>::ToFloat2(Vec2Type<T16>::FromFloat2(v));
      float2 u = Vec2Type<T16>::ToFloat2(*reinterpret_cast<const T2 *>(&skip));
      v.x += u.x;
      v.y += u.y;
    }
    if constexpr (FuseRelu) {
      v.x = fminf(fmaxf(v.x, 0.f), cap);
      v.y = fminf(fmaxf(v.y, 0.f), cap);
    }
    T2 r = Vec2Type<T16>::FromFloat2(v);
    if constexpr (FuseRelu) {
      // Test the stored low-precision value, including values rounded to 6.
      float2 out = Vec2Type<T16>::ToFloat2(r);
      active |= (unsigned(out.x > 0.f && out.x < cap) |
                 (unsigned(out.y > 0.f && out.y < cap) << 1))
                << lane;
    }
    return *reinterpret_cast<const unsigned int *>(&r);
  };
  uint4 yv;
  yv.x = apply2(0, xv.x, sv.x, s0.x, s0.y, b0.x, b0.y);
  yv.y = apply2(2, xv.y, sv.y, s0.z, s0.w, b0.z, b0.w);
  yv.z = apply2(4, xv.z, sv.z, s1.x, s1.y, b1.x, b1.y);
  yv.w = apply2(6, xv.w, sv.w, s1.z, s1.w, b1.z, b1.w);
  reinterpret_cast<uint4 *>(y)[idx] = yv;
  if constexpr (FuseRelu) mask[idx] = active;
}

__global__ void BnBwdNhwcFinalizeWarpKernel(
    const float2 *__restrict__ parts, const float *__restrict__ gamma,
    const float *__restrict__ mean, const float *__restrict__ inv,
    float *__restrict__ dw, float *__restrict__ db, float *__restrict__ k1_out,
    float *__restrict__ k2_out, float *__restrict__ k3_out, int C, int split_m,
    float inv_m, bool train) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int c = blockIdx.x * kChannelsPerBlock + warp;
  if (c >= C) return;
  const float weight = gamma[c], mu = mean[c], invf = inv[c];
  float2 sums = SumChannelParts(parts + c * split_m, lane, split_m);
  const float sg = sums.x, sd = sums.y;
  if (lane == 0) {
    const float dwf = sd * invf;
    db[c] = sg;
    dw[c] = dwf;
    const float k1 = weight * invf;
    k1_out[c] = k1;
    if (train) {
      const float k2 = -k1 * (dwf * invf * inv_m);
      const float k3 = -k1 * (sg * inv_m) - k2 * mu;
      k2_out[c] = k2;
      k3_out[c] = k3;
    } else {
      k2_out[c] = 0.f;
      k3_out[c] = 0.f;
    }
  }
}

template <typename T16, bool MaskAct>
__device__ __forceinline__ uint4 ApplyNhwcGrad(uint4 xv, uint4 gv,
                                               unsigned bits, const float *k1,
                                               const float *k2, const float *k3,
                                               int c0) {
  using T2 = typename Vec2Type<T16>::type;
  const float4 a0 = reinterpret_cast<const float4 *>(k1 + c0)[0];
  const float4 a1 = reinterpret_cast<const float4 *>(k1 + c0)[1];
  const float4 b0 = reinterpret_cast<const float4 *>(k2 + c0)[0];
  const float4 b1 = reinterpret_cast<const float4 *>(k2 + c0)[1];
  const float4 d0 = reinterpret_cast<const float4 *>(k3 + c0)[0];
  const float4 d1 = reinterpret_cast<const float4 *>(k3 + c0)[1];

  auto apply2 = [bits](unsigned int xb, unsigned int lane, unsigned int gb,
                       float k1a, float k1b, float k2a, float k2b, float k3a,
                       float k3b) -> unsigned int {
    const float2 xf =
        Vec2Type<T16>::ToFloat2(*reinterpret_cast<const T2 *>(&xb));
    float2 gf = Vec2Type<T16>::ToFloat2(*reinterpret_cast<const T2 *>(&gb));
    if constexpr (MaskAct) {
      gf.x = (bits & (1 << lane)) ? gf.x : 0.f;
      gf.y = (bits & (2 << lane)) ? gf.y : 0.f;
    }
    const float rx = fmaf(k1a, gf.x, fmaf(k2a, xf.x, k3a));
    const float ry = fmaf(k1b, gf.y, fmaf(k2b, xf.y, k3b));
    T2 r = Vec2Type<T16>::FromFloat2(make_float2(rx, ry));
    return *reinterpret_cast<const unsigned int *>(&r);
  };
  uint4 ox;
  ox.x = apply2(xv.x, 0, gv.x, a0.x, a0.y, b0.x, b0.y, d0.x, d0.y);
  ox.y = apply2(xv.y, 2, gv.y, a0.z, a0.w, b0.z, b0.w, d0.z, d0.w);
  ox.z = apply2(xv.z, 4, gv.z, a1.x, a1.y, b1.x, b1.y, d1.x, d1.y);
  ox.w = apply2(xv.w, 6, gv.w, a1.z, a1.w, b1.z, b1.w, d1.z, d1.w);
  return ox;
}

template <typename T16, bool MaskAct>
__global__ void __launch_bounds__(256, 5)
    BnBwdNhwcApplyVec8Kernel(const T16 *__restrict__ x,
                             const uint8_t *__restrict__ mask, const T16 *dy,
                             const float *__restrict__ k1,
                             const float *__restrict__ k2,
                             const float *__restrict__ k3, T16 *dx, int M,
                             int C8, T16 *dskip, FilterReduction filter) {
  if (static_cast<int>(blockIdx.x) < filter.blocks) {
    filter.Store(blockIdx.x);
    return;
  }
  const int bid = blockIdx.x - filter.blocks;

  const int64_t total = int64_t(M) * C8;
  const int64_t idx = int64_t(bid) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c8 = static_cast<int>(idx % C8);
  const int c0 = c8 << 3;
  const uint4 xv = reinterpret_cast<const uint4 *>(x)[idx];
  const uint4 gv = reinterpret_cast<const uint4 *>(dy)[idx];
  const unsigned bits = MaskAct ? mask[idx] : 0;
  reinterpret_cast<uint4 *>(dx)[idx] =
      ApplyNhwcGrad<T16, MaskAct>(xv, gv, bits, k1, k2, k3, c0);
  if constexpr (MaskAct) {
    if (dskip) {
      auto filter = [bits](unsigned v, int i) {
        unsigned lo = (bits & (1u << i)) ? 0xffffu : 0u;
        unsigned hi = (bits & (2u << i)) ? 0xffff0000u : 0u;
        return v & (lo | hi);
      };
      reinterpret_cast<uint4 *>(dskip)[idx] = make_uint4(
          filter(gv.x, 0), filter(gv.y, 2), filter(gv.z, 4), filter(gv.w, 6));
    }
  } else if (dskip) {
    reinterpret_cast<uint4 *>(dskip)[idx] = gv;
  }
}

int ChooseNhwcBnSplit(int M, int grid_x, int target_blocks = 256) {
  int sp = std::min(kMaxBnSplits, target_blocks / std::max(1, grid_x));
  sp = std::min(sp, std::max(1, M / 32));
  return std::max(1, sp);
}

struct ChannelSums {
  const float2 *data = nullptr;
  int count = 0;
};

// The same 16 pairs x 8 columns reduction serves standalone BN,
// fused depthwise forward and the input gradient in depthwise backward.
template <int Columns = 1>
__device__ __forceinline__ void StoreColumnSums(float4 bn, float2 *stats,
                                                int pair, int C,
                                                float4 odd = {}) {
  __shared__ float4 bns[8 * Columns][16];
  bns[threadIdx.y * Columns][threadIdx.x] = bn;
  if constexpr (Columns == 2) bns[threadIdx.y * 2 + 1][threadIdx.x] = odd;
  __syncthreads();
  if (threadIdx.y < Columns && pair < C / 2) {
    float4 v = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      auto r = bns[threadIdx.y * 8 + j][threadIdx.x];
      v.x += r.x;
      v.y += r.y;
      v.z += r.z;
      v.w += r.w;
    }
    int sp = blockIdx.y * Columns + threadIdx.y, count = gridDim.y * Columns;
    stats[(pair * 2) * count + sp] = make_float2(v.x, v.y);
    stats[(pair * 2 + 1) * count + sp] = make_float2(v.z, v.w);
  }
}

__device__ __forceinline__ void AddCentered(float4 &a, float2 x, float2 mu,
                                            float2 g) {
  a.x += g.x;
  a.y = fmaf(x.x - mu.x, g.x, a.y);
  a.z += g.y;
  a.w = fmaf(x.y - mu.y, g.y, a.w);
}

__device__ __forceinline__ void AddMoments(float4 &a, float2 h) {
  a.x += h.x;
  a.y = fmaf(h.x, h.x, a.y);
  a.z += h.y;
  a.w = fmaf(h.y, h.y, a.w);
}

bool UseColumnSums(const T &x) {
  const auto &s = x->Dims();
  return s[0] >= 16 && s[0] <= 256 && s[2] == s[3] &&
         (s[2] == 4 || s[2] == 8 || s[2] == 16 || s[2] == 32) &&
         s[0] * s[2] % 8 == 0 && s[1] % 8 == 0 && x->NumElements() <= INT32_MAX;
}

bool UseStripGrad(const T &x) {
  return UseColumnSums(x) && x->Dims()[0] >= 96 && x->Dims()[1] >= 64 &&
         x->Dims()[2] >= 8;
}
template <class V>
__global__ void NhwcColumnMoments(const V *x, float2 *parts, int c, int side) {
  using Pack = typename Vec2Type<V>::type;
  int pair = blockIdx.x * 16 + threadIdx.x, col = blockIdx.y * 8 + threadIdx.y;
  float4 a = {};
  if (pair < c / 2) {
    int first = (col / side * side * side + col % side) * (c / 2) + pair,
        stride = side * (c / 2);
#pragma unroll 4
    for (int i = 0; i < side; ++i) {
      float2 h = Vec2Type<V>::ToFloat2(
          reinterpret_cast<const Pack *>(x)[first + i * stride]);
      AddMoments(a, h);
    }
  }
  StoreColumnSums(a, parts, pair, c);
}

template <typename T16>
void LaunchNhwcMoments(const T &x, const T &scale, const T &bias, const T &rm,
                       const T &rv, const T &mean, const T &inv,
                       int64_t *ctr_ptr, float *scale_eff, float *bias_eff,
                       int C, int M, double eps, float momentum,
                       cudaStream_t st, bool relu6, ChannelSums partial = {}) {
  const int gx = DivUp(C, 32);
  // Use the depthwise summation order for ReLU6 even when a hook
  // requires the convolution and normalization to run separately.
  bool columns = relu6 && UseColumnSums(x);
  const int split_m = partial.data ? partial.count
                      : columns    ? (x->Dims()[0] * x->Dims()[2] / 8)
                                   : ChooseNhwcBnSplit(M, gx);
  Scratch part(x, partial.data ? 0 : size_t(C) * split_m * sizeof(float2));
  if (!partial.data) {
    auto *parts = static_cast<float2 *>(part.get());
    if (columns)
      NhwcColumnMoments<T16><<<dim3(gx, split_m), dim3(16, 8), 0, st>>>(
          static_cast<const T16 *>(x->DataPtr()), parts, C, x->Dims()[2]);
    else
      BnChannelStats<T16, false, false><<<dim3(gx, split_m), 256, 0, st>>>(
          static_cast<const T16 *>(x->DataPtr()), nullptr, nullptr, nullptr,
          parts, BnSplitSpan(M, split_m), C, split_m);
    CUDA_CHECK(cudaGetLastError());
    partial.data = parts;
  }
  BnFwdNhwcFinalizeWarpKernel<<<DivUp(C, kChannelsPerBlock),
                                32 * kChannelsPerBlock, 0, st>>>(
      partial.data, F(scale), F(bias), F(rm), F(rv), F(mean), F(inv), scale_eff,
      bias_eff, ctr_ptr, C, M, split_m, 1.f / static_cast<float>(M),
      static_cast<float>(eps), momentum);
  CUDA_CHECK(cudaGetLastError());
}

template <typename T16, bool FuseRelu>
Ts BatchNorm2dForwardNhwcLow16(T x, T scale, T bias, T rm, T rv, T counter,
                               bool train, double eps, float momentum,
                               float cap, T skip = nullptr,
                               ChannelSums partial = {}) {
  AlignVisionRead(x);
  AlignVisionRead(skip);
  const auto &s = x->Dims();
  const int N = static_cast<int>(s[0]), C = static_cast<int>(s[1]),
            H = static_cast<int>(s[2]), W = static_cast<int>(s[3]);
  const int M = N * H * W;
  const int C8 = C >> 3;
  cudaStream_t st = Stream(x);
  auto y = std::make_shared<Tensor>(s, x->Dtype(), x->GetDevice());
  y->set_nhwc(true);
  auto mean = Make(x, {C}), inv = Make(x, {C});
  auto *ctr_ptr =
      (train && counter) ? static_cast<int64_t *>(counter->DataPtr()) : nullptr;

  Scratch aff(x, 2 * size_t(C) * sizeof(float));
  float *scale_eff = aff.fget();
  float *bias_eff = scale_eff + C;

  if (train) {
    LaunchNhwcMoments<T16>(x, scale, bias, rm, rv, mean, inv, ctr_ptr,
                           scale_eff, bias_eff, C, M, eps, momentum, st,
                           FuseRelu && cap == 6.f, partial);
  } else {
    BnEvalPrepKernel<<<DivUp(C, kThreads), kThreads, 0, st>>>(
        F(scale), F(bias), F(rm), F(rv), F(mean), F(inv), scale_eff, bias_eff,
        C, eps);
    CUDA_CHECK(cudaGetLastError());
  }
  Scratch mask(x, FuseRelu ? size_t(M) * C8 : 0);
  BnFwdNhwcApplyVec8Kernel<T16, FuseRelu>
      <<<DivUp(int64_t(M) * C8, kThreads), kThreads, 0, st>>>(
          static_cast<const T16 *>(x->DataPtr()), scale_eff, bias_eff,
          static_cast<T16 *>(y->DataPtr()), M, C8, cap,
          static_cast<uint8_t *>(mask.get()),
          skip ? static_cast<const T16 *>(skip->DataPtr()) : nullptr);
  CUDA_CHECK(cudaGetLastError());
  if constexpr (FuseRelu) return {y, mean, inv, mask.buffer};
  return {y, mean, inv};
}

template <typename V, bool Mask, int P, int D, int U>
__global__ void NhwcColumnGradients(const V *x, const V *dy,
                                    const uint8_t *mask, const float *mean,
                                    float2 *parts, int c, int side) {
  using Pair = typename Vec2Type<V>::type;
  using Pack = typename std::conditional<
      D == 4, uint4,
      typename std::conditional<D == 2, uint2, uint32_t>::type>::type;
  int tid = threadIdx.x, col = blockIdx.y * 8 + tid / P;
  int pair0 = blockIdx.x * P * D + (tid % P) * D;
  float4 a[D] = {};
  if (pair0 < c / 2) {
    int first =
        (col / side * side * side + col % side) * (c / (2 * D)) + pair0 / D;
    int stride = side * (c / (2 * D));
    float2 mu[D];
#pragma unroll
    for (int j = 0; j < D; j++)
      mu[j] = reinterpret_cast<const float2 *>(mean)[pair0 + j];
#pragma unroll U
    for (int i = 0; i < side; i++) {
      int pos = first + i * stride;
      Pack p = reinterpret_cast<const Pack *>(x)[pos];
      Pack q = reinterpret_cast<const Pack *>(dy)[pos];
      unsigned bits = Mask ? mask[pos / (4 / D)] >> ((pair0 % 4) * 2) : 255;
#pragma unroll
      for (int j = 0; j < D; j++) {
        auto h = Vec2Type<V>::ToFloat2(reinterpret_cast<const Pair *>(&p)[j]);
        auto g = Vec2Type<V>::ToFloat2(reinterpret_cast<const Pair *>(&q)[j]);
        if (!(bits & (1 << (2 * j)))) g.x = 0;
        if (!(bits & (2 << (2 * j)))) g.y = 0;
        AddCentered(a[j], h, mu[j], g);
      }
    }
  }
  __shared__ float4 sm[D][8][P];
#pragma unroll
  for (int j = 0; j < D; j++) sm[j][tid / P][tid % P] = a[j];
  __syncthreads();
  int pair = blockIdx.x * P * D + (tid % P) * D + tid / P;
  if (tid < P * D && pair < c / 2) {
    float4 z = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float4 v = sm[tid / P][i][tid % P];
      z.x += v.x;
      z.y += v.y;
      z.z += v.z;
      z.w += v.w;
    }
    parts[2 * pair * gridDim.y + blockIdx.y] = make_float2(z.x, z.y);
    parts[(2 * pair + 1) * gridDim.y + blockIdx.y] = make_float2(z.z, z.w);
  }
}

template <typename T16, bool MaskAct, bool PreMasked = false>
void NhwcBnGradStats(const T &x, const T &scale, const T &mean, const T &inv,
                     const T &y_act, const T &dy, const T &dw, const T &db,
                     float *k1, int M, int C, bool train, cudaStream_t st,
                     ChannelSums partial = {}, bool relu6 = false) {
  bool columns = (relu6 || PreMasked) && UseStripGrad(x);
  const int gx = DivUp(C, MaskAct ? 64 : 32);
  // A depthwise backward can supply both the masked gradient and the
  // partial reductions. Otherwise preserve the mask path's row partitions.
  const int split_m = partial.data ? partial.count
                      : columns
                          ? (x->Dims()[0] * x->Dims()[2] / 8)
                          : ChooseNhwcBnSplit(M, PreMasked ? DivUp(C, 64) : gx,
                                              M >= 32768 ? 512 : 256);
  Scratch part(x, partial.data ? 0 : size_t(split_m) * C * sizeof(float2));
  float *k2 = k1 + C;
  float *k3 = k2 + C;
  if (!partial.data) {
    auto *parts = static_cast<float2 *>(part.get());
    if (columns) {
      auto launch = [&]<int P, int D, int U>() {
        NhwcColumnGradients<T16, MaskAct, P, D, U>
            <<<dim3(DivUp(C, P * D * 2), split_m), 8 * P, 0, st>>>(
                static_cast<const T16 *>(x->DataPtr()),
                static_cast<const T16 *>(dy->DataPtr()),
                MaskAct ? static_cast<const uint8_t *>(y_act->DataPtr())
                        : nullptr,
                F(mean), parts, C, x->Dims()[2]);
      };
      if (x->NumElements() >= 4194304 && C >= 64)
        launch.template operator()<8, 4, 4>();
      else
        launch.template operator()<32, 1, 4>();
    } else
      BnChannelStats<T16, true, MaskAct><<<dim3(gx, split_m), 256, 0, st>>>(
          static_cast<const T16 *>(x->DataPtr()),
          static_cast<const T16 *>(dy->DataPtr()),
          MaskAct ? static_cast<const uint8_t *>(y_act->DataPtr()) : nullptr,
          F(mean), parts, BnSplitSpan(M, split_m), C, split_m);
    CUDA_CHECK(cudaGetLastError());
    partial.data = parts;
  }
  BnBwdNhwcFinalizeWarpKernel<<<DivUp(C, kChannelsPerBlock),
                                32 * kChannelsPerBlock, 0, st>>>(
      partial.data, F(scale), F(mean), F(inv), F(dw), F(db), k1, k2, k3, C,
      split_m, 1.f / static_cast<float>(M), train);
  CUDA_CHECK(cudaGetLastError());
}

template <typename T16, bool MaskAct, bool PreMasked = false>
Ts BatchNorm2dBackwardNhwcLow16(T x, T scale, T mean, T inv, T y_act, T dy,
                                bool train, bool residual = false,
                                ChannelSums partial = {}, bool relu6 = false,
                                FilterReduction filter = {}) {
  const auto &s = x->Dims();
  const int N = static_cast<int>(s[0]), C = static_cast<int>(s[1]),
            H = static_cast<int>(s[2]), W = static_cast<int>(s[3]);
  const int M = N * H * W;
  const int C8 = C >> 3;
  cudaStream_t st = Stream(x);
  CHECK(dy->Dims() == s && dy->GetDevice() == x->GetDevice());
  dy = infini_train::detail::MatchImageLayout(dy, true);
  if (dy->Dtype() != x->Dtype())
    dy = std::make_shared<Tensor>(dy->To(x->Dtype()));
  AlignVisionRead(x);
  AlignVisionRead(dy);
  AlignVisionRead(y_act);
  // The pre-masked gradient is private to the depthwise backward.
  // Finish its reduction first, then replace each vector in place.
  auto dx =
      PreMasked ? dy : std::make_shared<Tensor>(s, x->Dtype(), x->GetDevice());
  if constexpr (!PreMasked) dx->set_nhwc(true);
  auto dw = Make(x, {C}), db = Make(x, {C});
  T dskip;
  if (residual) {
    dskip = std::make_shared<Tensor>(s, x->Dtype(), x->GetDevice());
    dskip->set_nhwc(true);
  }
  Scratch coeffs(x, 3 * size_t(C) * sizeof(float));
  float *k1 = coeffs.fget();
  float *k2 = k1 + C;
  float *k3 = k2 + C;
  NhwcBnGradStats<T16, MaskAct, PreMasked>(x, scale, mean, inv, y_act, dy, dw,
                                           db, k1, M, C, train, st, partial,
                                           relu6);
  BnBwdNhwcApplyVec8Kernel<T16, MaskAct>
      <<<DivUp(int64_t(M) * C8, kThreads) + filter.blocks, kThreads, 0, st>>>(
          static_cast<const T16 *>(x->DataPtr()),
          MaskAct ? static_cast<const uint8_t *>(y_act->DataPtr()) : nullptr,
          static_cast<const T16 *>(dy->DataPtr()), k1, k2, k3,
          static_cast<T16 *>(dx->DataPtr()), M, C8,
          dskip ? static_cast<T16 *>(dskip->DataPtr()) : nullptr, filter);
  CUDA_CHECK(cudaGetLastError());
  if (dskip) return {dx, dw, db, dskip};
  return {dx, dw, db};
}

__device__ __forceinline__ float PtxClamp(float v, float cap) {
  float r;
  asm("max.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(v));
  asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(r), "f"(cap));
  return r;
}

// Postprocess a cuDNN output in place and update the batch counter once.
template <bool Activate>
__global__ void PtxClampInplaceCounterVec4(float *__restrict__ y,
                                           uint8_t *__restrict__ mask,
                                           int64_t *__restrict__ counter,
                                           int64_t n, float cap,
                                           const float *residual) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && counter) ++(*counter);
  const int64_t n4 = n >> 2;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n4) {
    float4 v = reinterpret_cast<float4 *>(y)[i];
    if (residual) {
      float4 skip = reinterpret_cast<const float4 *>(residual)[i];
      v.x += skip.x;
      v.y += skip.y;
      v.z += skip.z;
      v.w += skip.w;
    }
    if constexpr (Activate) {
      v.x = PtxClamp(v.x, cap);
      v.y = PtxClamp(v.y, cap);
      v.z = PtxClamp(v.z, cap);
      v.w = PtxClamp(v.w, cap);
      mask[i] = unsigned(v.x > 0.f && v.x < cap) |
                (unsigned(v.y > 0.f && v.y < cap) << 1) |
                (unsigned(v.z > 0.f && v.z < cap) << 2) |
                (unsigned(v.w > 0.f && v.w < cap) << 3);
    }
    reinterpret_cast<float4 *>(y)[i] = v;
  }
}

template <bool Activate>
__global__ void PtxClampInplaceCounterScalar(float *__restrict__ y,
                                             int64_t *__restrict__ counter,
                                             int64_t n, float cap,
                                             const float *residual) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && counter) ++(*counter);
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = residual ? y[i] + residual[i] : y[i];
    if constexpr (Activate) v = PtxClamp(v, cap);
    y[i] = v;
  }
}

__device__ __forceinline__ float4 MaskGrad4(float4 g, uint8_t bits) {
  return make_float4((bits & 1) ? g.x : 0.f, (bits & 2) ? g.y : 0.f,
                     (bits & 4) ? g.z : 0.f, (bits & 8) ? g.w : 0.f);
}

// Welford updates retain the sample order within each of 512 independent
// streams. Match the FP32 reduction order for large NCHW feature maps to
// avoid turning a near-zero BN output into a different ReLU decision.
template <int Area>
__global__ void BnMoments(const float *__restrict__ input,
                          float2 *__restrict__ parts, int n, int channels) {
  // Each spatial strip has at least one warp. At 8x8 this leaves two
  // samples per image per lane, instead of eight at the larger extents.
  constexpr int width = Area == 64 ? 32 : Area / 8, groups = 512 / width;
  int c = blockIdx.x, lane = blockIdx.y * blockDim.x + threadIdx.x;
  int group = lane / width;
  int index = (group * channels + c) * Area + lane % width;
  float mean = 0.f, m2 = 0.f;
  int samples = 0;
  for (int image = group; image < n;
       image += groups, index += groups * channels * Area) {
#pragma unroll
    for (int j = 0; j < Area / width; ++j) {
      float value = input[index + j * width];
      float delta = value - mean;
      ++samples;
      mean = fmaf(__fdividef(1.f, float(samples)), delta, mean);
      m2 = fmaf(value - mean, delta, m2);
    }
  }
  parts[c * 512 + lane] = make_float2(mean, m2);
}

template <bool Backward = false>
__device__ __forceinline__ float SumStreams(float value, float *warp_totals) {
  int tid = threadIdx.x, lane = tid & 31;
#pragma unroll
  for (int k = 0; k < 5; ++k)
    value +=
        __shfl_xor_sync(0xffffffff, value, Backward ? (1 << k) : (16 >> k));
  if (lane == 0) warp_totals[tid / 32] = value;
  __syncthreads();
  value = warp_totals[lane & 15];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    value +=
        __shfl_xor_sync(0xffffffff, value, Backward ? (1 << k) : (8 >> k), 16);
  return value;
}

// The single-block variant rounds scale*inv and its product with mean
// separately. The depthwise backward must replay that same affine transform.
__device__ __forceinline__ float2 BnSingleAffine(float mean, float inv,
                                                 float scale, float bias) {
  float a = __fmul_rn(inv, scale);
  return make_float2(a, bias - __fmul_rn(a, mean));
}

template <typename Launch>
void DispatchSmallBn(int count, Launch launch) {
  if (count == 512)
    launch(std::integral_constant<int, 1>{});
  else if (count == 1024)
    launch(std::integral_constant<int, 2>{});
  else if (count == 2048)
    launch(std::integral_constant<int, 4>{});
  else if (count == 4096)
    launch(std::integral_constant<int, 8>{});
  else
    launch(std::integral_constant<int, 16>{});
}

// For at most 16 elements per thread, keep a full channel in the CTA across
// the mean and variance reductions and reuse these exact samples for output.
template <int Steps, bool Ready = false>
__device__ __forceinline__ float2 BnSingleMoments(
    const float *__restrict__ x, const float *__restrict__ scale,
    const float *__restrict__ bias, float *__restrict__ rm,
    float *__restrict__ rv, float *__restrict__ saved_mean,
    float *__restrict__ saved_inv, int64_t *__restrict__ counter, int channels,
    int spatial, float momentum, float eps, float (&v)[Steps]) {
  constexpr int count = 512 * Steps;
  __shared__ float totals[2][16];
  int ch = blockIdx.x, lane = threadIdx.x;
  int offset = (lane / spatial * channels + ch) * spatial + lane % spatial;
  float sum = 0.f, m2 = 0.f;
#pragma unroll
  for (int j = 0; j < Steps; ++j) {
    // A preceding fused stencil can supply v directly from registers.
    if constexpr (!Ready) v[j] = x[offset + j * channels * 512];
    sum += v[j];
  }
  float mean = SumStreams(sum, totals[0]) * (1.f / count);
#pragma unroll
  for (int j = 0; j < Steps; ++j) {
    float d = v[j] - mean;
    m2 = fmaf(d, d, m2);
  }
  m2 = SumStreams(m2, totals[1]);
  float inv = rsqrtf(m2 * (1.f / count) + eps);
  if (lane == 0) {
    if (ch == 0 && counter) ++*counter;
    saved_mean[ch] = mean;
    saved_inv[ch] = inv;
    rm[ch] = fmaf(momentum, mean, (1.f - momentum) * rm[ch]);
    rv[ch] = fmaf(momentum, m2 / float(count - 1), (1.f - momentum) * rv[ch]);
  }
  return BnSingleAffine(mean, inv, scale[ch], bias[ch]);
}

template <int Steps>
__global__ void BnSingleForward(
    const float *__restrict__ x, float *__restrict__ y,
    const float *__restrict__ scale, const float *__restrict__ bias,
    float *__restrict__ rm, float *__restrict__ rv,
    float *__restrict__ saved_mean, float *__restrict__ saved_inv,
    int64_t *__restrict__ counter, uint8_t *__restrict__ mask, int channels,
    int spatial, float momentum, float eps, float cap, const float *residual) {
  float v[Steps];
  float2 ab = BnSingleMoments(x, scale, bias, rm, rv, saved_mean, saved_inv,
                              counter, channels, spatial, momentum, eps, v);
  int lane = threadIdx.x;
  int offset =
      (lane / spatial * channels + blockIdx.x) * spatial + lane % spatial;
#pragma unroll
  for (int j = 0; j < Steps; ++j) {
    int i = offset + j * channels * 512;
    float z = fmaf(ab.x, v[j], ab.y);
    if (residual) z += residual[i];
    if (mask) {
      z = PtxClamp(z, cap);
      unsigned bits = __ballot_sync(0xffffffff, z > 0.f && z < cap);
      if (!(lane & 3)) mask[i / 4] = (bits >> (lane & 28)) & 15;
    }
    y[i] = z;
  }
}

__global__ void BnFinishMoments(const float2 *__restrict__ parts,
                                float *__restrict__ running_mean,
                                float *__restrict__ running_var,
                                float *__restrict__ means,
                                float *__restrict__ inv,
                                int64_t *__restrict__ counter, int count,
                                float eps, float momentum) {
  __shared__ float tmp[2][16];
  int c = blockIdx.x;
  float2 a = parts[c * 512 + threadIdx.x];
  float mu = SumStreams(a.x, tmp[0]) * (1.f / 512.f);
  float delta = a.x - mu;
  // Add the between-stream correction to each local M2 before the tree.
  float correction = __fmul_rn(delta, delta) * (count / 512);
  float m2 = SumStreams(__fadd_rn(a.y, correction), tmp[1]);
  if (threadIdx.x == 0) {
    if (c == 0 && counter) ++*counter;
    means[c] = mu;
    inv[c] = rsqrtf(m2 / float(count) + eps);
    running_mean[c] = fmaf(momentum, mu, (1.f - momentum) * running_mean[c]);
    running_var[c] = fmaf(momentum, m2 / float(count - 1),
                          (1.f - momentum) * running_var[c]);
  }
}

template <bool Activate, bool Plane = false>
__global__ void BnStoreForward(
    const float4 *__restrict__ x, const float *__restrict__ mean,
    const float *__restrict__ inv, const float *__restrict__ scale,
    const float *__restrict__ bias, float4 *__restrict__ y,
    uint8_t *__restrict__ mask, int shift, int channels, int count, float cap,
    const float4 *residual) {
  unsigned i, c;
  if constexpr (Plane) {
    c = blockIdx.x;
    i = (blockIdx.y * channels + c) * blockDim.x + threadIdx.x;
  } else {
    i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    c = (i >> shift) % static_cast<unsigned>(channels);
  }
  float4 v = x[i];
  float mu = mean[c], w = scale[c], iv = inv[c], b = bias[c];
  float4 skip = residual ? residual[i] : make_float4(0.f, 0.f, 0.f, 0.f);
  auto apply = [=](float value, float extra) {
    float t = fmaf((value - mu) * w, iv, b);
    if (residual) t += extra;
    if constexpr (Activate) t = PtxClamp(t, cap);
    return t;
  };
  v = make_float4(apply(v.x, skip.x), apply(v.y, skip.y), apply(v.z, skip.z),
                  apply(v.w, skip.w));
  y[i] = v;
  if constexpr (Activate) {
    mask[i] = unsigned(v.x > 0.f && v.x < cap) |
              (unsigned(v.y > 0.f && v.y < cap) << 1) |
              (unsigned(v.z > 0.f && v.z < cap) << 2) |
              (unsigned(v.w > 0.f && v.w < cap) << 3);
  }
}

bool UseBnMoments(const T &x) {
  const auto &s = x->Dims();
  int64_t n = s[0], spatial = s[2] * s[3];
  return x->Dtype() == DataType::kFLOAT32 && !x->is_nhwc() && n >= 16 &&
         n <= 256 && (n & (n - 1)) == 0 &&
         ((n * spatial >= 16384 && (spatial == 64 || spatial == 256 ||
                                    spatial == 1024 || spatial == 4096)) ||
          (n * spatial >= 512 && n * spatial <= 8192 &&
           (spatial == 16 || spatial == 64 || spatial == 256))) &&
         x->NumElements() <= INT32_MAX &&
         !(reinterpret_cast<uintptr_t>(x->DataPtr()) & 15);
}

int LaunchBnMoments(const T &x, const T &rm, const T &rv, const T &counter,
                    const T &mean, const T &inv, double eps, float momentum,
                    int n, int c, int spatial, cudaStream_t st, int start = 0,
                    int width = 0) {
  if (!width) width = c;
  auto input = F(x) + start * spatial;
  Scratch data(x, size_t(width) * 512 * sizeof(float2));
  auto parts = static_cast<float2 *>(data.get());
  constexpr int threads = 64;
  dim3 grid(width, 512 / threads);
  int shift;
  if (spatial == 64) {
    BnMoments<64><<<grid, threads, 0, st>>>(input, parts, n, c);
    shift = 4;
  } else if (spatial == 1024) {
    BnMoments<1024><<<grid, threads, 0, st>>>(input, parts, n, c);
    shift = 8;
  } else if (spatial == 256) {
    BnMoments<256><<<grid, threads, 0, st>>>(input, parts, n, c);
    shift = 6;
  } else {
    BnMoments<4096><<<grid, threads, 0, st>>>(input, parts, n, c);
    shift = 10;
  }
  CUDA_CHECK(cudaGetLastError());
  BnFinishMoments<<<width, 512, 0, st>>>(
      parts, F(rm) + start, F(rv) + start, F(mean) + start, F(inv) + start,
      counter && start == 0 ? static_cast<int64_t *>(counter->DataPtr())
                            : nullptr,
      n * spatial, static_cast<float>(eps), momentum);
  CUDA_CHECK(cudaGetLastError());
  return shift;
}

template <bool Activate>
Ts OrderedBnForward(const T &x, const T &scale, const T &bias, const T &rm,
                    const T &rv, const T &counter, double eps, float momentum,
                    float cap, const float *residual = nullptr) {
  const auto &s = x->Dims();
  int n = s[0], c = s[1], spatial = s[2] * s[3];
  auto y = Make(x, s), mean = Make(x, {c}), inv = Make(x, {c});
  auto st = Stream(x);
  int count = x->NumElements() / 4;
  Scratch mask(x, Activate ? size_t(count) : 0);
  if (n * spatial <= 8192) {
    auto launch = [&](auto steps) {
      BnSingleForward<decltype(steps)::value><<<c, 512, 0, st>>>(
          F(x), F(y), F(scale), F(bias), F(rm), F(rv), F(mean), F(inv),
          counter ? static_cast<int64_t *>(counter->DataPtr()) : nullptr,
          static_cast<uint8_t *>(mask.get()), c, spatial, momentum,
          static_cast<float>(eps), cap, residual);
    };
    DispatchSmallBn(n * spatial, launch);
    CUDA_CHECK(cudaGetLastError());
    if constexpr (Activate) return {y, mean, inv, mask.buffer};
    return {y, mean, inv};
  }
  int shift = LaunchBnMoments(x, rm, rv, counter, mean, inv, eps, momentum, n,
                              c, spatial, st);
  BnStoreForward<Activate><<<DivUp(count, kThreads), kThreads, 0, st>>>(
      reinterpret_cast<const float4 *>(F(x)), F(mean), F(inv), F(scale),
      F(bias), reinterpret_cast<float4 *>(F(y)),
      static_cast<uint8_t *>(mask.get()), shift, c, count, cap,
      reinterpret_cast<const float4 *>(residual));
  CUDA_CHECK(cudaGetLastError());
  if constexpr (Activate) return {y, mean, inv, mask.buffer};
  return {y, mean, inv};
}

// Each channel has 512 independent scalar streams. Keep the per-stream
// accumulation in sample order and merge adjacent lanes from low to high.
// Reassociating these sums perturbs near-zero bottleneck bias gradients.
template <int Spatial, bool Mask>
__global__ void BnStatsOrdered(const float *__restrict__ x,
                               const float *__restrict__ g,
                               const uint8_t *__restrict__ mask,
                               const float *__restrict__ mean,
                               float2 *__restrict__ part, int n, int c) {
  constexpr int width = Spatial == 64 ? 32 : Spatial / 8;
  constexpr int groups = 512 / width;
  constexpr int steps = Spatial / width;
  int ch = blockIdx.x;
  int lane = blockIdx.y * blockDim.x + threadIdx.x;
  int k = lane / width;
  int start = (k * c + ch) * Spatial + lane % width;
  int stride = groups * c * Spatial;
  float avg = mean[ch], sum = 0.f, dot = 0.f;
  for (int b = k, base = start; b < n; b += groups, base += stride) {
#pragma unroll
    for (int j = 0; j < steps; ++j) {
      int idx = base + j * width;
      float grad = g[idx];
      if constexpr (Mask)
        grad = (mask[idx >> 2] & (1 << (idx & 3))) ? grad : 0.f;
      sum += grad;
      dot = fmaf(x[idx] - avg, grad, dot);
    }
  }
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    sum += __shfl_xor_sync(0xffffffff, sum, d);
    dot += __shfl_xor_sync(0xffffffff, dot, d);
  }
  if (!(lane & 31)) part[ch * 16 + lane / 32] = make_float2(sum, dot);
}
__global__ void BnFinalizeOrdered(const float2 *__restrict__ part,
                                  const float *__restrict__ inv,
                                  float *__restrict__ dw,
                                  float *__restrict__ db,
                                  float2 *__restrict__ coeff, int c,
                                  int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, ch = i >> 4;
  if (i >= c * 16 && (ch & ~1) >= c) return;
  float2 a = ch < c ? part[i] : make_float2(0.f, 0.f);
#pragma unroll
  for (int d = 1; d < 16; d *= 2) {
    a.x += __shfl_xor_sync(0xffffffff, a.x, d, 16);
    a.y += __shfl_xor_sync(0xffffffff, a.y, d, 16);
  }
  if (ch < c && !(i & 15)) {
    float iv = inv[ch], w = a.y * iv;
    dw[ch] = w;
    db[ch] = a.x;
    coeff[ch] = make_float2(a.x / count, (w * iv) / count);
  }
}
// Both the standalone BN backward and the depthwise backward use exactly
// the same rounding sequence after reducing the channel statistics.
__device__ __forceinline__ float4 ApplyBnGrad(float4 v, float4 g, float mu,
                                              float iv, float s, float2 a) {
  auto apply = [=](float x0, float g0) {
    return ((fmaf(mu - x0, a.y, g0) - a.x) * iv) * s;
  };
  return make_float4(apply(v.x, g.x), apply(v.y, g.y), apply(v.z, g.z),
                     apply(v.w, g.w));
}
template <bool Mask>
__global__ void BnApplyOrdered(
    const float4 *__restrict__ x, const float4 *__restrict__ dy,
    const uint8_t *__restrict__ mask, const float *__restrict__ mean,
    const float *__restrict__ inv, const float *__restrict__ scale,
    const float2 *__restrict__ coeff, float4 *__restrict__ dx, int shift, int c,
    int total, float4 *dskip) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  unsigned ch = (i >> shift) % static_cast<unsigned>(c);
  float4 v = x[i], g = dy[i];
  if constexpr (Mask) g = MaskGrad4(g, mask[i]);
  if (dskip) dskip[i] = g;
  dx[i] = ApplyBnGrad(v, g, mean[ch], inv[ch], scale[ch], coeff[ch]);
}
// Process complete feature planes for a channel range. Depthwise backward
// owns its intermediate, so it can replace the unnormalized gradient in place.
template <bool Mask = false, bool Inplace = false>
__global__ void ApplyBnGradPlanes(
    const float4 *__restrict__ x, float4 *__restrict__ dx,
    const float *__restrict__ mean, const float *__restrict__ inv,
    const float *__restrict__ scale, const float2 *__restrict__ coeff, int c,
    int first, const float4 *__restrict__ dy = nullptr,
    const uint8_t *__restrict__ mask = nullptr,
    float4 *__restrict__ dskip = nullptr) {
  unsigned ch = blockIdx.x + first;
  unsigned i = (blockIdx.y * c + ch) * blockDim.x + threadIdx.x;
  float4 g = Inplace ? dx[i] : dy[i];
  if constexpr (Mask) g = MaskGrad4(g, mask[i]);
  if (dskip) dskip[i] = g;
  dx[i] = ApplyBnGrad(x[i], g, mean[ch], inv[ch], scale[ch], coeff[ch]);
}

// A single CTA can retain up to 16384 (x, dy) pairs while reducing dBeta
// and dGamma. Keep the same per-lane order as the multi-CTA reduction.
enum class BnBuffer { kGlobal, kLocalInput, kLocalOutput };

// A depthwise stencil consumes or produces an entire channel in shared
// memory. Use the same lane assignment and reductions for either layout.
template <int Spatial, int Steps, bool Mask,
          BnBuffer Buffer = BnBuffer::kGlobal>
__device__ __forceinline__ void BnChannelBackward(
    const float *__restrict__ x, const float *__restrict__ dy,
    const uint8_t *__restrict__ mask, const float *__restrict__ mean,
    const float *__restrict__ inv, const float *__restrict__ scale,
    float *__restrict__ dx, float *__restrict__ dw, float *__restrict__ db,
    int c, int spatial, float *dskip) {
  // The single-read cuDNN reduction visits complete spatial planes for
  // up to 4096 elements. Larger reductions alternate 32-wide strips.
  int ch = blockIdx.x, lane = threadIdx.x;
  auto index = [=](int j, bool local = false) {
    int pitch = local ? 1 : c;
    int channel = local ? 0 : ch;
    if constexpr (Steps <= 8) {
      const int shift = __ffs(spatial) - 1;
      return ((lane >> shift) * pitch + channel) * spatial +
             (lane & (spatial - 1)) + j * 512 * pitch;
    } else {
      static_assert(Spatial >= 32 && Spatial % 32 == 0);
      constexpr int strips = Spatial / 32;
      int batch = lane / 32 + j / strips * 16;
      return (batch * pitch + channel) * Spatial + (j % strips) * 32 +
             lane % 32;
    }
  };
  float mu = mean[ch], iv = inv[ch], s = scale[ch];
  float d[Steps], g[Steps], sum = 0.f, dot = 0.f;
#pragma unroll
  for (int j = 0; j < Steps; ++j) {
    int i = index(j);
    float grad = dy[Buffer == BnBuffer::kLocalInput ? index(j, true) : i];
    if constexpr (Mask) grad = mask[i / 4] & (1 << (i & 3)) ? grad : 0.f;
    d[j] = x[i] - mu;
    g[j] = grad;
    if (dskip) dskip[i] = grad;
    sum += grad;
    dot = fmaf(d[j], grad, dot);
  }
  __shared__ float totals[2][16];
  sum = SumStreams<true>(sum, totals[0]);
  float weight = SumStreams<true>(dot, totals[1]) * iv;
  if (lane == 0) {
    dw[ch] = weight;
    db[ch] = sum;
  }
  float b = sum * (1.f / (512.f * Steps)),
        a = weight * iv * (1.f / (512.f * Steps));
#pragma unroll
  for (int j = 0; j < Steps; ++j) {
    if constexpr (Steps <= 8) {
      // Fold the affine scale into the coefficients before either FMA,
      // as in the single-read kernel. Reassociating changes dX.
      const float alpha = iv * s;
      dx[index(j, Buffer == BnBuffer::kLocalOutput)] =
          fmaf(-alpha * a, d[j], fmaf(alpha, g[j], -alpha * b));
    } else {
      dx[index(j, Buffer == BnBuffer::kLocalOutput)] =
          (fmaf(-d[j], a, g[j]) - b) * iv * s;
    }
  }
}
template <int Spatial, int Steps, bool Mask>
__global__ void BnSingleBackward(
    const float *__restrict__ x, const float *__restrict__ dy,
    const uint8_t *__restrict__ mask, const float *__restrict__ mean,
    const float *__restrict__ inv, const float *__restrict__ scale,
    float *__restrict__ dx, float *__restrict__ dw, float *__restrict__ db,
    int c, int spatial, float *dskip) {
  BnChannelBackward<Spatial, Steps, Mask>(x, dy, mask, mean, inv, scale, dx, dw,
                                          db, c, spatial, dskip);
}

template <bool Mask>
int OrderedBnGradStats(const T &x, const T &dy, const T &mean, const T &inv,
                       const uint8_t *mask, const T &dw, const T &db,
                       float2 *part, int n, int c, int spatial, cudaStream_t st,
                       int first = 0, int width = 0) {
  if (!width) width = c;
  int start = first * spatial;
  auto coeff = part + c * 16;
  int shift = 0;
  constexpr int threads = 128;
  dim3 grid(width, 512 / threads);
  auto stats = [&](auto size) {
    BnStatsOrdered<decltype(size)::value, Mask><<<grid, threads, 0, st>>>(
        F(x) + start, F(dy) + start, mask ? mask + start / 4 : nullptr,
        F(mean) + first, part, n, c);
  };
  switch (spatial) {
    case 64:
      stats(std::integral_constant<int, 64>{});
      shift = 4;
      break;
    case 256:
      stats(std::integral_constant<int, 256>{});
      shift = 6;
      break;
    case 1024:
      stats(std::integral_constant<int, 1024>{});
      shift = 8;
      break;
    default:
      stats(std::integral_constant<int, 4096>{});
      shift = 10;
      break;
  }
  CUDA_CHECK(cudaGetLastError());
  BnFinalizeOrdered<<<DivUp(width, 16), 256, 0, st>>>(
      part, F(inv) + first, F(dw) + first, F(db) + first, coeff + first, width,
      n * spatial);
  CUDA_CHECK(cudaGetLastError());
  return shift;
}
template <bool Mask>
Ts OrderedBnBackward(T x, T dy, T mean, T inv, T scale, const uint8_t *mask,
                     int n, int c, int spatial, cudaStream_t st,
                     float *dskip = nullptr) {
  auto dx = Make(x, x->Dims()), dw = Make(x, {c}), db = Make(x, {c});
  const int count = n * spatial;
  if (count <= 16384 && spatial <= 256) {
    auto launch = [&]<int Steps, int Area = 0>() {
      BnSingleBackward<Area, Steps, Mask>
          <<<c, 512, 0, st>>>(F(x), F(dy), mask, F(mean), F(inv), F(scale),
                              F(dx), F(dw), F(db), c, spatial, dskip);
    };
    if (count == 512)
      launch.template operator()<1>();
    else if (count == 1024)
      launch.template operator()<2>();
    else if (count == 2048)
      launch.template operator()<4>();
    else if (count == 4096)
      launch.template operator()<8>();
    else if (count == 8192 && spatial == 64)
      launch.template operator()<16, 64>();
    else if (count == 8192)
      launch.template operator()<16, 256>();
    else if (spatial == 64)
      launch.template operator()<32, 64>();
    else
      launch.template operator()<32, 256>();
    CUDA_CHECK(cudaGetLastError());
    return {dx, dw, db};
  }
  Scratch buf(x, size_t(c) * 17 * sizeof(float2));
  auto part = static_cast<float2 *>(buf.get());
  auto coeff = part + c * 16;
  // Reuse the activations and gradients while the channel slice is
  // still cached. The 512 lane reductions for each channel are unchanged.
  if (spatial == 1024 && n >= 128 && c >= 64) {
    const int limit = n == 128 ? 32 : 24;
    const int chunk = DivUp(c, DivUp(c, limit));
    for (int first = 0; first < c; first += chunk) {
      const int width = std::min(chunk, c - first);
      OrderedBnGradStats<Mask>(x, dy, mean, inv, mask, dw, db, part, n, c,
                               spatial, st, first, width);
      ApplyBnGradPlanes<Mask><<<dim3(width, n), spatial / 4, 0, st>>>(
          reinterpret_cast<const float4 *>(F(x)),
          reinterpret_cast<float4 *>(F(dx)), F(mean), F(inv), F(scale), coeff,
          c, first, reinterpret_cast<const float4 *>(F(dy)), mask,
          reinterpret_cast<float4 *>(dskip));
      CUDA_CHECK(cudaGetLastError());
    }
    return {dx, dw, db};
  }
  int shift = OrderedBnGradStats<Mask>(x, dy, mean, inv, mask, dw, db, part, n,
                                       c, spatial, st);
  int total = x->NumElements() / 4;
  BnApplyOrdered<Mask><<<DivUp(total, kThreads), kThreads, 0, st>>>(
      reinterpret_cast<const float4 *>(F(x)),
      reinterpret_cast<const float4 *>(F(dy)), mask, F(mean), F(inv), F(scale),
      coeff, reinterpret_cast<float4 *>(F(dx)), shift, c, total,
      reinterpret_cast<float4 *>(dskip));
  CUDA_CHECK(cudaGetLastError());
  return {dx, dw, db};
}
bool CanUseOrderedBn(const T &x, const T &dy, int n, int spatial) {
  return x->Dtype() == DataType::kFLOAT32 &&
         dy->Dtype() == DataType::kFLOAT32 && !x->is_nhwc() && !dy->is_nhwc() &&
         n >= 16 && (n & (n - 1)) == 0 &&
         ((spatial == 16 && n >= 32 && n <= 256) || spatial == 64 ||
          spatial == 256 || spatial == 1024 || spatial == 4096) &&
         x->NumElements() <= INT32_MAX &&
         !(reinterpret_cast<uintptr_t>(x->DataPtr()) & 15) &&
         !(reinterpret_cast<uintptr_t>(dy->DataPtr()) & 15);
}

__global__ void ReluMaskVec4Kernel(const uint8_t *__restrict__ mask,
                                   const float *__restrict__ dy,
                                   float *__restrict__ out, int64_t n4) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 g = reinterpret_cast<const float4 *>(dy)[i];
  reinterpret_cast<float4 *>(out)[i] = MaskGrad4(g, mask[i]);
}
__global__ void UnpackMaskScalarKernel(const uint8_t *__restrict__ mask,
                                       const float *__restrict__ dy,
                                       float *__restrict__ out, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = mask[i >> 2] & (1 << (i & 3)) ? dy[i] : 0.f;
}

__global__ void ReluMaskScalarKernel(const float *__restrict__ y,
                                     const float *__restrict__ dy,
                                     float *__restrict__ out, int64_t n,
                                     float cap) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (y[i] > 0.f && y[i] < cap) ? dy[i] : 0.f;
}

}  // namespace
}  // namespace infini_train::kernels::cuda
