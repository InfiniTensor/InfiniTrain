#include <algorithm>
#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/layout_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kNumWarps = kBlockSize / kWarpSize;

// Per-thread, per-device reusable device scratch buffer (lock-free under
// multi-thread DDP, avoids per-step cudaMalloc/cudaFree overhead).
struct BnScratchWorkspace {
  void *ptr = nullptr;
  size_t capacity = 0;
  int device_index = -1;

  void *Ensure(int dev_idx, size_t bytes) {
    if (bytes == 0) {
      return nullptr;
    }
    if (ptr != nullptr && capacity >= bytes && device_index == dev_idx) {
      return ptr;
    }
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      capacity = 0;
    }
    CUDA_CHECK(cudaSetDevice(dev_idx));
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
    capacity = bytes;
    device_index = dev_idx;
    return ptr;
  }

  ~BnScratchWorkspace() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
  }
};

float *GetBnScratchFloat(const Device &device, size_t num_floats) {
  thread_local std::unordered_map<int, BnScratchWorkspace> workspaces;
  return static_cast<float *>(workspaces[device.index()].Ensure(
      device.index(), num_floats * sizeof(float)));
}

// Fast 32-bit unsigned divmod (Hacker's Delight Ch. 10) to avoid expensive
// 64-bit integer division inside GPU inner loops.
struct FastDivMod {
  uint32_t d = 1;
  uint32_t mul = 0;
  int shift = 0;
  bool is_pow2 = true;

  static FastDivMod Create(uint32_t divisor) {
    FastDivMod fm;
    fm.d = divisor;
    if ((divisor & (divisor - 1U)) == 0U) {
      fm.is_pow2 = true;
      int s = 0;
      uint32_t tmp = divisor;
      while (tmp > 1U) {
        tmp >>= 1U;
        ++s;
      }
      fm.shift = s;
      fm.mul = 0;
    } else {
      fm.is_pow2 = false;
      int l = 0;
      uint32_t tmp = divisor - 1U;
      while (tmp > 0U) {
        tmp >>= 1U;
        ++l;
      }
      fm.shift = l;
      const uint64_t pow_l = 1ULL << l;
      const uint64_t m =
          ((pow_l << 32U) + static_cast<uint64_t>(divisor) - 1ULL) /
              static_cast<uint64_t>(divisor) -
          (1ULL << 32U);
      fm.mul = static_cast<uint32_t>(m);
    }
    return fm;
  }

  __device__ __forceinline__ void DivMod(uint32_t x, uint32_t &q,
                                         uint32_t &r) const {
    if (is_pow2) {
      q = x >> shift;
      r = x & (d - 1U);
    } else {
      const uint32_t t = __umulhi(mul, x);
      q = (t + ((x - t) >> 1U)) >> (shift - 1);
      r = x - q * d;
    }
  }
};

// 128-bit vectorized load/store traits for FP32 (float4), BF16 (uint4 = 8x),
// FP16 (uint4 = 8x), and scalar fallback for FP64.
template <typename T>
struct VecTraits {
  static constexpr int kVec = 1;
  using VecType = T;

  __device__ __forceinline__ static void Load(const T *ptr, float out[1]) {
    out[0] = common::cuda::Cast<float>(*ptr);
  }
  __device__ __forceinline__ static void Store(T *ptr, const float in[1]) {
    *ptr = common::cuda::Cast<T>(in[0]);
  }
};

template <>
struct VecTraits<float> {
  static constexpr int kVec = 4;
  using VecType = float4;

  __device__ __forceinline__ static void Load(const float *ptr, float out[4]) {
    const float4 v = *reinterpret_cast<const float4 *>(ptr);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
  __device__ __forceinline__ static void Store(float *ptr, const float in[4]) {
    *reinterpret_cast<float4 *>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
  }
};

template <>
struct VecTraits<__nv_bfloat16> {
  static constexpr int kVec = 8;
  using VecType = uint4;

  __device__ __forceinline__ static void Load(const __nv_bfloat16 *ptr,
                                              float out[8]) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
    const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
  __device__ __forceinline__ static void Store(__nv_bfloat16 *ptr,
                                               const float in[8]) {
    uint4 raw;
    auto *h = reinterpret_cast<__nv_bfloat162 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
    }
    *reinterpret_cast<uint4 *>(ptr) = raw;
  }
};

template <>
struct VecTraits<__half> {
  static constexpr int kVec = 8;
  using VecType = uint4;

  __device__ __forceinline__ static void Load(const __half *ptr, float out[8]) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
    const auto *h = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
  __device__ __forceinline__ static void Store(__half *ptr, const float in[8]) {
    uint4 raw;
    auto *h = reinterpret_cast<__half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[i] = __floats2half2_rn(in[2 * i], in[2 * i + 1]);
    }
    *reinterpret_cast<uint4 *>(ptr) = raw;
  }
};

struct WelfordData {
  float mean;
  float m2;
  float count;
};

__device__ __forceinline__ WelfordData WelfordCombine(WelfordData a,
                                                      WelfordData b) {
  if (b.count == 0.0f) {
    return a;
  }
  if (a.count == 0.0f) {
    return b;
  }
  const float total = a.count + b.count;
  const float delta = b.mean - a.mean;
  const float w = b.count / total;
  return {a.mean + delta * w, a.m2 + b.m2 + delta * delta * (a.count * w),
          total};
}

__device__ __forceinline__ WelfordData WarpWelfordReduce(WelfordData val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    WelfordData other;
    other.mean = __shfl_down_sync(0xffffffffU, val.mean, offset);
    other.m2 = __shfl_down_sync(0xffffffffU, val.m2, offset);
    other.count = __shfl_down_sync(0xffffffffU, val.count, offset);
    val = WelfordCombine(val, other);
  }
  return val;
}

__device__ __forceinline__ float2 WarpSumFloat2(float2 val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val.x += __shfl_down_sync(0xffffffffU, val.x, offset);
    val.y += __shfl_down_sync(0xffffffffU, val.y, offset);
  }
  return val;
}

__device__ __forceinline__ float2 BlockSumFloat2(float2 val) {
  __shared__ float2 s_warps[kNumWarps];
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp_id = threadIdx.x >> 5;

  val = WarpSumFloat2(val);
  if (lane == 0) {
    s_warps[warp_id] = val;
  }
  __syncthreads();

  float2 out = make_float2(0.0f, 0.0f);
  if (warp_id == 0) {
    out = (lane < kNumWarps) ? s_warps[lane] : make_float2(0.0f, 0.0f);
#pragma unroll
    for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
      out.x += __shfl_down_sync(0xffffffffU, out.x, offset);
      out.y += __shfl_down_sync(0xffffffffU, out.y, offset);
    }
  }
  return out;
}

__device__ __forceinline__ void WriteBnStats(
    int64_t ch, WelfordData total, float *save_mean, float *save_invstd,
    float *running_mean, float *running_var, float momentum, float eps) {
  const float count = total.count;
  const float biased_var = count > 0.0f ? (total.m2 / count) : 0.0f;
  const float invstd = rsqrtf(biased_var + eps);
  save_mean[ch] = total.mean;
  save_invstd[ch] = invstd;
  if (running_mean != nullptr && running_var != nullptr) {
    const float unbiased_var =
        count > 1.0f ? (total.m2 / (count - 1.0f)) : 0.0f;
    running_mean[ch] =
        (1.0f - momentum) * running_mean[ch] + momentum * total.mean;
    running_var[ch] =
        (1.0f - momentum) * running_var[ch] + momentum * unbiased_var;
  }
}

// Multi-CTA single-pass shifted-sum vectorized statistics collection.
// Uses a CTA-shared shift `ref` to prevent catastrophic cancellation while
// keeping the inner loop 100% free of SFU reciprocals/divisions, then merges
// across CTAs with exact Chan/Welford reduction in Stage 2 when n_blocks > 1.
// Grid: (c, n_blocks), Block: kBlockSize (256).
template <typename T, bool kVectorized>
__global__ void BatchNorm2dStatsStage1Kernel(
    const T *__restrict__ x, float *__restrict__ partial,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    float *__restrict__ running_mean, float *__restrict__ running_var,
    int64_t n, int64_t c, int64_t hw, FastDivMod vec_hw_dm, float momentum,
    float eps) {
  const int64_t ch = blockIdx.x;
  const int bx = blockIdx.y;
  const int n_blocks = gridDim.y;

  const int64_t n_start = (n * bx) / n_blocks;
  const int64_t n_end = (n * (bx + 1)) / n_blocks;
  const int64_t n_cnt = n_end - n_start;

  const float ref = (n_cnt > 0 && hw > 0)
                        ? common::cuda::Cast<float>(x[(n_start * c + ch) * hw])
                        : 0.0f;
  float local_sum = 0.0f;
  float local_sum_sq = 0.0f;

  if constexpr (kVectorized && VecTraits<T>::kVec > 1) {
    constexpr int kVec = VecTraits<T>::kVec;
    const int64_t vec_hw = hw / kVec;
    if (vec_hw >= kWarpSize) {
      const int warp_id = threadIdx.x >> 5;
      const int lane = threadIdx.x & (kWarpSize - 1);
      for (int64_t ni = n_start + warp_id; ni < n_end; ni += kNumWarps) {
        const T *row = x + (ni * c + ch) * hw;
        for (int64_t v = lane; v < vec_hw; v += kWarpSize) {
          float vals[kVec];
          VecTraits<T>::Load(row + v * kVec, vals);
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            const float d = vals[i] - ref;
            local_sum += d;
            local_sum_sq = fmaf(d, d, local_sum_sq);
          }
        }
      }
    } else {
      const int64_t total_vecs = n_cnt * vec_hw;
      if (total_vecs < (1LL << 31)) {
        for (uint32_t idx = threadIdx.x;
             idx < static_cast<uint32_t>(total_vecs); idx += kBlockSize) {
          uint32_t ni_rel = 0;
          uint32_t v = 0;
          vec_hw_dm.DivMod(idx, ni_rel, v);
          const T *ptr = x + ((n_start + ni_rel) * c + ch) * hw +
                         static_cast<int64_t>(v) * kVec;
          float vals[kVec];
          VecTraits<T>::Load(ptr, vals);
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            const float d = vals[i] - ref;
            local_sum += d;
            local_sum_sq = fmaf(d, d, local_sum_sq);
          }
        }
      } else {
        for (int64_t idx = threadIdx.x; idx < total_vecs; idx += kBlockSize) {
          const int64_t ni = n_start + idx / vec_hw;
          const int64_t v = idx % vec_hw;
          float vals[kVec];
          VecTraits<T>::Load(x + (ni * c + ch) * hw + v * kVec, vals);
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            const float d = vals[i] - ref;
            local_sum += d;
            local_sum_sq = fmaf(d, d, local_sum_sq);
          }
        }
      }
    }
  } else {
    if (hw >= kWarpSize) {
      const int warp_id = threadIdx.x >> 5;
      const int lane = threadIdx.x & (kWarpSize - 1);
      for (int64_t ni = n_start + warp_id; ni < n_end; ni += kNumWarps) {
        const T *row = x + (ni * c + ch) * hw;
        for (int64_t s = lane; s < hw; s += kWarpSize) {
          const float d = common::cuda::Cast<float>(row[s]) - ref;
          local_sum += d;
          local_sum_sq = fmaf(d, d, local_sum_sq);
        }
      }
    } else {
      const int64_t m = n_cnt * hw;
      if (m < (1LL << 31)) {
        for (uint32_t idx = threadIdx.x; idx < static_cast<uint32_t>(m);
             idx += kBlockSize) {
          uint32_t ni_rel = 0;
          uint32_t s = 0;
          vec_hw_dm.DivMod(idx, ni_rel, s);
          const float d = common::cuda::Cast<float>(
                              x[((n_start + ni_rel) * c + ch) * hw + s]) -
                          ref;
          local_sum += d;
          local_sum_sq = fmaf(d, d, local_sum_sq);
        }
      } else {
        for (int64_t idx = threadIdx.x; idx < m; idx += kBlockSize) {
          const int64_t ni = n_start + idx / hw;
          const int64_t s = idx % hw;
          const float d =
              common::cuda::Cast<float>(x[(ni * c + ch) * hw + s]) - ref;
          local_sum += d;
          local_sum_sq = fmaf(d, d, local_sum_sq);
        }
      }
    }
  }

  const float2 sums = BlockSumFloat2(make_float2(local_sum, local_sum_sq));
  if (threadIdx.x == 0) {
    const float total_cnt = static_cast<float>(n_cnt * hw);
    WelfordData total = {0.0f, 0.0f, 0.0f};
    if (total_cnt > 0.0f) {
      const float mean_d = sums.x / total_cnt;
      total.mean = ref + mean_d;
      total.m2 = fmaxf(0.0f, sums.y - sums.x * mean_d);
      total.count = total_cnt;
    }
    if (n_blocks == 1) {
      WriteBnStats(ch, total, save_mean, save_invstd, running_mean, running_var,
                   momentum, eps);
    } else {
      const int64_t off = (ch * n_blocks + bx) * 3;
      partial[off] = total.mean;
      partial[off + 1] = total.m2;
      partial[off + 2] = total.count;
    }
  }
}

// Stage 2: merge n_blocks (<= 32) Welford partials per channel using 1 warp.
__global__ void BatchNorm2dStatsStage2Kernel(
    const float *__restrict__ partial, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int n_blocks, float momentum, float eps) {
  const int64_t ch = blockIdx.x;
  const int lane = threadIdx.x;
  WelfordData val = {0.0f, 0.0f, 0.0f};
  if (lane < n_blocks) {
    const int64_t off = (ch * n_blocks + lane) * 3;
    val.mean = partial[off];
    val.m2 = partial[off + 1];
    val.count = partial[off + 2];
  }
  const WelfordData total = WarpWelfordReduce(val);
  if (lane == 0) {
    WriteBnStats(ch, total, save_mean, save_invstd, running_mean, running_var,
                 momentum, eps);
  }
}

__global__ void BatchNorm2dEvalStatsKernel(const float *__restrict__ r_mean,
                                           const float *__restrict__ r_var,
                                           float *__restrict__ save_mean,
                                           float *__restrict__ save_invstd,
                                           int64_t c, float eps) {
  const int64_t ch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ch < c) {
    save_mean[ch] = r_mean[ch];
    save_invstd[ch] = rsqrtf(r_var[ch] + eps);
  }
}

// kActKind: 0 = None, 1 = ReLU, 2 = ReLU6.
template <int kActKind>
__device__ __forceinline__ float ApplyBnActForward(float v) {
  if constexpr (kActKind == 1) {
    return v > 0.0f ? v : 0.0f;
  } else if constexpr (kActKind == 2) {
    return fminf(fmaxf(v, 0.0f), 6.0f);
  } else {
    return v;
  }
}

// Exact IEEE-754 RNE threshold check without FP32->T->FP32 round-trip casts:
// For BF16, prev representable value below 6.0 (0x40C0, even) is 5.96875
// (0x40BF, odd), so midpoint 5.984375f rounds to 6.0 and `bn_v < 5.984375f`
// is bit-exact to `Cast<float>(Cast<__nv_bfloat16>(bn_v)) < 6.0f`.
// For FP16, prev value below 6.0 (0x4600) is 5.99609375 (0x45FF), midpoint
// 5.998046875f; smallest subnormal is 2^-24, midpoint to 0 is 2^-25.
template <typename T, int kActKind>
__device__ __forceinline__ bool MaskBnActKeep(float x_v, float fwd_scale,
                                              float fwd_bias_eff) {
  if constexpr (kActKind == 0) {
    return true;
  } else {
    const float bn_v = fmaf(x_v, fwd_scale, fwd_bias_eff);
    constexpr float kPosLower =
        std::is_same_v<T, __half> ? 2.98023223876953125e-8f : 0.0f;
    if constexpr (kActKind == 1) {
      return bn_v > kPosLower;
    } else {
      constexpr float kRelu6Upper =
          std::is_same_v<T, __nv_bfloat16>
              ? 5.984375f
              : (std::is_same_v<T, __half> ? 5.998046875f : 6.0f);
      return (bn_v > kPosLower) && (bn_v < kRelu6Upper);
    }
  }
}

template <typename T, int kActKind>
__device__ __forceinline__ float MaskBnActGrad(float dy_v, float x_v,
                                               float fwd_scale,
                                               float fwd_bias_eff) {
  if constexpr (kActKind == 0) {
    return dy_v;
  } else {
    return MaskBnActKeep<T, kActKind>(x_v, fwd_scale, fwd_bias_eff) ? dy_v
                                                                    : 0.0f;
  }
}

template <typename T, int kActKind>
__device__ __forceinline__ void ApplyVecPairStream(const T *x_ptr, T *y_ptr,
                                                   float scale,
                                                   float bias_eff) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 x_raw = *reinterpret_cast<const uint4 *>(x_ptr);
    uint4 y_raw;
    const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
    auto *yh = reinterpret_cast<__nv_bfloat162 *>(&y_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __bfloat1622float2(xh[i]);
      const float y0 = ApplyBnActForward<kActKind>(fmaf(xf.x, scale, bias_eff));
      const float y1 = ApplyBnActForward<kActKind>(fmaf(xf.y, scale, bias_eff));
      yh[i] = __floats2bfloat162_rn(y0, y1);
    }
    *reinterpret_cast<uint4 *>(y_ptr) = y_raw;
  } else if constexpr (std::is_same_v<T, __half>) {
    const uint4 x_raw = *reinterpret_cast<const uint4 *>(x_ptr);
    uint4 y_raw;
    const auto *xh = reinterpret_cast<const __half2 *>(&x_raw);
    auto *yh = reinterpret_cast<__half2 *>(&y_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __half22float2(xh[i]);
      const float y0 = ApplyBnActForward<kActKind>(fmaf(xf.x, scale, bias_eff));
      const float y1 = ApplyBnActForward<kActKind>(fmaf(xf.y, scale, bias_eff));
      yh[i] = __floats2half2_rn(y0, y1);
    }
    *reinterpret_cast<uint4 *>(y_ptr) = y_raw;
  } else {
    constexpr int kVec = VecTraits<T>::kVec;
    float vals[kVec];
    VecTraits<T>::Load(x_ptr, vals);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      vals[i] = ApplyBnActForward<kActKind>(fmaf(vals[i], scale, bias_eff));
    }
    VecTraits<T>::Store(y_ptr, vals);
  }
}

template <typename T, int kActKind>
__device__ __forceinline__ void BwdReduceVecPairStream(
    const T *dy_ptr, const T *x_ptr, float mean_val, float fwd_scale,
    float fwd_bias_eff, float &local_dy, float &local_dy_xmu) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 dy_raw = *reinterpret_cast<const uint4 *>(dy_ptr);
    const uint4 x_raw = *reinterpret_cast<const uint4 *>(x_ptr);
    const auto *dyh = reinterpret_cast<const __nv_bfloat162 *>(&dy_raw);
    const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 dyf = __bfloat1622float2(dyh[i]);
      const float2 xf = __bfloat1622float2(xh[i]);
      const float m0 =
          MaskBnActGrad<T, kActKind>(dyf.x, xf.x, fwd_scale, fwd_bias_eff);
      const float m1 =
          MaskBnActGrad<T, kActKind>(dyf.y, xf.y, fwd_scale, fwd_bias_eff);
      local_dy += m0 + m1;
      local_dy_xmu = fmaf(m0, xf.x - mean_val, local_dy_xmu);
      local_dy_xmu = fmaf(m1, xf.y - mean_val, local_dy_xmu);
    }
  } else if constexpr (std::is_same_v<T, __half>) {
    const uint4 dy_raw = *reinterpret_cast<const uint4 *>(dy_ptr);
    const uint4 x_raw = *reinterpret_cast<const uint4 *>(x_ptr);
    const auto *dyh = reinterpret_cast<const __half2 *>(&dy_raw);
    const auto *xh = reinterpret_cast<const __half2 *>(&x_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 dyf = __half22float2(dyh[i]);
      const float2 xf = __half22float2(xh[i]);
      const float m0 =
          MaskBnActGrad<T, kActKind>(dyf.x, xf.x, fwd_scale, fwd_bias_eff);
      const float m1 =
          MaskBnActGrad<T, kActKind>(dyf.y, xf.y, fwd_scale, fwd_bias_eff);
      local_dy += m0 + m1;
      local_dy_xmu = fmaf(m0, xf.x - mean_val, local_dy_xmu);
      local_dy_xmu = fmaf(m1, xf.y - mean_val, local_dy_xmu);
    }
  } else {
    constexpr int kVec = VecTraits<T>::kVec;
    float dy_vals[kVec];
    float x_vals[kVec];
    VecTraits<T>::Load(dy_ptr, dy_vals);
    VecTraits<T>::Load(x_ptr, x_vals);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float m = MaskBnActGrad<T, kActKind>(dy_vals[i], x_vals[i],
                                                 fwd_scale, fwd_bias_eff);
      local_dy += m;
      local_dy_xmu = fmaf(m, x_vals[i] - mean_val, local_dy_xmu);
    }
  }
}

template <typename T, int kActKind>
__device__ __forceinline__ void BwdInputVecPairStream(
    const T *dy_ptr, const T *x_ptr, T *dx_ptr, float scale, float a_coeff,
    float b_coeff, float fwd_bias_eff, bool training) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 dy_raw = *reinterpret_cast<const uint4 *>(dy_ptr);
    uint4 x_raw;
    if (training || kActKind != 0) {
      x_raw = *reinterpret_cast<const uint4 *>(x_ptr);
    }
    uint4 dx_raw;
    const auto *dyh = reinterpret_cast<const __nv_bfloat162 *>(&dy_raw);
    const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
    auto *dxh = reinterpret_cast<__nv_bfloat162 *>(&dx_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 dyf = __bfloat1622float2(dyh[i]);
      if (training) {
        const float2 xf = __bfloat1622float2(xh[i]);
        const float m0 =
            MaskBnActGrad<T, kActKind>(dyf.x, xf.x, scale, fwd_bias_eff);
        const float m1 =
            MaskBnActGrad<T, kActKind>(dyf.y, xf.y, scale, fwd_bias_eff);
        const float d0 = fmaf(scale, m0, fmaf(a_coeff, xf.x, b_coeff));
        const float d1 = fmaf(scale, m1, fmaf(a_coeff, xf.y, b_coeff));
        dxh[i] = __floats2bfloat162_rn(d0, d1);
      } else if constexpr (kActKind != 0) {
        const float2 xf = __bfloat1622float2(xh[i]);
        const float m0 =
            MaskBnActGrad<T, kActKind>(dyf.x, xf.x, scale, fwd_bias_eff);
        const float m1 =
            MaskBnActGrad<T, kActKind>(dyf.y, xf.y, scale, fwd_bias_eff);
        dxh[i] = __floats2bfloat162_rn(m0 * scale, m1 * scale);
      } else {
        dxh[i] = __floats2bfloat162_rn(dyf.x * scale, dyf.y * scale);
      }
    }
    *reinterpret_cast<uint4 *>(dx_ptr) = dx_raw;
  } else if constexpr (std::is_same_v<T, __half>) {
    const uint4 dy_raw = *reinterpret_cast<const uint4 *>(dy_ptr);
    uint4 x_raw;
    if (training || kActKind != 0) {
      x_raw = *reinterpret_cast<const uint4 *>(x_ptr);
    }
    uint4 dx_raw;
    const auto *dyh = reinterpret_cast<const __half2 *>(&dy_raw);
    const auto *xh = reinterpret_cast<const __half2 *>(&x_raw);
    auto *dxh = reinterpret_cast<__half2 *>(&dx_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 dyf = __half22float2(dyh[i]);
      if (training) {
        const float2 xf = __half22float2(xh[i]);
        const float m0 =
            MaskBnActGrad<T, kActKind>(dyf.x, xf.x, scale, fwd_bias_eff);
        const float m1 =
            MaskBnActGrad<T, kActKind>(dyf.y, xf.y, scale, fwd_bias_eff);
        const float d0 = fmaf(scale, m0, fmaf(a_coeff, xf.x, b_coeff));
        const float d1 = fmaf(scale, m1, fmaf(a_coeff, xf.y, b_coeff));
        dxh[i] = __floats2half2_rn(d0, d1);
      } else if constexpr (kActKind != 0) {
        const float2 xf = __half22float2(xh[i]);
        const float m0 =
            MaskBnActGrad<T, kActKind>(dyf.x, xf.x, scale, fwd_bias_eff);
        const float m1 =
            MaskBnActGrad<T, kActKind>(dyf.y, xf.y, scale, fwd_bias_eff);
        dxh[i] = __floats2half2_rn(m0 * scale, m1 * scale);
      } else {
        dxh[i] = __floats2half2_rn(dyf.x * scale, dyf.y * scale);
      }
    }
    *reinterpret_cast<uint4 *>(dx_ptr) = dx_raw;
  } else {
    constexpr int kVec = VecTraits<T>::kVec;
    float dy_vals[kVec];
    VecTraits<T>::Load(dy_ptr, dy_vals);
    if (training) {
      float x_vals[kVec];
      VecTraits<T>::Load(x_ptr, x_vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float m = MaskBnActGrad<T, kActKind>(dy_vals[i], x_vals[i], scale,
                                                   fwd_bias_eff);
        dy_vals[i] = fmaf(scale, m, fmaf(a_coeff, x_vals[i], b_coeff));
      }
    } else if constexpr (kActKind != 0) {
      float x_vals[kVec];
      VecTraits<T>::Load(x_ptr, x_vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float m = MaskBnActGrad<T, kActKind>(dy_vals[i], x_vals[i], scale,
                                                   fwd_bias_eff);
        dy_vals[i] = m * scale;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        dy_vals[i] = dy_vals[i] * scale;
      }
    }
    VecTraits<T>::Store(dx_ptr, dy_vals);
  }
}

// Single-pass SMEM-cached BatchNorm2d (+ optional ReLU/ReLU6) Forward kernel
// for small spatial planes (e.g., 8x8 and 4x4, total_vecs <= 2048 -> <= 32 KB
// dynamic SMEM). Reads `x` ONCE from global memory into SMEM, computes exact
// shifted-sum stats + running stat update, and streams normalized+activated
// output back from SMEM (cuts launches 2-3x -> 1 and global reads 2x -> 1).
template <typename T, typename TParam, int kActKind>
__global__ void __launch_bounds__(kBlockSize)
    BatchNorm2dForwardSinglePassSmemKernel(
        const T *__restrict__ x, const TParam *__restrict__ gamma,
        const TParam *__restrict__ beta, float *__restrict__ save_mean,
        float *__restrict__ save_invstd, float *__restrict__ running_mean,
        float *__restrict__ running_var, T *__restrict__ y, int64_t n,
        int64_t c, int64_t hw, FastDivMod vec_hw_dm, uint32_t total_vecs,
        float momentum, float eps) {
  static_assert(VecTraits<T>::kVec > 1,
                "Single-pass SMEM BN requires vectorized type");
  constexpr int kVec = VecTraits<T>::kVec;
  extern __shared__ uint4 s_x_raw[];
  __shared__ float s_scale_bias[2];

  const int64_t ch = blockIdx.x;
  const int64_t vec_hw = hw / kVec;
  const float ref = common::cuda::Cast<float>(x[ch * hw]);
  float local_sum = 0.0f;
  float local_sum_sq = 0.0f;

  if (vec_hw >= kWarpSize) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & (kWarpSize - 1);
    for (int64_t ni = warp_id; ni < n; ni += kNumWarps) {
      const int64_t row_off = (ni * c + ch) * hw;
      const uint32_t smem_row = static_cast<uint32_t>(ni * vec_hw);
      for (int64_t v = lane; v < vec_hw; v += kWarpSize) {
        const uint4 raw =
            *reinterpret_cast<const uint4 *>(x + row_off + v * kVec);
        s_x_raw[smem_row + static_cast<uint32_t>(v)] = raw;
        float vals[kVec];
        VecTraits<T>::Load(reinterpret_cast<const T *>(&raw), vals);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float d = vals[i] - ref;
          local_sum += d;
          local_sum_sq = fmaf(d, d, local_sum_sq);
        }
      }
    }
  } else {
    for (uint32_t idx = threadIdx.x; idx < total_vecs; idx += kBlockSize) {
      uint32_t ni = 0;
      uint32_t v = 0;
      vec_hw_dm.DivMod(idx, ni, v);
      const int64_t off = (static_cast<int64_t>(ni) * c + ch) * hw +
                          static_cast<int64_t>(v) * kVec;
      const uint4 raw = *reinterpret_cast<const uint4 *>(x + off);
      s_x_raw[idx] = raw;
      float vals[kVec];
      VecTraits<T>::Load(reinterpret_cast<const T *>(&raw), vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float d = vals[i] - ref;
        local_sum += d;
        local_sum_sq = fmaf(d, d, local_sum_sq);
      }
    }
  }

  const float2 sums = BlockSumFloat2(make_float2(local_sum, local_sum_sq));
  if (threadIdx.x == 0) {
    const float total_cnt = static_cast<float>(n * hw);
    const float mean_d = sums.x / total_cnt;
    WelfordData total{ref + mean_d, fmaxf(0.0f, sums.y - sums.x * mean_d),
                      total_cnt};
    WriteBnStats(ch, total, save_mean, save_invstd, running_mean, running_var,
                 momentum, eps);
    const float g =
        gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
    const float b =
        beta != nullptr ? common::cuda::Cast<float>(beta[ch]) : 0.0f;
    const float invstd = rsqrtf(total.m2 / total_cnt + eps);
    const float scale = invstd * g;
    s_scale_bias[0] = scale;
    s_scale_bias[1] = fmaf(-total.mean, scale, b);
  }
  __syncthreads();

  const float scale = s_scale_bias[0];
  const float bias_eff = s_scale_bias[1];

  if (vec_hw >= kWarpSize) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & (kWarpSize - 1);
    for (int64_t ni = warp_id; ni < n; ni += kNumWarps) {
      const int64_t row_off = (ni * c + ch) * hw;
      const uint32_t smem_row = static_cast<uint32_t>(ni * vec_hw);
      for (int64_t v = lane; v < vec_hw; v += kWarpSize) {
        const uint4 raw = s_x_raw[smem_row + static_cast<uint32_t>(v)];
        ApplyVecPairStream<T, kActKind>(reinterpret_cast<const T *>(&raw),
                                        y + row_off + v * kVec, scale,
                                        bias_eff);
      }
    }
  } else {
    for (uint32_t idx = threadIdx.x; idx < total_vecs; idx += kBlockSize) {
      uint32_t ni = 0;
      uint32_t v = 0;
      vec_hw_dm.DivMod(idx, ni, v);
      const int64_t off = (static_cast<int64_t>(ni) * c + ch) * hw +
                          static_cast<int64_t>(v) * kVec;
      const uint4 raw = s_x_raw[idx];
      ApplyVecPairStream<T, kActKind>(reinterpret_cast<const T *>(&raw),
                                      y + off, scale, bias_eff);
    }
  }
}

// Single-pass SMEM-cached BatchNorm2d (+ optional ReLU/ReLU6) Backward kernel
// for small spatial planes (total_vecs <= 1024 -> <= 32 KB dynamic SMEM).
// Pass 1 loads (x, dy) ONCE from global memory, applies activation mask
// in-place to `dy` before caching in `s_dy_raw`, and reduces sum_dy /
// sum_dy_xhat. Pass 2 computes `dx` directly from SMEM with zero re-masking!
template <typename T, int kActKind>
__device__ __forceinline__ void BwdSmemMaskAndAccum(
    const uint4 &x_raw, uint4 &dy_raw, float mean_val, float scale,
    float fwd_bias_eff, float &local_dy, float &local_dy_xmu) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
    const auto *dyh = reinterpret_cast<const __nv_bfloat162 *>(&dy_raw);
    auto *dy_u32 = reinterpret_cast<uint32_t *>(&dy_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __bfloat1622float2(xh[i]);
      const float2 dyf = __bfloat1622float2(dyh[i]);
      if constexpr (kActKind != 0) {
        const bool k0 = MaskBnActKeep<T, kActKind>(xf.x, scale, fwd_bias_eff);
        const bool k1 = MaskBnActKeep<T, kActKind>(xf.y, scale, fwd_bias_eff);
        dy_u32[i] &= (k0 ? 0x0000FFFFU : 0U) | (k1 ? 0xFFFF0000U : 0U);
        const float m0 = k0 ? dyf.x : 0.0f;
        const float m1 = k1 ? dyf.y : 0.0f;
        local_dy += m0 + m1;
        local_dy_xmu = fmaf(m0, xf.x - mean_val, local_dy_xmu);
        local_dy_xmu = fmaf(m1, xf.y - mean_val, local_dy_xmu);
      } else {
        local_dy += dyf.x + dyf.y;
        local_dy_xmu = fmaf(dyf.x, xf.x - mean_val, local_dy_xmu);
        local_dy_xmu = fmaf(dyf.y, xf.y - mean_val, local_dy_xmu);
      }
    }
  } else if constexpr (std::is_same_v<T, __half>) {
    const auto *xh = reinterpret_cast<const __half2 *>(&x_raw);
    const auto *dyh = reinterpret_cast<const __half2 *>(&dy_raw);
    auto *dy_u32 = reinterpret_cast<uint32_t *>(&dy_raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __half22float2(xh[i]);
      const float2 dyf = __half22float2(dyh[i]);
      if constexpr (kActKind != 0) {
        const bool k0 = MaskBnActKeep<T, kActKind>(xf.x, scale, fwd_bias_eff);
        const bool k1 = MaskBnActKeep<T, kActKind>(xf.y, scale, fwd_bias_eff);
        dy_u32[i] &= (k0 ? 0x0000FFFFU : 0U) | (k1 ? 0xFFFF0000U : 0U);
        const float m0 = k0 ? dyf.x : 0.0f;
        const float m1 = k1 ? dyf.y : 0.0f;
        local_dy += m0 + m1;
        local_dy_xmu = fmaf(m0, xf.x - mean_val, local_dy_xmu);
        local_dy_xmu = fmaf(m1, xf.y - mean_val, local_dy_xmu);
      } else {
        local_dy += dyf.x + dyf.y;
        local_dy_xmu = fmaf(dyf.x, xf.x - mean_val, local_dy_xmu);
        local_dy_xmu = fmaf(dyf.y, xf.y - mean_val, local_dy_xmu);
      }
    }
  } else {
    constexpr int kVec = VecTraits<T>::kVec;
    float xf[kVec];
    float dyf[kVec];
    VecTraits<T>::Load(reinterpret_cast<const T *>(&x_raw), xf);
    VecTraits<T>::Load(reinterpret_cast<const T *>(&dy_raw), dyf);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float m =
          MaskBnActGrad<T, kActKind>(dyf[i], xf[i], scale, fwd_bias_eff);
      dyf[i] = m;
      local_dy += m;
      local_dy_xmu = fmaf(m, xf[i] - mean_val, local_dy_xmu);
    }
    if constexpr (kActKind != 0) {
      VecTraits<T>::Store(reinterpret_cast<T *>(&dy_raw), dyf);
    }
  }
}

template <typename T, typename TParam, int kActKind, bool kCacheX = true>
__global__ void __launch_bounds__(kBlockSize)
    BatchNorm2dBackwardSinglePassSmemKernel(
        const T *__restrict__ dy, const T *__restrict__ x,
        const TParam *__restrict__ gamma, const TParam *__restrict__ beta,
        const float *__restrict__ save_mean,
        const float *__restrict__ save_invstd, float *__restrict__ sum_dy_out,
        float *__restrict__ sum_dy_xhat_out, T *__restrict__ dx, int64_t n,
        int64_t c, int64_t hw, FastDivMod vec_hw_dm, uint32_t total_vecs,
        bool training) {
  static_assert(VecTraits<T>::kVec > 1,
                "Single-pass SMEM BN backward requires vectorized type");
  constexpr int kVec = VecTraits<T>::kVec;
  extern __shared__ uint4 s_buf[];
  __shared__ float s_ab[2];

  uint4 *s_dy_raw = kCacheX ? (s_buf + total_vecs) : s_buf;
  uint4 *s_x_raw = s_buf;

  const int64_t ch = blockIdx.x;
  const int64_t vec_hw = hw / kVec;
  const float mean_val = save_mean[ch];
  const float invstd_val = save_invstd[ch];
  const float g =
      gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float scale = g * invstd_val;
  float fwd_bias_eff = 0.0f;
  if constexpr (kActKind != 0) {
    const float b =
        beta != nullptr ? common::cuda::Cast<float>(beta[ch]) : 0.0f;
    fwd_bias_eff = fmaf(-mean_val, scale, b);
  }

  float local_dy = 0.0f;
  float local_dy_xmu = 0.0f;

  if (vec_hw >= kWarpSize) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & (kWarpSize - 1);
    for (int64_t ni = warp_id; ni < n; ni += kNumWarps) {
      const int64_t row_off = (ni * c + ch) * hw;
      const uint32_t smem_row = static_cast<uint32_t>(ni * vec_hw);
      for (int64_t v = lane; v < vec_hw; v += kWarpSize) {
        const int64_t off = row_off + v * kVec;
        const uint32_t idx = smem_row + static_cast<uint32_t>(v);
        const uint4 x_raw = *reinterpret_cast<const uint4 *>(x + off);
        uint4 dy_raw = *reinterpret_cast<const uint4 *>(dy + off);
        if constexpr (kCacheX) {
          s_x_raw[idx] = x_raw;
        }
        BwdSmemMaskAndAccum<T, kActKind>(x_raw, dy_raw, mean_val, scale,
                                         fwd_bias_eff, local_dy, local_dy_xmu);
        s_dy_raw[idx] = dy_raw;
      }
    }
  } else {
    for (uint32_t idx = threadIdx.x; idx < total_vecs; idx += kBlockSize) {
      uint32_t ni = 0;
      uint32_t v = 0;
      vec_hw_dm.DivMod(idx, ni, v);
      const int64_t off = (static_cast<int64_t>(ni) * c + ch) * hw +
                          static_cast<int64_t>(v) * kVec;
      const uint4 x_raw = *reinterpret_cast<const uint4 *>(x + off);
      uint4 dy_raw = *reinterpret_cast<const uint4 *>(dy + off);
      if constexpr (kCacheX) {
        s_x_raw[idx] = x_raw;
      }
      BwdSmemMaskAndAccum<T, kActKind>(x_raw, dy_raw, mean_val, scale,
                                       fwd_bias_eff, local_dy, local_dy_xmu);
      s_dy_raw[idx] = dy_raw;
    }
  }

  const float2 total = BlockSumFloat2(make_float2(local_dy, local_dy_xmu));
  if (threadIdx.x == 0) {
    const float sum_dy_val = total.x;
    const float sum_dy_xhat_val = total.y * invstd_val;
    sum_dy_out[ch] = sum_dy_val;
    sum_dy_xhat_out[ch] = sum_dy_xhat_val;
    const float inv_m = 1.0f / static_cast<float>(n * hw);
    const float mean_dy = sum_dy_val * inv_m;
    const float c_xmu = invstd_val * sum_dy_xhat_val * inv_m;
    s_ab[0] = -scale * c_xmu;
    s_ab[1] = scale * fmaf(mean_val, c_xmu, -mean_dy);
  }
  __syncthreads();

  const float a_coeff = s_ab[0];
  const float b_coeff = s_ab[1];

  if (vec_hw >= kWarpSize) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & (kWarpSize - 1);
    for (int64_t ni = warp_id; ni < n; ni += kNumWarps) {
      const int64_t row_off = (ni * c + ch) * hw;
      const uint32_t smem_row = static_cast<uint32_t>(ni * vec_hw);
      for (int64_t v = lane; v < vec_hw; v += kWarpSize) {
        const int64_t off = row_off + v * kVec;
        const uint32_t idx = smem_row + static_cast<uint32_t>(v);
        const uint4 dy_raw = s_dy_raw[idx];
        if constexpr (kCacheX) {
          const uint4 x_raw = training ? s_x_raw[idx] : make_uint4(0, 0, 0, 0);
          BwdInputVecPairStream<T, 0>(reinterpret_cast<const T *>(&dy_raw),
                                      reinterpret_cast<const T *>(&x_raw),
                                      dx + off, scale, a_coeff, b_coeff, 0.0f,
                                      training);
        } else {
          BwdInputVecPairStream<T, 0>(reinterpret_cast<const T *>(&dy_raw),
                                      x + off, dx + off, scale, a_coeff,
                                      b_coeff, 0.0f, training);
        }
      }
    }
  } else {
    for (uint32_t idx = threadIdx.x; idx < total_vecs; idx += kBlockSize) {
      uint32_t ni = 0;
      uint32_t v = 0;
      vec_hw_dm.DivMod(idx, ni, v);
      const int64_t off = (static_cast<int64_t>(ni) * c + ch) * hw +
                          static_cast<int64_t>(v) * kVec;
      const uint4 dy_raw = s_dy_raw[idx];
      if constexpr (kCacheX) {
        const uint4 x_raw = training ? s_x_raw[idx] : make_uint4(0, 0, 0, 0);
        // `s_dy_raw` is already activation-masked in Pass 1 -> pass kActKind =
        // 0.
        BwdInputVecPairStream<T, 0>(reinterpret_cast<const T *>(&dy_raw),
                                    reinterpret_cast<const T *>(&x_raw),
                                    dx + off, scale, a_coeff, b_coeff, 0.0f,
                                    training);
      } else {
        BwdInputVecPairStream<T, 0>(reinterpret_cast<const T *>(&dy_raw),
                                    x + off, dx + off, scale, a_coeff, b_coeff,
                                    0.0f, training);
      }
    }
  }
}

// Zero-SMEM L2-resident Single-Pass BatchNorm2d Forward kernel for medium
// L2-hot planes (e.g. 16x16 BF16 bs=128 -> 9 MB layer << 48 MB L2). Keeps
// 0 bytes dynamic SMEM -> 100% occupancy (6 CTAs/SM on L4) while eliminating
// Stage 2 + ApplyWarp kernel launches.
template <typename T, typename TParam, int kActKind>
__global__ void __launch_bounds__(kBlockSize)
    BatchNorm2dForwardSinglePassL2Kernel(
        const T *__restrict__ x, const TParam *__restrict__ gamma,
        const TParam *__restrict__ beta, float *__restrict__ save_mean,
        float *__restrict__ save_invstd, float *__restrict__ running_mean,
        float *__restrict__ running_var, T *__restrict__ y, int64_t n,
        int64_t c, int64_t hw, float momentum, float eps) {
  static_assert(VecTraits<T>::kVec > 1,
                "Single-pass L2 BN requires vectorized type");
  constexpr int kVec = VecTraits<T>::kVec;
  __shared__ float s_scale_bias[2];

  const int64_t ch = blockIdx.x;
  const int64_t vec_hw = hw / kVec;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const float ref = common::cuda::Cast<float>(x[ch * hw]);
  float local_sum = 0.0f;
  float local_sum_sq = 0.0f;

  for (int64_t ni = warp_id; ni < n; ni += kNumWarps) {
    const int64_t row_off = (ni * c + ch) * hw;
    for (int64_t v = lane; v < vec_hw; v += kWarpSize) {
      const uint4 raw =
          *reinterpret_cast<const uint4 *>(x + row_off + v * kVec);
      float vals[kVec];
      VecTraits<T>::Load(reinterpret_cast<const T *>(&raw), vals);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float d = vals[i] - ref;
        local_sum += d;
        local_sum_sq = fmaf(d, d, local_sum_sq);
      }
    }
  }

  const float2 sums = BlockSumFloat2(make_float2(local_sum, local_sum_sq));
  if (threadIdx.x == 0) {
    const float total_cnt = static_cast<float>(n * hw);
    const float mean_d = sums.x / total_cnt;
    WelfordData total{ref + mean_d, fmaxf(0.0f, sums.y - sums.x * mean_d),
                      total_cnt};
    WriteBnStats(ch, total, save_mean, save_invstd, running_mean, running_var,
                 momentum, eps);
    const float g =
        gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
    const float b =
        beta != nullptr ? common::cuda::Cast<float>(beta[ch]) : 0.0f;
    const float invstd = rsqrtf(total.m2 / total_cnt + eps);
    const float scale = invstd * g;
    s_scale_bias[0] = scale;
    s_scale_bias[1] = fmaf(-total.mean, scale, b);
  }
  __syncthreads();

  const float scale = s_scale_bias[0];
  const float bias_eff = s_scale_bias[1];

  const int64_t last_ni =
      (warp_id < n) ? (warp_id + ((n - 1 - warp_id) / kNumWarps) * kNumWarps)
                    : -1;
  for (int64_t ni = last_ni; ni >= 0; ni -= kNumWarps) {
    const int64_t row_off = (ni * c + ch) * hw;
    for (int64_t v = lane; v < vec_hw; v += kWarpSize) {
      ApplyVecPairStream<T, kActKind>(x + row_off + v * kVec,
                                      y + row_off + v * kVec, scale, bias_eff);
    }
  }
}

// Lightweight 1-bit-mask SMEM + L2-resident Single-Pass BatchNorm2d Backward
// kernel for medium L2-hot planes (e.g. 16x16 BF16 bs=128 -> only 4 KB SMEM
// for 1-bit ReLU/ReLU6 keep-mask -> 6 CTAs/SM 100% occupancy on L4, zero
// Stage 2 / BackwardInputWarp launches, zero Pass-2 activation recomputation).
template <typename T, typename TParam, int kActKind>
__global__ void __launch_bounds__(kBlockSize)
    BatchNorm2dBackwardSinglePassMaskSmemKernel(
        const T *__restrict__ dy, const T *__restrict__ x,
        const TParam *__restrict__ gamma, const TParam *__restrict__ beta,
        const float *__restrict__ save_mean,
        const float *__restrict__ save_invstd, float *__restrict__ sum_dy_out,
        float *__restrict__ sum_dy_xhat_out, T *__restrict__ dx, int64_t n,
        int64_t c, int64_t hw, bool training) {
  static_assert(VecTraits<T>::kVec > 1,
                "Single-pass mask SMEM BN backward requires vectorized type");
  constexpr int kVec = VecTraits<T>::kVec;
  extern __shared__ uint8_t s_mask[];
  __shared__ float s_ab[2];

  const int64_t ch = blockIdx.x;
  const int64_t vec_hw = hw / kVec;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kWarpSize - 1);

  const float mean_val = save_mean[ch];
  const float invstd_val = save_invstd[ch];
  const float g =
      gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float scale = g * invstd_val;
  float fwd_bias_eff = 0.0f;
  if constexpr (kActKind != 0) {
    const float b =
        beta != nullptr ? common::cuda::Cast<float>(beta[ch]) : 0.0f;
    fwd_bias_eff = fmaf(-mean_val, scale, b);
  }

  float local_dy = 0.0f;
  float local_dy_xmu = 0.0f;

  for (int64_t ni = warp_id; ni < n; ni += kNumWarps) {
    const int64_t row_off = (ni * c + ch) * hw;
    const uint32_t smem_row = static_cast<uint32_t>(ni * vec_hw);
    for (int64_t v = lane; v < vec_hw; v += kWarpSize) {
      const int64_t off = row_off + v * kVec;
      const uint4 x_raw = *reinterpret_cast<const uint4 *>(x + off);
      const uint4 dy_raw = *reinterpret_cast<const uint4 *>(dy + off);
      uint8_t bits = 0U;
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
        const auto *dyh = reinterpret_cast<const __nv_bfloat162 *>(&dy_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 xf = __bfloat1622float2(xh[i]);
          const float2 dyf = __bfloat1622float2(dyh[i]);
          if constexpr (kActKind != 0) {
            const bool k0 =
                MaskBnActKeep<T, kActKind>(xf.x, scale, fwd_bias_eff);
            const bool k1 =
                MaskBnActKeep<T, kActKind>(xf.y, scale, fwd_bias_eff);
            if (k0) bits |= static_cast<uint8_t>(1U << (2 * i));
            if (k1) bits |= static_cast<uint8_t>(1U << (2 * i + 1));
            const float m0 = k0 ? dyf.x : 0.0f;
            const float m1 = k1 ? dyf.y : 0.0f;
            local_dy += m0 + m1;
            local_dy_xmu = fmaf(m0, xf.x - mean_val, local_dy_xmu);
            local_dy_xmu = fmaf(m1, xf.y - mean_val, local_dy_xmu);
          } else {
            local_dy += dyf.x + dyf.y;
            local_dy_xmu = fmaf(dyf.x, xf.x - mean_val, local_dy_xmu);
            local_dy_xmu = fmaf(dyf.y, xf.y - mean_val, local_dy_xmu);
          }
        }
      } else if constexpr (std::is_same_v<T, __half>) {
        const auto *xh = reinterpret_cast<const __half2 *>(&x_raw);
        const auto *dyh = reinterpret_cast<const __half2 *>(&dy_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 xf = __half22float2(xh[i]);
          const float2 dyf = __half22float2(dyh[i]);
          if constexpr (kActKind != 0) {
            const bool k0 =
                MaskBnActKeep<T, kActKind>(xf.x, scale, fwd_bias_eff);
            const bool k1 =
                MaskBnActKeep<T, kActKind>(xf.y, scale, fwd_bias_eff);
            if (k0) bits |= static_cast<uint8_t>(1U << (2 * i));
            if (k1) bits |= static_cast<uint8_t>(1U << (2 * i + 1));
            const float m0 = k0 ? dyf.x : 0.0f;
            const float m1 = k1 ? dyf.y : 0.0f;
            local_dy += m0 + m1;
            local_dy_xmu = fmaf(m0, xf.x - mean_val, local_dy_xmu);
            local_dy_xmu = fmaf(m1, xf.y - mean_val, local_dy_xmu);
          } else {
            local_dy += dyf.x + dyf.y;
            local_dy_xmu = fmaf(dyf.x, xf.x - mean_val, local_dy_xmu);
            local_dy_xmu = fmaf(dyf.y, xf.y - mean_val, local_dy_xmu);
          }
        }
      } else {
        float xf[kVec];
        float dyf[kVec];
        VecTraits<T>::Load(reinterpret_cast<const T *>(&x_raw), xf);
        VecTraits<T>::Load(reinterpret_cast<const T *>(&dy_raw), dyf);
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          if constexpr (kActKind != 0) {
            const bool keep =
                MaskBnActKeep<T, kActKind>(xf[i], scale, fwd_bias_eff);
            if (keep) bits |= static_cast<uint8_t>(1U << i);
            const float m = keep ? dyf[i] : 0.0f;
            local_dy += m;
            local_dy_xmu = fmaf(m, xf[i] - mean_val, local_dy_xmu);
          } else {
            local_dy += dyf[i];
            local_dy_xmu = fmaf(dyf[i], xf[i] - mean_val, local_dy_xmu);
          }
        }
      }
      if constexpr (kActKind != 0) {
        s_mask[smem_row + static_cast<uint32_t>(v)] = bits;
      }
    }
  }

  const float2 total = BlockSumFloat2(make_float2(local_dy, local_dy_xmu));
  if (threadIdx.x == 0) {
    const float sum_dy_val = total.x;
    const float sum_dy_xhat_val = total.y * invstd_val;
    sum_dy_out[ch] = sum_dy_val;
    sum_dy_xhat_out[ch] = sum_dy_xhat_val;
    const float inv_m = 1.0f / static_cast<float>(n * hw);
    const float mean_dy = sum_dy_val * inv_m;
    const float c_xmu = invstd_val * sum_dy_xhat_val * inv_m;
    s_ab[0] = -scale * c_xmu;
    s_ab[1] = scale * fmaf(mean_val, c_xmu, -mean_dy);
  }
  __syncthreads();

  const float a_coeff = s_ab[0];
  const float b_coeff = s_ab[1];

  const int64_t last_ni =
      (warp_id < n) ? (warp_id + ((n - 1 - warp_id) / kNumWarps) * kNumWarps)
                    : -1;
  for (int64_t ni = last_ni; ni >= 0; ni -= kNumWarps) {
    const int64_t row_off = (ni * c + ch) * hw;
    const uint32_t smem_row = static_cast<uint32_t>(ni * vec_hw);
    for (int64_t v = lane; v < vec_hw; v += kWarpSize) {
      const int64_t off = row_off + v * kVec;
      const uint4 dy_raw = *reinterpret_cast<const uint4 *>(dy + off);
      uint4 x_raw;
      if (training) {
        x_raw = *reinterpret_cast<const uint4 *>(x + off);
      }
      const uint8_t bits =
          (kActKind != 0) ? s_mask[smem_row + static_cast<uint32_t>(v)] : 0xFFU;
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        uint4 dx_raw;
        const auto *dyh = reinterpret_cast<const __nv_bfloat162 *>(&dy_raw);
        const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
        auto *dxh = reinterpret_cast<__nv_bfloat162 *>(&dx_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 dyf = __bfloat1622float2(dyh[i]);
          const float m0 =
              (kActKind == 0 || (bits & (1U << (2 * i)))) ? dyf.x : 0.0f;
          const float m1 =
              (kActKind == 0 || (bits & (1U << (2 * i + 1)))) ? dyf.y : 0.0f;
          if (training) {
            const float2 xf = __bfloat1622float2(xh[i]);
            dxh[i] = __floats2bfloat162_rn(
                fmaf(scale, m0, fmaf(a_coeff, xf.x, b_coeff)),
                fmaf(scale, m1, fmaf(a_coeff, xf.y, b_coeff)));
          } else {
            dxh[i] = __floats2bfloat162_rn(m0 * scale, m1 * scale);
          }
        }
        *reinterpret_cast<uint4 *>(dx + off) = dx_raw;
      } else if constexpr (std::is_same_v<T, __half>) {
        uint4 dx_raw;
        const auto *dyh = reinterpret_cast<const __half2 *>(&dy_raw);
        const auto *xh = reinterpret_cast<const __half2 *>(&x_raw);
        auto *dxh = reinterpret_cast<__half2 *>(&dx_raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 dyf = __half22float2(dyh[i]);
          const float m0 =
              (kActKind == 0 || (bits & (1U << (2 * i)))) ? dyf.x : 0.0f;
          const float m1 =
              (kActKind == 0 || (bits & (1U << (2 * i + 1)))) ? dyf.y : 0.0f;
          if (training) {
            const float2 xf = __half22float2(xh[i]);
            dxh[i] = __floats2half2_rn(
                fmaf(scale, m0, fmaf(a_coeff, xf.x, b_coeff)),
                fmaf(scale, m1, fmaf(a_coeff, xf.y, b_coeff)));
          } else {
            dxh[i] = __floats2half2_rn(m0 * scale, m1 * scale);
          }
        }
        *reinterpret_cast<uint4 *>(dx + off) = dx_raw;
      } else {
        float dyf[kVec];
        VecTraits<T>::Load(reinterpret_cast<const T *>(&dy_raw), dyf);
        if (training) {
          float xf[kVec];
          VecTraits<T>::Load(reinterpret_cast<const T *>(&x_raw), xf);
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            const float m =
                (kActKind == 0 || (bits & (1U << i))) ? dyf[i] : 0.0f;
            dyf[i] = fmaf(scale, m, fmaf(a_coeff, xf[i], b_coeff));
          }
        } else {
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            const float m =
                (kActKind == 0 || (bits & (1U << i))) ? dyf[i] : 0.0f;
            dyf[i] = m * scale;
          }
        }
        VecTraits<T>::Store(dx + off, dyf);
      }
    }
  }
}

// Zero-div warp-per-row vectorized Apply kernel for vec_hw >= 32 and n >= 8.
// Grid: (ceil(n / kNumWarps), c), Block: kBlockSize (256).
template <typename T, typename TParam, int kActKind>
__global__ void __launch_bounds__(kBlockSize)
    BatchNorm2dApplyWarpKernel(const T *__restrict__ x,
                               const TParam *__restrict__ gamma,
                               const TParam *__restrict__ beta,
                               const float *__restrict__ mean,
                               const float *__restrict__ invstd,
                               T *__restrict__ y, int64_t n, int64_t c,
                               int64_t hw) {
  constexpr int kVec = VecTraits<T>::kVec;
  const int64_t ch = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int64_t ni = static_cast<int64_t>(blockIdx.x) * kNumWarps + warp_id;
  if (ni >= n) {
    return;
  }
  const float mean_val = mean[ch];
  const float g =
      gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float b = beta != nullptr ? common::cuda::Cast<float>(beta[ch]) : 0.0f;
  const float scale = invstd[ch] * g;
  const float bias_eff = fmaf(-mean_val, scale, b);

  const int64_t vec_hw = hw / kVec;
  const int64_t row_off = (ni * c + ch) * hw;
  const T *x_row = x + row_off;
  T *y_row = y + row_off;
  int64_t v = lane;
  for (; v + kWarpSize < vec_hw; v += 2 * kWarpSize) {
    ApplyVecPairStream<T, kActKind>(x_row + v * kVec, y_row + v * kVec, scale,
                                    bias_eff);
    ApplyVecPairStream<T, kActKind>(x_row + (v + kWarpSize) * kVec,
                                    y_row + (v + kWarpSize) * kVec, scale,
                                    bias_eff);
  }
  if (v < vec_hw) {
    ApplyVecPairStream<T, kActKind>(x_row + v * kVec, y_row + v * kVec, scale,
                                    bias_eff);
  }
}

// Channel-grouped vectorized Apply kernel: Grid (blocks_per_ch, c).
// Loads mean/invstd/gamma/beta once per channel block, zero per-element div.
template <typename T, typename TParam, bool kVectorized, int kActKind>
__global__ void BatchNorm2dApplyChannelKernel(
    const T *__restrict__ x, const TParam *__restrict__ gamma,
    const TParam *__restrict__ beta, const float *__restrict__ mean,
    const float *__restrict__ invstd, T *__restrict__ y, int64_t n, int64_t c,
    int64_t hw, FastDivMod vec_hw_dm) {
  const int64_t ch = blockIdx.y;
  const float mean_val = mean[ch];
  const float g =
      gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float b = beta != nullptr ? common::cuda::Cast<float>(beta[ch]) : 0.0f;
  const float scale = invstd[ch] * g;
  const float bias_eff = fmaf(-mean_val, scale, b);

  if constexpr (kVectorized && VecTraits<T>::kVec > 1) {
    constexpr int kVec = VecTraits<T>::kVec;
    const int64_t vec_hw = hw / kVec;
    const int64_t total_vecs = n * vec_hw;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) {
      return;
    }
    int64_t ni = 0;
    int64_t v = 0;
    if (total_vecs < (1LL << 31)) {
      uint32_t q = 0;
      uint32_t r = 0;
      vec_hw_dm.DivMod(static_cast<uint32_t>(idx), q, r);
      ni = q;
      v = r;
    } else {
      ni = idx / vec_hw;
      v = idx % vec_hw;
    }
    const int64_t off = (ni * c + ch) * hw + v * kVec;
    ApplyVecPairStream<T, kActKind>(x + off, y + off, scale, bias_eff);
  } else {
    const int64_t m = n * hw;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= m) {
      return;
    }
    int64_t ni = 0;
    int64_t s = 0;
    if (m < (1LL << 31)) {
      uint32_t q = 0;
      uint32_t r = 0;
      vec_hw_dm.DivMod(static_cast<uint32_t>(idx), q, r);
      ni = q;
      s = r;
    } else {
      ni = idx / hw;
      s = idx % hw;
    }
    const int64_t off = (ni * c + ch) * hw + s;
    const float xv = common::cuda::Cast<float>(x[off]);
    y[off] = common::cuda::Cast<T>(
        ApplyBnActForward<kActKind>(fmaf(xv, scale, bias_eff)));
  }
}

// Fallback 1D Apply kernel for very large c (> 65535).
template <typename T, typename TParam, int kActKind>
__global__ void BatchNorm2dApplyFlatKernel(const T *__restrict__ x,
                                           const TParam *__restrict__ gamma,
                                           const TParam *__restrict__ beta,
                                           const float *__restrict__ mean,
                                           const float *__restrict__ invstd,
                                           T *__restrict__ y, int64_t total,
                                           int64_t c, int64_t hw) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ch = (idx / hw) % c;
  const float norm =
      (common::cuda::Cast<float>(x[idx]) - mean[ch]) * invstd[ch];
  const float g =
      gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float b = beta != nullptr ? common::cuda::Cast<float>(beta[ch]) : 0.0f;
  y[idx] = common::cuda::Cast<T>(ApplyBnActForward<kActKind>(fmaf(norm, g, b)));
}

// Multi-CTA vectorized backward reduction: computes sum(dy) and sum(dy * (x -
// mean)), optionally fusing ReLU/ReLU6 gradient mask in registers.
template <typename T, typename TParam, bool kVectorized, int kActKind>
__global__ void __launch_bounds__(kBlockSize)
    BatchNorm2dBackwardReduceStage1Kernel(
        const T *__restrict__ dy, const T *__restrict__ x,
        const TParam *__restrict__ gamma, const TParam *__restrict__ beta,
        const float *__restrict__ mean, const float *__restrict__ invstd,
        float *__restrict__ partial, float *__restrict__ sum_dy_out,
        float *__restrict__ sum_dy_xhat_out, int64_t n, int64_t c, int64_t hw,
        FastDivMod vec_hw_dm) {
  const int64_t ch = blockIdx.x;
  const int bx = blockIdx.y;
  const int n_blocks = gridDim.y;

  const int64_t n_start = (n * bx) / n_blocks;
  const int64_t n_end = (n * (bx + 1)) / n_blocks;
  const int64_t n_cnt = n_end - n_start;

  const float mean_val = mean[ch];
  float fwd_scale = 0.0f;
  float fwd_bias_eff = 0.0f;
  if constexpr (kActKind != 0) {
    const float g =
        gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
    const float b =
        beta != nullptr ? common::cuda::Cast<float>(beta[ch]) : 0.0f;
    fwd_scale = invstd[ch] * g;
    fwd_bias_eff = fmaf(-mean_val, fwd_scale, b);
  }
  float local_dy = 0.0f;
  float local_dy_xmu = 0.0f;

  if constexpr (kVectorized && VecTraits<T>::kVec > 1) {
    constexpr int kVec = VecTraits<T>::kVec;
    const int64_t vec_hw = hw / kVec;
    if (vec_hw >= kWarpSize) {
      const int warp_id = threadIdx.x >> 5;
      const int lane = threadIdx.x & (kWarpSize - 1);
      for (int64_t ni = n_start + warp_id; ni < n_end; ni += kNumWarps) {
        const int64_t base = (ni * c + ch) * hw;
        const T *dy_row = dy + base;
        const T *x_row = x + base;
        int64_t v = lane;
        for (; v + kWarpSize < vec_hw; v += 2 * kWarpSize) {
          BwdReduceVecPairStream<T, kActKind>(
              dy_row + v * kVec, x_row + v * kVec, mean_val, fwd_scale,
              fwd_bias_eff, local_dy, local_dy_xmu);
          BwdReduceVecPairStream<T, kActKind>(
              dy_row + (v + kWarpSize) * kVec, x_row + (v + kWarpSize) * kVec,
              mean_val, fwd_scale, fwd_bias_eff, local_dy, local_dy_xmu);
        }
        if (v < vec_hw) {
          BwdReduceVecPairStream<T, kActKind>(
              dy_row + v * kVec, x_row + v * kVec, mean_val, fwd_scale,
              fwd_bias_eff, local_dy, local_dy_xmu);
        }
      }
    } else {
      const int64_t total_vecs = n_cnt * vec_hw;
      if (total_vecs < (1LL << 31)) {
        for (uint32_t idx = threadIdx.x;
             idx < static_cast<uint32_t>(total_vecs); idx += kBlockSize) {
          uint32_t ni_rel = 0;
          uint32_t v = 0;
          vec_hw_dm.DivMod(idx, ni_rel, v);
          const int64_t off = ((n_start + ni_rel) * c + ch) * hw +
                              static_cast<int64_t>(v) * kVec;
          BwdReduceVecPairStream<T, kActKind>(dy + off, x + off, mean_val,
                                              fwd_scale, fwd_bias_eff, local_dy,
                                              local_dy_xmu);
        }
      } else {
        for (int64_t idx = threadIdx.x; idx < total_vecs; idx += kBlockSize) {
          const int64_t ni = n_start + idx / vec_hw;
          const int64_t v = idx % vec_hw;
          const int64_t off = (ni * c + ch) * hw + v * kVec;
          BwdReduceVecPairStream<T, kActKind>(dy + off, x + off, mean_val,
                                              fwd_scale, fwd_bias_eff, local_dy,
                                              local_dy_xmu);
        }
      }
    }
  } else {
    if (hw >= kWarpSize) {
      const int warp_id = threadIdx.x >> 5;
      const int lane = threadIdx.x & (kWarpSize - 1);
      for (int64_t ni = n_start + warp_id; ni < n_end; ni += kNumWarps) {
        const int64_t base = (ni * c + ch) * hw;
        const T *dy_row = dy + base;
        const T *x_row = x + base;
        for (int64_t s = lane; s < hw; s += kWarpSize) {
          const float x_v = common::cuda::Cast<float>(x_row[s]);
          const float dy_v =
              MaskBnActGrad<T, kActKind>(common::cuda::Cast<float>(dy_row[s]),
                                         x_v, fwd_scale, fwd_bias_eff);
          local_dy += dy_v;
          local_dy_xmu = fmaf(dy_v, x_v - mean_val, local_dy_xmu);
        }
      }
    } else {
      const int64_t m = n_cnt * hw;
      if (m < (1LL << 31)) {
        for (uint32_t idx = threadIdx.x; idx < static_cast<uint32_t>(m);
             idx += kBlockSize) {
          uint32_t ni_rel = 0;
          uint32_t s = 0;
          vec_hw_dm.DivMod(idx, ni_rel, s);
          const int64_t off = ((n_start + ni_rel) * c + ch) * hw + s;
          const float x_v = common::cuda::Cast<float>(x[off]);
          const float dy_v = MaskBnActGrad<T, kActKind>(
              common::cuda::Cast<float>(dy[off]), x_v, fwd_scale, fwd_bias_eff);
          local_dy += dy_v;
          local_dy_xmu = fmaf(dy_v, x_v - mean_val, local_dy_xmu);
        }
      } else {
        for (int64_t idx = threadIdx.x; idx < m; idx += kBlockSize) {
          const int64_t ni = n_start + idx / hw;
          const int64_t s = idx % hw;
          const int64_t off = (ni * c + ch) * hw + s;
          const float x_v = common::cuda::Cast<float>(x[off]);
          const float dy_v = MaskBnActGrad<T, kActKind>(
              common::cuda::Cast<float>(dy[off]), x_v, fwd_scale, fwd_bias_eff);
          local_dy += dy_v;
          local_dy_xmu = fmaf(dy_v, x_v - mean_val, local_dy_xmu);
        }
      }
    }
  }

  const float2 total = BlockSumFloat2(make_float2(local_dy, local_dy_xmu));
  if (threadIdx.x == 0) {
    if (n_blocks == 1) {
      sum_dy_out[ch] = total.x;
      sum_dy_xhat_out[ch] = total.y * invstd[ch];
    } else {
      const int64_t off = (ch * n_blocks + bx) * 2;
      partial[off] = total.x;
      partial[off + 1] = total.y;
    }
  }
}

__global__ void BatchNorm2dBackwardReduceStage2Kernel(
    const float *__restrict__ partial, const float *__restrict__ invstd,
    float *__restrict__ sum_dy_out, float *__restrict__ sum_dy_xhat_out,
    int n_blocks) {
  const int64_t ch = blockIdx.x;
  const int lane = threadIdx.x;
  float2 val = make_float2(0.0f, 0.0f);
  if (lane < n_blocks) {
    const int64_t off = (ch * n_blocks + lane) * 2;
    val.x = partial[off];
    val.y = partial[off + 1];
  }
  const float2 total = WarpSumFloat2(val);
  if (lane == 0) {
    sum_dy_out[ch] = total.x;
    sum_dy_xhat_out[ch] = total.y * invstd[ch];
  }
}

// Zero-div warp-per-row vectorized BackwardInput kernel for vec_hw >= 32, n
// >= 8.
template <typename T, typename TParam, int kActKind>
__global__ void __launch_bounds__(kBlockSize)
    BatchNorm2dBackwardInputWarpKernel(
        const T *__restrict__ dy, const T *__restrict__ x,
        const TParam *__restrict__ gamma, const TParam *__restrict__ beta,
        const float *__restrict__ mean, const float *__restrict__ invstd,
        const float *__restrict__ sum_dy, const float *__restrict__ sum_dy_xhat,
        T *__restrict__ dx, int64_t n, int64_t c, int64_t hw, bool training) {
  constexpr int kVec = VecTraits<T>::kVec;
  const int64_t ch = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int64_t ni = static_cast<int64_t>(blockIdx.x) * kNumWarps + warp_id;
  if (ni >= n) {
    return;
  }
  const float g =
      gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float invstd_val = invstd[ch];
  const float scale = g * invstd_val;
  const float mean_val = (training || kActKind != 0) ? mean[ch] : 0.0f;
  const float b = (kActKind != 0 && beta != nullptr)
                      ? common::cuda::Cast<float>(beta[ch])
                      : 0.0f;
  const float fwd_bias_eff = (kActKind != 0) ? fmaf(-mean_val, scale, b) : 0.0f;
  const float inv_m = training ? (1.0f / static_cast<float>(n * hw)) : 0.0f;
  const float mean_dy = training ? (sum_dy[ch] * inv_m) : 0.0f;
  const float c_xmu = training ? (invstd_val * sum_dy_xhat[ch] * inv_m) : 0.0f;
  const float a_coeff = -scale * c_xmu;
  const float b_coeff = scale * fmaf(mean_val, c_xmu, -mean_dy);

  const int64_t vec_hw = hw / kVec;
  const int64_t row_off = (ni * c + ch) * hw;
  const T *dy_row = dy + row_off;
  const T *x_row = x + row_off;
  T *dx_row = dx + row_off;
  int64_t v = lane;
  for (; v + kWarpSize < vec_hw; v += 2 * kWarpSize) {
    BwdInputVecPairStream<T, kActKind>(dy_row + v * kVec, x_row + v * kVec,
                                       dx_row + v * kVec, scale, a_coeff,
                                       b_coeff, fwd_bias_eff, training);
    BwdInputVecPairStream<T, kActKind>(
        dy_row + (v + kWarpSize) * kVec, x_row + (v + kWarpSize) * kVec,
        dx_row + (v + kWarpSize) * kVec, scale, a_coeff, b_coeff, fwd_bias_eff,
        training);
  }
  if (v < vec_hw) {
    BwdInputVecPairStream<T, kActKind>(dy_row + v * kVec, x_row + v * kVec,
                                       dx_row + v * kVec, scale, a_coeff,
                                       b_coeff, fwd_bias_eff, training);
  }
}

// Channel-grouped vectorized BackwardInput kernel: Grid (blocks_per_ch, c).
template <typename T, typename TParam, bool kVectorized, int kActKind>
__global__ void BatchNorm2dBackwardInputChannelKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const TParam *__restrict__ gamma, const TParam *__restrict__ beta,
    const float *__restrict__ mean, const float *__restrict__ invstd,
    const float *__restrict__ sum_dy, const float *__restrict__ sum_dy_xhat,
    T *__restrict__ dx, int64_t n, int64_t c, int64_t hw, FastDivMod vec_hw_dm,
    bool training) {
  const int64_t ch = blockIdx.y;
  const float g =
      gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float invstd_val = invstd[ch];
  const float scale = g * invstd_val;
  const float mean_val = (training || kActKind != 0) ? mean[ch] : 0.0f;
  const float b = (kActKind != 0 && beta != nullptr)
                      ? common::cuda::Cast<float>(beta[ch])
                      : 0.0f;
  const float fwd_bias_eff = (kActKind != 0) ? fmaf(-mean_val, scale, b) : 0.0f;
  const float inv_m = training ? (1.0f / static_cast<float>(n * hw)) : 0.0f;
  const float mean_dy = training ? (sum_dy[ch] * inv_m) : 0.0f;
  const float c_xmu = training ? (invstd_val * sum_dy_xhat[ch] * inv_m) : 0.0f;
  const float a_coeff = -scale * c_xmu;
  const float b_coeff = scale * fmaf(mean_val, c_xmu, -mean_dy);

  if constexpr (kVectorized && VecTraits<T>::kVec > 1) {
    constexpr int kVec = VecTraits<T>::kVec;
    const int64_t vec_hw = hw / kVec;
    const int64_t total_vecs = n * vec_hw;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) {
      return;
    }
    int64_t ni = 0;
    int64_t v = 0;
    if (total_vecs < (1LL << 31)) {
      uint32_t q = 0;
      uint32_t r = 0;
      vec_hw_dm.DivMod(static_cast<uint32_t>(idx), q, r);
      ni = q;
      v = r;
    } else {
      ni = idx / vec_hw;
      v = idx % vec_hw;
    }
    const int64_t off = (ni * c + ch) * hw + v * kVec;
    BwdInputVecPairStream<T, kActKind>(dy + off, x + off, dx + off, scale,
                                       a_coeff, b_coeff, fwd_bias_eff,
                                       training);
  } else {
    const int64_t m = n * hw;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= m) {
      return;
    }
    int64_t ni = 0;
    int64_t s = 0;
    if (m < (1LL << 31)) {
      uint32_t q = 0;
      uint32_t r = 0;
      vec_hw_dm.DivMod(static_cast<uint32_t>(idx), q, r);
      ni = q;
      s = r;
    } else {
      ni = idx / hw;
      s = idx % hw;
    }
    const int64_t off = (ni * c + ch) * hw + s;
    const float dy_raw = common::cuda::Cast<float>(dy[off]);
    if (training) {
      const float x_v = common::cuda::Cast<float>(x[off]);
      const float dy_v =
          MaskBnActGrad<T, kActKind>(dy_raw, x_v, scale, fwd_bias_eff);
      const float dx_v = fmaf(scale, dy_v, fmaf(a_coeff, x_v, b_coeff));
      dx[off] = common::cuda::Cast<T>(dx_v);
    } else if constexpr (kActKind != 0) {
      const float x_v = common::cuda::Cast<float>(x[off]);
      const float dy_v =
          MaskBnActGrad<T, kActKind>(dy_raw, x_v, scale, fwd_bias_eff);
      dx[off] = common::cuda::Cast<T>(dy_v * scale);
    } else {
      dx[off] = common::cuda::Cast<T>(dy_raw * scale);
    }
  }
}

// Fallback 1D BackwardInput kernel for very large c (> 65535).
template <typename T, typename TParam, int kActKind>
__global__ void BatchNorm2dBackwardInputFlatKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const TParam *__restrict__ gamma, const TParam *__restrict__ beta,
    const float *__restrict__ mean, const float *__restrict__ invstd,
    const float *__restrict__ sum_dy, const float *__restrict__ sum_dy_xhat,
    T *__restrict__ dx, int64_t total, int64_t c, int64_t hw, int64_t m,
    bool training) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ch = (idx / hw) % c;
  const float g =
      gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float invstd_val = invstd[ch];
  const float scale = g * invstd_val;
  const float mean_val = (training || kActKind != 0) ? mean[ch] : 0.0f;
  const float b = (kActKind != 0 && beta != nullptr)
                      ? common::cuda::Cast<float>(beta[ch])
                      : 0.0f;
  const float fwd_bias_eff = (kActKind != 0) ? fmaf(-mean_val, scale, b) : 0.0f;
  const float dy_raw = common::cuda::Cast<float>(dy[idx]);
  if (training) {
    const float x_v = common::cuda::Cast<float>(x[idx]);
    const float dy_v =
        MaskBnActGrad<T, kActKind>(dy_raw, x_v, scale, fwd_bias_eff);
    const float inv_m = 1.0f / static_cast<float>(m);
    const float xhat = (x_v - mean_val) * invstd_val;
    const float dx_v =
        scale * (dy_v - sum_dy[ch] * inv_m - xhat * sum_dy_xhat[ch] * inv_m);
    dx[idx] = common::cuda::Cast<T>(dx_v);
  } else if constexpr (kActKind != 0) {
    const float x_v = common::cuda::Cast<float>(x[idx]);
    const float dy_v =
        MaskBnActGrad<T, kActKind>(dy_raw, x_v, scale, fwd_bias_eff);
    dx[idx] = common::cuda::Cast<T>(dy_v * scale);
  } else {
    dx[idx] = common::cuda::Cast<T>(dy_raw * scale);
  }
}

template <typename TParam>
__global__ void CopyFloatToParamKernel(const float *__restrict__ src,
                                       TParam *__restrict__ dst, int64_t c) {
  const int64_t ch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ch < c) {
    dst[ch] = common::cuda::Cast<TParam>(src[ch]);
  }
}

// Choose power-of-2 multi-CTA split count along N to saturate SMs with balanced
// warps while keeping Stage 2 within a single warp (<= 32).
int ChooseNumNBlocks(int64_t n, int64_t c, int64_t hw) {
  if (n <= 1) {
    return 1;
  }
  const int64_t m = n * hw;
  if (m < 4096) {
    return 1;
  }
  const int64_t cta_goal = (m >= 65536) ? 1024 : 512;
  const int64_t target = (cta_goal + c - 1) / c;
  const int64_t max_by_work = m / 2048;
  const int64_t max_by_warps =
      (hw >= 256) ? std::max<int64_t>(1LL, n / kNumWarps) : n;
  const int64_t limit = std::min<int64_t>({n, 32LL, max_by_work, max_by_warps});
  if (limit <= 1 || target <= 1) {
    return 1;
  }
  int nb = 1;
  while (nb < target && (nb * 2) <= limit) {
    nb *= 2;
  }
  return nb;
}

size_t GetDeviceL2Bytes(int device_id) {
  static size_t cached[16] = {};
  if (device_id >= 0 && device_id < 16 && cached[device_id] != 0) {
    return cached[device_id];
  }
  int val = 0;
  if (cudaDeviceGetAttribute(&val, cudaDevAttrL2CacheSize, device_id) !=
          cudaSuccess ||
      val <= 0) {
    val = 4 << 20;
  }
  const size_t bytes = static_cast<size_t>(val);
  if (device_id >= 0 && device_id < 16) {
    cached[device_id] = bytes;
  }
  return bytes;
}

int64_t GetDeviceSmCount(int device_id) {
  static int64_t cached[16] = {};
  if (device_id >= 0 && device_id < 16 && cached[device_id] != 0) {
    return cached[device_id];
  }
  int val = 0;
  if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, device_id) !=
          cudaSuccess ||
      val <= 0) {
    val = 64;
  }
  const int64_t sm_cnt = static_cast<int64_t>(val);
  if (device_id >= 0 && device_id < 16) {
    cached[device_id] = sm_cnt;
  }
  return sm_cnt;
}

size_t GetMaxOptinSmemBytes(int device_id) {
  static size_t cached[16] = {};
  if (device_id >= 0 && device_id < 16 && cached[device_id] != 0) {
    return cached[device_id];
  }
  int max_optin = 49152;
  if (cudaDeviceGetAttribute(&max_optin,
                             cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             device_id) != cudaSuccess ||
      max_optin < 49152) {
    max_optin = 49152;
  }
  const size_t safe_bytes = static_cast<size_t>(std::max(0, max_optin - 1024));
  if (device_id >= 0 && device_id < 16) {
    cached[device_id] = safe_bytes;
  }
  return safe_bytes;
}

void EnsureDynamicSmemAttr(const void *fn, size_t smem_bytes) {
  if (smem_bytes <= 49152U) {
    return;
  }
  struct Entry {
    const void *fn;
    size_t bytes;
  };
  thread_local Entry cache[64] = {};
  thread_local int count = 0;
  for (int i = 0; i < count; ++i) {
    if (cache[i].fn == fn) {
      if (smem_bytes > cache[i].bytes) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem_bytes));
        cache[i].bytes = smem_bytes;
      }
      return;
    }
  }
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       static_cast<int>(smem_bytes));
  if (count < 64) {
    cache[count++] = {fn, smem_bytes};
  }
}

cudaStream_t GetCurrentCudaStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}
}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForwardImpl(const std::shared_ptr<Tensor> &input,
                       const std::shared_ptr<Tensor> &weight,
                       const std::shared_ptr<Tensor> &bias,
                       const std::shared_ptr<Tensor> &running_mean,
                       const std::shared_ptr<Tensor> &running_var,
                       bool training, float momentum, float eps, int act_type) {
  const auto shape = nn::ValidateNCHW(input, "CUDA BatchNorm2dForward");
  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  const int64_t n = shape.n;
  const int64_t c = shape.c;
  const int64_t hw = shape.h * shape.w;
  const int64_t total = n * c * hw;

  auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{c},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{c},
                                              DataType::kFLOAT32, device);

  // Ensure running stats are FP32 on device.
  std::shared_ptr<Tensor> r_mean_fp32 = running_mean;
  std::shared_ptr<Tensor> r_var_fp32 = running_var;
  if (running_mean != nullptr && running_mean->Dtype() != DataType::kFLOAT32) {
    r_mean_fp32 =
        std::make_shared<Tensor>(running_mean->To(DataType::kFLOAT32));
  }
  if (running_var != nullptr && running_var->Dtype() != DataType::kFLOAT32) {
    r_var_fp32 = std::make_shared<Tensor>(running_var->To(DataType::kFLOAT32));
  }

  const DataType param_dtype =
      weight != nullptr ? weight->Dtype() : DataType::kFLOAT32;
  const auto x_addr = reinterpret_cast<uintptr_t>(input->DataPtr());
  const auto y_addr = reinterpret_cast<uintptr_t>(output->DataPtr());

  if (training && c >= 64 && hw > 0 && ((x_addr & 15U) == 0U) &&
      ((y_addr & 15U) == 0U) &&
      (dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16 ||
       dtype == DataType::kFLOAT16)) {
    const int64_t k_vec = (dtype == DataType::kFLOAT32) ? 4 : 8;
    if ((hw % k_vec) == 0) {
      const int64_t vec_hw = hw / k_vec;
      const int64_t total_vecs = n * vec_hw;
      const size_t smem_bytes = static_cast<size_t>(total_vecs) * 16U;
      const size_t max_smem = GetMaxOptinSmemBytes(device.index());
      // Keep <= 32 KB SMEM on <= 100 KB/SM GPUs (e.g. L4 sm_89) to preserve
      // >= 3 CTAs/SM occupancy; allow 64 KB on >= 128 KB/SM GPUs (A100/H100).
      const size_t smem_cap = (max_smem >= 131072U) ? 65536U : 32768U;
      if (total_vecs > 0 && total_vecs <= 4096 && smem_bytes <= smem_cap) {
        const auto vec_hw_dm =
            FastDivMod::Create(static_cast<uint32_t>(vec_hw));
        auto launch_single_fwd = [&]<int kActKind>() {
          core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
              dtype,
              [=]<typename T>() {
                if constexpr (VecTraits<T>::kVec > 1) {
                  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
                      param_dtype,
                      [=]<typename TParam>() {
                        EnsureDynamicSmemAttr(
                            reinterpret_cast<const void *>(
                                BatchNorm2dForwardSinglePassSmemKernel<
                                    T, TParam, kActKind>),
                            smem_bytes);
                        BatchNorm2dForwardSinglePassSmemKernel<T, TParam,
                                                               kActKind>
                            <<<static_cast<unsigned int>(c), kBlockSize,
                               smem_bytes, stream>>>(
                                static_cast<const T *>(input->DataPtr()),
                                weight ? static_cast<const TParam *>(
                                             weight->DataPtr())
                                       : nullptr,
                                bias ? static_cast<const TParam *>(
                                           bias->DataPtr())
                                     : nullptr,
                                static_cast<float *>(save_mean->DataPtr()),
                                static_cast<float *>(save_invstd->DataPtr()),
                                r_mean_fp32 ? static_cast<float *>(
                                                  r_mean_fp32->DataPtr())
                                            : nullptr,
                                r_var_fp32 ? static_cast<float *>(
                                                 r_var_fp32->DataPtr())
                                           : nullptr,
                                static_cast<T *>(output->DataPtr()), n, c, hw,
                                vec_hw_dm, static_cast<uint32_t>(total_vecs),
                                momentum, eps);
                      },
                      "CUDA BatchNorm2dForwardSinglePass Param");
                }
              },
              "CUDA BatchNorm2dForwardSinglePass");
        };
        if (act_type == 1) {
          launch_single_fwd.template operator()<1>();
        } else if (act_type == 2) {
          launch_single_fwd.template operator()<2>();
        } else {
          launch_single_fwd.template operator()<0>();
        }
        if (running_mean != nullptr &&
            r_mean_fp32.get() != running_mean.get()) {
          running_mean->CopyFrom(r_mean_fp32->To(running_mean->Dtype()));
        }
        if (running_var != nullptr && r_var_fp32.get() != running_var.get()) {
          running_var->CopyFrom(r_var_fp32->To(running_var->Dtype()));
        }
        return {output, save_mean, save_invstd};
      }
      const size_t layer_bytes =
          static_cast<size_t>(total) * kDataTypeToSize.at(dtype);
      const size_t l2_bytes = GetDeviceL2Bytes(device.index());
      const int64_t sm_count = GetDeviceSmCount(device.index());
      if (vec_hw >= kWarpSize && total_vecs > 2048 && total_vecs <= 16384 &&
          layer_bytes <= (l2_bytes * 7U) / 8U &&
          (total_vecs <= 4096 || c >= (sm_count * 3) / 2)) {
        auto launch_single_l2_fwd = [&]<int kActKind>() {
          core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
              dtype,
              [=]<typename T>() {
                if constexpr (VecTraits<T>::kVec > 1) {
                  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
                      param_dtype,
                      [=]<typename TParam>() {
                        BatchNorm2dForwardSinglePassL2Kernel<
                            T, TParam, kActKind><<<static_cast<unsigned int>(c),
                                                   kBlockSize, 0, stream>>>(
                            static_cast<const T *>(input->DataPtr()),
                            weight
                                ? static_cast<const TParam *>(weight->DataPtr())
                                : nullptr,
                            bias ? static_cast<const TParam *>(bias->DataPtr())
                                 : nullptr,
                            static_cast<float *>(save_mean->DataPtr()),
                            static_cast<float *>(save_invstd->DataPtr()),
                            r_mean_fp32
                                ? static_cast<float *>(r_mean_fp32->DataPtr())
                                : nullptr,
                            r_var_fp32
                                ? static_cast<float *>(r_var_fp32->DataPtr())
                                : nullptr,
                            static_cast<T *>(output->DataPtr()), n, c, hw,
                            momentum, eps);
                      },
                      "CUDA BatchNorm2dForwardSinglePassL2 Param");
                }
              },
              "CUDA BatchNorm2dForwardSinglePassL2");
        };
        if (act_type == 1) {
          launch_single_l2_fwd.template operator()<1>();
        } else if (act_type == 2) {
          launch_single_l2_fwd.template operator()<2>();
        } else {
          launch_single_l2_fwd.template operator()<0>();
        }
        if (running_mean != nullptr &&
            r_mean_fp32.get() != running_mean.get()) {
          running_mean->CopyFrom(r_mean_fp32->To(running_mean->Dtype()));
        }
        if (running_var != nullptr && r_var_fp32.get() != running_var.get()) {
          running_var->CopyFrom(r_var_fp32->To(running_var->Dtype()));
        }
        return {output, save_mean, save_invstd};
      }
    }
  }

  if (training) {
    const int n_blocks = ChooseNumNBlocks(n, c, hw);
    float *partial =
        n_blocks > 1
            ? GetBnScratchFloat(device, static_cast<size_t>(c * n_blocks * 3))
            : nullptr;

    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          constexpr int kVec = VecTraits<T>::kVec;
          const bool can_vec =
              (kVec > 1) && ((hw % kVec) == 0) && ((x_addr & 15U) == 0U);
          const dim3 grid(static_cast<unsigned int>(c), n_blocks);
          if (can_vec) {
            const auto vec_hw_dm =
                FastDivMod::Create(static_cast<uint32_t>(hw / kVec));
            BatchNorm2dStatsStage1Kernel<T, true>
                <<<grid, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()), partial,
                    static_cast<float *>(save_mean->DataPtr()),
                    static_cast<float *>(save_invstd->DataPtr()),
                    r_mean_fp32 ? static_cast<float *>(r_mean_fp32->DataPtr())
                                : nullptr,
                    r_var_fp32 ? static_cast<float *>(r_var_fp32->DataPtr())
                               : nullptr,
                    n, c, hw, vec_hw_dm, momentum, eps);
          } else {
            const auto hw_dm = FastDivMod::Create(
                static_cast<uint32_t>(std::max<int64_t>(1, hw)));
            BatchNorm2dStatsStage1Kernel<T, false>
                <<<grid, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()), partial,
                    static_cast<float *>(save_mean->DataPtr()),
                    static_cast<float *>(save_invstd->DataPtr()),
                    r_mean_fp32 ? static_cast<float *>(r_mean_fp32->DataPtr())
                                : nullptr,
                    r_var_fp32 ? static_cast<float *>(r_var_fp32->DataPtr())
                               : nullptr,
                    n, c, hw, hw_dm, momentum, eps);
          }
        },
        "CUDA BatchNorm2dStats");

    if (n_blocks > 1) {
      BatchNorm2dStatsStage2Kernel<<<static_cast<unsigned int>(c), kWarpSize, 0,
                                     stream>>>(
          partial, static_cast<float *>(save_mean->DataPtr()),
          static_cast<float *>(save_invstd->DataPtr()),
          r_mean_fp32 ? static_cast<float *>(r_mean_fp32->DataPtr()) : nullptr,
          r_var_fp32 ? static_cast<float *>(r_var_fp32->DataPtr()) : nullptr,
          n_blocks, momentum, eps);
    }

    if (running_mean != nullptr && r_mean_fp32.get() != running_mean.get()) {
      running_mean->CopyFrom(r_mean_fp32->To(running_mean->Dtype()));
    }
    if (running_var != nullptr && r_var_fp32.get() != running_var.get()) {
      running_var->CopyFrom(r_var_fp32->To(running_var->Dtype()));
    }
  } else {
    CHECK(r_mean_fp32 != nullptr && r_var_fp32 != nullptr);
    const int c_blocks = static_cast<int>((c + kBlockSize - 1) / kBlockSize);
    BatchNorm2dEvalStatsKernel<<<c_blocks, kBlockSize, 0, stream>>>(
        static_cast<const float *>(r_mean_fp32->DataPtr()),
        static_cast<const float *>(r_var_fp32->DataPtr()),
        static_cast<float *>(save_mean->DataPtr()),
        static_cast<float *>(save_invstd->DataPtr()), c, eps);
  }

  auto launch_apply = [&]<int kActKind>() {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
              param_dtype,
              [=]<typename TParam>() {
                if (c <= 65535) {
                  constexpr int kVec = VecTraits<T>::kVec;
                  const bool can_vec = (kVec > 1) && ((hw % kVec) == 0) &&
                                       ((x_addr & 15U) == 0U) &&
                                       ((y_addr & 15U) == 0U);
                  if (can_vec && (hw / kVec >= kWarpSize) && (n >= kNumWarps)) {
                    const int blocks_per_ch =
                        static_cast<int>((n + kNumWarps - 1) / kNumWarps);
                    const dim3 grid(blocks_per_ch,
                                    static_cast<unsigned int>(c));
                    BatchNorm2dApplyWarpKernel<T, TParam, kActKind>
                        <<<grid, kBlockSize, 0, stream>>>(
                            static_cast<const T *>(input->DataPtr()),
                            weight
                                ? static_cast<const TParam *>(weight->DataPtr())
                                : nullptr,
                            bias ? static_cast<const TParam *>(bias->DataPtr())
                                 : nullptr,
                            static_cast<const float *>(save_mean->DataPtr()),
                            static_cast<const float *>(save_invstd->DataPtr()),
                            static_cast<T *>(output->DataPtr()), n, c, hw);
                  } else if (can_vec) {
                    const int64_t total_vecs = n * (hw / kVec);
                    const int blocks_per_ch = static_cast<int>(
                        (total_vecs + kBlockSize - 1) / kBlockSize);
                    const dim3 grid(blocks_per_ch,
                                    static_cast<unsigned int>(c));
                    const auto vec_hw_dm =
                        FastDivMod::Create(static_cast<uint32_t>(hw / kVec));
                    BatchNorm2dApplyChannelKernel<T, TParam, true, kActKind>
                        <<<grid, kBlockSize, 0, stream>>>(
                            static_cast<const T *>(input->DataPtr()),
                            weight
                                ? static_cast<const TParam *>(weight->DataPtr())
                                : nullptr,
                            bias ? static_cast<const TParam *>(bias->DataPtr())
                                 : nullptr,
                            static_cast<const float *>(save_mean->DataPtr()),
                            static_cast<const float *>(save_invstd->DataPtr()),
                            static_cast<T *>(output->DataPtr()), n, c, hw,
                            vec_hw_dm);
                  } else {
                    const int64_t m = n * hw;
                    const int blocks_per_ch =
                        static_cast<int>((m + kBlockSize - 1) / kBlockSize);
                    const dim3 grid(blocks_per_ch,
                                    static_cast<unsigned int>(c));
                    const auto hw_dm = FastDivMod::Create(
                        static_cast<uint32_t>(std::max<int64_t>(1, hw)));
                    BatchNorm2dApplyChannelKernel<T, TParam, false, kActKind>
                        <<<grid, kBlockSize, 0, stream>>>(
                            static_cast<const T *>(input->DataPtr()),
                            weight
                                ? static_cast<const TParam *>(weight->DataPtr())
                                : nullptr,
                            bias ? static_cast<const TParam *>(bias->DataPtr())
                                 : nullptr,
                            static_cast<const float *>(save_mean->DataPtr()),
                            static_cast<const float *>(save_invstd->DataPtr()),
                            static_cast<T *>(output->DataPtr()), n, c, hw,
                            hw_dm);
                  }
                } else {
                  const int apply_blocks =
                      static_cast<int>((total + kBlockSize - 1) / kBlockSize);
                  BatchNorm2dApplyFlatKernel<T, TParam, kActKind>
                      <<<apply_blocks, kBlockSize, 0, stream>>>(
                          static_cast<const T *>(input->DataPtr()),
                          weight
                              ? static_cast<const TParam *>(weight->DataPtr())
                              : nullptr,
                          bias ? static_cast<const TParam *>(bias->DataPtr())
                               : nullptr,
                          static_cast<const float *>(save_mean->DataPtr()),
                          static_cast<const float *>(save_invstd->DataPtr()),
                          static_cast<T *>(output->DataPtr()), total, c, hw);
                }
              },
              "CUDA BatchNorm2dApply Param");
        },
        "CUDA BatchNorm2dApply");
  };
  if (act_type == 1) {
    launch_apply.template operator()<1>();
  } else if (act_type == 2) {
    launch_apply.template operator()<2>();
  } else {
    launch_apply.template operator()<0>();
  }

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var, bool training,
                   float momentum, float eps) {
  return BatchNorm2dForwardImpl(input, weight, bias, running_mean, running_var,
                                training, momentum, eps, /*act_type=*/0);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dActForward(const std::shared_ptr<Tensor> &input,
                      const std::shared_ptr<Tensor> &weight,
                      const std::shared_ptr<Tensor> &bias,
                      const std::shared_ptr<Tensor> &running_mean,
                      const std::shared_ptr<Tensor> &running_var, bool training,
                      float momentum, float eps, int act_type) {
  return BatchNorm2dForwardImpl(input, weight, bias, running_mean, running_var,
                                training, momentum, eps, act_type);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackwardImpl(const std::shared_ptr<Tensor> &grad_output,
                        const std::shared_ptr<Tensor> &input,
                        const std::shared_ptr<Tensor> &weight,
                        const std::shared_ptr<Tensor> &bias,
                        const std::shared_ptr<Tensor> &save_mean,
                        const std::shared_ptr<Tensor> &save_invstd,
                        bool training, int act_type) {
  const auto shape = nn::ValidateNCHW(input, "CUDA BatchNorm2dBackward");
  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  const int64_t n = shape.n;
  const int64_t c = shape.c;
  const int64_t hw = shape.h * shape.w;
  const int64_t m = n * hw;
  const int64_t total = n * c * hw;

  auto dy_match = grad_output->Dtype() == dtype
                      ? grad_output
                      : std::make_shared<Tensor>(grad_output->To(dtype));

  auto sum_dy = std::make_shared<Tensor>(std::vector<int64_t>{c},
                                         DataType::kFLOAT32, device);
  auto sum_dy_xhat = std::make_shared<Tensor>(std::vector<int64_t>{c},
                                              DataType::kFLOAT32, device);
  auto grad_input = std::make_shared<Tensor>(input->Dims(), dtype, device);

  const auto dy_addr = reinterpret_cast<uintptr_t>(dy_match->DataPtr());
  const auto x_addr = reinterpret_cast<uintptr_t>(input->DataPtr());
  const auto dx_addr = reinterpret_cast<uintptr_t>(grad_input->DataPtr());
  const DataType param_dtype =
      weight != nullptr ? weight->Dtype() : DataType::kFLOAT32;

  bool used_single_pass_bwd = false;
  if (c >= 64 && hw > 0 && ((dy_addr & 15U) == 0U) && ((x_addr & 15U) == 0U) &&
      ((dx_addr & 15U) == 0U) &&
      (dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16 ||
       dtype == DataType::kFLOAT16)) {
    const int64_t k_vec = (dtype == DataType::kFLOAT32) ? 4 : 8;
    if ((hw % k_vec) == 0) {
      const int64_t vec_hw = hw / k_vec;
      const int64_t total_vecs = n * vec_hw;
      const size_t max_smem = GetMaxOptinSmemBytes(device.index());
      const size_t full_smem_bytes = static_cast<size_t>(total_vecs) * 32U;
      const size_t half_smem_bytes = static_cast<size_t>(total_vecs) * 16U;
      const size_t smem_cap = (max_smem >= 131072U) ? 65536U : 32768U;
      const bool can_full =
          (total_vecs > 0 && total_vecs <= 2048 && full_smem_bytes <= smem_cap);
      const bool can_half =
          (!can_full && max_smem >= 131072U && total_vecs > 0 &&
           total_vecs <= 4096 && half_smem_bytes <= smem_cap);
      if (can_full || can_half) {
        const size_t smem_bytes = can_full ? full_smem_bytes : half_smem_bytes;
        const auto vec_hw_dm =
            FastDivMod::Create(static_cast<uint32_t>(vec_hw));
        auto launch_single_bwd = [&]<int kActKind, bool kCacheX>() {
          core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
              dtype,
              [=]<typename T>() {
                if constexpr (VecTraits<T>::kVec > 1) {
                  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
                      param_dtype,
                      [=]<typename TParam>() {
                        EnsureDynamicSmemAttr(
                            reinterpret_cast<const void *>(
                                BatchNorm2dBackwardSinglePassSmemKernel<
                                    T, TParam, kActKind, kCacheX>),
                            smem_bytes);
                        BatchNorm2dBackwardSinglePassSmemKernel<
                            T, TParam, kActKind,
                            kCacheX><<<static_cast<unsigned int>(c), kBlockSize,
                                       smem_bytes, stream>>>(
                            static_cast<const T *>(dy_match->DataPtr()),
                            static_cast<const T *>(input->DataPtr()),
                            weight
                                ? static_cast<const TParam *>(weight->DataPtr())
                                : nullptr,
                            bias ? static_cast<const TParam *>(bias->DataPtr())
                                 : nullptr,
                            static_cast<const float *>(save_mean->DataPtr()),
                            static_cast<const float *>(save_invstd->DataPtr()),
                            static_cast<float *>(sum_dy->DataPtr()),
                            static_cast<float *>(sum_dy_xhat->DataPtr()),
                            static_cast<T *>(grad_input->DataPtr()), n, c, hw,
                            vec_hw_dm, static_cast<uint32_t>(total_vecs),
                            training);
                      },
                      "CUDA BatchNorm2dBackwardSinglePass Param");
                }
              },
              "CUDA BatchNorm2dBackwardSinglePass");
        };
        if (can_full) {
          if (act_type == 1) {
            launch_single_bwd.template operator()<1, true>();
          } else if (act_type == 2) {
            launch_single_bwd.template operator()<2, true>();
          } else {
            launch_single_bwd.template operator()<0, true>();
          }
        } else {
          if (act_type == 1) {
            launch_single_bwd.template operator()<1, false>();
          } else if (act_type == 2) {
            launch_single_bwd.template operator()<2, false>();
          } else {
            launch_single_bwd.template operator()<0, false>();
          }
        }
        used_single_pass_bwd = true;
      } else {
        const size_t layer_bytes =
            static_cast<size_t>(total) * kDataTypeToSize.at(dtype);
        const size_t l2_bytes = GetDeviceL2Bytes(device.index());
        const int64_t sm_count = GetDeviceSmCount(device.index());
        if (vec_hw >= kWarpSize && total_vecs > 1024 && total_vecs <= 16384 &&
            layer_bytes <= (l2_bytes * 3U) / 4U &&
            (total_vecs <= 4096 || c >= (sm_count * 3) / 2)) {
          const size_t mask_smem_bytes =
              (act_type != 0) ? static_cast<size_t>(total_vecs) : 0U;
          auto launch_mask_bwd = [&]<int kActKind>() {
            core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
                dtype,
                [=]<typename T>() {
                  if constexpr (VecTraits<T>::kVec > 1) {
                    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
                        param_dtype,
                        [=]<typename TParam>() {
                          BatchNorm2dBackwardSinglePassMaskSmemKernel<T, TParam,
                                                                      kActKind>
                              <<<static_cast<unsigned int>(c), kBlockSize,
                                 mask_smem_bytes, stream>>>(
                                  static_cast<const T *>(dy_match->DataPtr()),
                                  static_cast<const T *>(input->DataPtr()),
                                  weight ? static_cast<const TParam *>(
                                               weight->DataPtr())
                                         : nullptr,
                                  bias ? static_cast<const TParam *>(
                                             bias->DataPtr())
                                       : nullptr,
                                  static_cast<const float *>(
                                      save_mean->DataPtr()),
                                  static_cast<const float *>(
                                      save_invstd->DataPtr()),
                                  static_cast<float *>(sum_dy->DataPtr()),
                                  static_cast<float *>(sum_dy_xhat->DataPtr()),
                                  static_cast<T *>(grad_input->DataPtr()), n, c,
                                  hw, training);
                        },
                        "CUDA BatchNorm2dBackwardSinglePassMask Param");
                  }
                },
                "CUDA BatchNorm2dBackwardSinglePassMask");
          };
          if (act_type == 1) {
            launch_mask_bwd.template operator()<1>();
          } else if (act_type == 2) {
            launch_mask_bwd.template operator()<2>();
          } else {
            launch_mask_bwd.template operator()<0>();
          }
          used_single_pass_bwd = true;
        }
      }
    }
  }

  if (!used_single_pass_bwd) {
    const int n_blocks = ChooseNumNBlocks(n, c, hw);
    float *partial =
        n_blocks > 1
            ? GetBnScratchFloat(device, static_cast<size_t>(c * n_blocks * 2))
            : nullptr;

    auto launch_reduce = [&]<int kActKind>() {
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
                param_dtype,
                [=]<typename TParam>() {
                  constexpr int kVec = VecTraits<T>::kVec;
                  const bool can_vec = (kVec > 1) && ((hw % kVec) == 0) &&
                                       ((dy_addr & 15U) == 0U) &&
                                       ((x_addr & 15U) == 0U);
                  const dim3 grid(static_cast<unsigned int>(c), n_blocks);
                  if (can_vec) {
                    const auto vec_hw_dm =
                        FastDivMod::Create(static_cast<uint32_t>(hw / kVec));
                    BatchNorm2dBackwardReduceStage1Kernel<T, TParam, true,
                                                          kActKind>
                        <<<grid, kBlockSize, 0, stream>>>(
                            static_cast<const T *>(dy_match->DataPtr()),
                            static_cast<const T *>(input->DataPtr()),
                            weight
                                ? static_cast<const TParam *>(weight->DataPtr())
                                : nullptr,
                            bias ? static_cast<const TParam *>(bias->DataPtr())
                                 : nullptr,
                            static_cast<const float *>(save_mean->DataPtr()),
                            static_cast<const float *>(save_invstd->DataPtr()),
                            partial, static_cast<float *>(sum_dy->DataPtr()),
                            static_cast<float *>(sum_dy_xhat->DataPtr()), n, c,
                            hw, vec_hw_dm);
                  } else {
                    const auto hw_dm = FastDivMod::Create(
                        static_cast<uint32_t>(std::max<int64_t>(1, hw)));
                    BatchNorm2dBackwardReduceStage1Kernel<T, TParam, false,
                                                          kActKind>
                        <<<grid, kBlockSize, 0, stream>>>(
                            static_cast<const T *>(dy_match->DataPtr()),
                            static_cast<const T *>(input->DataPtr()),
                            weight
                                ? static_cast<const TParam *>(weight->DataPtr())
                                : nullptr,
                            bias ? static_cast<const TParam *>(bias->DataPtr())
                                 : nullptr,
                            static_cast<const float *>(save_mean->DataPtr()),
                            static_cast<const float *>(save_invstd->DataPtr()),
                            partial, static_cast<float *>(sum_dy->DataPtr()),
                            static_cast<float *>(sum_dy_xhat->DataPtr()), n, c,
                            hw, hw_dm);
                  }
                },
                "CUDA BatchNorm2dBackwardReduce Param");
          },
          "CUDA BatchNorm2dBackwardReduce");
    };
    if (act_type == 1) {
      launch_reduce.template operator()<1>();
    } else if (act_type == 2) {
      launch_reduce.template operator()<2>();
    } else {
      launch_reduce.template operator()<0>();
    }

    if (n_blocks > 1) {
      BatchNorm2dBackwardReduceStage2Kernel<<<static_cast<unsigned int>(c),
                                              kWarpSize, 0, stream>>>(
          partial, static_cast<const float *>(save_invstd->DataPtr()),
          static_cast<float *>(sum_dy->DataPtr()),
          static_cast<float *>(sum_dy_xhat->DataPtr()), n_blocks);
    }

    auto launch_bwd_input = [&]<int kActKind>() {
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
                param_dtype,
                [=]<typename TParam>() {
                  if (c <= 65535) {
                    constexpr int kVec = VecTraits<T>::kVec;
                    const bool can_vec = (kVec > 1) && ((hw % kVec) == 0) &&
                                         ((dy_addr & 15U) == 0U) &&
                                         ((x_addr & 15U) == 0U) &&
                                         ((dx_addr & 15U) == 0U);
                    if (can_vec && (hw / kVec >= kWarpSize) &&
                        (n >= kNumWarps)) {
                      const int blocks_per_ch =
                          static_cast<int>((n + kNumWarps - 1) / kNumWarps);
                      const dim3 grid(blocks_per_ch,
                                      static_cast<unsigned int>(c));
                      BatchNorm2dBackwardInputWarpKernel<T, TParam, kActKind>
                          <<<grid, kBlockSize, 0, stream>>>(
                              static_cast<const T *>(dy_match->DataPtr()),
                              static_cast<const T *>(input->DataPtr()),
                              weight ? static_cast<const TParam *>(
                                           weight->DataPtr())
                                     : nullptr,
                              bias
                                  ? static_cast<const TParam *>(bias->DataPtr())
                                  : nullptr,
                              static_cast<const float *>(save_mean->DataPtr()),
                              static_cast<const float *>(
                                  save_invstd->DataPtr()),
                              static_cast<const float *>(sum_dy->DataPtr()),
                              static_cast<const float *>(
                                  sum_dy_xhat->DataPtr()),
                              static_cast<T *>(grad_input->DataPtr()), n, c, hw,
                              training);
                    } else if (can_vec) {
                      const int64_t total_vecs = n * (hw / kVec);
                      const int blocks_per_ch = static_cast<int>(
                          (total_vecs + kBlockSize - 1) / kBlockSize);
                      const dim3 grid(blocks_per_ch,
                                      static_cast<unsigned int>(c));
                      const auto vec_hw_dm =
                          FastDivMod::Create(static_cast<uint32_t>(hw / kVec));
                      BatchNorm2dBackwardInputChannelKernel<T, TParam, true,
                                                            kActKind>
                          <<<grid, kBlockSize, 0, stream>>>(
                              static_cast<const T *>(dy_match->DataPtr()),
                              static_cast<const T *>(input->DataPtr()),
                              weight ? static_cast<const TParam *>(
                                           weight->DataPtr())
                                     : nullptr,
                              bias
                                  ? static_cast<const TParam *>(bias->DataPtr())
                                  : nullptr,
                              static_cast<const float *>(save_mean->DataPtr()),
                              static_cast<const float *>(
                                  save_invstd->DataPtr()),
                              static_cast<const float *>(sum_dy->DataPtr()),
                              static_cast<const float *>(
                                  sum_dy_xhat->DataPtr()),
                              static_cast<T *>(grad_input->DataPtr()), n, c, hw,
                              vec_hw_dm, training);
                    } else {
                      const int blocks_per_ch =
                          static_cast<int>((m + kBlockSize - 1) / kBlockSize);
                      const dim3 grid(blocks_per_ch,
                                      static_cast<unsigned int>(c));
                      const auto hw_dm = FastDivMod::Create(
                          static_cast<uint32_t>(std::max<int64_t>(1, hw)));
                      BatchNorm2dBackwardInputChannelKernel<T, TParam, false,
                                                            kActKind>
                          <<<grid, kBlockSize, 0, stream>>>(
                              static_cast<const T *>(dy_match->DataPtr()),
                              static_cast<const T *>(input->DataPtr()),
                              weight ? static_cast<const TParam *>(
                                           weight->DataPtr())
                                     : nullptr,
                              bias
                                  ? static_cast<const TParam *>(bias->DataPtr())
                                  : nullptr,
                              static_cast<const float *>(save_mean->DataPtr()),
                              static_cast<const float *>(
                                  save_invstd->DataPtr()),
                              static_cast<const float *>(sum_dy->DataPtr()),
                              static_cast<const float *>(
                                  sum_dy_xhat->DataPtr()),
                              static_cast<T *>(grad_input->DataPtr()), n, c, hw,
                              hw_dm, training);
                    }
                  } else {
                    const int apply_blocks =
                        static_cast<int>((total + kBlockSize - 1) / kBlockSize);
                    BatchNorm2dBackwardInputFlatKernel<T, TParam, kActKind>
                        <<<apply_blocks, kBlockSize, 0, stream>>>(
                            static_cast<const T *>(dy_match->DataPtr()),
                            static_cast<const T *>(input->DataPtr()),
                            weight
                                ? static_cast<const TParam *>(weight->DataPtr())
                                : nullptr,
                            bias ? static_cast<const TParam *>(bias->DataPtr())
                                 : nullptr,
                            static_cast<const float *>(save_mean->DataPtr()),
                            static_cast<const float *>(save_invstd->DataPtr()),
                            static_cast<const float *>(sum_dy->DataPtr()),
                            static_cast<const float *>(sum_dy_xhat->DataPtr()),
                            static_cast<T *>(grad_input->DataPtr()), total, c,
                            hw, m, training);
                  }
                },
                "CUDA BatchNorm2dBackwardInput Param");
          },
          "CUDA BatchNorm2dBackwardInput");
    };
    if (act_type == 1) {
      launch_bwd_input.template operator()<1>();
    } else if (act_type == 2) {
      launch_bwd_input.template operator()<2>();
    } else {
      launch_bwd_input.template operator()<0>();
    }
  }

  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;
  if (weight != nullptr) {
    if (param_dtype == DataType::kFLOAT32) {
      grad_weight = sum_dy_xhat;
      grad_bias = sum_dy;
    } else {
      grad_weight = std::make_shared<Tensor>(std::vector<int64_t>{c},
                                             param_dtype, device);
      grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{c}, param_dtype,
                                           device);
      const int c_blocks = static_cast<int>((c + kBlockSize - 1) / kBlockSize);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          param_dtype,
          [=]<typename TParam>() {
            CopyFloatToParamKernel<TParam><<<c_blocks, kBlockSize, 0, stream>>>(
                static_cast<const float *>(sum_dy_xhat->DataPtr()),
                static_cast<TParam *>(grad_weight->DataPtr()), c);
            CopyFloatToParamKernel<TParam><<<c_blocks, kBlockSize, 0, stream>>>(
                static_cast<const float *>(sum_dy->DataPtr()),
                static_cast<TParam *>(grad_bias->DataPtr()), c);
          },
          "CUDA BatchNorm2dBackward ParamCast");
    }
  }

  return {grad_input, grad_weight, grad_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd, bool training) {
  return BatchNorm2dBackwardImpl(grad_output, input, weight, /*bias=*/nullptr,
                                 save_mean, save_invstd, training,
                                 /*act_type=*/0);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dActBackward(const std::shared_ptr<Tensor> &grad_output,
                       const std::shared_ptr<Tensor> &input,
                       const std::shared_ptr<Tensor> &weight,
                       const std::shared_ptr<Tensor> &bias,
                       const std::shared_ptr<Tensor> &save_mean,
                       const std::shared_ptr<Tensor> &save_invstd,
                       bool training, int act_type) {
  return BatchNorm2dBackwardImpl(grad_output, input, weight, bias, save_mean,
                                 save_invstd, training, act_type);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dActForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dActBackward)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
