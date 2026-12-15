#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

#include <cuda_bf16.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
inline bool Is16ByteAligned(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline int64_t GetDwBnTargetBlocks() {
  static const int64_t target = []() -> int64_t {
    const char *env = std::getenv("INFINITRAIN_DW_BN_TARGET_BLOCKS");
    if (env != nullptr) {
      const long long v = std::strtoll(env, nullptr, 10);
      if (v >= 1 && v <= 8192) {
        return static_cast<int64_t>(v);
      }
    }
    return 680;
  }();
  return target;
}

inline int GetDwBnLdcsMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DW_BN_LDCS_MODE");
    if (env != nullptr) {
      const long v = std::strtol(env, nullptr, 10);
      if (v >= 0 && v <= 2) {
        return static_cast<int>(v);
      }
    }
    return 2;  // Default: FP32 + BF16 dead-input streaming loads (6/6 win)
  }();
  return mode;
}

inline int GetDwBnSplitApplyMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DW_BN_SPLIT_APPLY");
    if (env != nullptr) {
      const long v = std::strtol(env, nullptr, 10);
      if (v >= 0 && v <= 2) {
        return static_cast<int>(v);
      }
    }
    return 1;  // Default: BF16-only wave-aligned SplitApply (+68/+188 BF16, 0
               // loss FP32)
  }();
  return mode;
}

inline bool UseDwBnReg8x8Bwd() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_DW_BN_REG8X8_BWD");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

template <typename T>
inline bool UseDwBnReg8x8BwdForType() {
  // Register-cached 8x8 Backward eliminates Pass-2 DRAM re-reads of x & dy:
  // 4/4 win on FP32/TF32 (+32..+143 img/s), while BF16 fits in L2 and prefers
  // 4-block/SM SinglePassBackwardKernel.
  return std::is_same_v<T, float> && UseDwBnReg8x8Bwd();
}

template <typename T>
inline bool UseDwBnSplitApplyForType() {
  const int mode = GetDwBnSplitApplyMode();
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return mode >= 1;
  } else {
    return mode >= 2;
  }
}

template <typename T, typename Fn>
inline void DispatchDwBnLdcs(Fn &&fn) {
  const int mode = GetDwBnLdcsMode();
  if constexpr (std::is_same_v<T, float>) {
    if (mode >= 1) {
      fn.template operator()<true>();
    } else {
      fn.template operator()<false>();
    }
  } else {
    if (mode >= 2) {
      fn.template operator()<true>();
    } else {
      fn.template operator()<false>();
    }
  }
}

// Per-thread, per-device grow-only scratch cache for tiny per-channel partial
// reduction buffers (a few KB; zero activation-sized buffers).
void *GetFusedDwBnScratch(const Device &device, int slot, size_t bytes) {
  static thread_local std::vector<std::shared_ptr<Tensor>> cache;
  constexpr size_t kNumSlots = 2;
  const size_t key = static_cast<size_t>(device.index()) * kNumSlots +
                     static_cast<size_t>(slot);
  if (cache.size() <= key) {
    cache.resize(key + 1);
  }
  const size_t aligned_bytes = ((bytes + 255) / 256) * 256;
  if (!cache[key] || cache[key]->SizeInBytes() < aligned_bytes) {
    cache[key] = std::make_shared<Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(aligned_bytes)},
        DataType::kUINT8, device);
    core::NotifyWorkspaceReallocated();
  }
  return cache[key]->DataPtr();
}

// Self-resetting zero-initialized per-channel arrival counters (100% CUDA Graph
// replay safe: every launch leaves all counters at 0 via atomicExch).
int32_t *GetFusedDwBnDoneCounters(const Device &device, int64_t num_channels,
                                  cudaStream_t stream) {
  static thread_local std::vector<std::shared_ptr<Tensor>> cache;
  const size_t key = static_cast<size_t>(device.index());
  if (cache.size() <= key) {
    cache.resize(key + 1);
  }
  const size_t bytes = static_cast<size_t>(num_channels) * sizeof(int32_t);
  const size_t aligned_bytes = ((bytes + 255) / 256) * 256;
  if (!cache[key] || cache[key]->SizeInBytes() < aligned_bytes) {
    cache[key] = std::make_shared<Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(aligned_bytes)},
        DataType::kUINT8, device);
    CUDA_CHECK(
        cudaMemsetAsync(cache[key]->DataPtr(), 0, aligned_bytes, stream));
    core::NotifyWorkspaceReallocated();
  }
  return static_cast<int32_t *>(cache[key]->DataPtr());
}

template <int ActType>
__device__ __forceinline__ float ApplyDwBnActFwdFloat(float raw_val) {
  if constexpr (ActType == 0) {
    return raw_val;
  } else if constexpr (ActType == 1) {
    return raw_val <= 0.0f ? 0.0f : raw_val;
  } else {
    return raw_val <= 0.0f ? 0.0f : (raw_val >= 6.0f ? 6.0f : raw_val);
  }
}

template <typename T, int ActType>
__device__ __forceinline__ float MaskDwBnActDy(float z_f, float scale,
                                               float shift, float dy_f) {
  if constexpr (ActType == 0) {
    return dy_f;
  } else {
    const float v = common::cuda::Cast<float>(
        common::cuda::Cast<T>(fmaf(z_f, scale, shift)));
    if constexpr (ActType == 1) {
      return (v <= 0.0f) ? 0.0f : dy_f;
    } else {
      return (v <= 0.0f || v >= 6.0f) ? 0.0f : dy_f;
    }
  }
}

template <typename T, bool UseLdcs = false>
__device__ __forceinline__ void LoadVec8Float(const T *src, float (&out)[8]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 *p4 = reinterpret_cast<const uint4 *>(src);
    const uint4 raw = UseLdcs ? __ldcs(p4) : *p4;
    const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(p[k]);
      out[k * 2] = f.x;
      out[k * 2 + 1] = f.y;
    }
  } else {
    const float4 *p4 = reinterpret_cast<const float4 *>(src);
    const float4 v0 = UseLdcs ? __ldcs(p4) : p4[0];
    const float4 v1 = UseLdcs ? __ldcs(p4 + 1) : p4[1];
    out[0] = v0.x;
    out[1] = v0.y;
    out[2] = v0.z;
    out[3] = v0.w;
    out[4] = v1.x;
    out[5] = v1.y;
    out[6] = v1.z;
    out[7] = v1.w;
  }
}

template <typename T>
__device__ __forceinline__ void StoreVec8Float(T *dst, const float (&in)[8]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    __nv_bfloat162 vo[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      vo[k] = __float22bfloat162_rn(make_float2(in[k * 2], in[k * 2 + 1]));
    }
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(vo);
  } else {
    *reinterpret_cast<float4 *>(dst) = make_float4(in[0], in[1], in[2], in[3]);
    *reinterpret_cast<float4 *>(dst + 4) =
        make_float4(in[4], in[5], in[6], in[7]);
  }
}

template <typename T, bool UseLdcs = false>
__device__ __forceinline__ void LoadVec4Float(const T *src, float (&out)[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint2 *p2 = reinterpret_cast<const uint2 *>(src);
    const uint2 raw = UseLdcs ? __ldcs(p2) : *p2;
    const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&raw);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
  } else {
    const float4 *p4 = reinterpret_cast<const float4 *>(src);
    const float4 v = UseLdcs ? __ldcs(p4) : *p4;
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
}

template <typename T>
__device__ __forceinline__ void StoreVec4Float(T *dst, const float (&in)[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    __nv_bfloat162 vo[2];
    vo[0] = __float22bfloat162_rn(make_float2(in[0], in[1]));
    vo[1] = __float22bfloat162_rn(make_float2(in[2], in[3]));
    *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(vo);
  } else {
    *reinterpret_cast<float4 *>(dst) = make_float4(in[0], in[1], in[2], in[3]);
  }
}

template <typename T>
__device__ __forceinline__ void Load4x4Img(const T *src, float (&x)[4][4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 raw0 = *reinterpret_cast<const uint4 *>(src);
    const uint4 raw1 = *reinterpret_cast<const uint4 *>(src + 8);
    const __nv_bfloat162 *p0 = reinterpret_cast<const __nv_bfloat162 *>(&raw0);
    const __nv_bfloat162 *p1 = reinterpret_cast<const __nv_bfloat162 *>(&raw1);
    const float2 f00 = __bfloat1622float2(p0[0]);
    const float2 f01 = __bfloat1622float2(p0[1]);
    const float2 f10 = __bfloat1622float2(p0[2]);
    const float2 f11 = __bfloat1622float2(p0[3]);
    const float2 f20 = __bfloat1622float2(p1[0]);
    const float2 f21 = __bfloat1622float2(p1[1]);
    const float2 f30 = __bfloat1622float2(p1[2]);
    const float2 f31 = __bfloat1622float2(p1[3]);
    x[0][0] = f00.x;
    x[0][1] = f00.y;
    x[0][2] = f01.x;
    x[0][3] = f01.y;
    x[1][0] = f10.x;
    x[1][1] = f10.y;
    x[1][2] = f11.x;
    x[1][3] = f11.y;
    x[2][0] = f20.x;
    x[2][1] = f20.y;
    x[2][2] = f21.x;
    x[2][3] = f21.y;
    x[3][0] = f30.x;
    x[3][1] = f30.y;
    x[3][2] = f31.x;
    x[3][3] = f31.y;
  } else {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float4 v = *reinterpret_cast<const float4 *>(src + r * 4);
      x[r][0] = v.x;
      x[r][1] = v.y;
      x[r][2] = v.z;
      x[r][3] = v.w;
    }
  }
}

template <typename T>
__device__ __forceinline__ void Store4x4Img(T *dst, const float (&o)[4][4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    __nv_bfloat162 v0[4];
    __nv_bfloat162 v1[4];
    v0[0] = __float22bfloat162_rn(make_float2(o[0][0], o[0][1]));
    v0[1] = __float22bfloat162_rn(make_float2(o[0][2], o[0][3]));
    v0[2] = __float22bfloat162_rn(make_float2(o[1][0], o[1][1]));
    v0[3] = __float22bfloat162_rn(make_float2(o[1][2], o[1][3]));
    v1[0] = __float22bfloat162_rn(make_float2(o[2][0], o[2][1]));
    v1[1] = __float22bfloat162_rn(make_float2(o[2][2], o[2][3]));
    v1[2] = __float22bfloat162_rn(make_float2(o[3][0], o[3][1]));
    v1[3] = __float22bfloat162_rn(make_float2(o[3][2], o[3][3]));
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(v0);
    *reinterpret_cast<uint4 *>(dst + 8) = *reinterpret_cast<const uint4 *>(v1);
  } else {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      *reinterpret_cast<float4 *>(dst + r * 4) =
          make_float4(o[r][0], o[r][1], o[r][2], o[r][3]);
    }
  }
}

template <typename T>
__device__ __forceinline__ float ComputeOriginShiftVal(
    const T *__restrict__ x_ptr, int32_t c, int32_t SIDE_IN, float w4, float w5,
    float w7, float w8) {
  const T *x0 = x_ptr + static_cast<int64_t>(c) * SIDE_IN * SIDE_IN;
  float s = common::cuda::Cast<float>(x0[0]) * w4;
  s = fmaf(common::cuda::Cast<float>(x0[1]), w5, s);
  s = fmaf(common::cuda::Cast<float>(x0[SIDE_IN]), w7, s);
  s = fmaf(common::cuda::Cast<float>(x0[SIDE_IN + 1]), w8, s);
  return s;
}

template <int BLOCK_SIZE>
__device__ __forceinline__ void BlockReduceSum1FP32(float &a) {
  constexpr int kWarps = BLOCK_SIZE / 32;
  __shared__ float sa[kWarps];
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    a += __shfl_down_sync(0xffffffffU, a, offset);
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) {
    sa[warp] = a;
  }
  __syncthreads();
  if (warp == 0) {
    a = (lane < kWarps) ? sa[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      a += __shfl_down_sync(0xffffffffU, a, offset);
    }
  }
}

template <int BLOCK_SIZE>
__device__ __forceinline__ void BlockReduceSum2FP32(float &a, float &b) {
  constexpr int kWarps = BLOCK_SIZE / 32;
  __shared__ float sa[kWarps];
  __shared__ float sb[kWarps];
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    a += __shfl_down_sync(0xffffffffU, a, offset);
    b += __shfl_down_sync(0xffffffffU, b, offset);
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) {
    sa[warp] = a;
    sb[warp] = b;
  }
  __syncthreads();
  if (warp == 0) {
    a = (lane < kWarps) ? sa[lane] : 0.0f;
    b = (lane < kWarps) ? sb[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      a += __shfl_down_sync(0xffffffffU, a, offset);
      b += __shfl_down_sync(0xffffffffU, b, offset);
    }
  }
}

template <int BLOCK_SIZE>
__device__ __forceinline__ float BlockReduce9Elem(float (&acc)[9]) {
  constexpr int kWarps = BLOCK_SIZE / 32;
  __shared__ float warp_sums[kWarps][9];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = acc[k];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    if (lane == 0) {
      warp_sums[warp][k] = v;
    }
  }
  __syncthreads();
  float sum = 0.0f;
  if (threadIdx.x < 9) {
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sum += warp_sums[w][threadIdx.x];
    }
  }
  return sum;
}

inline int64_t ChooseDwBnSplitBlocks(int64_t C, int64_t N,
                                     int64_t imgs_per_iter) {
  const int64_t max_splits =
      std::max<int64_t>(1, std::min<int64_t>(32, N / imgs_per_iter));
  const int64_t target_blocks = GetDwBnTargetBlocks();
  if (C >= target_blocks || max_splits <= 1) {
    return 1;
  }
  const int64_t raw_target = CEIL_DIV(target_blocks, C);
  int64_t pow2 = 1;
  while (pow2 < raw_target && (pow2 * 2) <= max_splits) {
    pow2 *= 2;
  }
  return std::max<int64_t>(1, std::min<int64_t>(pow2, max_splits));
}

template <typename Fn>
inline void DispatchActType(int32_t act_type, Fn &&fn) {
  if (act_type == 0) {
    fn.template operator()<0>();
  } else if (act_type == 1) {
    fn.template operator()<1>();
  } else {
    fn.template operator()<2>();
  }
}

// ============================================================================
// 1. s=1, p=1, SIDE=4: Register-Only Single-Pass Forward & Backward
//    (1 thread = 1 full 4x4 image for N <= BLOCK_SIZE; multi-iter loop for
//    larger N. Zero SMEM for data, zero z/dz DRAM buffers.)
// ============================================================================

template <int BLOCK_SIZE, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(BLOCK_SIZE) void FusedDwBnS1P1Reg4x4ForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    int32_t N, int32_t C, bool training, double inv_M, double inv_M_unbiased,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    float *__restrict__ running_mean, float *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, T *__restrict__ y_ptr,
    float momentum, float eps) {
  __shared__ float s_bcast[2];
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;

  auto conv4x4 = [&](const float(&x)[4][4], float(&z)[4][4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float acc = x[r][s] * w4;
        if (r > 0) {
          if (s > 0) acc = fmaf(x[r - 1][s - 1], w0, acc);
          acc = fmaf(x[r - 1][s], w1, acc);
          if (s < 3) acc = fmaf(x[r - 1][s + 1], w2, acc);
        }
        if (s > 0) acc = fmaf(x[r][s - 1], w3, acc);
        if (s < 3) acc = fmaf(x[r][s + 1], w5, acc);
        if (r < 3) {
          if (s > 0) acc = fmaf(x[r + 1][s - 1], w6, acc);
          acc = fmaf(x[r + 1][s], w7, acc);
          if (s < 3) acc = fmaf(x[r + 1][s + 1], w8, acc);
        }
        z[r][s] = acc;
      }
    }
  };

  if (N <= BLOCK_SIZE) {
    float z[4][4];
    float local_sum = 0.0f;
    const bool active = (tid < N);
    if (active) {
      float x[4][4];
      Load4x4Img<T>(x_ptr + (static_cast<int64_t>(tid) * C + c) * 16, x);
      conv4x4(x, z);
      if (training) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            local_sum += z[r][s];
          }
        }
      }
    }

    float scale = 0.0f;
    float shift = 0.0f;
    if (training) {
      BlockReduceSum1FP32<BLOCK_SIZE>(local_sum);
      if (tid == 0) {
        s_bcast[0] = static_cast<float>(static_cast<double>(local_sum) * inv_M);
      }
      __syncthreads();
      const float mean = s_bcast[0];
      float local_sq = 0.0f;
      if (active) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float d = z[r][s] - mean;
            local_sq = fmaf(d, d, local_sq);
          }
        }
      }
      BlockReduceSum1FP32<BLOCK_SIZE>(local_sq);
      if (tid == 0) {
        const double m2 = static_cast<double>(local_sq);
        const float var = static_cast<float>(m2 * inv_M);
        const float invstd = 1.0f / sqrtf(var + eps);
        save_mean[c] = mean;
        save_invstd[c] = invstd;
        if (running_mean != nullptr && running_var != nullptr) {
          const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
          running_mean[c] =
              (1.0f - momentum) * running_mean[c] + momentum * mean;
          running_var[c] =
              (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
        }
        if (c == 0 && num_batches_tracked != nullptr) {
          *num_batches_tracked += 1;
        }
        const float sc = gamma * invstd;
        s_bcast[0] = sc;
        s_bcast[1] = beta - mean * sc;
      }
      __syncthreads();
      scale = s_bcast[0];
      shift = s_bcast[1];
    } else {
      const float mean = running_mean[c];
      const float invstd = 1.0f / sqrtf(running_var[c] + eps);
      if (tid == 0) {
        save_mean[c] = mean;
        save_invstd[c] = invstd;
      }
      scale = gamma * invstd;
      shift = beta - mean * scale;
    }

    if (active) {
      float y[4][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          y[r][s] = ApplyDwBnActFwdFloat<ActType>(fmaf(z[r][s], scale, shift));
        }
      }
      Store4x4Img<T>(y_ptr + (static_cast<int64_t>(tid) * C + c) * 16, y);
    }
    return;
  }

  // Multi-iteration path for N > BLOCK_SIZE (re-reads L2-hot 4x4 x).
  float scale = 0.0f;
  float shift = 0.0f;
  if (training) {
    const float shift_val =
        ComputeOriginShiftVal<T>(x_ptr, c, 4, w4, w5, w7, w8);
    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
      float x[4][4], z[4][4];
      Load4x4Img<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * 16, x);
      conv4x4(x, z);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float d = z[r][s] - shift_val;
          sum += d;
          sq_sum = fmaf(d, d, sq_sum);
        }
      }
    }
    BlockReduceSum2FP32<BLOCK_SIZE>(sum, sq_sum);
    if (tid == 0) {
      const double d_sum = static_cast<double>(sum);
      const double d_sq = static_cast<double>(sq_sum);
      const double delta_mean = d_sum * inv_M;
      const float mean =
          static_cast<float>(static_cast<double>(shift_val) + delta_mean);
      const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
      const float var = static_cast<float>(m2 * inv_M);
      const float invstd = 1.0f / sqrtf(var + eps);
      save_mean[c] = mean;
      save_invstd[c] = invstd;
      if (running_mean != nullptr && running_var != nullptr) {
        const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
        running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
        running_var[c] =
            (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
      }
      if (c == 0 && num_batches_tracked != nullptr) {
        *num_batches_tracked += 1;
      }
      const float sc = gamma * invstd;
      s_bcast[0] = sc;
      s_bcast[1] = beta - mean * sc;
    }
    __syncthreads();
    scale = s_bcast[0];
    shift = s_bcast[1];
  } else {
    const float mean = running_mean[c];
    const float invstd = 1.0f / sqrtf(running_var[c] + eps);
    if (tid == 0) {
      save_mean[c] = mean;
      save_invstd[c] = invstd;
    }
    scale = gamma * invstd;
    shift = beta - mean * scale;
  }

  for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
    float x[4][4], z[4][4], y[4][4];
    Load4x4Img<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * 16, x);
    conv4x4(x, z);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        y[r][s] = ApplyDwBnActFwdFloat<ActType>(fmaf(z[r][s], scale, shift));
      }
    }
    Store4x4Img<T>(y_ptr + (static_cast<int64_t>(n) * C + c) * 16, y);
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(BLOCK_SIZE) void FusedDwBnS1P1Reg4x4BackwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const T *__restrict__ dy_ptr, int32_t N, int32_t C, bool training,
    T *__restrict__ dx_ptr, TWeight *__restrict__ dw_dw_ptr,
    TWeight *__restrict__ dw_bn_ptr, TWeight *__restrict__ db_bn_ptr) {
  __shared__ float s_bcast[2];
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;
  const float inv_M = 1.0f / static_cast<float>(static_cast<int64_t>(N) * 16);

  auto eval_z_at = [&](const float(&x)[4][4], int r, int s) -> float {
    float acc = x[r][s] * w4;
    if (r > 0) {
      if (s > 0) acc = fmaf(x[r - 1][s - 1], w0, acc);
      acc = fmaf(x[r - 1][s], w1, acc);
      if (s < 3) acc = fmaf(x[r - 1][s + 1], w2, acc);
    }
    if (s > 0) acc = fmaf(x[r][s - 1], w3, acc);
    if (s < 3) acc = fmaf(x[r][s + 1], w5, acc);
    if (r < 3) {
      if (s > 0) acc = fmaf(x[r + 1][s - 1], w6, acc);
      acc = fmaf(x[r + 1][s], w7, acc);
      if (s < 3) acc = fmaf(x[r + 1][s + 1], w8, acc);
    }
    return acc;
  };

  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (N <= BLOCK_SIZE) {
    float x[4][4];
    float dy[4][4];
    float s_dy = 0.0f;
    float s_dy_x = 0.0f;
    const bool active = (tid < N);
    const int64_t off = (static_cast<int64_t>(tid) * C + c) * 16;
    if (active) {
      Load4x4Img<T>(x_ptr + off, x);
      Load4x4Img<T>(dy_ptr + off, dy);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float z = eval_z_at(x, r, s);
          const float dm = MaskDwBnActDy<T, ActType>(z, scale, shift, dy[r][s]);
          dy[r][s] = dm;
          s_dy += dm;
          s_dy_x = fmaf(dm, z - mean, s_dy_x);
        }
      }
    }

    BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
    if (tid == 0) {
      const float sum_dy_xhat = s_dy_x * invstd;
      if (dw_bn_ptr != nullptr) {
        dw_bn_ptr[c] = common::cuda::Cast<TWeight>(sum_dy_xhat);
      }
      if (db_bn_ptr != nullptr) {
        db_bn_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
      }
      s_bcast[0] = s_dy * inv_M;
      s_bcast[1] = sum_dy_xhat * inv_M * invstd;
    }
    __syncthreads();
    const float mean_dy = s_bcast[0];
    const float k_x = s_bcast[1];

    if (active) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float dm = dy[r][s];
          float dz;
          if (training) {
            const float z = eval_z_at(x, r, s);
            dz = scale * (dm - mean_dy - (z - mean) * k_x);
          } else {
            dz = scale * dm;
          }
          dy[r][s] = dz;
        }
      }
      if (dw_dw_ptr != nullptr) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float d = dy[r][s];
            if (r > 0) {
              if (s > 0) dw_acc[0] = fmaf(d, x[r - 1][s - 1], dw_acc[0]);
              dw_acc[1] = fmaf(d, x[r - 1][s], dw_acc[1]);
              if (s < 3) dw_acc[2] = fmaf(d, x[r - 1][s + 1], dw_acc[2]);
            }
            if (s > 0) dw_acc[3] = fmaf(d, x[r][s - 1], dw_acc[3]);
            dw_acc[4] = fmaf(d, x[r][s], dw_acc[4]);
            if (s < 3) dw_acc[5] = fmaf(d, x[r][s + 1], dw_acc[5]);
            if (r < 3) {
              if (s > 0) dw_acc[6] = fmaf(d, x[r + 1][s - 1], dw_acc[6]);
              dw_acc[7] = fmaf(d, x[r + 1][s], dw_acc[7]);
              if (s < 3) dw_acc[8] = fmaf(d, x[r + 1][s + 1], dw_acc[8]);
            }
          }
        }
      }
      if (dx_ptr != nullptr) {
        float dx[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            float acc = dy[r][s] * w4;
            if (r > 0) {
              if (s > 0) acc = fmaf(dy[r - 1][s - 1], w8, acc);
              acc = fmaf(dy[r - 1][s], w7, acc);
              if (s < 3) acc = fmaf(dy[r - 1][s + 1], w6, acc);
            }
            if (s > 0) acc = fmaf(dy[r][s - 1], w5, acc);
            if (s < 3) acc = fmaf(dy[r][s + 1], w3, acc);
            if (r < 3) {
              if (s > 0) acc = fmaf(dy[r + 1][s - 1], w2, acc);
              acc = fmaf(dy[r + 1][s], w1, acc);
              if (s < 3) acc = fmaf(dy[r + 1][s + 1], w0, acc);
            }
            dx[r][s] = acc;
          }
        }
        Store4x4Img<T>(dx_ptr + off, dx);
      }
    }
  } else {
    float s_dy = 0.0f;
    float s_dy_x = 0.0f;
    for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
      const int64_t off = (static_cast<int64_t>(n) * C + c) * 16;
      float x[4][4], dy[4][4];
      Load4x4Img<T>(x_ptr + off, x);
      Load4x4Img<T>(dy_ptr + off, dy);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float z = eval_z_at(x, r, s);
          const float dm = MaskDwBnActDy<T, ActType>(z, scale, shift, dy[r][s]);
          s_dy += dm;
          s_dy_x = fmaf(dm, z - mean, s_dy_x);
        }
      }
    }
    BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
    if (tid == 0) {
      const float sum_dy_xhat = s_dy_x * invstd;
      if (dw_bn_ptr != nullptr) {
        dw_bn_ptr[c] = common::cuda::Cast<TWeight>(sum_dy_xhat);
      }
      if (db_bn_ptr != nullptr) {
        db_bn_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
      }
      s_bcast[0] = s_dy * inv_M;
      s_bcast[1] = sum_dy_xhat * inv_M * invstd;
    }
    __syncthreads();
    const float mean_dy = s_bcast[0];
    const float k_x = s_bcast[1];

    for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
      const int64_t off = (static_cast<int64_t>(n) * C + c) * 16;
      float x[4][4], dz[4][4];
      Load4x4Img<T>(x_ptr + off, x);
      Load4x4Img<T>(dy_ptr + off, dz);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float z = eval_z_at(x, r, s);
          const float dm = MaskDwBnActDy<T, ActType>(z, scale, shift, dz[r][s]);
          dz[r][s] = training ? (scale * (dm - mean_dy - (z - mean) * k_x))
                              : (scale * dm);
        }
      }
      if (dw_dw_ptr != nullptr) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float d = dz[r][s];
            if (r > 0) {
              if (s > 0) dw_acc[0] = fmaf(d, x[r - 1][s - 1], dw_acc[0]);
              dw_acc[1] = fmaf(d, x[r - 1][s], dw_acc[1]);
              if (s < 3) dw_acc[2] = fmaf(d, x[r - 1][s + 1], dw_acc[2]);
            }
            if (s > 0) dw_acc[3] = fmaf(d, x[r][s - 1], dw_acc[3]);
            dw_acc[4] = fmaf(d, x[r][s], dw_acc[4]);
            if (s < 3) dw_acc[5] = fmaf(d, x[r][s + 1], dw_acc[5]);
            if (r < 3) {
              if (s > 0) dw_acc[6] = fmaf(d, x[r + 1][s - 1], dw_acc[6]);
              dw_acc[7] = fmaf(d, x[r + 1][s], dw_acc[7]);
              if (s < 3) dw_acc[8] = fmaf(d, x[r + 1][s + 1], dw_acc[8]);
            }
          }
        }
      }
      if (dx_ptr != nullptr) {
        float dx[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            float acc = dz[r][s] * w4;
            if (r > 0) {
              if (s > 0) acc = fmaf(dz[r - 1][s - 1], w8, acc);
              acc = fmaf(dz[r - 1][s], w7, acc);
              if (s < 3) acc = fmaf(dz[r - 1][s + 1], w6, acc);
            }
            if (s > 0) acc = fmaf(dz[r][s - 1], w5, acc);
            if (s < 3) acc = fmaf(dz[r][s + 1], w3, acc);
            if (r < 3) {
              if (s > 0) acc = fmaf(dz[r + 1][s - 1], w2, acc);
              acc = fmaf(dz[r + 1][s], w1, acc);
              if (s < 3) acc = fmaf(dz[r + 1][s + 1], w0, acc);
            }
            dx[r][s] = acc;
          }
        }
        Store4x4Img<T>(dx_ptr + off, dx);
      }
    }
  }

  if (dw_dw_ptr != nullptr) {
    const float sum = BlockReduce9Elem<BLOCK_SIZE>(dw_acc);
    if (tid < 9) {
      dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TWeight>(sum);
    }
  }
}

// ============================================================================
// 2. s=1, p=1, SIDE in {8, 16, 32}:
//    - SIDE=8, N <= 128 Forward: Single-pass register-cached (zero x re-read!)
//    - SIDE in {8, 16}, blocks_per_c == 1: Single-pass L2-recompute Fwd & Bwd
//      (with optional BF16 register cache for SIDE=8 N<=128 Bwd!)
//    - SIDE in {16, 32}, blocks_per_c > 1: 2-kernel Split-N with fused atomic
//      last-block finalize (zero z/dz DRAM buffers, zero separate Finalize!)
//    - Eval mode (SIDE in {8, 16, 32}): 1-kernel Apply directly!
// ============================================================================

template <int SIDE>
struct S1P1Layout {
  static constexpr int kSegsPerRow = SIDE / 8;
  static constexpr int kSegsPerImg = SIDE * kSegsPerRow;
  static constexpr int kImgsPerIter = 256 / kSegsPerImg;
  static constexpr bool kWarpLocal = (SIDE == 8 || SIDE == 16);
  static constexpr int kPadH = SIDE + 2;
  static constexpr int kPadW = SIDE + 3;
  static constexpr int kHW = SIDE * SIDE;
  static constexpr int kSegShift = (SIDE == 32) ? 7 : (SIDE == 16 ? 5 : 3);
  static constexpr int kRowShift = (SIDE == 32) ? 2 : (SIDE == 16 ? 1 : 0);
};

template <int SIDE>
__device__ __forceinline__ void ZeroS1P1Halo(
    float (&smem)[S1P1Layout<SIDE>::kImgsPerIter][S1P1Layout<SIDE>::kPadH]
                 [S1P1Layout<SIDE>::kPadW],
    int32_t im, int32_t row, int32_t seg, int32_t col0) {
  constexpr int kSegsPerRow = S1P1Layout<SIDE>::kSegsPerRow;
  if (row == 0) {
    if (seg == 0) smem[im][0][0] = 0.0f;
    if (seg == kSegsPerRow - 1) smem[im][0][SIDE + 1] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      smem[im][0][col0 + 1 + j] = 0.0f;
    }
  }
  if (row == SIDE - 1) {
    if (seg == 0) smem[im][SIDE + 1][0] = 0.0f;
    if (seg == kSegsPerRow - 1) smem[im][SIDE + 1][SIDE + 1] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      smem[im][SIDE + 1][col0 + 1 + j] = 0.0f;
    }
  }
  if (seg == 0) smem[im][row + 1][0] = 0.0f;
  if (seg == kSegsPerRow - 1) smem[im][row + 1][SIDE + 1] = 0.0f;
}

__device__ __forceinline__ void Conv3x3Row8FromSmem(
    const float *r0, const float *r1, const float *r2, float w0, float w1,
    float w2, float w3, float w4, float w5, float w6, float w7, float w8,
    float (&out)[8]) {
  float a0 = r0[0], a1 = r0[1];
  float b0 = r1[0], b1 = r1[1];
  float c0 = r2[0], c1 = r2[1];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a2 = r0[j + 2];
    const float b2 = r1[j + 2];
    const float c2 = r2[j + 2];
    float acc = a0 * w0;
    acc = fmaf(a1, w1, acc);
    acc = fmaf(a2, w2, acc);
    acc = fmaf(b0, w3, acc);
    acc = fmaf(b1, w4, acc);
    acc = fmaf(b2, w5, acc);
    acc = fmaf(c0, w6, acc);
    acc = fmaf(c1, w7, acc);
    acc = fmaf(c2, w8, acc);
    out[j] = acc;
    a0 = a1;
    a1 = a2;
    b0 = b1;
    b1 = b2;
    c0 = c1;
    c1 = c2;
  }
}

__device__ __forceinline__ void AccumDwRow8FromSmem(const float *r0,
                                                    const float *r1,
                                                    const float *r2,
                                                    const float (&dz)[8],
                                                    float (&acc)[9]) {
  float a0 = r0[0], a1 = r0[1];
  float b0 = r1[0], b1 = r1[1];
  float c0 = r2[0], c1 = r2[1];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float d = dz[j];
    const float a2 = r0[j + 2];
    const float b2 = r1[j + 2];
    const float c2 = r2[j + 2];
    acc[0] = fmaf(d, a0, acc[0]);
    acc[1] = fmaf(d, a1, acc[1]);
    acc[2] = fmaf(d, a2, acc[2]);
    acc[3] = fmaf(d, b0, acc[3]);
    acc[4] = fmaf(d, b1, acc[4]);
    acc[5] = fmaf(d, b2, acc[5]);
    acc[6] = fmaf(d, c0, acc[6]);
    acc[7] = fmaf(d, c1, acc[7]);
    acc[8] = fmaf(d, c2, acc[8]);
    a0 = a1;
    a1 = a2;
    b0 = b1;
    b1 = b2;
    c0 = c1;
    c1 = c2;
  }
}

// Single-pass register-cached Forward for SIDE=8, N <= 128 (4 iters of 32
// imgs).
template <typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedDwBnS1P1Reg8x8ForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    int32_t N, int32_t C, double inv_M, double inv_M_unbiased,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    float *__restrict__ running_mean, float *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, T *__restrict__ y_ptr,
    float momentum, float eps) {
  using L = S1P1Layout<8>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ float s_bcast[2];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> L::kSegShift;
  const int32_t row = tid & 7;

  ZeroS1P1Halo<8>(smem, im, row, 0, 0);
  __syncwarp();

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;

  float z_reg[4][8];
  float local_sum = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 32 + im;
    const bool active = (n < N);
    if (active) {
      float xf[8];
      LoadVec8Float<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * 64 + row * 8,
                       xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][1 + j] = xf[j];
      }
    }
    __syncwarp();
    if (active) {
      Conv3x3Row8FromSmem(&smem[im][row][0], &smem[im][row + 1][0],
                          &smem[im][row + 2][0], w0, w1, w2, w3, w4, w5, w6, w7,
                          w8, z_reg[it]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        local_sum += z_reg[it][j];
      }
    }
    __syncwarp();
  }

  BlockReduceSum1FP32<256>(local_sum);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum) * inv_M);
  }
  __syncthreads();
  const float mean = s_bcast[0];

  float local_sq = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    if (it * 32 + im < N) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = z_reg[it][j] - mean;
        local_sq = fmaf(d, d, local_sq);
      }
    }
  }
  BlockReduceSum1FP32<256>(local_sq);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq);
    const float var = static_cast<float>(m2 * inv_M);
    const float invstd = 1.0f / sqrtf(var + eps);
    save_mean[c] = mean;
    save_invstd[c] = invstd;
    if (running_mean != nullptr && running_var != nullptr) {
      const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
      running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
      running_var[c] =
          (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
    }
    if (c == 0 && num_batches_tracked != nullptr) {
      *num_batches_tracked += 1;
    }
    const float sc = gamma * invstd;
    s_bcast[0] = sc;
    s_bcast[1] = beta - mean * sc;
  }
  __syncthreads();
  const float scale = s_bcast[0];
  const float shift = s_bcast[1];

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 32 + im;
    if (n < N) {
      float yf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        yf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(z_reg[it][j], scale, shift));
      }
      StoreVec8Float<T>(
          y_ptr + (static_cast<int64_t>(n) * C + c) * 64 + row * 8, yf);
    }
  }
}

// Single-pass L2-recompute Forward for SIDE in {8, 16}, blocks_per_c == 1.
template <int SIDE, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedDwBnS1P1SinglePassForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    int32_t N, int32_t C, double inv_M, double inv_M_unbiased,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    float *__restrict__ running_mean, float *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, T *__restrict__ y_ptr,
    float momentum, float eps) {
  static_assert(SIDE == 8 || SIDE == 16, "Supported SIDE: 8, 16");
  using L = S1P1Layout<SIDE>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ float s_bcast[2];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> L::kSegShift;
  const int32_t rem = tid & (L::kSegsPerImg - 1);
  const int32_t row = rem >> L::kRowShift;
  const int32_t seg = rem & (L::kSegsPerRow - 1);
  const int32_t col0 = seg << 3;

  ZeroS1P1Halo<SIDE>(smem, im, row, seg, col0);
  __syncwarp();

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float shift_val =
      ComputeOriginShiftVal<T>(x_ptr, c, SIDE, w4, w5, w7, w8);

  float sum = 0.0f;
  float sq_sum = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < N);
    if (active) {
      float xf[8];
      LoadVec8Float<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * L::kHW +
                           row * SIDE + col0,
                       xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] = xf[j];
      }
    }
    __syncwarp();
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                          &smem[im][row + 2][col0], w0, w1, w2, w3, w4, w5, w6,
                          w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = zf[j] - shift_val;
        sum += d;
        sq_sum = fmaf(d, d, sq_sum);
      }
    }
    __syncwarp();
  }

  BlockReduceSum2FP32<256>(sum, sq_sum);
  if (tid == 0) {
    const double d_sum = static_cast<double>(sum);
    const double d_sq = static_cast<double>(sq_sum);
    const double delta_mean = d_sum * inv_M;
    const float mean =
        static_cast<float>(static_cast<double>(shift_val) + delta_mean);
    const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
    const float var = static_cast<float>(m2 * inv_M);
    const float invstd = 1.0f / sqrtf(var + eps);
    save_mean[c] = mean;
    save_invstd[c] = invstd;
    if (running_mean != nullptr && running_var != nullptr) {
      const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
      running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
      running_var[c] =
          (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
    }
    if (c == 0 && num_batches_tracked != nullptr) {
      *num_batches_tracked += 1;
    }
    const float sc = gamma * invstd;
    s_bcast[0] = sc;
    s_bcast[1] = beta - mean * sc;
  }
  __syncthreads();
  const float scale = s_bcast[0];
  const float shift = s_bcast[1];

  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < N);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
    if (active) {
      float xf[8];
      LoadVec8Float<T>(x_ptr + off, xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] = xf[j];
      }
    }
    __syncwarp();
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                          &smem[im][row + 2][col0], w0, w1, w2, w3, w4, w5, w6,
                          w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale, shift));
      }
      StoreVec8Float<T>(y_ptr + off, zf);
    }
    __syncwarp();
  }
}

// Split-N Forward Pass 1: Stats + Last-Block Atomic Finalize (SIDE in {16, 32})
template <int SIDE, typename T, typename TWeight>
__global__ __launch_bounds__(256) void FusedDwBnS1P1SplitStatsKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c, float *__restrict__ partial_buf,
    int32_t *__restrict__ done_cnt, double inv_M, double inv_M_unbiased,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    float *__restrict__ running_mean, float *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, float momentum, float eps) {
  static_assert(SIDE == 16 || SIDE == 32, "Supported SIDE: 16, 32");
  using L = S1P1Layout<SIDE>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ int32_t s_is_last;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> L::kSegShift;
  const int32_t rem = tid & (L::kSegsPerImg - 1);
  const int32_t row = rem >> L::kRowShift;
  const int32_t seg = rem & (L::kSegsPerRow - 1);
  const int32_t col0 = seg << 3;

  ZeroS1P1Halo<SIDE>(smem, im, row, seg, col0);
  if constexpr (L::kWarpLocal) {
    __syncwarp();
  } else {
    __syncthreads();
  }

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);
  const float shift_val =
      ComputeOriginShiftVal<T>(x_ptr, c, SIDE, w4, w5, w7, w8);

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float sum = 0.0f;
  float sq_sum = 0.0f;

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < n_end);
    if (active) {
      float xf[8];
      LoadVec8Float<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * L::kHW +
                           row * SIDE + col0,
                       xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] = xf[j];
      }
    }
    if constexpr (L::kWarpLocal) {
      __syncwarp();
    } else {
      __syncthreads();
    }
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                          &smem[im][row + 2][col0], w0, w1, w2, w3, w4, w5, w6,
                          w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = zf[j] - shift_val;
        sum += d;
        sq_sum = fmaf(d, d, sq_sum);
      }
    }
    if (n0 + L::kImgsPerIter < n_end) {
      if constexpr (L::kWarpLocal) {
        __syncwarp();
      } else {
        __syncthreads();
      }
    }
  }

  BlockReduceSum2FP32<256>(sum, sq_sum);
  if (tid == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    __stcg(partial_buf + out_idx, sum);
    __stcg(partial_buf + stride + out_idx, sq_sum);
    __threadfence();
    const int32_t prev = atomicAdd(done_cnt + c, 1);
    if (prev == blocks_per_c - 1) {
      atomicExch(done_cnt + c, 0);
      s_is_last = 1;
    } else {
      s_is_last = 0;
    }
  }
  __syncthreads();

  if (s_is_last != 0 && tid < 32) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    float f_sum = 0.0f;
    float f_sq = 0.0f;
    if (tid < blocks_per_c) {
      const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + tid;
      f_sum = __ldcg(partial_buf + idx);
      f_sq = __ldcg(partial_buf + stride + idx);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      f_sum += __shfl_down_sync(0xffffffffU, f_sum, offset);
      f_sq += __shfl_down_sync(0xffffffffU, f_sq, offset);
    }
    if (tid == 0) {
      const double d_sum = static_cast<double>(f_sum);
      const double d_sq = static_cast<double>(f_sq);
      const double delta_mean = d_sum * inv_M;
      const float mean =
          static_cast<float>(static_cast<double>(shift_val) + delta_mean);
      const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
      const float var = static_cast<float>(m2 * inv_M);
      const float invstd = 1.0f / sqrtf(var + eps);
      save_mean[c] = mean;
      save_invstd[c] = invstd;
      if (running_mean != nullptr && running_var != nullptr) {
        const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
        running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
        running_var[c] =
            (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
      }
      if (c == 0 && num_batches_tracked != nullptr) {
        *num_batches_tracked += 1;
      }
    }
  }
}

// Forward Pass 2 (and Eval-mode 1-kernel Forward) for SIDE in {8, 16, 32}.
template <int SIDE, typename T, typename TWeight, int ActType, bool EvalMode,
          bool UseLdcs = false>
__global__ __launch_bounds__(256, 4) void FusedDwBnS1P1ApplyKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ mean_in, const float *__restrict__ var_or_inv_in,
    float *__restrict__ save_mean_out, float *__restrict__ save_invstd_out,
    T *__restrict__ y_ptr, int32_t N, int32_t C, float eps) {
  static_assert(SIDE == 8 || SIDE == 16 || SIDE == 32,
                "Supported SIDE: 8, 16, 32");
  using L = S1P1Layout<SIDE>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t n_base = static_cast<int32_t>(blockIdx.y) * L::kImgsPerIter;
  if (c >= C || n_base >= N) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> L::kSegShift;
  const int32_t rem = tid & (L::kSegsPerImg - 1);
  const int32_t row = rem >> L::kRowShift;
  const int32_t seg = rem & (L::kSegsPerRow - 1);
  const int32_t col0 = seg << 3;
  const int32_t n = n_base + im;

  const float mean = mean_in[c];
  const float invstd =
      EvalMode ? (1.0f / sqrtf(var_or_inv_in[c] + eps)) : var_or_inv_in[c];
  if constexpr (EvalMode) {
    if (blockIdx.y == 0 && tid == 0) {
      save_mean_out[c] = mean;
      save_invstd_out[c] = invstd;
    }
  }
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  const int64_t off =
      (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
  if (n < N) {
    ZeroS1P1Halo<SIDE>(smem, im, row, seg, col0);
    float xf[8];
    LoadVec8Float<T, UseLdcs>(x_ptr + off, xf);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      smem[im][row + 1][col0 + 1 + j] = xf[j];
    }
  }
  if constexpr (L::kWarpLocal) {
    __syncwarp();
  } else {
    __syncthreads();
  }

  if (n >= N) {
    return;
  }

  float zf[8];
  Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                      &smem[im][row + 2][col0], w0, w1, w2, w3, w4, w5, w6, w7,
                      w8, zf);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale, shift));
  }
  StoreVec8Float<T>(y_ptr + off, zf);
}

// Wave-aligned Split-N Forward Pass 2 for SIDE in {16, 32}: amortizes halo
// zeroing & weight/BN scalar loads across multiple images per CTA.
template <int SIDE, typename T, typename TWeight, int ActType, bool UseLdcs>
__global__ __launch_bounds__(256, 4) void FusedDwBnS1P1SplitApplyKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ mean_in, const float *__restrict__ invstd_in,
    T *__restrict__ y_ptr, int32_t N, int32_t C, int32_t blocks_per_c) {
  static_assert(SIDE == 16 || SIDE == 32, "Supported SIDE: 16, 32");
  using L = S1P1Layout<SIDE>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> L::kSegShift;
  const int32_t rem = tid & (L::kSegsPerImg - 1);
  const int32_t row = rem >> L::kRowShift;
  const int32_t seg = rem & (L::kSegsPerRow - 1);
  const int32_t col0 = seg << 3;

  ZeroS1P1Halo<SIDE>(smem, im, row, seg, col0);
  if constexpr (L::kWarpLocal) {
    __syncwarp();
  } else {
    __syncthreads();
  }

  const float mean = mean_in[c];
  const float invstd = invstd_in[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < n_end);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
    if (active) {
      float xf[8];
      LoadVec8Float<T, UseLdcs>(x_ptr + off, xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] = xf[j];
      }
    }
    if constexpr (L::kWarpLocal) {
      __syncwarp();
    } else {
      __syncthreads();
    }
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                          &smem[im][row + 2][col0], w0, w1, w2, w3, w4, w5, w6,
                          w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale, shift));
      }
      StoreVec8Float<T>(y_ptr + off, zf);
    }
    if (n0 + L::kImgsPerIter < n_end) {
      if constexpr (L::kWarpLocal) {
        __syncwarp();
      } else {
        __syncthreads();
      }
    }
  }
}

// Single-pass register-cached Backward for SIDE=8, N <= 128 (4 iters of 32
// imgs). Eliminates Pass-2 global/L2 re-reads of x_ptr and dy_ptr and
// eliminates redundant ActType masking by caching x and masked dy in registers.
template <typename T, typename TWeight, int ActType, bool UseLdcs>
__global__ __launch_bounds__(256) void FusedDwBnS1P1Reg8x8BackwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const T *__restrict__ dy_ptr, int32_t N, int32_t C, bool training,
    T *__restrict__ dx_ptr, TWeight *__restrict__ dw_dw_ptr,
    TWeight *__restrict__ dw_bn_ptr, TWeight *__restrict__ db_bn_ptr) {
  using L = S1P1Layout<8>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ float sw[9];
  __shared__ float s_bcast[2];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    sw[tid] =
        common::cuda::Cast<float>(dw_w_ptr[static_cast<int64_t>(c) * 9 + tid]);
  }
  const int32_t im = tid >> 3;
  const int32_t row = tid & 7;

  ZeroS1P1Halo<8>(smem, im, row, 0, 0);
  __syncthreads();

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;
  const float inv_M = 1.0f / static_cast<float>(static_cast<int64_t>(N) * 64);

  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float x_reg[4][8];
  float dm_reg[4][8];
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 32 + im;
    const bool active = (n < N);
    float dyf[8];
    if (active) {
      const int64_t off = (static_cast<int64_t>(n) * C + c) * 64 + row * 8;
      LoadVec8Float<T, UseLdcs>(x_ptr + off, x_reg[it]);
      LoadVec8Float<T, UseLdcs>(dy_ptr + off, dyf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][1 + j] = x_reg[it][j];
      }
    }
    __syncwarp();
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][0], &smem[im][row + 1][0],
                          &smem[im][row + 2][0], sw[0], sw[1], sw[2], sw[3],
                          sw[4], sw[5], sw[6], sw[7], sw[8], zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float dm = MaskDwBnActDy<T, ActType>(zf[j], scale, shift, dyf[j]);
        dm_reg[it][j] = dm;
        s_dy += dm;
        s_dy_x = fmaf(dm, zf[j] - mean, s_dy_x);
      }
    }
    __syncwarp();
  }

  BlockReduceSum2FP32<256>(s_dy, s_dy_x);
  if (tid == 0) {
    const float sum_dy_xhat = s_dy_x * invstd;
    if (dw_bn_ptr != nullptr) {
      dw_bn_ptr[c] = common::cuda::Cast<TWeight>(sum_dy_xhat);
    }
    if (db_bn_ptr != nullptr) {
      db_bn_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float mean_dy = s_dy * inv_M;
    const float k_x = sum_dy_xhat * inv_M * invstd;
    s_bcast[0] = training ? (-scale * k_x) : 0.0f;
    s_bcast[1] = training ? (scale * (mean * k_x - mean_dy)) : 0.0f;
  }
  __syncthreads();
  const float a_z = s_bcast[0];
  const float b_c = s_bcast[1];

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 32 + im;
    const bool active = (n < N);
    if (active) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][1 + j] = x_reg[it][j];
      }
    }
    __syncwarp();
    float dz[8];
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][0], &smem[im][row + 1][0],
                          &smem[im][row + 2][0], sw[0], sw[1], sw[2], sw[3],
                          sw[4], sw[5], sw[6], sw[7], sw[8], zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        dz[j] = fmaf(scale, dm_reg[it][j], fmaf(a_z, zf[j], b_c));
      }
      if (dw_dw_ptr != nullptr) {
        AccumDwRow8FromSmem(&smem[im][row][0], &smem[im][row + 1][0],
                            &smem[im][row + 2][0], dz, dw_acc);
      }
    }
    __syncwarp();
    if (dx_ptr != nullptr) {
      if (active) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          smem[im][row + 1][1 + j] = dz[j];
        }
      }
      __syncwarp();
      if (active) {
        float dx[8];
        Conv3x3Row8FromSmem(&smem[im][row][0], &smem[im][row + 1][0],
                            &smem[im][row + 2][0], sw[8], sw[7], sw[6], sw[5],
                            sw[4], sw[3], sw[2], sw[1], sw[0], dx);
        const int64_t off = (static_cast<int64_t>(n) * C + c) * 64 + row * 8;
        StoreVec8Float<T>(dx_ptr + off, dx);
      }
      __syncwarp();
    }
  }

  if (dw_dw_ptr != nullptr) {
    const float sum = BlockReduce9Elem<256>(dw_acc);
    if (tid < 9) {
      dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TWeight>(sum);
    }
  }
}

// Single-pass Backward for SIDE in {8, 16}, blocks_per_c == 1.
// Replaces 4 kernels (BN Bwd + DW BwdIn + DW BwdW + DW Finalize) with 1!
template <int SIDE, typename T, typename TWeight, int ActType,
          bool UseLdcs = false>
__global__ __launch_bounds__(256, 4) void FusedDwBnS1P1SinglePassBackwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const T *__restrict__ dy_ptr, int32_t N, int32_t C, bool training,
    T *__restrict__ dx_ptr, TWeight *__restrict__ dw_dw_ptr,
    TWeight *__restrict__ dw_bn_ptr, TWeight *__restrict__ db_bn_ptr) {
  static_assert(SIDE == 8 || SIDE == 16, "Supported SIDE: 8, 16");
  using L = S1P1Layout<SIDE>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ float sw[9];
  __shared__ float s_bcast[2];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    sw[tid] =
        common::cuda::Cast<float>(dw_w_ptr[static_cast<int64_t>(c) * 9 + tid]);
  }
  const int32_t im = tid >> L::kSegShift;
  const int32_t rem = tid & (L::kSegsPerImg - 1);
  const int32_t row = rem >> L::kRowShift;
  const int32_t seg = rem & (L::kSegsPerRow - 1);
  const int32_t col0 = seg << 3;

  ZeroS1P1Halo<SIDE>(smem, im, row, seg, col0);
  __syncthreads();

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;
  const float inv_M =
      1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHW);

  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < N);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
    float dyf[8];
    if (active) {
      float xf[8];
      LoadVec8Float<T, false>(x_ptr + off, xf);
      LoadVec8Float<T, false>(dy_ptr + off, dyf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] = xf[j];
      }
    }
    __syncwarp();
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                          &smem[im][row + 2][col0], sw[0], sw[1], sw[2], sw[3],
                          sw[4], sw[5], sw[6], sw[7], sw[8], zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float dm = MaskDwBnActDy<T, ActType>(zf[j], scale, shift, dyf[j]);
        s_dy += dm;
        s_dy_x = fmaf(dm, zf[j] - mean, s_dy_x);
      }
    }
    __syncwarp();
  }

  BlockReduceSum2FP32<256>(s_dy, s_dy_x);
  if (tid == 0) {
    const float sum_dy_xhat = s_dy_x * invstd;
    if (dw_bn_ptr != nullptr) {
      dw_bn_ptr[c] = common::cuda::Cast<TWeight>(sum_dy_xhat);
    }
    if (db_bn_ptr != nullptr) {
      db_bn_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float mean_dy = s_dy * inv_M;
    const float k_x = sum_dy_xhat * inv_M * invstd;
    s_bcast[0] = training ? (-scale * k_x) : 0.0f;
    s_bcast[1] = training ? (scale * (mean * k_x - mean_dy)) : 0.0f;
  }
  __syncthreads();
  const float a_z = s_bcast[0];
  const float b_c = s_bcast[1];

  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < N);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
    float dyf[8];
    if (active) {
      float xf[8];
      LoadVec8Float<T, UseLdcs>(x_ptr + off, xf);
      LoadVec8Float<T, UseLdcs>(dy_ptr + off, dyf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] = xf[j];
      }
    }
    __syncwarp();
    float dz[8];
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                          &smem[im][row + 2][col0], sw[0], sw[1], sw[2], sw[3],
                          sw[4], sw[5], sw[6], sw[7], sw[8], zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float dm = MaskDwBnActDy<T, ActType>(zf[j], scale, shift, dyf[j]);
        dz[j] = fmaf(scale, dm, fmaf(a_z, zf[j], b_c));
      }
      if (dw_dw_ptr != nullptr) {
        AccumDwRow8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                            &smem[im][row + 2][col0], dz, dw_acc);
      }
    }
    __syncwarp();
    if (dx_ptr != nullptr) {
      if (active) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          smem[im][row + 1][col0 + 1 + j] = dz[j];
        }
      }
      __syncwarp();
      if (active) {
        float dx[8];
        Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                            &smem[im][row + 2][col0], sw[8], sw[7], sw[6],
                            sw[5], sw[4], sw[3], sw[2], sw[1], sw[0], dx);
        StoreVec8Float<T>(dx_ptr + off, dx);
      }
      __syncwarp();
    }
  }

  if (dw_dw_ptr != nullptr) {
    const float sum = BlockReduce9Elem<256>(dw_acc);
    if (tid < 9) {
      dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TWeight>(sum);
    }
  }
}

// Split-N Backward Pass 1: Stats + Last-Block Atomic Finalize (SIDE in {16,32})
template <int SIDE, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedDwBnS1P1SplitBwdStatsKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const T *__restrict__ dy_ptr, int32_t N, int32_t C, int32_t blocks_per_c,
    float *__restrict__ partial_buf, int32_t *__restrict__ done_cnt,
    TWeight *__restrict__ dw_bn_ptr, TWeight *__restrict__ db_bn_ptr,
    float *__restrict__ mean_dy_ptr, float *__restrict__ mean_dy_xhat_ptr) {
  static_assert(SIDE == 16 || SIDE == 32, "Supported SIDE: 16, 32");
  using L = S1P1Layout<SIDE>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ int32_t s_is_last;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> L::kSegShift;
  const int32_t rem = tid & (L::kSegsPerImg - 1);
  const int32_t row = rem >> L::kRowShift;
  const int32_t seg = rem & (L::kSegsPerRow - 1);
  const int32_t col0 = seg << 3;

  ZeroS1P1Halo<SIDE>(smem, im, row, seg, col0);
  if constexpr (L::kWarpLocal) {
    __syncwarp();
  } else {
    __syncthreads();
  }

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < n_end);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
    float dyf[8];
    if (active) {
      float xf[8];
      LoadVec8Float<T>(x_ptr + off, xf);
      LoadVec8Float<T>(dy_ptr + off, dyf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] = xf[j];
      }
    }
    if constexpr (L::kWarpLocal) {
      __syncwarp();
    } else {
      __syncthreads();
    }
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                          &smem[im][row + 2][col0], w0, w1, w2, w3, w4, w5, w6,
                          w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float dm = MaskDwBnActDy<T, ActType>(zf[j], scale, shift, dyf[j]);
        s_dy += dm;
        s_dy_x = fmaf(dm, zf[j] - mean, s_dy_x);
      }
    }
    if (n0 + L::kImgsPerIter < n_end) {
      if constexpr (L::kWarpLocal) {
        __syncwarp();
      } else {
        __syncthreads();
      }
    }
  }

  BlockReduceSum2FP32<256>(s_dy, s_dy_x);
  if (tid == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    __stcg(partial_buf + out_idx, s_dy);
    __stcg(partial_buf + stride + out_idx, s_dy_x * invstd);
    __threadfence();
    const int32_t prev = atomicAdd(done_cnt + c, 1);
    if (prev == blocks_per_c - 1) {
      atomicExch(done_cnt + c, 0);
      s_is_last = 1;
    } else {
      s_is_last = 0;
    }
  }
  __syncthreads();

  if (s_is_last != 0 && tid < 32) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    float f_dy = 0.0f;
    float f_dy_xhat = 0.0f;
    if (tid < blocks_per_c) {
      const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + tid;
      f_dy = __ldcg(partial_buf + idx);
      f_dy_xhat = __ldcg(partial_buf + stride + idx);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      f_dy += __shfl_down_sync(0xffffffffU, f_dy, offset);
      f_dy_xhat += __shfl_down_sync(0xffffffffU, f_dy_xhat, offset);
    }
    if (tid == 0) {
      if (dw_bn_ptr != nullptr) {
        dw_bn_ptr[c] = common::cuda::Cast<TWeight>(f_dy_xhat);
      }
      if (db_bn_ptr != nullptr) {
        db_bn_ptr[c] = common::cuda::Cast<TWeight>(f_dy);
      }
      const float inv_M =
          1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHW);
      mean_dy_ptr[c] = f_dy * inv_M;
      mean_dy_xhat_ptr[c] = f_dy_xhat * inv_M;
    }
  }
}

// Split-N Backward Pass 2: Fused dx + dw_dw + Last-Block Atomic Finalize
template <int SIDE, typename T, typename TWeight, int ActType,
          bool UseLdcs = false>
__global__ __launch_bounds__(256) void FusedDwBnS1P1SplitBwdInWeightKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ mean_dy_ptr,
    const float *__restrict__ mean_dy_xhat_ptr, const T *__restrict__ dy_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c, bool training,
    T *__restrict__ dx_ptr, TWeight *__restrict__ dw_dw_ptr,
    float *__restrict__ partial_dw, int32_t *__restrict__ done_cnt) {
  static_assert(SIDE == 16 || SIDE == 32, "Supported SIDE: 16, 32");
  using L = S1P1Layout<SIDE>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ int32_t s_is_last;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> L::kSegShift;
  const int32_t rem = tid & (L::kSegsPerImg - 1);
  const int32_t row = rem >> L::kRowShift;
  const int32_t seg = rem & (L::kSegsPerRow - 1);
  const int32_t col0 = seg << 3;

  ZeroS1P1Halo<SIDE>(smem, im, row, seg, col0);
  if constexpr (L::kWarpLocal) {
    __syncwarp();
  } else {
    __syncthreads();
  }

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;
  const float mean_dy = mean_dy_ptr[c];
  const float k_x = mean_dy_xhat_ptr[c] * invstd;
  const float a_z = training ? (-scale * k_x) : 0.0f;
  const float b_c = training ? (scale * (mean * k_x - mean_dy)) : 0.0f;

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < n_end);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
    float dyf[8];
    if (active) {
      float xf[8];
      LoadVec8Float<T, UseLdcs>(x_ptr + off, xf);
      LoadVec8Float<T, UseLdcs>(dy_ptr + off, dyf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] = xf[j];
      }
    }
    if constexpr (L::kWarpLocal) {
      __syncwarp();
    } else {
      __syncthreads();
    }

    float dz[8];
    if (active) {
      float zf[8];
      Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                          &smem[im][row + 2][col0], w0, w1, w2, w3, w4, w5, w6,
                          w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float dm = MaskDwBnActDy<T, ActType>(zf[j], scale, shift, dyf[j]);
        dz[j] = fmaf(scale, dm, fmaf(a_z, zf[j], b_c));
      }
      if (dw_dw_ptr != nullptr) {
        AccumDwRow8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                            &smem[im][row + 2][col0], dz, dw_acc);
      }
    }
    if constexpr (L::kWarpLocal) {
      __syncwarp();
    } else {
      __syncthreads();
    }

    if (dx_ptr != nullptr) {
      if (active) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          smem[im][row + 1][col0 + 1 + j] = dz[j];
        }
      }
      if constexpr (L::kWarpLocal) {
        __syncwarp();
      } else {
        __syncthreads();
      }
      if (active) {
        float dx[8];
        Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                            &smem[im][row + 2][col0], w8, w7, w6, w5, w4, w3,
                            w2, w1, w0, dx);
        StoreVec8Float<T>(dx_ptr + off, dx);
      }
      if (n0 + L::kImgsPerIter < n_end) {
        if constexpr (L::kWarpLocal) {
          __syncwarp();
        } else {
          __syncthreads();
        }
      }
    }
  }

  if (dw_dw_ptr != nullptr) {
    const float sum = BlockReduce9Elem<256>(dw_acc);
    if (blocks_per_c == 1) {
      if (tid < 9) {
        dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
            common::cuda::Cast<TWeight>(sum);
      }
      return;
    }
    if (tid < 9) {
      __stcg(
          partial_dw + (static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid,
          sum);
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const int32_t prev = atomicAdd(done_cnt + c, 1);
      if (prev == blocks_per_c - 1) {
        atomicExch(done_cnt + c, 0);
        s_is_last = 1;
      } else {
        s_is_last = 0;
      }
    }
    __syncthreads();
    if (s_is_last != 0 && tid < 9) {
      float total = 0.0f;
      const int64_t base = static_cast<int64_t>(c) * blocks_per_c * 9 + tid;
      for (int32_t b = 0; b < blocks_per_c; ++b) {
        total += __ldcg(partial_dw + base + static_cast<int64_t>(b) * 9);
      }
      dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TWeight>(total);
    }
  }
}

// ============================================================================
// 3. s=2, p=1, SIDE_IN in {8, 16, 32} (SIDE_OUT = SIDE_IN / 2):
//    - SIDE_IN=8, N <= 128 Forward: Single-pass register-cached (8 floats/thr!)
//    - SIDE_IN in {8, 16}, blocks_per_c == 1: Single-pass L2-recompute Fwd/Bwd
//    - SIDE_IN in {16, 32}, blocks_per_c > 1: 2-kernel Split-N with fused
//      last-block atomic finalize (zero z/dz DRAM buffers!)
//    - Eval mode (SIDE_IN in {8, 16, 32}): 1-kernel Apply directly!
// ============================================================================

template <int SIDE_IN, typename T>
struct S2P1Layout {
  static constexpr int kSideOut = SIDE_IN / 2;
  static constexpr int kHWIn = SIDE_IN * SIDE_IN;
  static constexpr int kHWOut = kSideOut * kSideOut;
  static constexpr int kSegsPerRow = kSideOut / 4;
  static constexpr int kSegsPerImg = kSideOut * kSegsPerRow;
  static constexpr int kImgsPerIter = 256 / kSegsPerImg;
  static constexpr int kPadH = SIDE_IN + 2;
  static constexpr int kPadW = SIDE_IN + 3;
  static constexpr int kLoadVec = static_cast<int>(16 / sizeof(T));
  static constexpr int kLoadVecsPerRow = SIDE_IN / kLoadVec;
  static constexpr int kLoadVecsPerImg = kHWIn / kLoadVec;
  static constexpr int kLoadIters = (kImgsPerIter * kLoadVecsPerImg) / 256;
};

template <int SIDE_IN, typename T>
__device__ __forceinline__ void ZeroS2P1Halo(
    T (&sx)[S2P1Layout<SIDE_IN, T>::kImgsPerIter][S2P1Layout<SIDE_IN, T>::kPadH]
           [S2P1Layout<SIDE_IN, T>::kPadW],
    int32_t tid) {
  using L = S2P1Layout<SIDE_IN, T>;
  const T zero_t = common::cuda::Cast<T>(0.0f);
  constexpr int kBorderTB = L::kImgsPerIter * L::kPadH;
  for (int32_t i = tid; i < kBorderTB; i += 256) {
    const int32_t im = i / L::kPadH;
    const int32_t col = i - im * L::kPadH;
    sx[im][0][col] = zero_t;
    sx[im][L::kPadH - 1][col] = zero_t;
  }
  constexpr int kBorderLR = L::kImgsPerIter * SIDE_IN;
  for (int32_t i = tid; i < kBorderLR; i += 256) {
    const int32_t im = i / SIDE_IN;
    const int32_t row = (i - im * SIDE_IN) + 1;
    sx[im][row][0] = zero_t;
    sx[im][row][SIDE_IN + 1] = zero_t;
  }
}

template <int SIDE_IN, typename T, bool UseLdcs = false>
__device__ __forceinline__ void LoadS2P1TileToSmem(
    const T *__restrict__ x_ptr,
    T (&sx)[S2P1Layout<SIDE_IN, T>::kImgsPerIter][S2P1Layout<SIDE_IN, T>::kPadH]
           [S2P1Layout<SIDE_IN, T>::kPadW],
    int32_t n0, int32_t n_end, int32_t c, int32_t C, int32_t tid) {
  using L = S2P1Layout<SIDE_IN, T>;
#pragma unroll
  for (int r = 0; r < L::kLoadIters; ++r) {
    const int32_t vec_id = tid + r * 256;
    const int32_t im = vec_id / L::kLoadVecsPerImg;
    const int32_t rem = vec_id & (L::kLoadVecsPerImg - 1);
    const int32_t y = rem / L::kLoadVecsPerRow;
    const int32_t x0 = (rem & (L::kLoadVecsPerRow - 1)) * L::kLoadVec;
    const int32_t n = n0 + im;
    if (n < n_end) {
      const T *src = x_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWIn +
                     y * SIDE_IN + x0;
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint4 *p4 = reinterpret_cast<const uint4 *>(src);
        const uint4 raw = UseLdcs ? __ldcs(p4) : *p4;
        const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16 *>(&raw);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sx[im][y + 1][x0 + 1 + k] = p[k];
        }
      } else {
        const float4 *p4 = reinterpret_cast<const float4 *>(src);
        const float4 v = UseLdcs ? __ldcs(p4) : *p4;
        sx[im][y + 1][x0 + 1] = v.x;
        sx[im][y + 1][x0 + 2] = v.y;
        sx[im][y + 1][x0 + 3] = v.z;
        sx[im][y + 1][x0 + 4] = v.w;
      }
    }
  }
}

template <typename SmemT>
__device__ __forceinline__ void Conv3x3S2Row4FromSmem(
    const SmemT *r0, const SmemT *r1, const SmemT *r2, float w0, float w1,
    float w2, float w3, float w4, float w5, float w6, float w7, float w8,
    float (&out)[4]) {
  float a0 = common::cuda::Cast<float>(r0[0]);
  float b0 = common::cuda::Cast<float>(r1[0]);
  float c0 = common::cuda::Cast<float>(r2[0]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a1 = common::cuda::Cast<float>(r0[j * 2 + 1]);
    const float a2 = common::cuda::Cast<float>(r0[j * 2 + 2]);
    const float b1 = common::cuda::Cast<float>(r1[j * 2 + 1]);
    const float b2 = common::cuda::Cast<float>(r1[j * 2 + 2]);
    const float c1 = common::cuda::Cast<float>(r2[j * 2 + 1]);
    const float c2 = common::cuda::Cast<float>(r2[j * 2 + 2]);
    float acc = a0 * w0;
    acc = fmaf(a1, w1, acc);
    acc = fmaf(a2, w2, acc);
    acc = fmaf(b0, w3, acc);
    acc = fmaf(b1, w4, acc);
    acc = fmaf(b2, w5, acc);
    acc = fmaf(c0, w6, acc);
    acc = fmaf(c1, w7, acc);
    acc = fmaf(c2, w8, acc);
    out[j] = acc;
    a0 = a2;
    b0 = b2;
    c0 = c2;
  }
}

template <typename SmemT>
__device__ __forceinline__ void AccumDwS2Row4FromSmem(const SmemT *r0,
                                                      const SmemT *r1,
                                                      const SmemT *r2,
                                                      const float (&dz)[4],
                                                      float (&acc)[9]) {
  float a0 = common::cuda::Cast<float>(r0[0]);
  float b0 = common::cuda::Cast<float>(r1[0]);
  float c0 = common::cuda::Cast<float>(r2[0]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float d = dz[j];
    const float a1 = common::cuda::Cast<float>(r0[j * 2 + 1]);
    const float a2 = common::cuda::Cast<float>(r0[j * 2 + 2]);
    const float b1 = common::cuda::Cast<float>(r1[j * 2 + 1]);
    const float b2 = common::cuda::Cast<float>(r1[j * 2 + 2]);
    const float c1 = common::cuda::Cast<float>(r2[j * 2 + 1]);
    const float c2 = common::cuda::Cast<float>(r2[j * 2 + 2]);
    acc[0] = fmaf(d, a0, acc[0]);
    acc[1] = fmaf(d, a1, acc[1]);
    acc[2] = fmaf(d, a2, acc[2]);
    acc[3] = fmaf(d, b0, acc[3]);
    acc[4] = fmaf(d, b1, acc[4]);
    acc[5] = fmaf(d, b2, acc[5]);
    acc[6] = fmaf(d, c0, acc[6]);
    acc[7] = fmaf(d, c1, acc[7]);
    acc[8] = fmaf(d, c2, acc[8]);
    a0 = a2;
    b0 = b2;
    c0 = c2;
  }
}

// Single-pass register-cached Forward for s=2, SIDE_IN=8 -> 4, N <= 128.
template <typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedDwBnS2P1Reg8x8ForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    int32_t N, int32_t C, double inv_M, double inv_M_unbiased,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    float *__restrict__ running_mean, float *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, T *__restrict__ y_ptr,
    float momentum, float eps) {
  using L = S2P1Layout<8, T>;
  __shared__ T sx[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ float s_bcast[2];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t out_im = tid >> 2;
  const int32_t oh = tid & 3;

  ZeroS2P1Halo<8, T>(sx, tid);
  __syncthreads();

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;

  float z_reg[2][4];
  float local_sum = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int32_t n0 = it * 64;
    if (n0 < N) {
      LoadS2P1TileToSmem<8, T>(x_ptr, sx, n0, N, c, C, tid);
      __syncthreads();
      if (n0 + out_im < N) {
        Conv3x3S2Row4FromSmem(&sx[out_im][oh * 2][0],
                              &sx[out_im][oh * 2 + 1][0],
                              &sx[out_im][oh * 2 + 2][0], w0, w1, w2, w3, w4,
                              w5, w6, w7, w8, z_reg[it]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          local_sum += z_reg[it][j];
        }
      }
      if (it == 0 && 64 < N) {
        __syncthreads();
      }
    }
  }

  BlockReduceSum1FP32<256>(local_sum);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum) * inv_M);
  }
  __syncthreads();
  const float mean = s_bcast[0];

  float local_sq = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    if (it * 64 + out_im < N) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float d = z_reg[it][j] - mean;
        local_sq = fmaf(d, d, local_sq);
      }
    }
  }
  BlockReduceSum1FP32<256>(local_sq);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq);
    const float var = static_cast<float>(m2 * inv_M);
    const float invstd = 1.0f / sqrtf(var + eps);
    save_mean[c] = mean;
    save_invstd[c] = invstd;
    if (running_mean != nullptr && running_var != nullptr) {
      const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
      running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
      running_var[c] =
          (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
    }
    if (c == 0 && num_batches_tracked != nullptr) {
      *num_batches_tracked += 1;
    }
    const float sc = gamma * invstd;
    s_bcast[0] = sc;
    s_bcast[1] = beta - mean * sc;
  }
  __syncthreads();
  const float scale = s_bcast[0];
  const float shift = s_bcast[1];

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int32_t n = it * 64 + out_im;
    if (n < N) {
      float yf[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        yf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(z_reg[it][j], scale, shift));
      }
      StoreVec4Float<T>(y_ptr + (static_cast<int64_t>(n) * C + c) * 16 + oh * 4,
                        yf);
    }
  }
}

// Single-pass L2-recompute Forward for s=2, SIDE_IN in {8, 16}, blocks_per_c==1
template <int SIDE_IN, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedDwBnS2P1SinglePassForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    int32_t N, int32_t C, double inv_M, double inv_M_unbiased,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    float *__restrict__ running_mean, float *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, T *__restrict__ y_ptr,
    float momentum, float eps) {
  static_assert(SIDE_IN == 8 || SIDE_IN == 16, "Supported SIDE_IN: 8, 16");
  using L = S2P1Layout<SIDE_IN, T>;
  __shared__ T sx[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ float s_bcast[2];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t out_im = tid / L::kSegsPerImg;
  const int32_t out_rem = tid & (L::kSegsPerImg - 1);
  const int32_t oh = out_rem / L::kSegsPerRow;
  const int32_t ow0 = (out_rem & (L::kSegsPerRow - 1)) * 4;

  ZeroS2P1Halo<SIDE_IN, T>(sx, tid);
  __syncthreads();

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float shift_val =
      ComputeOriginShiftVal<T>(x_ptr, c, SIDE_IN, w4, w5, w7, w8);

  float sum = 0.0f;
  float sq_sum = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    LoadS2P1TileToSmem<SIDE_IN, T>(x_ptr, sx, n0, N, c, C, tid);
    __syncthreads();
    if (n0 + out_im < N) {
      float zf[4];
      Conv3x3S2Row4FromSmem(&sx[out_im][oh * 2][ow0 * 2],
                            &sx[out_im][oh * 2 + 1][ow0 * 2],
                            &sx[out_im][oh * 2 + 2][ow0 * 2], w0, w1, w2, w3,
                            w4, w5, w6, w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float d = zf[j] - shift_val;
        sum += d;
        sq_sum = fmaf(d, d, sq_sum);
      }
    }
    __syncthreads();
  }

  BlockReduceSum2FP32<256>(sum, sq_sum);
  if (tid == 0) {
    const double d_sum = static_cast<double>(sum);
    const double d_sq = static_cast<double>(sq_sum);
    const double delta_mean = d_sum * inv_M;
    const float mean =
        static_cast<float>(static_cast<double>(shift_val) + delta_mean);
    const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
    const float var = static_cast<float>(m2 * inv_M);
    const float invstd = 1.0f / sqrtf(var + eps);
    save_mean[c] = mean;
    save_invstd[c] = invstd;
    if (running_mean != nullptr && running_var != nullptr) {
      const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
      running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
      running_var[c] =
          (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
    }
    if (c == 0 && num_batches_tracked != nullptr) {
      *num_batches_tracked += 1;
    }
    const float sc = gamma * invstd;
    s_bcast[0] = sc;
    s_bcast[1] = beta - mean * sc;
  }
  __syncthreads();
  const float scale = s_bcast[0];
  const float shift = s_bcast[1];

  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    LoadS2P1TileToSmem<SIDE_IN, T>(x_ptr, sx, n0, N, c, C, tid);
    __syncthreads();
    const int32_t n = n0 + out_im;
    if (n < N) {
      float zf[4];
      Conv3x3S2Row4FromSmem(&sx[out_im][oh * 2][ow0 * 2],
                            &sx[out_im][oh * 2 + 1][ow0 * 2],
                            &sx[out_im][oh * 2 + 2][ow0 * 2], w0, w1, w2, w3,
                            w4, w5, w6, w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale, shift));
      }
      StoreVec4Float<T>(y_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWOut +
                            oh * L::kSideOut + ow0,
                        zf);
    }
    if (n0 + L::kImgsPerIter < N) {
      __syncthreads();
    }
  }
}

// Split-N Forward Pass 1 for s=2, SIDE_IN in {16, 32}
template <int SIDE_IN, typename T, typename TWeight>
__global__ __launch_bounds__(256) void FusedDwBnS2P1SplitStatsKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c, float *__restrict__ partial_buf,
    int32_t *__restrict__ done_cnt, double inv_M, double inv_M_unbiased,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    float *__restrict__ running_mean, float *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, float momentum, float eps) {
  static_assert(SIDE_IN == 16 || SIDE_IN == 32, "Supported SIDE_IN: 16, 32");
  using L = S2P1Layout<SIDE_IN, T>;
  __shared__ T sx[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ int32_t s_is_last;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t out_im = tid / L::kSegsPerImg;
  const int32_t out_rem = tid & (L::kSegsPerImg - 1);
  const int32_t oh = out_rem / L::kSegsPerRow;
  const int32_t ow0 = (out_rem & (L::kSegsPerRow - 1)) * 4;

  ZeroS2P1Halo<SIDE_IN, T>(sx, tid);
  __syncthreads();

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);
  const float shift_val =
      ComputeOriginShiftVal<T>(x_ptr, c, SIDE_IN, w4, w5, w7, w8);

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float sum = 0.0f;
  float sq_sum = 0.0f;

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    LoadS2P1TileToSmem<SIDE_IN, T>(x_ptr, sx, n0, n_end, c, C, tid);
    __syncthreads();
    if (n0 + out_im < n_end) {
      float zf[4];
      Conv3x3S2Row4FromSmem(&sx[out_im][oh * 2][ow0 * 2],
                            &sx[out_im][oh * 2 + 1][ow0 * 2],
                            &sx[out_im][oh * 2 + 2][ow0 * 2], w0, w1, w2, w3,
                            w4, w5, w6, w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float d = zf[j] - shift_val;
        sum += d;
        sq_sum = fmaf(d, d, sq_sum);
      }
    }
    if (n0 + L::kImgsPerIter < n_end) {
      __syncthreads();
    }
  }

  BlockReduceSum2FP32<256>(sum, sq_sum);
  if (tid == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    __stcg(partial_buf + out_idx, sum);
    __stcg(partial_buf + stride + out_idx, sq_sum);
    __threadfence();
    const int32_t prev = atomicAdd(done_cnt + c, 1);
    if (prev == blocks_per_c - 1) {
      atomicExch(done_cnt + c, 0);
      s_is_last = 1;
    } else {
      s_is_last = 0;
    }
  }
  __syncthreads();

  if (s_is_last != 0 && tid < 32) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    float f_sum = 0.0f;
    float f_sq = 0.0f;
    if (tid < blocks_per_c) {
      const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + tid;
      f_sum = __ldcg(partial_buf + idx);
      f_sq = __ldcg(partial_buf + stride + idx);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      f_sum += __shfl_down_sync(0xffffffffU, f_sum, offset);
      f_sq += __shfl_down_sync(0xffffffffU, f_sq, offset);
    }
    if (tid == 0) {
      const double d_sum = static_cast<double>(f_sum);
      const double d_sq = static_cast<double>(f_sq);
      const double delta_mean = d_sum * inv_M;
      const float mean =
          static_cast<float>(static_cast<double>(shift_val) + delta_mean);
      const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
      const float var = static_cast<float>(m2 * inv_M);
      const float invstd = 1.0f / sqrtf(var + eps);
      save_mean[c] = mean;
      save_invstd[c] = invstd;
      if (running_mean != nullptr && running_var != nullptr) {
        const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
        running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean;
        running_var[c] =
            (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
      }
      if (c == 0 && num_batches_tracked != nullptr) {
        *num_batches_tracked += 1;
      }
    }
  }
}

// Forward Pass 2 (and Eval-mode 1-kernel) for s=2, SIDE_IN in {8, 16, 32}
template <int SIDE_IN, typename T, typename TWeight, int ActType, bool EvalMode,
          bool UseLdcs = false>
__global__ __launch_bounds__(256) void FusedDwBnS2P1ApplyKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ mean_in, const float *__restrict__ var_or_inv_in,
    float *__restrict__ save_mean_out, float *__restrict__ save_invstd_out,
    T *__restrict__ y_ptr, int32_t N, int32_t C, float eps) {
  static_assert(SIDE_IN == 8 || SIDE_IN == 16 || SIDE_IN == 32,
                "Supported SIDE_IN: 8, 16, 32");
  using L = S2P1Layout<SIDE_IN, T>;
  __shared__ T sx[L::kImgsPerIter][L::kPadH][L::kPadW];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t n_base = static_cast<int32_t>(blockIdx.y) * L::kImgsPerIter;
  if (c >= C || n_base >= N) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float mean = mean_in[c];
  const float invstd =
      EvalMode ? (1.0f / sqrtf(var_or_inv_in[c] + eps)) : var_or_inv_in[c];
  if constexpr (EvalMode) {
    if (blockIdx.y == 0 && tid == 0) {
      save_mean_out[c] = mean;
      save_invstd_out[c] = invstd;
    }
  }
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  ZeroS2P1Halo<SIDE_IN, T>(sx, tid);
  LoadS2P1TileToSmem<SIDE_IN, T, UseLdcs>(x_ptr, sx, n_base, N, c, C, tid);
  __syncthreads();

  const int32_t out_im = tid / L::kSegsPerImg;
  const int32_t n = n_base + out_im;
  if (n >= N) {
    return;
  }
  const int32_t out_rem = tid & (L::kSegsPerImg - 1);
  const int32_t oh = out_rem / L::kSegsPerRow;
  const int32_t ow0 = (out_rem & (L::kSegsPerRow - 1)) * 4;

  float zf[4];
  Conv3x3S2Row4FromSmem(
      &sx[out_im][oh * 2][ow0 * 2], &sx[out_im][oh * 2 + 1][ow0 * 2],
      &sx[out_im][oh * 2 + 2][ow0 * 2], w0, w1, w2, w3, w4, w5, w6, w7, w8, zf);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale, shift));
  }
  StoreVec4Float<T>(y_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWOut +
                        oh * L::kSideOut + ow0,
                    zf);
}

// Helper for s=2 transposed dx write from
// sdz[kImgsPerIter][kSideOut+1][kSideOut+1]
template <int SIDE_IN, typename T>
__device__ __forceinline__ void StoreS2P1DxFromSdz(
    const float (&sdz)[S2P1Layout<SIDE_IN, T>::kImgsPerIter]
                      [S2P1Layout<SIDE_IN, T>::kSideOut + 1]
                      [S2P1Layout<SIDE_IN, T>::kSideOut + 1],
    int32_t out_im, int32_t n, int32_t c, int32_t C, int32_t oh, int32_t ow0,
    float w0, float w1, float w2, float w3, float w4, float w5, float w6,
    float w7, float w8, T *__restrict__ dx_ptr) {
  using L = S2P1Layout<SIDE_IN, T>;
  const float *row0 = &sdz[out_im][oh][ow0];
  const float *row1 = &sdz[out_im][oh + 1][ow0];
  float d00 = row0[0];
  float d10 = row1[0];
  float out0[8], out1[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float d01 = row0[j + 1];
    const float d11 = row1[j + 1];
    out0[j * 2] = d00 * w4;
    out0[j * 2 + 1] = fmaf(d00, w5, d01 * w3);
    out1[j * 2] = fmaf(d00, w7, d10 * w1);
    out1[j * 2 + 1] = fmaf(d00, w8, fmaf(d01, w6, fmaf(d10, w2, d11 * w0)));
    d00 = d01;
    d10 = d11;
  }
  T *dx_nc = dx_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWIn;
  T *dst0 = dx_nc + (oh * 2) * SIDE_IN + (ow0 * 2);
  StoreVec8Float<T>(dst0, out0);
  StoreVec8Float<T>(dst0 + SIDE_IN, out1);
}

// Single-pass Backward for s=2, SIDE_IN in {8, 16}, blocks_per_c == 1.
template <int SIDE_IN, typename T, typename TWeight, int ActType,
          bool UseLdcs = false>
__global__ __launch_bounds__(256) void FusedDwBnS2P1SinglePassBackwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const T *__restrict__ dy_ptr, int32_t N, int32_t C, bool training,
    T *__restrict__ dx_ptr, TWeight *__restrict__ dw_dw_ptr,
    TWeight *__restrict__ dw_bn_ptr, TWeight *__restrict__ db_bn_ptr) {
  static_assert(SIDE_IN == 8 || SIDE_IN == 16, "Supported SIDE_IN: 8, 16");
  using L = S2P1Layout<SIDE_IN, T>;
  __shared__ union {
    T sx[L::kImgsPerIter][L::kPadH][L::kPadW];
    float sdz[L::kImgsPerIter][L::kSideOut + 1][L::kSideOut + 1];
  } sm;
  __shared__ float sw[9];
  __shared__ float s_bcast[2];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    sw[tid] =
        common::cuda::Cast<float>(dw_w_ptr[static_cast<int64_t>(c) * 9 + tid]);
  }
  const int32_t out_im = tid / L::kSegsPerImg;
  const int32_t out_rem = tid & (L::kSegsPerImg - 1);
  const int32_t oh = out_rem / L::kSegsPerRow;
  const int32_t seg = out_rem & (L::kSegsPerRow - 1);
  const int32_t ow0 = seg * 4;

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;
  const float inv_M =
      1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHWOut);

  // Pass A: stats reduction
  ZeroS2P1Halo<SIDE_IN, T>(sm.sx, tid);
  __syncthreads();
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    LoadS2P1TileToSmem<SIDE_IN, T, false>(x_ptr, sm.sx, n0, N, c, C, tid);
    __syncthreads();
    const int32_t n = n0 + out_im;
    if (n < N) {
      float zf[4], dyf[4];
      LoadVec4Float<T, false>(
          dy_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWOut +
              oh * L::kSideOut + ow0,
          dyf);
      Conv3x3S2Row4FromSmem(
          &sm.sx[out_im][oh * 2][ow0 * 2], &sm.sx[out_im][oh * 2 + 1][ow0 * 2],
          &sm.sx[out_im][oh * 2 + 2][ow0 * 2], sw[0], sw[1], sw[2], sw[3],
          sw[4], sw[5], sw[6], sw[7], sw[8], zf);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float dm = MaskDwBnActDy<T, ActType>(zf[j], scale, shift, dyf[j]);
        s_dy += dm;
        s_dy_x = fmaf(dm, zf[j] - mean, s_dy_x);
      }
    }
    __syncthreads();
  }

  BlockReduceSum2FP32<256>(s_dy, s_dy_x);
  if (tid == 0) {
    const float sum_dy_xhat = s_dy_x * invstd;
    if (dw_bn_ptr != nullptr) {
      dw_bn_ptr[c] = common::cuda::Cast<TWeight>(sum_dy_xhat);
    }
    if (db_bn_ptr != nullptr) {
      db_bn_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float mean_dy = s_dy * inv_M;
    const float k_x = sum_dy_xhat * inv_M * invstd;
    s_bcast[0] = training ? (-scale * k_x) : 0.0f;
    s_bcast[1] = training ? (scale * (mean * k_x - mean_dy)) : 0.0f;
  }
  __syncthreads();
  const float a_z = s_bcast[0];
  const float b_c = s_bcast[1];

  // Pass B: fused dw_dw + dx
  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    if (dx_ptr != nullptr && n0 > 0) {
      ZeroS2P1Halo<SIDE_IN, T>(sm.sx, tid);
    }
    LoadS2P1TileToSmem<SIDE_IN, T, UseLdcs>(x_ptr, sm.sx, n0, N, c, C, tid);
    __syncthreads();
    const int32_t n = n0 + out_im;
    const bool active = (n < N);
    float dz[4];
    if (active) {
      float zf[4], dyf[4];
      LoadVec4Float<T, UseLdcs>(
          dy_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWOut +
              oh * L::kSideOut + ow0,
          dyf);
      Conv3x3S2Row4FromSmem(
          &sm.sx[out_im][oh * 2][ow0 * 2], &sm.sx[out_im][oh * 2 + 1][ow0 * 2],
          &sm.sx[out_im][oh * 2 + 2][ow0 * 2], sw[0], sw[1], sw[2], sw[3],
          sw[4], sw[5], sw[6], sw[7], sw[8], zf);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float dm = MaskDwBnActDy<T, ActType>(zf[j], scale, shift, dyf[j]);
        dz[j] = fmaf(scale, dm, fmaf(a_z, zf[j], b_c));
      }
      if (dw_dw_ptr != nullptr) {
        AccumDwS2Row4FromSmem(&sm.sx[out_im][oh * 2][ow0 * 2],
                              &sm.sx[out_im][oh * 2 + 1][ow0 * 2],
                              &sm.sx[out_im][oh * 2 + 2][ow0 * 2], dz, dw_acc);
      }
    }
    __syncthreads();
    if (dx_ptr != nullptr) {
      if (active) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sm.sdz[out_im][oh][ow0 + j] = dz[j];
        }
        if (seg == L::kSegsPerRow - 1) {
          sm.sdz[out_im][oh][L::kSideOut] = 0.0f;
        }
        if (oh == L::kSideOut - 1) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            sm.sdz[out_im][L::kSideOut][ow0 + j] = 0.0f;
          }
          if (seg == L::kSegsPerRow - 1) {
            sm.sdz[out_im][L::kSideOut][L::kSideOut] = 0.0f;
          }
        }
      }
      __syncthreads();
      if (active) {
        StoreS2P1DxFromSdz<SIDE_IN, T>(sm.sdz, out_im, n, c, C, oh, ow0, sw[0],
                                       sw[1], sw[2], sw[3], sw[4], sw[5], sw[6],
                                       sw[7], sw[8], dx_ptr);
      }
      if (n0 + L::kImgsPerIter < N) {
        __syncthreads();
      }
    }
  }

  if (dw_dw_ptr != nullptr) {
    const float sum = BlockReduce9Elem<256>(dw_acc);
    if (tid < 9) {
      dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TWeight>(sum);
    }
  }
}

// Split-N Backward Pass 1 for s=2, SIDE_IN in {16, 32}
template <int SIDE_IN, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedDwBnS2P1SplitBwdStatsKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const T *__restrict__ dy_ptr, int32_t N, int32_t C, int32_t blocks_per_c,
    float *__restrict__ partial_buf, int32_t *__restrict__ done_cnt,
    TWeight *__restrict__ dw_bn_ptr, TWeight *__restrict__ db_bn_ptr,
    float *__restrict__ mean_dy_ptr, float *__restrict__ mean_dy_xhat_ptr) {
  static_assert(SIDE_IN == 16 || SIDE_IN == 32, "Supported SIDE_IN: 16, 32");
  using L = S2P1Layout<SIDE_IN, T>;
  __shared__ T sx[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ int32_t s_is_last;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t out_im = tid / L::kSegsPerImg;
  const int32_t out_rem = tid & (L::kSegsPerImg - 1);
  const int32_t oh = out_rem / L::kSegsPerRow;
  const int32_t ow0 = (out_rem & (L::kSegsPerRow - 1)) * 4;

  ZeroS2P1Halo<SIDE_IN, T>(sx, tid);
  __syncthreads();

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    LoadS2P1TileToSmem<SIDE_IN, T>(x_ptr, sx, n0, n_end, c, C, tid);
    __syncthreads();
    const int32_t n = n0 + out_im;
    if (n < n_end) {
      float zf[4], dyf[4];
      LoadVec4Float<T>(dy_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWOut +
                           oh * L::kSideOut + ow0,
                       dyf);
      Conv3x3S2Row4FromSmem(&sx[out_im][oh * 2][ow0 * 2],
                            &sx[out_im][oh * 2 + 1][ow0 * 2],
                            &sx[out_im][oh * 2 + 2][ow0 * 2], w0, w1, w2, w3,
                            w4, w5, w6, w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float dm = MaskDwBnActDy<T, ActType>(zf[j], scale, shift, dyf[j]);
        s_dy += dm;
        s_dy_x = fmaf(dm, zf[j] - mean, s_dy_x);
      }
    }
    if (n0 + L::kImgsPerIter < n_end) {
      __syncthreads();
    }
  }

  BlockReduceSum2FP32<256>(s_dy, s_dy_x);
  if (tid == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    __stcg(partial_buf + out_idx, s_dy);
    __stcg(partial_buf + stride + out_idx, s_dy_x * invstd);
    __threadfence();
    const int32_t prev = atomicAdd(done_cnt + c, 1);
    if (prev == blocks_per_c - 1) {
      atomicExch(done_cnt + c, 0);
      s_is_last = 1;
    } else {
      s_is_last = 0;
    }
  }
  __syncthreads();

  if (s_is_last != 0 && tid < 32) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    float f_dy = 0.0f;
    float f_dy_xhat = 0.0f;
    if (tid < blocks_per_c) {
      const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + tid;
      f_dy = __ldcg(partial_buf + idx);
      f_dy_xhat = __ldcg(partial_buf + stride + idx);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      f_dy += __shfl_down_sync(0xffffffffU, f_dy, offset);
      f_dy_xhat += __shfl_down_sync(0xffffffffU, f_dy_xhat, offset);
    }
    if (tid == 0) {
      if (dw_bn_ptr != nullptr) {
        dw_bn_ptr[c] = common::cuda::Cast<TWeight>(f_dy_xhat);
      }
      if (db_bn_ptr != nullptr) {
        db_bn_ptr[c] = common::cuda::Cast<TWeight>(f_dy);
      }
      const float inv_M =
          1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHWOut);
      mean_dy_ptr[c] = f_dy * inv_M;
      mean_dy_xhat_ptr[c] = f_dy_xhat * inv_M;
    }
  }
}

// Split-N Backward Pass 2 for s=2, SIDE_IN in {16, 32}
template <int SIDE_IN, typename T, typename TWeight, int ActType,
          bool UseLdcs = false>
__global__ __launch_bounds__(256) void FusedDwBnS2P1SplitBwdInWeightKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn_w_ptr, const TWeight *__restrict__ bn_b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ mean_dy_ptr,
    const float *__restrict__ mean_dy_xhat_ptr, const T *__restrict__ dy_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c, bool training,
    T *__restrict__ dx_ptr, TWeight *__restrict__ dw_dw_ptr,
    float *__restrict__ partial_dw, int32_t *__restrict__ done_cnt) {
  static_assert(SIDE_IN == 16 || SIDE_IN == 32, "Supported SIDE_IN: 16, 32");
  using L = S2P1Layout<SIDE_IN, T>;
  __shared__ union {
    T sx[L::kImgsPerIter][L::kPadH][L::kPadW];
    float sdz[L::kImgsPerIter][L::kSideOut + 1][L::kSideOut + 1];
  } sm;
  __shared__ int32_t s_is_last;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t out_im = tid / L::kSegsPerImg;
  const int32_t out_rem = tid & (L::kSegsPerImg - 1);
  const int32_t oh = out_rem / L::kSegsPerRow;
  const int32_t seg = out_rem & (L::kSegsPerRow - 1);
  const int32_t ow0 = seg * 4;

  const TWeight *w_c = dw_w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;
  const float mean_dy = mean_dy_ptr[c];
  const float k_x = mean_dy_xhat_ptr[c] * invstd;
  const float a_z = training ? (-scale * k_x) : 0.0f;
  const float b_c = training ? (scale * (mean * k_x - mean_dy)) : 0.0f;

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    if (dx_ptr != nullptr || n0 == n_start) {
      ZeroS2P1Halo<SIDE_IN, T>(sm.sx, tid);
    }
    LoadS2P1TileToSmem<SIDE_IN, T, UseLdcs>(x_ptr, sm.sx, n0, n_end, c, C, tid);
    __syncthreads();
    const int32_t n = n0 + out_im;
    const bool active = (n < n_end);
    float dz[4];
    if (active) {
      float zf[4], dyf[4];
      LoadVec4Float<T, UseLdcs>(
          dy_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWOut +
              oh * L::kSideOut + ow0,
          dyf);
      Conv3x3S2Row4FromSmem(&sm.sx[out_im][oh * 2][ow0 * 2],
                            &sm.sx[out_im][oh * 2 + 1][ow0 * 2],
                            &sm.sx[out_im][oh * 2 + 2][ow0 * 2], w0, w1, w2, w3,
                            w4, w5, w6, w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float dm = MaskDwBnActDy<T, ActType>(zf[j], scale, shift, dyf[j]);
        dz[j] = fmaf(scale, dm, fmaf(a_z, zf[j], b_c));
      }
      if (dw_dw_ptr != nullptr) {
        AccumDwS2Row4FromSmem(&sm.sx[out_im][oh * 2][ow0 * 2],
                              &sm.sx[out_im][oh * 2 + 1][ow0 * 2],
                              &sm.sx[out_im][oh * 2 + 2][ow0 * 2], dz, dw_acc);
      }
    }
    __syncthreads();
    if (dx_ptr != nullptr) {
      if (active) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sm.sdz[out_im][oh][ow0 + j] = dz[j];
        }
        if (seg == L::kSegsPerRow - 1) {
          sm.sdz[out_im][oh][L::kSideOut] = 0.0f;
        }
        if (oh == L::kSideOut - 1) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            sm.sdz[out_im][L::kSideOut][ow0 + j] = 0.0f;
          }
          if (seg == L::kSegsPerRow - 1) {
            sm.sdz[out_im][L::kSideOut][L::kSideOut] = 0.0f;
          }
        }
      }
      __syncthreads();
      if (active) {
        StoreS2P1DxFromSdz<SIDE_IN, T>(sm.sdz, out_im, n, c, C, oh, ow0, w0, w1,
                                       w2, w3, w4, w5, w6, w7, w8, dx_ptr);
      }
      if (n0 + L::kImgsPerIter < n_end) {
        __syncthreads();
      }
    }
  }

  if (dw_dw_ptr != nullptr) {
    const float sum = BlockReduce9Elem<256>(dw_acc);
    if (blocks_per_c == 1) {
      if (tid < 9) {
        dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
            common::cuda::Cast<TWeight>(sum);
      }
      return;
    }
    if (tid < 9) {
      __stcg(
          partial_dw + (static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid,
          sum);
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const int32_t prev = atomicAdd(done_cnt + c, 1);
      if (prev == blocks_per_c - 1) {
        atomicExch(done_cnt + c, 0);
        s_is_last = 1;
      } else {
        s_is_last = 0;
      }
    }
    __syncthreads();
    if (s_is_last != 0 && tid < 9) {
      float total = 0.0f;
      const int64_t base = static_cast<int64_t>(c) * blocks_per_c * 9 + tid;
      for (int32_t b = 0; b < blocks_per_c; ++b) {
        total += __ldcg(partial_dw + base + static_cast<int64_t>(b) * 9);
      }
      dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TWeight>(total);
    }
  }
}

inline bool CanUseFastFusedDwBn(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &dw_weight,
                                const std::shared_ptr<Tensor> &bn_weight,
                                const std::shared_ptr<Tensor> &bn_bias,
                                int64_t stride) {
  const auto &dims = input->Dims();
  if (dims.size() != 4 || dims[2] != dims[3]) {
    return false;
  }
  const int64_t side = dims[2];
  const bool fast_shape =
      (stride == 1 && (side == 4 || side == 8 || side == 16 || side == 32)) ||
      (stride == 2 && (side == 8 || side == 16 || side == 32));
  if (!fast_shape) {
    return false;
  }
  const auto in_dt = input->Dtype();
  if (in_dt != DataType::kFLOAT32 && in_dt != DataType::kBFLOAT16) {
    return false;
  }
  const auto w_dt = dw_weight->Dtype();
  if (w_dt != DataType::kFLOAT32 && w_dt != DataType::kBFLOAT16) {
    return false;
  }
  if (bn_weight && bn_weight->Dtype() != w_dt) {
    return false;
  }
  if (bn_bias && bn_bias->Dtype() != w_dt) {
    return false;
  }
  return Is16ByteAligned(input->DataPtr());
}

template <typename T, typename TWeight>
void LaunchFusedDwBnForwardTyped(const Device &device, cudaStream_t stream,
                                 const T *x_ptr, const TWeight *dw_w_ptr,
                                 const TWeight *bn_w_ptr,
                                 const TWeight *bn_b_ptr, float *rm_ptr,
                                 float *rv_ptr, int64_t *nbt_ptr, float *sm_ptr,
                                 float *si_ptr, T *y_ptr, int64_t N, int64_t C,
                                 int64_t side_in, int64_t stride, bool training,
                                 float momentum, float eps, int32_t act_type) {
  const int64_t side_out = (stride == 1) ? side_in : (side_in / 2);
  const int64_t M = N * side_out * side_out;
  const double inv_M = (M > 0) ? (1.0 / static_cast<double>(M)) : 0.0;
  const double inv_M_unbiased =
      (M > 1) ? (1.0 / static_cast<double>(M - 1)) : 0.0;

  DispatchActType(act_type, [&]<int ActType>() {
    if (stride == 1) {
      if (side_in == 4) {
        if (N <= 128) {
          FusedDwBnS1P1Reg4x4ForwardKernel<128, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 128, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, static_cast<int32_t>(N),
                  static_cast<int32_t>(C), training, inv_M, inv_M_unbiased,
                  sm_ptr, si_ptr, rm_ptr, rv_ptr, nbt_ptr, y_ptr, momentum,
                  eps);
        } else {
          FusedDwBnS1P1Reg4x4ForwardKernel<256, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, static_cast<int32_t>(N),
                  static_cast<int32_t>(C), training, inv_M, inv_M_unbiased,
                  sm_ptr, si_ptr, rm_ptr, rv_ptr, nbt_ptr, y_ptr, momentum,
                  eps);
        }
        return;
      }
      if (!training) {
        if (side_in == 8) {
          const dim3 grid(static_cast<unsigned int>(C),
                          static_cast<unsigned int>(CEIL_DIV(N, 32)));
          FusedDwBnS1P1ApplyKernel<8, T, TWeight, ActType, true>
              <<<grid, 256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr,
                                         rm_ptr, rv_ptr, sm_ptr, si_ptr, y_ptr,
                                         static_cast<int32_t>(N),
                                         static_cast<int32_t>(C), eps);
        } else if (side_in == 16) {
          const dim3 grid(static_cast<unsigned int>(C),
                          static_cast<unsigned int>(CEIL_DIV(N, 8)));
          FusedDwBnS1P1ApplyKernel<16, T, TWeight, ActType, true>
              <<<grid, 256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr,
                                         rm_ptr, rv_ptr, sm_ptr, si_ptr, y_ptr,
                                         static_cast<int32_t>(N),
                                         static_cast<int32_t>(C), eps);
        } else {
          const dim3 grid(static_cast<unsigned int>(C),
                          static_cast<unsigned int>(CEIL_DIV(N, 2)));
          FusedDwBnS1P1ApplyKernel<32, T, TWeight, ActType, true>
              <<<grid, 256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr,
                                         rm_ptr, rv_ptr, sm_ptr, si_ptr, y_ptr,
                                         static_cast<int32_t>(N),
                                         static_cast<int32_t>(C), eps);
        }
        return;
      }

      if (side_in == 8) {
        if (N <= 128) {
          FusedDwBnS1P1Reg8x8ForwardKernel<T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, static_cast<int32_t>(N),
                  static_cast<int32_t>(C), inv_M, inv_M_unbiased, sm_ptr,
                  si_ptr, rm_ptr, rv_ptr, nbt_ptr, y_ptr, momentum, eps);
        } else {
          FusedDwBnS1P1SinglePassForwardKernel<8, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, static_cast<int32_t>(N),
                  static_cast<int32_t>(C), inv_M, inv_M_unbiased, sm_ptr,
                  si_ptr, rm_ptr, rv_ptr, nbt_ptr, y_ptr, momentum, eps);
        }
        return;
      }
      if (side_in == 16) {
        const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 8);
        if (blocks_per_c == 1) {
          FusedDwBnS1P1SinglePassForwardKernel<16, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, static_cast<int32_t>(N),
                  static_cast<int32_t>(C), inv_M, inv_M_unbiased, sm_ptr,
                  si_ptr, rm_ptr, rv_ptr, nbt_ptr, y_ptr, momentum, eps);
          return;
        }
        float *partial = static_cast<float *>(GetFusedDwBnScratch(
            device, 0, static_cast<size_t>(2 * C * blocks_per_c) * 4));
        int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
        FusedDwBnS1P1SplitStatsKernel<16, T, TWeight>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(blocks_per_c)),
               256, 0, stream>>>(
                x_ptr, dw_w_ptr, static_cast<int32_t>(N),
                static_cast<int32_t>(C), static_cast<int32_t>(blocks_per_c),
                partial, done_cnt, inv_M, inv_M_unbiased, sm_ptr, si_ptr,
                rm_ptr, rv_ptr, nbt_ptr, momentum, eps);
        DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
          if (UseDwBnSplitApplyForType<T>()) {
            FusedDwBnS1P1SplitApplyKernel<16, T, TWeight, ActType, UseLdcs>
                <<<dim3(static_cast<unsigned int>(C),
                        static_cast<unsigned int>(blocks_per_c)),
                   256, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, y_ptr,
                    static_cast<int32_t>(N), static_cast<int32_t>(C),
                    static_cast<int32_t>(blocks_per_c));
          } else {
            FusedDwBnS1P1ApplyKernel<16, T, TWeight, ActType, false, UseLdcs>
                <<<dim3(static_cast<unsigned int>(C),
                        static_cast<unsigned int>(CEIL_DIV(N, 8))),
                   256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr,
                                     sm_ptr, si_ptr, nullptr, nullptr, y_ptr,
                                     static_cast<int32_t>(N),
                                     static_cast<int32_t>(C), eps);
          }
        });
        return;
      }
      // side_in == 32
      const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 2);
      float *partial = static_cast<float *>(GetFusedDwBnScratch(
          device, 0, static_cast<size_t>(2 * C * blocks_per_c) * 4));
      int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
      FusedDwBnS1P1SplitStatsKernel<32, T, TWeight>
          <<<dim3(static_cast<unsigned int>(C),
                  static_cast<unsigned int>(blocks_per_c)),
             256, 0, stream>>>(x_ptr, dw_w_ptr, static_cast<int32_t>(N),
                               static_cast<int32_t>(C),
                               static_cast<int32_t>(blocks_per_c), partial,
                               done_cnt, inv_M, inv_M_unbiased, sm_ptr, si_ptr,
                               rm_ptr, rv_ptr, nbt_ptr, momentum, eps);
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        if (UseDwBnSplitApplyForType<T>()) {
          FusedDwBnS1P1SplitApplyKernel<32, T, TWeight, ActType, UseLdcs>
              <<<dim3(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(blocks_per_c)),
                 256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr,
                                   si_ptr, y_ptr, static_cast<int32_t>(N),
                                   static_cast<int32_t>(C),
                                   static_cast<int32_t>(blocks_per_c));
        } else {
          FusedDwBnS1P1ApplyKernel<32, T, TWeight, ActType, false, UseLdcs>
              <<<dim3(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(CEIL_DIV(N, 2))),
                 256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr,
                                   si_ptr, nullptr, nullptr, y_ptr,
                                   static_cast<int32_t>(N),
                                   static_cast<int32_t>(C), eps);
        }
      });
      return;
    }

    // stride == 2
    if (!training) {
      if (side_in == 8) {
        FusedDwBnS2P1ApplyKernel<8, T, TWeight, ActType, true>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(N, 64))),
               256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, rm_ptr,
                                 rv_ptr, sm_ptr, si_ptr, y_ptr,
                                 static_cast<int32_t>(N),
                                 static_cast<int32_t>(C), eps);
      } else if (side_in == 16) {
        FusedDwBnS2P1ApplyKernel<16, T, TWeight, ActType, true>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(N, 16))),
               256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, rm_ptr,
                                 rv_ptr, sm_ptr, si_ptr, y_ptr,
                                 static_cast<int32_t>(N),
                                 static_cast<int32_t>(C), eps);
      } else {
        FusedDwBnS2P1ApplyKernel<32, T, TWeight, ActType, true>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(N, 4))),
               256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, rm_ptr,
                                 rv_ptr, sm_ptr, si_ptr, y_ptr,
                                 static_cast<int32_t>(N),
                                 static_cast<int32_t>(C), eps);
      }
      return;
    }

    if (side_in == 8) {
      if (N <= 128) {
        FusedDwBnS2P1Reg8x8ForwardKernel<T, TWeight, ActType>
            <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, static_cast<int32_t>(N),
                static_cast<int32_t>(C), inv_M, inv_M_unbiased, sm_ptr, si_ptr,
                rm_ptr, rv_ptr, nbt_ptr, y_ptr, momentum, eps);
      } else {
        FusedDwBnS2P1SinglePassForwardKernel<8, T, TWeight, ActType>
            <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, static_cast<int32_t>(N),
                static_cast<int32_t>(C), inv_M, inv_M_unbiased, sm_ptr, si_ptr,
                rm_ptr, rv_ptr, nbt_ptr, y_ptr, momentum, eps);
      }
      return;
    }
    if (side_in == 16) {
      const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 16);
      if (blocks_per_c == 1) {
        FusedDwBnS2P1SinglePassForwardKernel<16, T, TWeight, ActType>
            <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, static_cast<int32_t>(N),
                static_cast<int32_t>(C), inv_M, inv_M_unbiased, sm_ptr, si_ptr,
                rm_ptr, rv_ptr, nbt_ptr, y_ptr, momentum, eps);
        return;
      }
      float *partial = static_cast<float *>(GetFusedDwBnScratch(
          device, 0, static_cast<size_t>(2 * C * blocks_per_c) * 4));
      int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
      FusedDwBnS2P1SplitStatsKernel<16, T, TWeight>
          <<<dim3(static_cast<unsigned int>(C),
                  static_cast<unsigned int>(blocks_per_c)),
             256, 0, stream>>>(x_ptr, dw_w_ptr, static_cast<int32_t>(N),
                               static_cast<int32_t>(C),
                               static_cast<int32_t>(blocks_per_c), partial,
                               done_cnt, inv_M, inv_M_unbiased, sm_ptr, si_ptr,
                               rm_ptr, rv_ptr, nbt_ptr, momentum, eps);
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        FusedDwBnS2P1ApplyKernel<16, T, TWeight, ActType, false, UseLdcs>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(N, 16))),
               256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr,
                                 si_ptr, nullptr, nullptr, y_ptr,
                                 static_cast<int32_t>(N),
                                 static_cast<int32_t>(C), eps);
      });
      return;
    }
    // side_in == 32
    const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 4);
    float *partial = static_cast<float *>(GetFusedDwBnScratch(
        device, 0, static_cast<size_t>(2 * C * blocks_per_c) * 4));
    int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
    FusedDwBnS2P1SplitStatsKernel<32, T, TWeight>
        <<<dim3(static_cast<unsigned int>(C),
                static_cast<unsigned int>(blocks_per_c)),
           256, 0, stream>>>(x_ptr, dw_w_ptr, static_cast<int32_t>(N),
                             static_cast<int32_t>(C),
                             static_cast<int32_t>(blocks_per_c), partial,
                             done_cnt, inv_M, inv_M_unbiased, sm_ptr, si_ptr,
                             rm_ptr, rv_ptr, nbt_ptr, momentum, eps);
    DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
      FusedDwBnS2P1ApplyKernel<32, T, TWeight, ActType, false, UseLdcs>
          <<<dim3(static_cast<unsigned int>(C),
                  static_cast<unsigned int>(CEIL_DIV(N, 4))),
             256, 0, stream>>>(x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr,
                               si_ptr, nullptr, nullptr, y_ptr,
                               static_cast<int32_t>(N), static_cast<int32_t>(C),
                               eps);
    });
  });
}

template <typename T, typename TWeight>
void LaunchFusedDwBnBackwardTyped(
    const Device &device, cudaStream_t stream, const T *x_ptr,
    const TWeight *dw_w_ptr, const TWeight *bn_w_ptr, const TWeight *bn_b_ptr,
    const float *sm_ptr, const float *si_ptr, const T *dy_ptr, T *dx_ptr,
    TWeight *dw_dw_ptr, TWeight *dw_bn_ptr, TWeight *db_bn_ptr, int64_t N,
    int64_t C, int64_t side_in, int64_t stride, bool training,
    int32_t act_type) {
  DispatchActType(act_type, [&]<int ActType>() {
    if (stride == 1) {
      if (side_in == 4) {
        if (N <= 128) {
          FusedDwBnS1P1Reg4x4BackwardKernel<128, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 128, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  dx_ptr, dw_dw_ptr, dw_bn_ptr, db_bn_ptr);
        } else {
          FusedDwBnS1P1Reg4x4BackwardKernel<256, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  dx_ptr, dw_dw_ptr, dw_bn_ptr, db_bn_ptr);
        }
        return;
      }
      if (side_in == 8) {
        DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
          if constexpr (std::is_same_v<T, float>) {
            if (N <= 128 && UseDwBnReg8x8BwdForType<T>()) {
              FusedDwBnS1P1Reg8x8BackwardKernel<T, TWeight, ActType, UseLdcs>
                  <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                      x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr,
                      dy_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
                      training, dx_ptr, dw_dw_ptr, dw_bn_ptr, db_bn_ptr);
              return;
            }
          }
          FusedDwBnS1P1SinglePassBackwardKernel<8, T, TWeight, ActType, UseLdcs>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  dx_ptr, dw_dw_ptr, dw_bn_ptr, db_bn_ptr);
        });
        return;
      }
      if (side_in == 16) {
        const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 8);
        if (blocks_per_c == 1) {
          DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
            FusedDwBnS1P1SinglePassBackwardKernel<16, T, TWeight, ActType,
                                                  UseLdcs>
                <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
                    static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                    dx_ptr, dw_dw_ptr, dw_bn_ptr, db_bn_ptr);
          });
          return;
        }
        float *partial = static_cast<float *>(GetFusedDwBnScratch(
            device, 0, static_cast<size_t>(9 * C * blocks_per_c) * 4));
        float *means = static_cast<float *>(
            GetFusedDwBnScratch(device, 1, static_cast<size_t>(2 * C) * 4));
        int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
        const dim3 grid(static_cast<unsigned int>(C),
                        static_cast<unsigned int>(blocks_per_c));
        FusedDwBnS1P1SplitBwdStatsKernel<16, T, TWeight, ActType>
            <<<grid, 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
                static_cast<int32_t>(N), static_cast<int32_t>(C),
                static_cast<int32_t>(blocks_per_c), partial, done_cnt,
                dw_bn_ptr, db_bn_ptr, means, means + C);
        DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
          FusedDwBnS1P1SplitBwdInWeightKernel<16, T, TWeight, ActType, UseLdcs>
              <<<grid, 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, means,
                  means + C, dy_ptr, static_cast<int32_t>(N),
                  static_cast<int32_t>(C), static_cast<int32_t>(blocks_per_c),
                  training, dx_ptr, dw_dw_ptr, partial, done_cnt);
        });
        return;
      }
      // side_in == 32
      const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 2);
      float *partial = static_cast<float *>(GetFusedDwBnScratch(
          device, 0, static_cast<size_t>(9 * C * blocks_per_c) * 4));
      float *means = static_cast<float *>(
          GetFusedDwBnScratch(device, 1, static_cast<size_t>(2 * C) * 4));
      int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
      const dim3 grid(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(blocks_per_c));
      FusedDwBnS1P1SplitBwdStatsKernel<32, T, TWeight, ActType>
          <<<grid, 256, 0, stream>>>(
              x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
              static_cast<int32_t>(N), static_cast<int32_t>(C),
              static_cast<int32_t>(blocks_per_c), partial, done_cnt, dw_bn_ptr,
              db_bn_ptr, means, means + C);
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        FusedDwBnS1P1SplitBwdInWeightKernel<32, T, TWeight, ActType, UseLdcs>
            <<<grid, 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, means,
                means + C, dy_ptr, static_cast<int32_t>(N),
                static_cast<int32_t>(C), static_cast<int32_t>(blocks_per_c),
                training, dx_ptr, dw_dw_ptr, partial, done_cnt);
      });
      return;
    }

    // stride == 2
    if (side_in == 8) {
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        FusedDwBnS2P1SinglePassBackwardKernel<8, T, TWeight, ActType, UseLdcs>
            <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
                static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                dx_ptr, dw_dw_ptr, dw_bn_ptr, db_bn_ptr);
      });
      return;
    }
    if (side_in == 16) {
      const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 16);
      if (blocks_per_c == 1) {
        DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
          FusedDwBnS2P1SinglePassBackwardKernel<16, T, TWeight, ActType,
                                                UseLdcs>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  dx_ptr, dw_dw_ptr, dw_bn_ptr, db_bn_ptr);
        });
        return;
      }
      float *partial = static_cast<float *>(GetFusedDwBnScratch(
          device, 0, static_cast<size_t>(9 * C * blocks_per_c) * 4));
      float *means = static_cast<float *>(
          GetFusedDwBnScratch(device, 1, static_cast<size_t>(2 * C) * 4));
      int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
      const dim3 grid(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(blocks_per_c));
      FusedDwBnS2P1SplitBwdStatsKernel<16, T, TWeight, ActType>
          <<<grid, 256, 0, stream>>>(
              x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
              static_cast<int32_t>(N), static_cast<int32_t>(C),
              static_cast<int32_t>(blocks_per_c), partial, done_cnt, dw_bn_ptr,
              db_bn_ptr, means, means + C);
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        FusedDwBnS2P1SplitBwdInWeightKernel<16, T, TWeight, ActType, UseLdcs>
            <<<grid, 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, means,
                means + C, dy_ptr, static_cast<int32_t>(N),
                static_cast<int32_t>(C), static_cast<int32_t>(blocks_per_c),
                training, dx_ptr, dw_dw_ptr, partial, done_cnt);
      });
      return;
    }
    // side_in == 32
    const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 4);
    float *partial = static_cast<float *>(GetFusedDwBnScratch(
        device, 0, static_cast<size_t>(9 * C * blocks_per_c) * 4));
    float *means = static_cast<float *>(
        GetFusedDwBnScratch(device, 1, static_cast<size_t>(2 * C) * 4));
    int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
    const dim3 grid(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(blocks_per_c));
    FusedDwBnS2P1SplitBwdStatsKernel<32, T, TWeight, ActType>
        <<<grid, 256, 0, stream>>>(
            x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, dy_ptr,
            static_cast<int32_t>(N), static_cast<int32_t>(C),
            static_cast<int32_t>(blocks_per_c), partial, done_cnt, dw_bn_ptr,
            db_bn_ptr, means, means + C);
    DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
      FusedDwBnS2P1SplitBwdInWeightKernel<32, T, TWeight, ActType, UseLdcs>
          <<<grid, 256, 0, stream>>>(
              x_ptr, dw_w_ptr, bn_w_ptr, bn_b_ptr, sm_ptr, si_ptr, means,
              means + C, dy_ptr, static_cast<int32_t>(N),
              static_cast<int32_t>(C), static_cast<int32_t>(blocks_per_c),
              training, dx_ptr, dw_dw_ptr, partial, done_cnt);
    });
  });
}
}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
FusedDepthwiseConv3x3BNForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &dw_weight,
    const std::shared_ptr<Tensor> &bn_weight,
    const std::shared_ptr<Tensor> &bn_bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked, int64_t stride,
    bool training, float momentum, float eps, int32_t act_type) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  CHECK_EQ(dw_weight->Dims().size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  CHECK_EQ(dw_weight->Dims()[0], C);
  CHECK_EQ(dw_weight->Dims()[1], 1);
  CHECK_EQ(dw_weight->Dims()[2], 3);
  CHECK_EQ(dw_weight->Dims()[3], 3);

  if (!CanUseFastFusedDwBn(input, dw_weight, bn_weight, bn_bias, stride)) {
    const std::shared_ptr<Tensor> no_bias = nullptr;
    auto conv_out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "Conv2dForward"}, input, dw_weight, no_bias,
        stride, stride, static_cast<int64_t>(1), static_cast<int64_t>(1),
        static_cast<int64_t>(1), static_cast<int64_t>(1), C);
    return Dispatcher::Instance()
        .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                         std::shared_ptr<Tensor>>>(
            {Device::DeviceType::kCUDA, "BatchNorm2dForward"}, conv_out,
            bn_weight, bn_bias, running_mean, running_var, num_batches_tracked,
            training, momentum, eps, act_type);
  }

  const int64_t H_out = (stride == 1) ? H : (H / 2);
  const int64_t M = N * H_out * H_out;
  if (training) {
    CHECK_GT(M, 1) << "FusedDwConv3x3BN training requires N*H_out*W_out > 1";
  } else {
    CHECK_NOTNULL(running_mean);
    CHECK_NOTNULL(running_var);
  }

  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, H_out, H_out}, input->Dtype(), device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);
  if (output->NumElements() == 0) {
    return {output, save_mean, save_invstd};
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  float *rm_ptr =
      running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr;
  float *rv_ptr =
      running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr;
  int64_t *nbt_ptr =
      (training && num_batches_tracked)
          ? static_cast<int64_t *>(num_batches_tracked->DataPtr())
          : nullptr;
  float *sm_ptr = static_cast<float *>(save_mean->DataPtr());
  float *si_ptr = static_cast<float *>(save_invstd->DataPtr());

  core::cuda::DispatchCudaFunc<
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>,
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>>(
      {input->Dtype(), dw_weight->Dtype()},
      [=]<typename T, typename TWeight>() {
        LaunchFusedDwBnForwardTyped<T, TWeight>(
            device, cuda_stream, static_cast<const T *>(input->DataPtr()),
            static_cast<const TWeight *>(dw_weight->DataPtr()),
            bn_weight ? static_cast<const TWeight *>(bn_weight->DataPtr())
                      : nullptr,
            bn_bias ? static_cast<const TWeight *>(bn_bias->DataPtr())
                    : nullptr,
            rm_ptr, rv_ptr, nbt_ptr, sm_ptr, si_ptr,
            static_cast<T *>(output->DataPtr()), N, C, H, stride, training,
            momentum, eps, act_type);
      },
      "CUDA FusedDepthwiseConv3x3BNForward");

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedDepthwiseConv3x3BNBackward(const std::shared_ptr<Tensor> &input,
                                const std::shared_ptr<Tensor> &dw_weight,
                                const std::shared_ptr<Tensor> &bn_weight,
                                const std::shared_ptr<Tensor> &bn_bias,
                                const std::shared_ptr<Tensor> &save_mean,
                                const std::shared_ptr<Tensor> &save_invstd,
                                const std::shared_ptr<Tensor> &grad_output,
                                int64_t stride, bool training, float eps,
                                int32_t act_type, bool need_grad_input,
                                bool need_grad_dw_weight) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];

  if (!CanUseFastFusedDwBn(input, dw_weight, bn_weight, bn_bias, stride)) {
    const std::shared_ptr<Tensor> no_bias = nullptr;
    auto conv_out = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "Conv2dForward"}, input, dw_weight, no_bias,
        stride, stride, static_cast<int64_t>(1), static_cast<int64_t>(1),
        static_cast<int64_t>(1), static_cast<int64_t>(1), C);
    auto [grad_conv, grad_bn_w, grad_bn_b] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {Device::DeviceType::kCUDA, "BatchNorm2dBackward"}, conv_out,
                bn_weight, bn_bias, save_mean, save_invstd, grad_output,
                training, eps, act_type);
    std::shared_ptr<Tensor> grad_x = nullptr;
    std::shared_ptr<Tensor> grad_dw = nullptr;
    if (need_grad_input) {
      grad_x = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "Conv2dBackwardInput"}, dw_weight,
          grad_conv, input->Dims(), stride, stride, static_cast<int64_t>(1),
          static_cast<int64_t>(1), static_cast<int64_t>(1),
          static_cast<int64_t>(1), C);
    }
    if (need_grad_dw_weight) {
      grad_dw = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {Device::DeviceType::kCUDA, "Conv2dBackwardWeight"}, input, grad_conv,
          dw_weight->Dims(), stride, stride, static_cast<int64_t>(1),
          static_cast<int64_t>(1), static_cast<int64_t>(1),
          static_cast<int64_t>(1), C);
    }
    return {grad_x, grad_dw, grad_bn_w, grad_bn_b};
  }

  auto device = input->GetDevice();
  auto grad_out_casted =
      grad_output->Dtype() == input->Dtype()
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  std::shared_ptr<Tensor> grad_input =
      need_grad_input ? std::make_shared<Tensor>(dims, input->Dtype(), device)
                      : nullptr;
  std::shared_ptr<Tensor> grad_dw_weight =
      need_grad_dw_weight ? std::make_shared<Tensor>(dw_weight->Dims(),
                                                     dw_weight->Dtype(), device)
                          : nullptr;
  std::shared_ptr<Tensor> grad_bn_weight = nullptr;
  std::shared_ptr<Tensor> grad_bn_bias = nullptr;
  if (bn_weight) {
    grad_bn_weight =
        std::make_shared<Tensor>(bn_weight->Dims(), bn_weight->Dtype(), device);
    grad_bn_bias =
        std::make_shared<Tensor>(bn_weight->Dims(), bn_weight->Dtype(), device);
  }

  if (grad_out_casted->NumElements() == 0) {
    return {grad_input, grad_dw_weight, grad_bn_weight, grad_bn_bias};
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const float *sm_ptr = static_cast<const float *>(save_mean->DataPtr());
  const float *si_ptr = static_cast<const float *>(save_invstd->DataPtr());

  core::cuda::DispatchCudaFunc<
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>,
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>>(
      {input->Dtype(), dw_weight->Dtype()},
      [=]<typename T, typename TWeight>() {
        LaunchFusedDwBnBackwardTyped<T, TWeight>(
            device, cuda_stream, static_cast<const T *>(input->DataPtr()),
            static_cast<const TWeight *>(dw_weight->DataPtr()),
            bn_weight ? static_cast<const TWeight *>(bn_weight->DataPtr())
                      : nullptr,
            bn_bias ? static_cast<const TWeight *>(bn_bias->DataPtr())
                    : nullptr,
            sm_ptr, si_ptr, static_cast<const T *>(grad_out_casted->DataPtr()),
            grad_input ? static_cast<T *>(grad_input->DataPtr()) : nullptr,
            grad_dw_weight ? static_cast<TWeight *>(grad_dw_weight->DataPtr())
                           : nullptr,
            grad_bn_weight ? static_cast<TWeight *>(grad_bn_weight->DataPtr())
                           : nullptr,
            grad_bn_bias ? static_cast<TWeight *>(grad_bn_bias->DataPtr())
                         : nullptr,
            N, C, H, stride, training, act_type);
      },
      "CUDA FusedDepthwiseConv3x3BNBackward");

  return {grad_input, grad_dw_weight, grad_bn_weight, grad_bn_bias};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FUSED_DW_BN_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FUSED_DW_BN_KERNEL(FusedDepthwiseConv3x3BNForward)
REGISTER_CUDA_FUSED_DW_BN_KERNEL(FusedDepthwiseConv3x3BNBackward)

#undef REGISTER_CUDA_FUSED_DW_BN_KERNEL
