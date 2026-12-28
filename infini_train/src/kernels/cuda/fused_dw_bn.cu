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

template <typename KernelFn>
inline bool KernelIsBlackwellSm120(KernelFn fn) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(fn)) !=
      cudaSuccess) {
    return false;
  }
  return attr.binaryVersion >= 120 && attr.ptxVersion >= 120;
}

inline int GetV24DwXRegCacheMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V24_DW_XREG");
    return env != nullptr ? std::atoi(env) : 2;  // 2: sm_120-only (+83/+179)
  }();
  return mode;
}

inline int GetV26Reg4x4BwdMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V26_REG4X4_BWD");
    return env != nullptr ? std::atoi(env) : 1;  // V26-1 locked 4/4 (+88..+425)
  }();
  return mode;
}

inline int GetV26S2FwdLbMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V26_S2FWD_LB");
    return env != nullptr ? std::atoi(env)
                          : 1;  // V26-2 locked BF16 (+94 sm120)
  }();
  return mode;
}

inline int GetV26Reg8x8Fwd512Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V26_REG8X8_FWD512");
    return env != nullptr ? std::atoi(env)
                          : 3;  // V26-3 locked BF16 (+125/+353)
  }();
  return mode;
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
  constexpr size_t kNumSlots = 3;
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
__global__ __launch_bounds__(256, 3) void FusedDwBnS1P1SinglePassBackwardKernel(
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
__global__ __launch_bounds__(256, 3) void FusedDwBnS2P1SinglePassBackwardKernel(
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

// ============================================================================
// 4. V22-2: Fused BN1 + Act + Depthwise 3x3 + BN2 + Act (Zero y1 / Zero dy1!)
//    Eliminates intermediate y1 (6x expanded channels) & dy1 allocations and
//    global round-trips across all 16 expanded MobileNetV2 InvertedResidual
//    blocks while keeping StateDict() keys 100% identical.
// ============================================================================

template <typename T, int ActType, bool RoundY1ToT>
__device__ __forceinline__ float ComputeOriginShiftValWithBnAct(
    const T *__restrict__ x_ptr, int32_t c, int32_t SIDE_IN, float scale1,
    float shift1, float w4, float w5, float w7, float w8) {
  const T *x0 = x_ptr + static_cast<int64_t>(c) * SIDE_IN * SIDE_IN;
  auto eval_y1 = [&](T v) -> float {
    float y1 = ApplyDwBnActFwdFloat<ActType>(
        fmaf(common::cuda::Cast<float>(v), scale1, shift1));
    if constexpr (RoundY1ToT) {
      y1 = common::cuda::Cast<float>(common::cuda::Cast<T>(y1));
    }
    return y1;
  };
  float s = eval_y1(x0[0]) * w4;
  s = fmaf(eval_y1(x0[1]), w5, s);
  s = fmaf(eval_y1(x0[SIDE_IN]), w7, s);
  s = fmaf(eval_y1(x0[SIDE_IN + 1]), w8, s);
  return s;
}

// Split-N BN1 Stats-Only Kernel (SIDE_IN in {16, 32}): computes mean1/invstd1
// and updates running stats WITHOUT writing y1 to global memory.
template <int SIDE_IN, typename T>
__global__ __launch_bounds__(256) void FusedBn1StatsOnlyKernel(
    const T *__restrict__ x_ptr, int32_t N, int32_t C, int32_t blocks_per_c,
    float *__restrict__ partial_buf, int32_t *__restrict__ done_cnt,
    double inv_M, double inv_M_unbiased, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int64_t *__restrict__ num_batches_tracked,
    float momentum, float eps) {
  static_assert(SIDE_IN == 16 || SIDE_IN == 32, "Supported SIDE_IN: 16, 32");
  constexpr int kHW = SIDE_IN * SIDE_IN;
  constexpr int kVecsPerImg = kHW / 8;
  constexpr int kImgsPerIter = 256 / kVecsPerImg;
  __shared__ int32_t s_is_last;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid / kVecsPerImg;
  const int32_t elem0 = (tid & (kVecsPerImg - 1)) * 8;
  const float shift_val =
      common::cuda::Cast<float>(x_ptr[static_cast<int64_t>(c) * kHW]);

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float sum = 0.0f;
  float sq_sum = 0.0f;
  for (int32_t n0 = n_start; n0 < n_end; n0 += kImgsPerIter) {
    const int32_t n = n0 + im;
    if (n < n_end) {
      float xf[8];
      LoadVec8Float<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * kHW + elem0,
                       xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = xf[j] - shift_val;
        sum += d;
        sq_sum = fmaf(d, d, sq_sum);
      }
    }
  }

  BlockReduceSum2FP32<256>(sum, sq_sum);
  if (blocks_per_c == 1) {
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
    }
    return;
  }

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

// Split-N BN1 In-Place dx Finalize Kernel (SIDE_IN in {16, 32}):
// Converts staged dm1 in dx_ptr to final dx = scale1 * dm1 + a_x1 * x + b_c1.
template <int SIDE_IN, typename T, typename TWeight, bool UseLdcs>
__global__ __launch_bounds__(256, 4) void FusedBn1FinalizeDxInPlaceKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ bn1_w_ptr,
    const float *__restrict__ save_invstd1, const float *__restrict__ a_x1_ptr,
    const float *__restrict__ b_c1_ptr, T *__restrict__ dx_ptr, int32_t N,
    int32_t C, int32_t blocks_per_c) {
  static_assert(SIDE_IN == 16 || SIDE_IN == 32, "Supported SIDE_IN: 16, 32");
  constexpr int kHW = SIDE_IN * SIDE_IN;
  constexpr int kVecsPerImg = kHW / 8;
  constexpr int kImgsPerIter = 256 / kVecsPerImg;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid / kVecsPerImg;
  const int32_t elem0 = (tid & (kVecsPerImg - 1)) * 8;

  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float scale1 = gamma1 * save_invstd1[c];
  const float a_x1 = a_x1_ptr[c];
  const float b_c1 = b_c1_ptr[c];

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  for (int32_t n0 = n_start; n0 < n_end; n0 += kImgsPerIter) {
    const int32_t n = n0 + im;
    if (n < n_end) {
      const int64_t off = (static_cast<int64_t>(n) * C + c) * kHW + elem0;
      float dm1[8], xf[8], dx[8];
      LoadVec8Float<T, false>(dx_ptr + off, dm1);
      LoadVec8Float<T, UseLdcs>(x_ptr + off, xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        dx[j] = fmaf(scale1, dm1[j], fmaf(a_x1, xf[j], b_c1));
      }
      StoreVec8Float<T>(dx_ptr + off, dx);
    }
  }
}

// 4.1 s=1, p=1, SIDE=4: 1-Kernel Register-Resident Forward & Backward
template <int BLOCK_SIZE, typename T, typename TWeight, int ActType>
__global__
__launch_bounds__(BLOCK_SIZE) void FusedBnDwBnS1P1Reg4x4ForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, int32_t N, int32_t C, bool training,
    double inv_M, double inv_M_unbiased, float *__restrict__ save_mean1,
    float *__restrict__ save_invstd1, float *__restrict__ running_mean1,
    float *__restrict__ running_var1,
    int64_t *__restrict__ num_batches_tracked1, float *__restrict__ save_mean2,
    float *__restrict__ save_invstd2, float *__restrict__ running_mean2,
    float *__restrict__ running_var2,
    int64_t *__restrict__ num_batches_tracked2, T *__restrict__ y_ptr,
    float momentum1, float eps1, float momentum2, float eps2) {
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
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;

  auto conv4x4 = [&](const float(&in)[4][4], float(&out)[4][4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float acc = in[r][s] * w4;
        if (r > 0) {
          if (s > 0) acc = fmaf(in[r - 1][s - 1], w0, acc);
          acc = fmaf(in[r - 1][s], w1, acc);
          if (s < 3) acc = fmaf(in[r - 1][s + 1], w2, acc);
        }
        if (s > 0) acc = fmaf(in[r][s - 1], w3, acc);
        if (s < 3) acc = fmaf(in[r][s + 1], w5, acc);
        if (r < 3) {
          if (s > 0) acc = fmaf(in[r + 1][s - 1], w6, acc);
          acc = fmaf(in[r + 1][s], w7, acc);
          if (s < 3) acc = fmaf(in[r + 1][s + 1], w8, acc);
        }
        out[r][s] = acc;
      }
    }
  };

  if (N <= BLOCK_SIZE) {
    float x[4][4];
    float local_sum = 0.0f;
    const bool active = (tid < N);
    if (active) {
      Load4x4Img<T>(x_ptr + (static_cast<int64_t>(tid) * C + c) * 16, x);
      if (training) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            local_sum += x[r][s];
          }
        }
      }
    }

    float scale1 = 0.0f;
    float shift1 = 0.0f;
    if (training) {
      BlockReduceSum1FP32<BLOCK_SIZE>(local_sum);
      if (tid == 0) {
        s_bcast[0] = static_cast<float>(static_cast<double>(local_sum) * inv_M);
      }
      __syncthreads();
      const float mean1 = s_bcast[0];
      float local_sq = 0.0f;
      if (active) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float d = x[r][s] - mean1;
            local_sq = fmaf(d, d, local_sq);
          }
        }
      }
      BlockReduceSum1FP32<BLOCK_SIZE>(local_sq);
      if (tid == 0) {
        const double m2 = static_cast<double>(local_sq);
        const float var1 = static_cast<float>(m2 * inv_M);
        const float invstd1 = 1.0f / sqrtf(var1 + eps1);
        save_mean1[c] = mean1;
        save_invstd1[c] = invstd1;
        if (running_mean1 != nullptr && running_var1 != nullptr) {
          const float unbiased_var1 = static_cast<float>(m2 * inv_M_unbiased);
          running_mean1[c] =
              (1.0f - momentum1) * running_mean1[c] + momentum1 * mean1;
          running_var1[c] =
              (1.0f - momentum1) * running_var1[c] + momentum1 * unbiased_var1;
        }
        if (c == 0 && num_batches_tracked1 != nullptr) {
          *num_batches_tracked1 += 1;
        }
        const float sc = gamma1 * invstd1;
        s_bcast[0] = sc;
        s_bcast[1] = beta1 - mean1 * sc;
      }
      __syncthreads();
      scale1 = s_bcast[0];
      shift1 = s_bcast[1];
    } else {
      const float mean1 = running_mean1[c];
      const float invstd1 = 1.0f / sqrtf(running_var1[c] + eps1);
      if (tid == 0) {
        save_mean1[c] = mean1;
        save_invstd1[c] = invstd1;
      }
      scale1 = gamma1 * invstd1;
      shift1 = beta1 - mean1 * scale1;
    }

    float z[4][4];
    float local_sum2 = 0.0f;
    if (active) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          x[r][s] =
              ApplyDwBnActFwdFloat<ActType>(fmaf(x[r][s], scale1, shift1));
        }
      }
      conv4x4(x, z);
      if (training) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            local_sum2 += z[r][s];
          }
        }
      }
    }

    float scale2 = 0.0f;
    float shift2 = 0.0f;
    if (training) {
      BlockReduceSum1FP32<BLOCK_SIZE>(local_sum2);
      if (tid == 0) {
        s_bcast[0] =
            static_cast<float>(static_cast<double>(local_sum2) * inv_M);
      }
      __syncthreads();
      const float mean2 = s_bcast[0];
      float local_sq2 = 0.0f;
      if (active) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float d = z[r][s] - mean2;
            local_sq2 = fmaf(d, d, local_sq2);
          }
        }
      }
      BlockReduceSum1FP32<BLOCK_SIZE>(local_sq2);
      if (tid == 0) {
        const double m2 = static_cast<double>(local_sq2);
        const float var2 = static_cast<float>(m2 * inv_M);
        const float invstd2 = 1.0f / sqrtf(var2 + eps2);
        save_mean2[c] = mean2;
        save_invstd2[c] = invstd2;
        if (running_mean2 != nullptr && running_var2 != nullptr) {
          const float unbiased_var2 = static_cast<float>(m2 * inv_M_unbiased);
          running_mean2[c] =
              (1.0f - momentum2) * running_mean2[c] + momentum2 * mean2;
          running_var2[c] =
              (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var2;
        }
        if (c == 0 && num_batches_tracked2 != nullptr) {
          *num_batches_tracked2 += 1;
        }
        const float sc = gamma2 * invstd2;
        s_bcast[0] = sc;
        s_bcast[1] = beta2 - mean2 * sc;
      }
      __syncthreads();
      scale2 = s_bcast[0];
      shift2 = s_bcast[1];
    } else {
      const float mean2 = running_mean2[c];
      const float invstd2 = 1.0f / sqrtf(running_var2[c] + eps2);
      if (tid == 0) {
        save_mean2[c] = mean2;
        save_invstd2[c] = invstd2;
      }
      scale2 = gamma2 * invstd2;
      shift2 = beta2 - mean2 * scale2;
    }

    if (active) {
      float y[4][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          y[r][s] =
              ApplyDwBnActFwdFloat<ActType>(fmaf(z[r][s], scale2, shift2));
        }
      }
      Store4x4Img<T>(y_ptr + (static_cast<int64_t>(tid) * C + c) * 16, y);
    }
    return;
  }

  // Multi-iteration path for N > BLOCK_SIZE
  float scale1 = 0.0f;
  float shift1 = 0.0f;
  if (training) {
    const float shift_x =
        common::cuda::Cast<float>(x_ptr[static_cast<int64_t>(c) * 16]);
    float sum1 = 0.0f;
    float sq_sum1 = 0.0f;
    for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
      float x[4][4];
      Load4x4Img<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * 16, x);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float d = x[r][s] - shift_x;
          sum1 += d;
          sq_sum1 = fmaf(d, d, sq_sum1);
        }
      }
    }
    BlockReduceSum2FP32<BLOCK_SIZE>(sum1, sq_sum1);
    if (tid == 0) {
      const double d_sum = static_cast<double>(sum1);
      const double d_sq = static_cast<double>(sq_sum1);
      const double delta_mean = d_sum * inv_M;
      const float mean1 =
          static_cast<float>(static_cast<double>(shift_x) + delta_mean);
      const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
      const float var1 = static_cast<float>(m2 * inv_M);
      const float invstd1 = 1.0f / sqrtf(var1 + eps1);
      save_mean1[c] = mean1;
      save_invstd1[c] = invstd1;
      if (running_mean1 != nullptr && running_var1 != nullptr) {
        const float unbiased_var1 = static_cast<float>(m2 * inv_M_unbiased);
        running_mean1[c] =
            (1.0f - momentum1) * running_mean1[c] + momentum1 * mean1;
        running_var1[c] =
            (1.0f - momentum1) * running_var1[c] + momentum1 * unbiased_var1;
      }
      if (c == 0 && num_batches_tracked1 != nullptr) {
        *num_batches_tracked1 += 1;
      }
      const float sc = gamma1 * invstd1;
      s_bcast[0] = sc;
      s_bcast[1] = beta1 - mean1 * sc;
    }
    __syncthreads();
    scale1 = s_bcast[0];
    shift1 = s_bcast[1];
  } else {
    const float mean1 = running_mean1[c];
    const float invstd1 = 1.0f / sqrtf(running_var1[c] + eps1);
    if (tid == 0) {
      save_mean1[c] = mean1;
      save_invstd1[c] = invstd1;
    }
    scale1 = gamma1 * invstd1;
    shift1 = beta1 - mean1 * scale1;
  }

  float scale2 = 0.0f;
  float shift2 = 0.0f;
  if (training) {
    const float shift_z = ComputeOriginShiftValWithBnAct<T, ActType, false>(
        x_ptr, c, 4, scale1, shift1, w4, w5, w7, w8);
    float sum2 = 0.0f;
    float sq_sum2 = 0.0f;
    for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
      float x[4][4], z[4][4];
      Load4x4Img<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * 16, x);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          x[r][s] =
              ApplyDwBnActFwdFloat<ActType>(fmaf(x[r][s], scale1, shift1));
        }
      }
      conv4x4(x, z);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float d = z[r][s] - shift_z;
          sum2 += d;
          sq_sum2 = fmaf(d, d, sq_sum2);
        }
      }
    }
    BlockReduceSum2FP32<BLOCK_SIZE>(sum2, sq_sum2);
    if (tid == 0) {
      const double d_sum = static_cast<double>(sum2);
      const double d_sq = static_cast<double>(sq_sum2);
      const double delta_mean = d_sum * inv_M;
      const float mean2 =
          static_cast<float>(static_cast<double>(shift_z) + delta_mean);
      const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
      const float var2 = static_cast<float>(m2 * inv_M);
      const float invstd2 = 1.0f / sqrtf(var2 + eps2);
      save_mean2[c] = mean2;
      save_invstd2[c] = invstd2;
      if (running_mean2 != nullptr && running_var2 != nullptr) {
        const float unbiased_var2 = static_cast<float>(m2 * inv_M_unbiased);
        running_mean2[c] =
            (1.0f - momentum2) * running_mean2[c] + momentum2 * mean2;
        running_var2[c] =
            (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var2;
      }
      if (c == 0 && num_batches_tracked2 != nullptr) {
        *num_batches_tracked2 += 1;
      }
      const float sc = gamma2 * invstd2;
      s_bcast[0] = sc;
      s_bcast[1] = beta2 - mean2 * sc;
    }
    __syncthreads();
    scale2 = s_bcast[0];
    shift2 = s_bcast[1];
  } else {
    const float mean2 = running_mean2[c];
    const float invstd2 = 1.0f / sqrtf(running_var2[c] + eps2);
    if (tid == 0) {
      save_mean2[c] = mean2;
      save_invstd2[c] = invstd2;
    }
    scale2 = gamma2 * invstd2;
    shift2 = beta2 - mean2 * scale2;
  }

  for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
    float x[4][4], z[4][4], y[4][4];
    Load4x4Img<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * 16, x);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        x[r][s] = ApplyDwBnActFwdFloat<ActType>(fmaf(x[r][s], scale1, shift1));
      }
    }
    conv4x4(x, z);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        y[r][s] = ApplyDwBnActFwdFloat<ActType>(fmaf(z[r][s], scale2, shift2));
      }
    }
    Store4x4Img<T>(y_ptr + (static_cast<int64_t>(n) * C + c) * 16, y);
  }
}

// V26-1: Packed-BF16 x_raw[2] (8 regs instead of 16) + explicit launch bounds
// for 4x4 Backward to eliminate sm_120 REG:142 1-CTA/SM occupancy cliff.
template <int BLOCK_SIZE, typename TWeight, int ActType, int MinBlocks>
__global__
__launch_bounds__(BLOCK_SIZE, MinBlocks) void FusedBnDwBnS1P1Reg4x4BackwardPackBf16Kernel(
    const __nv_bfloat16 *__restrict__ x_ptr,
    const TWeight *__restrict__ dw_w_ptr, const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1,
    const float *__restrict__ save_mean2,
    const float *__restrict__ save_invstd2,
    const __nv_bfloat16 *__restrict__ dy_ptr, int32_t N, int32_t C,
    bool training, __nv_bfloat16 *__restrict__ dx_ptr,
    TWeight *__restrict__ dw_dw_ptr, TWeight *__restrict__ dw_bn1_ptr,
    TWeight *__restrict__ db_bn1_ptr, TWeight *__restrict__ dw_bn2_ptr,
    TWeight *__restrict__ db_bn2_ptr) {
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

  const float mean1 = save_mean1[c];
  const float invstd1 = save_invstd1[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float mean2 = save_mean2[c];
  const float invstd2 = save_invstd2[c];
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;
  const float inv_M = 1.0f / static_cast<float>(static_cast<int64_t>(N) * 16);
  const bool need_dy1 =
      (dx_ptr != nullptr || dw_bn1_ptr != nullptr || db_bn1_ptr != nullptr);

  auto eval_z_at = [&](const float(&y1)[4][4], int r, int s) -> float {
    float acc = y1[r][s] * w4;
    if (r > 0) {
      if (s > 0) acc = fmaf(y1[r - 1][s - 1], w0, acc);
      acc = fmaf(y1[r - 1][s], w1, acc);
      if (s < 3) acc = fmaf(y1[r - 1][s + 1], w2, acc);
    }
    if (s > 0) acc = fmaf(y1[r][s - 1], w3, acc);
    if (s < 3) acc = fmaf(y1[r][s + 1], w5, acc);
    if (r < 3) {
      if (s > 0) acc = fmaf(y1[r + 1][s - 1], w6, acc);
      acc = fmaf(y1[r + 1][s], w7, acc);
      if (s < 3) acc = fmaf(y1[r + 1][s + 1], w8, acc);
    }
    return acc;
  };

  auto unpack_raw = [](const uint4(&raw)[2], float(&out)[4][4]) {
    const __nv_bfloat162 *p0 =
        reinterpret_cast<const __nv_bfloat162 *>(&raw[0]);
    const __nv_bfloat162 *p1 =
        reinterpret_cast<const __nv_bfloat162 *>(&raw[1]);
    const float2 f00 = __bfloat1622float2(p0[0]);
    const float2 f01 = __bfloat1622float2(p0[1]);
    const float2 f10 = __bfloat1622float2(p0[2]);
    const float2 f11 = __bfloat1622float2(p0[3]);
    const float2 f20 = __bfloat1622float2(p1[0]);
    const float2 f21 = __bfloat1622float2(p1[1]);
    const float2 f30 = __bfloat1622float2(p1[2]);
    const float2 f31 = __bfloat1622float2(p1[3]);
    out[0][0] = f00.x;
    out[0][1] = f00.y;
    out[0][2] = f01.x;
    out[0][3] = f01.y;
    out[1][0] = f10.x;
    out[1][1] = f10.y;
    out[1][2] = f11.x;
    out[1][3] = f11.y;
    out[2][0] = f20.x;
    out[2][1] = f20.y;
    out[2][2] = f21.x;
    out[2][3] = f21.y;
    out[3][0] = f30.x;
    out[3][1] = f30.y;
    out[3][2] = f31.x;
    out[3][3] = f31.y;
  };

  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint4 x_raw[2];
  float y1[4][4];
  float dy[4][4];
  float s_dy2 = 0.0f;
  float s_dy2_z = 0.0f;
  const bool active = (tid < N);
  const int64_t off = (static_cast<int64_t>(tid) * C + c) * 16;
  if (active) {
    x_raw[0] = *reinterpret_cast<const uint4 *>(x_ptr + off);
    x_raw[1] = *reinterpret_cast<const uint4 *>(x_ptr + off + 8);
    Load4x4Img<__nv_bfloat16>(dy_ptr + off, dy);
    unpack_raw(x_raw, y1);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        y1[r][s] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(y1[r][s], scale1, shift1));
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float z = eval_z_at(y1, r, s);
        const float dm =
            MaskDwBnActDy<__nv_bfloat16, ActType>(z, scale2, shift2, dy[r][s]);
        dy[r][s] = dm;
        s_dy2 += dm;
        s_dy2_z = fmaf(dm, z - mean2, s_dy2_z);
      }
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy2, s_dy2_z);
  if (tid == 0) {
    const float sum_dy2_zhat = s_dy2_z * invstd2;
    if (dw_bn2_ptr != nullptr) {
      dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(sum_dy2_zhat);
    }
    if (db_bn2_ptr != nullptr) {
      db_bn2_ptr[c] = common::cuda::Cast<TWeight>(s_dy2);
    }
    const float mean_dy2 = s_dy2 * inv_M;
    const float k_z = sum_dy2_zhat * inv_M * invstd2;
    s_bcast[0] = training ? (-scale2 * k_z) : 0.0f;
    s_bcast[1] = training ? (scale2 * (mean2 * k_z - mean_dy2)) : 0.0f;
  }
  __syncthreads();
  const float a_z2 = s_bcast[0];
  const float b_c2 = s_bcast[1];

  float s_dy1 = 0.0f;
  float s_dy1_x = 0.0f;
  if (active) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float z = eval_z_at(y1, r, s);
        dy[r][s] = fmaf(scale2, dy[r][s], fmaf(a_z2, z, b_c2));
      }
    }
    if (dw_dw_ptr != nullptr) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float d = dy[r][s];
          if (r > 0) {
            if (s > 0) dw_acc[0] = fmaf(d, y1[r - 1][s - 1], dw_acc[0]);
            dw_acc[1] = fmaf(d, y1[r - 1][s], dw_acc[1]);
            if (s < 3) dw_acc[2] = fmaf(d, y1[r - 1][s + 1], dw_acc[2]);
          }
          if (s > 0) dw_acc[3] = fmaf(d, y1[r][s - 1], dw_acc[3]);
          dw_acc[4] = fmaf(d, y1[r][s], dw_acc[4]);
          if (s < 3) dw_acc[5] = fmaf(d, y1[r][s + 1], dw_acc[5]);
          if (r < 3) {
            if (s > 0) dw_acc[6] = fmaf(d, y1[r + 1][s - 1], dw_acc[6]);
            dw_acc[7] = fmaf(d, y1[r + 1][s], dw_acc[7]);
            if (s < 3) dw_acc[8] = fmaf(d, y1[r + 1][s + 1], dw_acc[8]);
          }
        }
      }
    }
    if (need_dy1) {
      float x_tmp[4][4];
      unpack_raw(x_raw, x_tmp);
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
          const float dm1 =
              MaskDwBnActDy<float, ActType>(x_tmp[r][s], scale1, shift1, acc);
          y1[r][s] = dm1;
          s_dy1 += dm1;
          s_dy1_x = fmaf(dm1, x_tmp[r][s] - mean1, s_dy1_x);
        }
      }
    }
  }

  if (need_dy1) {
    BlockReduceSum2FP32<BLOCK_SIZE>(s_dy1, s_dy1_x);
    if (tid == 0) {
      const float sum_dy1_xhat = s_dy1_x * invstd1;
      if (dw_bn1_ptr != nullptr) {
        dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(sum_dy1_xhat);
      }
      if (db_bn1_ptr != nullptr) {
        db_bn1_ptr[c] = common::cuda::Cast<TWeight>(s_dy1);
      }
      const float mean_dy1 = s_dy1 * inv_M;
      const float k_x = sum_dy1_xhat * inv_M * invstd1;
      s_bcast[0] = training ? (-scale1 * k_x) : 0.0f;
      s_bcast[1] = training ? (scale1 * (mean1 * k_x - mean_dy1)) : 0.0f;
    }
    __syncthreads();
    if (dx_ptr != nullptr && active) {
      const float a_x1 = s_bcast[0];
      const float b_c1 = s_bcast[1];
      float x_tmp[4][4];
      unpack_raw(x_raw, x_tmp);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          x_tmp[r][s] = fmaf(scale1, y1[r][s], fmaf(a_x1, x_tmp[r][s], b_c1));
        }
      }
      Store4x4Img<__nv_bfloat16>(dx_ptr + off, x_tmp);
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

template <int BLOCK_SIZE, typename T, typename TWeight, int ActType>
__global__
__launch_bounds__(BLOCK_SIZE) void FusedBnDwBnS1P1Reg4x4BackwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1,
    const float *__restrict__ save_mean2,
    const float *__restrict__ save_invstd2, const T *__restrict__ dy_ptr,
    int32_t N, int32_t C, bool training, T *__restrict__ dx_ptr,
    TWeight *__restrict__ dw_dw_ptr, TWeight *__restrict__ dw_bn1_ptr,
    TWeight *__restrict__ db_bn1_ptr, TWeight *__restrict__ dw_bn2_ptr,
    TWeight *__restrict__ db_bn2_ptr) {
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

  const float mean1 = save_mean1[c];
  const float invstd1 = save_invstd1[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float mean2 = save_mean2[c];
  const float invstd2 = save_invstd2[c];
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;
  const float inv_M = 1.0f / static_cast<float>(static_cast<int64_t>(N) * 16);
  const bool need_dy1 =
      (dx_ptr != nullptr || dw_bn1_ptr != nullptr || db_bn1_ptr != nullptr);

  auto eval_z_at = [&](const float(&y1)[4][4], int r, int s) -> float {
    float acc = y1[r][s] * w4;
    if (r > 0) {
      if (s > 0) acc = fmaf(y1[r - 1][s - 1], w0, acc);
      acc = fmaf(y1[r - 1][s], w1, acc);
      if (s < 3) acc = fmaf(y1[r - 1][s + 1], w2, acc);
    }
    if (s > 0) acc = fmaf(y1[r][s - 1], w3, acc);
    if (s < 3) acc = fmaf(y1[r][s + 1], w5, acc);
    if (r < 3) {
      if (s > 0) acc = fmaf(y1[r + 1][s - 1], w6, acc);
      acc = fmaf(y1[r + 1][s], w7, acc);
      if (s < 3) acc = fmaf(y1[r + 1][s + 1], w8, acc);
    }
    return acc;
  };

  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (N <= BLOCK_SIZE) {
    float x[4][4];
    float y1[4][4];
    float dy[4][4];
    float s_dy2 = 0.0f;
    float s_dy2_z = 0.0f;
    const bool active = (tid < N);
    const int64_t off = (static_cast<int64_t>(tid) * C + c) * 16;
    if (active) {
      Load4x4Img<T>(x_ptr + off, x);
      Load4x4Img<T>(dy_ptr + off, dy);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          y1[r][s] =
              ApplyDwBnActFwdFloat<ActType>(fmaf(x[r][s], scale1, shift1));
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float z = eval_z_at(y1, r, s);
          const float dm =
              MaskDwBnActDy<T, ActType>(z, scale2, shift2, dy[r][s]);
          dy[r][s] = dm;
          s_dy2 += dm;
          s_dy2_z = fmaf(dm, z - mean2, s_dy2_z);
        }
      }
    }

    BlockReduceSum2FP32<BLOCK_SIZE>(s_dy2, s_dy2_z);
    if (tid == 0) {
      const float sum_dy2_zhat = s_dy2_z * invstd2;
      if (dw_bn2_ptr != nullptr) {
        dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(sum_dy2_zhat);
      }
      if (db_bn2_ptr != nullptr) {
        db_bn2_ptr[c] = common::cuda::Cast<TWeight>(s_dy2);
      }
      const float mean_dy2 = s_dy2 * inv_M;
      const float k_z = sum_dy2_zhat * inv_M * invstd2;
      s_bcast[0] = training ? (-scale2 * k_z) : 0.0f;
      s_bcast[1] = training ? (scale2 * (mean2 * k_z - mean_dy2)) : 0.0f;
    }
    __syncthreads();
    const float a_z2 = s_bcast[0];
    const float b_c2 = s_bcast[1];

    float s_dy1 = 0.0f;
    float s_dy1_x = 0.0f;
    if (active) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float z = eval_z_at(y1, r, s);
          dy[r][s] = fmaf(scale2, dy[r][s], fmaf(a_z2, z, b_c2));
        }
      }
      if (dw_dw_ptr != nullptr) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float d = dy[r][s];
            if (r > 0) {
              if (s > 0) dw_acc[0] = fmaf(d, y1[r - 1][s - 1], dw_acc[0]);
              dw_acc[1] = fmaf(d, y1[r - 1][s], dw_acc[1]);
              if (s < 3) dw_acc[2] = fmaf(d, y1[r - 1][s + 1], dw_acc[2]);
            }
            if (s > 0) dw_acc[3] = fmaf(d, y1[r][s - 1], dw_acc[3]);
            dw_acc[4] = fmaf(d, y1[r][s], dw_acc[4]);
            if (s < 3) dw_acc[5] = fmaf(d, y1[r][s + 1], dw_acc[5]);
            if (r < 3) {
              if (s > 0) dw_acc[6] = fmaf(d, y1[r + 1][s - 1], dw_acc[6]);
              dw_acc[7] = fmaf(d, y1[r + 1][s], dw_acc[7]);
              if (s < 3) dw_acc[8] = fmaf(d, y1[r + 1][s + 1], dw_acc[8]);
            }
          }
        }
      }
      if (need_dy1) {
        // Reuse dead y1[4][4] registers to store dm1[4][4]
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
            const float dm1 =
                MaskDwBnActDy<float, ActType>(x[r][s], scale1, shift1, acc);
            y1[r][s] = dm1;
            s_dy1 += dm1;
            s_dy1_x = fmaf(dm1, x[r][s] - mean1, s_dy1_x);
          }
        }
      }
    }

    if (need_dy1) {
      BlockReduceSum2FP32<BLOCK_SIZE>(s_dy1, s_dy1_x);
      if (tid == 0) {
        const float sum_dy1_xhat = s_dy1_x * invstd1;
        if (dw_bn1_ptr != nullptr) {
          dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(sum_dy1_xhat);
        }
        if (db_bn1_ptr != nullptr) {
          db_bn1_ptr[c] = common::cuda::Cast<TWeight>(s_dy1);
        }
        const float mean_dy1 = s_dy1 * inv_M;
        const float k_x = sum_dy1_xhat * inv_M * invstd1;
        s_bcast[0] = training ? (-scale1 * k_x) : 0.0f;
        s_bcast[1] = training ? (scale1 * (mean1 * k_x - mean_dy1)) : 0.0f;
      }
      __syncthreads();
      if (dx_ptr != nullptr && active) {
        const float a_x1 = s_bcast[0];
        const float b_c1 = s_bcast[1];
        float dx[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            dx[r][s] = fmaf(scale1, y1[r][s], fmaf(a_x1, x[r][s], b_c1));
          }
        }
        Store4x4Img<T>(dx_ptr + off, dx);
      }
    }
  } else {
    float s_dy2 = 0.0f;
    float s_dy2_z = 0.0f;
    for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
      const int64_t off = (static_cast<int64_t>(n) * C + c) * 16;
      float x[4][4], dy[4][4];
      Load4x4Img<T>(x_ptr + off, x);
      Load4x4Img<T>(dy_ptr + off, dy);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          x[r][s] =
              ApplyDwBnActFwdFloat<ActType>(fmaf(x[r][s], scale1, shift1));
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float z = eval_z_at(x, r, s);
          const float dm =
              MaskDwBnActDy<T, ActType>(z, scale2, shift2, dy[r][s]);
          s_dy2 += dm;
          s_dy2_z = fmaf(dm, z - mean2, s_dy2_z);
        }
      }
    }
    BlockReduceSum2FP32<BLOCK_SIZE>(s_dy2, s_dy2_z);
    if (tid == 0) {
      const float sum_dy2_zhat = s_dy2_z * invstd2;
      if (dw_bn2_ptr != nullptr) {
        dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(sum_dy2_zhat);
      }
      if (db_bn2_ptr != nullptr) {
        db_bn2_ptr[c] = common::cuda::Cast<TWeight>(s_dy2);
      }
      const float mean_dy2 = s_dy2 * inv_M;
      const float k_z = sum_dy2_zhat * inv_M * invstd2;
      s_bcast[0] = training ? (-scale2 * k_z) : 0.0f;
      s_bcast[1] = training ? (scale2 * (mean2 * k_z - mean_dy2)) : 0.0f;
    }
    __syncthreads();
    const float a_z2 = s_bcast[0];
    const float b_c2 = s_bcast[1];

    float s_dy1 = 0.0f;
    float s_dy1_x = 0.0f;
    for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
      const int64_t off = (static_cast<int64_t>(n) * C + c) * 16;
      float x[4][4], y1[4][4], dz[4][4];
      Load4x4Img<T>(x_ptr + off, x);
      Load4x4Img<T>(dy_ptr + off, dz);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          y1[r][s] =
              ApplyDwBnActFwdFloat<ActType>(fmaf(x[r][s], scale1, shift1));
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float z = eval_z_at(y1, r, s);
          const float dm =
              MaskDwBnActDy<T, ActType>(z, scale2, shift2, dz[r][s]);
          dz[r][s] = fmaf(scale2, dm, fmaf(a_z2, z, b_c2));
        }
      }
      if (dw_dw_ptr != nullptr) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float d = dz[r][s];
            if (r > 0) {
              if (s > 0) dw_acc[0] = fmaf(d, y1[r - 1][s - 1], dw_acc[0]);
              dw_acc[1] = fmaf(d, y1[r - 1][s], dw_acc[1]);
              if (s < 3) dw_acc[2] = fmaf(d, y1[r - 1][s + 1], dw_acc[2]);
            }
            if (s > 0) dw_acc[3] = fmaf(d, y1[r][s - 1], dw_acc[3]);
            dw_acc[4] = fmaf(d, y1[r][s], dw_acc[4]);
            if (s < 3) dw_acc[5] = fmaf(d, y1[r][s + 1], dw_acc[5]);
            if (r < 3) {
              if (s > 0) dw_acc[6] = fmaf(d, y1[r + 1][s - 1], dw_acc[6]);
              dw_acc[7] = fmaf(d, y1[r + 1][s], dw_acc[7]);
              if (s < 3) dw_acc[8] = fmaf(d, y1[r + 1][s + 1], dw_acc[8]);
            }
          }
        }
      }
      if (need_dy1) {
        float dm1_img[4][4];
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
            const float dm1 =
                MaskDwBnActDy<float, ActType>(x[r][s], scale1, shift1, acc);
            s_dy1 += dm1;
            s_dy1_x = fmaf(dm1, x[r][s] - mean1, s_dy1_x);
            dm1_img[r][s] = training ? dm1 : (scale1 * dm1);
          }
        }
        if (dx_ptr != nullptr) {
          Store4x4Img<T>(dx_ptr + off, dm1_img);
        }
      }
    }
    if (need_dy1) {
      BlockReduceSum2FP32<BLOCK_SIZE>(s_dy1, s_dy1_x);
      if (tid == 0) {
        const float sum_dy1_xhat = s_dy1_x * invstd1;
        if (dw_bn1_ptr != nullptr) {
          dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(sum_dy1_xhat);
        }
        if (db_bn1_ptr != nullptr) {
          db_bn1_ptr[c] = common::cuda::Cast<TWeight>(s_dy1);
        }
        const float mean_dy1 = s_dy1 * inv_M;
        const float k_x = sum_dy1_xhat * inv_M * invstd1;
        s_bcast[0] = -scale1 * k_x;
        s_bcast[1] = scale1 * (mean1 * k_x - mean_dy1);
      }
      __syncthreads();
      if (training && dx_ptr != nullptr) {
        const float a_x1 = s_bcast[0];
        const float b_c1 = s_bcast[1];
        for (int32_t n = tid; n < N; n += BLOCK_SIZE) {
          const int64_t off = (static_cast<int64_t>(n) * C + c) * 16;
          float x[4][4], dm1[4][4], dx[4][4];
          Load4x4Img<T>(x_ptr + off, x);
          Load4x4Img<T>(dx_ptr + off, dm1);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              dx[r][s] = fmaf(scale1, dm1[r][s], fmaf(a_x1, x[r][s], b_c1));
            }
          }
          Store4x4Img<T>(dx_ptr + off, dx);
        }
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

// 4.2 s=1, p=1, SIDE=8 (Reg8x8 Forward: 1 DRAM read, 1 DRAM write, 1 launch!)
template <typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedBnDwBnS1P1Reg8x8ForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, int32_t N, int32_t C, double inv_M,
    double inv_M_unbiased, float *__restrict__ save_mean1,
    float *__restrict__ save_invstd1, float *__restrict__ running_mean1,
    float *__restrict__ running_var1,
    int64_t *__restrict__ num_batches_tracked1, float *__restrict__ save_mean2,
    float *__restrict__ save_invstd2, float *__restrict__ running_mean2,
    float *__restrict__ running_var2,
    int64_t *__restrict__ num_batches_tracked2, T *__restrict__ y_ptr,
    float momentum1, float eps1, float momentum2, float eps2) {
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
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;

  // Load x ONCE into 32 registers, compute exact 2-pass BN1 stats
  float buf_reg[4][8];
  float local_sum1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 32 + im;
    if (n < N) {
      LoadVec8Float<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * 64 + row * 8,
                       buf_reg[it]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        local_sum1 += buf_reg[it][j];
      }
    }
  }
  BlockReduceSum1FP32<256>(local_sum1);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum1) * inv_M);
  }
  __syncthreads();
  const float mean1 = s_bcast[0];

  float local_sq1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    if (it * 32 + im < N) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = buf_reg[it][j] - mean1;
        local_sq1 = fmaf(d, d, local_sq1);
      }
    }
  }
  BlockReduceSum1FP32<256>(local_sq1);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq1);
    const float var1 = static_cast<float>(m2 * inv_M);
    const float invstd1 = 1.0f / sqrtf(var1 + eps1);
    save_mean1[c] = mean1;
    save_invstd1[c] = invstd1;
    if (running_mean1 != nullptr && running_var1 != nullptr) {
      const float unbiased_var1 = static_cast<float>(m2 * inv_M_unbiased);
      running_mean1[c] =
          (1.0f - momentum1) * running_mean1[c] + momentum1 * mean1;
      running_var1[c] =
          (1.0f - momentum1) * running_var1[c] + momentum1 * unbiased_var1;
    }
    if (c == 0 && num_batches_tracked1 != nullptr) {
      *num_batches_tracked1 += 1;
    }
    const float sc = gamma1 * invstd1;
    s_bcast[0] = sc;
    s_bcast[1] = beta1 - mean1 * sc;
  }
  __syncthreads();
  const float scale1 = s_bcast[0];
  const float shift1 = s_bcast[1];

  // Inline y1 -> smem -> Conv3x3 -> overwrite buf_reg with z2!
  float local_sum2 = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 32 + im;
    const bool active = (n < N);
    if (active) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(buf_reg[it][j], scale1, shift1));
      }
    }
    __syncwarp();
    if (active) {
      Conv3x3Row8FromSmem(&smem[im][row][0], &smem[im][row + 1][0],
                          &smem[im][row + 2][0], w0, w1, w2, w3, w4, w5, w6, w7,
                          w8, buf_reg[it]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        local_sum2 += buf_reg[it][j];
      }
    }
    __syncwarp();
  }

  BlockReduceSum1FP32<256>(local_sum2);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum2) * inv_M);
  }
  __syncthreads();
  const float mean2 = s_bcast[0];

  float local_sq2 = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    if (it * 32 + im < N) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = buf_reg[it][j] - mean2;
        local_sq2 = fmaf(d, d, local_sq2);
      }
    }
  }
  BlockReduceSum1FP32<256>(local_sq2);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq2);
    const float var2 = static_cast<float>(m2 * inv_M);
    const float invstd2 = 1.0f / sqrtf(var2 + eps2);
    save_mean2[c] = mean2;
    save_invstd2[c] = invstd2;
    if (running_mean2 != nullptr && running_var2 != nullptr) {
      const float unbiased_var2 = static_cast<float>(m2 * inv_M_unbiased);
      running_mean2[c] =
          (1.0f - momentum2) * running_mean2[c] + momentum2 * mean2;
      running_var2[c] =
          (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var2;
    }
    if (c == 0 && num_batches_tracked2 != nullptr) {
      *num_batches_tracked2 += 1;
    }
    const float sc = gamma2 * invstd2;
    s_bcast[0] = sc;
    s_bcast[1] = beta2 - mean2 * sc;
  }
  __syncthreads();
  const float scale2 = s_bcast[0];
  const float shift2 = s_bcast[1];

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 32 + im;
    if (n < N) {
      float yf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        yf[j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(buf_reg[it][j], scale2, shift2));
      }
      StoreVec8Float<T>(
          y_ptr + (static_cast<int64_t>(n) * C + c) * 64 + row * 8, yf);
    }
  }
}

// V26-3: 512-thread Single-pass Reg8x8 Forward for 128 < N <= 256 (1 DRAM read,
// 1 Conv3x3, 1 DRAM write, 28KB SMEM, 2 CTAs/SM = 1024 thr/SM, STACK:0!).
template <typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(512, 2) void FusedBnDwBnS1P1Reg8x8Forward512Kernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, int32_t N, int32_t C, double inv_M,
    double inv_M_unbiased, float *__restrict__ save_mean1,
    float *__restrict__ save_invstd1, float *__restrict__ running_mean1,
    float *__restrict__ running_var1,
    int64_t *__restrict__ num_batches_tracked1, float *__restrict__ save_mean2,
    float *__restrict__ save_invstd2, float *__restrict__ running_mean2,
    float *__restrict__ running_var2,
    int64_t *__restrict__ num_batches_tracked2, T *__restrict__ y_ptr,
    float momentum1, float eps1, float momentum2, float eps2) {
  __shared__ float smem[64][10][11];
  __shared__ float s_bcast[2];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> 3;
  const int32_t row = tid & 7;

  if (row == 0) {
    smem[im][0][0] = 0.0f;
    smem[im][0][9] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      smem[im][0][1 + j] = 0.0f;
    }
  }
  if (row == 7) {
    smem[im][9][0] = 0.0f;
    smem[im][9][9] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      smem[im][9][1 + j] = 0.0f;
    }
  }
  smem[im][row + 1][0] = 0.0f;
  smem[im][row + 1][9] = 0.0f;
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
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;

  float buf_reg[4][8];
  float local_sum1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 64 + im;
    if (n < N) {
      LoadVec8Float<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * 64 + row * 8,
                       buf_reg[it]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        local_sum1 += buf_reg[it][j];
      }
    }
  }
  BlockReduceSum1FP32<512>(local_sum1);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum1) * inv_M);
  }
  __syncthreads();
  const float mean1 = s_bcast[0];

  float local_sq1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    if (it * 64 + im < N) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = buf_reg[it][j] - mean1;
        local_sq1 = fmaf(d, d, local_sq1);
      }
    }
  }
  BlockReduceSum1FP32<512>(local_sq1);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq1);
    const float var1 = static_cast<float>(m2 * inv_M);
    const float invstd1 = 1.0f / sqrtf(var1 + eps1);
    save_mean1[c] = mean1;
    save_invstd1[c] = invstd1;
    if (running_mean1 != nullptr && running_var1 != nullptr) {
      const float unbiased_var1 = static_cast<float>(m2 * inv_M_unbiased);
      running_mean1[c] =
          (1.0f - momentum1) * running_mean1[c] + momentum1 * mean1;
      running_var1[c] =
          (1.0f - momentum1) * running_var1[c] + momentum1 * unbiased_var1;
    }
    if (c == 0 && num_batches_tracked1 != nullptr) {
      *num_batches_tracked1 += 1;
    }
    const float sc = gamma1 * invstd1;
    s_bcast[0] = sc;
    s_bcast[1] = beta1 - mean1 * sc;
  }
  __syncthreads();
  const float scale1 = s_bcast[0];
  const float shift1 = s_bcast[1];

  float local_sum2 = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 64 + im;
    const bool active = (n < N);
    if (active) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(buf_reg[it][j], scale1, shift1));
      }
    }
    __syncwarp();
    if (active) {
      Conv3x3Row8FromSmem(&smem[im][row][0], &smem[im][row + 1][0],
                          &smem[im][row + 2][0], w0, w1, w2, w3, w4, w5, w6, w7,
                          w8, buf_reg[it]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        local_sum2 += buf_reg[it][j];
      }
    }
    __syncwarp();
  }

  BlockReduceSum1FP32<512>(local_sum2);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum2) * inv_M);
  }
  __syncthreads();
  const float mean2 = s_bcast[0];

  float local_sq2 = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    if (it * 64 + im < N) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = buf_reg[it][j] - mean2;
        local_sq2 = fmaf(d, d, local_sq2);
      }
    }
  }
  BlockReduceSum1FP32<512>(local_sq2);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq2);
    const float var2 = static_cast<float>(m2 * inv_M);
    const float invstd2 = 1.0f / sqrtf(var2 + eps2);
    save_mean2[c] = mean2;
    save_invstd2[c] = invstd2;
    if (running_mean2 != nullptr && running_var2 != nullptr) {
      const float unbiased_var2 = static_cast<float>(m2 * inv_M_unbiased);
      running_mean2[c] =
          (1.0f - momentum2) * running_mean2[c] + momentum2 * mean2;
      running_var2[c] =
          (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var2;
    }
    if (c == 0 && num_batches_tracked2 != nullptr) {
      *num_batches_tracked2 += 1;
    }
    const float sc = gamma2 * invstd2;
    s_bcast[0] = sc;
    s_bcast[1] = beta2 - mean2 * sc;
  }
  __syncthreads();
  const float scale2 = s_bcast[0];
  const float shift2 = s_bcast[1];

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int32_t n = it * 64 + im;
    if (n < N) {
      float yf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        yf[j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(buf_reg[it][j], scale2, shift2));
      }
      StoreVec8Float<T>(
          y_ptr + (static_cast<int64_t>(n) * C + c) * 64 + row * 8, yf);
    }
  }
}

// Single-pass L2-recompute Forward for s=1, SIDE in {8, 16}, blocks_per_c == 1
template <int SIDE, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedBnDwBnS1P1SinglePassForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, int32_t N, int32_t C, double inv_M,
    double inv_M_unbiased, float *__restrict__ save_mean1,
    float *__restrict__ save_invstd1, float *__restrict__ running_mean1,
    float *__restrict__ running_var1,
    int64_t *__restrict__ num_batches_tracked1, float *__restrict__ save_mean2,
    float *__restrict__ save_invstd2, float *__restrict__ running_mean2,
    float *__restrict__ running_var2,
    int64_t *__restrict__ num_batches_tracked2, T *__restrict__ y_ptr,
    float momentum1, float eps1, float momentum2, float eps2) {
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
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;

  // Pass 1: BN1 stats over x
  const float shift_x =
      common::cuda::Cast<float>(x_ptr[static_cast<int64_t>(c) * L::kHW]);
  float sum1 = 0.0f;
  float sq_sum1 = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    if (n < N) {
      float xf[8];
      LoadVec8Float<T>(x_ptr + (static_cast<int64_t>(n) * C + c) * L::kHW +
                           row * SIDE + col0,
                       xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = xf[j] - shift_x;
        sum1 += d;
        sq_sum1 = fmaf(d, d, sq_sum1);
      }
    }
  }
  BlockReduceSum2FP32<256>(sum1, sq_sum1);
  if (tid == 0) {
    const double d_sum = static_cast<double>(sum1);
    const double d_sq = static_cast<double>(sq_sum1);
    const double delta_mean = d_sum * inv_M;
    const float mean1 =
        static_cast<float>(static_cast<double>(shift_x) + delta_mean);
    const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
    const float var1 = static_cast<float>(m2 * inv_M);
    const float invstd1 = 1.0f / sqrtf(var1 + eps1);
    save_mean1[c] = mean1;
    save_invstd1[c] = invstd1;
    if (running_mean1 != nullptr && running_var1 != nullptr) {
      const float unbiased_var1 = static_cast<float>(m2 * inv_M_unbiased);
      running_mean1[c] =
          (1.0f - momentum1) * running_mean1[c] + momentum1 * mean1;
      running_var1[c] =
          (1.0f - momentum1) * running_var1[c] + momentum1 * unbiased_var1;
    }
    if (c == 0 && num_batches_tracked1 != nullptr) {
      *num_batches_tracked1 += 1;
    }
    const float sc = gamma1 * invstd1;
    s_bcast[0] = sc;
    s_bcast[1] = beta1 - mean1 * sc;
  }
  __syncthreads();
  const float scale1 = s_bcast[0];
  const float shift1 = s_bcast[1];

  // Pass 2: inline y1 -> smem -> z2 -> BN2 stats
  const float shift_z = ComputeOriginShiftValWithBnAct<T, ActType, false>(
      x_ptr, c, SIDE, scale1, shift1, w4, w5, w7, w8);
  float sum2 = 0.0f;
  float sq_sum2 = 0.0f;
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
        smem[im][row + 1][col0 + 1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], scale1, shift1));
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
        const float d = zf[j] - shift_z;
        sum2 += d;
        sq_sum2 = fmaf(d, d, sq_sum2);
      }
    }
    __syncwarp();
  }

  BlockReduceSum2FP32<256>(sum2, sq_sum2);
  if (tid == 0) {
    const double d_sum = static_cast<double>(sum2);
    const double d_sq = static_cast<double>(sq_sum2);
    const double delta_mean = d_sum * inv_M;
    const float mean2 =
        static_cast<float>(static_cast<double>(shift_z) + delta_mean);
    const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
    const float var2 = static_cast<float>(m2 * inv_M);
    const float invstd2 = 1.0f / sqrtf(var2 + eps2);
    save_mean2[c] = mean2;
    save_invstd2[c] = invstd2;
    if (running_mean2 != nullptr && running_var2 != nullptr) {
      const float unbiased_var2 = static_cast<float>(m2 * inv_M_unbiased);
      running_mean2[c] =
          (1.0f - momentum2) * running_mean2[c] + momentum2 * mean2;
      running_var2[c] =
          (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var2;
    }
    if (c == 0 && num_batches_tracked2 != nullptr) {
      *num_batches_tracked2 += 1;
    }
    const float sc = gamma2 * invstd2;
    s_bcast[0] = sc;
    s_bcast[1] = beta2 - mean2 * sc;
  }
  __syncthreads();
  const float scale2 = s_bcast[0];
  const float shift2 = s_bcast[1];

  // Pass 3: inline y1 -> smem -> z2 -> y2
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
        smem[im][row + 1][col0 + 1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], scale1, shift1));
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
        zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale2, shift2));
      }
      StoreVec8Float<T>(y_ptr + off, zf);
    }
    __syncwarp();
  }
}

// Split-N Forward Pass 2 (after Bn1StatsOnly): inline y1 -> DW3x3 -> BN2 stats
template <int SIDE, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedBnDwBnS1P1SplitStatsKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1, int32_t N, int32_t C,
    int32_t blocks_per_c, float *__restrict__ partial_buf,
    int32_t *__restrict__ done_cnt, double inv_M, double inv_M_unbiased,
    float *__restrict__ save_mean2, float *__restrict__ save_invstd2,
    float *__restrict__ running_mean2, float *__restrict__ running_var2,
    int64_t *__restrict__ num_batches_tracked2, float momentum2, float eps2) {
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

  const float mean1 = save_mean1[c];
  const float invstd1 = save_invstd1[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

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
  const float shift_val = ComputeOriginShiftValWithBnAct<T, ActType, false>(
      x_ptr, c, SIDE, scale1, shift1, w4, w5, w7, w8);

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
        smem[im][row + 1][col0 + 1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], scale1, shift1));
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
  if (blocks_per_c == 1) {
    if (tid == 0) {
      const double d_sum = static_cast<double>(sum);
      const double d_sq = static_cast<double>(sq_sum);
      const double delta_mean = d_sum * inv_M;
      const float mean =
          static_cast<float>(static_cast<double>(shift_val) + delta_mean);
      const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
      const float var = static_cast<float>(m2 * inv_M);
      const float invstd = 1.0f / sqrtf(var + eps2);
      save_mean2[c] = mean;
      save_invstd2[c] = invstd;
      if (running_mean2 != nullptr && running_var2 != nullptr) {
        const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
        running_mean2[c] =
            (1.0f - momentum2) * running_mean2[c] + momentum2 * mean;
        running_var2[c] =
            (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var;
      }
      if (c == 0 && num_batches_tracked2 != nullptr) {
        *num_batches_tracked2 += 1;
      }
    }
    return;
  }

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
      const float invstd = 1.0f / sqrtf(var + eps2);
      save_mean2[c] = mean;
      save_invstd2[c] = invstd;
      if (running_mean2 != nullptr && running_var2 != nullptr) {
        const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
        running_mean2[c] =
            (1.0f - momentum2) * running_mean2[c] + momentum2 * mean;
        running_var2[c] =
            (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var;
      }
      if (c == 0 && num_batches_tracked2 != nullptr) {
        *num_batches_tracked2 += 1;
      }
    }
  }
}

// Forward Apply (and 1-kernel Eval mode) for s=1, SIDE in {8, 16, 32}
template <int SIDE, typename T, typename TWeight, int ActType, bool EvalMode,
          bool UseLdcs = false>
__global__ __launch_bounds__(256, 4) void FusedBnDwBnS1P1ApplyKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ mean1_in,
    const float *__restrict__ var_or_inv1_in,
    float *__restrict__ save_mean1_out, float *__restrict__ save_invstd1_out,
    const float *__restrict__ mean2_in,
    const float *__restrict__ var_or_inv2_in,
    float *__restrict__ save_mean2_out, float *__restrict__ save_invstd2_out,
    T *__restrict__ y_ptr, int32_t N, int32_t C, float eps1, float eps2) {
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

  const float mean1 = mean1_in[c];
  const float invstd1 =
      EvalMode ? (1.0f / sqrtf(var_or_inv1_in[c] + eps1)) : var_or_inv1_in[c];
  const float mean2 = mean2_in[c];
  const float invstd2 =
      EvalMode ? (1.0f / sqrtf(var_or_inv2_in[c] + eps2)) : var_or_inv2_in[c];
  if constexpr (EvalMode) {
    if (blockIdx.y == 0 && tid == 0) {
      save_mean1_out[c] = mean1;
      save_invstd1_out[c] = invstd1;
      save_mean2_out[c] = mean2;
      save_invstd2_out[c] = invstd2;
    }
  }
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;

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
      smem[im][row + 1][col0 + 1 + j] =
          ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], scale1, shift1));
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
    zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale2, shift2));
  }
  StoreVec8Float<T>(y_ptr + off, zf);
}

// Wave-aligned Split-N Forward Apply for s=1, SIDE in {16, 32}
template <int SIDE, typename T, typename TWeight, int ActType, bool UseLdcs>
__global__ __launch_bounds__(256, 4) void FusedBnDwBnS1P1SplitApplyKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ mean1_in,
    const float *__restrict__ invstd1_in, const float *__restrict__ mean2_in,
    const float *__restrict__ invstd2_in, T *__restrict__ y_ptr, int32_t N,
    int32_t C, int32_t blocks_per_c) {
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

  const float mean1 = mean1_in[c];
  const float invstd1 = invstd1_in[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float mean2 = mean2_in[c];
  const float invstd2 = invstd2_in[c];
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;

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
        smem[im][row + 1][col0 + 1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], scale1, shift1));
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
        zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale2, shift2));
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

// Single-pass Backward for s=1, SIDE in {8, 16}, blocks_per_c == 1.
// Uses dx_ptr in-place staging for dm1 -> zero dy1 allocation, 1 kernel launch!
template <int SIDE, typename T, typename TWeight, int ActType,
          bool UseLdcs = false>
__global__
__launch_bounds__(256, 3) void FusedBnDwBnS1P1SinglePassBackwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1,
    const float *__restrict__ save_mean2,
    const float *__restrict__ save_invstd2, const T *__restrict__ dy_ptr,
    int32_t N, int32_t C, bool training, T *__restrict__ dx_ptr,
    TWeight *__restrict__ dw_dw_ptr, TWeight *__restrict__ dw_bn1_ptr,
    TWeight *__restrict__ db_bn1_ptr, TWeight *__restrict__ dw_bn2_ptr,
    TWeight *__restrict__ db_bn2_ptr) {
  static_assert(SIDE == 8 || SIDE == 16, "Supported SIDE: 8, 16");
  using L = S1P1Layout<SIDE>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ float sw[9];
  __shared__ float s_bn[10];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    sw[tid] =
        common::cuda::Cast<float>(dw_w_ptr[static_cast<int64_t>(c) * 9 + tid]);
  }
  if (tid == 0) {
    const float m1 = save_mean1[c];
    const float is1 = save_invstd1[c];
    const float g1 = bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
    const float b1 = bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
    const float sc1 = g1 * is1;
    s_bn[0] = m1;
    s_bn[1] = is1;
    s_bn[2] = sc1;
    s_bn[3] = b1 - m1 * sc1;
    const float m2 = save_mean2[c];
    const float is2 = save_invstd2[c];
    const float g2 = bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
    const float b2 = bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
    const float sc2 = g2 * is2;
    s_bn[4] = m2;
    s_bn[5] = is2;
    s_bn[6] = sc2;
    s_bn[7] = b2 - m2 * sc2;
  }
  const int32_t im = tid >> L::kSegShift;
  const int32_t rem = tid & (L::kSegsPerImg - 1);
  const int32_t row = rem >> L::kRowShift;
  const int32_t seg = rem & (L::kSegsPerRow - 1);
  const int32_t col0 = seg << 3;

  ZeroS1P1Halo<SIDE>(smem, im, row, seg, col0);
  __syncthreads();

  const float inv_M =
      1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHW);
  const bool need_dy1 =
      (dx_ptr != nullptr || dw_bn1_ptr != nullptr || db_bn1_ptr != nullptr);

  // Pass A: BN2 stats
  float s_dy2 = 0.0f;
  float s_dy2_z = 0.0f;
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
        smem[im][row + 1][col0 + 1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], s_bn[2], s_bn[3]));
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
        const float dm =
            MaskDwBnActDy<T, ActType>(zf[j], s_bn[6], s_bn[7], dyf[j]);
        s_dy2 += dm;
        s_dy2_z = fmaf(dm, zf[j] - s_bn[4], s_dy2_z);
      }
    }
    __syncwarp();
  }

  BlockReduceSum2FP32<256>(s_dy2, s_dy2_z);
  if (tid == 0) {
    const float invstd2 = s_bn[5];
    const float scale2 = s_bn[6];
    const float sum_dy2_zhat = s_dy2_z * invstd2;
    if (dw_bn2_ptr != nullptr) {
      dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(sum_dy2_zhat);
    }
    if (db_bn2_ptr != nullptr) {
      db_bn2_ptr[c] = common::cuda::Cast<TWeight>(s_dy2);
    }
    const float mean_dy2 = s_dy2 * inv_M;
    const float k_z = sum_dy2_zhat * inv_M * invstd2;
    s_bn[8] = training ? (-scale2 * k_z) : 0.0f;
    s_bn[9] = training ? (scale2 * (s_bn[4] * k_z - mean_dy2)) : 0.0f;
  }
  __syncthreads();

  // Pass B: dw_dw + dy1 + mask dm1 + BN1 stats + stage dm1 into dx_ptr
  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float s_dy1 = 0.0f;
  float s_dy1_x = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < N);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
    float dyf[8];
    if (active) {
      float xf[8];
      LoadVec8Float<T, false>(x_ptr + off, xf);
      LoadVec8Float<T, UseLdcs>(dy_ptr + off, dyf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], s_bn[2], s_bn[3]));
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
        const float dm =
            MaskDwBnActDy<T, ActType>(zf[j], s_bn[6], s_bn[7], dyf[j]);
        dz[j] = fmaf(s_bn[6], dm, fmaf(s_bn[8], zf[j], s_bn[9]));
      }
      if (dw_dw_ptr != nullptr) {
        AccumDwRow8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                            &smem[im][row + 2][col0], dz, dw_acc);
      }
    }
    __syncwarp();
    if (need_dy1) {
      if (active) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          smem[im][row + 1][col0 + 1 + j] = dz[j];
        }
      }
      __syncwarp();
      if (active) {
        float dy1[8], xf[8];
        Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                            &smem[im][row + 2][col0], sw[8], sw[7], sw[6],
                            sw[5], sw[4], sw[3], sw[2], sw[1], sw[0], dy1);
        LoadVec8Float<T, false>(x_ptr + off, xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float dm1 =
              MaskDwBnActDy<float, ActType>(xf[j], s_bn[2], s_bn[3], dy1[j]);
          s_dy1 += dm1;
          s_dy1_x = fmaf(dm1, xf[j] - s_bn[0], s_dy1_x);
          dy1[j] = training ? dm1 : (s_bn[2] * dm1);
        }
        if (dx_ptr != nullptr) {
          StoreVec8Float<T>(dx_ptr + off, dy1);
        }
      }
      __syncwarp();
    }
  }

  // BN1 Reduce + Pass C (in-place dx finalize inside the same CTA!)
  if (need_dy1) {
    BlockReduceSum2FP32<256>(s_dy1, s_dy1_x);
    if (tid == 0) {
      const float invstd1 = s_bn[1];
      const float scale1 = s_bn[2];
      const float sum_dy1_xhat = s_dy1_x * invstd1;
      if (dw_bn1_ptr != nullptr) {
        dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(sum_dy1_xhat);
      }
      if (db_bn1_ptr != nullptr) {
        db_bn1_ptr[c] = common::cuda::Cast<TWeight>(s_dy1);
      }
      const float mean_dy1 = s_dy1 * inv_M;
      const float k_x = sum_dy1_xhat * inv_M * invstd1;
      s_bn[8] = -scale1 * k_x;
      s_bn[9] = scale1 * (s_bn[0] * k_x - mean_dy1);
    }
    __syncthreads();
    if (training && dx_ptr != nullptr) {
      const float scale1 = s_bn[2];
      const float a_x1 = s_bn[8];
      const float b_c1 = s_bn[9];
      for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
        const int32_t n = n0 + im;
        if (n < N) {
          const int64_t off =
              (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
          float dm1[8], xf[8], dx[8];
          LoadVec8Float<T, false>(dx_ptr + off, dm1);
          LoadVec8Float<T, UseLdcs>(x_ptr + off, xf);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            dx[j] = fmaf(scale1, dm1[j], fmaf(a_x1, xf[j], b_c1));
          }
          StoreVec8Float<T>(dx_ptr + off, dx);
        }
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

// V23-1A: SMEM-cached 8x8 BF16 Single-Pass Backward (N <= 128).
// Caches s_x[128][8][8] (16KB) -> 30KB total SMEM, 3 CTAs/SM, cuts x_ptr DRAM
// reads from 4x to 1x (zero spills, bit-exact 0.000e+00).
template <typename TWeight, int ActType>
__global__
__launch_bounds__(256, 3) void FusedBnDwBnS1P1Smem8x8BackwardBf16Kernel(
    const __nv_bfloat16 *__restrict__ x_ptr,
    const TWeight *__restrict__ dw_w_ptr, const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1,
    const float *__restrict__ save_mean2,
    const float *__restrict__ save_invstd2,
    const __nv_bfloat16 *__restrict__ dy_ptr, int32_t N, int32_t C,
    bool training, __nv_bfloat16 *__restrict__ dx_ptr,
    TWeight *__restrict__ dw_dw_ptr, TWeight *__restrict__ dw_bn1_ptr,
    TWeight *__restrict__ db_bn1_ptr, TWeight *__restrict__ dw_bn2_ptr,
    TWeight *__restrict__ db_bn2_ptr) {
  using L = S1P1Layout<8>;
  __shared__ float smem[L::kImgsPerIter][L::kPadH][L::kPadW];
  __shared__ alignas(16) __nv_bfloat16 s_x[128][8][8];
  __shared__ float sw[9];
  __shared__ float s_bn[10];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    sw[tid] =
        common::cuda::Cast<float>(dw_w_ptr[static_cast<int64_t>(c) * 9 + tid]);
  }
  if (tid == 0) {
    const float m1 = save_mean1[c];
    const float is1 = save_invstd1[c];
    const float g1 = bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
    const float b1 = bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
    const float sc1 = g1 * is1;
    s_bn[0] = m1;
    s_bn[1] = is1;
    s_bn[2] = sc1;
    s_bn[3] = b1 - m1 * sc1;
    const float m2 = save_mean2[c];
    const float is2 = save_invstd2[c];
    const float g2 = bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
    const float b2 = bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
    const float sc2 = g2 * is2;
    s_bn[4] = m2;
    s_bn[5] = is2;
    s_bn[6] = sc2;
    s_bn[7] = b2 - m2 * sc2;
  }
  const int32_t im = tid >> 3;
  const int32_t row = tid & 7;
  ZeroS1P1Halo<8>(smem, im, row, 0, 0);
  __syncthreads();

  const float inv_M = 1.0f / static_cast<float>(static_cast<int64_t>(N) * 64);
  const bool need_dy1 =
      (dx_ptr != nullptr || dw_bn1_ptr != nullptr || db_bn1_ptr != nullptr);

  float s_dy2 = 0.0f;
  float s_dy2_z = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += 32) {
    const int32_t n = n0 + im;
    const bool active = (n < N);
    const int64_t off = (static_cast<int64_t>(n) * C + c) * 64 + row * 8;
    float dyf[8];
    if (active) {
      const uint4 raw_x = __ldcs(reinterpret_cast<const uint4 *>(x_ptr + off));
      *reinterpret_cast<uint4 *>(&s_x[n][row][0]) = raw_x;
      float xf[8];
      const __nv_bfloat162 *px =
          reinterpret_cast<const __nv_bfloat162 *>(&raw_x);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(px[k]);
        xf[k * 2] = f.x;
        xf[k * 2 + 1] = f.y;
      }
      LoadVec8Float<__nv_bfloat16, false>(dy_ptr + off, dyf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], s_bn[2], s_bn[3]));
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
        const float dm = MaskDwBnActDy<__nv_bfloat16, ActType>(zf[j], s_bn[6],
                                                               s_bn[7], dyf[j]);
        s_dy2 += dm;
        s_dy2_z = fmaf(dm, zf[j] - s_bn[4], s_dy2_z);
      }
    }
    __syncwarp();
  }

  BlockReduceSum2FP32<256>(s_dy2, s_dy2_z);
  if (tid == 0) {
    const float invstd2 = s_bn[5];
    const float scale2 = s_bn[6];
    const float sum_dy2_zhat = s_dy2_z * invstd2;
    if (dw_bn2_ptr != nullptr) {
      dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(sum_dy2_zhat);
    }
    if (db_bn2_ptr != nullptr) {
      db_bn2_ptr[c] = common::cuda::Cast<TWeight>(s_dy2);
    }
    const float mean_dy2 = s_dy2 * inv_M;
    const float k_z = sum_dy2_zhat * inv_M * invstd2;
    s_bn[8] = training ? (-scale2 * k_z) : 0.0f;
    s_bn[9] = training ? (scale2 * (s_bn[4] * k_z - mean_dy2)) : 0.0f;
  }
  __syncthreads();

  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float s_dy1 = 0.0f;
  float s_dy1_x = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += 32) {
    const int32_t n = n0 + im;
    const bool active = (n < N);
    const int64_t off = (static_cast<int64_t>(n) * C + c) * 64 + row * 8;
    float dyf[8];
    if (active) {
      float xf[8];
      LoadVec8Float<__nv_bfloat16, false>(&s_x[n][row][0], xf);
      LoadVec8Float<__nv_bfloat16, true>(dy_ptr + off, dyf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], s_bn[2], s_bn[3]));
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
        const float dm = MaskDwBnActDy<__nv_bfloat16, ActType>(zf[j], s_bn[6],
                                                               s_bn[7], dyf[j]);
        dz[j] = fmaf(s_bn[6], dm, fmaf(s_bn[8], zf[j], s_bn[9]));
      }
      if (dw_dw_ptr != nullptr) {
        AccumDwRow8FromSmem(&smem[im][row][0], &smem[im][row + 1][0],
                            &smem[im][row + 2][0], dz, dw_acc);
      }
    }
    __syncwarp();
    if (need_dy1) {
      if (active) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          smem[im][row + 1][1 + j] = dz[j];
        }
      }
      __syncwarp();
      if (active) {
        float dy1[8], xf[8];
        Conv3x3Row8FromSmem(&smem[im][row][0], &smem[im][row + 1][0],
                            &smem[im][row + 2][0], sw[8], sw[7], sw[6], sw[5],
                            sw[4], sw[3], sw[2], sw[1], sw[0], dy1);
        LoadVec8Float<__nv_bfloat16, false>(&s_x[n][row][0], xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float dm1 =
              MaskDwBnActDy<float, ActType>(xf[j], s_bn[2], s_bn[3], dy1[j]);
          s_dy1 += dm1;
          s_dy1_x = fmaf(dm1, xf[j] - s_bn[0], s_dy1_x);
          dy1[j] = training ? dm1 : (s_bn[2] * dm1);
        }
        if (dx_ptr != nullptr) {
          StoreVec8Float<__nv_bfloat16>(dx_ptr + off, dy1);
        }
      }
      __syncwarp();
    }
  }

  if (need_dy1) {
    BlockReduceSum2FP32<256>(s_dy1, s_dy1_x);
    if (tid == 0) {
      const float invstd1 = s_bn[1];
      const float scale1 = s_bn[2];
      const float sum_dy1_xhat = s_dy1_x * invstd1;
      if (dw_bn1_ptr != nullptr) {
        dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(sum_dy1_xhat);
      }
      if (db_bn1_ptr != nullptr) {
        db_bn1_ptr[c] = common::cuda::Cast<TWeight>(s_dy1);
      }
      const float mean_dy1 = s_dy1 * inv_M;
      const float k_x = sum_dy1_xhat * inv_M * invstd1;
      s_bn[8] = -scale1 * k_x;
      s_bn[9] = scale1 * (s_bn[0] * k_x - mean_dy1);
    }
    __syncthreads();
    if (training && dx_ptr != nullptr) {
      const float scale1 = s_bn[2];
      const float a_x1 = s_bn[8];
      const float b_c1 = s_bn[9];
      for (int32_t n0 = 0; n0 < N; n0 += 32) {
        const int32_t n = n0 + im;
        if (n < N) {
          const int64_t off = (static_cast<int64_t>(n) * C + c) * 64 + row * 8;
          float dm1[8], xf[8], dx[8];
          LoadVec8Float<__nv_bfloat16, false>(dx_ptr + off, dm1);
          LoadVec8Float<__nv_bfloat16, false>(&s_x[n][row][0], xf);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            dx[j] = fmaf(scale1, dm1[j], fmaf(a_x1, xf[j], b_c1));
          }
          StoreVec8Float<__nv_bfloat16>(dx_ptr + off, dx);
        }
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

// Split-N Backward Pass 1: BN2 Stats + Last-Block Finalize (s=1, SIDE in
// {16,32})
template <int SIDE, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedBnDwBnS1P1SplitBwdStatsKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1,
    const float *__restrict__ save_mean2,
    const float *__restrict__ save_invstd2, const T *__restrict__ dy_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c, float *__restrict__ partial_buf,
    int32_t *__restrict__ done_cnt, TWeight *__restrict__ dw_bn2_ptr,
    TWeight *__restrict__ db_bn2_ptr, float *__restrict__ mean_dy2_ptr,
    float *__restrict__ mean_dy2_zhat_ptr) {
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

  const float mean1 = save_mean1[c];
  const float invstd1 = save_invstd1[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float mean2 = save_mean2[c];
  const float invstd2 = save_invstd2[c];
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float s_dy = 0.0f;
  float s_dy_z = 0.0f;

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
        smem[im][row + 1][col0 + 1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], scale1, shift1));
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
        const float dm =
            MaskDwBnActDy<T, ActType>(zf[j], scale2, shift2, dyf[j]);
        s_dy += dm;
        s_dy_z = fmaf(dm, zf[j] - mean2, s_dy_z);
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

  BlockReduceSum2FP32<256>(s_dy, s_dy_z);
  if (blocks_per_c == 1) {
    if (tid == 0) {
      const float f_dy_zhat = s_dy_z * invstd2;
      if (dw_bn2_ptr != nullptr) {
        dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(f_dy_zhat);
      }
      if (db_bn2_ptr != nullptr) {
        db_bn2_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
      }
      const float inv_M =
          1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHW);
      mean_dy2_ptr[c] = s_dy * inv_M;
      mean_dy2_zhat_ptr[c] = f_dy_zhat * inv_M;
    }
    return;
  }

  if (tid == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    __stcg(partial_buf + out_idx, s_dy);
    __stcg(partial_buf + stride + out_idx, s_dy_z * invstd2);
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
    float f_dy_zhat = 0.0f;
    if (tid < blocks_per_c) {
      const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + tid;
      f_dy = __ldcg(partial_buf + idx);
      f_dy_zhat = __ldcg(partial_buf + stride + idx);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      f_dy += __shfl_down_sync(0xffffffffU, f_dy, offset);
      f_dy_zhat += __shfl_down_sync(0xffffffffU, f_dy_zhat, offset);
    }
    if (tid == 0) {
      if (dw_bn2_ptr != nullptr) {
        dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(f_dy_zhat);
      }
      if (db_bn2_ptr != nullptr) {
        db_bn2_ptr[c] = common::cuda::Cast<TWeight>(f_dy);
      }
      const float inv_M =
          1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHW);
      mean_dy2_ptr[c] = f_dy * inv_M;
      mean_dy2_zhat_ptr[c] = f_dy_zhat * inv_M;
    }
  }
}

// Split-N Backward Pass 2: Fused dw_dw + dm1 staging + BN1 Stats + Combined
// Last-Block Atomic Finalize (s=1, SIDE in {16, 32}).
template <int SIDE, typename T, typename TWeight, int ActType,
          bool UseLdcs = false, bool CacheXReg = false>
__global__ __launch_bounds__(256) void FusedBnDwBnS1P1SplitBwdInWeightBn1Kernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1,
    const float *__restrict__ save_mean2,
    const float *__restrict__ save_invstd2,
    const float *__restrict__ mean_dy2_ptr,
    const float *__restrict__ mean_dy2_zhat_ptr, const T *__restrict__ dy_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c, bool training,
    T *__restrict__ dx_ptr, TWeight *__restrict__ dw_dw_ptr,
    TWeight *__restrict__ dw_bn1_ptr, TWeight *__restrict__ db_bn1_ptr,
    float *__restrict__ a_x1_out, float *__restrict__ b_c1_out,
    float *__restrict__ partial_buf, int32_t *__restrict__ done_cnt) {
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

  const float mean1 = save_mean1[c];
  const float invstd1 = save_invstd1[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float mean2 = save_mean2[c];
  const float invstd2 = save_invstd2[c];
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;
  const float mean_dy2 = mean_dy2_ptr[c];
  const float k_z = mean_dy2_zhat_ptr[c] * invstd2;
  const float a_z2 = training ? (-scale2 * k_z) : 0.0f;
  const float b_c2 = training ? (scale2 * (mean2 * k_z - mean_dy2)) : 0.0f;

  const bool need_dy1 =
      (dx_ptr != nullptr || dw_bn1_ptr != nullptr || db_bn1_ptr != nullptr);
  const bool need_bn1_stats = (dw_bn1_ptr != nullptr || db_bn1_ptr != nullptr ||
                               (training && dx_ptr != nullptr));

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float s_dy1 = 0.0f;
  float s_dy1_x = 0.0f;

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < n_end);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * L::kHW + row * SIDE + col0;
    float dyf[8];
    uint4 x_raw = make_uint4(0U, 0U, 0U, 0U);
    if (active) {
      float xf[8];
      if constexpr (CacheXReg && std::is_same_v<T, __nv_bfloat16>) {
        x_raw = *reinterpret_cast<const uint4 *>(x_ptr + off);
        const __nv_bfloat162 *p =
            reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(p[k]);
          xf[k * 2] = f.x;
          xf[k * 2 + 1] = f.y;
        }
      } else {
        LoadVec8Float<T, false>(x_ptr + off, xf);
      }
      LoadVec8Float<T, UseLdcs>(dy_ptr + off, dyf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(xf[j], scale1, shift1));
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
        const float dm =
            MaskDwBnActDy<T, ActType>(zf[j], scale2, shift2, dyf[j]);
        dz[j] = fmaf(scale2, dm, fmaf(a_z2, zf[j], b_c2));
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

    if (need_dy1) {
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
        float dy1[8], xf[8];
        Conv3x3Row8FromSmem(&smem[im][row][col0], &smem[im][row + 1][col0],
                            &smem[im][row + 2][col0], w8, w7, w6, w5, w4, w3,
                            w2, w1, w0, dy1);
        if constexpr (CacheXReg && std::is_same_v<T, __nv_bfloat16>) {
          const __nv_bfloat162 *p =
              reinterpret_cast<const __nv_bfloat162 *>(&x_raw);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p[k]);
            xf[k * 2] = f.x;
            xf[k * 2 + 1] = f.y;
          }
        } else {
          LoadVec8Float<T, false>(x_ptr + off, xf);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float dm1 =
              MaskDwBnActDy<float, ActType>(xf[j], scale1, shift1, dy1[j]);
          s_dy1 += dm1;
          s_dy1_x = fmaf(dm1, xf[j] - mean1, s_dy1_x);
          dy1[j] = training ? dm1 : (scale1 * dm1);
        }
        if (dx_ptr != nullptr) {
          StoreVec8Float<T>(dx_ptr + off, dy1);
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
  }

  if (dw_dw_ptr == nullptr && !need_bn1_stats) {
    return;
  }

  // Combined reduction for both BN1 stats and dw_dw[9]
  if (need_bn1_stats) {
    BlockReduceSum2FP32<256>(s_dy1, s_dy1_x);
  }
  float dw_sum = 0.0f;
  if (dw_dw_ptr != nullptr) {
    dw_sum = BlockReduce9Elem<256>(dw_acc);
  }

  if (blocks_per_c == 1) {
    if (need_bn1_stats && tid == 0) {
      const float sum_dy1_xhat = s_dy1_x * invstd1;
      if (dw_bn1_ptr != nullptr) {
        dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(sum_dy1_xhat);
      }
      if (db_bn1_ptr != nullptr) {
        db_bn1_ptr[c] = common::cuda::Cast<TWeight>(s_dy1);
      }
      if (a_x1_out != nullptr && b_c1_out != nullptr) {
        const float inv_M =
            1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHW);
        const float mean_dy1 = s_dy1 * inv_M;
        const float k_x = sum_dy1_xhat * inv_M * invstd1;
        a_x1_out[c] = training ? (-scale1 * k_x) : 0.0f;
        b_c1_out[c] = training ? (scale1 * (mean1 * k_x - mean_dy1)) : 0.0f;
      }
    }
    if (dw_dw_ptr != nullptr && tid < 9) {
      dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TWeight>(dw_sum);
    }
    return;
  }

  const int64_t dw_total_elems = static_cast<int64_t>(C) * blocks_per_c * 9;
  const int64_t bn1_stride = static_cast<int64_t>(C) * blocks_per_c;
  float *partial_dw = partial_buf;
  float *partial_bn1 = partial_buf + dw_total_elems;

  if (dw_dw_ptr != nullptr && tid < 9) {
    __stcg(partial_dw + (static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid,
           dw_sum);
  }
  if (need_bn1_stats && tid == 0) {
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    __stcg(partial_bn1 + out_idx, s_dy1);
    __stcg(partial_bn1 + bn1_stride + out_idx, s_dy1_x * invstd1);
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

  if (s_is_last != 0) {
    if (need_bn1_stats && tid < 32) {
      float f_dy = 0.0f;
      float f_dy_xhat = 0.0f;
      if (tid < blocks_per_c) {
        const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + tid;
        f_dy = __ldcg(partial_bn1 + idx);
        f_dy_xhat = __ldcg(partial_bn1 + bn1_stride + idx);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        f_dy += __shfl_down_sync(0xffffffffU, f_dy, offset);
        f_dy_xhat += __shfl_down_sync(0xffffffffU, f_dy_xhat, offset);
      }
      if (tid == 0) {
        if (dw_bn1_ptr != nullptr) {
          dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(f_dy_xhat);
        }
        if (db_bn1_ptr != nullptr) {
          db_bn1_ptr[c] = common::cuda::Cast<TWeight>(f_dy);
        }
        if (a_x1_out != nullptr && b_c1_out != nullptr) {
          const float inv_M =
              1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHW);
          const float mean_dy1 = f_dy * inv_M;
          const float k_x = f_dy_xhat * inv_M * invstd1;
          a_x1_out[c] = training ? (-scale1 * k_x) : 0.0f;
          b_c1_out[c] = training ? (scale1 * (mean1 * k_x - mean_dy1)) : 0.0f;
        }
      }
    }
    if (dw_dw_ptr != nullptr && tid < 9) {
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

// 4.3 s=2, p=1, SIDE_IN in {8, 16, 32} (SIDE_OUT = SIDE_IN / 2)
template <int SIDE_IN, typename T, int ActType, bool UseLdcs = false>
__device__ __forceinline__ void LoadS2P1TileWithBnActToSmem(
    const T *__restrict__ x_ptr,
    T (&sx)[S2P1Layout<SIDE_IN, T>::kImgsPerIter][S2P1Layout<SIDE_IN, T>::kPadH]
           [S2P1Layout<SIDE_IN, T>::kPadW],
    int32_t n0, int32_t n_end, int32_t c, int32_t C, int32_t tid, float scale1,
    float shift1) {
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
        const __nv_bfloat162 *p =
            reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(p[k]);
          const float y0 =
              ApplyDwBnActFwdFloat<ActType>(fmaf(f.x, scale1, shift1));
          const float y1 =
              ApplyDwBnActFwdFloat<ActType>(fmaf(f.y, scale1, shift1));
          sx[im][y + 1][x0 + 1 + k * 2] = common::cuda::Cast<T>(y0);
          sx[im][y + 1][x0 + 2 + k * 2] = common::cuda::Cast<T>(y1);
        }
      } else {
        const float4 *p4 = reinterpret_cast<const float4 *>(src);
        const float4 v = UseLdcs ? __ldcs(p4) : *p4;
        sx[im][y + 1][x0 + 1] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(v.x, scale1, shift1));
        sx[im][y + 1][x0 + 2] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(v.y, scale1, shift1));
        sx[im][y + 1][x0 + 3] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(v.z, scale1, shift1));
        sx[im][y + 1][x0 + 4] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(v.w, scale1, shift1));
      }
    }
  }
}

template <int SIDE_IN, typename T, int ActType>
__device__ __forceinline__ void AccumAndStageS2P1Dm1FromSdz(
    const float (&sdz)[S2P1Layout<SIDE_IN, T>::kImgsPerIter]
                      [S2P1Layout<SIDE_IN, T>::kSideOut + 1]
                      [S2P1Layout<SIDE_IN, T>::kSideOut + 1],
    const T *__restrict__ x_ptr, int32_t out_im, int32_t n, int32_t c,
    int32_t C, int32_t oh, int32_t ow0, float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7, float w8, float mean1, float scale1,
    float shift1, bool training, T *__restrict__ dx_ptr, float &s_dy1,
    float &s_dy1_x) {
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
  const int64_t base_off = (static_cast<int64_t>(n) * C + c) * L::kHWIn +
                           (oh * 2) * SIDE_IN + (ow0 * 2);
  float x0[8], x1[8];
  LoadVec8Float<T, false>(x_ptr + base_off, x0);
  LoadVec8Float<T, false>(x_ptr + base_off + SIDE_IN, x1);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float dm0 = MaskDwBnActDy<T, ActType>(x0[j], scale1, shift1, out0[j]);
    s_dy1 += dm0;
    s_dy1_x = fmaf(dm0, x0[j] - mean1, s_dy1_x);
    out0[j] = training ? dm0 : (scale1 * dm0);
    const float dm1 = MaskDwBnActDy<T, ActType>(x1[j], scale1, shift1, out1[j]);
    s_dy1 += dm1;
    s_dy1_x = fmaf(dm1, x1[j] - mean1, s_dy1_x);
    out1[j] = training ? dm1 : (scale1 * dm1);
  }
  if (dx_ptr != nullptr) {
    StoreVec8Float<T>(dx_ptr + base_off, out0);
    StoreVec8Float<T>(dx_ptr + base_off + SIDE_IN, out1);
  }
}

// Single-pass register-cached Forward for s=2, SIDE_IN=8 -> 4, N <= 128.
// Loads x ONCE into 32 registers, computes BN1 + y1 + DW3x3 + BN2 + y2!
template <typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedBnDwBnS2P1Reg8x8ForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, int32_t N, int32_t C, double inv_M1,
    double inv_M1_unbiased, double inv_M2, double inv_M2_unbiased,
    float *__restrict__ save_mean1, float *__restrict__ save_invstd1,
    float *__restrict__ running_mean1, float *__restrict__ running_var1,
    int64_t *__restrict__ num_batches_tracked1, float *__restrict__ save_mean2,
    float *__restrict__ save_invstd2, float *__restrict__ running_mean2,
    float *__restrict__ running_var2,
    int64_t *__restrict__ num_batches_tracked2, T *__restrict__ y_ptr,
    float momentum1, float eps1, float momentum2, float eps2) {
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
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;

  // Load x ONCE into 32 registers (2 iters x 2 rows x 8 cols)
  float x_reg[2][2][8];
  float local_sum1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int32_t n = it * 64 + out_im;
    if (n < N) {
      const int64_t off = (static_cast<int64_t>(n) * C + c) * 64 + (oh * 2) * 8;
      LoadVec8Float<T>(x_ptr + off, x_reg[it][0]);
      LoadVec8Float<T>(x_ptr + off + 8, x_reg[it][1]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        local_sum1 += x_reg[it][0][j] + x_reg[it][1][j];
      }
    }
  }
  BlockReduceSum1FP32<256>(local_sum1);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum1) * inv_M1);
  }
  __syncthreads();
  const float mean1 = s_bcast[0];

  float local_sq1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    if (it * 64 + out_im < N) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d0 = x_reg[it][0][j] - mean1;
        const float d1 = x_reg[it][1][j] - mean1;
        local_sq1 = fmaf(d0, d0, local_sq1);
        local_sq1 = fmaf(d1, d1, local_sq1);
      }
    }
  }
  BlockReduceSum1FP32<256>(local_sq1);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq1);
    const float var1 = static_cast<float>(m2 * inv_M1);
    const float invstd1 = 1.0f / sqrtf(var1 + eps1);
    save_mean1[c] = mean1;
    save_invstd1[c] = invstd1;
    if (running_mean1 != nullptr && running_var1 != nullptr) {
      const float unbiased_var1 = static_cast<float>(m2 * inv_M1_unbiased);
      running_mean1[c] =
          (1.0f - momentum1) * running_mean1[c] + momentum1 * mean1;
      running_var1[c] =
          (1.0f - momentum1) * running_var1[c] + momentum1 * unbiased_var1;
    }
    if (c == 0 && num_batches_tracked1 != nullptr) {
      *num_batches_tracked1 += 1;
    }
    const float sc = gamma1 * invstd1;
    s_bcast[0] = sc;
    s_bcast[1] = beta1 - mean1 * sc;
  }
  __syncthreads();
  const float scale1 = s_bcast[0];
  const float shift1 = s_bcast[1];

  // Inline y1 -> sx -> Conv3x3S2 -> z_reg[2][4]
  float z_reg[2][4];
  float local_sum2 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int32_t n0 = it * 64;
    if (n0 < N) {
      if (n0 + out_im < N) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sx[out_im][oh * 2 + 1][1 + j] =
              common::cuda::Cast<T>(ApplyDwBnActFwdFloat<ActType>(
                  fmaf(x_reg[it][0][j], scale1, shift1)));
          sx[out_im][oh * 2 + 2][1 + j] =
              common::cuda::Cast<T>(ApplyDwBnActFwdFloat<ActType>(
                  fmaf(x_reg[it][1][j], scale1, shift1)));
        }
      }
      __syncthreads();
      if (n0 + out_im < N) {
        Conv3x3S2Row4FromSmem(&sx[out_im][oh * 2][0],
                              &sx[out_im][oh * 2 + 1][0],
                              &sx[out_im][oh * 2 + 2][0], w0, w1, w2, w3, w4,
                              w5, w6, w7, w8, z_reg[it]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          local_sum2 += z_reg[it][j];
        }
      }
      if (it == 0 && 64 < N) {
        __syncthreads();
      }
    }
  }

  BlockReduceSum1FP32<256>(local_sum2);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum2) * inv_M2);
  }
  __syncthreads();
  const float mean2 = s_bcast[0];

  float local_sq2 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    if (it * 64 + out_im < N) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float d = z_reg[it][j] - mean2;
        local_sq2 = fmaf(d, d, local_sq2);
      }
    }
  }
  BlockReduceSum1FP32<256>(local_sq2);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq2);
    const float var2 = static_cast<float>(m2 * inv_M2);
    const float invstd2 = 1.0f / sqrtf(var2 + eps2);
    save_mean2[c] = mean2;
    save_invstd2[c] = invstd2;
    if (running_mean2 != nullptr && running_var2 != nullptr) {
      const float unbiased_var2 = static_cast<float>(m2 * inv_M2_unbiased);
      running_mean2[c] =
          (1.0f - momentum2) * running_mean2[c] + momentum2 * mean2;
      running_var2[c] =
          (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var2;
    }
    if (c == 0 && num_batches_tracked2 != nullptr) {
      *num_batches_tracked2 += 1;
    }
    const float sc = gamma2 * invstd2;
    s_bcast[0] = sc;
    s_bcast[1] = beta2 - mean2 * sc;
  }
  __syncthreads();
  const float scale2 = s_bcast[0];
  const float shift2 = s_bcast[1];

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int32_t n = it * 64 + out_im;
    if (n < N) {
      float yf[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        yf[j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(z_reg[it][j], scale2, shift2));
      }
      StoreVec4Float<T>(y_ptr + (static_cast<int64_t>(n) * C + c) * 16 + oh * 4,
                        yf);
    }
  }
}

// V26-3: 512-thread Single-pass Reg8x8 Forward for s=2, SIDE_IN=8->4, BF16,
// 128 < N <= 256 (1 DRAM read, 1 Conv3x3, 1 DRAM write, 28KB SMEM, STACK:0!).
template <typename TWeight, int ActType>
__global__
__launch_bounds__(512, 2) void FusedBnDwBnS2P1Reg8x8Forward512Bf16Kernel(
    const __nv_bfloat16 *__restrict__ x_ptr,
    const TWeight *__restrict__ dw_w_ptr, const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, int32_t N, int32_t C, double inv_M1,
    double inv_M1_unbiased, double inv_M2, double inv_M2_unbiased,
    float *__restrict__ save_mean1, float *__restrict__ save_invstd1,
    float *__restrict__ running_mean1, float *__restrict__ running_var1,
    int64_t *__restrict__ num_batches_tracked1, float *__restrict__ save_mean2,
    float *__restrict__ save_invstd2, float *__restrict__ running_mean2,
    float *__restrict__ running_var2,
    int64_t *__restrict__ num_batches_tracked2,
    __nv_bfloat16 *__restrict__ y_ptr, float momentum1, float eps1,
    float momentum2, float eps2) {
  __shared__ __nv_bfloat16 sx[128][10][11];
  __shared__ float s_bcast[2];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t out_im = tid >> 2;  // 0..127
  const int32_t oh = tid & 3;       // 0..3

  const __nv_bfloat16 zero_bf16 = common::cuda::Cast<__nv_bfloat16>(0.0f);
  if (oh == 0) {
#pragma unroll
    for (int col = 0; col < 10; ++col) {
      sx[out_im][0][col] = zero_bf16;
      sx[out_im][9][col] = zero_bf16;
    }
  }
  sx[out_im][oh * 2 + 1][0] = zero_bf16;
  sx[out_im][oh * 2 + 1][9] = zero_bf16;
  sx[out_im][oh * 2 + 2][0] = zero_bf16;
  sx[out_im][oh * 2 + 2][9] = zero_bf16;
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
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;

  float x_reg[2][2][8];
  float local_sum1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int32_t n = it * 128 + out_im;
    if (n < N) {
      const int64_t off = (static_cast<int64_t>(n) * C + c) * 64 + (oh * 2) * 8;
      LoadVec8Float<__nv_bfloat16>(x_ptr + off, x_reg[it][0]);
      LoadVec8Float<__nv_bfloat16>(x_ptr + off + 8, x_reg[it][1]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        local_sum1 += x_reg[it][0][j] + x_reg[it][1][j];
      }
    }
  }
  BlockReduceSum1FP32<512>(local_sum1);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum1) * inv_M1);
  }
  __syncthreads();
  const float mean1 = s_bcast[0];

  float local_sq1 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    if (it * 128 + out_im < N) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d0 = x_reg[it][0][j] - mean1;
        const float d1 = x_reg[it][1][j] - mean1;
        local_sq1 = fmaf(d0, d0, local_sq1);
        local_sq1 = fmaf(d1, d1, local_sq1);
      }
    }
  }
  BlockReduceSum1FP32<512>(local_sq1);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq1);
    const float var1 = static_cast<float>(m2 * inv_M1);
    const float invstd1 = 1.0f / sqrtf(var1 + eps1);
    save_mean1[c] = mean1;
    save_invstd1[c] = invstd1;
    if (running_mean1 != nullptr && running_var1 != nullptr) {
      const float unbiased_var1 = static_cast<float>(m2 * inv_M1_unbiased);
      running_mean1[c] =
          (1.0f - momentum1) * running_mean1[c] + momentum1 * mean1;
      running_var1[c] =
          (1.0f - momentum1) * running_var1[c] + momentum1 * unbiased_var1;
    }
    if (c == 0 && num_batches_tracked1 != nullptr) {
      *num_batches_tracked1 += 1;
    }
    const float sc = gamma1 * invstd1;
    s_bcast[0] = sc;
    s_bcast[1] = beta1 - mean1 * sc;
  }
  __syncthreads();
  const float scale1 = s_bcast[0];
  const float shift1 = s_bcast[1];

  float z_reg[2][4];
  float local_sum2 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int32_t n0 = it * 128;
    if (n0 < N) {
      if (n0 + out_im < N) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sx[out_im][oh * 2 + 1][1 + j] =
              common::cuda::Cast<__nv_bfloat16>(ApplyDwBnActFwdFloat<ActType>(
                  fmaf(x_reg[it][0][j], scale1, shift1)));
          sx[out_im][oh * 2 + 2][1 + j] =
              common::cuda::Cast<__nv_bfloat16>(ApplyDwBnActFwdFloat<ActType>(
                  fmaf(x_reg[it][1][j], scale1, shift1)));
        }
      }
      __syncwarp();
      if (n0 + out_im < N) {
        Conv3x3S2Row4FromSmem(&sx[out_im][oh * 2][0],
                              &sx[out_im][oh * 2 + 1][0],
                              &sx[out_im][oh * 2 + 2][0], w0, w1, w2, w3, w4,
                              w5, w6, w7, w8, z_reg[it]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          local_sum2 += z_reg[it][j];
        }
      }
      if (it == 0 && 128 < N) {
        __syncwarp();
      }
    }
  }

  BlockReduceSum1FP32<512>(local_sum2);
  if (tid == 0) {
    s_bcast[0] = static_cast<float>(static_cast<double>(local_sum2) * inv_M2);
  }
  __syncthreads();
  const float mean2 = s_bcast[0];

  float local_sq2 = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    if (it * 128 + out_im < N) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float d = z_reg[it][j] - mean2;
        local_sq2 = fmaf(d, d, local_sq2);
      }
    }
  }
  BlockReduceSum1FP32<512>(local_sq2);
  if (tid == 0) {
    const double m2 = static_cast<double>(local_sq2);
    const float var2 = static_cast<float>(m2 * inv_M2);
    const float invstd2 = 1.0f / sqrtf(var2 + eps2);
    save_mean2[c] = mean2;
    save_invstd2[c] = invstd2;
    if (running_mean2 != nullptr && running_var2 != nullptr) {
      const float unbiased_var2 = static_cast<float>(m2 * inv_M2_unbiased);
      running_mean2[c] =
          (1.0f - momentum2) * running_mean2[c] + momentum2 * mean2;
      running_var2[c] =
          (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var2;
    }
    if (c == 0 && num_batches_tracked2 != nullptr) {
      *num_batches_tracked2 += 1;
    }
    const float sc = gamma2 * invstd2;
    s_bcast[0] = sc;
    s_bcast[1] = beta2 - mean2 * sc;
  }
  __syncthreads();
  const float scale2 = s_bcast[0];
  const float shift2 = s_bcast[1];

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int32_t n = it * 128 + out_im;
    if (n < N) {
      float yf[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        yf[j] =
            ApplyDwBnActFwdFloat<ActType>(fmaf(z_reg[it][j], scale2, shift2));
      }
      StoreVec4Float<__nv_bfloat16>(
          y_ptr + (static_cast<int64_t>(n) * C + c) * 16 + oh * 4, yf);
    }
  }
}

// Single-pass L2-recompute Forward for s=2, SIDE_IN in {8, 16}, blocks_per_c==1
template <int SIDE_IN, typename T, typename TWeight, int ActType,
          int MinBlocks = 2>
__global__
__launch_bounds__(256, MinBlocks) void FusedBnDwBnS2P1SinglePassForwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, int32_t N, int32_t C, double inv_M1,
    double inv_M1_unbiased, double inv_M2, double inv_M2_unbiased,
    float *__restrict__ save_mean1, float *__restrict__ save_invstd1,
    float *__restrict__ running_mean1, float *__restrict__ running_var1,
    int64_t *__restrict__ num_batches_tracked1, float *__restrict__ save_mean2,
    float *__restrict__ save_invstd2, float *__restrict__ running_mean2,
    float *__restrict__ running_var2,
    int64_t *__restrict__ num_batches_tracked2, T *__restrict__ y_ptr,
    float momentum1, float eps1, float momentum2, float eps2) {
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
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;

  // Pass 1: BN1 stats over x (coalesced Vec8)
  constexpr int kVecsPerImg = L::kHWIn / 8;
  constexpr int kImgsPerIter1 = 256 / kVecsPerImg;
  const int32_t im1 = tid / kVecsPerImg;
  const int32_t elem0 = (tid & (kVecsPerImg - 1)) * 8;
  const float shift_x =
      common::cuda::Cast<float>(x_ptr[static_cast<int64_t>(c) * L::kHWIn]);
  float sum1 = 0.0f;
  float sq_sum1 = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += kImgsPerIter1) {
    const int32_t n = n0 + im1;
    if (n < N) {
      float xf[8];
      LoadVec8Float<T>(
          x_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWIn + elem0, xf);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = xf[j] - shift_x;
        sum1 += d;
        sq_sum1 = fmaf(d, d, sq_sum1);
      }
    }
  }
  BlockReduceSum2FP32<256>(sum1, sq_sum1);
  if (tid == 0) {
    const double d_sum = static_cast<double>(sum1);
    const double d_sq = static_cast<double>(sq_sum1);
    const double delta_mean = d_sum * inv_M1;
    const float mean1 =
        static_cast<float>(static_cast<double>(shift_x) + delta_mean);
    const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
    const float var1 = static_cast<float>(m2 * inv_M1);
    const float invstd1 = 1.0f / sqrtf(var1 + eps1);
    save_mean1[c] = mean1;
    save_invstd1[c] = invstd1;
    if (running_mean1 != nullptr && running_var1 != nullptr) {
      const float unbiased_var1 = static_cast<float>(m2 * inv_M1_unbiased);
      running_mean1[c] =
          (1.0f - momentum1) * running_mean1[c] + momentum1 * mean1;
      running_var1[c] =
          (1.0f - momentum1) * running_var1[c] + momentum1 * unbiased_var1;
    }
    if (c == 0 && num_batches_tracked1 != nullptr) {
      *num_batches_tracked1 += 1;
    }
    const float sc = gamma1 * invstd1;
    s_bcast[0] = sc;
    s_bcast[1] = beta1 - mean1 * sc;
  }
  __syncthreads();
  const float scale1 = s_bcast[0];
  const float shift1 = s_bcast[1];

  // Pass 2: inline y1 -> sx -> z2 -> BN2 stats
  const float shift_z = ComputeOriginShiftValWithBnAct<T, ActType, true>(
      x_ptr, c, SIDE_IN, scale1, shift1, w4, w5, w7, w8);
  float sum2 = 0.0f;
  float sq_sum2 = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    LoadS2P1TileWithBnActToSmem<SIDE_IN, T, ActType>(x_ptr, sx, n0, N, c, C,
                                                     tid, scale1, shift1);
    __syncthreads();
    if (n0 + out_im < N) {
      float zf[4];
      Conv3x3S2Row4FromSmem(&sx[out_im][oh * 2][ow0 * 2],
                            &sx[out_im][oh * 2 + 1][ow0 * 2],
                            &sx[out_im][oh * 2 + 2][ow0 * 2], w0, w1, w2, w3,
                            w4, w5, w6, w7, w8, zf);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float d = zf[j] - shift_z;
        sum2 += d;
        sq_sum2 = fmaf(d, d, sq_sum2);
      }
    }
    __syncthreads();
  }

  BlockReduceSum2FP32<256>(sum2, sq_sum2);
  if (tid == 0) {
    const double d_sum = static_cast<double>(sum2);
    const double d_sq = static_cast<double>(sq_sum2);
    const double delta_mean = d_sum * inv_M2;
    const float mean2 =
        static_cast<float>(static_cast<double>(shift_z) + delta_mean);
    const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
    const float var2 = static_cast<float>(m2 * inv_M2);
    const float invstd2 = 1.0f / sqrtf(var2 + eps2);
    save_mean2[c] = mean2;
    save_invstd2[c] = invstd2;
    if (running_mean2 != nullptr && running_var2 != nullptr) {
      const float unbiased_var2 = static_cast<float>(m2 * inv_M2_unbiased);
      running_mean2[c] =
          (1.0f - momentum2) * running_mean2[c] + momentum2 * mean2;
      running_var2[c] =
          (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var2;
    }
    if (c == 0 && num_batches_tracked2 != nullptr) {
      *num_batches_tracked2 += 1;
    }
    const float sc = gamma2 * invstd2;
    s_bcast[0] = sc;
    s_bcast[1] = beta2 - mean2 * sc;
  }
  __syncthreads();
  const float scale2 = s_bcast[0];
  const float shift2 = s_bcast[1];

  // Pass 3: inline y1 -> sx -> z2 -> y2
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    LoadS2P1TileWithBnActToSmem<SIDE_IN, T, ActType>(x_ptr, sx, n0, N, c, C,
                                                     tid, scale1, shift1);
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
        zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale2, shift2));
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

// Split-N Forward Pass 2 for s=2, SIDE_IN in {16, 32}
template <int SIDE_IN, typename T, typename TWeight, int ActType>
__global__ __launch_bounds__(256) void FusedBnDwBnS2P1SplitStatsKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1, int32_t N, int32_t C,
    int32_t blocks_per_c, float *__restrict__ partial_buf,
    int32_t *__restrict__ done_cnt, double inv_M2, double inv_M2_unbiased,
    float *__restrict__ save_mean2, float *__restrict__ save_invstd2,
    float *__restrict__ running_mean2, float *__restrict__ running_var2,
    int64_t *__restrict__ num_batches_tracked2, float momentum2, float eps2) {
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

  const float mean1 = save_mean1[c];
  const float invstd1 = save_invstd1[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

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
  const float shift_val = ComputeOriginShiftValWithBnAct<T, ActType, true>(
      x_ptr, c, SIDE_IN, scale1, shift1, w4, w5, w7, w8);

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float sum = 0.0f;
  float sq_sum = 0.0f;

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    LoadS2P1TileWithBnActToSmem<SIDE_IN, T, ActType>(x_ptr, sx, n0, n_end, c, C,
                                                     tid, scale1, shift1);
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
  if (blocks_per_c == 1) {
    if (tid == 0) {
      const double d_sum = static_cast<double>(sum);
      const double d_sq = static_cast<double>(sq_sum);
      const double delta_mean = d_sum * inv_M2;
      const float mean =
          static_cast<float>(static_cast<double>(shift_val) + delta_mean);
      const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
      const float var = static_cast<float>(m2 * inv_M2);
      const float invstd = 1.0f / sqrtf(var + eps2);
      save_mean2[c] = mean;
      save_invstd2[c] = invstd;
      if (running_mean2 != nullptr && running_var2 != nullptr) {
        const float unbiased_var = static_cast<float>(m2 * inv_M2_unbiased);
        running_mean2[c] =
            (1.0f - momentum2) * running_mean2[c] + momentum2 * mean;
        running_var2[c] =
            (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var;
      }
      if (c == 0 && num_batches_tracked2 != nullptr) {
        *num_batches_tracked2 += 1;
      }
    }
    return;
  }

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
      const double delta_mean = d_sum * inv_M2;
      const float mean =
          static_cast<float>(static_cast<double>(shift_val) + delta_mean);
      const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
      const float var = static_cast<float>(m2 * inv_M2);
      const float invstd = 1.0f / sqrtf(var + eps2);
      save_mean2[c] = mean;
      save_invstd2[c] = invstd;
      if (running_mean2 != nullptr && running_var2 != nullptr) {
        const float unbiased_var = static_cast<float>(m2 * inv_M2_unbiased);
        running_mean2[c] =
            (1.0f - momentum2) * running_mean2[c] + momentum2 * mean;
        running_var2[c] =
            (1.0f - momentum2) * running_var2[c] + momentum2 * unbiased_var;
      }
      if (c == 0 && num_batches_tracked2 != nullptr) {
        *num_batches_tracked2 += 1;
      }
    }
  }
}

// Forward Apply (and 1-kernel Eval mode) for s=2, SIDE_IN in {8, 16, 32}
template <int SIDE_IN, typename T, typename TWeight, int ActType, bool EvalMode,
          bool UseLdcs = false>
__global__ __launch_bounds__(256) void FusedBnDwBnS2P1ApplyKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ mean1_in,
    const float *__restrict__ var_or_inv1_in,
    float *__restrict__ save_mean1_out, float *__restrict__ save_invstd1_out,
    const float *__restrict__ mean2_in,
    const float *__restrict__ var_or_inv2_in,
    float *__restrict__ save_mean2_out, float *__restrict__ save_invstd2_out,
    T *__restrict__ y_ptr, int32_t N, int32_t C, float eps1, float eps2) {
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
  const float mean1 = mean1_in[c];
  const float invstd1 =
      EvalMode ? (1.0f / sqrtf(var_or_inv1_in[c] + eps1)) : var_or_inv1_in[c];
  const float mean2 = mean2_in[c];
  const float invstd2 =
      EvalMode ? (1.0f / sqrtf(var_or_inv2_in[c] + eps2)) : var_or_inv2_in[c];
  if constexpr (EvalMode) {
    if (blockIdx.y == 0 && tid == 0) {
      save_mean1_out[c] = mean1;
      save_invstd1_out[c] = invstd1;
      save_mean2_out[c] = mean2;
      save_invstd2_out[c] = invstd2;
    }
  }
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;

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
  LoadS2P1TileWithBnActToSmem<SIDE_IN, T, ActType, UseLdcs>(
      x_ptr, sx, n_base, N, c, C, tid, scale1, shift1);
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
    zf[j] = ApplyDwBnActFwdFloat<ActType>(fmaf(zf[j], scale2, shift2));
  }
  StoreVec4Float<T>(y_ptr + (static_cast<int64_t>(n) * C + c) * L::kHWOut +
                        oh * L::kSideOut + ow0,
                    zf);
}

// Single-pass Backward for s=2, SIDE_IN in {8, 16}, blocks_per_c == 1.
template <int SIDE_IN, typename T, typename TWeight, int ActType,
          bool UseLdcs = false>
__global__
__launch_bounds__(256, 3) void FusedBnDwBnS2P1SinglePassBackwardKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1,
    const float *__restrict__ save_mean2,
    const float *__restrict__ save_invstd2, const T *__restrict__ dy_ptr,
    int32_t N, int32_t C, bool training, T *__restrict__ dx_ptr,
    TWeight *__restrict__ dw_dw_ptr, TWeight *__restrict__ dw_bn1_ptr,
    TWeight *__restrict__ db_bn1_ptr, TWeight *__restrict__ dw_bn2_ptr,
    TWeight *__restrict__ db_bn2_ptr) {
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

  const float mean1 = save_mean1[c];
  const float invstd1 = save_invstd1[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float mean2 = save_mean2[c];
  const float invstd2 = save_invstd2[c];
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;
  const float inv_M1 =
      1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHWIn);
  const float inv_M2 =
      1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHWOut);
  const bool need_dy1 =
      (dx_ptr != nullptr || dw_bn1_ptr != nullptr || db_bn1_ptr != nullptr);

  // Pass A: BN2 stats
  ZeroS2P1Halo<SIDE_IN, T>(sm.sx, tid);
  __syncthreads();
  float s_dy2 = 0.0f;
  float s_dy2_z = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    LoadS2P1TileWithBnActToSmem<SIDE_IN, T, ActType, false>(
        x_ptr, sm.sx, n0, N, c, C, tid, scale1, shift1);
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
        const float dm =
            MaskDwBnActDy<T, ActType>(zf[j], scale2, shift2, dyf[j]);
        s_dy2 += dm;
        s_dy2_z = fmaf(dm, zf[j] - mean2, s_dy2_z);
      }
    }
    __syncthreads();
  }

  BlockReduceSum2FP32<256>(s_dy2, s_dy2_z);
  if (tid == 0) {
    const float sum_dy2_zhat = s_dy2_z * invstd2;
    if (dw_bn2_ptr != nullptr) {
      dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(sum_dy2_zhat);
    }
    if (db_bn2_ptr != nullptr) {
      db_bn2_ptr[c] = common::cuda::Cast<TWeight>(s_dy2);
    }
    const float mean_dy2 = s_dy2 * inv_M2;
    const float k_z = sum_dy2_zhat * inv_M2 * invstd2;
    s_bcast[0] = training ? (-scale2 * k_z) : 0.0f;
    s_bcast[1] = training ? (scale2 * (mean2 * k_z - mean_dy2)) : 0.0f;
  }
  __syncthreads();
  const float a_z2 = s_bcast[0];
  const float b_c2 = s_bcast[1];

  // Pass B: fused dw_dw + dm1 staging + BN1 stats
  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float s_dy1 = 0.0f;
  float s_dy1_x = 0.0f;
  for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
    if (need_dy1 && n0 > 0) {
      ZeroS2P1Halo<SIDE_IN, T>(sm.sx, tid);
    }
    LoadS2P1TileWithBnActToSmem<SIDE_IN, T, ActType, false>(
        x_ptr, sm.sx, n0, N, c, C, tid, scale1, shift1);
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
        const float dm =
            MaskDwBnActDy<T, ActType>(zf[j], scale2, shift2, dyf[j]);
        dz[j] = fmaf(scale2, dm, fmaf(a_z2, zf[j], b_c2));
      }
      if (dw_dw_ptr != nullptr) {
        AccumDwS2Row4FromSmem(&sm.sx[out_im][oh * 2][ow0 * 2],
                              &sm.sx[out_im][oh * 2 + 1][ow0 * 2],
                              &sm.sx[out_im][oh * 2 + 2][ow0 * 2], dz, dw_acc);
      }
    }
    __syncthreads();
    if (need_dy1) {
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
        AccumAndStageS2P1Dm1FromSdz<SIDE_IN, T, ActType>(
            sm.sdz, x_ptr, out_im, n, c, C, oh, ow0, sw[0], sw[1], sw[2], sw[3],
            sw[4], sw[5], sw[6], sw[7], sw[8], mean1, scale1, shift1, training,
            dx_ptr, s_dy1, s_dy1_x);
      }
      if (n0 + L::kImgsPerIter < N) {
        __syncthreads();
      }
    }
  }

  // BN1 Reduce + Pass C (in-place dx finalize inside the same CTA!)
  if (need_dy1) {
    BlockReduceSum2FP32<256>(s_dy1, s_dy1_x);
    if (tid == 0) {
      const float sum_dy1_xhat = s_dy1_x * invstd1;
      if (dw_bn1_ptr != nullptr) {
        dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(sum_dy1_xhat);
      }
      if (db_bn1_ptr != nullptr) {
        db_bn1_ptr[c] = common::cuda::Cast<TWeight>(s_dy1);
      }
      const float mean_dy1 = s_dy1 * inv_M1;
      const float k_x = sum_dy1_xhat * inv_M1 * invstd1;
      s_bcast[0] = -scale1 * k_x;
      s_bcast[1] = scale1 * (mean1 * k_x - mean_dy1);
    }
    __syncthreads();
    if (training && dx_ptr != nullptr) {
      const float a_x1 = s_bcast[0];
      const float b_c1 = s_bcast[1];
      for (int32_t n0 = 0; n0 < N; n0 += L::kImgsPerIter) {
        const int32_t n = n0 + out_im;
        if (n < N) {
          const int64_t base_off =
              (static_cast<int64_t>(n) * C + c) * L::kHWIn +
              (oh * 2) * SIDE_IN + (ow0 * 2);
          float dm0[8], dm1[8], x0[8], x1[8], dx0[8], dx1[8];
          LoadVec8Float<T, false>(dx_ptr + base_off, dm0);
          LoadVec8Float<T, false>(dx_ptr + base_off + SIDE_IN, dm1);
          LoadVec8Float<T, UseLdcs>(x_ptr + base_off, x0);
          LoadVec8Float<T, UseLdcs>(x_ptr + base_off + SIDE_IN, x1);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            dx0[j] = fmaf(scale1, dm0[j], fmaf(a_x1, x0[j], b_c1));
            dx1[j] = fmaf(scale1, dm1[j], fmaf(a_x1, x1[j], b_c1));
          }
          StoreVec8Float<T>(dx_ptr + base_off, dx0);
          StoreVec8Float<T>(dx_ptr + base_off + SIDE_IN, dx1);
        }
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
__global__ __launch_bounds__(256) void FusedBnDwBnS2P1SplitBwdStatsKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1,
    const float *__restrict__ save_mean2,
    const float *__restrict__ save_invstd2, const T *__restrict__ dy_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c, float *__restrict__ partial_buf,
    int32_t *__restrict__ done_cnt, TWeight *__restrict__ dw_bn2_ptr,
    TWeight *__restrict__ db_bn2_ptr, float *__restrict__ mean_dy2_ptr,
    float *__restrict__ mean_dy2_zhat_ptr) {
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

  const float mean1 = save_mean1[c];
  const float invstd1 = save_invstd1[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float mean2 = save_mean2[c];
  const float invstd2 = save_invstd2[c];
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float s_dy = 0.0f;
  float s_dy_z = 0.0f;

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    LoadS2P1TileWithBnActToSmem<SIDE_IN, T, ActType>(x_ptr, sx, n0, n_end, c, C,
                                                     tid, scale1, shift1);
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
        const float dm =
            MaskDwBnActDy<T, ActType>(zf[j], scale2, shift2, dyf[j]);
        s_dy += dm;
        s_dy_z = fmaf(dm, zf[j] - mean2, s_dy_z);
      }
    }
    if (n0 + L::kImgsPerIter < n_end) {
      __syncthreads();
    }
  }

  BlockReduceSum2FP32<256>(s_dy, s_dy_z);
  if (blocks_per_c == 1) {
    if (tid == 0) {
      const float f_dy_zhat = s_dy_z * invstd2;
      if (dw_bn2_ptr != nullptr) {
        dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(f_dy_zhat);
      }
      if (db_bn2_ptr != nullptr) {
        db_bn2_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
      }
      const float inv_M2 =
          1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHWOut);
      mean_dy2_ptr[c] = s_dy * inv_M2;
      mean_dy2_zhat_ptr[c] = f_dy_zhat * inv_M2;
    }
    return;
  }

  if (tid == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    __stcg(partial_buf + out_idx, s_dy);
    __stcg(partial_buf + stride + out_idx, s_dy_z * invstd2);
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
    float f_dy_zhat = 0.0f;
    if (tid < blocks_per_c) {
      const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + tid;
      f_dy = __ldcg(partial_buf + idx);
      f_dy_zhat = __ldcg(partial_buf + stride + idx);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      f_dy += __shfl_down_sync(0xffffffffU, f_dy, offset);
      f_dy_zhat += __shfl_down_sync(0xffffffffU, f_dy_zhat, offset);
    }
    if (tid == 0) {
      if (dw_bn2_ptr != nullptr) {
        dw_bn2_ptr[c] = common::cuda::Cast<TWeight>(f_dy_zhat);
      }
      if (db_bn2_ptr != nullptr) {
        db_bn2_ptr[c] = common::cuda::Cast<TWeight>(f_dy);
      }
      const float inv_M2 =
          1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHWOut);
      mean_dy2_ptr[c] = f_dy * inv_M2;
      mean_dy2_zhat_ptr[c] = f_dy_zhat * inv_M2;
    }
  }
}

// Split-N Backward Pass 2 for s=2, SIDE_IN in {16, 32}
template <int SIDE_IN, typename T, typename TWeight, int ActType,
          bool UseLdcs = false>
__global__ __launch_bounds__(256) void FusedBnDwBnS2P1SplitBwdInWeightBn1Kernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ dw_w_ptr,
    const TWeight *__restrict__ bn1_w_ptr,
    const TWeight *__restrict__ bn1_b_ptr,
    const TWeight *__restrict__ bn2_w_ptr,
    const TWeight *__restrict__ bn2_b_ptr, const float *__restrict__ save_mean1,
    const float *__restrict__ save_invstd1,
    const float *__restrict__ save_mean2,
    const float *__restrict__ save_invstd2,
    const float *__restrict__ mean_dy2_ptr,
    const float *__restrict__ mean_dy2_zhat_ptr, const T *__restrict__ dy_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c, bool training,
    T *__restrict__ dx_ptr, TWeight *__restrict__ dw_dw_ptr,
    TWeight *__restrict__ dw_bn1_ptr, TWeight *__restrict__ db_bn1_ptr,
    float *__restrict__ a_x1_out, float *__restrict__ b_c1_out,
    float *__restrict__ partial_buf, int32_t *__restrict__ done_cnt) {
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

  const float mean1 = save_mean1[c];
  const float invstd1 = save_invstd1[c];
  const float gamma1 =
      bn1_w_ptr ? common::cuda::Cast<float>(bn1_w_ptr[c]) : 1.0f;
  const float beta1 =
      bn1_b_ptr ? common::cuda::Cast<float>(bn1_b_ptr[c]) : 0.0f;
  const float scale1 = gamma1 * invstd1;
  const float shift1 = beta1 - mean1 * scale1;

  const float mean2 = save_mean2[c];
  const float invstd2 = save_invstd2[c];
  const float gamma2 =
      bn2_w_ptr ? common::cuda::Cast<float>(bn2_w_ptr[c]) : 1.0f;
  const float beta2 =
      bn2_b_ptr ? common::cuda::Cast<float>(bn2_b_ptr[c]) : 0.0f;
  const float scale2 = gamma2 * invstd2;
  const float shift2 = beta2 - mean2 * scale2;
  const float mean_dy2 = mean_dy2_ptr[c];
  const float k_z = mean_dy2_zhat_ptr[c] * invstd2;
  const float a_z2 = training ? (-scale2 * k_z) : 0.0f;
  const float b_c2 = training ? (scale2 * (mean2 * k_z - mean_dy2)) : 0.0f;

  const bool need_dy1 =
      (dx_ptr != nullptr || dw_bn1_ptr != nullptr || db_bn1_ptr != nullptr);
  const bool need_bn1_stats = (dw_bn1_ptr != nullptr || db_bn1_ptr != nullptr ||
                               (training && dx_ptr != nullptr));

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  float dw_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float s_dy1 = 0.0f;
  float s_dy1_x = 0.0f;

  for (int32_t n0 = n_start; n0 < n_end; n0 += L::kImgsPerIter) {
    if (need_dy1 || n0 == n_start) {
      ZeroS2P1Halo<SIDE_IN, T>(sm.sx, tid);
    }
    LoadS2P1TileWithBnActToSmem<SIDE_IN, T, ActType, false>(
        x_ptr, sm.sx, n0, n_end, c, C, tid, scale1, shift1);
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
        const float dm =
            MaskDwBnActDy<T, ActType>(zf[j], scale2, shift2, dyf[j]);
        dz[j] = fmaf(scale2, dm, fmaf(a_z2, zf[j], b_c2));
      }
      if (dw_dw_ptr != nullptr) {
        AccumDwS2Row4FromSmem(&sm.sx[out_im][oh * 2][ow0 * 2],
                              &sm.sx[out_im][oh * 2 + 1][ow0 * 2],
                              &sm.sx[out_im][oh * 2 + 2][ow0 * 2], dz, dw_acc);
      }
    }
    __syncthreads();
    if (need_dy1) {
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
        AccumAndStageS2P1Dm1FromSdz<SIDE_IN, T, ActType>(
            sm.sdz, x_ptr, out_im, n, c, C, oh, ow0, w0, w1, w2, w3, w4, w5, w6,
            w7, w8, mean1, scale1, shift1, training, dx_ptr, s_dy1, s_dy1_x);
      }
      if (n0 + L::kImgsPerIter < n_end) {
        __syncthreads();
      }
    }
  }

  if (dw_dw_ptr == nullptr && !need_bn1_stats) {
    return;
  }

  if (need_bn1_stats) {
    BlockReduceSum2FP32<256>(s_dy1, s_dy1_x);
  }
  float dw_sum = 0.0f;
  if (dw_dw_ptr != nullptr) {
    dw_sum = BlockReduce9Elem<256>(dw_acc);
  }

  if (blocks_per_c == 1) {
    if (need_bn1_stats && tid == 0) {
      const float sum_dy1_xhat = s_dy1_x * invstd1;
      if (dw_bn1_ptr != nullptr) {
        dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(sum_dy1_xhat);
      }
      if (db_bn1_ptr != nullptr) {
        db_bn1_ptr[c] = common::cuda::Cast<TWeight>(s_dy1);
      }
      if (a_x1_out != nullptr && b_c1_out != nullptr) {
        const float inv_M1 =
            1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHWIn);
        const float mean_dy1 = s_dy1 * inv_M1;
        const float k_x = sum_dy1_xhat * inv_M1 * invstd1;
        a_x1_out[c] = training ? (-scale1 * k_x) : 0.0f;
        b_c1_out[c] = training ? (scale1 * (mean1 * k_x - mean_dy1)) : 0.0f;
      }
    }
    if (dw_dw_ptr != nullptr && tid < 9) {
      dw_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TWeight>(dw_sum);
    }
    return;
  }

  const int64_t dw_total_elems = static_cast<int64_t>(C) * blocks_per_c * 9;
  const int64_t bn1_stride = static_cast<int64_t>(C) * blocks_per_c;
  float *partial_dw = partial_buf;
  float *partial_bn1 = partial_buf + dw_total_elems;

  if (dw_dw_ptr != nullptr && tid < 9) {
    __stcg(partial_dw + (static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid,
           dw_sum);
  }
  if (need_bn1_stats && tid == 0) {
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    __stcg(partial_bn1 + out_idx, s_dy1);
    __stcg(partial_bn1 + bn1_stride + out_idx, s_dy1_x * invstd1);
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

  if (s_is_last != 0) {
    if (need_bn1_stats && tid < 32) {
      float f_dy = 0.0f;
      float f_dy_xhat = 0.0f;
      if (tid < blocks_per_c) {
        const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + tid;
        f_dy = __ldcg(partial_bn1 + idx);
        f_dy_xhat = __ldcg(partial_bn1 + bn1_stride + idx);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        f_dy += __shfl_down_sync(0xffffffffU, f_dy, offset);
        f_dy_xhat += __shfl_down_sync(0xffffffffU, f_dy_xhat, offset);
      }
      if (tid == 0) {
        if (dw_bn1_ptr != nullptr) {
          dw_bn1_ptr[c] = common::cuda::Cast<TWeight>(f_dy_xhat);
        }
        if (db_bn1_ptr != nullptr) {
          db_bn1_ptr[c] = common::cuda::Cast<TWeight>(f_dy);
        }
        if (a_x1_out != nullptr && b_c1_out != nullptr) {
          const float inv_M1 =
              1.0f / static_cast<float>(static_cast<int64_t>(N) * L::kHWIn);
          const float mean_dy1 = f_dy * inv_M1;
          const float k_x = f_dy_xhat * inv_M1 * invstd1;
          a_x1_out[c] = training ? (-scale1 * k_x) : 0.0f;
          b_c1_out[c] = training ? (scale1 * (mean1 * k_x - mean_dy1)) : 0.0f;
        }
      }
    }
    if (dw_dw_ptr != nullptr && tid < 9) {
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

// General fallback helper: recompute y1 = Act1(BN1(x)) from saved stats
template <typename T, typename TWeight>
__global__ void RecomputeBnActGeneralKernel(
    const T *__restrict__ x_ptr, const TWeight *__restrict__ bn_w_ptr,
    const TWeight *__restrict__ bn_b_ptr, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ y_ptr,
    int64_t total_elems, int64_t C, int64_t HW, int32_t act_type) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) {
    return;
  }
  const int64_t c = (idx / HW) % C;
  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = bn_w_ptr ? common::cuda::Cast<float>(bn_w_ptr[c]) : 1.0f;
  const float beta = bn_b_ptr ? common::cuda::Cast<float>(bn_b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = beta - mean * scale;
  float v = fmaf(common::cuda::Cast<float>(x_ptr[idx]), scale, shift);
  if (act_type == 1) {
    v = v <= 0.0f ? 0.0f : v;
  } else if (act_type == 2) {
    v = v <= 0.0f ? 0.0f : (v >= 6.0f ? 6.0f : v);
  }
  y_ptr[idx] = common::cuda::Cast<T>(v);
}

inline bool CanUseFastFusedBnDwBn(const std::shared_ptr<Tensor> &input,
                                  const std::shared_ptr<Tensor> &dw_weight,
                                  const std::shared_ptr<Tensor> &bn1_weight,
                                  const std::shared_ptr<Tensor> &bn1_bias,
                                  const std::shared_ptr<Tensor> &bn2_weight,
                                  const std::shared_ptr<Tensor> &bn2_bias,
                                  int64_t stride, int32_t act1_type,
                                  int32_t act2_type) {
  if (act1_type != act2_type) {
    return false;
  }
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
  if ((bn1_weight && bn1_weight->Dtype() != w_dt) ||
      (bn1_bias && bn1_bias->Dtype() != w_dt) ||
      (bn2_weight && bn2_weight->Dtype() != w_dt) ||
      (bn2_bias && bn2_bias->Dtype() != w_dt)) {
    return false;
  }
  return Is16ByteAligned(input->DataPtr());
}

template <typename T, typename TWeight>
void LaunchFusedBnDwBnForwardTyped(
    const Device &device, cudaStream_t stream, const T *x_ptr,
    const TWeight *dw_w_ptr, const TWeight *bn1_w_ptr, const TWeight *bn1_b_ptr,
    float *rm1_ptr, float *rv1_ptr, int64_t *nbt1_ptr, float *sm1_ptr,
    float *si1_ptr, const TWeight *bn2_w_ptr, const TWeight *bn2_b_ptr,
    float *rm2_ptr, float *rv2_ptr, int64_t *nbt2_ptr, float *sm2_ptr,
    float *si2_ptr, T *y_ptr, int64_t N, int64_t C, int64_t side_in,
    int64_t stride, bool training, float momentum1, float eps1, float momentum2,
    float eps2, int32_t act_type, bool skip_bn1_stats = false) {
  const int64_t side_out = (stride == 1) ? side_in : (side_in / 2);
  const int64_t M1 = N * side_in * side_in;
  const int64_t M2 = N * side_out * side_out;
  const double inv_M1 = (M1 > 0) ? (1.0 / static_cast<double>(M1)) : 0.0;
  const double inv_M1_unbiased =
      (M1 > 1) ? (1.0 / static_cast<double>(M1 - 1)) : 0.0;
  const double inv_M2 = (M2 > 0) ? (1.0 / static_cast<double>(M2)) : 0.0;
  const double inv_M2_unbiased =
      (M2 > 1) ? (1.0 / static_cast<double>(M2 - 1)) : 0.0;

  DispatchActType(act_type, [&]<int ActType>() {
    if (stride == 1) {
      if (side_in == 4) {
        if (N <= 128) {
          FusedBnDwBnS1P1Reg4x4ForwardKernel<128, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 128, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  inv_M1, inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr,
                  nbt1_ptr, sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr, y_ptr,
                  momentum1, eps1, momentum2, eps2);
        } else {
          FusedBnDwBnS1P1Reg4x4ForwardKernel<256, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  inv_M1, inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr,
                  nbt1_ptr, sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr, y_ptr,
                  momentum1, eps1, momentum2, eps2);
        }
        return;
      }
      if (!training) {
        if (side_in == 8) {
          FusedBnDwBnS1P1ApplyKernel<8, T, TWeight, ActType, true>
              <<<dim3(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(CEIL_DIV(N, 32))),
                 256, 0, stream>>>(x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr,
                                   bn2_w_ptr, bn2_b_ptr, rm1_ptr, rv1_ptr,
                                   sm1_ptr, si1_ptr, rm2_ptr, rv2_ptr, sm2_ptr,
                                   si2_ptr, y_ptr, static_cast<int32_t>(N),
                                   static_cast<int32_t>(C), eps1, eps2);
        } else if (side_in == 16) {
          FusedBnDwBnS1P1ApplyKernel<16, T, TWeight, ActType, true>
              <<<dim3(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(CEIL_DIV(N, 8))),
                 256, 0, stream>>>(x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr,
                                   bn2_w_ptr, bn2_b_ptr, rm1_ptr, rv1_ptr,
                                   sm1_ptr, si1_ptr, rm2_ptr, rv2_ptr, sm2_ptr,
                                   si2_ptr, y_ptr, static_cast<int32_t>(N),
                                   static_cast<int32_t>(C), eps1, eps2);
        } else {
          FusedBnDwBnS1P1ApplyKernel<32, T, TWeight, ActType, true>
              <<<dim3(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(CEIL_DIV(N, 2))),
                 256, 0, stream>>>(x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr,
                                   bn2_w_ptr, bn2_b_ptr, rm1_ptr, rv1_ptr,
                                   sm1_ptr, si1_ptr, rm2_ptr, rv2_ptr, sm2_ptr,
                                   si2_ptr, y_ptr, static_cast<int32_t>(N),
                                   static_cast<int32_t>(C), eps1, eps2);
        }
        return;
      }

      if (side_in == 8) {
        if (N <= 128) {
          FusedBnDwBnS1P1Reg8x8ForwardKernel<T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                  inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr, nbt1_ptr,
                  sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr, y_ptr,
                  momentum1, eps1, momentum2, eps2);
        } else if (std::is_same_v<T, __nv_bfloat16> && N <= 256 &&
                   (GetV26Reg8x8Fwd512Mode() & 1) != 0) {
          if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            FusedBnDwBnS1P1Reg8x8Forward512Kernel<T, TWeight, ActType>
                <<<static_cast<unsigned int>(C), 512, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                    static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                    inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr,
                    nbt1_ptr, sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr,
                    y_ptr, momentum1, eps1, momentum2, eps2);
          }
        } else {
          FusedBnDwBnS1P1SinglePassForwardKernel<8, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                  inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr, nbt1_ptr,
                  sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr, y_ptr,
                  momentum1, eps1, momentum2, eps2);
        }
        return;
      }
      if (side_in == 16) {
        const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 8);
        if (blocks_per_c == 1 && !skip_bn1_stats) {
          FusedBnDwBnS1P1SinglePassForwardKernel<16, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                  inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr, nbt1_ptr,
                  sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr, y_ptr,
                  momentum1, eps1, momentum2, eps2);
          return;
        }
        float *partial = static_cast<float *>(GetFusedDwBnScratch(
            device, 0, static_cast<size_t>(2 * C * blocks_per_c) * 4));
        int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
        const dim3 grid(static_cast<unsigned int>(C),
                        static_cast<unsigned int>(blocks_per_c));
        if (!skip_bn1_stats) {
          FusedBn1StatsOnlyKernel<16, T><<<grid, 256, 0, stream>>>(
              x_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
              static_cast<int32_t>(blocks_per_c), partial, done_cnt, inv_M1,
              inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr, nbt1_ptr,
              momentum1, eps1);
        }
        FusedBnDwBnS1P1SplitStatsKernel<16, T, TWeight, ActType>
            <<<grid, 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, sm1_ptr, si1_ptr,
                static_cast<int32_t>(N), static_cast<int32_t>(C),
                static_cast<int32_t>(blocks_per_c), partial, done_cnt, inv_M2,
                inv_M2_unbiased, sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr,
                momentum2, eps2);
        DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
          if (UseDwBnSplitApplyForType<T>()) {
            FusedBnDwBnS1P1SplitApplyKernel<16, T, TWeight, ActType, UseLdcs>
                <<<grid, 256, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                    sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, y_ptr,
                    static_cast<int32_t>(N), static_cast<int32_t>(C),
                    static_cast<int32_t>(blocks_per_c));
          } else {
            FusedBnDwBnS1P1ApplyKernel<16, T, TWeight, ActType, false, UseLdcs>
                <<<dim3(static_cast<unsigned int>(C),
                        static_cast<unsigned int>(CEIL_DIV(N, 8))),
                   256, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                    sm1_ptr, si1_ptr, nullptr, nullptr, sm2_ptr, si2_ptr,
                    nullptr, nullptr, y_ptr, static_cast<int32_t>(N),
                    static_cast<int32_t>(C), eps1, eps2);
          }
        });
        return;
      }
      // side_in == 32
      const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 2);
      float *partial = static_cast<float *>(GetFusedDwBnScratch(
          device, 0, static_cast<size_t>(2 * C * blocks_per_c) * 4));
      int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
      const dim3 grid(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(blocks_per_c));
      if (!skip_bn1_stats) {
        FusedBn1StatsOnlyKernel<32, T><<<grid, 256, 0, stream>>>(
            x_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
            static_cast<int32_t>(blocks_per_c), partial, done_cnt, inv_M1,
            inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr, nbt1_ptr,
            momentum1, eps1);
      }
      FusedBnDwBnS1P1SplitStatsKernel<32, T, TWeight, ActType>
          <<<grid, 256, 0, stream>>>(
              x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, sm1_ptr, si1_ptr,
              static_cast<int32_t>(N), static_cast<int32_t>(C),
              static_cast<int32_t>(blocks_per_c), partial, done_cnt, inv_M2,
              inv_M2_unbiased, sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr,
              momentum2, eps2);
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        if (UseDwBnSplitApplyForType<T>()) {
          FusedBnDwBnS1P1SplitApplyKernel<32, T, TWeight, ActType, UseLdcs>
              <<<grid, 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, y_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C),
                  static_cast<int32_t>(blocks_per_c));
        } else {
          FusedBnDwBnS1P1ApplyKernel<32, T, TWeight, ActType, false, UseLdcs>
              <<<dim3(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(CEIL_DIV(N, 2))),
                 256, 0, stream>>>(x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr,
                                   bn2_w_ptr, bn2_b_ptr, sm1_ptr, si1_ptr,
                                   nullptr, nullptr, sm2_ptr, si2_ptr, nullptr,
                                   nullptr, y_ptr, static_cast<int32_t>(N),
                                   static_cast<int32_t>(C), eps1, eps2);
        }
      });
      return;
    }

    // stride == 2
    if (!training) {
      if (side_in == 8) {
        FusedBnDwBnS2P1ApplyKernel<8, T, TWeight, ActType, true>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(N, 64))),
               256, 0, stream>>>(x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr,
                                 bn2_w_ptr, bn2_b_ptr, rm1_ptr, rv1_ptr,
                                 sm1_ptr, si1_ptr, rm2_ptr, rv2_ptr, sm2_ptr,
                                 si2_ptr, y_ptr, static_cast<int32_t>(N),
                                 static_cast<int32_t>(C), eps1, eps2);
      } else if (side_in == 16) {
        FusedBnDwBnS2P1ApplyKernel<16, T, TWeight, ActType, true>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(N, 16))),
               256, 0, stream>>>(x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr,
                                 bn2_w_ptr, bn2_b_ptr, rm1_ptr, rv1_ptr,
                                 sm1_ptr, si1_ptr, rm2_ptr, rv2_ptr, sm2_ptr,
                                 si2_ptr, y_ptr, static_cast<int32_t>(N),
                                 static_cast<int32_t>(C), eps1, eps2);
      } else {
        FusedBnDwBnS2P1ApplyKernel<32, T, TWeight, ActType, true>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(N, 4))),
               256, 0, stream>>>(x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr,
                                 bn2_w_ptr, bn2_b_ptr, rm1_ptr, rv1_ptr,
                                 sm1_ptr, si1_ptr, rm2_ptr, rv2_ptr, sm2_ptr,
                                 si2_ptr, y_ptr, static_cast<int32_t>(N),
                                 static_cast<int32_t>(C), eps1, eps2);
      }
      return;
    }

    if (side_in == 8) {
      if (N <= 128) {
        FusedBnDwBnS2P1Reg8x8ForwardKernel<T, TWeight, ActType>
            <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                inv_M1_unbiased, inv_M2, inv_M2_unbiased, sm1_ptr, si1_ptr,
                rm1_ptr, rv1_ptr, nbt1_ptr, sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr,
                nbt2_ptr, y_ptr, momentum1, eps1, momentum2, eps2);
      } else if (std::is_same_v<T, __nv_bfloat16> && N <= 256 &&
                 (GetV26Reg8x8Fwd512Mode() & 2) != 0) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          FusedBnDwBnS2P1Reg8x8Forward512Bf16Kernel<TWeight, ActType>
              <<<static_cast<unsigned int>(C), 512, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                  inv_M1_unbiased, inv_M2, inv_M2_unbiased, sm1_ptr, si1_ptr,
                  rm1_ptr, rv1_ptr, nbt1_ptr, sm2_ptr, si2_ptr, rm2_ptr,
                  rv2_ptr, nbt2_ptr, y_ptr, momentum1, eps1, momentum2, eps2);
        }
      } else if (std::is_same_v<T, __nv_bfloat16> && GetV26S2FwdLbMode() > 0) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          FusedBnDwBnS2P1SinglePassForwardKernel<8, T, TWeight, ActType, 4>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                  inv_M1_unbiased, inv_M2, inv_M2_unbiased, sm1_ptr, si1_ptr,
                  rm1_ptr, rv1_ptr, nbt1_ptr, sm2_ptr, si2_ptr, rm2_ptr,
                  rv2_ptr, nbt2_ptr, y_ptr, momentum1, eps1, momentum2, eps2);
        }
      } else {
        FusedBnDwBnS2P1SinglePassForwardKernel<8, T, TWeight, ActType, 2>
            <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                inv_M1_unbiased, inv_M2, inv_M2_unbiased, sm1_ptr, si1_ptr,
                rm1_ptr, rv1_ptr, nbt1_ptr, sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr,
                nbt2_ptr, y_ptr, momentum1, eps1, momentum2, eps2);
      }
      return;
    }
    if (side_in == 16) {
      const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 16);
      if (blocks_per_c == 1 && !skip_bn1_stats) {
        if (std::is_same_v<T, __nv_bfloat16> && GetV26S2FwdLbMode() > 0) {
          if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            FusedBnDwBnS2P1SinglePassForwardKernel<16, T, TWeight, ActType, 4>
                <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                    static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                    inv_M1_unbiased, inv_M2, inv_M2_unbiased, sm1_ptr, si1_ptr,
                    rm1_ptr, rv1_ptr, nbt1_ptr, sm2_ptr, si2_ptr, rm2_ptr,
                    rv2_ptr, nbt2_ptr, y_ptr, momentum1, eps1, momentum2, eps2);
          }
        } else {
          FusedBnDwBnS2P1SinglePassForwardKernel<16, T, TWeight, ActType, 2>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), inv_M1,
                  inv_M1_unbiased, inv_M2, inv_M2_unbiased, sm1_ptr, si1_ptr,
                  rm1_ptr, rv1_ptr, nbt1_ptr, sm2_ptr, si2_ptr, rm2_ptr,
                  rv2_ptr, nbt2_ptr, y_ptr, momentum1, eps1, momentum2, eps2);
        }
        return;
      }
      const int64_t bn1_bpc = ChooseDwBnSplitBlocks(C, N, 8);
      const int64_t max_bpc = std::max(bn1_bpc, blocks_per_c);
      float *partial = static_cast<float *>(GetFusedDwBnScratch(
          device, 0, static_cast<size_t>(2 * C * max_bpc) * 4));
      int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
      if (!skip_bn1_stats) {
        FusedBn1StatsOnlyKernel<16, T>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(bn1_bpc)),
               256, 0, stream>>>(
                x_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
                static_cast<int32_t>(bn1_bpc), partial, done_cnt, inv_M1,
                inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr, nbt1_ptr,
                momentum1, eps1);
      }
      FusedBnDwBnS2P1SplitStatsKernel<16, T, TWeight, ActType>
          <<<dim3(static_cast<unsigned int>(C),
                  static_cast<unsigned int>(blocks_per_c)),
             256, 0, stream>>>(
              x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, sm1_ptr, si1_ptr,
              static_cast<int32_t>(N), static_cast<int32_t>(C),
              static_cast<int32_t>(blocks_per_c), partial, done_cnt, inv_M2,
              inv_M2_unbiased, sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr,
              momentum2, eps2);
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        FusedBnDwBnS2P1ApplyKernel<16, T, TWeight, ActType, false, UseLdcs>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(N, 16))),
               256, 0, stream>>>(x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr,
                                 bn2_w_ptr, bn2_b_ptr, sm1_ptr, si1_ptr,
                                 nullptr, nullptr, sm2_ptr, si2_ptr, nullptr,
                                 nullptr, y_ptr, static_cast<int32_t>(N),
                                 static_cast<int32_t>(C), eps1, eps2);
      });
      return;
    }
    // side_in == 32
    const int64_t bn1_bpc = ChooseDwBnSplitBlocks(C, N, 2);
    const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 4);
    const int64_t max_bpc = std::max(bn1_bpc, blocks_per_c);
    float *partial = static_cast<float *>(GetFusedDwBnScratch(
        device, 0, static_cast<size_t>(2 * C * max_bpc) * 4));
    int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
    if (!skip_bn1_stats) {
      FusedBn1StatsOnlyKernel<32, T><<<dim3(static_cast<unsigned int>(C),
                                            static_cast<unsigned int>(bn1_bpc)),
                                       256, 0, stream>>>(
          x_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
          static_cast<int32_t>(bn1_bpc), partial, done_cnt, inv_M1,
          inv_M1_unbiased, sm1_ptr, si1_ptr, rm1_ptr, rv1_ptr, nbt1_ptr,
          momentum1, eps1);
    }
    FusedBnDwBnS2P1SplitStatsKernel<32, T, TWeight, ActType>
        <<<dim3(static_cast<unsigned int>(C),
                static_cast<unsigned int>(blocks_per_c)),
           256, 0, stream>>>(
            x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, sm1_ptr, si1_ptr,
            static_cast<int32_t>(N), static_cast<int32_t>(C),
            static_cast<int32_t>(blocks_per_c), partial, done_cnt, inv_M2,
            inv_M2_unbiased, sm2_ptr, si2_ptr, rm2_ptr, rv2_ptr, nbt2_ptr,
            momentum2, eps2);
    DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
      FusedBnDwBnS2P1ApplyKernel<32, T, TWeight, ActType, false, UseLdcs>
          <<<dim3(static_cast<unsigned int>(C),
                  static_cast<unsigned int>(CEIL_DIV(N, 4))),
             256, 0, stream>>>(x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr,
                               bn2_b_ptr, sm1_ptr, si1_ptr, nullptr, nullptr,
                               sm2_ptr, si2_ptr, nullptr, nullptr, y_ptr,
                               static_cast<int32_t>(N), static_cast<int32_t>(C),
                               eps1, eps2);
    });
  });
}

template <typename T, typename TWeight>
void LaunchFusedBnDwBnBackwardTyped(
    const Device &device, cudaStream_t stream, const T *x_ptr,
    const TWeight *dw_w_ptr, const TWeight *bn1_w_ptr, const TWeight *bn1_b_ptr,
    const TWeight *bn2_w_ptr, const TWeight *bn2_b_ptr, const float *sm1_ptr,
    const float *si1_ptr, const float *sm2_ptr, const float *si2_ptr,
    const T *dy_ptr, T *dx_ptr, TWeight *dw_dw_ptr, TWeight *dw_bn1_ptr,
    TWeight *db_bn1_ptr, TWeight *dw_bn2_ptr, TWeight *db_bn2_ptr, int64_t N,
    int64_t C, int64_t side_in, int64_t stride, bool training,
    int32_t act_type) {
  DispatchActType(act_type, [&]<int ActType>() {
    if (stride == 1) {
      if (side_in == 4) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          if (GetV26Reg4x4BwdMode() > 0 && N <= 256) {
            if (N <= 128) {
              FusedBnDwBnS1P1Reg4x4BackwardPackBf16Kernel<128, TWeight, ActType,
                                                          6>
                  <<<static_cast<unsigned int>(C), 128, 0, stream>>>(
                      x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr,
                      bn2_b_ptr, sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C),
                      training, dx_ptr, dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr,
                      dw_bn2_ptr, db_bn2_ptr);
            } else {
              FusedBnDwBnS1P1Reg4x4BackwardPackBf16Kernel<256, TWeight, ActType,
                                                          3>
                  <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                      x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr,
                      bn2_b_ptr, sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C),
                      training, dx_ptr, dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr,
                      dw_bn2_ptr, db_bn2_ptr);
            }
            return;
          }
        }
        if (N <= 128) {
          FusedBnDwBnS1P1Reg4x4BackwardKernel<128, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 128, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  dx_ptr, dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, dw_bn2_ptr,
                  db_bn2_ptr);
        } else {
          FusedBnDwBnS1P1Reg4x4BackwardKernel<256, T, TWeight, ActType>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  dx_ptr, dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, dw_bn2_ptr,
                  db_bn2_ptr);
        }
        return;
      }
      if (side_in == 8) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          if (N <= 128) {
            FusedBnDwBnS1P1Smem8x8BackwardBf16Kernel<TWeight, ActType>
                <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                    sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                    static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                    dx_ptr, dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, dw_bn2_ptr,
                    db_bn2_ptr);
            return;
          }
        }
        DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
          FusedBnDwBnS1P1SinglePassBackwardKernel<8, T, TWeight, ActType,
                                                  UseLdcs>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  dx_ptr, dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, dw_bn2_ptr,
                  db_bn2_ptr);
        });
        return;
      }
      if (side_in == 16) {
        const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 8);
        if (blocks_per_c == 1) {
          DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
            FusedBnDwBnS1P1SinglePassBackwardKernel<16, T, TWeight, ActType,
                                                    UseLdcs>
                <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                    sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                    static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                    dx_ptr, dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, dw_bn2_ptr,
                    db_bn2_ptr);
          });
          return;
        }
        float *partial = static_cast<float *>(GetFusedDwBnScratch(
            device, 0, static_cast<size_t>(11 * C * blocks_per_c) * 4));
        float *means2 = static_cast<float *>(
            GetFusedDwBnScratch(device, 1, static_cast<size_t>(2 * C) * 4));
        float *bn1_coeff = static_cast<float *>(
            GetFusedDwBnScratch(device, 2, static_cast<size_t>(2 * C) * 4));
        int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
        const dim3 grid(static_cast<unsigned int>(C),
                        static_cast<unsigned int>(blocks_per_c));
        FusedBnDwBnS1P1SplitBwdStatsKernel<16, T, TWeight, ActType>
            <<<grid, 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                static_cast<int32_t>(N), static_cast<int32_t>(C),
                static_cast<int32_t>(blocks_per_c), partial, done_cnt,
                dw_bn2_ptr, db_bn2_ptr, means2, means2 + C);
        DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
          static const bool is_sm120 = KernelIsBlackwellSm120(
              FusedBnDwBnS1P1SplitBwdInWeightBn1Kernel<16, T, TWeight, ActType,
                                                       UseLdcs, true>);
          const int xreg_mode = GetV24DwXRegCacheMode();
          const bool use_xreg =
              std::is_same_v<T, __nv_bfloat16> &&
              (xreg_mode == 1 || (xreg_mode == 2 && is_sm120));
          if (use_xreg) {
            FusedBnDwBnS1P1SplitBwdInWeightBn1Kernel<16, T, TWeight, ActType,
                                                     UseLdcs, true>
                <<<grid, 256, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                    sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, means2, means2 + C,
                    dy_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
                    static_cast<int32_t>(blocks_per_c), training, dx_ptr,
                    dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, bn1_coeff, bn1_coeff + C,
                    partial, done_cnt);
          } else {
            FusedBnDwBnS1P1SplitBwdInWeightBn1Kernel<16, T, TWeight, ActType,
                                                     UseLdcs, false>
                <<<grid, 256, 0, stream>>>(
                    x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                    sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, means2, means2 + C,
                    dy_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
                    static_cast<int32_t>(blocks_per_c), training, dx_ptr,
                    dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, bn1_coeff, bn1_coeff + C,
                    partial, done_cnt);
          }
          if (training && dx_ptr != nullptr) {
            FusedBn1FinalizeDxInPlaceKernel<16, T, TWeight, UseLdcs>
                <<<grid, 256, 0, stream>>>(
                    x_ptr, bn1_w_ptr, si1_ptr, bn1_coeff, bn1_coeff + C, dx_ptr,
                    static_cast<int32_t>(N), static_cast<int32_t>(C),
                    static_cast<int32_t>(blocks_per_c));
          }
        });
        return;
      }
      // side_in == 32
      const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 2);
      float *partial = static_cast<float *>(GetFusedDwBnScratch(
          device, 0, static_cast<size_t>(11 * C * blocks_per_c) * 4));
      float *means2 = static_cast<float *>(
          GetFusedDwBnScratch(device, 1, static_cast<size_t>(2 * C) * 4));
      float *bn1_coeff = static_cast<float *>(
          GetFusedDwBnScratch(device, 2, static_cast<size_t>(2 * C) * 4));
      int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
      const dim3 grid(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(blocks_per_c));
      FusedBnDwBnS1P1SplitBwdStatsKernel<32, T, TWeight, ActType>
          <<<grid, 256, 0, stream>>>(
              x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
              sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
              static_cast<int32_t>(N), static_cast<int32_t>(C),
              static_cast<int32_t>(blocks_per_c), partial, done_cnt, dw_bn2_ptr,
              db_bn2_ptr, means2, means2 + C);
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        static const bool is_sm120 = KernelIsBlackwellSm120(
            FusedBnDwBnS1P1SplitBwdInWeightBn1Kernel<32, T, TWeight, ActType,
                                                     UseLdcs, true>);
        const int xreg_mode = GetV24DwXRegCacheMode();
        const bool use_xreg = std::is_same_v<T, __nv_bfloat16> &&
                              (xreg_mode == 1 || (xreg_mode == 2 && is_sm120));
        if (use_xreg) {
          FusedBnDwBnS1P1SplitBwdInWeightBn1Kernel<32, T, TWeight, ActType,
                                                   UseLdcs, true>
              <<<grid, 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, means2, means2 + C,
                  dy_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
                  static_cast<int32_t>(blocks_per_c), training, dx_ptr,
                  dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, bn1_coeff, bn1_coeff + C,
                  partial, done_cnt);
        } else {
          FusedBnDwBnS1P1SplitBwdInWeightBn1Kernel<32, T, TWeight, ActType,
                                                   UseLdcs, false>
              <<<grid, 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, means2, means2 + C,
                  dy_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
                  static_cast<int32_t>(blocks_per_c), training, dx_ptr,
                  dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, bn1_coeff, bn1_coeff + C,
                  partial, done_cnt);
        }
        if (training && dx_ptr != nullptr) {
          FusedBn1FinalizeDxInPlaceKernel<32, T, TWeight, UseLdcs>
              <<<grid, 256, 0, stream>>>(
                  x_ptr, bn1_w_ptr, si1_ptr, bn1_coeff, bn1_coeff + C, dx_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C),
                  static_cast<int32_t>(blocks_per_c));
        }
      });
      return;
    }

    // stride == 2
    if (side_in == 8) {
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        FusedBnDwBnS2P1SinglePassBackwardKernel<8, T, TWeight, ActType, UseLdcs>
            <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                dx_ptr, dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, dw_bn2_ptr,
                db_bn2_ptr);
      });
      return;
    }
    if (side_in == 16) {
      const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 16);
      if (blocks_per_c == 1) {
        DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
          FusedBnDwBnS2P1SinglePassBackwardKernel<16, T, TWeight, ActType,
                                                  UseLdcs>
              <<<static_cast<unsigned int>(C), 256, 0, stream>>>(
                  x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                  sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C), training,
                  dx_ptr, dw_dw_ptr, dw_bn1_ptr, db_bn1_ptr, dw_bn2_ptr,
                  db_bn2_ptr);
        });
        return;
      }
      float *partial = static_cast<float *>(GetFusedDwBnScratch(
          device, 0, static_cast<size_t>(11 * C * blocks_per_c) * 4));
      float *means2 = static_cast<float *>(
          GetFusedDwBnScratch(device, 1, static_cast<size_t>(2 * C) * 4));
      float *bn1_coeff = static_cast<float *>(
          GetFusedDwBnScratch(device, 2, static_cast<size_t>(2 * C) * 4));
      int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
      const dim3 grid(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(blocks_per_c));
      FusedBnDwBnS2P1SplitBwdStatsKernel<16, T, TWeight, ActType>
          <<<grid, 256, 0, stream>>>(
              x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
              sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr,
              static_cast<int32_t>(N), static_cast<int32_t>(C),
              static_cast<int32_t>(blocks_per_c), partial, done_cnt, dw_bn2_ptr,
              db_bn2_ptr, means2, means2 + C);
      DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
        FusedBnDwBnS2P1SplitBwdInWeightBn1Kernel<16, T, TWeight, ActType,
                                                 UseLdcs>
            <<<grid, 256, 0, stream>>>(
                x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
                sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, means2, means2 + C, dy_ptr,
                static_cast<int32_t>(N), static_cast<int32_t>(C),
                static_cast<int32_t>(blocks_per_c), training, dx_ptr, dw_dw_ptr,
                dw_bn1_ptr, db_bn1_ptr, bn1_coeff, bn1_coeff + C, partial,
                done_cnt);
        if (training && dx_ptr != nullptr) {
          const int64_t fin_bpc = ChooseDwBnSplitBlocks(C, N, 8);
          FusedBn1FinalizeDxInPlaceKernel<16, T, TWeight, UseLdcs>
              <<<dim3(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(fin_bpc)),
                 256, 0, stream>>>(
                  x_ptr, bn1_w_ptr, si1_ptr, bn1_coeff, bn1_coeff + C, dx_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C),
                  static_cast<int32_t>(fin_bpc));
        }
      });
      return;
    }
    // side_in == 32
    const int64_t blocks_per_c = ChooseDwBnSplitBlocks(C, N, 4);
    float *partial = static_cast<float *>(GetFusedDwBnScratch(
        device, 0, static_cast<size_t>(11 * C * blocks_per_c) * 4));
    float *means2 = static_cast<float *>(
        GetFusedDwBnScratch(device, 1, static_cast<size_t>(2 * C) * 4));
    float *bn1_coeff = static_cast<float *>(
        GetFusedDwBnScratch(device, 2, static_cast<size_t>(2 * C) * 4));
    int32_t *done_cnt = GetFusedDwBnDoneCounters(device, C, stream);
    const dim3 grid(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(blocks_per_c));
    FusedBnDwBnS2P1SplitBwdStatsKernel<32, T, TWeight, ActType>
        <<<grid, 256, 0, stream>>>(
            x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
            sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, dy_ptr, static_cast<int32_t>(N),
            static_cast<int32_t>(C), static_cast<int32_t>(blocks_per_c),
            partial, done_cnt, dw_bn2_ptr, db_bn2_ptr, means2, means2 + C);
    DispatchDwBnLdcs<T>([&]<bool UseLdcs>() {
      FusedBnDwBnS2P1SplitBwdInWeightBn1Kernel<32, T, TWeight, ActType, UseLdcs>
          <<<grid, 256, 0, stream>>>(
              x_ptr, dw_w_ptr, bn1_w_ptr, bn1_b_ptr, bn2_w_ptr, bn2_b_ptr,
              sm1_ptr, si1_ptr, sm2_ptr, si2_ptr, means2, means2 + C, dy_ptr,
              static_cast<int32_t>(N), static_cast<int32_t>(C),
              static_cast<int32_t>(blocks_per_c), training, dx_ptr, dw_dw_ptr,
              dw_bn1_ptr, db_bn1_ptr, bn1_coeff, bn1_coeff + C, partial,
              done_cnt);
      if (training && dx_ptr != nullptr) {
        const int64_t fin_bpc = ChooseDwBnSplitBlocks(C, N, 2);
        FusedBn1FinalizeDxInPlaceKernel<32, T, TWeight, UseLdcs>
            <<<dim3(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(fin_bpc)),
               256, 0, stream>>>(x_ptr, bn1_w_ptr, si1_ptr, bn1_coeff,
                                 bn1_coeff + C, dx_ptr, static_cast<int32_t>(N),
                                 static_cast<int32_t>(C),
                                 static_cast<int32_t>(fin_bpc));
      }
    });
  });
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

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
FusedBNActDepthwiseConv3x3BNForwardImpl(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &dw_weight,
    const std::shared_ptr<Tensor> &bn1_weight,
    const std::shared_ptr<Tensor> &bn1_bias,
    const std::shared_ptr<Tensor> &running_mean1,
    const std::shared_ptr<Tensor> &running_var1,
    const std::shared_ptr<Tensor> &num_batches_tracked1,
    const std::shared_ptr<Tensor> &bn2_weight,
    const std::shared_ptr<Tensor> &bn2_bias,
    const std::shared_ptr<Tensor> &running_mean2,
    const std::shared_ptr<Tensor> &running_var2,
    const std::shared_ptr<Tensor> &num_batches_tracked2, int64_t stride,
    bool training, float momentum1, float eps1, int32_t act1_type,
    float momentum2, float eps2, int32_t act2_type,
    const std::shared_ptr<Tensor> &pre_mean1 = nullptr,
    const std::shared_ptr<Tensor> &pre_invstd1 = nullptr) {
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

  const bool has_pre1 = (pre_mean1 != nullptr && pre_invstd1 != nullptr);
  if (!CanUseFastFusedBnDwBn(input, dw_weight, bn1_weight, bn1_bias, bn2_weight,
                             bn2_bias, stride, act1_type, act2_type)) {
    auto [bn1_out, sm1, si1] =
        has_pre1 ? Dispatcher::Instance()
                       .Call<std::tuple<std::shared_ptr<Tensor>,
                                        std::shared_ptr<Tensor>,
                                        std::shared_ptr<Tensor>>>(
                           {Device::DeviceType::kCUDA,
                            "BatchNorm2dForwardWithPreStats"},
                           input, bn1_weight, bn1_bias, running_mean1,
                           running_var1, num_batches_tracked1, pre_mean1,
                           pre_invstd1, training, momentum1, eps1, act1_type)
                 : Dispatcher::Instance()
                       .Call<std::tuple<std::shared_ptr<Tensor>,
                                        std::shared_ptr<Tensor>,
                                        std::shared_ptr<Tensor>>>(
                           {Device::DeviceType::kCUDA, "BatchNorm2dForward"},
                           input, bn1_weight, bn1_bias, running_mean1,
                           running_var1, num_batches_tracked1, training,
                           momentum1, eps1, act1_type);
    auto [output, sm2, si2] = FusedDepthwiseConv3x3BNForward(
        bn1_out, dw_weight, bn2_weight, bn2_bias, running_mean2, running_var2,
        num_batches_tracked2, stride, training, momentum2, eps2, act2_type);
    return {output, sm1, si1, sm2, si2};
  }

  const int64_t H_out = (stride == 1) ? H : (H / 2);
  const int64_t M2 = N * H_out * H_out;
  if (training) {
    CHECK_GT(M2, 1)
        << "FusedBNActDwConv3x3BN training requires N*H_out*W_out>1";
  } else {
    CHECK_NOTNULL(running_mean1);
    CHECK_NOTNULL(running_var1);
    CHECK_NOTNULL(running_mean2);
    CHECK_NOTNULL(running_var2);
  }

  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, H_out, H_out}, input->Dtype(), device);
  auto save_mean1 = has_pre1
                        ? pre_mean1
                        : std::make_shared<Tensor>(std::vector<int64_t>{C},
                                                   DataType::kFLOAT32, device);
  auto save_invstd1 =
      has_pre1 ? pre_invstd1
               : std::make_shared<Tensor>(std::vector<int64_t>{C},
                                          DataType::kFLOAT32, device);
  auto save_mean2 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                             DataType::kFLOAT32, device);
  auto save_invstd2 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                               DataType::kFLOAT32, device);
  if (output->NumElements() == 0) {
    return {output, save_mean1, save_invstd1, save_mean2, save_invstd2};
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  float *rm1_ptr =
      running_mean1 ? static_cast<float *>(running_mean1->DataPtr()) : nullptr;
  float *rv1_ptr =
      running_var1 ? static_cast<float *>(running_var1->DataPtr()) : nullptr;
  int64_t *nbt1_ptr =
      (training && num_batches_tracked1)
          ? static_cast<int64_t *>(num_batches_tracked1->DataPtr())
          : nullptr;
  float *rm2_ptr =
      running_mean2 ? static_cast<float *>(running_mean2->DataPtr()) : nullptr;
  float *rv2_ptr =
      running_var2 ? static_cast<float *>(running_var2->DataPtr()) : nullptr;
  int64_t *nbt2_ptr =
      (training && num_batches_tracked2)
          ? static_cast<int64_t *>(num_batches_tracked2->DataPtr())
          : nullptr;

  core::cuda::DispatchCudaFunc<
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>,
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>>(
      {input->Dtype(), dw_weight->Dtype()},
      [=]<typename T, typename TWeight>() {
        LaunchFusedBnDwBnForwardTyped<T, TWeight>(
            device, cuda_stream, static_cast<const T *>(input->DataPtr()),
            static_cast<const TWeight *>(dw_weight->DataPtr()),
            bn1_weight ? static_cast<const TWeight *>(bn1_weight->DataPtr())
                       : nullptr,
            bn1_bias ? static_cast<const TWeight *>(bn1_bias->DataPtr())
                     : nullptr,
            rm1_ptr, rv1_ptr, nbt1_ptr,
            static_cast<float *>(save_mean1->DataPtr()),
            static_cast<float *>(save_invstd1->DataPtr()),
            bn2_weight ? static_cast<const TWeight *>(bn2_weight->DataPtr())
                       : nullptr,
            bn2_bias ? static_cast<const TWeight *>(bn2_bias->DataPtr())
                     : nullptr,
            rm2_ptr, rv2_ptr, nbt2_ptr,
            static_cast<float *>(save_mean2->DataPtr()),
            static_cast<float *>(save_invstd2->DataPtr()),
            static_cast<T *>(output->DataPtr()), N, C, H, stride, training,
            momentum1, eps1, momentum2, eps2, act1_type, has_pre1);
      },
      "CUDA FusedBNActDepthwiseConv3x3BNForward");

  return {output, save_mean1, save_invstd1, save_mean2, save_invstd2};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
FusedBNActDepthwiseConv3x3BNForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &dw_weight,
    const std::shared_ptr<Tensor> &bn1_weight,
    const std::shared_ptr<Tensor> &bn1_bias,
    const std::shared_ptr<Tensor> &running_mean1,
    const std::shared_ptr<Tensor> &running_var1,
    const std::shared_ptr<Tensor> &num_batches_tracked1,
    const std::shared_ptr<Tensor> &bn2_weight,
    const std::shared_ptr<Tensor> &bn2_bias,
    const std::shared_ptr<Tensor> &running_mean2,
    const std::shared_ptr<Tensor> &running_var2,
    const std::shared_ptr<Tensor> &num_batches_tracked2, int64_t stride,
    bool training, float momentum1, float eps1, int32_t act1_type,
    float momentum2, float eps2, int32_t act2_type) {
  return FusedBNActDepthwiseConv3x3BNForwardImpl(
      input, dw_weight, bn1_weight, bn1_bias, running_mean1, running_var1,
      num_batches_tracked1, bn2_weight, bn2_bias, running_mean2, running_var2,
      num_batches_tracked2, stride, training, momentum1, eps1, act1_type,
      momentum2, eps2, act2_type);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
FusedBNActDepthwiseConv3x3BNForwardWithPreStats(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &dw_weight,
    const std::shared_ptr<Tensor> &bn1_weight,
    const std::shared_ptr<Tensor> &bn1_bias,
    const std::shared_ptr<Tensor> &running_mean1,
    const std::shared_ptr<Tensor> &running_var1,
    const std::shared_ptr<Tensor> &num_batches_tracked1,
    const std::shared_ptr<Tensor> &pre_mean1,
    const std::shared_ptr<Tensor> &pre_invstd1,
    const std::shared_ptr<Tensor> &bn2_weight,
    const std::shared_ptr<Tensor> &bn2_bias,
    const std::shared_ptr<Tensor> &running_mean2,
    const std::shared_ptr<Tensor> &running_var2,
    const std::shared_ptr<Tensor> &num_batches_tracked2, int64_t stride,
    bool training, float momentum1, float eps1, int32_t act1_type,
    float momentum2, float eps2, int32_t act2_type) {
  return FusedBNActDepthwiseConv3x3BNForwardImpl(
      input, dw_weight, bn1_weight, bn1_bias, running_mean1, running_var1,
      num_batches_tracked1, bn2_weight, bn2_bias, running_mean2, running_var2,
      num_batches_tracked2, stride, training, momentum1, eps1, act1_type,
      momentum2, eps2, act2_type, pre_mean1, pre_invstd1);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedBNActDepthwiseConv3x3BNBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &dw_weight,
    const std::shared_ptr<Tensor> &bn1_weight,
    const std::shared_ptr<Tensor> &bn1_bias,
    const std::shared_ptr<Tensor> &bn2_weight,
    const std::shared_ptr<Tensor> &bn2_bias,
    const std::shared_ptr<Tensor> &save_mean1,
    const std::shared_ptr<Tensor> &save_invstd1,
    const std::shared_ptr<Tensor> &save_mean2,
    const std::shared_ptr<Tensor> &save_invstd2,
    const std::shared_ptr<Tensor> &grad_output, int64_t stride, bool training,
    float eps1, int32_t act1_type, float eps2, int32_t act2_type,
    bool need_grad_input, bool need_grad_dw_weight) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];

  auto device = input->GetDevice();
  auto grad_out_casted =
      grad_output->Dtype() == input->Dtype()
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(input->Dtype()));

  const bool fast_ok =
      CanUseFastFusedBnDwBn(input, dw_weight, bn1_weight, bn1_bias, bn2_weight,
                            bn2_bias, stride, act1_type, act2_type) &&
      Is16ByteAligned(grad_out_casted->DataPtr());

  if (!fast_ok) {
    auto bn1_out = std::make_shared<Tensor>(dims, input->Dtype(), device);
    const auto &cuda_stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();
    const int64_t total_elems = static_cast<int64_t>(bn1_out->NumElements());
    const int64_t HW = dims[2] * dims[3];
    const DataType w1_dt =
        bn1_weight ? bn1_weight->Dtype()
                   : (bn1_bias ? bn1_bias->Dtype() : DataType::kFLOAT32);
    if (total_elems > 0) {
      core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                                   DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
          {input->Dtype(), w1_dt},
          [=]<typename T, typename TWeight>() {
            const int blocks = static_cast<int>(CEIL_DIV(total_elems, 256));
            RecomputeBnActGeneralKernel<T, TWeight>
                <<<blocks, 256, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    bn1_weight
                        ? static_cast<const TWeight *>(bn1_weight->DataPtr())
                        : nullptr,
                    bn1_bias ? static_cast<const TWeight *>(bn1_bias->DataPtr())
                             : nullptr,
                    static_cast<const float *>(save_mean1->DataPtr()),
                    static_cast<const float *>(save_invstd1->DataPtr()),
                    static_cast<T *>(bn1_out->DataPtr()), total_elems, C, HW,
                    act1_type);
          },
          "CUDA FusedBNActDwConv3x3BNRecomputeY1");
    }
    const bool need_dy1 = need_grad_input || (bn1_weight != nullptr);
    auto [grad_bn1_out, grad_dw, grad_bn2_w, grad_bn2_b] =
        FusedDepthwiseConv3x3BNBackward(
            bn1_out, dw_weight, bn2_weight, bn2_bias, save_mean2, save_invstd2,
            grad_out_casted, stride, training, eps2, act2_type, need_dy1,
            need_grad_dw_weight);
    std::shared_ptr<Tensor> grad_x = nullptr;
    std::shared_ptr<Tensor> grad_bn1_w = nullptr;
    std::shared_ptr<Tensor> grad_bn1_b = nullptr;
    if (need_dy1) {
      auto [dx, dw1, db1] =
          Dispatcher::Instance()
              .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>>>(
                  {Device::DeviceType::kCUDA, "BatchNorm2dBackward"}, input,
                  bn1_weight, bn1_bias, save_mean1, save_invstd1, grad_bn1_out,
                  training, eps1, act1_type);
      if (need_grad_input) {
        grad_x = dx;
      }
      grad_bn1_w = dw1;
      grad_bn1_b = db1;
    }
    return {grad_x, grad_dw, grad_bn1_w, grad_bn1_b, grad_bn2_w, grad_bn2_b};
  }

  std::shared_ptr<Tensor> grad_input =
      need_grad_input ? std::make_shared<Tensor>(dims, input->Dtype(), device)
                      : nullptr;
  std::shared_ptr<Tensor> grad_dw_weight =
      need_grad_dw_weight ? std::make_shared<Tensor>(dw_weight->Dims(),
                                                     dw_weight->Dtype(), device)
                          : nullptr;
  std::shared_ptr<Tensor> grad_bn1_weight = nullptr;
  std::shared_ptr<Tensor> grad_bn1_bias = nullptr;
  if (bn1_weight) {
    grad_bn1_weight = std::make_shared<Tensor>(bn1_weight->Dims(),
                                               bn1_weight->Dtype(), device);
    grad_bn1_bias = std::make_shared<Tensor>(bn1_weight->Dims(),
                                             bn1_weight->Dtype(), device);
  }
  std::shared_ptr<Tensor> grad_bn2_weight = nullptr;
  std::shared_ptr<Tensor> grad_bn2_bias = nullptr;
  if (bn2_weight) {
    grad_bn2_weight = std::make_shared<Tensor>(bn2_weight->Dims(),
                                               bn2_weight->Dtype(), device);
    grad_bn2_bias = std::make_shared<Tensor>(bn2_weight->Dims(),
                                             bn2_weight->Dtype(), device);
  }

  if (grad_out_casted->NumElements() == 0) {
    return {grad_input,    grad_dw_weight,  grad_bn1_weight,
            grad_bn1_bias, grad_bn2_weight, grad_bn2_bias};
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>,
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>>(
      {input->Dtype(), dw_weight->Dtype()},
      [=]<typename T, typename TWeight>() {
        LaunchFusedBnDwBnBackwardTyped<T, TWeight>(
            device, cuda_stream, static_cast<const T *>(input->DataPtr()),
            static_cast<const TWeight *>(dw_weight->DataPtr()),
            bn1_weight ? static_cast<const TWeight *>(bn1_weight->DataPtr())
                       : nullptr,
            bn1_bias ? static_cast<const TWeight *>(bn1_bias->DataPtr())
                     : nullptr,
            bn2_weight ? static_cast<const TWeight *>(bn2_weight->DataPtr())
                       : nullptr,
            bn2_bias ? static_cast<const TWeight *>(bn2_bias->DataPtr())
                     : nullptr,
            static_cast<const float *>(save_mean1->DataPtr()),
            static_cast<const float *>(save_invstd1->DataPtr()),
            static_cast<const float *>(save_mean2->DataPtr()),
            static_cast<const float *>(save_invstd2->DataPtr()),
            static_cast<const T *>(grad_out_casted->DataPtr()),
            grad_input ? static_cast<T *>(grad_input->DataPtr()) : nullptr,
            grad_dw_weight ? static_cast<TWeight *>(grad_dw_weight->DataPtr())
                           : nullptr,
            grad_bn1_weight ? static_cast<TWeight *>(grad_bn1_weight->DataPtr())
                            : nullptr,
            grad_bn1_bias ? static_cast<TWeight *>(grad_bn1_bias->DataPtr())
                          : nullptr,
            grad_bn2_weight ? static_cast<TWeight *>(grad_bn2_weight->DataPtr())
                            : nullptr,
            grad_bn2_bias ? static_cast<TWeight *>(grad_bn2_bias->DataPtr())
                          : nullptr,
            N, C, H, stride, training, act1_type);
      },
      "CUDA FusedBNActDepthwiseConv3x3BNBackward");

  return {grad_input,    grad_dw_weight,  grad_bn1_weight,
          grad_bn1_bias, grad_bn2_weight, grad_bn2_bias};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FUSED_DW_BN_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FUSED_DW_BN_KERNEL(FusedDepthwiseConv3x3BNForward)
REGISTER_CUDA_FUSED_DW_BN_KERNEL(FusedDepthwiseConv3x3BNBackward)
REGISTER_CUDA_FUSED_DW_BN_KERNEL(FusedBNActDepthwiseConv3x3BNForward)
REGISTER_CUDA_FUSED_DW_BN_KERNEL(
    FusedBNActDepthwiseConv3x3BNForwardWithPreStats)
REGISTER_CUDA_FUSED_DW_BN_KERNEL(FusedBNActDepthwiseConv3x3BNBackward)

#undef REGISTER_CUDA_FUSED_DW_BN_KERNEL
