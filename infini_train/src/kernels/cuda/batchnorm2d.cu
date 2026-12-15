#include <algorithm>
#include <atomic>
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
template <typename T, int VecSize>
struct __align__(sizeof(T) * VecSize) AlignedBnVec {
  T val[VecSize];
};

template <typename T>
constexpr int kBnVecSize = 16 / sizeof(T);

template <typename T, int VecSize>
__device__ __forceinline__ void UnpackBnVec(const AlignedBnVec<T, VecSize> &v,
                                            float (&out)[VecSize]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16> && VecSize == 8) {
    const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(v.val);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
      out[i * 2] = f.x;
      out[i * 2 + 1] = f.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out[i] = common::cuda::Cast<float>(v.val[i]);
    }
  }
}

__device__ __forceinline__ float2 UnpackBf16x2Word(uint32_t w) {
  const __nv_bfloat16 lo =
      __ushort_as_bfloat16(static_cast<uint16_t>(w & 0xffffU));
  const __nv_bfloat16 hi = __ushort_as_bfloat16(static_cast<uint16_t>(w >> 16));
  return __bfloat1622float2(__halves2bfloat162(lo, hi));
}

__device__ __forceinline__ uint32_t PackBf16x2Word(float a, float b) {
  const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
  const uint16_t lo = __bfloat16_as_ushort(__low2bfloat16(h));
  const uint16_t hi = __bfloat16_as_ushort(__high2bfloat16(h));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

template <typename T, int VecSize>
__device__ __forceinline__ AlignedBnVec<T, VecSize> PackBnVec(
    const float (&in)[VecSize]) {
  AlignedBnVec<T, VecSize> v;
  if constexpr (std::is_same_v<T, __nv_bfloat16> && VecSize == 8) {
    __nv_bfloat162 *p = reinterpret_cast<__nv_bfloat162 *>(v.val);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p[i] = __float22bfloat162_rn(make_float2(in[i * 2], in[i * 2 + 1]));
    }
  } else {
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      v.val[i] = common::cuda::Cast<T>(in[i]);
    }
  }
  return v;
}

template <int ActType>
__device__ __forceinline__ float ApplyBnActFwdFloat(float raw_val) {
  if constexpr (ActType == 0) {
    return raw_val;
  } else if constexpr (ActType == 1) {
    return raw_val <= 0.0f ? 0.0f : raw_val;
  } else {
    return raw_val <= 0.0f ? 0.0f : (raw_val >= 6.0f ? 6.0f : raw_val);
  }
}

inline bool Is16ByteAligned(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

// Stream-safe per-thread, per-device grow-only scratch cache to eliminate
// per-layer cudaMallocAsync/cudaFreeAsync overhead across 52+ BN layers.
void *GetBatchNormScratch(const Device &device, int slot, size_t bytes) {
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

// Self-resetting zero-initialized per-channel arrival counters for
// deterministic last-block fused finalize (100% CUDA Graph safe: every kernel
// launch leaves all counters at 0 via atomicExch before exiting).
int32_t *GetBatchNormDoneCounters(const Device &device, int64_t num_channels,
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

struct FastDivMod {
  int32_t d;
  uint32_t mul;
  uint32_t shift;

  explicit FastDivMod(int64_t divisor) : d(static_cast<int32_t>(divisor)) {
    CHECK_GT(divisor, 0);
    if (d == 1) {
      mul = 0;
      shift = 0;
    } else {
      uint32_t l = 0;
      uint32_t v = static_cast<uint32_t>(d - 1);
      while (v > 0) {
        v >>= 1;
        ++l;
      }
      shift = l - 1;
      mul = static_cast<uint32_t>(
          ((1ULL << (32 + shift)) + static_cast<uint64_t>(d) - 1ULL) /
          static_cast<uint64_t>(d));
    }
  }

  __device__ __forceinline__ int32_t Div(int32_t n) const {
    return (d == 1) ? n
                    : static_cast<int32_t>(
                          __umulhi(static_cast<uint32_t>(n), mul) >> shift);
  }

  __device__ __forceinline__ void DivMod(int32_t n, int32_t &q,
                                         int32_t &r) const {
    q = Div(n);
    r = n - q * d;
  }
};

inline int32_t ExactLog2OrNeg1(int64_t v) {
  if (v <= 0 || (v & (v - 1)) != 0) {
    return -1;
  }
  int32_t shift = 0;
  while ((v >> shift) > 1) {
    ++shift;
  }
  return shift;
}

__device__ __forceinline__ int64_t BnVecIdx(int32_t m, int32_t c, int32_t C,
                                            FastDivMod hw_v_div,
                                            int32_t hw_v_shift) {
  if (hw_v_shift >= 0) {
    const int32_t n = m >> hw_v_shift;
    const int32_t hw_v = m & ((1 << hw_v_shift) - 1);
    return ((static_cast<int64_t>(n) * C + c) << hw_v_shift) + hw_v;
  }
  int32_t n, hw_v;
  hw_v_div.DivMod(m, n, hw_v);
  return (static_cast<int64_t>(n) * C + c) * hw_v_div.d + hw_v;
}

inline int64_t GetBnRegCacheMaxMvFwd() {
  static const int64_t max_mv = []() -> int64_t {
    const char *env = std::getenv("INFINITRAIN_BN_REG_MAX_MV_FWD");
    if (env != nullptr) {
      const long long v = std::strtoll(env, nullptr, 10);
      if (v >= 0 && v <= 8192) {
        return static_cast<int64_t>(v);
      }
    }
    return 4096;
  }();
  return max_mv;
}

inline int64_t GetBnRegCacheMaxMvBwd() {
  static const int64_t max_mv = []() -> int64_t {
    const char *env = std::getenv("INFINITRAIN_BN_REG_MAX_MV_BWD");
    if (env != nullptr) {
      const long long v = std::strtoll(env, nullptr, 10);
      if (v >= 0 && v <= 8192) {
        return static_cast<int64_t>(v);
      }
    }
    return 2048;
  }();
  return max_mv;
}

inline bool UseBnHybridSmemBwd4096() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_SMEM_BWD4096");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseBnPlaneApply() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_PLANE_APPLY");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline int GetDeviceSmCount(int device_idx) {
  if (device_idx < 0 || device_idx >= 64) {
    return 0;
  }
  static std::atomic<int> sm_counts[64]{};
  int cached = sm_counts[device_idx].load(std::memory_order_acquire);
  if (cached > 0) {
    return cached;
  }
  int count = 0;
  if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount,
                             device_idx) != cudaSuccess ||
      count <= 0) {
    cudaGetLastError();
    return 0;
  }
  sm_counts[device_idx].store(count, std::memory_order_release);
  return count;
}

template <auto KernelPtr>
inline bool ConfigureBnHybridSmem(int device_idx) {
  if (device_idx < 0 || device_idx >= 64) {
    return false;
  }
  static std::atomic<uint64_t> ready_mask{0};
  static std::atomic<uint64_t> failed_mask{0};
  const uint64_t bit = 1ULL << static_cast<unsigned int>(device_idx);
  if ((ready_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
    return true;
  }
  if ((failed_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
    return false;
  }
  int max_optin = 0;
  if (cudaDeviceGetAttribute(&max_optin,
                             cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             device_idx) != cudaSuccess ||
      max_optin < 65536 + 1024) {
    failed_mask.fetch_or(bit, std::memory_order_release);
    return false;
  }
  if (cudaFuncSetAttribute(reinterpret_cast<const void *>(KernelPtr),
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           65536) != cudaSuccess) {
    cudaGetLastError();
    failed_mask.fetch_or(bit, std::memory_order_release);
    return false;
  }
  ready_mask.fetch_or(bit, std::memory_order_release);
  return true;
}

inline bool UseBnWave512Fwd() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_WAVE512_FWD");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseBnHalfRegBwd4096() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_HALF_REG_BWD4096");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseBnFused512Bwd() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_FUSED_512_BWD");
    if (env != nullptr) {
      return env[0] != '0';
    }
    const char *legacy = std::getenv("INFINITRAIN_BN_FUSED_512");
    return legacy == nullptr || legacy[0] != '0';
  }();
  return enabled;
}

inline bool UseBnFusedFinalize() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_FUSED_FINALIZE");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseBnWave128Partial() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_WAVE128_PARTIAL");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseBnPlaneLdcs() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_PLANE_LDCS");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseBnFwdPlaneLdcs() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_FWD_PLANE_LDCS");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseBnSpBwdLdcs() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_SP_BWD_LDCS");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseBnAddActPartialLdcs() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_BN_ADDACT_PARTIAL_LDCS");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

template <bool UseLdcs, typename T, int VecSize>
__device__ __forceinline__ AlignedBnVec<T, VecSize> LoadBnVecStream(
    const AlignedBnVec<T, VecSize> *ptr, int64_t idx) {
  if constexpr (UseLdcs && std::is_same_v<T, float> && VecSize == 4) {
    const float4 f = __ldcs(reinterpret_cast<const float4 *>(ptr + idx));
    AlignedBnVec<T, VecSize> out;
    out.val[0] = f.x;
    out.val[1] = f.y;
    out.val[2] = f.z;
    out.val[3] = f.w;
    return out;
  } else if constexpr (UseLdcs && std::is_same_v<T, __nv_bfloat16> &&
                       VecSize == 8) {
    const uint4 u = __ldcs(reinterpret_cast<const uint4 *>(ptr + idx));
    AlignedBnVec<T, VecSize> out;
    const uint32_t words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out.val[2 * i] =
          __ushort_as_bfloat16(static_cast<unsigned short>(words[i] & 0xffffU));
      out.val[2 * i + 1] =
          __ushort_as_bfloat16(static_cast<unsigned short>(words[i] >> 16));
    }
    return out;
  } else {
    return ptr[idx];
  }
}

inline int64_t ChooseBatchNormWave128SplitBlocks(int64_t N, int64_t C,
                                                 int sm_count) {
  const int64_t max_wave1 =
      (sm_count > 0) ? (static_cast<int64_t>(sm_count) * 12) : 2040;
  for (int64_t b = 32; b >= 2; b >>= 1) {
    if ((N % b) == 0 && b * C <= max_wave1) {
      return b;
    }
  }
  return 0;
}

// Pure-FP32 warp-shuffle block pair-sum reduction. Eliminates FP64 Welford
// merge / cub::BlockReduce<double> overhead on consumer GPUs (1:64 FP64 rate).
template <int BLOCK_SIZE>
__device__ __forceinline__ void BlockReduceSum2FP32(float &v0, float &v1) {
  static_assert(BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024,
                "BLOCK_SIZE must be a multiple of 32 and <= 1024");
  constexpr int kNumWarps = BLOCK_SIZE / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v0 += __shfl_down_sync(0xffffffffU, v0, offset);
    v1 += __shfl_down_sync(0xffffffffU, v1, offset);
  }
  if constexpr (kNumWarps > 1) {
    __shared__ float smem0[kNumWarps];
    __shared__ float smem1[kNumWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
      smem0[warp] = v0;
      smem1[warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
      v0 = (lane < kNumWarps) ? smem0[lane] : 0.0f;
      v1 = (lane < kNumWarps) ? smem1[lane] : 0.0f;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v0 += __shfl_down_sync(0xffffffffU, v0, offset);
        v1 += __shfl_down_sync(0xffffffffU, v1, offset);
      }
    }
  }
}

template <typename T, int ActType>
__device__ __forceinline__ T ApplyBnActFwd(float raw_val) {
  if constexpr (ActType == 0) {
    return common::cuda::Cast<T>(raw_val);
  } else if constexpr (ActType == 1) {
    // IEEE-754: NaN <= 0.0f is false, preserving NaN without extra isnan().
    return common::cuda::Cast<T>(raw_val <= 0.0f ? 0.0f : raw_val);
  } else {
    const float clamped =
        raw_val <= 0.0f ? 0.0f : (raw_val >= 6.0f ? 6.0f : raw_val);
    return common::cuda::Cast<T>(clamped);
  }
}

template <typename T, int ActType>
__device__ __forceinline__ float MaskBnActDy(float x_f, float scale,
                                             float shift, float dy_f) {
  if constexpr (ActType == 0) {
    return dy_f;
  } else {
    const float v = common::cuda::Cast<float>(
        common::cuda::Cast<T>(fmaf(x_f, scale, shift)));
    if constexpr (ActType == 1) {
      return !(v <= 0.0f) ? dy_f : 0.0f;
    } else {
      return (!(v <= 0.0f) && !(v >= 6.0f)) ? dy_f : 0.0f;
    }
  }
}

template <typename T, int VecSize, int ActType>
__device__ __forceinline__ void MaskBnActDyVec(const float (&xf)[VecSize],
                                               const float (&dyf)[VecSize],
                                               float scale, float shift,
                                               float (&out_dy)[VecSize]) {
  if constexpr (ActType == 0) {
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out_dy[i] = dyf[i];
    }
  } else if constexpr (std::is_same_v<T, __nv_bfloat16> && VecSize == 8) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float r0 = fmaf(xf[k * 2], scale, shift);
      const float r1 = fmaf(xf[k * 2 + 1], scale, shift);
      const float2 v =
          __bfloat1622float2(__float22bfloat162_rn(make_float2(r0, r1)));
      if constexpr (ActType == 1) {
        out_dy[k * 2] = !(v.x <= 0.0f) ? dyf[k * 2] : 0.0f;
        out_dy[k * 2 + 1] = !(v.y <= 0.0f) ? dyf[k * 2 + 1] : 0.0f;
      } else {
        out_dy[k * 2] = (!(v.x <= 0.0f) && !(v.x >= 6.0f)) ? dyf[k * 2] : 0.0f;
        out_dy[k * 2 + 1] =
            (!(v.y <= 0.0f) && !(v.y >= 6.0f)) ? dyf[k * 2 + 1] : 0.0f;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out_dy[i] = MaskBnActDy<T, ActType>(xf[i], scale, shift, dyf[i]);
    }
  }
}

template <int ActType>
__device__ __forceinline__ float MaskFromY(float y_f, float dy_f) {
  if constexpr (ActType == 1) {
    return !(y_f <= 0.0f) ? dy_f : 0.0f;
  } else {
    return (!(y_f <= 0.0f) && !(y_f >= 6.0f)) ? dy_f : 0.0f;
  }
}

template <typename Fn>
inline void DispatchBool(bool flag, Fn &&fn) {
  if (flag) {
    fn.template operator()<true>();
  } else {
    fn.template operator()<false>();
  }
}

template <typename Fn>
inline void DispatchActType(int32_t act_type, Fn &&fn) {
  switch (act_type) {
    case 0:
      fn.template operator()<0>();
      break;
    case 1:
      fn.template operator()<1>();
      break;
    case 2:
      fn.template operator()<2>();
      break;
    default:
      LOG(FATAL) << "Unsupported BatchNorm2d act_type=" << act_type;
  }
}

// ----------------------------------------------------------------------------
// Forward Statistics Kernels (Scalar & 128-bit Vectorized)
// ----------------------------------------------------------------------------

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dWelfordPartialKernel(
    const T *__restrict__ x_ptr, int32_t N, int32_t C, FastDivMod hw_div,
    int32_t blocks_per_c, float *__restrict__ partial_buf) {
  const int32_t bc = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const int32_t HW = hw_div.d;
  const int32_t M = N * HW;
  const int32_t chunk_start =
      static_cast<int32_t>((static_cast<int64_t>(M) * bc) / blocks_per_c);
  const int32_t chunk_end =
      static_cast<int32_t>((static_cast<int64_t>(M) * (bc + 1)) / blocks_per_c);

  const float shift_val =
      common::cuda::Cast<float>(x_ptr[static_cast<int64_t>(c) * HW]);
  float sum = 0.0f;
  float sq_sum = 0.0f;

  for (int32_t m = chunk_start + threadIdx.x; m < chunk_end; m += BLOCK_SIZE) {
    int32_t n, hw;
    hw_div.DivMod(m, n, hw);
    const float d = common::cuda::Cast<float>(
                        x_ptr[(static_cast<int64_t>(n) * C + c) * HW + hw]) -
                    shift_val;
    sum += d;
    sq_sum = fmaf(d, d, sq_sum);
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(sum, sq_sum);
  if (threadIdx.x == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    partial_buf[out_idx] = sum;
    partial_buf[stride + out_idx] = sq_sum;
    if (bc == 0) {
      partial_buf[2 * stride + c] = shift_val;
    }
  }
}

template <int BLOCK_SIZE, typename T, int VecSize>
__global__ void BatchNorm2dWelfordPartialVecKernel(
    const T *__restrict__ x_ptr, int32_t N, int32_t C, FastDivMod hw_v_div,
    int32_t hw_v_shift, int32_t blocks_per_c, float *__restrict__ partial_buf,
    int32_t *__restrict__ done_cnt, double inv_M, double inv_M_unbiased,
    float *__restrict__ save_mean, float *__restrict__ save_invstd,
    float *__restrict__ running_mean, float *__restrict__ running_var,
    int64_t *__restrict__ num_batches_tracked, float momentum, float eps) {
  using VecT = AlignedBnVec<T, VecSize>;
  constexpr bool kBf16x8 = std::is_same_v<T, __nv_bfloat16> && VecSize == 8;
  __shared__ int32_t s_is_last;

  const int32_t bc = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const int32_t HW_v = hw_v_div.d;
  const float shift_val =
      common::cuda::Cast<float>(x_v[static_cast<int64_t>(c) * HW_v].val[0]);
  float sum = 0.0f;
  float sq_sum = 0.0f;

  auto accum_at = [&](int64_t off) {
    if constexpr (kBf16x8) {
      const uint4 v = reinterpret_cast<const uint4 *>(x_ptr)[off];
      auto accum_w = [&](uint32_t w) {
        const float2 f = UnpackBf16x2Word(w);
        const float d0 = f.x - shift_val;
        sum += d0;
        sq_sum = fmaf(d0, d0, sq_sum);
        const float d1 = f.y - shift_val;
        sum += d1;
        sq_sum = fmaf(d1, d1, sq_sum);
      };
      accum_w(v.x);
      accum_w(v.y);
      accum_w(v.z);
      accum_w(v.w);
    } else {
      const VecT v = x_v[off];
      float xf[VecSize];
      UnpackBnVec<T, VecSize>(v, xf);
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        const float d = xf[i] - shift_val;
        sum += d;
        sq_sum = fmaf(d, d, sq_sum);
      }
    }
  };

  if ((HW_v % BLOCK_SIZE) == 0 && (N % blocks_per_c) == 0) {
    const int32_t n_per_blk = N / blocks_per_c;
    const int32_t n_start = bc * n_per_blk;
    const int64_t img_stride = static_cast<int64_t>(C) * HW_v;
    int64_t base = (static_cast<int64_t>(n_start) * C + c) * HW_v + threadIdx.x;
    for (int32_t it = 0; it < n_per_blk; ++it, base += img_stride) {
      for (int32_t h = 0; h < HW_v; h += BLOCK_SIZE) {
        accum_at(base + h);
      }
    }
  } else {
    const int32_t M_v = N * HW_v;
    const int32_t chunk_start =
        static_cast<int32_t>((static_cast<int64_t>(M_v) * bc) / blocks_per_c);
    const int32_t chunk_end = static_cast<int32_t>(
        (static_cast<int64_t>(M_v) * (bc + 1)) / blocks_per_c);
    for (int32_t m = chunk_start + threadIdx.x; m < chunk_end;
         m += BLOCK_SIZE) {
      accum_at(BnVecIdx(m, c, C, hw_v_div, hw_v_shift));
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(sum, sq_sum);
  if (threadIdx.x == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    if (done_cnt != nullptr) {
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
    } else {
      partial_buf[out_idx] = sum;
      partial_buf[stride + out_idx] = sq_sum;
      if (bc == 0) {
        partial_buf[2 * stride + c] = shift_val;
      }
    }
  }
  if (done_cnt != nullptr) {
    __syncthreads();
    if (s_is_last != 0 && threadIdx.x < 32) {
      const int32_t lane = static_cast<int32_t>(threadIdx.x);
      const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
      float f_sum = 0.0f;
      float f_sq = 0.0f;
      if (lane < blocks_per_c) {
        const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + lane;
        f_sum = __ldcg(partial_buf + idx);
        f_sq = __ldcg(partial_buf + stride + idx);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        f_sum += __shfl_down_sync(0xffffffffU, f_sum, offset);
        f_sq += __shfl_down_sync(0xffffffffU, f_sq, offset);
      }
      if (lane == 0 && inv_M > 0.0) {
        const double d_sum = static_cast<double>(f_sum);
        const double d_sq = static_cast<double>(f_sq);
        const double d_shift = static_cast<double>(shift_val);
        const double delta_mean = d_sum * inv_M;
        const float mean = static_cast<float>(d_shift + delta_mean);
        const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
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
      }
    }
  }
}

template <int BLOCK_SIZE>
__global__ void BatchNorm2dFinalizeStatsKernel(
    const float *__restrict__ partial_buf, double inv_M, double inv_M_unbiased,
    int32_t C, int32_t blocks_per_c, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int64_t *__restrict__ num_batches_tracked,
    float momentum, float eps) {
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
  float sum = 0.0f;
  float sq_sum = 0.0f;
  for (int32_t bc = threadIdx.x; bc < blocks_per_c; bc += BLOCK_SIZE) {
    const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    sum += partial_buf[idx];
    sq_sum += partial_buf[stride + idx];
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(sum, sq_sum);
  if (threadIdx.x == 0 && inv_M > 0.0) {
    const double d_sum = static_cast<double>(sum);
    const double d_sq = static_cast<double>(sq_sum);
    const double d_shift = static_cast<double>(partial_buf[2 * stride + c]);
    const double delta_mean = d_sum * inv_M;
    const float mean = static_cast<float>(d_shift + delta_mean);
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

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dSinglePassStatsKernel(
    const T *__restrict__ x_ptr, int32_t N, int32_t C, FastDivMod hw_div,
    double inv_M, double inv_M_unbiased, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int64_t *__restrict__ num_batches_tracked,
    float momentum, float eps) {
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const int32_t HW = hw_div.d;
  const int32_t M = N * HW;
  const float shift_val =
      common::cuda::Cast<float>(x_ptr[static_cast<int64_t>(c) * HW]);
  float sum = 0.0f;
  float sq_sum = 0.0f;

  for (int32_t m = threadIdx.x; m < M; m += BLOCK_SIZE) {
    int32_t n, hw;
    hw_div.DivMod(m, n, hw);
    const float d = common::cuda::Cast<float>(
                        x_ptr[(static_cast<int64_t>(n) * C + c) * HW + hw]) -
                    shift_val;
    sum += d;
    sq_sum = fmaf(d, d, sq_sum);
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(sum, sq_sum);
  if (threadIdx.x == 0 && inv_M > 0.0) {
    const double d_sum = static_cast<double>(sum);
    const double d_sq = static_cast<double>(sq_sum);
    const double delta_mean = d_sum * inv_M;
    const float out_mean =
        static_cast<float>(static_cast<double>(shift_val) + delta_mean);
    const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
    const float var = static_cast<float>(m2 * inv_M);
    const float invstd = 1.0f / sqrtf(var + eps);
    save_mean[c] = out_mean;
    save_invstd[c] = invstd;
    if (running_mean != nullptr && running_var != nullptr) {
      const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
      running_mean[c] =
          (1.0f - momentum) * running_mean[c] + momentum * out_mean;
      running_var[c] =
          (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
    }
    if (c == 0 && num_batches_tracked != nullptr) {
      *num_batches_tracked += 1;
    }
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, int MAX_ITERS, bool HasAdd, int MIN_BLOCKS = 1>
__global__
__launch_bounds__(BLOCK_SIZE, MIN_BLOCKS) void BatchNorm2dSinglePassRegCachedForwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ add_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift, double inv_M,
    double inv_M_unbiased, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int64_t *__restrict__ num_batches_tracked,
    T *__restrict__ y_ptr, float momentum, float eps) {
  using VecT = AlignedBnVec<T, VecSize>;
  constexpr bool kBf16x8 = std::is_same_v<T, __nv_bfloat16> && VecSize == 8;
  using CacheT = std::conditional_t<kBf16x8, uint4, VecT>;
  __shared__ float s_scale;
  __shared__ float s_shift;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *add_v =
      HasAdd ? reinterpret_cast<const VecT *>(add_ptr) : nullptr;
  VecT *y_v = reinterpret_cast<VecT *>(y_ptr);
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = N * HW_v;
  const float shift_val =
      common::cuda::Cast<float>(x_v[static_cast<int64_t>(c) * HW_v].val[0]);

  CacheT vx_reg[MAX_ITERS];
  float sum = 0.0f;
  float sq_sum = 0.0f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
    if (m < M_v) {
      const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
      if constexpr (kBf16x8) {
        const uint4 v = reinterpret_cast<const uint4 *>(x_ptr)[idx];
        vx_reg[it] = v;
        auto accum_word = [&](uint32_t w) {
          const float2 f = UnpackBf16x2Word(w);
          const float d0 = f.x - shift_val;
          sum += d0;
          sq_sum = fmaf(d0, d0, sq_sum);
          const float d1 = f.y - shift_val;
          sum += d1;
          sq_sum = fmaf(d1, d1, sq_sum);
        };
        accum_word(v.x);
        accum_word(v.y);
        accum_word(v.z);
        accum_word(v.w);
      } else {
        const VecT v = x_v[idx];
        vx_reg[it] = v;
        float xf[VecSize];
        UnpackBnVec<T, VecSize>(v, xf);
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          const float d = xf[i] - shift_val;
          sum += d;
          sq_sum = fmaf(d, d, sq_sum);
        }
      }
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(sum, sq_sum);
  if (threadIdx.x == 0 && inv_M > 0.0) {
    const double d_sum = static_cast<double>(sum);
    const double d_sq = static_cast<double>(sq_sum);
    const double delta_mean = d_sum * inv_M;
    const float out_mean =
        static_cast<float>(static_cast<double>(shift_val) + delta_mean);
    const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
    const float var = static_cast<float>(m2 * inv_M);
    const float invstd = 1.0f / sqrtf(var + eps);
    save_mean[c] = out_mean;
    save_invstd[c] = invstd;
    if (running_mean != nullptr && running_var != nullptr) {
      const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
      running_mean[c] =
          (1.0f - momentum) * running_mean[c] + momentum * out_mean;
      running_var[c] =
          (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
    }
    if (c == 0 && num_batches_tracked != nullptr) {
      *num_batches_tracked += 1;
    }
    const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
    const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const float sc = gamma * invstd;
    s_scale = sc;
    s_shift = fmaf(-out_mean, sc, beta);
  }
  __syncthreads();

  const float scale = s_scale;
  const float shift = s_shift;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
    if (m < M_v) {
      const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
      if constexpr (kBf16x8) {
        const uint4 vx = vx_reg[it];
        const uint4 va = HasAdd ? reinterpret_cast<const uint4 *>(add_ptr)[idx]
                                : make_uint4(0U, 0U, 0U, 0U);
        auto norm_word = [&](uint32_t wx, uint32_t wa) -> uint32_t {
          const float2 fx = UnpackBf16x2Word(wx);
          float r0 = fmaf(fx.x, scale, shift);
          float r1 = fmaf(fx.y, scale, shift);
          if constexpr (HasAdd) {
            const float2 fa = UnpackBf16x2Word(wa);
            r0 += fa.x;
            r1 += fa.y;
          }
          return PackBf16x2Word(ApplyBnActFwdFloat<ActType>(r0),
                                ApplyBnActFwdFloat<ActType>(r1));
        };
        reinterpret_cast<uint4 *>(y_ptr)[idx] =
            make_uint4(norm_word(vx.x, va.x), norm_word(vx.y, va.y),
                       norm_word(vx.z, va.z), norm_word(vx.w, va.w));
      } else {
        const VecT vx = vx_reg[it];
        float xf[VecSize];
        UnpackBnVec<T, VecSize>(vx, xf);
        float addf[VecSize];
        if constexpr (HasAdd) {
          UnpackBnVec<T, VecSize>(add_v[idx], addf);
        }
        float yf[VecSize];
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          float raw = fmaf(xf[i], scale, shift);
          if constexpr (HasAdd) {
            raw += addf[i];
          }
          yf[i] = ApplyBnActFwdFloat<ActType>(raw);
        }
        y_v[idx] = PackBnVec<T, VecSize>(yf);
      }
    }
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, bool HasAdd>
__global__ void BatchNorm2dSinglePassFusedForwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ add_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift, double inv_M,
    double inv_M_unbiased, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int64_t *__restrict__ num_batches_tracked,
    T *__restrict__ y_ptr, float momentum, float eps) {
  using VecT = AlignedBnVec<T, VecSize>;
  __shared__ float s_scale;
  __shared__ float s_shift;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *add_v =
      HasAdd ? reinterpret_cast<const VecT *>(add_ptr) : nullptr;
  VecT *y_v = reinterpret_cast<VecT *>(y_ptr);
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = N * HW_v;
  const float shift_val =
      common::cuda::Cast<float>(x_v[static_cast<int64_t>(c) * HW_v].val[0]);
  float sum = 0.0f;
  float sq_sum = 0.0f;

  for (int32_t m = threadIdx.x; m < M_v; m += BLOCK_SIZE) {
    const VecT v = x_v[BnVecIdx(m, c, C, hw_v_div, hw_v_shift)];
    float xf[VecSize];
    UnpackBnVec<T, VecSize>(v, xf);
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const float d = xf[i] - shift_val;
      sum += d;
      sq_sum = fmaf(d, d, sq_sum);
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(sum, sq_sum);
  if (threadIdx.x == 0 && inv_M > 0.0) {
    const double d_sum = static_cast<double>(sum);
    const double d_sq = static_cast<double>(sq_sum);
    const double delta_mean = d_sum * inv_M;
    const float out_mean =
        static_cast<float>(static_cast<double>(shift_val) + delta_mean);
    const double m2 = fmax(0.0, d_sq - d_sum * delta_mean);
    const float var = static_cast<float>(m2 * inv_M);
    const float invstd = 1.0f / sqrtf(var + eps);
    save_mean[c] = out_mean;
    save_invstd[c] = invstd;
    if (running_mean != nullptr && running_var != nullptr) {
      const float unbiased_var = static_cast<float>(m2 * inv_M_unbiased);
      running_mean[c] =
          (1.0f - momentum) * running_mean[c] + momentum * out_mean;
      running_var[c] =
          (1.0f - momentum) * running_var[c] + momentum * unbiased_var;
    }
    if (c == 0 && num_batches_tracked != nullptr) {
      *num_batches_tracked += 1;
    }
    const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
    const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const float sc = gamma * invstd;
    s_scale = sc;
    s_shift = fmaf(-out_mean, sc, beta);
  }
  __syncthreads();

  const float scale = s_scale;
  const float shift = s_shift;
  for (int32_t m = threadIdx.x; m < M_v; m += BLOCK_SIZE) {
    const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
    const VecT vx = x_v[idx];
    float xf[VecSize];
    UnpackBnVec<T, VecSize>(vx, xf);
    float addf[VecSize];
    if constexpr (HasAdd) {
      UnpackBnVec<T, VecSize>(add_v[idx], addf);
    }
    float yf[VecSize];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      float raw = fmaf(xf[i], scale, shift);
      if constexpr (HasAdd) {
        raw += addf[i];
      }
      yf[i] = ApplyBnActFwdFloat<ActType>(raw);
    }
    y_v[idx] = PackBnVec<T, VecSize>(yf);
  }
}

__global__ void BatchNorm2dEvalStatsKernel(
    const float *__restrict__ running_mean,
    const float *__restrict__ running_var, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, int64_t C, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c < C) {
    save_mean[c] = running_mean[c];
    save_invstd[c] = 1.0f / sqrtf(running_var[c] + eps);
  }
}

// ----------------------------------------------------------------------------
// Forward Apply Kernels (Fused optional ReLU / ReLU6, Scalar & Vectorized)
// ----------------------------------------------------------------------------

template <typename T, typename TWeight, int ActType, bool HasAdd>
__global__ void BatchNorm2dForwardApplyKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ add_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    T *__restrict__ y_ptr, int32_t N, int32_t C, FastDivMod hw_div) {
  const int32_t HW = hw_div.d;
  const int32_t M = N * HW;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const float mean = save_mean[c];
    const float invstd = save_invstd[c];
    const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
    const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const float scale = gamma * invstd;
    const float shift = fmaf(-mean, scale, beta);
    for (int32_t m = col0; m < M; m += col_stride) {
      int32_t n, hw;
      hw_div.DivMod(m, n, hw);
      const int64_t idx = (static_cast<int64_t>(n) * C + c) * HW + hw;
      float raw = fmaf(common::cuda::Cast<float>(x_ptr[idx]), scale, shift);
      if constexpr (HasAdd) {
        raw += common::cuda::Cast<float>(add_ptr[idx]);
      }
      y_ptr[idx] = ApplyBnActFwd<T, ActType>(raw);
    }
  }
}

template <typename T, typename TWeight, int VecSize, int ActType, bool HasAdd>
__global__ void BatchNorm2dForwardApplyVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ add_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    T *__restrict__ y_ptr, int64_t total_vecs, FastDivMod hw_v_div,
    int32_t hw_v_shift, FastDivMod c_div, int32_t c_shift) {
  using VecT = AlignedBnVec<T, VecSize>;
  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *add_v =
      HasAdd ? reinterpret_cast<const VecT *>(add_ptr) : nullptr;
  VecT *y_v = reinterpret_cast<VecT *>(y_ptr);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_vecs; idx += stride) {
    const int32_t nc = (hw_v_shift >= 0)
                           ? static_cast<int32_t>(idx >> hw_v_shift)
                           : hw_v_div.Div(static_cast<int32_t>(idx));
    int32_t c;
    if (c_shift >= 0) {
      c = nc & ((1 << c_shift) - 1);
    } else {
      int32_t n_unused;
      c_div.DivMod(nc, n_unused, c);
    }
    const float mean = __ldg(save_mean + c);
    const float invstd = __ldg(save_invstd + c);
    const float gamma =
        w_ptr ? common::cuda::Cast<float>(__ldg(w_ptr + c)) : 1.0f;
    const float beta =
        b_ptr ? common::cuda::Cast<float>(__ldg(b_ptr + c)) : 0.0f;
    const float scale = gamma * invstd;
    const float shift = fmaf(-mean, scale, beta);
    const VecT vx = x_v[idx];
    float xf[VecSize];
    UnpackBnVec<T, VecSize>(vx, xf);
    float addf[VecSize];
    if constexpr (HasAdd) {
      UnpackBnVec<T, VecSize>(add_v[idx], addf);
    }
    float yf[VecSize];
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      float raw = fmaf(xf[i], scale, shift);
      if constexpr (HasAdd) {
        raw += addf[i];
      }
      yf[i] = ApplyBnActFwdFloat<ActType>(raw);
    }
    y_v[idx] = PackBnVec<T, VecSize>(yf);
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, bool HasAdd, bool ExactOneIter, bool UseLdcs = true>
__global__
__launch_bounds__(BLOCK_SIZE, 4) void BatchNorm2dForwardApplyPlaneVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ add_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    T *__restrict__ y_ptr, int32_t C, int32_t HW_v) {
  using VecT = AlignedBnVec<T, VecSize>;
  constexpr bool kBf16x8 = std::is_same_v<T, __nv_bfloat16> && VecSize == 8;
  constexpr bool kFp32x4 = std::is_same_v<T, float> && VecSize == 4;
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t n = static_cast<int32_t>(blockIdx.y);
  const float mean = __ldg(save_mean + c);
  const float invstd = __ldg(save_invstd + c);
  const float gamma =
      w_ptr ? common::cuda::Cast<float>(__ldg(w_ptr + c)) : 1.0f;
  const float beta = b_ptr ? common::cuda::Cast<float>(__ldg(b_ptr + c)) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = fmaf(-mean, scale, beta);
  const int64_t plane_base = (static_cast<int64_t>(n) * C + c) * HW_v;

  auto apply_one = [&](int64_t idx) {
    if constexpr (kBf16x8) {
      const uint4 vx =
          UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(x_ptr) + idx)
                  : reinterpret_cast<const uint4 *>(x_ptr)[idx];
      uint4 va{};
      if constexpr (HasAdd) {
        va = UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(add_ptr) + idx)
                     : reinterpret_cast<const uint4 *>(add_ptr)[idx];
      }
      auto apply_word = [&](uint32_t wx, uint32_t wa) -> uint32_t {
        const float2 fx = UnpackBf16x2Word(wx);
        float r0 = fmaf(fx.x, scale, shift);
        float r1 = fmaf(fx.y, scale, shift);
        if constexpr (HasAdd) {
          const float2 fa = UnpackBf16x2Word(wa);
          r0 += fa.x;
          r1 += fa.y;
        }
        return PackBf16x2Word(ApplyBnActFwdFloat<ActType>(r0),
                              ApplyBnActFwdFloat<ActType>(r1));
      };
      reinterpret_cast<uint4 *>(y_ptr)[idx] =
          make_uint4(apply_word(vx.x, va.x), apply_word(vx.y, va.y),
                     apply_word(vx.z, va.z), apply_word(vx.w, va.w));
    } else if constexpr (kFp32x4) {
      const float4 vx =
          UseLdcs ? __ldcs(reinterpret_cast<const float4 *>(x_ptr) + idx)
                  : reinterpret_cast<const float4 *>(x_ptr)[idx];
      float r0 = fmaf(vx.x, scale, shift);
      float r1 = fmaf(vx.y, scale, shift);
      float r2 = fmaf(vx.z, scale, shift);
      float r3 = fmaf(vx.w, scale, shift);
      if constexpr (HasAdd) {
        const float4 va =
            UseLdcs ? __ldcs(reinterpret_cast<const float4 *>(add_ptr) + idx)
                    : reinterpret_cast<const float4 *>(add_ptr)[idx];
        r0 += va.x;
        r1 += va.y;
        r2 += va.z;
        r3 += va.w;
      }
      reinterpret_cast<float4 *>(y_ptr)[idx] = make_float4(
          ApplyBnActFwdFloat<ActType>(r0), ApplyBnActFwdFloat<ActType>(r1),
          ApplyBnActFwdFloat<ActType>(r2), ApplyBnActFwdFloat<ActType>(r3));
    } else {
      const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
      const VecT *add_v =
          HasAdd ? reinterpret_cast<const VecT *>(add_ptr) : nullptr;
      VecT *y_v = reinterpret_cast<VecT *>(y_ptr);
      float xf[VecSize];
      UnpackBnVec<T, VecSize>(x_v[idx], xf);
      float addf[VecSize];
      if constexpr (HasAdd) {
        UnpackBnVec<T, VecSize>(add_v[idx], addf);
      }
      float yf[VecSize];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        float raw = fmaf(xf[i], scale, shift);
        if constexpr (HasAdd) {
          raw += addf[i];
        }
        yf[i] = ApplyBnActFwdFloat<ActType>(raw);
      }
      y_v[idx] = PackBnVec<T, VecSize>(yf);
    }
  };

  if constexpr (ExactOneIter) {
    apply_one(plane_base + static_cast<int32_t>(threadIdx.x));
  } else {
    for (int32_t hw = static_cast<int32_t>(threadIdx.x); hw < HW_v;
         hw += BLOCK_SIZE) {
      apply_one(plane_base + hw);
    }
  }
}

// ----------------------------------------------------------------------------
// Backward Reduce & Input Kernels (Fused optional ReLU / ReLU6, Scalar & Vec)
// ----------------------------------------------------------------------------

template <int BLOCK_SIZE, typename T, typename TWeight, int ActType>
__global__ void BatchNorm2dBackwardPartialKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_div, int32_t blocks_per_c,
    float *__restrict__ partial_buf) {
  const int32_t bc = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = fmaf(-mean, scale, beta);

  const int32_t HW = hw_div.d;
  const int32_t M = N * HW;
  const int32_t chunk_start =
      static_cast<int32_t>((static_cast<int64_t>(M) * bc) / blocks_per_c);
  const int32_t chunk_end =
      static_cast<int32_t>((static_cast<int64_t>(M) * (bc + 1)) / blocks_per_c);

  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
  for (int32_t m = chunk_start + threadIdx.x; m < chunk_end; m += BLOCK_SIZE) {
    int32_t n, hw;
    hw_div.DivMod(m, n, hw);
    const int64_t off = (static_cast<int64_t>(n) * C + c) * HW + hw;
    const float x_f = common::cuda::Cast<float>(x_ptr[off]);
    const float dy = MaskBnActDy<T, ActType>(
        x_f, scale, shift, common::cuda::Cast<float>(dy_ptr[off]));
    s_dy += dy;
    s_dy_x = fmaf(dy, x_f - mean, s_dy_x);
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    partial_buf[out_idx] = s_dy;
    partial_buf[stride + out_idx] = s_dy_x * invstd;
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType>
__global__ void BatchNorm2dBackwardPartialVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift,
    int32_t blocks_per_c, float *__restrict__ partial_buf,
    int32_t *__restrict__ done_cnt, TWeight *__restrict__ dw_ptr,
    TWeight *__restrict__ db_ptr, float *__restrict__ mean_dy_ptr,
    float *__restrict__ mean_dy_xhat_ptr) {
  using VecT = AlignedBnVec<T, VecSize>;
  constexpr bool kBf16x8 = std::is_same_v<T, __nv_bfloat16> && VecSize == 8;
  __shared__ int32_t s_is_last;

  const int32_t bc = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = fmaf(-mean, scale, beta);

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  const int32_t HW_v = hw_v_div.d;

  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
  auto accum_at = [&](int64_t off) {
    if constexpr (kBf16x8) {
      const uint4 vx = reinterpret_cast<const uint4 *>(x_ptr)[off];
      const uint4 vdy = reinterpret_cast<const uint4 *>(dy_ptr)[off];
      auto accum_w = [&](uint32_t wx, uint32_t wd) {
        const float2 fx = UnpackBf16x2Word(wx);
        const float2 fd = UnpackBf16x2Word(wd);
        if constexpr (ActType == 0) {
          s_dy += fd.x;
          s_dy_x = fmaf(fd.x, fx.x - mean, s_dy_x);
          s_dy += fd.y;
          s_dy_x = fmaf(fd.y, fx.y - mean, s_dy_x);
        } else {
          const float r0 = fmaf(fx.x, scale, shift);
          const float r1 = fmaf(fx.y, scale, shift);
          const float2 v =
              __bfloat1622float2(__float22bfloat162_rn(make_float2(r0, r1)));
          const bool k0 = (ActType == 1) ? !(v.x <= 0.0f)
                                         : (!(v.x <= 0.0f) && !(v.x >= 6.0f));
          const bool k1 = (ActType == 1) ? !(v.y <= 0.0f)
                                         : (!(v.y <= 0.0f) && !(v.y >= 6.0f));
          const float d0 = k0 ? fd.x : 0.0f;
          const float d1 = k1 ? fd.y : 0.0f;
          s_dy += d0;
          s_dy_x = fmaf(d0, fx.x - mean, s_dy_x);
          s_dy += d1;
          s_dy_x = fmaf(d1, fx.y - mean, s_dy_x);
        }
      };
      accum_w(vx.x, vdy.x);
      accum_w(vx.y, vdy.y);
      accum_w(vx.z, vdy.z);
      accum_w(vx.w, vdy.w);
    } else {
      float xf[VecSize];
      float dyf[VecSize];
      float mdyf[VecSize];
      UnpackBnVec<T, VecSize>(x_v[off], xf);
      UnpackBnVec<T, VecSize>(dy_v[off], dyf);
      MaskBnActDyVec<T, VecSize, ActType>(xf, dyf, scale, shift, mdyf);
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        s_dy += mdyf[i];
        s_dy_x = fmaf(mdyf[i], xf[i] - mean, s_dy_x);
      }
    }
  };

  if ((HW_v % BLOCK_SIZE) == 0 && (N % blocks_per_c) == 0) {
    const int32_t n_per_blk = N / blocks_per_c;
    const int32_t n_start = bc * n_per_blk;
    const int64_t img_stride = static_cast<int64_t>(C) * HW_v;
    int64_t base = (static_cast<int64_t>(n_start) * C + c) * HW_v + threadIdx.x;
    for (int32_t it = 0; it < n_per_blk; ++it, base += img_stride) {
      for (int32_t h = 0; h < HW_v; h += BLOCK_SIZE) {
        accum_at(base + h);
      }
    }
  } else {
    const int32_t M_v = N * HW_v;
    const int32_t chunk_start =
        static_cast<int32_t>((static_cast<int64_t>(M_v) * bc) / blocks_per_c);
    const int32_t chunk_end = static_cast<int32_t>(
        (static_cast<int64_t>(M_v) * (bc + 1)) / blocks_per_c);
    for (int32_t m = chunk_start + threadIdx.x; m < chunk_end;
         m += BLOCK_SIZE) {
      accum_at(BnVecIdx(m, c, C, hw_v_div, hw_v_shift));
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    if (done_cnt != nullptr) {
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
    } else {
      partial_buf[out_idx] = s_dy;
      partial_buf[stride + out_idx] = s_dy_x * invstd;
    }
  }
  if (done_cnt != nullptr) {
    __syncthreads();
    if (s_is_last != 0 && threadIdx.x < 32) {
      const int32_t lane = static_cast<int32_t>(threadIdx.x);
      const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
      float f_dy = 0.0f;
      float f_dy_xhat = 0.0f;
      if (lane < blocks_per_c) {
        const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + lane;
        f_dy = __ldcg(partial_buf + idx);
        f_dy_xhat = __ldcg(partial_buf + stride + idx);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        f_dy += __shfl_down_sync(0xffffffffU, f_dy, offset);
        f_dy_xhat += __shfl_down_sync(0xffffffffU, f_dy_xhat, offset);
      }
      if (lane == 0) {
        if (dw_ptr != nullptr) {
          dw_ptr[c] = common::cuda::Cast<TWeight>(f_dy_xhat);
        }
        if (db_ptr != nullptr) {
          db_ptr[c] = common::cuda::Cast<TWeight>(f_dy);
        }
        const int64_t M = static_cast<int64_t>(N) * HW_v * VecSize;
        const float inv_M = 1.0f / static_cast<float>(M);
        mean_dy_ptr[c] = f_dy * inv_M;
        mean_dy_xhat_ptr[c] = f_dy_xhat * inv_M;
      }
    }
  }
}

template <int BLOCK_SIZE, typename TWeight>
__global__ void BatchNorm2dBackwardFinalizeKernel(
    const float *__restrict__ partial_buf, int64_t M, int32_t C,
    int32_t blocks_per_c, TWeight *__restrict__ dw_ptr,
    TWeight *__restrict__ db_ptr, float *__restrict__ mean_dy_ptr,
    float *__restrict__ mean_dy_xhat_ptr) {
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
  float s_dy = 0.0f;
  float s_dy_xhat = 0.0f;
  for (int32_t bc = threadIdx.x; bc < blocks_per_c; bc += BLOCK_SIZE) {
    const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    s_dy += partial_buf[idx];
    s_dy_xhat += partial_buf[stride + idx];
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_xhat);
  if (threadIdx.x == 0) {
    if (dw_ptr != nullptr) {
      dw_ptr[c] = common::cuda::Cast<TWeight>(s_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float inv_M = 1.0f / static_cast<float>(M);
    mean_dy_ptr[c] = s_dy * inv_M;
    mean_dy_xhat_ptr[c] = s_dy_xhat * inv_M;
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int ActType>
__global__ void BatchNorm2dBackwardSinglePassReduceKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_div, TWeight *__restrict__ dw_ptr,
    TWeight *__restrict__ db_ptr, float *__restrict__ mean_dy_ptr,
    float *__restrict__ mean_dy_xhat_ptr) {
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = fmaf(-mean, scale, beta);

  const int32_t HW = hw_div.d;
  const int32_t M = N * HW;
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;

  for (int32_t m = threadIdx.x; m < M; m += BLOCK_SIZE) {
    int32_t n, hw;
    hw_div.DivMod(m, n, hw);
    const int64_t off = (static_cast<int64_t>(n) * C + c) * HW + hw;
    const float x_f = common::cuda::Cast<float>(x_ptr[off]);
    const float dy = MaskBnActDy<T, ActType>(
        x_f, scale, shift, common::cuda::Cast<float>(dy_ptr[off]));
    s_dy += dy;
    s_dy_x = fmaf(dy, x_f - mean, s_dy_x);
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const float s_dy_xhat = s_dy_x * invstd;
    if (dw_ptr != nullptr) {
      dw_ptr[c] = common::cuda::Cast<TWeight>(s_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float inv_M = 1.0f / static_cast<float>(M);
    mean_dy_ptr[c] = s_dy * inv_M;
    mean_dy_xhat_ptr[c] = s_dy_xhat * inv_M;
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, int MAX_ITERS, int MIN_BLOCKS = 1, bool UseLdcs = true>
__global__
__launch_bounds__(BLOCK_SIZE, MIN_BLOCKS) void BatchNorm2dSinglePassRegCachedBackwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift,
    TWeight *__restrict__ dw_ptr, TWeight *__restrict__ db_ptr,
    T *__restrict__ dx_ptr, bool training) {
  using VecT = AlignedBnVec<T, VecSize>;
  constexpr bool kBf16x8 = std::is_same_v<T, __nv_bfloat16> && VecSize == 8;
  using CacheT = std::conditional_t<kBf16x8, uint4, VecT>;
  __shared__ float s_mean_dy;
  __shared__ float s_coeff_x;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = fmaf(-mean, scale, beta);

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  VecT *dx_v = reinterpret_cast<VecT *>(dx_ptr);
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = N * HW_v;
  const int64_t M = static_cast<int64_t>(M_v) * VecSize;

  CacheT vx_reg[MAX_ITERS];
  CacheT vdy_reg[MAX_ITERS];
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
    if (m < M_v) {
      const int64_t off = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
      if constexpr (kBf16x8) {
        const uint4 vx =
            UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(x_ptr) + off)
                    : reinterpret_cast<const uint4 *>(x_ptr)[off];
        const uint4 vdy =
            UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(dy_ptr) + off)
                    : reinterpret_cast<const uint4 *>(dy_ptr)[off];
        vx_reg[it] = vx;
        if constexpr (ActType == 0) {
          auto accum_word = [&](uint32_t wx, uint32_t wd) {
            const float2 fx = UnpackBf16x2Word(wx);
            const float2 fd = UnpackBf16x2Word(wd);
            s_dy += fd.x;
            s_dy_x = fmaf(fd.x, fx.x - mean, s_dy_x);
            s_dy += fd.y;
            s_dy_x = fmaf(fd.y, fx.y - mean, s_dy_x);
          };
          accum_word(vx.x, vdy.x);
          accum_word(vx.y, vdy.y);
          accum_word(vx.z, vdy.z);
          accum_word(vx.w, vdy.w);
          vdy_reg[it] = vdy;
        } else {
          auto mask_word = [&](uint32_t wx, uint32_t wd) -> uint32_t {
            const float2 fx = UnpackBf16x2Word(wx);
            const float2 fd = UnpackBf16x2Word(wd);
            const float r0 = fmaf(fx.x, scale, shift);
            const float r1 = fmaf(fx.y, scale, shift);
            const float2 v =
                __bfloat1622float2(__float22bfloat162_rn(make_float2(r0, r1)));
            const bool k0 = (ActType == 1) ? !(v.x <= 0.0f)
                                           : (!(v.x <= 0.0f) && !(v.x >= 6.0f));
            const bool k1 = (ActType == 1) ? !(v.y <= 0.0f)
                                           : (!(v.y <= 0.0f) && !(v.y >= 6.0f));
            const float d0 = k0 ? fd.x : 0.0f;
            const float d1 = k1 ? fd.y : 0.0f;
            s_dy += d0;
            s_dy_x = fmaf(d0, fx.x - mean, s_dy_x);
            s_dy += d1;
            s_dy_x = fmaf(d1, fx.y - mean, s_dy_x);
            return (k0 ? (wd & 0xffffU) : 0U) | (k1 ? (wd & 0xffff0000U) : 0U);
          };
          vdy_reg[it] =
              make_uint4(mask_word(vx.x, vdy.x), mask_word(vx.y, vdy.y),
                         mask_word(vx.z, vdy.z), mask_word(vx.w, vdy.w));
        }
      } else {
        const VecT vx = LoadBnVecStream<UseLdcs, T, VecSize>(x_v, off);
        const VecT vdy = LoadBnVecStream<UseLdcs, T, VecSize>(dy_v, off);
        vx_reg[it] = vx;
        float xf[VecSize];
        float dyf[VecSize];
        UnpackBnVec<T, VecSize>(vx, xf);
        UnpackBnVec<T, VecSize>(vdy, dyf);
        if constexpr (ActType == 0) {
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            s_dy += dyf[i];
            s_dy_x = fmaf(dyf[i], xf[i] - mean, s_dy_x);
          }
          vdy_reg[it] = vdy;
        } else {
          const T zero_t = common::cuda::Cast<T>(0.0f);
          VecT vmdy;
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            const float v = common::cuda::Cast<float>(
                common::cuda::Cast<T>(fmaf(xf[i], scale, shift)));
            const bool keep =
                (ActType == 1) ? !(v <= 0.0f) : (!(v <= 0.0f) && !(v >= 6.0f));
            const float dy = keep ? dyf[i] : 0.0f;
            vmdy.val[i] = keep ? vdy.val[i] : zero_t;
            s_dy += dy;
            s_dy_x = fmaf(dy, xf[i] - mean, s_dy_x);
          }
          vdy_reg[it] = vmdy;
        }
      }
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const float s_dy_xhat = s_dy_x * invstd;
    if (dw_ptr != nullptr) {
      dw_ptr[c] = common::cuda::Cast<TWeight>(s_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float inv_M = 1.0f / static_cast<float>(M);
    s_mean_dy = s_dy * inv_M;
    s_coeff_x = invstd * (s_dy_xhat * inv_M);
  }
  __syncthreads();

  if (training) {
    const float mean_dy = s_mean_dy;
    const float coeff_x = s_coeff_x;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        if constexpr (kBf16x8) {
          const uint4 vx = vx_reg[it];
          const uint4 vm = vdy_reg[it];
          auto dx_word = [&](uint32_t wx, uint32_t wm) -> uint32_t {
            const float2 fx = UnpackBf16x2Word(wx);
            const float2 fm = UnpackBf16x2Word(wm);
            const float o0 = scale * (fm.x - mean_dy - (fx.x - mean) * coeff_x);
            const float o1 = scale * (fm.y - mean_dy - (fx.y - mean) * coeff_x);
            return PackBf16x2Word(o0, o1);
          };
          reinterpret_cast<uint4 *>(dx_ptr)[idx] =
              make_uint4(dx_word(vx.x, vm.x), dx_word(vx.y, vm.y),
                         dx_word(vx.z, vm.z), dx_word(vx.w, vm.w));
        } else {
          float xf[VecSize];
          float dyf[VecSize];
          UnpackBnVec<T, VecSize>(vx_reg[it], xf);
          UnpackBnVec<T, VecSize>(vdy_reg[it], dyf);
          float dxf[VecSize];
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            dxf[i] = scale * (dyf[i] - mean_dy - (xf[i] - mean) * coeff_x);
          }
          dx_v[idx] = PackBnVec<T, VecSize>(dxf);
        }
      }
    }
  } else {
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        if constexpr (kBf16x8) {
          const uint4 vm = vdy_reg[it];
          auto eval_word = [&](uint32_t wm) -> uint32_t {
            const float2 fm = UnpackBf16x2Word(wm);
            return PackBf16x2Word(scale * fm.x, scale * fm.y);
          };
          reinterpret_cast<uint4 *>(dx_ptr)[idx] =
              make_uint4(eval_word(vm.x), eval_word(vm.y), eval_word(vm.z),
                         eval_word(vm.w));
        } else {
          float dyf[VecSize];
          UnpackBnVec<T, VecSize>(vdy_reg[it], dyf);
          float dxf[VecSize];
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            dxf[i] = scale * dyf[i];
          }
          dx_v[idx] = PackBnVec<T, VecSize>(dxf);
        }
      }
    }
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, int MAX_ITERS, bool UseLdcs = true>
__global__
__launch_bounds__(BLOCK_SIZE, 1) void BatchNorm2dSinglePassHybridSmemBackwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift,
    TWeight *__restrict__ dw_ptr, TWeight *__restrict__ db_ptr,
    T *__restrict__ dx_ptr, bool training) {
  using VecT = AlignedBnVec<T, VecSize>;
  extern __shared__ uint4 smem_mdy_raw[];
  VecT *smem_mdy = reinterpret_cast<VecT *>(smem_mdy_raw);
  __shared__ float s_mean_dy;
  __shared__ float s_coeff_x;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = fmaf(-mean, scale, beta);

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  VecT *dx_v = reinterpret_cast<VecT *>(dx_ptr);
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = N * HW_v;
  const int64_t M = static_cast<int64_t>(M_v) * VecSize;

  VecT vx_reg[MAX_ITERS];
  const T zero_t = common::cuda::Cast<T>(0.0f);
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
    if (m < M_v) {
      const int64_t off = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
      const VecT vx = LoadBnVecStream<UseLdcs, T, VecSize>(x_v, off);
      const VecT vdy = LoadBnVecStream<UseLdcs, T, VecSize>(dy_v, off);
      vx_reg[it] = vx;
      float xf[VecSize];
      float dyf[VecSize];
      UnpackBnVec<T, VecSize>(vx, xf);
      UnpackBnVec<T, VecSize>(vdy, dyf);
      if constexpr (ActType == 0) {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          s_dy += dyf[i];
          s_dy_x = fmaf(dyf[i], xf[i] - mean, s_dy_x);
        }
        smem_mdy[m] = vdy;
      } else {
        VecT vmdy;
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          const float v = common::cuda::Cast<float>(
              common::cuda::Cast<T>(fmaf(xf[i], scale, shift)));
          const bool keep =
              (ActType == 1) ? !(v <= 0.0f) : (!(v <= 0.0f) && !(v >= 6.0f));
          const float dy = keep ? dyf[i] : 0.0f;
          vmdy.val[i] = keep ? vdy.val[i] : zero_t;
          s_dy += dy;
          s_dy_x = fmaf(dy, xf[i] - mean, s_dy_x);
        }
        smem_mdy[m] = vmdy;
      }
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const float s_dy_xhat = s_dy_x * invstd;
    if (dw_ptr != nullptr) {
      dw_ptr[c] = common::cuda::Cast<TWeight>(s_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float inv_M = 1.0f / static_cast<float>(M);
    s_mean_dy = s_dy * inv_M;
    s_coeff_x = invstd * (s_dy_xhat * inv_M);
  }
  __syncthreads();

  if (training) {
    const float mean_dy = s_mean_dy;
    const float coeff_x = s_coeff_x;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        float xf[VecSize];
        float dyf[VecSize];
        UnpackBnVec<T, VecSize>(vx_reg[it], xf);
        UnpackBnVec<T, VecSize>(smem_mdy[m], dyf);
        float dxf[VecSize];
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          dxf[i] = scale * (dyf[i] - mean_dy - (xf[i] - mean) * coeff_x);
        }
        dx_v[idx] = PackBnVec<T, VecSize>(dxf);
      }
    }
  } else {
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        float dyf[VecSize];
        UnpackBnVec<T, VecSize>(smem_mdy[m], dyf);
        float dxf[VecSize];
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          dxf[i] = scale * dyf[i];
        }
        dx_v[idx] = PackBnVec<T, VecSize>(dxf);
      }
    }
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, int MAX_ITERS, int MIN_BLOCKS = 2, bool UseLdcs = true>
__global__
__launch_bounds__(BLOCK_SIZE, MIN_BLOCKS) void BatchNorm2dSinglePassHalfRegBackwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift,
    TWeight *__restrict__ dw_ptr, TWeight *__restrict__ db_ptr,
    T *__restrict__ dx_ptr, bool training) {
  using VecT = AlignedBnVec<T, VecSize>;
  constexpr bool kBf16x8 = std::is_same_v<T, __nv_bfloat16> && VecSize == 8;
  using CacheT = std::conditional_t<kBf16x8, uint4, VecT>;
  __shared__ float s_mean_dy;
  __shared__ float s_coeff_x;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = fmaf(-mean, scale, beta);

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  VecT *dx_v = reinterpret_cast<VecT *>(dx_ptr);
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = N * HW_v;
  const int64_t M = static_cast<int64_t>(M_v) * VecSize;

  CacheT vmdy_reg[MAX_ITERS];
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
    if (m < M_v) {
      const int64_t off = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
      if constexpr (kBf16x8) {
        const uint4 vx = reinterpret_cast<const uint4 *>(x_ptr)[off];
        const uint4 vdy =
            UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(dy_ptr) + off)
                    : reinterpret_cast<const uint4 *>(dy_ptr)[off];
        if constexpr (ActType == 0) {
          auto accum_word = [&](uint32_t wx, uint32_t wd) {
            const float2 fx = UnpackBf16x2Word(wx);
            const float2 fd = UnpackBf16x2Word(wd);
            s_dy += fd.x;
            s_dy_x = fmaf(fd.x, fx.x - mean, s_dy_x);
            s_dy += fd.y;
            s_dy_x = fmaf(fd.y, fx.y - mean, s_dy_x);
          };
          accum_word(vx.x, vdy.x);
          accum_word(vx.y, vdy.y);
          accum_word(vx.z, vdy.z);
          accum_word(vx.w, vdy.w);
          vmdy_reg[it] = vdy;
        } else {
          auto mask_word = [&](uint32_t wx, uint32_t wd) -> uint32_t {
            const float2 fx = UnpackBf16x2Word(wx);
            const float2 fd = UnpackBf16x2Word(wd);
            const float r0 = fmaf(fx.x, scale, shift);
            const float r1 = fmaf(fx.y, scale, shift);
            const float2 v =
                __bfloat1622float2(__float22bfloat162_rn(make_float2(r0, r1)));
            const bool k0 = (ActType == 1) ? !(v.x <= 0.0f)
                                           : (!(v.x <= 0.0f) && !(v.x >= 6.0f));
            const bool k1 = (ActType == 1) ? !(v.y <= 0.0f)
                                           : (!(v.y <= 0.0f) && !(v.y >= 6.0f));
            const float d0 = k0 ? fd.x : 0.0f;
            const float d1 = k1 ? fd.y : 0.0f;
            s_dy += d0;
            s_dy_x = fmaf(d0, fx.x - mean, s_dy_x);
            s_dy += d1;
            s_dy_x = fmaf(d1, fx.y - mean, s_dy_x);
            return (k0 ? (wd & 0xffffU) : 0U) | (k1 ? (wd & 0xffff0000U) : 0U);
          };
          vmdy_reg[it] =
              make_uint4(mask_word(vx.x, vdy.x), mask_word(vx.y, vdy.y),
                         mask_word(vx.z, vdy.z), mask_word(vx.w, vdy.w));
        }
      } else {
        const VecT vx = x_v[off];
        const VecT vdy = dy_v[off];
        float xf[VecSize];
        float dyf[VecSize];
        UnpackBnVec<T, VecSize>(vx, xf);
        UnpackBnVec<T, VecSize>(vdy, dyf);
        if constexpr (ActType == 0) {
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            s_dy += dyf[i];
            s_dy_x = fmaf(dyf[i], xf[i] - mean, s_dy_x);
          }
          vmdy_reg[it] = vdy;
        } else {
          const T zero_t = common::cuda::Cast<T>(0.0f);
          VecT vmdy;
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            const float v = common::cuda::Cast<float>(
                common::cuda::Cast<T>(fmaf(xf[i], scale, shift)));
            const bool keep =
                (ActType == 1) ? !(v <= 0.0f) : (!(v <= 0.0f) && !(v >= 6.0f));
            const float dy = keep ? dyf[i] : 0.0f;
            vmdy.val[i] = keep ? vdy.val[i] : zero_t;
            s_dy += dy;
            s_dy_x = fmaf(dy, xf[i] - mean, s_dy_x);
          }
          vmdy_reg[it] = vmdy;
        }
      }
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const float s_dy_xhat = s_dy_x * invstd;
    if (dw_ptr != nullptr) {
      dw_ptr[c] = common::cuda::Cast<TWeight>(s_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float inv_M = 1.0f / static_cast<float>(M);
    s_mean_dy = s_dy * inv_M;
    s_coeff_x = invstd * (s_dy_xhat * inv_M);
  }
  __syncthreads();

  if (training) {
    const float mean_dy = s_mean_dy;
    const float coeff_x = s_coeff_x;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        if constexpr (kBf16x8) {
          const uint4 vx =
              UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(x_ptr) + idx)
                      : reinterpret_cast<const uint4 *>(x_ptr)[idx];
          const uint4 vm = vmdy_reg[it];
          auto dx_word = [&](uint32_t wx, uint32_t wm) -> uint32_t {
            const float2 fx = UnpackBf16x2Word(wx);
            const float2 fm = UnpackBf16x2Word(wm);
            const float o0 = scale * (fm.x - mean_dy - (fx.x - mean) * coeff_x);
            const float o1 = scale * (fm.y - mean_dy - (fx.y - mean) * coeff_x);
            return PackBf16x2Word(o0, o1);
          };
          reinterpret_cast<uint4 *>(dx_ptr)[idx] =
              make_uint4(dx_word(vx.x, vm.x), dx_word(vx.y, vm.y),
                         dx_word(vx.z, vm.z), dx_word(vx.w, vm.w));
        } else {
          const VecT vx = LoadBnVecStream<UseLdcs, T, VecSize>(x_v, idx);
          const VecT vmdy = vmdy_reg[it];
          float xf[VecSize];
          float dyf[VecSize];
          UnpackBnVec<T, VecSize>(vx, xf);
          UnpackBnVec<T, VecSize>(vmdy, dyf);
          float dxf[VecSize];
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            dxf[i] = scale * (dyf[i] - mean_dy - (xf[i] - mean) * coeff_x);
          }
          dx_v[idx] = PackBnVec<T, VecSize>(dxf);
        }
      }
    }
  } else {
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        if constexpr (kBf16x8) {
          const uint4 vm = vmdy_reg[it];
          auto eval_word = [&](uint32_t wm) -> uint32_t {
            const float2 fm = UnpackBf16x2Word(wm);
            return PackBf16x2Word(scale * fm.x, scale * fm.y);
          };
          reinterpret_cast<uint4 *>(dx_ptr)[idx] =
              make_uint4(eval_word(vm.x), eval_word(vm.y), eval_word(vm.z),
                         eval_word(vm.w));
        } else {
          const VecT vmdy = vmdy_reg[it];
          float dyf[VecSize];
          UnpackBnVec<T, VecSize>(vmdy, dyf);
          float dxf[VecSize];
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            dxf[i] = scale * dyf[i];
          }
          dx_v[idx] = PackBnVec<T, VecSize>(dxf);
        }
      }
    }
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, bool UseLdcs = true>
__global__ void BatchNorm2dSinglePassFusedBackwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift,
    TWeight *__restrict__ dw_ptr, TWeight *__restrict__ db_ptr,
    T *__restrict__ dx_ptr, bool training) {
  using VecT = AlignedBnVec<T, VecSize>;
  __shared__ float s_mean_dy;
  __shared__ float s_coeff_x;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = fmaf(-mean, scale, beta);

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  VecT *dx_v = reinterpret_cast<VecT *>(dx_ptr);
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = N * HW_v;
  const int64_t M = static_cast<int64_t>(M_v) * VecSize;

  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
  for (int32_t m = threadIdx.x; m < M_v; m += BLOCK_SIZE) {
    const int64_t off = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
    float xf[VecSize];
    float dyf[VecSize];
    float mdyf[VecSize];
    UnpackBnVec<T, VecSize>(x_v[off], xf);
    UnpackBnVec<T, VecSize>(dy_v[off], dyf);
    MaskBnActDyVec<T, VecSize, ActType>(xf, dyf, scale, shift, mdyf);
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      s_dy += mdyf[i];
      s_dy_x = fmaf(mdyf[i], xf[i] - mean, s_dy_x);
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const float s_dy_xhat = s_dy_x * invstd;
    if (dw_ptr != nullptr) {
      dw_ptr[c] = common::cuda::Cast<TWeight>(s_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float inv_M = 1.0f / static_cast<float>(M);
    s_mean_dy = s_dy * inv_M;
    s_coeff_x = invstd * (s_dy_xhat * inv_M);
  }
  __syncthreads();

  if (training) {
    const float mean_dy = s_mean_dy;
    const float coeff_x = s_coeff_x;
    for (int32_t m = threadIdx.x; m < M_v; m += BLOCK_SIZE) {
      const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
      float xf[VecSize];
      float dyf[VecSize];
      float mdyf[VecSize];
      UnpackBnVec<T, VecSize>(LoadBnVecStream<UseLdcs, T, VecSize>(x_v, idx),
                              xf);
      UnpackBnVec<T, VecSize>(LoadBnVecStream<UseLdcs, T, VecSize>(dy_v, idx),
                              dyf);
      MaskBnActDyVec<T, VecSize, ActType>(xf, dyf, scale, shift, mdyf);
      float dxf[VecSize];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        dxf[i] = scale * (mdyf[i] - mean_dy - (xf[i] - mean) * coeff_x);
      }
      dx_v[idx] = PackBnVec<T, VecSize>(dxf);
    }
  } else {
    for (int32_t m = threadIdx.x; m < M_v; m += BLOCK_SIZE) {
      const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
      float xf[VecSize];
      float dyf[VecSize];
      float mdyf[VecSize];
      UnpackBnVec<T, VecSize>(x_v[idx], xf);
      UnpackBnVec<T, VecSize>(dy_v[idx], dyf);
      MaskBnActDyVec<T, VecSize, ActType>(xf, dyf, scale, shift, mdyf);
      float dxf[VecSize];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        dxf[i] = scale * mdyf[i];
      }
      dx_v[idx] = PackBnVec<T, VecSize>(dxf);
    }
  }
}

template <typename T, typename TWeight, int ActType>
__global__ void BatchNorm2dBackwardInputKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ mean_dy_ptr,
    const float *__restrict__ mean_dy_xhat_ptr, T *__restrict__ dx_ptr,
    int32_t N, int32_t C, FastDivMod hw_div, bool training) {
  const int32_t HW = hw_div.d;
  const int32_t M = N * HW;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const float mean = save_mean[c];
    const float invstd = save_invstd[c];
    const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
    const float beta = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const float scale = gamma * invstd;
    const float shift = fmaf(-mean, scale, beta);
    if (training) {
      const float mean_dy = mean_dy_ptr[c];
      const float coeff_x = invstd * mean_dy_xhat_ptr[c];
      for (int32_t m = col0; m < M; m += col_stride) {
        int32_t n, hw;
        hw_div.DivMod(m, n, hw);
        const int64_t idx = (static_cast<int64_t>(n) * C + c) * HW + hw;
        const float x_f = common::cuda::Cast<float>(x_ptr[idx]);
        const float dy = MaskBnActDy<T, ActType>(
            x_f, scale, shift, common::cuda::Cast<float>(dy_ptr[idx]));
        dx_ptr[idx] = common::cuda::Cast<T>(
            scale * (dy - mean_dy - (x_f - mean) * coeff_x));
      }
    } else {
      for (int32_t m = col0; m < M; m += col_stride) {
        int32_t n, hw;
        hw_div.DivMod(m, n, hw);
        const int64_t idx = (static_cast<int64_t>(n) * C + c) * HW + hw;
        const float x_f = common::cuda::Cast<float>(x_ptr[idx]);
        const float dy = MaskBnActDy<T, ActType>(
            x_f, scale, shift, common::cuda::Cast<float>(dy_ptr[idx]));
        dx_ptr[idx] = common::cuda::Cast<T>(scale * dy);
      }
    }
  }
}

template <typename T, typename TWeight, int VecSize, int ActType,
          bool UseLdcs = true>
__global__ void BatchNorm2dBackwardInputVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ mean_dy_ptr,
    const float *__restrict__ mean_dy_xhat_ptr, T *__restrict__ dx_ptr,
    int64_t total_vecs, FastDivMod hw_v_div, int32_t hw_v_shift,
    FastDivMod c_div, int32_t c_shift, bool training) {
  using VecT = AlignedBnVec<T, VecSize>;
  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  VecT *dx_v = reinterpret_cast<VecT *>(dx_ptr);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_vecs; idx += stride) {
    const int32_t nc = (hw_v_shift >= 0)
                           ? static_cast<int32_t>(idx >> hw_v_shift)
                           : hw_v_div.Div(static_cast<int32_t>(idx));
    int32_t c;
    if (c_shift >= 0) {
      c = nc & ((1 << c_shift) - 1);
    } else {
      int32_t n_unused;
      c_div.DivMod(nc, n_unused, c);
    }
    const float mean = __ldg(save_mean + c);
    const float invstd = __ldg(save_invstd + c);
    const float gamma =
        w_ptr ? common::cuda::Cast<float>(__ldg(w_ptr + c)) : 1.0f;
    const float beta =
        b_ptr ? common::cuda::Cast<float>(__ldg(b_ptr + c)) : 0.0f;
    const float scale = gamma * invstd;
    const float shift = fmaf(-mean, scale, beta);
    float xf[VecSize];
    float dyf[VecSize];
    float mdyf[VecSize];
    UnpackBnVec<T, VecSize>(LoadBnVecStream<UseLdcs>(x_v, idx), xf);
    UnpackBnVec<T, VecSize>(LoadBnVecStream<UseLdcs>(dy_v, idx), dyf);
    MaskBnActDyVec<T, VecSize, ActType>(xf, dyf, scale, shift, mdyf);
    float dxf[VecSize];
    if (training) {
      const float mean_dy = __ldg(mean_dy_ptr + c);
      const float coeff_x = invstd * __ldg(mean_dy_xhat_ptr + c);
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        dxf[i] = scale * (mdyf[i] - mean_dy - (xf[i] - mean) * coeff_x);
      }
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        dxf[i] = scale * mdyf[i];
      }
    }
    dx_v[idx] = PackBnVec<T, VecSize>(dxf);
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, bool ExactOneIter, bool UseLdcs = true>
__global__
__launch_bounds__(BLOCK_SIZE, 4) void BatchNorm2dBackwardInputPlaneVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ dy_ptr,
    const TWeight *__restrict__ w_ptr, const TWeight *__restrict__ b_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ mean_dy_ptr,
    const float *__restrict__ mean_dy_xhat_ptr, T *__restrict__ dx_ptr,
    int32_t C, int32_t HW_v, bool training) {
  using VecT = AlignedBnVec<T, VecSize>;
  constexpr bool kBf16x8 = std::is_same_v<T, __nv_bfloat16> && VecSize == 8;
  constexpr bool kFp32x4 = std::is_same_v<T, float> && VecSize == 4;
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t n = static_cast<int32_t>(blockIdx.y);
  const float mean = __ldg(save_mean + c);
  const float invstd = __ldg(save_invstd + c);
  const float gamma =
      w_ptr ? common::cuda::Cast<float>(__ldg(w_ptr + c)) : 1.0f;
  const float beta = b_ptr ? common::cuda::Cast<float>(__ldg(b_ptr + c)) : 0.0f;
  const float scale = gamma * invstd;
  const float shift = fmaf(-mean, scale, beta);
  const float mean_dy = training ? __ldg(mean_dy_ptr + c) : 0.0f;
  const float coeff_x =
      training ? (invstd * __ldg(mean_dy_xhat_ptr + c)) : 0.0f;
  const float a_x = -scale * coeff_x;
  const float b_c = scale * fmaf(mean, coeff_x, -mean_dy);
  const int64_t plane_base = (static_cast<int64_t>(n) * C + c) * HW_v;

  auto bwd_one = [&](int64_t idx) {
    if constexpr (kBf16x8) {
      const uint4 vx =
          UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(x_ptr) + idx)
                  : reinterpret_cast<const uint4 *>(x_ptr)[idx];
      const uint4 vdy =
          UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(dy_ptr) + idx)
                  : reinterpret_cast<const uint4 *>(dy_ptr)[idx];
      auto bwd_word = [&](uint32_t wx, uint32_t wd) -> uint32_t {
        const float2 fx = UnpackBf16x2Word(wx);
        const float2 fd = UnpackBf16x2Word(wd);
        float m0 = fd.x;
        float m1 = fd.y;
        if constexpr (ActType != 0) {
          const float r0 = fmaf(fx.x, scale, shift);
          const float r1 = fmaf(fx.y, scale, shift);
          const float2 v =
              __bfloat1622float2(__float22bfloat162_rn(make_float2(r0, r1)));
          const bool k0 = (ActType == 1) ? !(v.x <= 0.0f)
                                         : (!(v.x <= 0.0f) && !(v.x >= 6.0f));
          const bool k1 = (ActType == 1) ? !(v.y <= 0.0f)
                                         : (!(v.y <= 0.0f) && !(v.y >= 6.0f));
          m0 = k0 ? fd.x : 0.0f;
          m1 = k1 ? fd.y : 0.0f;
        }
        const float d0 =
            training ? fmaf(scale, m0, fmaf(a_x, fx.x, b_c)) : (scale * m0);
        const float d1 =
            training ? fmaf(scale, m1, fmaf(a_x, fx.y, b_c)) : (scale * m1);
        return PackBf16x2Word(d0, d1);
      };
      reinterpret_cast<uint4 *>(dx_ptr)[idx] =
          make_uint4(bwd_word(vx.x, vdy.x), bwd_word(vx.y, vdy.y),
                     bwd_word(vx.z, vdy.z), bwd_word(vx.w, vdy.w));
    } else if constexpr (kFp32x4) {
      const float4 vx =
          UseLdcs ? __ldcs(reinterpret_cast<const float4 *>(x_ptr) + idx)
                  : reinterpret_cast<const float4 *>(x_ptr)[idx];
      const float4 vdy =
          UseLdcs ? __ldcs(reinterpret_cast<const float4 *>(dy_ptr) + idx)
                  : reinterpret_cast<const float4 *>(dy_ptr)[idx];
      auto bwd_elem = [&](float x, float dy) -> float {
        float m = dy;
        if constexpr (ActType != 0) {
          const float v = fmaf(x, scale, shift);
          const bool keep =
              (ActType == 1) ? !(v <= 0.0f) : (!(v <= 0.0f) && !(v >= 6.0f));
          m = keep ? dy : 0.0f;
        }
        return training ? fmaf(scale, m, fmaf(a_x, x, b_c)) : (scale * m);
      };
      reinterpret_cast<float4 *>(dx_ptr)[idx] =
          make_float4(bwd_elem(vx.x, vdy.x), bwd_elem(vx.y, vdy.y),
                      bwd_elem(vx.z, vdy.z), bwd_elem(vx.w, vdy.w));
    } else {
      const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
      const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
      VecT *dx_v = reinterpret_cast<VecT *>(dx_ptr);
      float xf[VecSize];
      float dyf[VecSize];
      float mdyf[VecSize];
      UnpackBnVec<T, VecSize>(x_v[idx], xf);
      UnpackBnVec<T, VecSize>(dy_v[idx], dyf);
      MaskBnActDyVec<T, VecSize, ActType>(xf, dyf, scale, shift, mdyf);
      float dxf[VecSize];
      if (training) {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          dxf[i] = fmaf(scale, mdyf[i], fmaf(a_x, xf[i], b_c));
        }
      } else {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          dxf[i] = scale * mdyf[i];
        }
      }
      dx_v[idx] = PackBnVec<T, VecSize>(dxf);
    }
  };

  if constexpr (ExactOneIter) {
    bwd_one(plane_base + static_cast<int32_t>(threadIdx.x));
  } else {
    for (int32_t hw = static_cast<int32_t>(threadIdx.x); hw < HW_v;
         hw += BLOCK_SIZE) {
      bwd_one(plane_base + hw);
    }
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, int MAX_ITERS, int MIN_BLOCKS = 1, bool UseLdcs = true>
__global__
__launch_bounds__(BLOCK_SIZE, MIN_BLOCKS) void BatchNorm2dAddActSinglePassRegCachedBackwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ y_ptr,
    const T *__restrict__ dy_ptr, const TWeight *__restrict__ w_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift,
    TWeight *__restrict__ dw_ptr, TWeight *__restrict__ db_ptr,
    T *__restrict__ dx_ptr, T *__restrict__ d_add_ptr, bool training) {
  using VecT = AlignedBnVec<T, VecSize>;
  constexpr bool kBf16x8 = std::is_same_v<T, __nv_bfloat16> && VecSize == 8;
  using CacheT = std::conditional_t<kBf16x8, uint4, VecT>;
  __shared__ float s_mean_dy;
  __shared__ float s_coeff_x;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float scale = gamma * invstd;

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *y_v = reinterpret_cast<const VecT *>(y_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  VecT *dx_v = reinterpret_cast<VecT *>(dx_ptr);
  VecT *d_add_v = d_add_ptr ? reinterpret_cast<VecT *>(d_add_ptr) : nullptr;
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = N * HW_v;
  const int64_t M = static_cast<int64_t>(M_v) * VecSize;

  CacheT vx_reg[MAX_ITERS];
  CacheT vmdy_reg[MAX_ITERS];
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
    if (m < M_v) {
      const int64_t off = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
      if constexpr (kBf16x8) {
        const uint4 vx =
            UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(x_ptr) + off)
                    : reinterpret_cast<const uint4 *>(x_ptr)[off];
        const uint4 vy =
            UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(y_ptr) + off)
                    : reinterpret_cast<const uint4 *>(y_ptr)[off];
        const uint4 vdy =
            UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(dy_ptr) + off)
                    : reinterpret_cast<const uint4 *>(dy_ptr)[off];
        vx_reg[it] = vx;
        auto mask_word = [&](uint32_t wx, uint32_t wy,
                             uint32_t wd) -> uint32_t {
          const float2 fx = UnpackBf16x2Word(wx);
          const float2 fy = UnpackBf16x2Word(wy);
          const float2 fd = UnpackBf16x2Word(wd);
          const bool k0 = (ActType == 1) ? !(fy.x <= 0.0f)
                                         : (!(fy.x <= 0.0f) && !(fy.x >= 6.0f));
          const bool k1 = (ActType == 1) ? !(fy.y <= 0.0f)
                                         : (!(fy.y <= 0.0f) && !(fy.y >= 6.0f));
          const float m0 = k0 ? fd.x : 0.0f;
          const float m1 = k1 ? fd.y : 0.0f;
          s_dy += m0;
          s_dy_x = fmaf(m0, fx.x - mean, s_dy_x);
          s_dy += m1;
          s_dy_x = fmaf(m1, fx.y - mean, s_dy_x);
          return (k0 ? (wd & 0xffffU) : 0U) | (k1 ? (wd & 0xffff0000U) : 0U);
        };
        const uint4 vmdy = make_uint4(
            mask_word(vx.x, vy.x, vdy.x), mask_word(vx.y, vy.y, vdy.y),
            mask_word(vx.z, vy.z, vdy.z), mask_word(vx.w, vy.w, vdy.w));
        vmdy_reg[it] = vmdy;
        if (d_add_ptr != nullptr) {
          reinterpret_cast<uint4 *>(d_add_ptr)[off] = vmdy;
        }
      } else {
        const T zero_t = common::cuda::Cast<T>(0.0f);
        const VecT vx = LoadBnVecStream<UseLdcs, T, VecSize>(x_v, off);
        const VecT vy = LoadBnVecStream<UseLdcs, T, VecSize>(y_v, off);
        const VecT vdy = LoadBnVecStream<UseLdcs, T, VecSize>(dy_v, off);
        vx_reg[it] = vx;
        float xf[VecSize];
        float yf[VecSize];
        float dyf[VecSize];
        UnpackBnVec<T, VecSize>(vx, xf);
        UnpackBnVec<T, VecSize>(vy, yf);
        UnpackBnVec<T, VecSize>(vdy, dyf);
        VecT vmdy;
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          const bool keep = (ActType == 1)
                                ? !(yf[i] <= 0.0f)
                                : (!(yf[i] <= 0.0f) && !(yf[i] >= 6.0f));
          const float mdy = keep ? dyf[i] : 0.0f;
          vmdy.val[i] = keep ? vdy.val[i] : zero_t;
          s_dy += mdy;
          s_dy_x = fmaf(mdy, xf[i] - mean, s_dy_x);
        }
        vmdy_reg[it] = vmdy;
        if (d_add_v != nullptr) {
          d_add_v[off] = vmdy;
        }
      }
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const float s_dy_xhat = s_dy_x * invstd;
    if (dw_ptr != nullptr) {
      dw_ptr[c] = common::cuda::Cast<TWeight>(s_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float inv_M = 1.0f / static_cast<float>(M);
    s_mean_dy = s_dy * inv_M;
    s_coeff_x = invstd * (s_dy_xhat * inv_M);
  }
  __syncthreads();

  if (training) {
    const float mean_dy = s_mean_dy;
    const float coeff_x = s_coeff_x;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        if constexpr (kBf16x8) {
          const uint4 vx = vx_reg[it];
          const uint4 vm = vmdy_reg[it];
          auto dx_word = [&](uint32_t wx, uint32_t wm) -> uint32_t {
            const float2 fx = UnpackBf16x2Word(wx);
            const float2 fm = UnpackBf16x2Word(wm);
            const float o0 = scale * (fm.x - mean_dy - (fx.x - mean) * coeff_x);
            const float o1 = scale * (fm.y - mean_dy - (fx.y - mean) * coeff_x);
            return PackBf16x2Word(o0, o1);
          };
          reinterpret_cast<uint4 *>(dx_ptr)[idx] =
              make_uint4(dx_word(vx.x, vm.x), dx_word(vx.y, vm.y),
                         dx_word(vx.z, vm.z), dx_word(vx.w, vm.w));
        } else {
          float xf[VecSize];
          float mdyf[VecSize];
          UnpackBnVec<T, VecSize>(vx_reg[it], xf);
          UnpackBnVec<T, VecSize>(vmdy_reg[it], mdyf);
          float dxf[VecSize];
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            dxf[i] = scale * (mdyf[i] - mean_dy - (xf[i] - mean) * coeff_x);
          }
          dx_v[idx] = PackBnVec<T, VecSize>(dxf);
        }
      }
    }
  } else {
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        if constexpr (kBf16x8) {
          const uint4 vm = vmdy_reg[it];
          auto eval_word = [&](uint32_t wm) -> uint32_t {
            const float2 fm = UnpackBf16x2Word(wm);
            return PackBf16x2Word(scale * fm.x, scale * fm.y);
          };
          reinterpret_cast<uint4 *>(dx_ptr)[idx] =
              make_uint4(eval_word(vm.x), eval_word(vm.y), eval_word(vm.z),
                         eval_word(vm.w));
        } else {
          float mdyf[VecSize];
          UnpackBnVec<T, VecSize>(vmdy_reg[it], mdyf);
          float dxf[VecSize];
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            dxf[i] = scale * mdyf[i];
          }
          dx_v[idx] = PackBnVec<T, VecSize>(dxf);
        }
      }
    }
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, int MAX_ITERS>
__global__
__launch_bounds__(BLOCK_SIZE, 1) void BatchNorm2dAddActSinglePassHybridSmemBackwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ y_ptr,
    const T *__restrict__ dy_ptr, const TWeight *__restrict__ w_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift,
    TWeight *__restrict__ dw_ptr, TWeight *__restrict__ db_ptr,
    T *__restrict__ dx_ptr, T *__restrict__ d_add_ptr, bool training) {
  using VecT = AlignedBnVec<T, VecSize>;
  extern __shared__ uint4 smem_mdy_raw[];
  VecT *smem_mdy = reinterpret_cast<VecT *>(smem_mdy_raw);
  __shared__ float s_mean_dy;
  __shared__ float s_coeff_x;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float scale = gamma * invstd;

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *y_v = reinterpret_cast<const VecT *>(y_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  VecT *dx_v = reinterpret_cast<VecT *>(dx_ptr);
  VecT *d_add_v = d_add_ptr ? reinterpret_cast<VecT *>(d_add_ptr) : nullptr;
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = N * HW_v;
  const int64_t M = static_cast<int64_t>(M_v) * VecSize;
  const T zero_t = common::cuda::Cast<T>(0.0f);

  VecT vx_reg[MAX_ITERS];
  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
    if (m < M_v) {
      const int64_t off = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
      const VecT vx = x_v[off];
      const VecT vy = y_v[off];
      const VecT vdy = dy_v[off];
      vx_reg[it] = vx;
      float xf[VecSize];
      float yf[VecSize];
      float dyf[VecSize];
      UnpackBnVec<T, VecSize>(vx, xf);
      UnpackBnVec<T, VecSize>(vy, yf);
      UnpackBnVec<T, VecSize>(vdy, dyf);
      VecT vmdy;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        const bool keep = (ActType == 1)
                              ? !(yf[i] <= 0.0f)
                              : (!(yf[i] <= 0.0f) && !(yf[i] >= 6.0f));
        const float mdy = keep ? dyf[i] : 0.0f;
        vmdy.val[i] = keep ? vdy.val[i] : zero_t;
        s_dy += mdy;
        s_dy_x = fmaf(mdy, xf[i] - mean, s_dy_x);
      }
      smem_mdy[m] = vmdy;
      if (d_add_v != nullptr) {
        d_add_v[off] = vmdy;
      }
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const float s_dy_xhat = s_dy_x * invstd;
    if (dw_ptr != nullptr) {
      dw_ptr[c] = common::cuda::Cast<TWeight>(s_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float inv_M = 1.0f / static_cast<float>(M);
    s_mean_dy = s_dy * inv_M;
    s_coeff_x = invstd * (s_dy_xhat * inv_M);
  }
  __syncthreads();

  if (training) {
    const float mean_dy = s_mean_dy;
    const float coeff_x = s_coeff_x;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        float xf[VecSize];
        float mdyf[VecSize];
        UnpackBnVec<T, VecSize>(vx_reg[it], xf);
        UnpackBnVec<T, VecSize>(smem_mdy[m], mdyf);
        float dxf[VecSize];
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          dxf[i] = scale * (mdyf[i] - mean_dy - (xf[i] - mean) * coeff_x);
        }
        dx_v[idx] = PackBnVec<T, VecSize>(dxf);
      }
    }
  } else {
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int32_t m = static_cast<int32_t>(threadIdx.x) + it * BLOCK_SIZE;
      if (m < M_v) {
        const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
        float mdyf[VecSize];
        UnpackBnVec<T, VecSize>(smem_mdy[m], mdyf);
        float dxf[VecSize];
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          dxf[i] = scale * mdyf[i];
        }
        dx_v[idx] = PackBnVec<T, VecSize>(dxf);
      }
    }
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, bool UseLdcs = true>
__global__ void BatchNorm2dAddActSinglePassFusedBackwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ y_ptr,
    const T *__restrict__ dy_ptr, const TWeight *__restrict__ w_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    int32_t N, int32_t C, FastDivMod hw_v_div, int32_t hw_v_shift,
    TWeight *__restrict__ dw_ptr, TWeight *__restrict__ db_ptr,
    T *__restrict__ dx_ptr, T *__restrict__ d_add_ptr, bool training) {
  using VecT = AlignedBnVec<T, VecSize>;
  __shared__ float s_mean_dy;
  __shared__ float s_coeff_x;

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gamma = w_ptr ? common::cuda::Cast<float>(w_ptr[c]) : 1.0f;
  const float scale = gamma * invstd;

  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *y_v = reinterpret_cast<const VecT *>(y_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  VecT *dx_v = reinterpret_cast<VecT *>(dx_ptr);
  VecT *d_add_v = d_add_ptr ? reinterpret_cast<VecT *>(d_add_ptr) : nullptr;
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = N * HW_v;
  const int64_t M = static_cast<int64_t>(M_v) * VecSize;
  const T zero_t = common::cuda::Cast<T>(0.0f);

  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
  for (int32_t m = threadIdx.x; m < M_v; m += BLOCK_SIZE) {
    const int64_t off = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
    const VecT vdy = LoadBnVecStream<UseLdcs, T, VecSize>(dy_v, off);
    float xf[VecSize];
    float yf[VecSize];
    float dyf[VecSize];
    UnpackBnVec<T, VecSize>(x_v[off], xf);
    UnpackBnVec<T, VecSize>(LoadBnVecStream<UseLdcs, T, VecSize>(y_v, off), yf);
    UnpackBnVec<T, VecSize>(vdy, dyf);
    VecT vmdy;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const bool keep = (ActType == 1) ? !(yf[i] <= 0.0f)
                                       : (!(yf[i] <= 0.0f) && !(yf[i] >= 6.0f));
      const float mdy = keep ? dyf[i] : 0.0f;
      vmdy.val[i] = keep ? vdy.val[i] : zero_t;
      s_dy += mdy;
      s_dy_x = fmaf(mdy, xf[i] - mean, s_dy_x);
    }
    if (d_add_v != nullptr) {
      d_add_v[off] = vmdy;
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const float s_dy_xhat = s_dy_x * invstd;
    if (dw_ptr != nullptr) {
      dw_ptr[c] = common::cuda::Cast<TWeight>(s_dy_xhat);
    }
    if (db_ptr != nullptr) {
      db_ptr[c] = common::cuda::Cast<TWeight>(s_dy);
    }
    const float inv_M = 1.0f / static_cast<float>(M);
    s_mean_dy = s_dy * inv_M;
    s_coeff_x = invstd * (s_dy_xhat * inv_M);
  }
  __syncthreads();

  const float mean_dy = s_mean_dy;
  const float coeff_x = s_coeff_x;
  for (int32_t m = threadIdx.x; m < M_v; m += BLOCK_SIZE) {
    const int64_t idx = BnVecIdx(m, c, C, hw_v_div, hw_v_shift);
    float xf[VecSize];
    UnpackBnVec<T, VecSize>(LoadBnVecStream<UseLdcs, T, VecSize>(x_v, idx), xf);
    float dxf[VecSize];
    if (d_add_v != nullptr) {
      float mdyf[VecSize];
      UnpackBnVec<T, VecSize>(d_add_v[idx], mdyf);
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        dxf[i] = training
                     ? scale * (mdyf[i] - mean_dy - (xf[i] - mean) * coeff_x)
                     : scale * mdyf[i];
      }
    } else {
      float yf[VecSize];
      float dyf[VecSize];
      UnpackBnVec<T, VecSize>(y_v[idx], yf);
      UnpackBnVec<T, VecSize>(dy_v[idx], dyf);
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        const float mdy = MaskFromY<ActType>(yf[i], dyf[i]);
        dxf[i] = training ? scale * (mdy - mean_dy - (xf[i] - mean) * coeff_x)
                          : scale * mdy;
      }
    }
    dx_v[idx] = PackBnVec<T, VecSize>(dxf);
  }
}

template <int BLOCK_SIZE, typename T, typename TWeight, int VecSize,
          int ActType, bool UseLdcs = true>
__global__ void BatchNorm2dAddActBackwardPartialVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ y_ptr,
    const T *__restrict__ dy_ptr, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, int32_t N, int32_t C,
    FastDivMod hw_v_div, int32_t hw_v_shift, int32_t blocks_per_c,
    float *__restrict__ partial_buf, T *__restrict__ masked_dy_ptr,
    int32_t *__restrict__ done_cnt, TWeight *__restrict__ dw_ptr,
    TWeight *__restrict__ db_ptr, float *__restrict__ mean_dy_ptr,
    float *__restrict__ mean_dy_xhat_ptr) {
  using VecT = AlignedBnVec<T, VecSize>;
  constexpr bool kBf16x8 = std::is_same_v<T, __nv_bfloat16> && VecSize == 8;
  __shared__ int32_t s_is_last;

  const int32_t bc = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const VecT *x_v = reinterpret_cast<const VecT *>(x_ptr);
  const VecT *y_v = reinterpret_cast<const VecT *>(y_ptr);
  const VecT *dy_v = reinterpret_cast<const VecT *>(dy_ptr);
  VecT *mdy_v = reinterpret_cast<VecT *>(masked_dy_ptr);
  const int32_t HW_v = hw_v_div.d;

  float s_dy = 0.0f;
  float s_dy_x = 0.0f;
  auto accum_at = [&](int64_t off) {
    if constexpr (kBf16x8) {
      // Keep x_ptr L2-cached for Pass 2; stream dead y_ptr & dy_ptr via __ldcs.
      const uint4 vx = reinterpret_cast<const uint4 *>(x_ptr)[off];
      const uint4 vy =
          UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(y_ptr) + off)
                  : reinterpret_cast<const uint4 *>(y_ptr)[off];
      const uint4 vdy =
          UseLdcs ? __ldcs(reinterpret_cast<const uint4 *>(dy_ptr) + off)
                  : reinterpret_cast<const uint4 *>(dy_ptr)[off];
      auto mask_w = [&](uint32_t wx, uint32_t wy, uint32_t wd) -> uint32_t {
        const float2 fx = UnpackBf16x2Word(wx);
        const float2 fy = UnpackBf16x2Word(wy);
        const float2 fd = UnpackBf16x2Word(wd);
        const bool k0 = (ActType == 1) ? !(fy.x <= 0.0f)
                                       : (!(fy.x <= 0.0f) && !(fy.x >= 6.0f));
        const bool k1 = (ActType == 1) ? !(fy.y <= 0.0f)
                                       : (!(fy.y <= 0.0f) && !(fy.y >= 6.0f));
        const float m0 = k0 ? fd.x : 0.0f;
        const float m1 = k1 ? fd.y : 0.0f;
        s_dy += m0;
        s_dy_x = fmaf(m0, fx.x - mean, s_dy_x);
        s_dy += m1;
        s_dy_x = fmaf(m1, fx.y - mean, s_dy_x);
        return (k0 ? (wd & 0xffffU) : 0U) | (k1 ? (wd & 0xffff0000U) : 0U);
      };
      reinterpret_cast<uint4 *>(masked_dy_ptr)[off] =
          make_uint4(mask_w(vx.x, vy.x, vdy.x), mask_w(vx.y, vy.y, vdy.y),
                     mask_w(vx.z, vy.z, vdy.z), mask_w(vx.w, vy.w, vdy.w));
    } else {
      const T zero_t = common::cuda::Cast<T>(0.0f);
      const VecT vdy = LoadBnVecStream<UseLdcs>(dy_v, off);
      float xf[VecSize];
      float yf[VecSize];
      float dyf[VecSize];
      UnpackBnVec<T, VecSize>(x_v[off], xf);
      UnpackBnVec<T, VecSize>(LoadBnVecStream<UseLdcs>(y_v, off), yf);
      UnpackBnVec<T, VecSize>(vdy, dyf);
      VecT vmdy;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        const bool keep = (ActType == 1)
                              ? !(yf[i] <= 0.0f)
                              : (!(yf[i] <= 0.0f) && !(yf[i] >= 6.0f));
        const float mdy = keep ? dyf[i] : 0.0f;
        vmdy.val[i] = keep ? vdy.val[i] : zero_t;
        s_dy += mdy;
        s_dy_x = fmaf(mdy, xf[i] - mean, s_dy_x);
      }
      mdy_v[off] = vmdy;
    }
  };

  if ((HW_v % BLOCK_SIZE) == 0 && (N % blocks_per_c) == 0) {
    const int32_t n_per_blk = N / blocks_per_c;
    const int32_t n_start = bc * n_per_blk;
    const int64_t img_stride = static_cast<int64_t>(C) * HW_v;
    int64_t base = (static_cast<int64_t>(n_start) * C + c) * HW_v + threadIdx.x;
    for (int32_t it = 0; it < n_per_blk; ++it, base += img_stride) {
      for (int32_t h = 0; h < HW_v; h += BLOCK_SIZE) {
        accum_at(base + h);
      }
    }
  } else {
    const int32_t M_v = N * HW_v;
    const int32_t chunk_start =
        static_cast<int32_t>((static_cast<int64_t>(M_v) * bc) / blocks_per_c);
    const int32_t chunk_end = static_cast<int32_t>(
        (static_cast<int64_t>(M_v) * (bc + 1)) / blocks_per_c);
    for (int32_t m = chunk_start + threadIdx.x; m < chunk_end;
         m += BLOCK_SIZE) {
      accum_at(BnVecIdx(m, c, C, hw_v_div, hw_v_shift));
    }
  }

  BlockReduceSum2FP32<BLOCK_SIZE>(s_dy, s_dy_x);
  if (threadIdx.x == 0) {
    const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
    const int64_t out_idx = static_cast<int64_t>(c) * blocks_per_c + bc;
    if (done_cnt != nullptr) {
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
    } else {
      partial_buf[out_idx] = s_dy;
      partial_buf[stride + out_idx] = s_dy_x * invstd;
    }
  }
  if (done_cnt != nullptr) {
    __syncthreads();
    if (s_is_last != 0 && threadIdx.x < 32) {
      const int32_t lane = static_cast<int32_t>(threadIdx.x);
      const int64_t stride = static_cast<int64_t>(C) * blocks_per_c;
      float f_dy = 0.0f;
      float f_dy_xhat = 0.0f;
      if (lane < blocks_per_c) {
        const int64_t idx = static_cast<int64_t>(c) * blocks_per_c + lane;
        f_dy = __ldcg(partial_buf + idx);
        f_dy_xhat = __ldcg(partial_buf + stride + idx);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        f_dy += __shfl_down_sync(0xffffffffU, f_dy, offset);
        f_dy_xhat += __shfl_down_sync(0xffffffffU, f_dy_xhat, offset);
      }
      if (lane == 0) {
        if (dw_ptr != nullptr) {
          dw_ptr[c] = common::cuda::Cast<TWeight>(f_dy_xhat);
        }
        if (db_ptr != nullptr) {
          db_ptr[c] = common::cuda::Cast<TWeight>(f_dy);
        }
        const int64_t M = static_cast<int64_t>(N) * HW_v * VecSize;
        const float inv_M = 1.0f / static_cast<float>(M);
        mean_dy_ptr[c] = f_dy * inv_M;
        mean_dy_xhat_ptr[c] = f_dy_xhat * inv_M;
      }
    }
  }
}

template <typename T, int ActType>
__global__ void BatchNorm2dAddActMaskScalarKernel(const T *__restrict__ y_ptr,
                                                  const T *__restrict__ dy_ptr,
                                                  T *__restrict__ out_ptr,
                                                  int64_t total) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const T zero_t = common::cuda::Cast<T>(0.0f);
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const float y_f = common::cuda::Cast<float>(y_ptr[idx]);
    const bool keep =
        (ActType == 1) ? !(y_f <= 0.0f) : (!(y_f <= 0.0f) && !(y_f >= 6.0f));
    out_ptr[idx] = keep ? dy_ptr[idx] : zero_t;
  }
}

inline int64_t ChooseBatchNormSplitBlocks(int64_t C, int64_t M) {
  if (M <= 4096 || (C >= 64 && M <= 8192) || (C >= 128 && M <= 32768) ||
      C >= 512) {
    return 1;
  }
  const int64_t target_blocks =
      std::max<int64_t>(1, 1024 / std::max<int64_t>(C, 1));
  return std::min<int64_t>(std::min<int64_t>(CEIL_DIV(M, 4096), target_blocks),
                           64);
}
}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForwardImpl(const std::shared_ptr<Tensor> &input,
                       const std::shared_ptr<Tensor> &add_input,
                       const std::shared_ptr<Tensor> &weight,
                       const std::shared_ptr<Tensor> &bias,
                       const std::shared_ptr<Tensor> &running_mean,
                       const std::shared_ptr<Tensor> &running_var,
                       const std::shared_ptr<Tensor> &num_batches_tracked,
                       bool training, float momentum, float eps,
                       int32_t act_type,
                       const std::shared_ptr<Tensor> &pre_mean = nullptr,
                       const std::shared_ptr<Tensor> &pre_invstd = nullptr) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  if (add_input) {
    CHECK(add_input->Dims() == dims)
        << "BatchNorm2dAddForward add_input dims mismatch";
    CHECK_EQ(static_cast<int>(add_input->Dtype()),
             static_cast<int>(input->Dtype()));
  }
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;
  if (training) {
    CHECK_GT(M, 1) << "BatchNorm2d training requires N*H*W > 1 per channel";
  } else {
    CHECK_NOTNULL(running_mean);
    CHECK_NOTNULL(running_var);
  }
  if (running_mean) {
    CHECK_EQ(static_cast<int>(running_mean->Dtype()),
             static_cast<int>(DataType::kFLOAT32));
    CHECK_EQ(static_cast<int>(running_var->Dtype()),
             static_cast<int>(DataType::kFLOAT32));
  }
  if (weight) {
    CHECK_EQ(weight->Dims().size(), 1);
    CHECK_EQ(weight->Dims()[0], C);
  }
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], C);
  }
  if (weight && bias) {
    CHECK_EQ(static_cast<int>(weight->Dtype()),
             static_cast<int>(bias->Dtype()));
  }

  auto device = input->GetDevice();
  const bool has_pre = (pre_mean != nullptr && pre_invstd != nullptr);
  auto output = std::make_shared<Tensor>(dims, input->Dtype(), device);
  auto save_mean = has_pre
                       ? pre_mean
                       : std::make_shared<Tensor>(std::vector<int64_t>{C},
                                                  DataType::kFLOAT32, device);
  auto save_invstd = has_pre
                         ? pre_invstd
                         : std::make_shared<Tensor>(std::vector<int64_t>{C},
                                                    DataType::kFLOAT32, device);

  const size_t total = output->NumElements();
  if (total == 0) {
    return {output, save_mean, save_invstd};
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const DataType weight_dtype =
      weight ? weight->Dtype() : (bias ? bias->Dtype() : DataType::kFLOAT32);
  int64_t *nbt_ptr =
      (training && num_batches_tracked)
          ? static_cast<int64_t *>(num_batches_tracked->DataPtr())
          : nullptr;

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {input->Dtype(), weight_dtype},
      [=]<typename T, typename TWeight>() {
        const T *x_ptr = static_cast<const T *>(input->DataPtr());
        const T *add_ptr =
            add_input ? static_cast<const T *>(add_input->DataPtr()) : nullptr;
        const TWeight *w_ptr =
            weight ? static_cast<const TWeight *>(weight->DataPtr()) : nullptr;
        const TWeight *b_ptr =
            bias ? static_cast<const TWeight *>(bias->DataPtr()) : nullptr;
        T *y_ptr = static_cast<T *>(output->DataPtr());
        float *rm_ptr = running_mean
                            ? static_cast<float *>(running_mean->DataPtr())
                            : nullptr;
        float *rv_ptr = running_var
                            ? static_cast<float *>(running_var->DataPtr())
                            : nullptr;
        float *sm_ptr = static_cast<float *>(save_mean->DataPtr());
        float *si_ptr = static_cast<float *>(save_invstd->DataPtr());

        constexpr int kVec = kBnVecSize<T>;
        const bool use_vec = (HW % kVec == 0) && Is16ByteAligned(x_ptr) &&
                             Is16ByteAligned(y_ptr) &&
                             (add_ptr == nullptr || Is16ByteAligned(add_ptr));

        if (has_pre) {
          // Precomputed save_mean/save_invstd (and updated running stats) from
          // preceding Conv2d epilogue — skip stats reduction completely.
        } else if (training) {
          constexpr int kReduceBlock = 256;
          const double inv_M = (M > 0) ? (1.0 / static_cast<double>(M)) : 0.0;
          const double inv_M_unbiased =
              (M > 1) ? (1.0 / static_cast<double>(M - 1)) : 0.0;
          const int64_t blocks_per_c = ChooseBatchNormSplitBlocks(C, M);
          if (blocks_per_c == 1) {
            if (use_vec) {
              const int64_t HW_v = HW / kVec;
              const FastDivMod hw_v_div(HW_v);
              DispatchBool(add_ptr != nullptr, [&]<bool HasAdd>() {
                DispatchActType(act_type, [&]<int ActType>() {
                  if constexpr (!std::is_same_v<T, double> &&
                                (std::is_same_v<TWeight, float> ||
                                 std::is_same_v<TWeight, T>)) {
                    const int64_t M_v = N * HW_v;
                    const int32_t hw_v_shift = ExactLog2OrNeg1(HW_v);
                    const int64_t reg_cap = GetBnRegCacheMaxMvFwd();
                    if (M_v <= 256 && M_v <= reg_cap) {
                      BatchNorm2dSinglePassRegCachedForwardVecKernel<
                          256, T, TWeight, kVec, ActType, 1, HasAdd>
                          <<<static_cast<unsigned int>(C), 256, 0,
                             cuda_stream>>>(x_ptr, add_ptr, w_ptr, b_ptr,
                                            static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, inv_M, inv_M_unbiased,
                                            sm_ptr, si_ptr, rm_ptr, rv_ptr,
                                            nbt_ptr, y_ptr, momentum, eps);
                      return;
                    }
                    if (M_v <= 512 && M_v <= reg_cap) {
                      BatchNorm2dSinglePassRegCachedForwardVecKernel<
                          256, T, TWeight, kVec, ActType, 2, HasAdd>
                          <<<static_cast<unsigned int>(C), 256, 0,
                             cuda_stream>>>(x_ptr, add_ptr, w_ptr, b_ptr,
                                            static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, inv_M, inv_M_unbiased,
                                            sm_ptr, si_ptr, rm_ptr, rv_ptr,
                                            nbt_ptr, y_ptr, momentum, eps);
                      return;
                    }
                    if (M_v <= 1024 && M_v <= reg_cap) {
                      BatchNorm2dSinglePassRegCachedForwardVecKernel<
                          256, T, TWeight, kVec, ActType, 4, HasAdd>
                          <<<static_cast<unsigned int>(C), 256, 0,
                             cuda_stream>>>(x_ptr, add_ptr, w_ptr, b_ptr,
                                            static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, inv_M, inv_M_unbiased,
                                            sm_ptr, si_ptr, rm_ptr, rv_ptr,
                                            nbt_ptr, y_ptr, momentum, eps);
                      return;
                    }
                    if (M_v <= 2048 && M_v <= reg_cap) {
                      BatchNorm2dSinglePassRegCachedForwardVecKernel<
                          512, T, TWeight, kVec, ActType, 4, HasAdd>
                          <<<static_cast<unsigned int>(C), 512, 0,
                             cuda_stream>>>(x_ptr, add_ptr, w_ptr, b_ptr,
                                            static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, inv_M, inv_M_unbiased,
                                            sm_ptr, si_ptr, rm_ptr, rv_ptr,
                                            nbt_ptr, y_ptr, momentum, eps);
                      return;
                    }
                    if (M_v <= 4096 && M_v <= reg_cap) {
                      if (C > GetDeviceSmCount(device.index()) &&
                          UseBnWave512Fwd()) {
                        BatchNorm2dSinglePassRegCachedForwardVecKernel<
                            512, T, TWeight, kVec, ActType, 8, HasAdd, 2>
                            <<<static_cast<unsigned int>(C), 512, 0,
                               cuda_stream>>>(x_ptr, add_ptr, w_ptr, b_ptr,
                                              static_cast<int32_t>(N),
                                              static_cast<int32_t>(C), hw_v_div,
                                              hw_v_shift, inv_M, inv_M_unbiased,
                                              sm_ptr, si_ptr, rm_ptr, rv_ptr,
                                              nbt_ptr, y_ptr, momentum, eps);
                        return;
                      }
                      BatchNorm2dSinglePassRegCachedForwardVecKernel<
                          1024, T, TWeight, kVec, ActType, 4, HasAdd>
                          <<<static_cast<unsigned int>(C), 1024, 0,
                             cuda_stream>>>(x_ptr, add_ptr, w_ptr, b_ptr,
                                            static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, inv_M, inv_M_unbiased,
                                            sm_ptr, si_ptr, rm_ptr, rv_ptr,
                                            nbt_ptr, y_ptr, momentum, eps);
                      return;
                    }
                  }
                  BatchNorm2dSinglePassFusedForwardVecKernel<
                      kReduceBlock, T, TWeight, kVec, ActType, HasAdd>
                      <<<static_cast<unsigned int>(C), kReduceBlock, 0,
                         cuda_stream>>>(x_ptr, add_ptr, w_ptr, b_ptr,
                                        static_cast<int32_t>(N),
                                        static_cast<int32_t>(C), hw_v_div,
                                        ExactLog2OrNeg1(HW_v), inv_M,
                                        inv_M_unbiased, sm_ptr, si_ptr, rm_ptr,
                                        rv_ptr, nbt_ptr, y_ptr, momentum, eps);
                });
              });
              return;
            } else {
              const FastDivMod hw_div(HW);
              BatchNorm2dSinglePassStatsKernel<kReduceBlock, T>
                  <<<static_cast<unsigned int>(C), kReduceBlock, 0,
                     cuda_stream>>>(x_ptr, static_cast<int32_t>(N),
                                    static_cast<int32_t>(C), hw_div, inv_M,
                                    inv_M_unbiased, sm_ptr, si_ptr, rm_ptr,
                                    rv_ptr, nbt_ptr, momentum, eps);
            }
          } else {
            int64_t eff_blocks_per_c = blocks_per_c;
            const int64_t HW_v = HW / kVec;
            const int64_t wave128_b =
                (use_vec && UseBnWave128Partial() && (HW_v % 128) == 0)
                    ? ChooseBatchNormWave128SplitBlocks(
                          N, C, GetDeviceSmCount(device.index()))
                    : 0;
            const bool use_wave128 = (wave128_b > 1);
            if (use_wave128) {
              eff_blocks_per_c = wave128_b;
            }
            const bool fuse_fin =
                use_vec && UseBnFusedFinalize() && (eff_blocks_per_c <= 32);
            float *pbuf = static_cast<float *>(GetBatchNormScratch(
                device, 0,
                static_cast<size_t>(2 * C * eff_blocks_per_c + C) *
                    sizeof(float)));
            int32_t *done_cnt =
                fuse_fin ? GetBatchNormDoneCounters(device, C, cuda_stream)
                         : nullptr;
            const dim3 grid1(static_cast<unsigned int>(eff_blocks_per_c),
                             static_cast<unsigned int>(C));
            if (use_vec) {
              const FastDivMod hw_v_div(HW_v);
              if (use_wave128) {
                BatchNorm2dWelfordPartialVecKernel<128, T, kVec>
                    <<<grid1, 128, 0, cuda_stream>>>(
                        x_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
                        hw_v_div, ExactLog2OrNeg1(HW_v),
                        static_cast<int32_t>(eff_blocks_per_c), pbuf, done_cnt,
                        inv_M, inv_M_unbiased, sm_ptr, si_ptr, rm_ptr, rv_ptr,
                        nbt_ptr, momentum, eps);
              } else {
                BatchNorm2dWelfordPartialVecKernel<kReduceBlock, T, kVec>
                    <<<grid1, kReduceBlock, 0, cuda_stream>>>(
                        x_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
                        hw_v_div, ExactLog2OrNeg1(HW_v),
                        static_cast<int32_t>(eff_blocks_per_c), pbuf, done_cnt,
                        inv_M, inv_M_unbiased, sm_ptr, si_ptr, rm_ptr, rv_ptr,
                        nbt_ptr, momentum, eps);
              }
            } else {
              const FastDivMod hw_div(HW);
              BatchNorm2dWelfordPartialKernel<kReduceBlock, T>
                  <<<grid1, kReduceBlock, 0, cuda_stream>>>(
                      x_ptr, static_cast<int32_t>(N), static_cast<int32_t>(C),
                      hw_div, static_cast<int32_t>(eff_blocks_per_c), pbuf);
            }
            if (!fuse_fin) {
              if (eff_blocks_per_c <= 32) {
                BatchNorm2dFinalizeStatsKernel<32>
                    <<<static_cast<unsigned int>(C), 32, 0, cuda_stream>>>(
                        pbuf, inv_M, inv_M_unbiased, static_cast<int32_t>(C),
                        static_cast<int32_t>(eff_blocks_per_c), sm_ptr, si_ptr,
                        rm_ptr, rv_ptr, nbt_ptr, momentum, eps);
              } else {
                BatchNorm2dFinalizeStatsKernel<64>
                    <<<static_cast<unsigned int>(C), 64, 0, cuda_stream>>>(
                        pbuf, inv_M, inv_M_unbiased, static_cast<int32_t>(C),
                        static_cast<int32_t>(eff_blocks_per_c), sm_ptr, si_ptr,
                        rm_ptr, rv_ptr, nbt_ptr, momentum, eps);
              }
            }
          }
        } else {
          constexpr int kEvalBlock = 256;
          BatchNorm2dEvalStatsKernel<<<static_cast<unsigned int>(
                                           CEIL_DIV(C, kEvalBlock)),
                                       kEvalBlock, 0, cuda_stream>>>(
              rm_ptr, rv_ptr, sm_ptr, si_ptr, C, eps);
        }

        constexpr unsigned int kApplyBlock = 256;
        DispatchBool(add_ptr != nullptr, [&]<bool HasAdd>() {
          DispatchActType(act_type, [&]<int ActType>() {
            if (use_vec) {
              const int64_t HW_v = HW / kVec;
              if (UseBnPlaneApply() && C <= 65535 && N <= 65535 &&
                  (HW_v % 128) == 0) {
                const dim3 plane_grid(static_cast<unsigned int>(C),
                                      static_cast<unsigned int>(N));
                const bool use_fwd_ldcs =
                    (std::is_same_v<T, float> ||
                     std::is_same_v<T, __nv_bfloat16>)&&UseBnFwdPlaneLdcs();
                DispatchBool(use_fwd_ldcs, [&]<bool UseLdcs>() {
                  if (HW_v == 128) {
                    BatchNorm2dForwardApplyPlaneVecKernel<
                        128, T, TWeight, kVec, ActType, HasAdd, true, UseLdcs>
                        <<<plane_grid, 128, 0, cuda_stream>>>(
                            x_ptr, add_ptr, w_ptr, b_ptr, sm_ptr, si_ptr, y_ptr,
                            static_cast<int32_t>(C),
                            static_cast<int32_t>(HW_v));
                  } else if (HW_v == 256) {
                    BatchNorm2dForwardApplyPlaneVecKernel<
                        256, T, TWeight, kVec, ActType, HasAdd, true, UseLdcs>
                        <<<plane_grid, 256, 0, cuda_stream>>>(
                            x_ptr, add_ptr, w_ptr, b_ptr, sm_ptr, si_ptr, y_ptr,
                            static_cast<int32_t>(C),
                            static_cast<int32_t>(HW_v));
                  } else {
                    BatchNorm2dForwardApplyPlaneVecKernel<
                        256, T, TWeight, kVec, ActType, HasAdd, false, UseLdcs>
                        <<<plane_grid, 256, 0, cuda_stream>>>(
                            x_ptr, add_ptr, w_ptr, b_ptr, sm_ptr, si_ptr, y_ptr,
                            static_cast<int32_t>(C),
                            static_cast<int32_t>(HW_v));
                  }
                });
              } else {
                const int64_t total_vecs = N * C * HW_v;
                const FastDivMod hw_v_div(HW_v);
                const FastDivMod c_div(C);
                const unsigned int grid_x =
                    static_cast<unsigned int>(std::max<int64_t>(
                        1, std::min<int64_t>(CEIL_DIV(total_vecs, kApplyBlock),
                                             65535)));
                BatchNorm2dForwardApplyVecKernel<T, TWeight, kVec, ActType,
                                                 HasAdd>
                    <<<grid_x, kApplyBlock, 0, cuda_stream>>>(
                        x_ptr, add_ptr, w_ptr, b_ptr, sm_ptr, si_ptr, y_ptr,
                        total_vecs, hw_v_div, ExactLog2OrNeg1(HW_v), c_div,
                        ExactLog2OrNeg1(C));
              }
            } else {
              const FastDivMod hw_div(HW);
              const dim3 apply_grid(
                  static_cast<unsigned int>(std::max<int64_t>(
                      1, std::min<int64_t>(CEIL_DIV(M, kApplyBlock), 65535))),
                  static_cast<unsigned int>(std::min<int64_t>(C, 65535)));
              BatchNorm2dForwardApplyKernel<T, TWeight, ActType, HasAdd>
                  <<<apply_grid, kApplyBlock, 0, cuda_stream>>>(
                      x_ptr, add_ptr, w_ptr, b_ptr, sm_ptr, si_ptr, y_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C), hw_div);
            }
          });
        });
      },
      "CUDA BatchNorm2dForward");

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool training, float momentum, float eps, int32_t act_type) {
  return BatchNorm2dForwardImpl(input, nullptr, weight, bias, running_mean,
                                running_var, num_batches_tracked, training,
                                momentum, eps, act_type);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dAddForward(const std::shared_ptr<Tensor> &input,
                      const std::shared_ptr<Tensor> &add_input,
                      const std::shared_ptr<Tensor> &weight,
                      const std::shared_ptr<Tensor> &bias,
                      const std::shared_ptr<Tensor> &running_mean,
                      const std::shared_ptr<Tensor> &running_var,
                      const std::shared_ptr<Tensor> &num_batches_tracked,
                      bool training, float momentum, float eps,
                      int32_t act_type) {
  return BatchNorm2dForwardImpl(input, add_input, weight, bias, running_mean,
                                running_var, num_batches_tracked, training,
                                momentum, eps, act_type);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForwardWithPreStats(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked,
    const std::shared_ptr<Tensor> &pre_mean,
    const std::shared_ptr<Tensor> &pre_invstd, bool training, float momentum,
    float eps, int32_t act_type) {
  return BatchNorm2dForwardImpl(input, nullptr, weight, bias, running_mean,
                                running_var, num_batches_tracked, training,
                                momentum, eps, act_type, pre_mean, pre_invstd);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dAddForwardWithPreStats(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &add_input,
    const std::shared_ptr<Tensor> &weight, const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked,
    const std::shared_ptr<Tensor> &pre_mean,
    const std::shared_ptr<Tensor> &pre_invstd, bool training, float momentum,
    float eps, int32_t act_type) {
  return BatchNorm2dForwardImpl(input, add_input, weight, bias, running_mean,
                                running_var, num_batches_tracked, training,
                                momentum, eps, act_type, pre_mean, pre_invstd);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &bias,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    const std::shared_ptr<Tensor> &grad_output, bool training,
                    float /*eps*/, int32_t act_type) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;

  auto device = input->GetDevice();
  auto grad_out_casted =
      grad_output->Dtype() == input->Dtype()
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  auto grad_input = std::make_shared<Tensor>(dims, input->Dtype(), device);
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;
  if (weight) {
    grad_weight =
        std::make_shared<Tensor>(weight->Dims(), weight->Dtype(), device);
    grad_bias =
        std::make_shared<Tensor>(weight->Dims(), weight->Dtype(), device);
  }

  const size_t total = grad_input->NumElements();
  if (total == 0) {
    return {grad_input, grad_weight, grad_bias};
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const DataType weight_dtype =
      weight ? weight->Dtype() : (bias ? bias->Dtype() : DataType::kFLOAT32);

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {input->Dtype(), weight_dtype},
      [=]<typename T, typename TWeight>() {
        const T *x_ptr = static_cast<const T *>(input->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_out_casted->DataPtr());
        const TWeight *w_ptr =
            weight ? static_cast<const TWeight *>(weight->DataPtr()) : nullptr;
        const TWeight *b_ptr =
            bias ? static_cast<const TWeight *>(bias->DataPtr()) : nullptr;
        const float *sm_ptr = static_cast<const float *>(save_mean->DataPtr());
        const float *si_ptr =
            static_cast<const float *>(save_invstd->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());
        TWeight *dw_ptr = grad_weight
                              ? static_cast<TWeight *>(grad_weight->DataPtr())
                              : nullptr;
        TWeight *db_ptr =
            grad_bias ? static_cast<TWeight *>(grad_bias->DataPtr()) : nullptr;

        constexpr int kVec = kBnVecSize<T>;
        const bool use_vec = (HW % kVec == 0) && Is16ByteAligned(x_ptr) &&
                             Is16ByteAligned(dy_ptr) && Is16ByteAligned(dx_ptr);

        float *mean_dy_ptr = nullptr;
        float *mean_dy_xhat_ptr = nullptr;

        DispatchActType(act_type, [&]<int ActType>() {
          if (training || dw_ptr != nullptr) {
            mean_dy_ptr = static_cast<float *>(GetBatchNormScratch(
                device, 1, static_cast<size_t>(2 * C) * sizeof(float)));
            mean_dy_xhat_ptr = mean_dy_ptr + C;

            constexpr int kReduceBlock = 256;
            const int64_t blocks_per_c = ChooseBatchNormSplitBlocks(C, M);
            if (blocks_per_c == 1) {
              if (use_vec) {
                const int64_t HW_v = HW / kVec;
                const FastDivMod hw_v_div(HW_v);
                if constexpr (!std::is_same_v<T, double> &&
                              (std::is_same_v<TWeight, float> ||
                               std::is_same_v<TWeight, T>)) {
                  const int64_t M_v = N * HW_v;
                  const int32_t hw_v_shift = ExactLog2OrNeg1(HW_v);
                  const int64_t reg_cap = GetBnRegCacheMaxMvBwd();
                  const bool use_sp_ldcs =
                      (std::is_same_v<T, float> ||
                       std::is_same_v<T, __nv_bfloat16>)&&UseBnSpBwdLdcs();
                  bool launched_sp = false;
                  DispatchBool(use_sp_ldcs, [&]<bool UseLdcs>() {
                    if (M_v <= 256 && M_v <= reg_cap) {
                      BatchNorm2dSinglePassRegCachedBackwardVecKernel<
                          256, T, TWeight, kVec, ActType, 1, 1, UseLdcs>
                          <<<static_cast<unsigned int>(C), 256, 0,
                             cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                            si_ptr, static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                            training);
                      launched_sp = true;
                      return;
                    }
                    if (M_v <= 512 && M_v <= reg_cap) {
                      BatchNorm2dSinglePassRegCachedBackwardVecKernel<
                          256, T, TWeight, kVec, ActType, 2, 1, UseLdcs>
                          <<<static_cast<unsigned int>(C), 256, 0,
                             cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                            si_ptr, static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                            training);
                      launched_sp = true;
                      return;
                    }
                    if (M_v <= 1024 && M_v <= reg_cap) {
                      BatchNorm2dSinglePassRegCachedBackwardVecKernel<
                          256, T, TWeight, kVec, ActType, 4, 4, UseLdcs>
                          <<<static_cast<unsigned int>(C), 256, 0,
                             cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                            si_ptr, static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                            training);
                      launched_sp = true;
                      return;
                    }
                    if (M_v <= 2048 && M_v <= reg_cap) {
                      BatchNorm2dSinglePassRegCachedBackwardVecKernel<
                          512, T, TWeight, kVec, ActType, 4, 2, UseLdcs>
                          <<<static_cast<unsigned int>(C), 512, 0,
                             cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                            si_ptr, static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                            training);
                      launched_sp = true;
                      return;
                    }
                    if (M_v <= 4096 && UseBnHybridSmemBwd4096() &&
                        C <= GetDeviceSmCount(device.index()) &&
                        ConfigureBnHybridSmem<
                            &BatchNorm2dSinglePassHybridSmemBackwardVecKernel<
                                1024, T, TWeight, kVec, ActType, 4, UseLdcs>>(
                            device.index())) {
                      const size_t smem_bytes = static_cast<size_t>(M_v) *
                                                sizeof(AlignedBnVec<T, kVec>);
                      BatchNorm2dSinglePassHybridSmemBackwardVecKernel<
                          1024, T, TWeight, kVec, ActType, 4, UseLdcs>
                          <<<static_cast<unsigned int>(C), 1024, smem_bytes,
                             cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                            si_ptr, static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                            training);
                      launched_sp = true;
                      return;
                    }
                    if (M_v <= 4096 && UseBnHalfRegBwd4096() &&
                        C > GetDeviceSmCount(device.index())) {
                      BatchNorm2dSinglePassHalfRegBackwardVecKernel<
                          512, T, TWeight, kVec, ActType, 8, 2, UseLdcs>
                          <<<static_cast<unsigned int>(C), 512, 0,
                             cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                            si_ptr, static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                            training);
                      launched_sp = true;
                      return;
                    }
                    if (M_v <= 4096 && M_v <= reg_cap) {
                      BatchNorm2dSinglePassRegCachedBackwardVecKernel<
                          1024, T, TWeight, kVec, ActType, 4, 1, UseLdcs>
                          <<<static_cast<unsigned int>(C), 1024, 0,
                             cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                            si_ptr, static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                            training);
                      launched_sp = true;
                      return;
                    }
                    if (M_v > 2048 && UseBnFused512Bwd()) {
                      BatchNorm2dSinglePassFusedBackwardVecKernel<
                          512, T, TWeight, kVec, ActType, UseLdcs>
                          <<<static_cast<unsigned int>(C), 512, 0,
                             cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                            si_ptr, static_cast<int32_t>(N),
                                            static_cast<int32_t>(C), hw_v_div,
                                            hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                            training);
                      launched_sp = true;
                      return;
                    }
                  });
                  if (launched_sp) {
                    return;
                  }
                }
                const bool use_sp_ldcs =
                    (std::is_same_v<T, float> ||
                     std::is_same_v<T, __nv_bfloat16>)&&UseBnSpBwdLdcs();
                DispatchBool(use_sp_ldcs, [&]<bool UseLdcs>() {
                  BatchNorm2dSinglePassFusedBackwardVecKernel<
                      kReduceBlock, T, TWeight, kVec, ActType, UseLdcs>
                      <<<static_cast<unsigned int>(C), kReduceBlock, 0,
                         cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                        si_ptr, static_cast<int32_t>(N),
                                        static_cast<int32_t>(C), hw_v_div,
                                        ExactLog2OrNeg1(HW_v), dw_ptr, db_ptr,
                                        dx_ptr, training);
                });
                return;
              } else {
                const FastDivMod hw_div(HW);
                BatchNorm2dBackwardSinglePassReduceKernel<kReduceBlock, T,
                                                          TWeight, ActType>
                    <<<static_cast<unsigned int>(C), kReduceBlock, 0,
                       cuda_stream>>>(x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr,
                                      si_ptr, static_cast<int32_t>(N),
                                      static_cast<int32_t>(C), hw_div, dw_ptr,
                                      db_ptr, mean_dy_ptr, mean_dy_xhat_ptr);
              }
            } else {
              int64_t eff_blocks_per_c = blocks_per_c;
              const int64_t HW_v = HW / kVec;
              const int64_t wave128_b =
                  (use_vec && UseBnWave128Partial() && (HW_v % 128) == 0)
                      ? ChooseBatchNormWave128SplitBlocks(
                            N, C, GetDeviceSmCount(device.index()))
                      : 0;
              const bool use_wave128 = (wave128_b > 1);
              if (use_wave128) {
                eff_blocks_per_c = wave128_b;
              }
              const bool fuse_fin =
                  use_vec && UseBnFusedFinalize() && (eff_blocks_per_c <= 32);
              float *pbuf = static_cast<float *>(GetBatchNormScratch(
                  device, 0,
                  static_cast<size_t>(2 * C * eff_blocks_per_c) *
                      sizeof(float)));
              int32_t *done_cnt =
                  fuse_fin ? GetBatchNormDoneCounters(device, C, cuda_stream)
                           : nullptr;
              const dim3 grid1(static_cast<unsigned int>(eff_blocks_per_c),
                               static_cast<unsigned int>(C));
              if (use_vec) {
                const FastDivMod hw_v_div(HW_v);
                if (use_wave128) {
                  BatchNorm2dBackwardPartialVecKernel<128, T, TWeight, kVec,
                                                      ActType>
                      <<<grid1, 128, 0, cuda_stream>>>(
                          x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr, si_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C),
                          hw_v_div, ExactLog2OrNeg1(HW_v),
                          static_cast<int32_t>(eff_blocks_per_c), pbuf,
                          done_cnt, dw_ptr, db_ptr, mean_dy_ptr,
                          mean_dy_xhat_ptr);
                } else {
                  BatchNorm2dBackwardPartialVecKernel<kReduceBlock, T, TWeight,
                                                      kVec, ActType>
                      <<<grid1, kReduceBlock, 0, cuda_stream>>>(
                          x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr, si_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C),
                          hw_v_div, ExactLog2OrNeg1(HW_v),
                          static_cast<int32_t>(eff_blocks_per_c), pbuf,
                          done_cnt, dw_ptr, db_ptr, mean_dy_ptr,
                          mean_dy_xhat_ptr);
                }
              } else {
                const FastDivMod hw_div(HW);
                BatchNorm2dBackwardPartialKernel<kReduceBlock, T, TWeight,
                                                 ActType>
                    <<<grid1, kReduceBlock, 0, cuda_stream>>>(
                        x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr, si_ptr,
                        static_cast<int32_t>(N), static_cast<int32_t>(C),
                        hw_div, static_cast<int32_t>(eff_blocks_per_c), pbuf);
              }
              if (!fuse_fin) {
                if (eff_blocks_per_c <= 32) {
                  BatchNorm2dBackwardFinalizeKernel<32, TWeight>
                      <<<static_cast<unsigned int>(C), 32, 0, cuda_stream>>>(
                          pbuf, M, static_cast<int32_t>(C),
                          static_cast<int32_t>(eff_blocks_per_c), dw_ptr,
                          db_ptr, mean_dy_ptr, mean_dy_xhat_ptr);
                } else {
                  BatchNorm2dBackwardFinalizeKernel<64, TWeight>
                      <<<static_cast<unsigned int>(C), 64, 0, cuda_stream>>>(
                          pbuf, M, static_cast<int32_t>(C),
                          static_cast<int32_t>(eff_blocks_per_c), dw_ptr,
                          db_ptr, mean_dy_ptr, mean_dy_xhat_ptr);
                }
              }
            }
          }

          constexpr unsigned int kApplyBlock = 256;
          if (use_vec) {
            const int64_t HW_v = HW / kVec;
            if (UseBnPlaneApply() && C <= 65535 && N <= 65535 &&
                (HW_v % 128) == 0) {
              const dim3 plane_grid(static_cast<unsigned int>(C),
                                    static_cast<unsigned int>(N));
              const bool use_bwd_ldcs =
                  (std::is_same_v<T, float> ||
                   std::is_same_v<T, __nv_bfloat16>)&&UseBnPlaneLdcs();
              DispatchBool(use_bwd_ldcs, [&]<bool UseLdcs>() {
                if (HW_v == 128) {
                  BatchNorm2dBackwardInputPlaneVecKernel<128, T, TWeight, kVec,
                                                         ActType, true, UseLdcs>
                      <<<plane_grid, 128, 0, cuda_stream>>>(
                          x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr, si_ptr,
                          mean_dy_ptr, mean_dy_xhat_ptr, dx_ptr,
                          static_cast<int32_t>(C), static_cast<int32_t>(HW_v),
                          training);
                } else if (HW_v == 256) {
                  BatchNorm2dBackwardInputPlaneVecKernel<256, T, TWeight, kVec,
                                                         ActType, true, UseLdcs>
                      <<<plane_grid, 256, 0, cuda_stream>>>(
                          x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr, si_ptr,
                          mean_dy_ptr, mean_dy_xhat_ptr, dx_ptr,
                          static_cast<int32_t>(C), static_cast<int32_t>(HW_v),
                          training);
                } else {
                  BatchNorm2dBackwardInputPlaneVecKernel<
                      256, T, TWeight, kVec, ActType, false, UseLdcs>
                      <<<plane_grid, 256, 0, cuda_stream>>>(
                          x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr, si_ptr,
                          mean_dy_ptr, mean_dy_xhat_ptr, dx_ptr,
                          static_cast<int32_t>(C), static_cast<int32_t>(HW_v),
                          training);
                }
              });
            } else {
              const int64_t total_vecs = N * C * HW_v;
              const FastDivMod hw_v_div(HW_v);
              const FastDivMod c_div(C);
              const unsigned int grid_x =
                  static_cast<unsigned int>(std::max<int64_t>(
                      1, std::min<int64_t>(CEIL_DIV(total_vecs, kApplyBlock),
                                           65535)));
              const bool use_bwd_ldcs =
                  (std::is_same_v<T, float> ||
                   std::is_same_v<T, __nv_bfloat16>)&&UseBnPlaneLdcs();
              DispatchBool(use_bwd_ldcs, [&]<bool UseLdcs>() {
                BatchNorm2dBackwardInputVecKernel<T, TWeight, kVec, ActType,
                                                  UseLdcs>
                    <<<grid_x, kApplyBlock, 0, cuda_stream>>>(
                        x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr, si_ptr,
                        mean_dy_ptr, mean_dy_xhat_ptr, dx_ptr, total_vecs,
                        hw_v_div, ExactLog2OrNeg1(HW_v), c_div,
                        ExactLog2OrNeg1(C), training);
              });
            }
          } else {
            const FastDivMod hw_div(HW);
            const dim3 apply_grid(
                static_cast<unsigned int>(std::max<int64_t>(
                    1, std::min<int64_t>(CEIL_DIV(M, kApplyBlock), 65535))),
                static_cast<unsigned int>(std::min<int64_t>(C, 65535)));
            BatchNorm2dBackwardInputKernel<T, TWeight, ActType>
                <<<apply_grid, kApplyBlock, 0, cuda_stream>>>(
                    x_ptr, dy_ptr, w_ptr, b_ptr, sm_ptr, si_ptr, mean_dy_ptr,
                    mean_dy_xhat_ptr, dx_ptr, static_cast<int32_t>(N),
                    static_cast<int32_t>(C), hw_div, training);
          }
        });
      },
      "CUDA BatchNorm2dBackward");

  return {grad_input, grad_weight, grad_bias};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
BatchNorm2dAddActBackward(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &output,
                          const std::shared_ptr<Tensor> &weight,
                          const std::shared_ptr<Tensor> &bias,
                          const std::shared_ptr<Tensor> &save_mean,
                          const std::shared_ptr<Tensor> &save_invstd,
                          const std::shared_ptr<Tensor> &grad_output,
                          bool training, float eps, int32_t act_type,
                          bool need_grad_add) {
  CHECK(act_type == 1 || act_type == 2);
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;

  auto device = input->GetDevice();
  auto grad_out_casted =
      grad_output->Dtype() == input->Dtype()
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  auto grad_input = std::make_shared<Tensor>(dims, input->Dtype(), device);
  std::shared_ptr<Tensor> grad_add =
      need_grad_add ? std::make_shared<Tensor>(dims, input->Dtype(), device)
                    : nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;
  if (weight) {
    grad_weight =
        std::make_shared<Tensor>(weight->Dims(), weight->Dtype(), device);
    grad_bias =
        std::make_shared<Tensor>(weight->Dims(), weight->Dtype(), device);
  }

  const size_t total = grad_input->NumElements();
  if (total == 0) {
    return {grad_input, grad_add, grad_weight, grad_bias};
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const DataType weight_dtype =
      weight ? weight->Dtype() : (bias ? bias->Dtype() : DataType::kFLOAT32);

  bool used_fused = false;
  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {input->Dtype(), weight_dtype},
      [&]<typename T, typename TWeight>() {
        const T *x_ptr = static_cast<const T *>(input->DataPtr());
        const T *y_ptr = static_cast<const T *>(output->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_out_casted->DataPtr());
        const TWeight *w_ptr =
            weight ? static_cast<const TWeight *>(weight->DataPtr()) : nullptr;
        const float *sm_ptr = static_cast<const float *>(save_mean->DataPtr());
        const float *si_ptr =
            static_cast<const float *>(save_invstd->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());
        T *d_add_ptr =
            grad_add ? static_cast<T *>(grad_add->DataPtr()) : nullptr;
        TWeight *dw_ptr = grad_weight
                              ? static_cast<TWeight *>(grad_weight->DataPtr())
                              : nullptr;
        TWeight *db_ptr =
            grad_bias ? static_cast<TWeight *>(grad_bias->DataPtr()) : nullptr;

        constexpr int kVec = kBnVecSize<T>;
        const bool use_vec =
            (training || dw_ptr != nullptr) && (HW % kVec == 0) &&
            Is16ByteAligned(x_ptr) && Is16ByteAligned(y_ptr) &&
            Is16ByteAligned(dy_ptr) && Is16ByteAligned(dx_ptr) &&
            (d_add_ptr == nullptr || Is16ByteAligned(d_add_ptr));
        if (!use_vec) {
          return;
        }
        used_fused = true;

        const int64_t HW_v = HW / kVec;
        const FastDivMod hw_v_div(HW_v);
        const int32_t hw_v_shift = ExactLog2OrNeg1(HW_v);
        constexpr int kReduceBlock = 256;
        const int64_t blocks_per_c = ChooseBatchNormSplitBlocks(C, M);

        auto dispatch_act12 = [&]<typename Fn>(Fn &&fn) {
          if (act_type == 1) {
            fn.template operator()<1>();
          } else {
            fn.template operator()<2>();
          }
        };

        dispatch_act12([&]<int ActType>() {
          if (blocks_per_c == 1) {
            if constexpr (!std::is_same_v<T, double> &&
                          (std::is_same_v<TWeight, float> ||
                           std::is_same_v<TWeight, T>)) {
              const int64_t M_v = N * HW_v;
              const int64_t reg_cap = GetBnRegCacheMaxMvBwd();
              const bool use_sp_ldcs =
                  (std::is_same_v<T, float> ||
                   std::is_same_v<T, __nv_bfloat16>)&&UseBnSpBwdLdcs();
              bool launched_sp = false;
              DispatchBool(use_sp_ldcs, [&]<bool UseLdcs>() {
                if (M_v <= 256 && M_v <= reg_cap) {
                  BatchNorm2dAddActSinglePassRegCachedBackwardVecKernel<
                      256, T, TWeight, kVec, ActType, 1, 1, UseLdcs>
                      <<<static_cast<unsigned int>(C), 256, 0, cuda_stream>>>(
                          x_ptr, y_ptr, dy_ptr, w_ptr, sm_ptr, si_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C),
                          hw_v_div, hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                          d_add_ptr, training);
                  launched_sp = true;
                  return;
                }
                if (M_v <= 512 && M_v <= reg_cap) {
                  BatchNorm2dAddActSinglePassRegCachedBackwardVecKernel<
                      256, T, TWeight, kVec, ActType, 2, 1, UseLdcs>
                      <<<static_cast<unsigned int>(C), 256, 0, cuda_stream>>>(
                          x_ptr, y_ptr, dy_ptr, w_ptr, sm_ptr, si_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C),
                          hw_v_div, hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                          d_add_ptr, training);
                  launched_sp = true;
                  return;
                }
                if (M_v <= 1024 && M_v <= reg_cap) {
                  BatchNorm2dAddActSinglePassRegCachedBackwardVecKernel<
                      256, T, TWeight, kVec, ActType, 4, 4, UseLdcs>
                      <<<static_cast<unsigned int>(C), 256, 0, cuda_stream>>>(
                          x_ptr, y_ptr, dy_ptr, w_ptr, sm_ptr, si_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C),
                          hw_v_div, hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                          d_add_ptr, training);
                  launched_sp = true;
                  return;
                }
                if (M_v <= 2048 && M_v <= reg_cap) {
                  BatchNorm2dAddActSinglePassRegCachedBackwardVecKernel<
                      512, T, TWeight, kVec, ActType, 4, 2, UseLdcs>
                      <<<static_cast<unsigned int>(C), 512, 0, cuda_stream>>>(
                          x_ptr, y_ptr, dy_ptr, w_ptr, sm_ptr, si_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C),
                          hw_v_div, hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                          d_add_ptr, training);
                  launched_sp = true;
                  return;
                }
                if (M_v <= 4096 && UseBnHybridSmemBwd4096() &&
                    C <= GetDeviceSmCount(device.index()) &&
                    ConfigureBnHybridSmem<
                        &BatchNorm2dAddActSinglePassHybridSmemBackwardVecKernel<
                            1024, T, TWeight, kVec, ActType, 4>>(
                        device.index())) {
                  const size_t smem_bytes =
                      static_cast<size_t>(M_v) * sizeof(AlignedBnVec<T, kVec>);
                  BatchNorm2dAddActSinglePassHybridSmemBackwardVecKernel<
                      1024, T, TWeight, kVec, ActType, 4>
                      <<<static_cast<unsigned int>(C), 1024, smem_bytes,
                         cuda_stream>>>(x_ptr, y_ptr, dy_ptr, w_ptr, sm_ptr,
                                        si_ptr, static_cast<int32_t>(N),
                                        static_cast<int32_t>(C), hw_v_div,
                                        hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                        d_add_ptr, training);
                  launched_sp = true;
                  return;
                }
                if (M_v <= 4096 && M_v <= reg_cap) {
                  BatchNorm2dAddActSinglePassRegCachedBackwardVecKernel<
                      1024, T, TWeight, kVec, ActType, 4, 1, UseLdcs>
                      <<<static_cast<unsigned int>(C), 1024, 0, cuda_stream>>>(
                          x_ptr, y_ptr, dy_ptr, w_ptr, sm_ptr, si_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C),
                          hw_v_div, hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                          d_add_ptr, training);
                  launched_sp = true;
                  return;
                }
                if (M_v > 2048 && UseBnFused512Bwd()) {
                  BatchNorm2dAddActSinglePassFusedBackwardVecKernel<
                      512, T, TWeight, kVec, ActType, UseLdcs>
                      <<<static_cast<unsigned int>(C), 512, 0, cuda_stream>>>(
                          x_ptr, y_ptr, dy_ptr, w_ptr, sm_ptr, si_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C),
                          hw_v_div, hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                          d_add_ptr, training);
                  launched_sp = true;
                  return;
                }
              });
              if (launched_sp) {
                return;
              }
            }
            const bool use_sp_ldcs =
                (std::is_same_v<T, float> ||
                 std::is_same_v<T, __nv_bfloat16>)&&UseBnSpBwdLdcs();
            DispatchBool(use_sp_ldcs, [&]<bool UseLdcs>() {
              BatchNorm2dAddActSinglePassFusedBackwardVecKernel<
                  kReduceBlock, T, TWeight, kVec, ActType, UseLdcs>
                  <<<static_cast<unsigned int>(C), kReduceBlock, 0,
                     cuda_stream>>>(x_ptr, y_ptr, dy_ptr, w_ptr, sm_ptr, si_ptr,
                                    static_cast<int32_t>(N),
                                    static_cast<int32_t>(C), hw_v_div,
                                    hw_v_shift, dw_ptr, db_ptr, dx_ptr,
                                    d_add_ptr, training);
            });
            return;
          }

          // Two-pass: Pass 1 computes stats & writes masked_dy (into grad_add),
          // Pass 2 reuses 1D-linear BatchNorm2dBackwardInputVecKernel<Act=0>
          // reading L2-hot masked_dy with zero extra y_ptr reads.
          std::shared_ptr<Tensor> masked_dy_holder =
              grad_add ? grad_add
                       : std::make_shared<Tensor>(dims, input->Dtype(), device);
          T *mdy_ptr = static_cast<T *>(masked_dy_holder->DataPtr());
          float *mean_dy_ptr = static_cast<float *>(GetBatchNormScratch(
              device, 1, static_cast<size_t>(2 * C) * sizeof(float)));
          float *mean_dy_xhat_ptr = mean_dy_ptr + C;
          int64_t eff_blocks_per_c = blocks_per_c;
          const int64_t wave128_b =
              (UseBnWave128Partial() && (HW_v % 128) == 0)
                  ? ChooseBatchNormWave128SplitBlocks(
                        N, C, GetDeviceSmCount(device.index()))
                  : 0;
          const bool use_wave128 = (wave128_b > 1);
          if (use_wave128) {
            eff_blocks_per_c = wave128_b;
          }
          const bool fuse_fin =
              UseBnFusedFinalize() && (eff_blocks_per_c <= 32);
          float *pbuf = static_cast<float *>(GetBatchNormScratch(
              device, 0,
              static_cast<size_t>(2 * C * eff_blocks_per_c) * sizeof(float)));
          int32_t *done_cnt =
              fuse_fin ? GetBatchNormDoneCounters(device, C, cuda_stream)
                       : nullptr;
          const dim3 grid1(static_cast<unsigned int>(eff_blocks_per_c),
                           static_cast<unsigned int>(C));
          const bool use_addact_partial_ldcs =
              (std::is_same_v<T, float> ||
               std::is_same_v<T, __nv_bfloat16>)&&UseBnAddActPartialLdcs();
          DispatchBool(use_addact_partial_ldcs, [&]<bool UseLdcs>() {
            if (use_wave128) {
              BatchNorm2dAddActBackwardPartialVecKernel<128, T, TWeight, kVec,
                                                        ActType, UseLdcs>
                  <<<grid1, 128, 0, cuda_stream>>>(
                      x_ptr, y_ptr, dy_ptr, sm_ptr, si_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C),
                      hw_v_div, hw_v_shift,
                      static_cast<int32_t>(eff_blocks_per_c), pbuf, mdy_ptr,
                      done_cnt, dw_ptr, db_ptr, mean_dy_ptr, mean_dy_xhat_ptr);
            } else {
              BatchNorm2dAddActBackwardPartialVecKernel<
                  kReduceBlock, T, TWeight, kVec, ActType, UseLdcs>
                  <<<grid1, kReduceBlock, 0, cuda_stream>>>(
                      x_ptr, y_ptr, dy_ptr, sm_ptr, si_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C),
                      hw_v_div, hw_v_shift,
                      static_cast<int32_t>(eff_blocks_per_c), pbuf, mdy_ptr,
                      done_cnt, dw_ptr, db_ptr, mean_dy_ptr, mean_dy_xhat_ptr);
            }
          });
          if (!fuse_fin) {
            if (eff_blocks_per_c <= 32) {
              BatchNorm2dBackwardFinalizeKernel<32, TWeight>
                  <<<static_cast<unsigned int>(C), 32, 0, cuda_stream>>>(
                      pbuf, M, static_cast<int32_t>(C),
                      static_cast<int32_t>(eff_blocks_per_c), dw_ptr, db_ptr,
                      mean_dy_ptr, mean_dy_xhat_ptr);
            } else {
              BatchNorm2dBackwardFinalizeKernel<64, TWeight>
                  <<<static_cast<unsigned int>(C), 64, 0, cuda_stream>>>(
                      pbuf, M, static_cast<int32_t>(C),
                      static_cast<int32_t>(eff_blocks_per_c), dw_ptr, db_ptr,
                      mean_dy_ptr, mean_dy_xhat_ptr);
            }
          }
          if (UseBnPlaneApply() && C <= 65535 && N <= 65535 &&
              (HW_v % 128) == 0) {
            const dim3 plane_grid(static_cast<unsigned int>(C),
                                  static_cast<unsigned int>(N));
            const bool use_bwd_ldcs =
                (std::is_same_v<T, float> ||
                 std::is_same_v<T, __nv_bfloat16>)&&UseBnPlaneLdcs();
            DispatchBool(use_bwd_ldcs, [&]<bool UseLdcs>() {
              if (HW_v == 128) {
                BatchNorm2dBackwardInputPlaneVecKernel<128, T, TWeight, kVec, 0,
                                                       true, UseLdcs>
                    <<<plane_grid, 128, 0, cuda_stream>>>(
                        x_ptr, mdy_ptr, w_ptr,
                        static_cast<const TWeight *>(nullptr), sm_ptr, si_ptr,
                        mean_dy_ptr, mean_dy_xhat_ptr, dx_ptr,
                        static_cast<int32_t>(C), static_cast<int32_t>(HW_v),
                        training);
              } else if (HW_v == 256) {
                BatchNorm2dBackwardInputPlaneVecKernel<256, T, TWeight, kVec, 0,
                                                       true, UseLdcs>
                    <<<plane_grid, 256, 0, cuda_stream>>>(
                        x_ptr, mdy_ptr, w_ptr,
                        static_cast<const TWeight *>(nullptr), sm_ptr, si_ptr,
                        mean_dy_ptr, mean_dy_xhat_ptr, dx_ptr,
                        static_cast<int32_t>(C), static_cast<int32_t>(HW_v),
                        training);
              } else {
                BatchNorm2dBackwardInputPlaneVecKernel<256, T, TWeight, kVec, 0,
                                                       false, UseLdcs>
                    <<<plane_grid, 256, 0, cuda_stream>>>(
                        x_ptr, mdy_ptr, w_ptr,
                        static_cast<const TWeight *>(nullptr), sm_ptr, si_ptr,
                        mean_dy_ptr, mean_dy_xhat_ptr, dx_ptr,
                        static_cast<int32_t>(C), static_cast<int32_t>(HW_v),
                        training);
              }
            });
          } else {
            constexpr unsigned int kApplyBlock = 256;
            const int64_t total_vecs = N * C * HW_v;
            const FastDivMod c_div(C);
            const unsigned int grid_x =
                static_cast<unsigned int>(std::max<int64_t>(
                    1, std::min<int64_t>(CEIL_DIV(total_vecs, kApplyBlock),
                                         65535)));
            const bool use_bwd_ldcs =
                (std::is_same_v<T, float> ||
                 std::is_same_v<T, __nv_bfloat16>)&&UseBnPlaneLdcs();
            DispatchBool(use_bwd_ldcs, [&]<bool UseLdcs>() {
              BatchNorm2dBackwardInputVecKernel<T, TWeight, kVec, 0, UseLdcs>
                  <<<grid_x, kApplyBlock, 0, cuda_stream>>>(
                      x_ptr, mdy_ptr, w_ptr,
                      static_cast<const TWeight *>(nullptr), sm_ptr, si_ptr,
                      mean_dy_ptr, mean_dy_xhat_ptr, dx_ptr, total_vecs,
                      hw_v_div, hw_v_shift, c_div, ExactLog2OrNeg1(C),
                      training);
            });
          }
        });
      },
      "CUDA BatchNorm2dAddActBackward");

  if (used_fused) {
    return {grad_input, grad_add, grad_weight, grad_bias};
  }

  // Scalar / non-training fallback: mask dy by saved output, then call standard
  // BatchNorm2dBackward(act_type=0).
  auto masked_dy = grad_add
                       ? grad_add
                       : std::make_shared<Tensor>(dims, input->Dtype(), device);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *y_ptr = static_cast<const T *>(output->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_out_casted->DataPtr());
        T *mdy_ptr = static_cast<T *>(masked_dy->DataPtr());
        constexpr unsigned int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>(std::max<size_t>(
            1, std::min<size_t>(CEIL_DIV(total, kBlock), 65535)));
        if (act_type == 1) {
          BatchNorm2dAddActMaskScalarKernel<T, 1>
              <<<grid, kBlock, 0, cuda_stream>>>(y_ptr, dy_ptr, mdy_ptr,
                                                 static_cast<int64_t>(total));
        } else {
          BatchNorm2dAddActMaskScalarKernel<T, 2>
              <<<grid, kBlock, 0, cuda_stream>>>(y_ptr, dy_ptr, mdy_ptr,
                                                 static_cast<int64_t>(total));
        }
      },
      "CUDA BatchNorm2dAddActMask");
  auto [dx, dw, db] = BatchNorm2dBackward(
      input, weight, bias, save_mean, save_invstd, masked_dy, training, eps, 0);
  return {dx, need_grad_add ? masked_dy : nullptr, dw, db};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dAddForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForwardWithPreStats)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dAddForwardWithPreStats)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dAddActBackward)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
