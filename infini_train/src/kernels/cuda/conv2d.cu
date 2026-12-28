#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>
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
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {
constexpr int64_t kConvWorkspaceBytes = 384LL << 20;

template <typename T, int VecSize>
struct __align__(sizeof(T) * VecSize) AlignedConvVec {
  T val[VecSize];
};

template <typename T>
constexpr int kConvVecSize = 16 / sizeof(T);

template <typename T>
__device__ __forceinline__ T AddConvElem(T a, T b) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return a + b;
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __hadd(a, b);
  } else {
    return common::cuda::Cast<T>(common::cuda::Cast<float>(a) +
                                 common::cuda::Cast<float>(b));
  }
}

template <typename T, int VecSize>
__device__ __forceinline__ AlignedConvVec<T, VecSize> AddConvVec(
    const AlignedConvVec<T, VecSize> &a, const AlignedConvVec<T, VecSize> &b) {
  AlignedConvVec<T, VecSize> out;
  if constexpr (std::is_same_v<T, __nv_bfloat16> && (VecSize % 2 == 0)) {
    const __nv_bfloat162 *pa = reinterpret_cast<const __nv_bfloat162 *>(a.val);
    const __nv_bfloat162 *pb = reinterpret_cast<const __nv_bfloat162 *>(b.val);
    __nv_bfloat162 *po = reinterpret_cast<__nv_bfloat162 *>(out.val);
#pragma unroll
    for (int i = 0; i < VecSize / 2; ++i) {
      po[i] = __hadd2(pa[i], pb[i]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out.val[i] = AddConvElem(a.val[i], b.val[i]);
    }
  }
  return out;
}

inline bool Is16ByteAligned(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

// Stream-safe per-thread, per-device grow-only workspace cache (3 slots) to
// avoid repeated 100-300MB cudaMallocAsync/cudaFreeAsync churn on every Conv2d.
void *GetConvWorkspace(const Device &device, int slot, size_t bytes) {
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

struct BnWinoAtomicWorkspace {
  float2 *partials = nullptr;  // [C * max_blocks_per_c] lock-free per-block
  int32_t *counter = nullptr;  // [C] zero-initialized, self-resetting
};

BnWinoAtomicWorkspace GetBnWinoAtomicWorkspace(const Device &device, int64_t C,
                                               int64_t max_blocks_per_c,
                                               cudaStream_t stream) {
  struct Slot {
    std::shared_ptr<Tensor> buf;
    int64_t cap_c = 0;
    int64_t cap_partials = 0;
  };
  static thread_local std::vector<Slot> cache;
  const size_t dev_idx = static_cast<size_t>(device.index());
  if (cache.size() <= dev_idx) {
    cache.resize(dev_idx + 1);
  }
  const int64_t aligned_c = ((C + 63) / 64) * 64;
  const int64_t req_partials =
      std::max<int64_t>(aligned_c * std::max<int64_t>(max_blocks_per_c, 1), 1);
  const int64_t aligned_partials = ((req_partials + 255) / 256) * 256;
  auto &slot = cache[dev_idx];
  const int64_t use_c = std::max(slot.cap_c, aligned_c);
  const int64_t use_partials = std::max(slot.cap_partials, aligned_partials);
  const size_t partials_bytes =
      static_cast<size_t>(use_partials) * sizeof(float2);
  const size_t cnt_bytes = static_cast<size_t>(use_c) * sizeof(int32_t);
  const size_t total_bytes = partials_bytes + cnt_bytes;
  if (!slot.buf || slot.cap_c < aligned_c ||
      slot.cap_partials < aligned_partials) {
    slot.buf = std::make_shared<Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(total_bytes)},
        DataType::kUINT8, device);
    slot.cap_c = use_c;
    slot.cap_partials = use_partials;
    CUDA_CHECK(cudaMemsetAsync(slot.buf->DataPtr(), 0, total_bytes, stream));
    core::NotifyWorkspaceReallocated();
  }
  uint8_t *base = static_cast<uint8_t *>(slot.buf->DataPtr());
  BnWinoAtomicWorkspace ws;
  ws.partials = reinterpret_cast<float2 *>(base);
  ws.counter = reinterpret_cast<int32_t *>(base + partials_bytes);
  return ws;
}

__device__ __forceinline__ float ApplyBnReluAffineF32(float v, float scale_c,
                                                      float shift_c) {
  const float y = fmaf(v, scale_c, shift_c);
  return y > 0.0f ? y : 0.0f;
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

inline bool UseDwBwdwLdcs() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_DW_BWDW_LDCS");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseDwFwdLdcs() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_DW_FWD_LDCS");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseWinoLdcs() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_WINO_LDCS");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseWinoDualDyBf16Ldcs() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_WINO_DUAL_DY_BF16_LDCS");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseWinoBf16Smem() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_WINO_BF16_SMEM");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseS2ColCache() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_S2_COL_CACHE");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UsePw1x1XPermCache() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_PW1X1_XPERM_CACHE");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

template <typename T, typename Fn>
inline void DispatchBf16Smem(bool flag, Fn &&fn) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (flag) {
      fn.template operator()<true>();
      return;
    }
  }
  fn.template operator()<false>();
}

// Instantiate L2-streaming (__ldcs) kernels exclusively for FP32, where
// activation/gradient working sets exceed Blackwell's 96 MB L2 cache. For BF16
// working sets fit inside L2, so keeping BF16 paths strictly UseLdcs=false
// preserves V16 SIMD __bfloat1622float2 codegen and L2 hit rates.
template <typename T, typename Fn>
inline void DispatchFloatLdcs(bool flag, Fn &&fn) {
  if constexpr (std::is_same_v<T, float>) {
    if (flag) {
      fn.template operator()<true>();
      return;
    }
  }
  fn.template operator()<false>();
}

template <typename T, typename Fn>
inline void DispatchDeadWinoLdcs(bool fp32_flag, bool bf16_flag, Fn &&fn) {
  if constexpr (std::is_same_v<T, float>) {
    if (fp32_flag) {
      fn.template operator()<true>();
      return;
    }
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (bf16_flag) {
      fn.template operator()<true>();
      return;
    }
  }
  fn.template operator()<false>();
}

template <bool UseLdcs, typename T>
__device__ __forceinline__ T LoadConvElem(const T *ptr) {
  if constexpr (UseLdcs && std::is_same_v<T, float>) {
    return __ldcs(ptr);
  } else {
    return *ptr;
  }
}

template <bool UseLdcs, typename T, int VecSize>
__device__ __forceinline__ AlignedConvVec<T, VecSize> LoadConvVec(
    const T *ptr) {
  if constexpr (UseLdcs && std::is_same_v<T, float> && VecSize == 4) {
    const float4 f = __ldcs(reinterpret_cast<const float4 *>(ptr));
    AlignedConvVec<T, VecSize> out;
    out.val[0] = f.x;
    out.val[1] = f.y;
    out.val[2] = f.z;
    out.val[3] = f.w;
    return out;
  } else {
    return *reinterpret_cast<const AlignedConvVec<T, VecSize> *>(ptr);
  }
}

inline bool UseWinograd4x4Fast() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_WINO_4X4_FAST");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

inline bool UseWinogradFilterTile64() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_WINO_FT_TILE64");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

enum class Conv2dAlgoMode {
  kWinograd = 0,
  kWinograd4 = 1,
  kWinograd2 = 2,
  kIm2Col = 3,
  kNaive = 4,
};

Conv2dAlgoMode GetConv2dAlgoMode() {
  static const Conv2dAlgoMode mode = []() {
    const char *env = std::getenv("INFINITRAIN_CONV2D_ALGO");
    if (env == nullptr || std::strcmp(env, "winograd") == 0) {
      return Conv2dAlgoMode::kWinograd;
    }
    if (std::strcmp(env, "winograd4") == 0) {
      return Conv2dAlgoMode::kWinograd4;
    }
    if (std::strcmp(env, "winograd2") == 0) {
      return Conv2dAlgoMode::kWinograd2;
    }
    if (std::strcmp(env, "im2col") == 0) {
      return Conv2dAlgoMode::kIm2Col;
    }
    if (std::strcmp(env, "naive") == 0) {
      return Conv2dAlgoMode::kNaive;
    }
    return Conv2dAlgoMode::kWinograd;
  }();
  return mode;
}

inline int64_t GetPointwiseBatchedMinHW() {
  static const int64_t min_hw = []() {
    const char *env = std::getenv("INFINITRAIN_1X1_BATCHED_MIN_HW");
    if (env != nullptr) {
      const int64_t v = std::atoll(env);
      if (v > 0) {
        return v;
      }
    }
    return static_cast<int64_t>(64);
  }();
  return min_hw;
}

inline int64_t GetWinogradChunkBytes(bool is_fp32) {
  static const int64_t env_limit = []() {
    const char *env = std::getenv("INFINITRAIN_WINO_CHUNK_MB");
    if (env != nullptr) {
      const int64_t mb = std::atoll(env);
      if (mb >= 8) {
        return mb << 20;
      }
    }
    return static_cast<int64_t>(0);
  }();
  if (env_limit > 0) {
    return env_limit;
  }
  // Keep V + M working set resident inside RTX 5090's 96 MB L2 cache for both
  // FP32 and BF16 instead of spilling 144-384 MB to DRAM at large batches.
  // 36 MB yields exact power-of-2 balanced chunks (32x4/32x8 FP32, 64x2/64x4
  // BF16) with zero tail chunks.
  (void)is_fp32;
  return 36LL << 20;
}

inline int64_t ComputeWinogradChunkN(int64_t N, int64_t bytes_per_img,
                                     bool is_fp32) {
  const int64_t max_n = std::max<int64_t>(
      1, std::min<int64_t>(N, GetWinogradChunkBytes(is_fp32) /
                                  std::max<int64_t>(bytes_per_img, 1)));
  if (max_n >= N) {
    return N;
  }
  // Balance chunk sizes evenly to avoid tiny tail chunks (e.g., 42+42+42+2 ->
  // 32+32+32+32) that pollute cuBLASLt plan caches and under-utilize SMs.
  const int64_t num_chunks = CEIL_DIV(N, max_n);
  return CEIL_DIV(N, num_chunks);
}

inline bool AllowPointwiseBatchedBackwardWeight() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_1X1_DW_BATCHED");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

inline int GetDirect1x1DwTcMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_DW_TC");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 1;
  }();
  return mode;
}

inline int GetDirect1x1DwSplitKMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_DW_SPLITK");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 3;
  }();
  return mode;
}

inline int GetDirectCIn3TcMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_CIN3_TC");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 3;
  }();
  return mode;
}

inline int GetDirect1x1S2TcMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_S2_TC");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 1;
  }();
  return mode;
}

inline int GetDirect3x3S2BwdInTcMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_3X3_S2_BWDIN_TC");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 1;
  }();
  return mode;
}

inline int GetDirect1x1SingleImgTcMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_SINGLE_IMG_TC");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 1;
  }();
  return mode;
}

inline int GetDirect1x1DwTf32Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_DW_TF32");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 2;
  }();
  return mode;
}

inline int GetDirect1x1FwdDxTcMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_FWDDX_TC");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 5;
  }();
  return mode;
}

inline bool UseDirect1x1SingleImgExpand() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_EXPAND_B");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline int GetDirect1x1FwdDxBm32Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_BM32");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 1;
  }();
  return mode;
}

inline int GetWinogradTcFwdDxMask() {
  static const int mask = []() -> int {
    const char *env = std::getenv("INFINITRAIN_WINO_TC_FWDDX");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 111;  // L1 Persistent-A NLoop=4 + L2..L4 BK=64 2-stage
  }();
  return mask;
}

inline int GetWinogradTcDwMask() {
  static const int mask = []() -> int {
    const char *env = std::getenv("INFINITRAIN_WINO_TC_DW");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 79;  // L1 <32,64,64,3> + L2/L3 <64,64,32,3> + L4 <64,128,64,2>
  }();
  return mask;
}

inline int GetWinogradTf32FwdDxMask() {
  static const int mask = []() -> int {
    const char *env = std::getenv("INFINITRAIN_WINO_TF32_FWDDX");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 3;  // L1+L2 (strictly positive stages unde
               // INFINITRAIN_ALLOW_TF32=1)
  }();
  return mask;
}

inline int GetWinogradTf32DwMask() {
  static const int mask = []() -> int {
    const char *env = std::getenv("INFINITRAIN_WINO_TF32_DW");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 11;  // L1+L2+L4 (strictly positive stages unde
                // INFINITRAIN_ALLOW_TF32=1)
  }();
  return mask;
}

inline int GetDirect1x1FwdDxTf32Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_FWDDX_TF32");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 3;
  }();
  return mode;
}

inline int GetDirect1x1FwdDxBn64Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_FWDDX_BN64");
    if (env != nullptr) {
      return static_cast<int>(std::strtol(env, nullptr, 10));
    }
    return 2;
  }();
  return mode;
}

inline bool AllowConvTf32Env() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_ALLOW_TF32");
    return env != nullptr &&
           (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0);
  }();
  return enabled;
}

inline bool UseFusedBnWinoBwd8x8() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_FUSED_BN_WINO_BWD_8X8");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool UseFusedBnWinoBwd16x16() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_FUSED_BN_WINO_BWD_16X16");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline int GetCachedSmCount(int device_idx) {
  static int cached_sm = -1;
  static int cached_dev = -1;
  if (cached_sm > 0 && cached_dev == device_idx) {
    return cached_sm;
  }
  int sm_count = 170;
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_idx);
  cached_sm = sm_count;
  cached_dev = device_idx;
  return sm_count;
}

inline int64_t GetDirect1x1DwTargetCtas(int device_idx, int64_t N) {
  static const int64_t env_val = []() -> int64_t {
    const char *env = std::getenv("INFINITRAIN_DIRECT_1X1_DW_CTAS");
    if (env != nullptr) {
      const long long v = std::strtoll(env, nullptr, 10);
      if (v >= 32) {
        return static_cast<int64_t>(v);
      }
    }
    return 0;
  }();
  if (env_val > 0) {
    return env_val;
  }
  const int sm_count = GetCachedSmCount(device_idx);
  return static_cast<int64_t>(sm_count) * ((N >= 256) ? 3 : 2);
}

inline bool DeviceSupportsAmpereMma(int device_idx) {
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                             device_idx) != cudaSuccess) {
    return false;
  }
  return major >= 8;
}

inline bool UseConvFusedFlatDy() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_CONV_FUSED_FLAT_DY");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

inline bool ShouldUseWinograd4x3(bool /*is_fp32*/, int64_t C_in, int64_t C_out,
                                 int64_t H_in, int64_t W_in, int64_t H_out,
                                 int64_t W_out, int64_t kH, int64_t kW,
                                 int64_t sH, int64_t sW, int64_t pH, int64_t pW,
                                 int64_t dH, int64_t dW, int64_t groups) {
  const auto mode = GetConv2dAlgoMode();
  const bool mode_ok = (mode == Conv2dAlgoMode::kWinograd4) ||
                       (mode == Conv2dAlgoMode::kWinograd);
  return mode_ok && groups == 1 && kH == 3 && kW == 3 && sH == 1 && sW == 1 &&
         pH == 1 && pW == 1 && dH == 1 && dW == 1 && H_in == H_out &&
         W_in == W_out && H_in >= 4 && W_in >= 4 && C_in >= 32 && C_out >= 32;
}

inline bool ShouldUseWinograd3x3(int64_t C_in, int64_t C_out, int64_t H_in,
                                 int64_t W_in, int64_t H_out, int64_t W_out,
                                 int64_t kH, int64_t kW, int64_t sH, int64_t sW,
                                 int64_t pH, int64_t pW, int64_t dH, int64_t dW,
                                 int64_t groups) {
  const auto mode = GetConv2dAlgoMode();
  const bool mode_ok =
      (mode == Conv2dAlgoMode::kWinograd || mode == Conv2dAlgoMode::kWinograd2);
  return mode_ok && groups == 1 && kH == 3 && kW == 3 && sH == 1 && sW == 1 &&
         pH == 1 && pW == 1 && dH == 1 && dW == 1 && H_in == H_out &&
         W_in == W_out && H_in >= 2 && W_in >= 2 && C_in >= 32 && C_out >= 32;
}

inline dim3 Make2DGrid(int64_t cols, int64_t rows, unsigned int block_size) {
  const unsigned int gx = static_cast<unsigned int>(std::min<int64_t>(
      CEIL_DIV(cols, static_cast<int64_t>(block_size)), 65535));
  const unsigned int gy =
      static_cast<unsigned int>(std::min<int64_t>(rows, 65535));
  return dim3(std::max(gx, 1u), std::max(gy, 1u));
}

// Pad Winograd inter-plane stride to avoid 16-way power-of-2 L2/DRAM partition
// camping while preserving 128-byte (64-element) alignment for cuBLAS.
inline int64_t PadWinogradPlaneStride(int64_t raw_elems) {
  const int64_t aligned = ((raw_elems + 63) / 64) * 64;
  return ((aligned & 255) == 0) ? (aligned + 64) : aligned;
}

template <typename T>
__global__ void NaiveConv2dForwardKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ w_ptr,
    const T *__restrict__ b_ptr, T *__restrict__ y_ptr, int64_t N, int64_t C_in,
    int64_t C_out, int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW,
    int64_t dH, int64_t dW, int64_t groups) {
  const int64_t HW_out = H_out * W_out;
  const int64_t total = N * C_out * HW_out;
  const int64_t C_in_g = C_in / groups;
  const int64_t C_out_g = C_out / groups;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t ow = idx % W_out;
    const int64_t oh = (idx / W_out) % H_out;
    const int64_t nc = idx / HW_out;
    const int64_t oc = nc % C_out;
    const int64_t n = nc / C_out;
    const int64_t g = oc / C_out_g;

    float acc = b_ptr ? common::cuda::Cast<float>(b_ptr[oc]) : 0.0f;
    const T *w_oc = w_ptr + oc * C_in_g * kH * kW;
    for (int64_t ci = 0; ci < C_in_g; ++ci) {
      const T *x_nc = x_ptr + (n * C_in + g * C_in_g + ci) * H_in * W_in;
      const T *w_ci = w_oc + ci * kH * kW;
      for (int64_t kh = 0; kh < kH; ++kh) {
        const int64_t ih = oh * sH - pH + kh * dH;
        if (ih < 0 || ih >= H_in) {
          continue;
        }
        for (int64_t kw = 0; kw < kW; ++kw) {
          const int64_t iw = ow * sW - pW + kw * dW;
          if (iw >= 0 && iw < W_in) {
            acc += common::cuda::Cast<float>(x_nc[ih * W_in + iw]) *
                   common::cuda::Cast<float>(w_ci[kh * kW + kw]);
          }
        }
      }
    }
    y_ptr[idx] = common::cuda::Cast<T>(acc);
  }
}

// ============================================================================
// Winograd F(2x2, 3x3) kernels (exact power-of-2 transforms: 0, +-1, +-0.5)
// Cuts FLOPs and DRAM traffic by 2.25x and eliminates all BCHW<->CBHW permutes.
// ============================================================================

template <typename T>
__global__ void WinogradF2x3InputTransformKernel(
    const T *__restrict__ x_ptr, T *__restrict__ v_ptr, int32_t B_c, int32_t C,
    int32_t H, int32_t W, FastDivMod tw_div, FastDivMod tiles_div,
    FastDivMod p_sub_div, int64_t plane_stride) {
  const int32_t tiles_per_img = tiles_div.d;
  const int32_t P = B_c * tiles_per_img;
  const int32_t P_sub = p_sub_div.d;
  const int32_t HW = H * W;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const int64_t c_out_off = static_cast<int64_t>(c) * P_sub;
    for (int32_t p = p0; p < P; p += p_stride) {
      int32_t b, tile_idx, th, tw;
      tiles_div.DivMod(p, b, tile_idx);
      tw_div.DivMod(tile_idx, th, tw);
      int32_t split_idx = 0;
      int32_t p_local = p;
      if (P_sub < P) {
        p_sub_div.DivMod(p, split_idx, p_local);
      }

      const T *x_bc = x_ptr + (static_cast<int64_t>(b) * C + c) * HW;
      const int32_t ih0 = th * 2 - 1;
      const int32_t iw0 = tw * 2 - 1;

      float d[4][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int32_t ih = ih0 + r;
        const bool h_ok = static_cast<uint32_t>(ih) < static_cast<uint32_t>(H);
        const T *x_row = h_ok ? (x_bc + ih * W) : nullptr;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int32_t iw = iw0 + s;
          d[r][s] =
              (h_ok && static_cast<uint32_t>(iw) < static_cast<uint32_t>(W))
                  ? common::cuda::Cast<float>(x_row[iw])
                  : 0.0f;
        }
      }

      // t = B^T * d
      float t[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        t[0][j] = d[0][j] - d[2][j];
        t[1][j] = d[1][j] + d[2][j];
        t[2][j] = d[2][j] - d[1][j];
        t[3][j] = d[1][j] - d[3][j];
      }

      // v = t * B
      T *dst_base = v_ptr +
                    static_cast<int64_t>(split_idx) * (16 * plane_stride) +
                    c_out_off + p_local;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float v0 = t[i][0] - t[i][2];
        const float v1 = t[i][1] + t[i][2];
        const float v2 = t[i][2] - t[i][1];
        const float v3 = t[i][1] - t[i][3];
        dst_base[static_cast<int64_t>(i * 4 + 0) * plane_stride] =
            common::cuda::Cast<T>(v0);
        dst_base[static_cast<int64_t>(i * 4 + 1) * plane_stride] =
            common::cuda::Cast<T>(v1);
        dst_base[static_cast<int64_t>(i * 4 + 2) * plane_stride] =
            common::cuda::Cast<T>(v2);
        dst_base[static_cast<int64_t>(i * 4 + 3) * plane_stride] =
            common::cuda::Cast<T>(v3);
      }
    }
  }
}

template <typename T>
__global__ void WinogradF2x3InputTransform2TileKernel(
    const T *__restrict__ x_ptr, T *__restrict__ v_ptr, int32_t B_c, int32_t C,
    int32_t H, int32_t W, FastDivMod tw2_div, FastDivMod tiles2_div,
    FastDivMod p2_sub_div, int64_t plane_stride) {
  using Vec2 = AlignedConvVec<T, 2>;
  const int32_t tiles2_per_img = tiles2_div.d;
  const int32_t P2 = B_c * tiles2_per_img;
  const int32_t P2_sub = p2_sub_div.d;
  const int32_t P_sub = P2_sub * 2;
  const int32_t HW = H * W;
  const int32_t p2_0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t p2_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const int64_t c_out_off = static_cast<int64_t>(c) * P_sub;
    for (int32_t p2 = p2_0; p2 < P2; p2 += p2_stride) {
      int32_t b, tile2_idx, th, tw2;
      tiles2_div.DivMod(p2, b, tile2_idx);
      tw2_div.DivMod(tile2_idx, th, tw2);
      int32_t split_idx = 0;
      int32_t p2_local = p2;
      if (P2_sub < P2) {
        p2_sub_div.DivMod(p2, split_idx, p2_local);
      }

      const T *x_bc = x_ptr + (static_cast<int64_t>(b) * C + c) * HW;
      const int32_t ih0 = th * 2 - 1;
      const int32_t iw0 = tw2 * 4 - 1;

      float row[4][6];
      if (ih0 >= 0 && ih0 + 3 < H && iw0 >= 0 && iw0 + 5 < W) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const T *xr = x_bc + (ih0 + r) * W + iw0;
#pragma unroll
          for (int s = 0; s < 6; ++s) {
            row[r][s] = common::cuda::Cast<float>(xr[s]);
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int32_t ih = ih0 + r;
          const bool h_ok =
              static_cast<uint32_t>(ih) < static_cast<uint32_t>(H);
          const T *xr = h_ok ? (x_bc + ih * W) : nullptr;
#pragma unroll
          for (int s = 0; s < 6; ++s) {
            const int32_t iw = iw0 + s;
            row[r][s] =
                (h_ok && static_cast<uint32_t>(iw) < static_cast<uint32_t>(W))
                    ? common::cuda::Cast<float>(xr[iw])
                    : 0.0f;
          }
        }
      }

      // In-place column transform: row = B^T * row (saves 24 regs/thread)
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const float d0 = row[0][j];
        const float d1 = row[1][j];
        const float d2 = row[2][j];
        const float d3 = row[3][j];
        row[0][j] = d0 - d2;
        row[1][j] = d1 + d2;
        row[2][j] = d2 - d1;
        row[3][j] = d1 - d3;
      }

      // Row transform for left tile (cols 0..3) and right tile (cols 2..5)
      // Coalesced 2-element vector store (float2 / bfloat162) per plane
      T *dst_base = v_ptr +
                    static_cast<int64_t>(split_idx) * (16 * plane_stride) +
                    c_out_off + static_cast<int64_t>(p2_local) * 2;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float lv0 = row[i][0] - row[i][2];
        const float lv1 = row[i][1] + row[i][2];
        const float lv2 = row[i][2] - row[i][1];
        const float lv3 = row[i][1] - row[i][3];

        const float rv0 = row[i][2] - row[i][4];
        const float rv1 = row[i][3] + row[i][4];
        const float rv2 = row[i][4] - row[i][3];
        const float rv3 = row[i][3] - row[i][5];

        Vec2 o0{{common::cuda::Cast<T>(lv0), common::cuda::Cast<T>(rv0)}};
        Vec2 o1{{common::cuda::Cast<T>(lv1), common::cuda::Cast<T>(rv1)}};
        Vec2 o2{{common::cuda::Cast<T>(lv2), common::cuda::Cast<T>(rv2)}};
        Vec2 o3{{common::cuda::Cast<T>(lv3), common::cuda::Cast<T>(rv3)}};

        *reinterpret_cast<Vec2 *>(dst_base + static_cast<int64_t>(i * 4 + 0) *
                                                 plane_stride) = o0;
        *reinterpret_cast<Vec2 *>(dst_base + static_cast<int64_t>(i * 4 + 1) *
                                                 plane_stride) = o1;
        *reinterpret_cast<Vec2 *>(dst_base + static_cast<int64_t>(i * 4 + 2) *
                                                 plane_stride) = o2;
        *reinterpret_cast<Vec2 *>(dst_base + static_cast<int64_t>(i * 4 + 3) *
                                                 plane_stride) = o3;
      }
    }
  }
}

template <typename T>
inline void LaunchWinogradF2x3InputTransform(
    const T *x_ptr, T *v_ptr, int64_t cur_b, int64_t C, int64_t H, int64_t W,
    int64_t tile_w, int64_t tiles_per_img, int64_t plane_stride,
    cudaStream_t stream, int64_t split_k = 1) {
  constexpr unsigned int kBlock = 256;
  if ((tile_w % 2 == 0) && Is16ByteAligned(v_ptr)) {
    const int64_t P2 = cur_b * (tiles_per_img / 2);
    const int64_t P2_sub = P2 / split_k;
    const FastDivMod tw2_div(tile_w / 2);
    const FastDivMod tiles2_div(tiles_per_img / 2);
    const FastDivMod p2_sub_div(P2_sub);
    WinogradF2x3InputTransform2TileKernel<T>
        <<<Make2DGrid(P2, C, kBlock), kBlock, 0, stream>>>(
            x_ptr, v_ptr, static_cast<int32_t>(cur_b), static_cast<int32_t>(C),
            static_cast<int32_t>(H), static_cast<int32_t>(W), tw2_div,
            tiles2_div, p2_sub_div, plane_stride);
  } else {
    const int64_t P = cur_b * tiles_per_img;
    const int64_t P_sub = P / split_k;
    const FastDivMod tw_div(tile_w);
    const FastDivMod tiles_div(tiles_per_img);
    const FastDivMod p_sub_div(P_sub);
    WinogradF2x3InputTransformKernel<T>
        <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
            x_ptr, v_ptr, static_cast<int32_t>(cur_b), static_cast<int32_t>(C),
            static_cast<int32_t>(H), static_cast<int32_t>(W), tw_div, tiles_div,
            p_sub_div, plane_stride);
  }
}

template <typename T, bool FlipTranspose>
__global__ void WinogradF2x3FilterTransformKernel(const T *__restrict__ w_ptr,
                                                  T *__restrict__ u_ptr,
                                                  int32_t C_out, int32_t C_in,
                                                  int64_t plane_stride) {
  const int64_t total = static_cast<int64_t>(C_out) * C_in;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    // Index by output offset so all 16 plane writes are 100% coalesced in both
    // Forward (U[t, co, ci]) and BackwardInput (U_flip[t, ci, co]).
    int32_t co, ci;
    if constexpr (FlipTranspose) {
      ci = static_cast<int32_t>(idx / C_out);
      co = static_cast<int32_t>(idx - static_cast<int64_t>(ci) * C_out);
    } else {
      co = static_cast<int32_t>(idx / C_in);
      ci = static_cast<int32_t>(idx - static_cast<int64_t>(co) * C_in);
    }
    const T *w_tile = w_ptr + (static_cast<int64_t>(co) * C_in + ci) * 9;

    float g[3][3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const int sr = FlipTranspose ? (2 - r) : r;
        const int ss = FlipTranspose ? (2 - s) : s;
        g[r][s] = common::cuda::Cast<float>(w_tile[sr * 3 + ss]);
      }
    }

    // t = G * g
    float t[4][3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      t[0][j] = g[0][j];
      const float s02 = g[0][j] + g[2][j];
      t[1][j] = 0.5f * (s02 + g[1][j]);
      t[2][j] = 0.5f * (s02 - g[1][j]);
      t[3][j] = g[2][j];
    }

    T *dst_base = u_ptr + idx;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float s02 = t[i][0] + t[i][2];
      dst_base[static_cast<int64_t>(i * 4 + 0) * plane_stride] =
          common::cuda::Cast<T>(t[i][0]);
      dst_base[static_cast<int64_t>(i * 4 + 1) * plane_stride] =
          common::cuda::Cast<T>(0.5f * (s02 + t[i][1]));
      dst_base[static_cast<int64_t>(i * 4 + 2) * plane_stride] =
          common::cuda::Cast<T>(0.5f * (s02 - t[i][1]));
      dst_base[static_cast<int64_t>(i * 4 + 3) * plane_stride] =
          common::cuda::Cast<T>(t[i][2]);
    }
  }
}

template <typename T>
__global__ void WinogradF2x3OutputTransformKernel(
    const T *__restrict__ m_ptr, const T *__restrict__ b_ptr,
    T *__restrict__ y_ptr, int32_t B_c, int32_t C, int32_t H, int32_t W,
    FastDivMod tw_div, FastDivMod tiles_div, int64_t plane_stride) {
  const int32_t tiles_per_img = tiles_div.d;
  const int32_t P = B_c * tiles_per_img;
  const int32_t HW = H * W;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const float bias_val = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const int64_t c_in_off = static_cast<int64_t>(c) * P;
    for (int32_t p = p0; p < P; p += p_stride) {
      int32_t b, tile_idx, th, tw;
      tiles_div.DivMod(p, b, tile_idx);
      tw_div.DivMod(tile_idx, th, tw);

      const T *src_base = m_ptr + c_in_off + p;
      float m[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          m[i][j] = common::cuda::Cast<float>(
              src_base[static_cast<int64_t>(i * 4 + j) * plane_stride]);
        }
      }

      // t = A^T * m (2x4)
      float t0[4], t1[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        t0[j] = m[0][j] + m[1][j] + m[2][j];
        t1[j] = m[1][j] - m[2][j] - m[3][j];
      }

      // y = t * A + bias (2x2)
      const float y00 = t0[0] + t0[1] + t0[2] + bias_val;
      const float y01 = t0[1] - t0[2] - t0[3] + bias_val;
      const float y10 = t1[0] + t1[1] + t1[2] + bias_val;
      const float y11 = t1[1] - t1[2] - t1[3] + bias_val;

      T *y_bc = y_ptr + (static_cast<int64_t>(b) * C + c) * HW;
      const int32_t oh0 = th * 2;
      const int32_t ow0 = tw * 2;
      if (oh0 + 1 < H && ow0 + 1 < W) {
        using Vec2 = AlignedConvVec<T, 2>;
        T *row0 = y_bc + oh0 * W + ow0;
        T *row1 = y_bc + (oh0 + 1) * W + ow0;
        if (((reinterpret_cast<uintptr_t>(row0) |
              reinterpret_cast<uintptr_t>(row1)) &
             (sizeof(Vec2) - 1)) == 0ULL) {
          *reinterpret_cast<Vec2 *>(row0) =
              Vec2{{common::cuda::Cast<T>(y00), common::cuda::Cast<T>(y01)}};
          *reinterpret_cast<Vec2 *>(row1) =
              Vec2{{common::cuda::Cast<T>(y10), common::cuda::Cast<T>(y11)}};
        } else {
          row0[0] = common::cuda::Cast<T>(y00);
          row0[1] = common::cuda::Cast<T>(y01);
          row1[0] = common::cuda::Cast<T>(y10);
          row1[1] = common::cuda::Cast<T>(y11);
        }
      } else {
        if (oh0 < H) {
          T *row0 = y_bc + oh0 * W;
          if (ow0 < W) {
            row0[ow0] = common::cuda::Cast<T>(y00);
          }
          if (ow0 + 1 < W) {
            row0[ow0 + 1] = common::cuda::Cast<T>(y01);
          }
        }
        if (oh0 + 1 < H) {
          T *row1 = y_bc + (oh0 + 1) * W;
          if (ow0 < W) {
            row1[ow0] = common::cuda::Cast<T>(y10);
          }
          if (ow0 + 1 < W) {
            row1[ow0 + 1] = common::cuda::Cast<T>(y11);
          }
        }
      }
    }
  }
}

template <typename T>
__global__ void WinogradF2x3GradOutputTransformKernel(
    const T *__restrict__ dy_ptr, T *__restrict__ d_ptr, int32_t B_c,
    int32_t C_out, int32_t H, int32_t W, FastDivMod tw_div,
    FastDivMod tiles_div, FastDivMod p_sub_div, int64_t plane_stride) {
  const int32_t tiles_per_img = tiles_div.d;
  const int32_t P = B_c * tiles_per_img;
  const int32_t P_sub = p_sub_div.d;
  const int32_t HW = H * W;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C_out;
       c += static_cast<int32_t>(gridDim.y)) {
    const int64_t c_out_off = static_cast<int64_t>(c) * P_sub;
    for (int32_t p = p0; p < P; p += p_stride) {
      int32_t b, tile_idx, th, tw;
      tiles_div.DivMod(p, b, tile_idx);
      tw_div.DivMod(tile_idx, th, tw);
      int32_t split_idx = 0;
      int32_t p_local = p;
      if (P_sub < P) {
        p_sub_div.DivMod(p, split_idx, p_local);
      }

      const T *dy_bc = dy_ptr + (static_cast<int64_t>(b) * C_out + c) * HW;
      const int32_t oh0 = th * 2;
      const int32_t ow0 = tw * 2;
      const float g00 = (oh0 < H && ow0 < W)
                            ? common::cuda::Cast<float>(dy_bc[oh0 * W + ow0])
                            : 0.0f;
      const float g01 =
          (oh0 < H && ow0 + 1 < W)
              ? common::cuda::Cast<float>(dy_bc[oh0 * W + ow0 + 1])
              : 0.0f;
      const float g10 =
          (oh0 + 1 < H && ow0 < W)
              ? common::cuda::Cast<float>(dy_bc[(oh0 + 1) * W + ow0])
              : 0.0f;
      const float g11 =
          (oh0 + 1 < H && ow0 + 1 < W)
              ? common::cuda::Cast<float>(dy_bc[(oh0 + 1) * W + ow0 + 1])
              : 0.0f;

      // t = A * g (4x2)
      float t[4][2];
      t[0][0] = g00;
      t[0][1] = g01;
      t[1][0] = g00 + g10;
      t[1][1] = g01 + g11;
      t[2][0] = g00 - g10;
      t[2][1] = g01 - g11;
      t[3][0] = -g10;
      t[3][1] = -g11;

      // D = t * A^T (4x4)
      T *dst_base = d_ptr +
                    static_cast<int64_t>(split_idx) * (16 * plane_stride) +
                    c_out_off + p_local;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst_base[static_cast<int64_t>(i * 4 + 0) * plane_stride] =
            common::cuda::Cast<T>(t[i][0]);
        dst_base[static_cast<int64_t>(i * 4 + 1) * plane_stride] =
            common::cuda::Cast<T>(t[i][0] + t[i][1]);
        dst_base[static_cast<int64_t>(i * 4 + 2) * plane_stride] =
            common::cuda::Cast<T>(t[i][0] - t[i][1]);
        dst_base[static_cast<int64_t>(i * 4 + 3) * plane_stride] =
            common::cuda::Cast<T>(-t[i][1]);
      }
    }
  }
}

template <typename T>
__global__ void WinogradF2x3OutputTransform2TileKernel(
    const T *__restrict__ m_ptr, const T *__restrict__ b_ptr,
    T *__restrict__ y_ptr, int32_t B_c, int32_t C, int32_t H, int32_t W,
    FastDivMod tw2_div, FastDivMod tiles2_div, int64_t plane_stride) {
  using Vec2 = AlignedConvVec<T, 2>;
  using Vec4 = AlignedConvVec<T, 4>;
  const int32_t tiles2_per_img = tiles2_div.d;
  const int32_t P2 = B_c * tiles2_per_img;
  const int32_t P = P2 * 2;
  const int32_t HW = H * W;
  const int32_t p2_0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t p2_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const float bias_val = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const int64_t c_in_off = static_cast<int64_t>(c) * P;
    for (int32_t p2 = p2_0; p2 < P2; p2 += p2_stride) {
      int32_t b, tile2_idx, th, tw2;
      tiles2_div.DivMod(p2, b, tile2_idx);
      tw2_div.DivMod(tile2_idx, th, tw2);

      // Stream column-by-column to eliminate ml[4][4] + mr[4][4] (saves 32
      // regs)
      const T *src_base = m_ptr + c_in_off + static_cast<int64_t>(p2) * 2;
      float tl0[4], tl1[4], tr0[4], tr1[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const Vec2 v0 = *reinterpret_cast<const Vec2 *>(
            src_base + static_cast<int64_t>(0 * 4 + j) * plane_stride);
        const Vec2 v1 = *reinterpret_cast<const Vec2 *>(
            src_base + static_cast<int64_t>(1 * 4 + j) * plane_stride);
        const Vec2 v2 = *reinterpret_cast<const Vec2 *>(
            src_base + static_cast<int64_t>(2 * 4 + j) * plane_stride);
        const Vec2 v3 = *reinterpret_cast<const Vec2 *>(
            src_base + static_cast<int64_t>(3 * 4 + j) * plane_stride);
        const float ml0 = common::cuda::Cast<float>(v0.val[0]);
        const float ml1 = common::cuda::Cast<float>(v1.val[0]);
        const float ml2 = common::cuda::Cast<float>(v2.val[0]);
        const float ml3 = common::cuda::Cast<float>(v3.val[0]);
        const float mr0 = common::cuda::Cast<float>(v0.val[1]);
        const float mr1 = common::cuda::Cast<float>(v1.val[1]);
        const float mr2 = common::cuda::Cast<float>(v2.val[1]);
        const float mr3 = common::cuda::Cast<float>(v3.val[1]);
        tl0[j] = ml0 + ml1 + ml2;
        tl1[j] = ml1 - ml2 - ml3;
        tr0[j] = mr0 + mr1 + mr2;
        tr1[j] = mr1 - mr2 - mr3;
      }

      const T y00 = common::cuda::Cast<T>(tl0[0] + tl0[1] + tl0[2] + bias_val);
      const T y01 = common::cuda::Cast<T>(tl0[1] - tl0[2] - tl0[3] + bias_val);
      const T y02 = common::cuda::Cast<T>(tr0[0] + tr0[1] + tr0[2] + bias_val);
      const T y03 = common::cuda::Cast<T>(tr0[1] - tr0[2] - tr0[3] + bias_val);

      const T y10 = common::cuda::Cast<T>(tl1[0] + tl1[1] + tl1[2] + bias_val);
      const T y11 = common::cuda::Cast<T>(tl1[1] - tl1[2] - tl1[3] + bias_val);
      const T y12 = common::cuda::Cast<T>(tr1[0] + tr1[1] + tr1[2] + bias_val);
      const T y13 = common::cuda::Cast<T>(tr1[1] - tr1[2] - tr1[3] + bias_val);

      T *y_bc = y_ptr + (static_cast<int64_t>(b) * C + c) * HW;
      const int32_t oh0 = th * 2;
      const int32_t ow0 = tw2 * 4;
      if (oh0 + 1 < H && ow0 + 3 < W) {
        T *row0 = y_bc + oh0 * W + ow0;
        T *row1 = y_bc + (oh0 + 1) * W + ow0;
        if (((reinterpret_cast<uintptr_t>(row0) |
              reinterpret_cast<uintptr_t>(row1)) &
             (sizeof(Vec4) - 1)) == 0ULL) {
          *reinterpret_cast<Vec4 *>(row0) = Vec4{{y00, y01, y02, y03}};
          *reinterpret_cast<Vec4 *>(row1) = Vec4{{y10, y11, y12, y13}};
        } else {
          row0[0] = y00;
          row0[1] = y01;
          row0[2] = y02;
          row0[3] = y03;
          row1[0] = y10;
          row1[1] = y11;
          row1[2] = y12;
          row1[3] = y13;
        }
      } else {
        if (oh0 < H) {
          T *row0 = y_bc + oh0 * W;
          if (ow0 + 0 < W) row0[ow0 + 0] = y00;
          if (ow0 + 1 < W) row0[ow0 + 1] = y01;
          if (ow0 + 2 < W) row0[ow0 + 2] = y02;
          if (ow0 + 3 < W) row0[ow0 + 3] = y03;
        }
        if (oh0 + 1 < H) {
          T *row1 = y_bc + (oh0 + 1) * W;
          if (ow0 + 0 < W) row1[ow0 + 0] = y10;
          if (ow0 + 1 < W) row1[ow0 + 1] = y11;
          if (ow0 + 2 < W) row1[ow0 + 2] = y12;
          if (ow0 + 3 < W) row1[ow0 + 3] = y13;
        }
      }
    }
  }
}

template <typename T>
inline void LaunchWinogradF2x3OutputTransform(
    const T *m_ptr, const T *b_ptr, T *y_ptr, int64_t cur_b, int64_t C,
    int64_t H, int64_t W, int64_t tile_w, int64_t tiles_per_img,
    int64_t plane_stride, cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  if ((tile_w % 2 == 0) && Is16ByteAligned(m_ptr)) {
    const int64_t P2 = cur_b * (tiles_per_img / 2);
    const FastDivMod tw2_div(tile_w / 2);
    const FastDivMod tiles2_div(tiles_per_img / 2);
    WinogradF2x3OutputTransform2TileKernel<T>
        <<<Make2DGrid(P2, C, kBlock), kBlock, 0, stream>>>(
            m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
            static_cast<int32_t>(C), static_cast<int32_t>(H),
            static_cast<int32_t>(W), tw2_div, tiles2_div, plane_stride);
  } else {
    const int64_t P = cur_b * tiles_per_img;
    const FastDivMod tw_div(tile_w);
    const FastDivMod tiles_div(tiles_per_img);
    WinogradF2x3OutputTransformKernel<T>
        <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
            m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
            static_cast<int32_t>(C), static_cast<int32_t>(H),
            static_cast<int32_t>(W), tw_div, tiles_div, plane_stride);
  }
}

template <typename T>
__global__ void WinogradF2x3GradOutputTransform2TileKernel(
    const T *__restrict__ dy_ptr, T *__restrict__ d_ptr, int32_t B_c,
    int32_t C_out, int32_t H, int32_t W, FastDivMod tw2_div,
    FastDivMod tiles2_div, FastDivMod p2_sub_div, int64_t plane_stride) {
  using Vec2 = AlignedConvVec<T, 2>;
  const int32_t tiles2_per_img = tiles2_div.d;
  const int32_t P2 = B_c * tiles2_per_img;
  const int32_t P2_sub = p2_sub_div.d;
  const int32_t P_sub = P2_sub * 2;
  const int32_t HW = H * W;
  const int32_t p2_0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t p2_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C_out;
       c += static_cast<int32_t>(gridDim.y)) {
    const int64_t c_out_off = static_cast<int64_t>(c) * P_sub;
    for (int32_t p2 = p2_0; p2 < P2; p2 += p2_stride) {
      int32_t b, tile2_idx, th, tw2;
      tiles2_div.DivMod(p2, b, tile2_idx);
      tw2_div.DivMod(tile2_idx, th, tw2);
      int32_t split_idx = 0;
      int32_t p2_local = p2;
      if (P2_sub < P2) {
        p2_sub_div.DivMod(p2, split_idx, p2_local);
      }

      const T *dy_bc = dy_ptr + (static_cast<int64_t>(b) * C_out + c) * HW;
      const int32_t oh0 = th * 2;
      const int32_t ow0 = tw2 * 4;
      float r0[4], r1[4];
      if (oh0 + 1 < H && ow0 + 3 < W) {
        const T *p0 = dy_bc + oh0 * W + ow0;
        const T *p1 = dy_bc + (oh0 + 1) * W + ow0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          r0[s] = common::cuda::Cast<float>(p0[s]);
          r1[s] = common::cuda::Cast<float>(p1[s]);
        }
      } else {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int32_t ow = ow0 + s;
          r0[s] = (oh0 < H && ow < W)
                      ? common::cuda::Cast<float>(dy_bc[oh0 * W + ow])
                      : 0.0f;
          r1[s] = (oh0 + 1 < H && ow < W)
                      ? common::cuda::Cast<float>(dy_bc[(oh0 + 1) * W + ow])
                      : 0.0f;
        }
      }

      // Column transform t = A * g for all 4 columns simultaneously
      float t[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        t[0][s] = r0[s];
        t[1][s] = r0[s] + r1[s];
        t[2][s] = r0[s] - r1[s];
        t[3][s] = -r1[s];
      }

      T *dst_base = d_ptr +
                    static_cast<int64_t>(split_idx) * (16 * plane_stride) +
                    c_out_off + static_cast<int64_t>(p2_local) * 2;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        Vec2 o0{
            {common::cuda::Cast<T>(t[i][0]), common::cuda::Cast<T>(t[i][2])}};
        Vec2 o1{{common::cuda::Cast<T>(t[i][0] + t[i][1]),
                 common::cuda::Cast<T>(t[i][2] + t[i][3])}};
        Vec2 o2{{common::cuda::Cast<T>(t[i][0] - t[i][1]),
                 common::cuda::Cast<T>(t[i][2] - t[i][3])}};
        Vec2 o3{
            {common::cuda::Cast<T>(-t[i][1]), common::cuda::Cast<T>(-t[i][3])}};
        *reinterpret_cast<Vec2 *>(dst_base + static_cast<int64_t>(i * 4 + 0) *
                                                 plane_stride) = o0;
        *reinterpret_cast<Vec2 *>(dst_base + static_cast<int64_t>(i * 4 + 1) *
                                                 plane_stride) = o1;
        *reinterpret_cast<Vec2 *>(dst_base + static_cast<int64_t>(i * 4 + 2) *
                                                 plane_stride) = o2;
        *reinterpret_cast<Vec2 *>(dst_base + static_cast<int64_t>(i * 4 + 3) *
                                                 plane_stride) = o3;
      }
    }
  }
}

template <typename T>
inline void LaunchWinogradF2x3GradOutputTransform(
    const T *dy_ptr, T *d_ptr, int64_t cur_b, int64_t C_out, int64_t H,
    int64_t W, int64_t tile_w, int64_t tiles_per_img, int64_t plane_stride,
    cudaStream_t stream, int64_t split_k = 1) {
  constexpr unsigned int kBlock = 256;
  if ((tile_w % 2 == 0) && Is16ByteAligned(d_ptr)) {
    const int64_t P2 = cur_b * (tiles_per_img / 2);
    const int64_t P2_sub = P2 / split_k;
    const FastDivMod tw2_div(tile_w / 2);
    const FastDivMod tiles2_div(tiles_per_img / 2);
    const FastDivMod p2_sub_div(P2_sub);
    WinogradF2x3GradOutputTransform2TileKernel<T>
        <<<Make2DGrid(P2, C_out, kBlock), kBlock, 0, stream>>>(
            dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
            static_cast<int32_t>(C_out), static_cast<int32_t>(H),
            static_cast<int32_t>(W), tw2_div, tiles2_div, p2_sub_div,
            plane_stride);
  } else {
    const int64_t P = cur_b * tiles_per_img;
    const int64_t P_sub = P / split_k;
    const FastDivMod tw_div(tile_w);
    const FastDivMod tiles_div(tiles_per_img);
    const FastDivMod p_sub_div(P_sub);
    WinogradF2x3GradOutputTransformKernel<T>
        <<<Make2DGrid(P, C_out, kBlock), kBlock, 0, stream>>>(
            dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
            static_cast<int32_t>(C_out), static_cast<int32_t>(H),
            static_cast<int32_t>(W), tw_div, tiles_div, p_sub_div,
            plane_stride);
  }
}

template <typename TOut>
__global__ void WinogradF2x3GradWeightTransformKernel(
    const float *__restrict__ m_dw_ptr, TOut *__restrict__ dw_ptr,
    int32_t C_out, int32_t C_in, int64_t plane_stride, int32_t split_k) {
  const int64_t total = static_cast<int64_t>(C_out) * C_in;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t split_stride = 16 * plane_stride;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const float *src_base = m_dw_ptr + idx;
    float m[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t plane_off =
            static_cast<int64_t>(i * 4 + j) * plane_stride;
        float acc = src_base[plane_off];
        for (int32_t s = 1; s < split_k; ++s) {
          acc += src_base[static_cast<int64_t>(s) * split_stride + plane_off];
        }
        m[i][j] = acc;
      }
    }

    // t = G^T * m (3x4)
    float t[3][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float s12 = 0.5f * (m[1][j] + m[2][j]);
      t[0][j] = m[0][j] + s12;
      t[1][j] = 0.5f * (m[1][j] - m[2][j]);
      t[2][j] = s12 + m[3][j];
    }

    // dw = t * G (3x3)
    TOut *dw_tile = dw_ptr + idx * 9;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const float s12 = 0.5f * (t[i][1] + t[i][2]);
      dw_tile[i * 3 + 0] = common::cuda::Cast<TOut>(t[i][0] + s12);
      dw_tile[i * 3 + 1] = common::cuda::Cast<TOut>(0.5f * (t[i][1] - t[i][2]));
      dw_tile[i * 3 + 2] = common::cuda::Cast<TOut>(s12 + t[i][3]);
    }
  }
}

// ============================================================================
// Winograd F(4x4, 3x3) kernels (Cook-Toom points 0, +-3/4, +-3/2, inf)
// Cuts FLOPs and DRAM traffic by 4.0x vs Im2Col (1.78x vs F(2x2, 3x3)) with
// <1e-6 FP32 error on C=512 and native 128-bit float4 row loads/stores.
// ============================================================================

template <typename T>
__global__ void WinogradF4x3InputTransformKernel(
    const T *__restrict__ x_ptr, T *__restrict__ v_ptr, int32_t B_c, int32_t C,
    int32_t H, int32_t W, FastDivMod tw_div, FastDivMod tiles_div,
    FastDivMod p_sub_div, int64_t plane_stride) {
  const int32_t tiles_per_img = tiles_div.d;
  const int32_t P = B_c * tiles_per_img;
  const int32_t P_sub = p_sub_div.d;
  const int32_t HW = H * W;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const int64_t c_out_off = static_cast<int64_t>(c) * P_sub;
    for (int32_t p = p0; p < P; p += p_stride) {
      int32_t b, tile_idx, th, tw;
      tiles_div.DivMod(p, b, tile_idx);
      tw_div.DivMod(tile_idx, th, tw);
      int32_t split_idx = 0;
      int32_t p_local = p;
      if (P_sub < P) {
        p_sub_div.DivMod(p, split_idx, p_local);
      }

      const T *x_bc = x_ptr + (static_cast<int64_t>(b) * C + c) * HW;
      const int32_t ih0 = th * 4 - 1;
      const int32_t iw0 = tw * 4 - 1;

      float d[6][6];
      if (ih0 >= 0 && ih0 + 5 < H && iw0 >= 0 && iw0 + 5 < W) {
#pragma unroll
        for (int r = 0; r < 6; ++r) {
          const T *x_row = x_bc + (ih0 + r) * W + iw0;
#pragma unroll
          for (int s = 0; s < 6; ++s) {
            d[r][s] = common::cuda::Cast<float>(x_row[s]);
          }
        }
      } else {
#pragma unroll
        for (int r = 0; r < 6; ++r) {
          const int32_t ih = ih0 + r;
          const bool h_ok =
              static_cast<uint32_t>(ih) < static_cast<uint32_t>(H);
          const T *x_row = h_ok ? (x_bc + ih * W) : nullptr;
#pragma unroll
          for (int s = 0; s < 6; ++s) {
            const int32_t iw = iw0 + s;
            d[r][s] =
                (h_ok && static_cast<uint32_t>(iw) < static_cast<uint32_t>(W))
                    ? common::cuda::Cast<float>(x_row[iw])
                    : 0.0f;
          }
        }
      }

      // In-place column transform: d = B^T * d (saves 36 regs/thread, 0 spill)
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const float d0 = d[0][j];
        const float d1 = d[1][j];
        const float d2 = d[2][j];
        const float d3 = d[3][j];
        const float d4 = d[4][j];
        const float d5 = d[5][j];
        const float e1 = fmaf(-2.25f, d2, d4);
        const float o1 = fmaf(0.75f, d3, -1.6875f * d1);
        const float e2 = fmaf(-0.5625f, d2, d4);
        const float o2 = fmaf(1.5f, d3, -0.84375f * d1);
        d[0][j] = fmaf(1.265625f, d0, fmaf(-2.8125f, d2, d4));
        d[1][j] = e1 + o1;
        d[2][j] = e1 - o1;
        d[3][j] = e2 + o2;
        d[4][j] = e2 - o2;
        d[5][j] = fmaf(1.265625f, d1, fmaf(-2.8125f, d3, d5));
      }

      // Row transform: v = d * B (6x6), coalesced stores across p_local
      T *dst_base = v_ptr +
                    static_cast<int64_t>(split_idx) * (36 * plane_stride) +
                    c_out_off + p_local;
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const float r0 = d[i][0];
        const float r1 = d[i][1];
        const float r2 = d[i][2];
        const float r3 = d[i][3];
        const float r4 = d[i][4];
        const float r5 = d[i][5];
        const float e1 = fmaf(-2.25f, r2, r4);
        const float o1 = fmaf(0.75f, r3, -1.6875f * r1);
        const float e2 = fmaf(-0.5625f, r2, r4);
        const float o2 = fmaf(1.5f, r3, -0.84375f * r1);
        dst_base[static_cast<int64_t>(i * 6 + 0) * plane_stride] =
            common::cuda::Cast<T>(fmaf(1.265625f, r0, fmaf(-2.8125f, r2, r4)));
        dst_base[static_cast<int64_t>(i * 6 + 1) * plane_stride] =
            common::cuda::Cast<T>(e1 + o1);
        dst_base[static_cast<int64_t>(i * 6 + 2) * plane_stride] =
            common::cuda::Cast<T>(e1 - o1);
        dst_base[static_cast<int64_t>(i * 6 + 3) * plane_stride] =
            common::cuda::Cast<T>(e2 + o2);
        dst_base[static_cast<int64_t>(i * 6 + 4) * plane_stride] =
            common::cuda::Cast<T>(e2 - o2);
        dst_base[static_cast<int64_t>(i * 6 + 5) * plane_stride] =
            common::cuda::Cast<T>(fmaf(1.265625f, r1, fmaf(-2.8125f, r3, r5)));
      }
    }
  }
}

inline bool UseWinogradSharedIn() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_WINOGRAD_SHARED_IN");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

inline bool UseWinogradCacheV() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_WINOGRAD_CACHE_V");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

inline int64_t GetWinogradCacheMaxBytes() {
  static const int64_t bytes = []() -> int64_t {
    const char *env = std::getenv("INFINITRAIN_WINOGRAD_CACHE_MAX_MB");
    if (env != nullptr) {
      const long long mb = std::strtoll(env, nullptr, 10);
      if (mb >= 0 && mb <= 512) {
        return static_cast<int64_t>(mb) << 20;
      }
    }
    return 96LL << 20;
  }();
  return bytes;
}

inline bool UseWinogradCacheChunked() {
  static const bool enabled = []() -> bool {
    const char *env = std::getenv("INFINITRAIN_WINOGRAD_CACHE_CHUNKED");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

inline int64_t GetWinogradCacheSplitKMax() {
  static const int64_t max_sk = []() -> int64_t {
    const char *env = std::getenv("INFINITRAIN_WINOGRAD_CACHE_SPLIT_K");
    if (env != nullptr) {
      const long long v = std::strtoll(env, nullptr, 10);
      if (v >= 1 && v <= 16) {
        return static_cast<int64_t>(v);
      }
    }
    return 4;
  }();
  return max_sk;
}

struct WinogradCachePlan {
  int64_t chunk_n = 1;
  int64_t num_chunks = 1;
  int64_t split_k = 1;
  int64_t v_plane_max = 0;
  int64_t m_plane_max = 0;
  int64_t total_v_bytes = 0;
  int64_t chunk_vm_bytes = 0;
};

inline WinogradCachePlan ComputeWinogradCachePlan(int64_t N, int64_t C_in,
                                                  int64_t C_out,
                                                  int64_t tiles_per_img,
                                                  int64_t elem_size,
                                                  bool is_fp32) {
  WinogradCachePlan plan;
  const int64_t bytes_per_img = 36 * (C_in + C_out) * tiles_per_img * elem_size;
  if (!UseWinogradCacheChunked()) {
    plan.chunk_n = N;
    plan.num_chunks = 1;
    plan.split_k = 1;
    const int64_t P = N * tiles_per_img;
    plan.v_plane_max = PadWinogradPlaneStride(C_in * P);
    plan.m_plane_max = PadWinogradPlaneStride(C_out * P);
    plan.total_v_bytes = 36 * plan.v_plane_max * elem_size;
    plan.chunk_vm_bytes =
        36 * (plan.v_plane_max + plan.m_plane_max) * elem_size;
    return plan;
  }

  int64_t chunk_n = (N * bytes_per_img <= (60LL << 20))
                        ? N
                        : ComputeWinogradChunkN(N, bytes_per_img, is_fp32);
  const int64_t m_dw_plane = PadWinogradPlaneStride(C_out * C_in);
  int64_t split_k = 1;
  const int64_t split_k_cap = GetWinogradCacheSplitKMax();
  const int64_t est_ctas = 36 * CEIL_DIV(C_in, 64) * CEIL_DIV(C_out, 64);
  if (split_k_cap > 1 && est_ctas < 256 &&
      std::min(chunk_n, N) * tiles_per_img >= 1024 && (N % chunk_n) == 0) {
    int64_t desired = std::min<int64_t>(
        split_k_cap, (est_ctas <= 36) ? 8 : (est_ctas <= 72 ? 4 : 2));
    while (desired > 1 &&
           ((chunk_n * tiles_per_img) / desired < 256 ||
            (chunk_n % desired) != 0 ||
            desired * 36 * m_dw_plane * static_cast<int64_t>(sizeof(float)) >
                (32LL << 20))) {
      desired /= 2;
    }
    split_k = desired;
  }

  plan.chunk_n = chunk_n;
  plan.num_chunks = CEIL_DIV(N, chunk_n);
  plan.split_k = split_k;
  const int64_t sub_b_max = chunk_n / split_k;
  const int64_t P_sub_max = sub_b_max * tiles_per_img;
  plan.v_plane_max = PadWinogradPlaneStride(C_in * P_sub_max);
  plan.m_plane_max = PadWinogradPlaneStride(C_out * P_sub_max);
  plan.total_v_bytes =
      plan.num_chunks * plan.split_k * 36 * plan.v_plane_max * elem_size;
  plan.chunk_vm_bytes =
      plan.split_k * 36 * (plan.v_plane_max + plan.m_plane_max) * elem_size;
  return plan;
}

inline int64_t GetWinogradCacheMinC() {
  static const int64_t min_c = []() -> int64_t {
    const char *env = std::getenv("INFINITRAIN_WINOGRAD_CACHE_MIN_C");
    if (env != nullptr) {
      const long long v = std::strtoll(env, nullptr, 10);
      if (v >= 0 && v <= 1024) {
        return static_cast<int64_t>(v);
      }
    }
    return 0;
  }();
  return min_c;
}

template <int SIDE, typename T, bool UseLdcs = false, bool Bf16Smem = false,
          bool FusedBnRelu = false>
__global__ __launch_bounds__(256) void WinogradF4x3InputTransformSharedKernel(
    const T *__restrict__ x_ptr, T *__restrict__ v_ptr, int32_t B_c, int32_t C,
    FastDivMod p_sub_div, int32_t p_sub_shift, int64_t plane_stride,
    const float *__restrict__ bn_mean = nullptr,
    const float *__restrict__ bn_invstd = nullptr,
    const float *__restrict__ bn_gamma = nullptr,
    const float *__restrict__ bn_beta = nullptr) {
  static_assert(SIDE == 32 || SIDE == 16 || SIDE == 8,
                "Supported SIDE values are 32, 16, 8");
  constexpr bool kBf16Smem = Bf16Smem && std::is_same_v<T, __nv_bfloat16>;
  constexpr int kPadH = SIDE + 2;
  // Odd padded width in 32-bit banks eliminates bank conflicts:
  // float: SIDE+3 (35/19/11 banks); bf16: SIDE+6 (38/22/14 elems = 19/11/7
  // prime 32-bit banks, 2.8x smaller SMEM -> 100% 6-block/SM occupancy!).
  constexpr int kPadW = kBf16Smem ? (SIDE + 6) : (SIDE + 3);
  constexpr int kTileW = SIDE / 4;
  constexpr int kTilesPerImg = kTileW * kTileW;
  constexpr int kImgsPerBlk = 256 / kTilesPerImg;
  constexpr int kHW = SIDE * SIDE;
  constexpr int kTileShift = (SIDE == 32) ? 6 : (SIDE == 16 ? 4 : 2);
  constexpr int kTwShift = (SIDE == 32) ? 3 : (SIDE == 16 ? 2 : 1);
  using SmemT = std::conditional_t<kBf16Smem, uint16_t, float>;
  __shared__ __align__(16) SmemT smem[kImgsPerBlk][kPadH][kPadW];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kImgsPerBlk;
  if (c >= C || b_base >= B_c) {
    return;
  }

  float scale_c = 1.0f;
  float shift_c = 0.0f;
  if constexpr (FusedBnRelu) {
    const float mean_c = bn_mean[c];
    const float invstd_c = bn_invstd[c];
    const float gamma_c = bn_gamma ? bn_gamma[c] : 1.0f;
    const float beta_c = bn_beta ? bn_beta[c] : 0.0f;
    scale_c = gamma_c * invstd_c;
    shift_c = fmaf(-mean_c, scale_c, beta_c);
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  constexpr int kBorderTB = kImgsPerBlk * kPadH;
  for (int32_t i = tid; i < kBorderTB; i += 256) {
    const int32_t im = i / kPadH;
    const int32_t col = i - im * kPadH;
    if constexpr (kBf16Smem) {
      smem[im][0][col + 1] = 0U;
      smem[im][kPadH - 1][col + 1] = 0U;
    } else {
      smem[im][0][col] = 0.0f;
      smem[im][kPadH - 1][col] = 0.0f;
    }
  }
  constexpr int kBorderLR = kImgsPerBlk * SIDE;
  for (int32_t i = tid; i < kBorderLR; i += 256) {
    const int32_t im = i / SIDE;
    const int32_t row = (i - im * SIDE) + 1;
    if constexpr (kBf16Smem) {
      smem[im][row][1] = 0U;
      smem[im][row][SIDE + 2] = 0U;
    } else {
      smem[im][row][0] = 0.0f;
      smem[im][row][SIDE + 1] = 0.0f;
    }
  }

  if constexpr (sizeof(T) == 2) {
    using Vec8 = AlignedConvVec<T, 8>;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int32_t vec_id = tid + r * 256;
      int32_t im, y, x8;
      if constexpr (SIDE == 32) {
        im = vec_id >> 7;
        const int32_t rem = vec_id & 127;
        y = rem >> 2;
        x8 = (rem & 3) << 3;
      } else if constexpr (SIDE == 16) {
        im = vec_id >> 5;
        const int32_t rem = vec_id & 31;
        y = rem >> 1;
        x8 = (rem & 1) << 3;
      } else {
        im = vec_id >> 3;
        y = vec_id & 7;
        x8 = 0;
      }
      const int32_t b = b_base + im;
      if (b < B_c) {
        const T *src =
            x_ptr + (static_cast<int64_t>(b) * C + c) * kHW + y * SIDE + x8;
        if constexpr (kBf16Smem) {
          const uint4 raw = *reinterpret_cast<const uint4 *>(src);
          uint32_t *dst32 =
              reinterpret_cast<uint32_t *>(&smem[im][y + 1][x8 + 2]);
          if constexpr (FusedBnRelu) {
            const __nv_bfloat162 *in2 =
                reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              float2 f2 = __bfloat1622float2(in2[k]);
              f2.x = ApplyBnReluAffineF32(f2.x, scale_c, shift_c);
              f2.y = ApplyBnReluAffineF32(f2.y, scale_c, shift_c);
              const __nv_bfloat162 out2 = __float22bfloat162_rn(f2);
              dst32[k] = *reinterpret_cast<const uint32_t *>(&out2);
            }
          } else {
            dst32[0] = raw.x;
            dst32[1] = raw.y;
            dst32[2] = raw.z;
            dst32[3] = raw.w;
          }
        } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          const uint4 raw = *reinterpret_cast<const uint4 *>(src);
          const __nv_bfloat162 *in2 =
              reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float2 f2 = __bfloat1622float2(in2[k]);
            if constexpr (FusedBnRelu) {
              f2.x = ApplyBnReluAffineF32(f2.x, scale_c, shift_c);
              f2.y = ApplyBnReluAffineF32(f2.y, scale_c, shift_c);
            }
            smem[im][y + 1][x8 + 1 + k * 2] = f2.x;
            smem[im][y + 1][x8 + 2 + k * 2] = f2.y;
          }
        } else {
          const Vec8 v = *reinterpret_cast<const Vec8 *>(src);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            float fv = common::cuda::Cast<float>(v.val[k]);
            if constexpr (FusedBnRelu) {
              fv = ApplyBnReluAffineF32(fv, scale_c, shift_c);
            }
            smem[im][y + 1][x8 + 1 + k] = fv;
          }
        }
      }
    }
  } else {
    using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int32_t vec_id = tid + r * 256;
      int32_t im, y, x4;
      if constexpr (SIDE == 32) {
        im = vec_id >> 8;
        const int32_t rem = vec_id & 255;
        y = rem >> 3;
        x4 = (rem & 7) << 2;
      } else if constexpr (SIDE == 16) {
        im = vec_id >> 6;
        const int32_t rem = vec_id & 63;
        y = rem >> 2;
        x4 = (rem & 3) << 2;
      } else {
        im = vec_id >> 4;
        const int32_t rem = vec_id & 15;
        y = rem >> 1;
        x4 = (rem & 1) << 2;
      }
      const int32_t b = b_base + im;
      if (b < B_c) {
        const T *src =
            x_ptr + (static_cast<int64_t>(b) * C + c) * kHW + y * SIDE + x4;
        const Vec4 v = LoadConvVec<UseLdcs, T, 4>(src);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float fv = common::cuda::Cast<float>(v.val[k]);
          if constexpr (FusedBnRelu) {
            fv = ApplyBnReluAffineF32(fv, scale_c, shift_c);
          }
          smem[im][y + 1][x4 + 1 + k] = fv;
        }
      }
    }
  }
  __syncthreads();

  const int32_t img = tid >> kTileShift;
  const int32_t tile_idx = tid & (kTilesPerImg - 1);
  const int32_t b = b_base + img;
  if (b >= B_c) {
    return;
  }
  const int32_t th = tile_idx >> kTwShift;
  const int32_t tw = tile_idx & (kTileW - 1);

  float d[6][6];
#pragma unroll
  for (int r = 0; r < 6; ++r) {
    if constexpr (kBf16Smem) {
      const uint16_t *rp = &smem[img][th * 4 + r][tw * 4 + 1];
      d[r][0] = __bfloat162float(__ushort_as_bfloat16(rp[0]));
      const __nv_bfloat162 *p2 =
          reinterpret_cast<const __nv_bfloat162 *>(rp + 1);
      const float2 f12 = __bfloat1622float2(p2[0]);
      const float2 f34 = __bfloat1622float2(p2[1]);
      d[r][1] = f12.x;
      d[r][2] = f12.y;
      d[r][3] = f34.x;
      d[r][4] = f34.y;
      d[r][5] = __bfloat162float(__ushort_as_bfloat16(rp[5]));
    } else {
#pragma unroll
      for (int s = 0; s < 6; ++s) {
        d[r][s] = smem[img][th * 4 + r][tw * 4 + s];
      }
    }
  }

#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const float d0 = d[0][j];
    const float d1 = d[1][j];
    const float d2 = d[2][j];
    const float d3 = d[3][j];
    const float d4 = d[4][j];
    const float d5 = d[5][j];
    const float e1 = fmaf(-2.25f, d2, d4);
    const float o1 = fmaf(0.75f, d3, -1.6875f * d1);
    const float e2 = fmaf(-0.5625f, d2, d4);
    const float o2 = fmaf(1.5f, d3, -0.84375f * d1);
    d[0][j] = fmaf(1.265625f, d0, fmaf(-2.8125f, d2, d4));
    d[1][j] = e1 + o1;
    d[2][j] = e1 - o1;
    d[3][j] = e2 + o2;
    d[4][j] = e2 - o2;
    d[5][j] = fmaf(1.265625f, d1, fmaf(-2.8125f, d3, d5));
  }

  const int32_t P = B_c * kTilesPerImg;
  const int32_t P_sub = p_sub_div.d;
  const int32_t p = b * kTilesPerImg + tile_idx;
  int32_t split_idx = 0;
  int32_t p_local = p;
  if (P_sub < P) {
    if (p_sub_shift >= 0) {
      split_idx = p >> p_sub_shift;
      p_local = p & ((1 << p_sub_shift) - 1);
    } else {
      p_sub_div.DivMod(p, split_idx, p_local);
    }
  }

  T *dst_base = v_ptr + static_cast<int64_t>(split_idx) * (36 * plane_stride) +
                static_cast<int64_t>(c) * P_sub + p_local;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const float r0 = d[i][0];
    const float r1 = d[i][1];
    const float r2 = d[i][2];
    const float r3 = d[i][3];
    const float r4 = d[i][4];
    const float r5 = d[i][5];
    const float e1 = fmaf(-2.25f, r2, r4);
    const float o1 = fmaf(0.75f, r3, -1.6875f * r1);
    const float e2 = fmaf(-0.5625f, r2, r4);
    const float o2 = fmaf(1.5f, r3, -0.84375f * r1);
    dst_base[static_cast<int64_t>(i * 6 + 0) * plane_stride] =
        common::cuda::Cast<T>(fmaf(1.265625f, r0, fmaf(-2.8125f, r2, r4)));
    dst_base[static_cast<int64_t>(i * 6 + 1) * plane_stride] =
        common::cuda::Cast<T>(e1 + o1);
    dst_base[static_cast<int64_t>(i * 6 + 2) * plane_stride] =
        common::cuda::Cast<T>(e1 - o1);
    dst_base[static_cast<int64_t>(i * 6 + 3) * plane_stride] =
        common::cuda::Cast<T>(e2 + o2);
    dst_base[static_cast<int64_t>(i * 6 + 4) * plane_stride] =
        common::cuda::Cast<T>(e2 - o2);
    dst_base[static_cast<int64_t>(i * 6 + 5) * plane_stride] =
        common::cuda::Cast<T>(fmaf(1.265625f, r1, fmaf(-2.8125f, r3, r5)));
  }
}

template <typename T, int B_TILE, bool FusedBnRelu = false>
__global__ __launch_bounds__(256) void WinogradF4x3InputTransform4x4Kernel(
    const T *__restrict__ x_ptr, T *__restrict__ v_ptr, int32_t B_c, int32_t C,
    FastDivMod p_sub_div, int32_t p_sub_shift, int64_t plane_stride,
    const float *__restrict__ bn_mean = nullptr,
    const float *__restrict__ bn_invstd = nullptr,
    const float *__restrict__ bn_gamma = nullptr,
    const float *__restrict__ bn_beta = nullptr) {
  static_assert(B_TILE == 128 || B_TILE == 64 || B_TILE == 32,
                "Supported B_TILE values are 128, 64, 32");
  constexpr int kBShift = (B_TILE == 128) ? 7 : (B_TILE == 64 ? 6 : 5);
  constexpr int kCTile = 256 / B_TILE;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lb = tid & (B_TILE - 1);
  const int32_t lc = tid >> kBShift;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * B_TILE + lb;
  const int32_t c = static_cast<int32_t>(blockIdx.y) * kCTile + lc;
  if (b >= B_c || c >= C) {
    return;
  }

  const T *x_bc = x_ptr + (static_cast<int64_t>(b) * C + c) * 16;
  float g[4][4];
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 raw0 = *reinterpret_cast<const uint4 *>(x_bc);
    const uint4 raw1 = *reinterpret_cast<const uint4 *>(x_bc + 8);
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
    g[0][0] = f00.x;
    g[0][1] = f00.y;
    g[0][2] = f01.x;
    g[0][3] = f01.y;
    g[1][0] = f10.x;
    g[1][1] = f10.y;
    g[1][2] = f11.x;
    g[1][3] = f11.y;
    g[2][0] = f20.x;
    g[2][1] = f20.y;
    g[2][2] = f21.x;
    g[2][3] = f21.y;
    g[3][0] = f30.x;
    g[3][1] = f30.y;
    g[3][2] = f31.x;
    g[3][3] = f31.y;
  } else {
    using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const Vec4 v = *reinterpret_cast<const Vec4 *>(x_bc + r * 4);
      g[r][0] = common::cuda::Cast<float>(v.val[0]);
      g[r][1] = common::cuda::Cast<float>(v.val[1]);
      g[r][2] = common::cuda::Cast<float>(v.val[2]);
      g[r][3] = common::cuda::Cast<float>(v.val[3]);
    }
  }
  if constexpr (FusedBnRelu) {
    const float mean_c = bn_mean[c];
    const float invstd_c = bn_invstd[c];
    const float gamma_c = bn_gamma ? bn_gamma[c] : 1.0f;
    const float beta_c = bn_beta ? bn_beta[c] : 0.0f;
    const float scale_c = gamma_c * invstd_c;
    const float shift_c = fmaf(-mean_c, scale_c, beta_c);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        g[r][k] = ApplyBnReluAffineF32(g[r][k], scale_c, shift_c);
      }
    }
  }

  // Border rows (0, 5) and cols (0, 5) of the 6x6 patch are identically 0.
  float t[6][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float d1 = g[0][j];
    const float d2 = g[1][j];
    const float d3 = g[2][j];
    const float d4 = g[3][j];
    const float e1 = fmaf(-2.25f, d2, d4);
    const float o1 = fmaf(0.75f, d3, -1.6875f * d1);
    const float e2 = fmaf(-0.5625f, d2, d4);
    const float o2 = fmaf(1.5f, d3, -0.84375f * d1);
    t[0][j] = fmaf(-2.8125f, d2, d4);
    t[1][j] = e1 + o1;
    t[2][j] = e1 - o1;
    t[3][j] = e2 + o2;
    t[4][j] = e2 - o2;
    t[5][j] = fmaf(1.265625f, d1, -2.8125f * d3);
  }

  const int32_t P_sub = p_sub_div.d;
  int32_t split_idx = 0;
  int32_t p_local = b;
  if (P_sub < B_c) {
    if (p_sub_shift >= 0) {
      split_idx = b >> p_sub_shift;
      p_local = b & ((1 << p_sub_shift) - 1);
    } else {
      p_sub_div.DivMod(b, split_idx, p_local);
    }
  }

  T *dst_base = v_ptr + static_cast<int64_t>(split_idx) * (36 * plane_stride) +
                static_cast<int64_t>(c) * P_sub + p_local;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const float r1 = t[i][0];
    const float r2 = t[i][1];
    const float r3 = t[i][2];
    const float r4 = t[i][3];
    const float e1 = fmaf(-2.25f, r2, r4);
    const float o1 = fmaf(0.75f, r3, -1.6875f * r1);
    const float e2 = fmaf(-0.5625f, r2, r4);
    const float o2 = fmaf(1.5f, r3, -0.84375f * r1);
    dst_base[static_cast<int64_t>(i * 6 + 0) * plane_stride] =
        common::cuda::Cast<T>(fmaf(-2.8125f, r2, r4));
    dst_base[static_cast<int64_t>(i * 6 + 1) * plane_stride] =
        common::cuda::Cast<T>(e1 + o1);
    dst_base[static_cast<int64_t>(i * 6 + 2) * plane_stride] =
        common::cuda::Cast<T>(e1 - o1);
    dst_base[static_cast<int64_t>(i * 6 + 3) * plane_stride] =
        common::cuda::Cast<T>(e2 + o2);
    dst_base[static_cast<int64_t>(i * 6 + 4) * plane_stride] =
        common::cuda::Cast<T>(e2 - o2);
    dst_base[static_cast<int64_t>(i * 6 + 5) * plane_stride] =
        common::cuda::Cast<T>(fmaf(1.265625f, r1, -2.8125f * r3));
  }
}

template <typename T>
inline void LaunchWinogradF4x3InputTransform(
    const T *x_ptr, T *v_ptr, int64_t cur_b, int64_t C, int64_t H, int64_t W,
    const FastDivMod &tw_div, const FastDivMod &tiles_div,
    const FastDivMod &p_sub_div, int64_t plane_stride, cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  const int32_t p_sub_shift = ExactLog2OrNeg1(p_sub_div.d);
  if (UseWinogradSharedIn() && Is16ByteAligned(x_ptr) && C <= 65535) {
    const bool use_ldcs = UseWinoLdcs();
    const bool use_bf16_smem = UseWinoBf16Smem();
    if (H == 32 && W == 32 && CEIL_DIV(cur_b, 4) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(CEIL_DIV(cur_b, 4)));
      DispatchBf16Smem<T>(use_bf16_smem, [&]<bool Bf16Smem>() {
        DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
          WinogradF4x3InputTransformSharedKernel<32, T, UseLdcs, Bf16Smem>
              <<<grid, kBlock, 0, stream>>>(x_ptr, v_ptr,
                                            static_cast<int32_t>(cur_b),
                                            static_cast<int32_t>(C), p_sub_div,
                                            p_sub_shift, plane_stride);
        });
      });
      return;
    }
    if (H == 16 && W == 16 && CEIL_DIV(cur_b, 16) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(CEIL_DIV(cur_b, 16)));
      DispatchBf16Smem<T>(use_bf16_smem, [&]<bool Bf16Smem>() {
        DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
          WinogradF4x3InputTransformSharedKernel<16, T, UseLdcs, Bf16Smem>
              <<<grid, kBlock, 0, stream>>>(x_ptr, v_ptr,
                                            static_cast<int32_t>(cur_b),
                                            static_cast<int32_t>(C), p_sub_div,
                                            p_sub_shift, plane_stride);
        });
      });
      return;
    }
    if (H == 8 && W == 8 && CEIL_DIV(cur_b, 64) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(C),
                      static_cast<unsigned int>(CEIL_DIV(cur_b, 64)));
      DispatchBf16Smem<T>(use_bf16_smem, [&]<bool Bf16Smem>() {
        DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
          WinogradF4x3InputTransformSharedKernel<8, T, UseLdcs, Bf16Smem>
              <<<grid, kBlock, 0, stream>>>(x_ptr, v_ptr,
                                            static_cast<int32_t>(cur_b),
                                            static_cast<int32_t>(C), p_sub_div,
                                            p_sub_shift, plane_stride);
        });
      });
      return;
    }
    if (UseWinograd4x4Fast() && H == 4 && W == 4) {
      if constexpr (!std::is_same_v<T, double>) {
        if (cur_b >= 128 && CEIL_DIV(cur_b, 128) <= 65535 &&
            CEIL_DIV(C, 2) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 128)),
                          static_cast<unsigned int>(CEIL_DIV(C, 2)));
          WinogradF4x3InputTransform4x4Kernel<T, 128>
              <<<grid, kBlock, 0, stream>>>(x_ptr, v_ptr,
                                            static_cast<int32_t>(cur_b),
                                            static_cast<int32_t>(C), p_sub_div,
                                            p_sub_shift, plane_stride);
          return;
        }
        if (cur_b >= 64 && CEIL_DIV(cur_b, 64) <= 65535 &&
            CEIL_DIV(C, 4) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 64)),
                          static_cast<unsigned int>(CEIL_DIV(C, 4)));
          WinogradF4x3InputTransform4x4Kernel<T, 64>
              <<<grid, kBlock, 0, stream>>>(x_ptr, v_ptr,
                                            static_cast<int32_t>(cur_b),
                                            static_cast<int32_t>(C), p_sub_div,
                                            p_sub_shift, plane_stride);
          return;
        }
        if (CEIL_DIV(cur_b, 32) <= 65535 && CEIL_DIV(C, 8) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 32)),
                          static_cast<unsigned int>(CEIL_DIV(C, 8)));
          WinogradF4x3InputTransform4x4Kernel<T, 32>
              <<<grid, kBlock, 0, stream>>>(x_ptr, v_ptr,
                                            static_cast<int32_t>(cur_b),
                                            static_cast<int32_t>(C), p_sub_div,
                                            p_sub_shift, plane_stride);
          return;
        }
      }
    }
  }
  const int64_t P = cur_b * tiles_div.d;
  WinogradF4x3InputTransformKernel<T>
      <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
          x_ptr, v_ptr, static_cast<int32_t>(cur_b), static_cast<int32_t>(C),
          static_cast<int32_t>(H), static_cast<int32_t>(W), tw_div, tiles_div,
          p_sub_div, plane_stride);
}

inline bool UseWinogradCoalescedW() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_WINOGRAD_COALESCED_W");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

template <typename T, bool FlipTranspose>
__global__ void WinogradF4x3FilterTransformKernel(const T *__restrict__ w_ptr,
                                                  T *__restrict__ u_ptr,
                                                  int32_t C_out, int32_t C_in,
                                                  int64_t plane_stride,
                                                  int32_t replicas) {
  constexpr float kG0 = 64.0f / 81.0f;
  constexpr float kG10 = -128.0f / 243.0f;
  constexpr float kG11 = -32.0f / 81.0f;
  constexpr float kG12 = -8.0f / 27.0f;
  constexpr float kG30 = 32.0f / 243.0f;
  constexpr float kG31 = 16.0f / 81.0f;
  constexpr float kG32 = 8.0f / 27.0f;

  const int64_t total = static_cast<int64_t>(C_out) * C_in;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    // Index by output offset so all 36 plane writes are 100% coalesced in both
    // Forward (U[t, co, ci]) and BackwardInput (U_flip[t, ci, co]).
    int32_t co, ci;
    if constexpr (FlipTranspose) {
      ci = static_cast<int32_t>(idx / C_out);
      co = static_cast<int32_t>(idx - static_cast<int64_t>(ci) * C_out);
    } else {
      co = static_cast<int32_t>(idx / C_in);
      ci = static_cast<int32_t>(idx - static_cast<int64_t>(co) * C_in);
    }
    const T *w_tile = w_ptr + (static_cast<int64_t>(co) * C_in + ci) * 9;

    float g[3][3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const int sr = FlipTranspose ? (2 - r) : r;
        const int ss = FlipTranspose ? (2 - s) : s;
        g[r][s] = common::cuda::Cast<float>(w_tile[sr * 3 + ss]);
      }
    }

    // t = G * g (6x3)
    float t[6][3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const float g0 = g[0][j];
      const float g1 = g[1][j];
      const float g2 = g[2][j];
      const float e1 = fmaf(kG10, g0, kG12 * g2);
      const float o1 = kG11 * g1;
      const float e2 = fmaf(kG30, g0, kG32 * g2);
      const float o2 = kG31 * g1;
      t[0][j] = kG0 * g0;
      t[1][j] = e1 + o1;
      t[2][j] = e1 - o1;
      t[3][j] = e2 + o2;
      t[4][j] = e2 - o2;
      t[5][j] = g2;
    }

    T *dst_base = u_ptr + idx;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const float r0 = t[i][0];
      const float r1 = t[i][1];
      const float r2 = t[i][2];
      const float e1 = fmaf(kG10, r0, kG12 * r2);
      const float o1 = kG11 * r1;
      const float e2 = fmaf(kG30, r0, kG32 * r2);
      const float o2 = kG31 * r1;
      const T v0 = common::cuda::Cast<T>(kG0 * r0);
      const T v1 = common::cuda::Cast<T>(e1 + o1);
      const T v2 = common::cuda::Cast<T>(e1 - o1);
      const T v3 = common::cuda::Cast<T>(e2 + o2);
      const T v4 = common::cuda::Cast<T>(e2 - o2);
      const T v5 = common::cuda::Cast<T>(r2);
      for (int32_t rep = 0; rep < replicas; ++rep) {
        const int64_t base_p = static_cast<int64_t>(rep) * 36 + i * 6;
        dst_base[(base_p + 0) * plane_stride] = v0;
        dst_base[(base_p + 1) * plane_stride] = v1;
        dst_base[(base_p + 2) * plane_stride] = v2;
        dst_base[(base_p + 3) * plane_stride] = v3;
        dst_base[(base_p + 4) * plane_stride] = v4;
        dst_base[(base_p + 5) * plane_stride] = v5;
      }
    }
  }
}

template <typename T, int FixedReplicas = 0>
__global__
__launch_bounds__(256, 4) void WinogradF4x3FilterTransformCoalescedKernel(
    const T *__restrict__ w_ptr, T *__restrict__ u_ptr, int32_t C_out,
    int32_t C_in, int64_t plane_stride, int32_t replicas) {
  constexpr float kG0 = 64.0f / 81.0f;
  constexpr float kG10 = -128.0f / 243.0f;
  constexpr float kG11 = -32.0f / 81.0f;
  constexpr float kG12 = -8.0f / 27.0f;
  constexpr float kG30 = 32.0f / 243.0f;
  constexpr float kG31 = 16.0f / 81.0f;
  constexpr float kG32 = 8.0f / 27.0f;

  __shared__ float smem[256 * 9];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t total = static_cast<int64_t>(C_out) * C_in;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * 256;

  for (int64_t base = static_cast<int64_t>(blockIdx.x) * 256; base < total;
       base += grid_stride) {
    const int64_t rem = total - base;
    const int32_t count = rem < 256 ? static_cast<int32_t>(rem) : 256;
    const int32_t n_elems = count * 9;
    const T *w_base = w_ptr + base * 9;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int32_t e = k * 256 + tid;
      if (e < n_elems) {
        smem[e] = common::cuda::Cast<float>(w_base[e]);
      }
    }
    __syncthreads();

    if (tid < count) {
      const float *g_src = smem + tid * 9;
      float t[6][3];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const float g0 = g_src[0 * 3 + j];
        const float g1 = g_src[1 * 3 + j];
        const float g2 = g_src[2 * 3 + j];
        const float e1 = fmaf(kG10, g0, kG12 * g2);
        const float o1 = kG11 * g1;
        const float e2 = fmaf(kG30, g0, kG32 * g2);
        const float o2 = kG31 * g1;
        t[0][j] = kG0 * g0;
        t[1][j] = e1 + o1;
        t[2][j] = e1 - o1;
        t[3][j] = e2 + o2;
        t[4][j] = e2 - o2;
        t[5][j] = g2;
      }

      T *dst_base = u_ptr + base + tid;
      const int64_t rep_stride = 36 * plane_stride;
      const int32_t n_reps = (FixedReplicas > 0) ? FixedReplicas : replicas;
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const float r0 = t[i][0];
        const float r1 = t[i][1];
        const float r2 = t[i][2];
        const float e1 = fmaf(kG10, r0, kG12 * r2);
        const float o1 = kG11 * r1;
        const float e2 = fmaf(kG30, r0, kG32 * r2);
        const float o2 = kG31 * r1;
        const T v0 = common::cuda::Cast<T>(kG0 * r0);
        const T v1 = common::cuda::Cast<T>(e1 + o1);
        const T v2 = common::cuda::Cast<T>(e1 - o1);
        const T v3 = common::cuda::Cast<T>(e2 + o2);
        const T v4 = common::cuda::Cast<T>(e2 - o2);
        const T v5 = common::cuda::Cast<T>(r2);
        T *dst = dst_base + static_cast<int64_t>(i * 6) * plane_stride;
        if constexpr (FixedReplicas == 1) {
          dst[0 * plane_stride] = v0;
          dst[1 * plane_stride] = v1;
          dst[2 * plane_stride] = v2;
          dst[3 * plane_stride] = v3;
          dst[4 * plane_stride] = v4;
          dst[5 * plane_stride] = v5;
        } else {
#pragma unroll 1
          for (int32_t rep = 0; rep < n_reps; ++rep, dst += rep_stride) {
            dst[0 * plane_stride] = v0;
            dst[1 * plane_stride] = v1;
            dst[2 * plane_stride] = v2;
            dst[3 * plane_stride] = v3;
            dst[4 * plane_stride] = v4;
            dst[5 * plane_stride] = v5;
          }
        }
      }
    }
    if (base + grid_stride < total) {
      __syncthreads();
    }
  }
}

template <typename T>
__global__ void WinogradF4x3FilterTransformFlipTransposeTiledKernel(
    const T *__restrict__ w_ptr, T *__restrict__ u_ptr, int32_t C_out,
    int32_t C_in, int64_t plane_stride) {
  constexpr float kG0 = 64.0f / 81.0f;
  constexpr float kG10 = -128.0f / 243.0f;
  constexpr float kG11 = -32.0f / 81.0f;
  constexpr float kG12 = -8.0f / 27.0f;
  constexpr float kG30 = 32.0f / 243.0f;
  constexpr float kG31 = 16.0f / 81.0f;
  constexpr float kG32 = 8.0f / 27.0f;

  // 32 (C_out) x 8 (C_in) tile; stride 73 avoids bank conflicts across
  // tx=0..31.
  __shared__ float smem[32][73];
  const int32_t co0 = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t ci0 = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t valid_co = (C_out - co0) < 32 ? (C_out - co0) : 32;
  const int32_t valid_ci = (C_in - ci0) < 8 ? (C_in - ci0) : 8;
  if (valid_co <= 0 || valid_ci <= 0) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_elems = valid_ci * 9;
  for (int32_t r = warp; r < valid_co; r += 8) {
    const T *w_row = w_ptr + (static_cast<int64_t>(co0 + r) * C_in + ci0) * 9;
    for (int32_t e = lane; e < row_elems; e += 32) {
      smem[r][e] = common::cuda::Cast<float>(w_row[e]);
    }
  }
  __syncthreads();

  if (lane < valid_co && warp < valid_ci) {
    const float *g_src = smem[lane] + warp * 9;
    float t[6][3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const float g0 = g_src[2 * 3 + (2 - j)];
      const float g1 = g_src[1 * 3 + (2 - j)];
      const float g2 = g_src[0 * 3 + (2 - j)];
      const float e1 = fmaf(kG10, g0, kG12 * g2);
      const float o1 = kG11 * g1;
      const float e2 = fmaf(kG30, g0, kG32 * g2);
      const float o2 = kG31 * g1;
      t[0][j] = kG0 * g0;
      t[1][j] = e1 + o1;
      t[2][j] = e1 - o1;
      t[3][j] = e2 + o2;
      t[4][j] = e2 - o2;
      t[5][j] = g2;
    }

    const int64_t out_idx =
        static_cast<int64_t>(ci0 + warp) * C_out + (co0 + lane);
    T *dst_base = u_ptr + out_idx;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const float r0 = t[i][0];
      const float r1 = t[i][1];
      const float r2 = t[i][2];
      const float e1 = fmaf(kG10, r0, kG12 * r2);
      const float o1 = kG11 * r1;
      const float e2 = fmaf(kG30, r0, kG32 * r2);
      const float o2 = kG31 * r1;
      dst_base[static_cast<int64_t>(i * 6 + 0) * plane_stride] =
          common::cuda::Cast<T>(kG0 * r0);
      dst_base[static_cast<int64_t>(i * 6 + 1) * plane_stride] =
          common::cuda::Cast<T>(e1 + o1);
      dst_base[static_cast<int64_t>(i * 6 + 2) * plane_stride] =
          common::cuda::Cast<T>(e1 - o1);
      dst_base[static_cast<int64_t>(i * 6 + 3) * plane_stride] =
          common::cuda::Cast<T>(e2 + o2);
      dst_base[static_cast<int64_t>(i * 6 + 4) * plane_stride] =
          common::cuda::Cast<T>(e2 - o2);
      dst_base[static_cast<int64_t>(i * 6 + 5) * plane_stride] =
          common::cuda::Cast<T>(r2);
    }
  }
}

template <typename T>
__global__
__launch_bounds__(256) void WinogradF4x3FilterTransformFlipTransposeTiled64Kernel(
    const T *__restrict__ w_ptr, T *__restrict__ u_ptr, int32_t C_out,
    int32_t C_in, int64_t plane_stride) {
  constexpr float kG0 = 64.0f / 81.0f;
  constexpr float kG10 = -128.0f / 243.0f;
  constexpr float kG11 = -32.0f / 81.0f;
  constexpr float kG12 = -8.0f / 27.0f;
  constexpr float kG30 = 32.0f / 243.0f;
  constexpr float kG31 = 16.0f / 81.0f;
  constexpr float kG32 = 8.0f / 27.0f;

  // 64 (C_out) x 4 (C_in) tile: writes full 128B (BF16) / 256B (FP32) lines
  // per plane across 64 consecutive threads while cutting active write streams
  // per CTA in half vs 32x8; odd stride 37 avoids shared-memory bank conflicts.
  __shared__ float smem[64][37];
  const int32_t co0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t ci0 = static_cast<int32_t>(blockIdx.y) * 4;
  const int32_t valid_co = (C_out - co0) < 64 ? (C_out - co0) : 64;
  const int32_t valid_ci = (C_in - ci0) < 4 ? (C_in - ci0) : 4;
  if (valid_co <= 0 || valid_ci <= 0) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_elems = valid_ci * 9;
  for (int32_t r = warp; r < valid_co; r += 8) {
    const T *w_row = w_ptr + (static_cast<int64_t>(co0 + r) * C_in + ci0) * 9;
    if (lane < row_elems) {
      smem[r][lane] = common::cuda::Cast<float>(w_row[lane]);
    }
    if (lane + 32 < row_elems) {
      smem[r][lane + 32] = common::cuda::Cast<float>(w_row[lane + 32]);
    }
  }
  __syncthreads();

  const int32_t co_l = tid & 63;
  const int32_t ci_l = tid >> 6;
  if (co_l < valid_co && ci_l < valid_ci) {
    const float *g_src = smem[co_l] + ci_l * 9;
    float t[6][3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const float g0 = g_src[2 * 3 + (2 - j)];
      const float g1 = g_src[1 * 3 + (2 - j)];
      const float g2 = g_src[0 * 3 + (2 - j)];
      const float e1 = fmaf(kG10, g0, kG12 * g2);
      const float o1 = kG11 * g1;
      const float e2 = fmaf(kG30, g0, kG32 * g2);
      const float o2 = kG31 * g1;
      t[0][j] = kG0 * g0;
      t[1][j] = e1 + o1;
      t[2][j] = e1 - o1;
      t[3][j] = e2 + o2;
      t[4][j] = e2 - o2;
      t[5][j] = g2;
    }

    const int64_t out_idx =
        static_cast<int64_t>(ci0 + ci_l) * C_out + (co0 + co_l);
    T *dst_base = u_ptr + out_idx;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const float r0 = t[i][0];
      const float r1 = t[i][1];
      const float r2 = t[i][2];
      const float e1 = fmaf(kG10, r0, kG12 * r2);
      const float o1 = kG11 * r1;
      const float e2 = fmaf(kG30, r0, kG32 * r2);
      const float o2 = kG31 * r1;
      dst_base[static_cast<int64_t>(i * 6 + 0) * plane_stride] =
          common::cuda::Cast<T>(kG0 * r0);
      dst_base[static_cast<int64_t>(i * 6 + 1) * plane_stride] =
          common::cuda::Cast<T>(e1 + o1);
      dst_base[static_cast<int64_t>(i * 6 + 2) * plane_stride] =
          common::cuda::Cast<T>(e1 - o1);
      dst_base[static_cast<int64_t>(i * 6 + 3) * plane_stride] =
          common::cuda::Cast<T>(e2 + o2);
      dst_base[static_cast<int64_t>(i * 6 + 4) * plane_stride] =
          common::cuda::Cast<T>(e2 - o2);
      dst_base[static_cast<int64_t>(i * 6 + 5) * plane_stride] =
          common::cuda::Cast<T>(r2);
    }
  }
}

template <typename T, bool FlipTranspose>
inline void LaunchWinogradF4x3FilterTransform(const T *w_ptr, T *u_ptr,
                                              int64_t C_out, int64_t C_in,
                                              int64_t plane_stride,
                                              cudaStream_t stream,
                                              int32_t replicas = 1) {
  constexpr unsigned int kBlock = 256;
  const int64_t w_pairs = C_out * C_in;
  if (UseWinogradCoalescedW()) {
    if constexpr (!FlipTranspose) {
      const unsigned int grid = static_cast<unsigned int>(
          std::min<int64_t>(CEIL_DIV(w_pairs, kBlock), 65535));
      if (replicas == 1) {
        WinogradF4x3FilterTransformCoalescedKernel<T, 1>
            <<<grid, kBlock, 0, stream>>>(
                w_ptr, u_ptr, static_cast<int32_t>(C_out),
                static_cast<int32_t>(C_in), plane_stride, replicas);
      } else if (replicas == 4) {
        WinogradF4x3FilterTransformCoalescedKernel<T, 4>
            <<<grid, kBlock, 0, stream>>>(
                w_ptr, u_ptr, static_cast<int32_t>(C_out),
                static_cast<int32_t>(C_in), plane_stride, replicas);
      } else {
        WinogradF4x3FilterTransformCoalescedKernel<T, 0>
            <<<grid, kBlock, 0, stream>>>(
                w_ptr, u_ptr, static_cast<int32_t>(C_out),
                static_cast<int32_t>(C_in), plane_stride, replicas);
      }
      return;
    } else if (replicas == 1 && UseWinogradFilterTile64() && C_out >= 64 &&
               CEIL_DIV(C_out, 64) <= 65535 && CEIL_DIV(C_in, 4) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(CEIL_DIV(C_out, 64)),
                      static_cast<unsigned int>(CEIL_DIV(C_in, 4)));
      WinogradF4x3FilterTransformFlipTransposeTiled64Kernel<T>
          <<<grid, kBlock, 0, stream>>>(
              w_ptr, u_ptr, static_cast<int32_t>(C_out),
              static_cast<int32_t>(C_in), plane_stride);
      return;
    } else if (replicas == 1 && CEIL_DIV(C_out, 32) <= 65535 &&
               CEIL_DIV(C_in, 8) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(CEIL_DIV(C_out, 32)),
                      static_cast<unsigned int>(CEIL_DIV(C_in, 8)));
      WinogradF4x3FilterTransformFlipTransposeTiledKernel<T>
          <<<grid, kBlock, 0, stream>>>(
              w_ptr, u_ptr, static_cast<int32_t>(C_out),
              static_cast<int32_t>(C_in), plane_stride);
      return;
    }
  }
  WinogradF4x3FilterTransformKernel<T, FlipTranspose>
      <<<static_cast<unsigned int>(
             std::min<int64_t>(CEIL_DIV(w_pairs, kBlock), 65535)),
         kBlock, 0, stream>>>(w_ptr, u_ptr, static_cast<int32_t>(C_out),
                              static_cast<int32_t>(C_in), plane_stride,
                              replicas);
}

template <typename T, bool Accum = false>
__global__ void WinogradF4x3OutputTransformKernel(
    const T *__restrict__ m_ptr, const T *__restrict__ b_ptr,
    T *__restrict__ y_ptr, int32_t B_c, int32_t C, int32_t H, int32_t W,
    FastDivMod tw_div, FastDivMod tiles_div, FastDivMod p_sub_div,
    int64_t plane_stride) {
  using Vec4 = AlignedConvVec<T, 4>;
  const int32_t tiles_per_img = tiles_div.d;
  const int32_t P = B_c * tiles_per_img;
  const int32_t P_sub = p_sub_div.d;
  const int32_t HW = H * W;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  const bool row_vec_ok =
      ((W & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(y_ptr) & (sizeof(Vec4) - 1)) == 0ULL);

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const float bias_val = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const int64_t c_in_off = static_cast<int64_t>(c) * P_sub;
    for (int32_t p = p0; p < P; p += p_stride) {
      int32_t b, tile_idx, th, tw;
      tiles_div.DivMod(p, b, tile_idx);
      tw_div.DivMod(tile_idx, th, tw);
      int32_t split_idx = 0;
      int32_t p_local = p;
      if (P_sub < P) {
        p_sub_div.DivMod(p, split_idx, p_local);
      }

      // Stream column-by-column directly into t = A^T * m (saves 36 regs)
      const T *src_base =
          m_ptr + static_cast<int64_t>(split_idx) * (36 * plane_stride) +
          c_in_off + p_local;
      float t[4][6];
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const float m0 = common::cuda::Cast<float>(
            src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride]);
        const float m1 = common::cuda::Cast<float>(
            src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride]);
        const float m2 = common::cuda::Cast<float>(
            src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride]);
        const float m3 = common::cuda::Cast<float>(
            src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride]);
        const float m4 = common::cuda::Cast<float>(
            src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride]);
        const float m5 = common::cuda::Cast<float>(
            src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride]);
        const float s12 = m1 + m2;
        const float d12 = m1 - m2;
        const float s34 = m3 + m4;
        const float d34 = m3 - m4;
        t[0][j] = m0 + s12 + s34;
        t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
        t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
        t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
      }

      T *y_bc = y_ptr + (static_cast<int64_t>(b) * C + c) * HW;
      const int32_t oh0 = th * 4;
      const int32_t ow0 = tw * 4;
      if (oh0 + 3 < H && ow0 + 3 < W) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float s12 = t[i][1] + t[i][2];
          const float d12 = t[i][1] - t[i][2];
          const float s34 = t[i][3] + t[i][4];
          const float d34 = t[i][3] - t[i][4];
          const T y0 = common::cuda::Cast<T>(t[i][0] + s12 + s34 + bias_val);
          const T y1 =
              common::cuda::Cast<T>(fmaf(0.75f, d12, 1.5f * d34) + bias_val);
          const T y2 =
              common::cuda::Cast<T>(fmaf(0.5625f, s12, 2.25f * s34) + bias_val);
          const T y3 = common::cuda::Cast<T>(
              fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])) + bias_val);
          T *dst_row = y_bc + (oh0 + i) * W + ow0;
          if (row_vec_ok) {
            Vec4 out{{y0, y1, y2, y3}};
            if constexpr (Accum) {
              out = AddConvVec<T, 4>(*reinterpret_cast<const Vec4 *>(dst_row),
                                     out);
            }
            *reinterpret_cast<Vec4 *>(dst_row) = out;
          } else {
            if constexpr (Accum) {
              dst_row[0] = AddConvElem(dst_row[0], y0);
              dst_row[1] = AddConvElem(dst_row[1], y1);
              dst_row[2] = AddConvElem(dst_row[2], y2);
              dst_row[3] = AddConvElem(dst_row[3], y3);
            } else {
              dst_row[0] = y0;
              dst_row[1] = y1;
              dst_row[2] = y2;
              dst_row[3] = y3;
            }
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int32_t oh = oh0 + i;
          if (oh >= H) {
            continue;
          }
          const float s12 = t[i][1] + t[i][2];
          const float d12 = t[i][1] - t[i][2];
          const float s34 = t[i][3] + t[i][4];
          const float d34 = t[i][3] - t[i][4];
          T *dst_row = y_bc + oh * W;
          if (ow0 + 0 < W) {
            const T v = common::cuda::Cast<T>(t[i][0] + s12 + s34 + bias_val);
            dst_row[ow0 + 0] = Accum ? AddConvElem(dst_row[ow0 + 0], v) : v;
          }
          if (ow0 + 1 < W) {
            const T v =
                common::cuda::Cast<T>(fmaf(0.75f, d12, 1.5f * d34) + bias_val);
            dst_row[ow0 + 1] = Accum ? AddConvElem(dst_row[ow0 + 1], v) : v;
          }
          if (ow0 + 2 < W) {
            const T v = common::cuda::Cast<T>(fmaf(0.5625f, s12, 2.25f * s34) +
                                              bias_val);
            dst_row[ow0 + 2] = Accum ? AddConvElem(dst_row[ow0 + 2], v) : v;
          }
          if (ow0 + 3 < W) {
            const T v = common::cuda::Cast<T>(
                fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])) + bias_val);
            dst_row[ow0 + 3] = Accum ? AddConvElem(dst_row[ow0 + 3], v) : v;
          }
        }
      }
    }
  }
}

template <typename T>
__global__ void WinogradF4x3GradOutputTransformKernel(
    const T *__restrict__ dy_ptr, T *__restrict__ d_ptr, int32_t B_c,
    int32_t C_out, int32_t H, int32_t W, FastDivMod tw_div,
    FastDivMod tiles_div, FastDivMod p_sub_div, int64_t plane_stride) {
  using Vec4 = AlignedConvVec<T, 4>;
  const int32_t tiles_per_img = tiles_div.d;
  const int32_t P = B_c * tiles_per_img;
  const int32_t P_sub = p_sub_div.d;
  const int32_t HW = H * W;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  const bool row_vec_ok =
      ((W & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(dy_ptr) & (sizeof(Vec4) - 1)) == 0ULL);

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C_out;
       c += static_cast<int32_t>(gridDim.y)) {
    const int64_t c_out_off = static_cast<int64_t>(c) * P_sub;
    for (int32_t p = p0; p < P; p += p_stride) {
      int32_t b, tile_idx, th, tw;
      tiles_div.DivMod(p, b, tile_idx);
      tw_div.DivMod(tile_idx, th, tw);
      int32_t split_idx = 0;
      int32_t p_local = p;
      if (P_sub < P) {
        p_sub_div.DivMod(p, split_idx, p_local);
      }

      const T *dy_bc = dy_ptr + (static_cast<int64_t>(b) * C_out + c) * HW;
      const int32_t oh0 = th * 4;
      const int32_t ow0 = tw * 4;
      float g[4][4];
      if (oh0 + 3 < H && ow0 + 3 < W) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const T *src_row = dy_bc + (oh0 + i) * W + ow0;
          if (row_vec_ok) {
            const Vec4 v = *reinterpret_cast<const Vec4 *>(src_row);
            g[i][0] = common::cuda::Cast<float>(v.val[0]);
            g[i][1] = common::cuda::Cast<float>(v.val[1]);
            g[i][2] = common::cuda::Cast<float>(v.val[2]);
            g[i][3] = common::cuda::Cast<float>(v.val[3]);
          } else {
            g[i][0] = common::cuda::Cast<float>(src_row[0]);
            g[i][1] = common::cuda::Cast<float>(src_row[1]);
            g[i][2] = common::cuda::Cast<float>(src_row[2]);
            g[i][3] = common::cuda::Cast<float>(src_row[3]);
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int32_t oh = oh0 + i;
          const bool h_ok = oh < H;
          const T *src_row = h_ok ? (dy_bc + oh * W) : nullptr;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int32_t ow = ow0 + j;
            g[i][j] = (h_ok && ow < W) ? common::cuda::Cast<float>(src_row[ow])
                                       : 0.0f;
          }
        }
      }

      // Column transform: t = A * g (6x4)
      float t[6][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g0 = g[0][j];
        const float g1 = g[1][j];
        const float g2 = g[2][j];
        const float g3 = g[3][j];
        const float e1 = fmaf(0.5625f, g2, g0);
        const float o1 = fmaf(0.75f, g1, 0.421875f * g3);
        const float e2 = fmaf(2.25f, g2, g0);
        const float o2 = fmaf(1.5f, g1, 3.375f * g3);
        t[0][j] = g0;
        t[1][j] = e1 + o1;
        t[2][j] = e1 - o1;
        t[3][j] = e2 + o2;
        t[4][j] = e2 - o2;
        t[5][j] = g3;
      }

      // Row transform: D = t * A^T (6x6)
      T *dst_base = d_ptr +
                    static_cast<int64_t>(split_idx) * (36 * plane_stride) +
                    c_out_off + p_local;
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const float r0 = t[i][0];
        const float r1 = t[i][1];
        const float r2 = t[i][2];
        const float r3 = t[i][3];
        const float e1 = fmaf(0.5625f, r2, r0);
        const float o1 = fmaf(0.75f, r1, 0.421875f * r3);
        const float e2 = fmaf(2.25f, r2, r0);
        const float o2 = fmaf(1.5f, r1, 3.375f * r3);
        dst_base[static_cast<int64_t>(i * 6 + 0) * plane_stride] =
            common::cuda::Cast<T>(r0);
        dst_base[static_cast<int64_t>(i * 6 + 1) * plane_stride] =
            common::cuda::Cast<T>(e1 + o1);
        dst_base[static_cast<int64_t>(i * 6 + 2) * plane_stride] =
            common::cuda::Cast<T>(e1 - o1);
        dst_base[static_cast<int64_t>(i * 6 + 3) * plane_stride] =
            common::cuda::Cast<T>(e2 + o2);
        dst_base[static_cast<int64_t>(i * 6 + 4) * plane_stride] =
            common::cuda::Cast<T>(e2 - o2);
        dst_base[static_cast<int64_t>(i * 6 + 5) * plane_stride] =
            common::cuda::Cast<T>(r3);
      }
    }
  }
}

template <int SIDE, typename T, bool Accum = false, bool UseLdcs = false>
__global__ __launch_bounds__(256) void WinogradF4x3OutputTransformFastKernel(
    const T *__restrict__ m_ptr, const T *__restrict__ b_ptr,
    T *__restrict__ y_ptr, int32_t B_c, int32_t C, FastDivMod p_sub_div,
    int32_t p_sub_shift, int64_t plane_stride) {
  static_assert(SIDE == 32 || SIDE == 16 || SIDE == 8,
                "Supported SIDE values are 32, 16, 8");
  using Vec4 = AlignedConvVec<T, 4>;
  constexpr int kTileW = SIDE / 4;
  constexpr int kTilesPerImg = kTileW * kTileW;
  constexpr int kTileShift = (SIDE == 32) ? 6 : (SIDE == 16 ? 4 : 2);
  constexpr int kTwShift = (SIDE == 32) ? 3 : (SIDE == 16 ? 2 : 1);
  constexpr int kHW = SIDE * SIDE;

  const int32_t P = B_c * kTilesPerImg;
  const int32_t P_sub = p_sub_div.d;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const float bias_val = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const int64_t c_in_off = static_cast<int64_t>(c) * P_sub;
    for (int32_t p = p0; p < P; p += p_stride) {
      const int32_t b = p >> kTileShift;
      const int32_t tile_idx = p & (kTilesPerImg - 1);
      const int32_t th = tile_idx >> kTwShift;
      const int32_t tw = tile_idx & (kTileW - 1);
      int32_t split_idx = 0;
      int32_t p_local = p;
      if (P_sub < P) {
        if (p_sub_shift >= 0) {
          split_idx = p >> p_sub_shift;
          p_local = p & ((1 << p_sub_shift) - 1);
        } else {
          p_sub_div.DivMod(p, split_idx, p_local);
        }
      }

      const T *src_base =
          m_ptr + static_cast<int64_t>(split_idx) * (36 * plane_stride) +
          c_in_off + p_local;
      float t[4][6];
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const float m0 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(0 * 6 + j) * plane_stride));
        const float m1 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(1 * 6 + j) * plane_stride));
        const float m2 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(2 * 6 + j) * plane_stride));
        const float m3 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(3 * 6 + j) * plane_stride));
        const float m4 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(4 * 6 + j) * plane_stride));
        const float m5 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(5 * 6 + j) * plane_stride));
        const float s12 = m1 + m2;
        const float d12 = m1 - m2;
        const float s34 = m3 + m4;
        const float d34 = m3 - m4;
        t[0][j] = m0 + s12 + s34;
        t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
        t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
        t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
      }

      T *y_bc = y_ptr + (static_cast<int64_t>(b) * C + c) * kHW;
      const int32_t oh0 = th * 4;
      const int32_t ow0 = tw * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float s12 = t[i][1] + t[i][2];
        const float d12 = t[i][1] - t[i][2];
        const float s34 = t[i][3] + t[i][4];
        const float d34 = t[i][3] - t[i][4];
        const float fy0 = t[i][0] + s12 + s34 + bias_val;
        const float fy1 = fmaf(0.75f, d12, 1.5f * d34) + bias_val;
        const float fy2 = fmaf(0.5625f, s12, 2.25f * s34) + bias_val;
        const float fy3 =
            fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])) + bias_val;
        T *dst_row = y_bc + (oh0 + i) * SIDE + ow0;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          __nv_bfloat162 out2[2];
          out2[0] = __float22bfloat162_rn(make_float2(fy0, fy1));
          out2[1] = __float22bfloat162_rn(make_float2(fy2, fy3));
          if constexpr (Accum) {
            __nv_bfloat162 prev2[2];
            *reinterpret_cast<uint2 *>(prev2) =
                *reinterpret_cast<const uint2 *>(dst_row);
            out2[0] = __hadd2(prev2[0], out2[0]);
            out2[1] = __hadd2(prev2[1], out2[1]);
          }
          *reinterpret_cast<uint2 *>(dst_row) =
              *reinterpret_cast<const uint2 *>(out2);
        } else {
          Vec4 out{{common::cuda::Cast<T>(fy0), common::cuda::Cast<T>(fy1),
                    common::cuda::Cast<T>(fy2), common::cuda::Cast<T>(fy3)}};
          if constexpr (Accum) {
            out =
                AddConvVec<T, 4>(*reinterpret_cast<const Vec4 *>(dst_row), out);
          }
          *reinterpret_cast<Vec4 *>(dst_row) = out;
        }
      }
    }
  }
}

template <typename T, int B_TILE, bool Accum = false>
__global__ __launch_bounds__(256) void WinogradF4x3OutputTransform4x4Kernel(
    const T *__restrict__ m_ptr, const T *__restrict__ b_ptr,
    T *__restrict__ y_ptr, int32_t B_c, int32_t C, FastDivMod p_sub_div,
    int32_t p_sub_shift, int64_t plane_stride) {
  static_assert(B_TILE == 128 || B_TILE == 64 || B_TILE == 32,
                "Supported B_TILE values are 128, 64, 32");
  constexpr int kBShift = (B_TILE == 128) ? 7 : (B_TILE == 64 ? 6 : 5);
  constexpr int kCTile = 256 / B_TILE;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lb = tid & (B_TILE - 1);
  const int32_t lc = tid >> kBShift;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * B_TILE + lb;
  const int32_t c = static_cast<int32_t>(blockIdx.y) * kCTile + lc;
  if (b >= B_c || c >= C) {
    return;
  }

  const float bias_val = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
  const int32_t P_sub = p_sub_div.d;
  int32_t split_idx = 0;
  int32_t p_local = b;
  if (P_sub < B_c) {
    if (p_sub_shift >= 0) {
      split_idx = b >> p_sub_shift;
      p_local = b & ((1 << p_sub_shift) - 1);
    } else {
      p_sub_div.DivMod(b, split_idx, p_local);
    }
  }

  const T *src_base = m_ptr +
                      static_cast<int64_t>(split_idx) * (36 * plane_stride) +
                      static_cast<int64_t>(c) * P_sub + p_local;
  float t[4][6];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const float m0 = common::cuda::Cast<float>(
        src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride]);
    const float m1 = common::cuda::Cast<float>(
        src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride]);
    const float m2 = common::cuda::Cast<float>(
        src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride]);
    const float m3 = common::cuda::Cast<float>(
        src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride]);
    const float m4 = common::cuda::Cast<float>(
        src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride]);
    const float m5 = common::cuda::Cast<float>(
        src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride]);
    const float s12 = m1 + m2;
    const float d12 = m1 - m2;
    const float s34 = m3 + m4;
    const float d34 = m3 - m4;
    t[0][j] = m0 + s12 + s34;
    t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
    t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
    t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
  }

  T *y_bc = y_ptr + (static_cast<int64_t>(b) * C + c) * 16;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    __nv_bfloat162 out2[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float s12 = t[i][1] + t[i][2];
      const float d12 = t[i][1] - t[i][2];
      const float s34 = t[i][3] + t[i][4];
      const float d34 = t[i][3] - t[i][4];
      const float fy0 = t[i][0] + s12 + s34 + bias_val;
      const float fy1 = fmaf(0.75f, d12, 1.5f * d34) + bias_val;
      const float fy2 = fmaf(0.5625f, s12, 2.25f * s34) + bias_val;
      const float fy3 =
          fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])) + bias_val;
      out2[i * 2 + 0] = __float22bfloat162_rn(make_float2(fy0, fy1));
      out2[i * 2 + 1] = __float22bfloat162_rn(make_float2(fy2, fy3));
    }
    if constexpr (Accum) {
      __nv_bfloat162 prev2[8];
      *reinterpret_cast<uint4 *>(prev2) =
          *reinterpret_cast<const uint4 *>(y_bc);
      *reinterpret_cast<uint4 *>(prev2 + 4) =
          *reinterpret_cast<const uint4 *>(y_bc + 8);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        out2[k] = __hadd2(prev2[k], out2[k]);
      }
    }
    *reinterpret_cast<uint4 *>(y_bc) = *reinterpret_cast<const uint4 *>(out2);
    *reinterpret_cast<uint4 *>(y_bc + 8) =
        *reinterpret_cast<const uint4 *>(out2 + 4);
  } else {
    using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float s12 = t[i][1] + t[i][2];
      const float d12 = t[i][1] - t[i][2];
      const float s34 = t[i][3] + t[i][4];
      const float d34 = t[i][3] - t[i][4];
      const T y0 = common::cuda::Cast<T>(t[i][0] + s12 + s34 + bias_val);
      const T y1 =
          common::cuda::Cast<T>(fmaf(0.75f, d12, 1.5f * d34) + bias_val);
      const T y2 =
          common::cuda::Cast<T>(fmaf(0.5625f, s12, 2.25f * s34) + bias_val);
      const T y3 = common::cuda::Cast<T>(
          fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])) + bias_val);
      Vec4 out{{y0, y1, y2, y3}};
      if constexpr (Accum) {
        out = AddConvVec<T, 4>(*reinterpret_cast<const Vec4 *>(y_bc + i * 4),
                               out);
      }
      *reinterpret_cast<Vec4 *>(y_bc + i * 4) = out;
    }
  }
}

template <typename T, bool Accum = false>
inline void LaunchWinogradF4x3OutputTransformSplit(
    const T *m_ptr, const T *b_ptr, T *y_ptr, int64_t cur_b, int64_t C,
    int64_t H, int64_t W, const FastDivMod &tw_div, const FastDivMod &tiles_div,
    const FastDivMod &p_sub_div, int64_t plane_stride, cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  const int64_t P = cur_b * tiles_div.d;
  const int32_t p_sub_shift = ExactLog2OrNeg1(p_sub_div.d);
  if (Is16ByteAligned(y_ptr)) {
    const bool use_ldcs = UseWinoLdcs();
    if (H == 32 && W == 32) {
      DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
        WinogradF4x3OutputTransformFastKernel<32, T, Accum, UseLdcs>
            <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
                m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride);
      });
      return;
    }
    if (H == 16 && W == 16) {
      DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
        WinogradF4x3OutputTransformFastKernel<16, T, Accum, UseLdcs>
            <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
                m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride);
      });
      return;
    }
    if (H == 8 && W == 8) {
      DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
        WinogradF4x3OutputTransformFastKernel<8, T, Accum, UseLdcs>
            <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
                m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride);
      });
      return;
    }
    if (UseWinograd4x4Fast() && H == 4 && W == 4) {
      if constexpr (!std::is_same_v<T, double>) {
        if (cur_b >= 128 && CEIL_DIV(cur_b, 128) <= 65535 &&
            CEIL_DIV(C, 2) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 128)),
                          static_cast<unsigned int>(CEIL_DIV(C, 2)));
          WinogradF4x3OutputTransform4x4Kernel<T, 128, Accum>
              <<<grid, kBlock, 0, stream>>>(m_ptr, b_ptr, y_ptr,
                                            static_cast<int32_t>(cur_b),
                                            static_cast<int32_t>(C), p_sub_div,
                                            p_sub_shift, plane_stride);
          return;
        }
        if (cur_b >= 64 && CEIL_DIV(cur_b, 64) <= 65535 &&
            CEIL_DIV(C, 4) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 64)),
                          static_cast<unsigned int>(CEIL_DIV(C, 4)));
          WinogradF4x3OutputTransform4x4Kernel<T, 64, Accum>
              <<<grid, kBlock, 0, stream>>>(m_ptr, b_ptr, y_ptr,
                                            static_cast<int32_t>(cur_b),
                                            static_cast<int32_t>(C), p_sub_div,
                                            p_sub_shift, plane_stride);
          return;
        }
        if (CEIL_DIV(cur_b, 32) <= 65535 && CEIL_DIV(C, 8) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 32)),
                          static_cast<unsigned int>(CEIL_DIV(C, 8)));
          WinogradF4x3OutputTransform4x4Kernel<T, 32, Accum>
              <<<grid, kBlock, 0, stream>>>(m_ptr, b_ptr, y_ptr,
                                            static_cast<int32_t>(cur_b),
                                            static_cast<int32_t>(C), p_sub_div,
                                            p_sub_shift, plane_stride);
          return;
        }
      }
    }
  }
  WinogradF4x3OutputTransformKernel<T, Accum>
      <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
          m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
          static_cast<int32_t>(C), static_cast<int32_t>(H),
          static_cast<int32_t>(W), tw_div, tiles_div, p_sub_div, plane_stride);
}

template <typename T, bool Accum = false>
inline void LaunchWinogradF4x3OutputTransform(
    const T *m_ptr, const T *b_ptr, T *y_ptr, int64_t cur_b, int64_t C,
    int64_t H, int64_t W, const FastDivMod &tw_div, const FastDivMod &tiles_div,
    int64_t plane_stride, cudaStream_t stream) {
  const FastDivMod p_sub_div(cur_b * tiles_div.d);
  LaunchWinogradF4x3OutputTransformSplit<T, Accum>(
      m_ptr, b_ptr, y_ptr, cur_b, C, H, W, tw_div, tiles_div, p_sub_div,
      plane_stride, stream);
}

// V24-4B: Atomic-free per-block partials Conv2d epilogue -> BatchNorm2d stats.
// Eliminates standalone FusedBn1StatsOnly (MV2) / BnStatsOnly & WelfordPartial
// (R18) extra DRAM read passes with ZERO FP64 atomics and zero extra launches.
struct ConvBnStatsParams {
  void *partials;  // double2* for Winograd, float2* for Expand1x1
  int32_t *done_cnt;
  float *save_mean;
  float *save_invstd;
  float *running_mean;
  float *running_var;
  int64_t *num_batches_tracked;
  double inv_M;
  double inv_M_unbiased;
  float momentum;
  float eps;
  int32_t total_blocks_per_c;
  int32_t chunk_block_offset;
};

struct ConvBnStatsScratch {
  void *partials = nullptr;
  int32_t *done_cnt = nullptr;
};

inline ConvBnStatsScratch GetConvBnStatsScratch(const Device &device, int64_t C,
                                                size_t partials_bytes,
                                                cudaStream_t stream) {
  struct Slot {
    void *partials = nullptr;
    size_t partials_cap = 0;
    int32_t *done_cnt = nullptr;
    int64_t cnt_cap = 0;
  };
  static std::mutex mu;
  static std::unordered_map<int, Slot> slots;
  std::lock_guard<std::mutex> lock(mu);
  Slot &slot = slots[device.index()];
  if (partials_bytes > slot.partials_cap) {
    const size_t new_cap =
        std::max<size_t>(partials_bytes, static_cast<size_t>(4ULL << 20));
    if (slot.partials != nullptr) {
      cudaFree(slot.partials);
      slot.partials = nullptr;
    }
    CUDA_CHECK(cudaMalloc(&slot.partials, new_cap));
    slot.partials_cap = new_cap;
  }
  if (C > slot.cnt_cap) {
    const int64_t new_cap = std::max<int64_t>(C, 2048);
    if (slot.done_cnt != nullptr) {
      cudaFree(slot.done_cnt);
      slot.done_cnt = nullptr;
    }
    CUDA_CHECK(cudaMalloc(&slot.done_cnt,
                          static_cast<size_t>(new_cap) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemsetAsync(slot.done_cnt, 0,
                               static_cast<size_t>(new_cap) * sizeof(int32_t),
                               stream));
    slot.cnt_cap = new_cap;
  }
  return {slot.partials, slot.done_cnt};
}

__device__ __forceinline__ void FinalizeConvBnStatsChannel(
    const ConvBnStatsParams &bp, int32_t c, double d_sum, double d_sq) {
  const double mean_d = d_sum * bp.inv_M;
  const double m2 = fmax(0.0, d_sq - d_sum * mean_d);
  const float mean = static_cast<float>(mean_d);
  const float var = static_cast<float>(m2 * bp.inv_M);
  const float invstd = 1.0f / sqrtf(var + bp.eps);
  bp.save_mean[c] = mean;
  bp.save_invstd[c] = invstd;
  if (bp.running_mean != nullptr && bp.running_var != nullptr) {
    const float unbiased_var = static_cast<float>(m2 * bp.inv_M_unbiased);
    bp.running_mean[c] =
        (1.0f - bp.momentum) * bp.running_mean[c] + bp.momentum * mean;
    bp.running_var[c] =
        (1.0f - bp.momentum) * bp.running_var[c] + bp.momentum * unbiased_var;
  }
  if (c == 0 && bp.num_batches_tracked != nullptr) {
    *bp.num_batches_tracked += 1;
  }
}

__global__ __launch_bounds__(256) void FinalizeConvBnStatsFromPartialsKernel(
    ConvBnStatsParams bp, int32_t C) {
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const float2 *p_row = static_cast<const float2 *>(bp.partials) +
                        static_cast<int64_t>(c) * bp.total_blocks_per_c;
  double d_sum = 0.0;
  double d_sq = 0.0;
  for (int32_t i = tid; i < bp.total_blocks_per_c; i += 256) {
    const float2 v = p_row[i];
    d_sum += static_cast<double>(v.x);
    d_sq += static_cast<double>(v.y);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    d_sum += __shfl_down_sync(0xffffffffU, d_sum, off);
    d_sq += __shfl_down_sync(0xffffffffU, d_sq, off);
  }
  __shared__ double s_sum[8];
  __shared__ double s_sq[8];
  if (lane == 0) {
    s_sum[warp] = d_sum;
    s_sq[warp] = d_sq;
  }
  __syncthreads();
  if (tid == 0) {
    double tot_s = 0.0;
    double tot_q = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot_s += s_sum[w];
      tot_q += s_sq[w];
    }
    FinalizeConvBnStatsChannel(bp, c, tot_s, tot_q);
  }
}

__device__ __forceinline__ void CommitConvBnStatsPartialF2(
    const ConvBnStatsParams &bp, int32_t c, int32_t block_slot, float local_sum,
    float local_sq) {
  if (bp.total_blocks_per_c == 1) {
    FinalizeConvBnStatsChannel(bp, c, static_cast<double>(local_sum),
                               static_cast<double>(local_sq));
    return;
  }
  auto *p_f2 = static_cast<float2 *>(bp.partials);
  float2 *p_row = p_f2 + static_cast<int64_t>(c) * bp.total_blocks_per_c;
  p_row[block_slot] = make_float2(local_sum, local_sq);
  __threadfence();
  const int32_t prev = atomicAdd(bp.done_cnt + c, 1);
  if (prev == bp.total_blocks_per_c - 1) {
    atomicExch(bp.done_cnt + c, 0);
    float f_sum = 0.0f;
    float f_sq = 0.0f;
    for (int32_t i = 0; i < bp.total_blocks_per_c; ++i) {
      const float2 v = __ldcg(p_row + i);
      f_sum += v.x;
      f_sq += v.y;
    }
    FinalizeConvBnStatsChannel(bp, c, static_cast<double>(f_sum),
                               static_cast<double>(f_sq));
  }
}

template <int SIDE, typename T, bool UseLdcs = false>
__global__
__launch_bounds__(256) void WinogradF4x3OutputTransformFastBnStatsKernel(
    const T *__restrict__ m_ptr, const T *__restrict__ b_ptr,
    T *__restrict__ y_ptr, int32_t B_c, int32_t C, FastDivMod p_sub_div,
    int32_t p_sub_shift, int64_t plane_stride, ConvBnStatsParams bp) {
  static_assert(SIDE == 32 || SIDE == 16 || SIDE == 8,
                "Supported SIDE values are 32, 16, 8");
  using Vec4 = AlignedConvVec<T, 4>;
  constexpr int kTileW = SIDE / 4;
  constexpr int kTilesPerImg = kTileW * kTileW;
  constexpr int kTileShift = (SIDE == 32) ? 6 : (SIDE == 16 ? 4 : 2);
  constexpr int kTwShift = (SIDE == 32) ? 3 : (SIDE == 16 ? 2 : 1);
  constexpr int kHW = SIDE * SIDE;

  __shared__ float s_red[16];
  __shared__ int32_t s_is_last;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp_id = tid >> 5;
  const int32_t P = B_c * kTilesPerImg;
  const int32_t P_sub = p_sub_div.d;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * 256 + tid;
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * 256;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const float bias_val = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const int64_t c_in_off = static_cast<int64_t>(c) * P_sub;
    float t_sum = 0.0f;
    float t_sq = 0.0f;
    for (int32_t p = p0; p < P; p += p_stride) {
      const int32_t b = p >> kTileShift;
      const int32_t tile_idx = p & (kTilesPerImg - 1);
      const int32_t th = tile_idx >> kTwShift;
      const int32_t tw = tile_idx & (kTileW - 1);
      int32_t split_idx = 0;
      int32_t p_local = p;
      if (P_sub < P) {
        if (p_sub_shift >= 0) {
          split_idx = p >> p_sub_shift;
          p_local = p & ((1 << p_sub_shift) - 1);
        } else {
          p_sub_div.DivMod(p, split_idx, p_local);
        }
      }

      const T *src_base =
          m_ptr + static_cast<int64_t>(split_idx) * (36 * plane_stride) +
          c_in_off + p_local;
      float t[4][6];
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const float m0 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(0 * 6 + j) * plane_stride));
        const float m1 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(1 * 6 + j) * plane_stride));
        const float m2 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(2 * 6 + j) * plane_stride));
        const float m3 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(3 * 6 + j) * plane_stride));
        const float m4 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(4 * 6 + j) * plane_stride));
        const float m5 = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
            src_base + static_cast<int64_t>(5 * 6 + j) * plane_stride));
        const float s12 = m1 + m2;
        const float d12 = m1 - m2;
        const float s34 = m3 + m4;
        const float d34 = m3 - m4;
        t[0][j] = m0 + s12 + s34;
        t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
        t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
        t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
      }

      T *y_bc = y_ptr + (static_cast<int64_t>(b) * C + c) * kHW;
      const int32_t oh0 = th * 4;
      const int32_t ow0 = tw * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float s12 = t[i][1] + t[i][2];
        const float d12 = t[i][1] - t[i][2];
        const float s34 = t[i][3] + t[i][4];
        const float d34 = t[i][3] - t[i][4];
        const float fy0 = t[i][0] + s12 + s34 + bias_val;
        const float fy1 = fmaf(0.75f, d12, 1.5f * d34) + bias_val;
        const float fy2 = fmaf(0.5625f, s12, 2.25f * s34) + bias_val;
        const float fy3 =
            fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])) + bias_val;
        T *dst_row = y_bc + (oh0 + i) * SIDE + ow0;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          __nv_bfloat162 out2[2];
          out2[0] = __float22bfloat162_rn(make_float2(fy0, fy1));
          out2[1] = __float22bfloat162_rn(make_float2(fy2, fy3));
          *reinterpret_cast<uint2 *>(dst_row) =
              *reinterpret_cast<const uint2 *>(out2);
          const float2 q0 = __bfloat1622float2(out2[0]);
          const float2 q1 = __bfloat1622float2(out2[1]);
          t_sum += (q0.x + q0.y) + (q1.x + q1.y);
          t_sq =
              fmaf(q0.x, q0.x,
                   fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, fmaf(q1.y, q1.y, t_sq))));
        } else {
          Vec4 out{{common::cuda::Cast<T>(fy0), common::cuda::Cast<T>(fy1),
                    common::cuda::Cast<T>(fy2), common::cuda::Cast<T>(fy3)}};
          *reinterpret_cast<Vec4 *>(dst_row) = out;
          t_sum += (fy0 + fy1) + (fy2 + fy3);
          t_sq = fmaf(fy0, fy0,
                      fmaf(fy1, fy1, fmaf(fy2, fy2, fmaf(fy3, fy3, t_sq))));
        }
      }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      t_sum += __shfl_down_sync(0xffffffffU, t_sum, off);
      t_sq += __shfl_down_sync(0xffffffffU, t_sq, off);
    }
    if (lane == 0) {
      s_red[warp_id] = t_sum;
      s_red[8 + warp_id] = t_sq;
    }
    __syncthreads();
    if (tid == 0) {
      float b_sum = 0.0f;
      float b_sq = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        b_sum += s_red[w];
        b_sq += s_red[8 + w];
      }
      if (bp.total_blocks_per_c == 1) {
        FinalizeConvBnStatsChannel(bp, c, static_cast<double>(b_sum),
                                   static_cast<double>(b_sq));
        s_is_last = 0;
      } else {
        auto *p_f2 = static_cast<float2 *>(bp.partials);
        p_f2[static_cast<int64_t>(c) * bp.total_blocks_per_c +
             bp.chunk_block_offset + static_cast<int32_t>(blockIdx.x)] =
            make_float2(b_sum, b_sq);
        __threadfence();
        const int32_t prev = atomicAdd(bp.done_cnt + c, 1);
        s_is_last = (prev == bp.total_blocks_per_c - 1) ? 1 : 0;
        if (s_is_last) {
          atomicExch(bp.done_cnt + c, 0);
        }
      }
    }
    __syncthreads();
    if (s_is_last && tid < 32) {
      const float2 *p_row = static_cast<const float2 *>(bp.partials) +
                            static_cast<int64_t>(c) * bp.total_blocks_per_c;
      float ps = 0.0f;
      float pq = 0.0f;
      for (int32_t i = tid; i < bp.total_blocks_per_c; i += 32) {
        const float2 v = __ldcg(p_row + i);
        ps += v.x;
        pq += v.y;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        ps += __shfl_down_sync(0xffffffffU, ps, off);
        pq += __shfl_down_sync(0xffffffffU, pq, off);
      }
      if (tid == 0) {
        FinalizeConvBnStatsChannel(bp, c, static_cast<double>(ps),
                                   static_cast<double>(pq));
      }
    }
    if (c + static_cast<int32_t>(gridDim.y) < C) {
      __syncthreads();
    }
  }
}

template <typename T, int B_TILE>
__global__
__launch_bounds__(256) void WinogradF4x3OutputTransform4x4BnStatsKernel(
    const T *__restrict__ m_ptr, const T *__restrict__ b_ptr,
    T *__restrict__ y_ptr, int32_t B_c, int32_t C, FastDivMod p_sub_div,
    int32_t p_sub_shift, int64_t plane_stride, ConvBnStatsParams bp) {
  static_assert(B_TILE == 128 || B_TILE == 64 || B_TILE == 32,
                "Supported B_TILE values are 128, 64, 32");
  constexpr int kBShift = (B_TILE == 128) ? 7 : (B_TILE == 64 ? 6 : 5);
  constexpr int kCTile = 256 / B_TILE;
  constexpr int kWarpsPerC = B_TILE / 32;
  __shared__ float s_sum[kCTile][kWarpsPerC];
  __shared__ float s_sq[kCTile][kWarpsPerC];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lb = tid & (B_TILE - 1);
  const int32_t lc = tid >> kBShift;
  const int32_t lane = tid & 31;
  const int32_t w_in_c = lb >> 5;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * B_TILE + lb;
  const int32_t c = static_cast<int32_t>(blockIdx.y) * kCTile + lc;

  float t_sum = 0.0f;
  float t_sq = 0.0f;
  if (b < B_c && c < C) {
    const float bias_val = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const int32_t P_sub = p_sub_div.d;
    int32_t split_idx = 0;
    int32_t p_local = b;
    if (P_sub < B_c) {
      if (p_sub_shift >= 0) {
        split_idx = b >> p_sub_shift;
        p_local = b & ((1 << p_sub_shift) - 1);
      } else {
        p_sub_div.DivMod(b, split_idx, p_local);
      }
    }

    const T *src_base = m_ptr +
                        static_cast<int64_t>(split_idx) * (36 * plane_stride) +
                        static_cast<int64_t>(c) * P_sub + p_local;
    float t[4][6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const float m0 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride]);
      const float m1 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride]);
      const float m2 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride]);
      const float m3 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride]);
      const float m4 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride]);
      const float m5 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride]);
      const float s12 = m1 + m2;
      const float d12 = m1 - m2;
      const float s34 = m3 + m4;
      const float d34 = m3 - m4;
      t[0][j] = m0 + s12 + s34;
      t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
      t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
      t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
    }

    T *y_bc = y_ptr + (static_cast<int64_t>(b) * C + c) * 16;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      __nv_bfloat162 out2[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float s12 = t[i][1] + t[i][2];
        const float d12 = t[i][1] - t[i][2];
        const float s34 = t[i][3] + t[i][4];
        const float d34 = t[i][3] - t[i][4];
        const float fy0 = t[i][0] + s12 + s34 + bias_val;
        const float fy1 = fmaf(0.75f, d12, 1.5f * d34) + bias_val;
        const float fy2 = fmaf(0.5625f, s12, 2.25f * s34) + bias_val;
        const float fy3 =
            fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])) + bias_val;
        out2[i * 2 + 0] = __float22bfloat162_rn(make_float2(fy0, fy1));
        out2[i * 2 + 1] = __float22bfloat162_rn(make_float2(fy2, fy3));
        const float2 q0 = __bfloat1622float2(out2[i * 2 + 0]);
        const float2 q1 = __bfloat1622float2(out2[i * 2 + 1]);
        t_sum += (q0.x + q0.y) + (q1.x + q1.y);
        t_sq = fmaf(q0.x, q0.x,
                    fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, fmaf(q1.y, q1.y, t_sq))));
      }
      *reinterpret_cast<uint4 *>(y_bc) = *reinterpret_cast<const uint4 *>(out2);
      *reinterpret_cast<uint4 *>(y_bc + 8) =
          *reinterpret_cast<const uint4 *>(out2 + 4);
    } else {
      using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float s12 = t[i][1] + t[i][2];
        const float d12 = t[i][1] - t[i][2];
        const float s34 = t[i][3] + t[i][4];
        const float d34 = t[i][3] - t[i][4];
        const float fy0 = t[i][0] + s12 + s34 + bias_val;
        const float fy1 = fmaf(0.75f, d12, 1.5f * d34) + bias_val;
        const float fy2 = fmaf(0.5625f, s12, 2.25f * s34) + bias_val;
        const float fy3 =
            fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])) + bias_val;
        Vec4 out{{common::cuda::Cast<T>(fy0), common::cuda::Cast<T>(fy1),
                  common::cuda::Cast<T>(fy2), common::cuda::Cast<T>(fy3)}};
        *reinterpret_cast<Vec4 *>(y_bc + i * 4) = out;
        t_sum += (fy0 + fy1) + (fy2 + fy3);
        t_sq = fmaf(fy0, fy0,
                    fmaf(fy1, fy1, fmaf(fy2, fy2, fmaf(fy3, fy3, t_sq))));
      }
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    t_sum += __shfl_down_sync(0xffffffffU, t_sum, off);
    t_sq += __shfl_down_sync(0xffffffffU, t_sq, off);
  }
  if constexpr (kWarpsPerC == 1) {
    if (lane == 0 && c < C) {
      CommitConvBnStatsPartialF2(
          bp, c, bp.chunk_block_offset + static_cast<int32_t>(blockIdx.x),
          t_sum, t_sq);
    }
  } else {
    if (lane == 0) {
      s_sum[lc][w_in_c] = t_sum;
      s_sq[lc][w_in_c] = t_sq;
    }
    __syncthreads();
    if (lb == 0 && c < C) {
      float b_sum = 0.0f;
      float b_sq = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarpsPerC; ++w) {
        b_sum += s_sum[lc][w];
        b_sq += s_sq[lc][w];
      }
      CommitConvBnStatsPartialF2(
          bp, c, bp.chunk_block_offset + static_cast<int32_t>(blockIdx.x),
          b_sum, b_sq);
    }
  }
}

inline int32_t ComputeWinoOutBlocksPerC(int64_t cur_b, int64_t C, int64_t H) {
  if (H == 32 || H == 16 || H == 8) {
    const int64_t tiles = (H / 4) * (H / 4);
    const int64_t P = cur_b * tiles;
    return static_cast<int32_t>(std::min<int64_t>(CEIL_DIV(P, 256), 65535));
  }
  if (H == 4) {
    if (cur_b >= 128 && CEIL_DIV(cur_b, 128) <= 65535 &&
        CEIL_DIV(C, 2) <= 65535) {
      return static_cast<int32_t>(CEIL_DIV(cur_b, 128));
    }
    if (cur_b >= 64 && CEIL_DIV(cur_b, 64) <= 65535 &&
        CEIL_DIV(C, 4) <= 65535) {
      return static_cast<int32_t>(CEIL_DIV(cur_b, 64));
    }
    return static_cast<int32_t>(CEIL_DIV(cur_b, 32));
  }
  return 0;
}

template <typename T>
inline void LaunchWinogradF4x3OutputTransformSplitBnStats(
    const T *m_ptr, const T *b_ptr, T *y_ptr, int64_t cur_b, int64_t C,
    int64_t H, int64_t W, const FastDivMod &tiles_div,
    const FastDivMod &p_sub_div, int64_t plane_stride,
    const ConvBnStatsParams &bp, cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  const int64_t P = cur_b * tiles_div.d;
  const int32_t p_sub_shift = ExactLog2OrNeg1(p_sub_div.d);
  const bool use_ldcs = UseWinoLdcs();
  if (H == 32 && W == 32) {
    DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
      WinogradF4x3OutputTransformFastBnStatsKernel<32, T, UseLdcs>
          <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
              m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
              static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride,
              bp);
    });
    return;
  }
  if (H == 16 && W == 16) {
    DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
      WinogradF4x3OutputTransformFastBnStatsKernel<16, T, UseLdcs>
          <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
              m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
              static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride,
              bp);
    });
    return;
  }
  if (H == 8 && W == 8) {
    DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
      WinogradF4x3OutputTransformFastBnStatsKernel<8, T, UseLdcs>
          <<<Make2DGrid(P, C, kBlock), kBlock, 0, stream>>>(
              m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
              static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride,
              bp);
    });
    return;
  }
  // H == 4 && W == 4
  if constexpr (!std::is_same_v<T, double>) {
    if (cur_b >= 128 && CEIL_DIV(cur_b, 128) <= 65535 &&
        CEIL_DIV(C, 2) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 128)),
                      static_cast<unsigned int>(CEIL_DIV(C, 2)));
      WinogradF4x3OutputTransform4x4BnStatsKernel<T, 128>
          <<<grid, kBlock, 0, stream>>>(m_ptr, b_ptr, y_ptr,
                                        static_cast<int32_t>(cur_b),
                                        static_cast<int32_t>(C), p_sub_div,
                                        p_sub_shift, plane_stride, bp);
      return;
    }
    if (cur_b >= 64 && CEIL_DIV(cur_b, 64) <= 65535 &&
        CEIL_DIV(C, 4) <= 65535) {
      const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 64)),
                      static_cast<unsigned int>(CEIL_DIV(C, 4)));
      WinogradF4x3OutputTransform4x4BnStatsKernel<T, 64>
          <<<grid, kBlock, 0, stream>>>(m_ptr, b_ptr, y_ptr,
                                        static_cast<int32_t>(cur_b),
                                        static_cast<int32_t>(C), p_sub_div,
                                        p_sub_shift, plane_stride, bp);
      return;
    }
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 32)),
                    static_cast<unsigned int>(CEIL_DIV(C, 8)));
    WinogradF4x3OutputTransform4x4BnStatsKernel<T, 32>
        <<<grid, kBlock, 0, stream>>>(
            m_ptr, b_ptr, y_ptr, static_cast<int32_t>(cur_b),
            static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride, bp);
  }
}

template <int SIDE, typename T>
__global__
__launch_bounds__(256) void WinogradF4x3GradOutputTransformFastKernel(
    const T *__restrict__ dy_ptr, T *__restrict__ d_ptr, int32_t B_c,
    int32_t C_out, FastDivMod p_sub_div, int32_t p_sub_shift,
    int64_t plane_stride) {
  static_assert(SIDE == 32 || SIDE == 16 || SIDE == 8,
                "Supported SIDE values are 32, 16, 8");
  using Vec4 = AlignedConvVec<T, 4>;
  constexpr int kTileW = SIDE / 4;
  constexpr int kTilesPerImg = kTileW * kTileW;
  constexpr int kTileShift = (SIDE == 32) ? 6 : (SIDE == 16 ? 4 : 2);
  constexpr int kTwShift = (SIDE == 32) ? 3 : (SIDE == 16 ? 2 : 1);
  constexpr int kHW = SIDE * SIDE;

  const int32_t P = B_c * kTilesPerImg;
  const int32_t P_sub = p_sub_div.d;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                     static_cast<int32_t>(threadIdx.x);
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C_out;
       c += static_cast<int32_t>(gridDim.y)) {
    const int64_t c_out_off = static_cast<int64_t>(c) * P_sub;
    for (int32_t p = p0; p < P; p += p_stride) {
      const int32_t b = p >> kTileShift;
      const int32_t tile_idx = p & (kTilesPerImg - 1);
      const int32_t th = tile_idx >> kTwShift;
      const int32_t tw = tile_idx & (kTileW - 1);
      int32_t split_idx = 0;
      int32_t p_local = p;
      if (P_sub < P) {
        if (p_sub_shift >= 0) {
          split_idx = p >> p_sub_shift;
          p_local = p & ((1 << p_sub_shift) - 1);
        } else {
          p_sub_div.DivMod(p, split_idx, p_local);
        }
      }

      const T *dy_bc = dy_ptr + (static_cast<int64_t>(b) * C_out + c) * kHW;
      const int32_t oh0 = th * 4;
      const int32_t ow0 = tw * 4;
      float g[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const T *src_row = dy_bc + (oh0 + i) * SIDE + ow0;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          const uint2 raw = *reinterpret_cast<const uint2 *>(src_row);
          const __nv_bfloat162 *p2 =
              reinterpret_cast<const __nv_bfloat162 *>(&raw);
          const float2 f0 = __bfloat1622float2(p2[0]);
          const float2 f1 = __bfloat1622float2(p2[1]);
          g[i][0] = f0.x;
          g[i][1] = f0.y;
          g[i][2] = f1.x;
          g[i][3] = f1.y;
        } else {
          const Vec4 v = *reinterpret_cast<const Vec4 *>(src_row);
          g[i][0] = common::cuda::Cast<float>(v.val[0]);
          g[i][1] = common::cuda::Cast<float>(v.val[1]);
          g[i][2] = common::cuda::Cast<float>(v.val[2]);
          g[i][3] = common::cuda::Cast<float>(v.val[3]);
        }
      }

      float t[6][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g0 = g[0][j];
        const float g1 = g[1][j];
        const float g2 = g[2][j];
        const float g3 = g[3][j];
        const float e1 = fmaf(0.5625f, g2, g0);
        const float o1 = fmaf(0.75f, g1, 0.421875f * g3);
        const float e2 = fmaf(2.25f, g2, g0);
        const float o2 = fmaf(1.5f, g1, 3.375f * g3);
        t[0][j] = g0;
        t[1][j] = e1 + o1;
        t[2][j] = e1 - o1;
        t[3][j] = e2 + o2;
        t[4][j] = e2 - o2;
        t[5][j] = g3;
      }

      T *dst_base = d_ptr +
                    static_cast<int64_t>(split_idx) * (36 * plane_stride) +
                    c_out_off + p_local;
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const float r0 = t[i][0];
        const float r1 = t[i][1];
        const float r2 = t[i][2];
        const float r3 = t[i][3];
        const float e1 = fmaf(0.5625f, r2, r0);
        const float o1 = fmaf(0.75f, r1, 0.421875f * r3);
        const float e2 = fmaf(2.25f, r2, r0);
        const float o2 = fmaf(1.5f, r1, 3.375f * r3);
        dst_base[static_cast<int64_t>(i * 6 + 0) * plane_stride] =
            common::cuda::Cast<T>(r0);
        dst_base[static_cast<int64_t>(i * 6 + 1) * plane_stride] =
            common::cuda::Cast<T>(e1 + o1);
        dst_base[static_cast<int64_t>(i * 6 + 2) * plane_stride] =
            common::cuda::Cast<T>(e1 - o1);
        dst_base[static_cast<int64_t>(i * 6 + 3) * plane_stride] =
            common::cuda::Cast<T>(e2 + o2);
        dst_base[static_cast<int64_t>(i * 6 + 4) * plane_stride] =
            common::cuda::Cast<T>(e2 - o2);
        dst_base[static_cast<int64_t>(i * 6 + 5) * plane_stride] =
            common::cuda::Cast<T>(r3);
      }
    }
  }
}

template <typename T, int B_TILE>
__global__ __launch_bounds__(256) void WinogradF4x3GradOutputTransform4x4Kernel(
    const T *__restrict__ dy_ptr, T *__restrict__ d_ptr, int32_t B_c,
    int32_t C_out, FastDivMod p_sub_div, int32_t p_sub_shift,
    int64_t plane_stride) {
  static_assert(B_TILE == 128 || B_TILE == 64 || B_TILE == 32,
                "Supported B_TILE values are 128, 64, 32");
  constexpr int kBShift = (B_TILE == 128) ? 7 : (B_TILE == 64 ? 6 : 5);
  constexpr int kCTile = 256 / B_TILE;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lb = tid & (B_TILE - 1);
  const int32_t lc = tid >> kBShift;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * B_TILE + lb;
  const int32_t c = static_cast<int32_t>(blockIdx.y) * kCTile + lc;
  if (b >= B_c || c >= C_out) {
    return;
  }

  const T *dy_bc = dy_ptr + (static_cast<int64_t>(b) * C_out + c) * 16;
  float g[4][4];
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 raw0 = *reinterpret_cast<const uint4 *>(dy_bc);
    const uint4 raw1 = *reinterpret_cast<const uint4 *>(dy_bc + 8);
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
    g[0][0] = f00.x;
    g[0][1] = f00.y;
    g[0][2] = f01.x;
    g[0][3] = f01.y;
    g[1][0] = f10.x;
    g[1][1] = f10.y;
    g[1][2] = f11.x;
    g[1][3] = f11.y;
    g[2][0] = f20.x;
    g[2][1] = f20.y;
    g[2][2] = f21.x;
    g[2][3] = f21.y;
    g[3][0] = f30.x;
    g[3][1] = f30.y;
    g[3][2] = f31.x;
    g[3][3] = f31.y;
  } else {
    using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const Vec4 v = *reinterpret_cast<const Vec4 *>(dy_bc + i * 4);
      g[i][0] = common::cuda::Cast<float>(v.val[0]);
      g[i][1] = common::cuda::Cast<float>(v.val[1]);
      g[i][2] = common::cuda::Cast<float>(v.val[2]);
      g[i][3] = common::cuda::Cast<float>(v.val[3]);
    }
  }

  float t[6][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g0 = g[0][j];
    const float g1 = g[1][j];
    const float g2 = g[2][j];
    const float g3 = g[3][j];
    const float e1 = fmaf(0.5625f, g2, g0);
    const float o1 = fmaf(0.75f, g1, 0.421875f * g3);
    const float e2 = fmaf(2.25f, g2, g0);
    const float o2 = fmaf(1.5f, g1, 3.375f * g3);
    t[0][j] = g0;
    t[1][j] = e1 + o1;
    t[2][j] = e1 - o1;
    t[3][j] = e2 + o2;
    t[4][j] = e2 - o2;
    t[5][j] = g3;
  }

  const int32_t P_sub = p_sub_div.d;
  int32_t split_idx = 0;
  int32_t p_local = b;
  if (P_sub < B_c) {
    if (p_sub_shift >= 0) {
      split_idx = b >> p_sub_shift;
      p_local = b & ((1 << p_sub_shift) - 1);
    } else {
      p_sub_div.DivMod(b, split_idx, p_local);
    }
  }

  T *dst_base = d_ptr + static_cast<int64_t>(split_idx) * (36 * plane_stride) +
                static_cast<int64_t>(c) * P_sub + p_local;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const float r0 = t[i][0];
    const float r1 = t[i][1];
    const float r2 = t[i][2];
    const float r3 = t[i][3];
    const float e1 = fmaf(0.5625f, r2, r0);
    const float o1 = fmaf(0.75f, r1, 0.421875f * r3);
    const float e2 = fmaf(2.25f, r2, r0);
    const float o2 = fmaf(1.5f, r1, 3.375f * r3);
    dst_base[static_cast<int64_t>(i * 6 + 0) * plane_stride] =
        common::cuda::Cast<T>(r0);
    dst_base[static_cast<int64_t>(i * 6 + 1) * plane_stride] =
        common::cuda::Cast<T>(e1 + o1);
    dst_base[static_cast<int64_t>(i * 6 + 2) * plane_stride] =
        common::cuda::Cast<T>(e1 - o1);
    dst_base[static_cast<int64_t>(i * 6 + 3) * plane_stride] =
        common::cuda::Cast<T>(e2 + o2);
    dst_base[static_cast<int64_t>(i * 6 + 4) * plane_stride] =
        common::cuda::Cast<T>(e2 - o2);
    dst_base[static_cast<int64_t>(i * 6 + 5) * plane_stride] =
        common::cuda::Cast<T>(r3);
  }
}

template <typename T>
inline void LaunchWinogradF4x3GradOutputTransform(
    const T *dy_ptr, T *d_ptr, int64_t cur_b, int64_t C_out, int64_t H,
    int64_t W, const FastDivMod &tw_div, const FastDivMod &tiles_div,
    const FastDivMod &p_sub_div, int64_t plane_stride, cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  const int64_t P = cur_b * tiles_div.d;
  const int32_t p_sub_shift = ExactLog2OrNeg1(p_sub_div.d);
  if (Is16ByteAligned(dy_ptr)) {
    if (H == 32 && W == 32) {
      WinogradF4x3GradOutputTransformFastKernel<32, T>
          <<<Make2DGrid(P, C_out, kBlock), kBlock, 0, stream>>>(
              dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
              static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
              plane_stride);
      return;
    }
    if (H == 16 && W == 16) {
      WinogradF4x3GradOutputTransformFastKernel<16, T>
          <<<Make2DGrid(P, C_out, kBlock), kBlock, 0, stream>>>(
              dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
              static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
              plane_stride);
      return;
    }
    if (H == 8 && W == 8) {
      WinogradF4x3GradOutputTransformFastKernel<8, T>
          <<<Make2DGrid(P, C_out, kBlock), kBlock, 0, stream>>>(
              dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
              static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
              plane_stride);
      return;
    }
    if (UseWinograd4x4Fast() && H == 4 && W == 4) {
      if constexpr (!std::is_same_v<T, double>) {
        if (cur_b >= 128 && CEIL_DIV(cur_b, 128) <= 65535 &&
            CEIL_DIV(C_out, 2) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 128)),
                          static_cast<unsigned int>(CEIL_DIV(C_out, 2)));
          WinogradF4x3GradOutputTransform4x4Kernel<T, 128>
              <<<grid, kBlock, 0, stream>>>(
                  dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                  static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                  plane_stride);
          return;
        }
        if (cur_b >= 64 && CEIL_DIV(cur_b, 64) <= 65535 &&
            CEIL_DIV(C_out, 4) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 64)),
                          static_cast<unsigned int>(CEIL_DIV(C_out, 4)));
          WinogradF4x3GradOutputTransform4x4Kernel<T, 64>
              <<<grid, kBlock, 0, stream>>>(
                  dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                  static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                  plane_stride);
          return;
        }
        if (CEIL_DIV(cur_b, 32) <= 65535 && CEIL_DIV(C_out, 8) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 32)),
                          static_cast<unsigned int>(CEIL_DIV(C_out, 8)));
          WinogradF4x3GradOutputTransform4x4Kernel<T, 32>
              <<<grid, kBlock, 0, stream>>>(
                  dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                  static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                  plane_stride);
          return;
        }
      }
    }
  }
  WinogradF4x3GradOutputTransformKernel<T>
      <<<Make2DGrid(P, C_out, kBlock), kBlock, 0, stream>>>(
          dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
          static_cast<int32_t>(C_out), static_cast<int32_t>(H),
          static_cast<int32_t>(W), tw_div, tiles_div, p_sub_div, plane_stride);
}

inline bool UseWinogradDualDy() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_WINO_DUAL_DY");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

inline int GetV26Sm120LbMask() {
  static const int mask = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V26_SM120_LB");
    return env != nullptr ? std::atoi(env) : 3;  // V26-6A/6B locked
  }();
  return mask;
}

template <int SIDE, typename T, bool UseLdcs, bool Bf16Smem>
__device__ __forceinline__ void WinogradF4x3DualGradOutputTransformSharedBody(
    const T *__restrict__ dy_ptr, T *__restrict__ v_dy_ptr,
    T *__restrict__ d_ptr, int32_t B_c, int32_t C_out, FastDivMod p_sub_div,
    int32_t p_sub_shift, int64_t v_dy_plane, int64_t d_plane) {
  static_assert(SIDE == 32 || SIDE == 16 || SIDE == 8,
                "Supported SIDE values are 32, 16, 8");
  constexpr bool kBf16Smem = Bf16Smem && std::is_same_v<T, __nv_bfloat16>;
  constexpr int kPadH = SIDE + 2;
  constexpr int kPadW = kBf16Smem ? (SIDE + 6) : (SIDE + 3);
  constexpr int kTileW = SIDE / 4;
  constexpr int kTilesPerImg = kTileW * kTileW;
  constexpr int kImgsPerBlk = 256 / kTilesPerImg;
  constexpr int kHW = SIDE * SIDE;
  constexpr int kTileShift = (SIDE == 32) ? 6 : (SIDE == 16 ? 4 : 2);
  constexpr int kTwShift = (SIDE == 32) ? 3 : (SIDE == 16 ? 2 : 1);
  using SmemT = std::conditional_t<kBf16Smem, uint16_t, float>;
  __shared__ __align__(16) SmemT smem[kImgsPerBlk][kPadH][kPadW];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kImgsPerBlk;
  if (c >= C_out || b_base >= B_c) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  constexpr int kBorderTB = kImgsPerBlk * kPadH;
  for (int32_t i = tid; i < kBorderTB; i += 256) {
    const int32_t im = i / kPadH;
    const int32_t col = i - im * kPadH;
    if constexpr (kBf16Smem) {
      smem[im][0][col + 1] = 0U;
      smem[im][kPadH - 1][col + 1] = 0U;
    } else {
      smem[im][0][col] = 0.0f;
      smem[im][kPadH - 1][col] = 0.0f;
    }
  }
  constexpr int kBorderLR = kImgsPerBlk * SIDE;
  for (int32_t i = tid; i < kBorderLR; i += 256) {
    const int32_t im = i / SIDE;
    const int32_t row = (i - im * SIDE) + 1;
    if constexpr (kBf16Smem) {
      smem[im][row][1] = 0U;
      smem[im][row][SIDE + 2] = 0U;
    } else {
      smem[im][row][0] = 0.0f;
      smem[im][row][SIDE + 1] = 0.0f;
    }
  }

  if constexpr (sizeof(T) == 2) {
    using Vec8 = AlignedConvVec<T, 8>;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int32_t vec_id = tid + r * 256;
      int32_t im, y, x8;
      if constexpr (SIDE == 32) {
        im = vec_id >> 7;
        const int32_t rem = vec_id & 127;
        y = rem >> 2;
        x8 = (rem & 3) << 3;
      } else if constexpr (SIDE == 16) {
        im = vec_id >> 5;
        const int32_t rem = vec_id & 31;
        y = rem >> 1;
        x8 = (rem & 1) << 3;
      } else {
        im = vec_id >> 3;
        y = vec_id & 7;
        x8 = 0;
      }
      const int32_t b = b_base + im;
      if (b < B_c) {
        const T *src = dy_ptr + (static_cast<int64_t>(b) * C_out + c) * kHW +
                       y * SIDE + x8;
        if constexpr (kBf16Smem) {
          const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
          const uint4 raw = UseLdcs ? __ldcs(src4) : *src4;
          uint32_t *dst32 =
              reinterpret_cast<uint32_t *>(&smem[im][y + 1][x8 + 2]);
          dst32[0] = raw.x;
          dst32[1] = raw.y;
          dst32[2] = raw.z;
          dst32[3] = raw.w;
        } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
          const uint4 raw = UseLdcs ? __ldcs(src4) : *src4;
          const __nv_bfloat162 *in2 =
              reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 f2 = __bfloat1622float2(in2[k]);
            smem[im][y + 1][x8 + 1 + k * 2] = f2.x;
            smem[im][y + 1][x8 + 2 + k * 2] = f2.y;
          }
        } else {
          const Vec8 v = *reinterpret_cast<const Vec8 *>(src);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            smem[im][y + 1][x8 + 1 + k] = common::cuda::Cast<float>(v.val[k]);
          }
        }
      }
    }
  } else {
    using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int32_t vec_id = tid + r * 256;
      int32_t im, y, x4;
      if constexpr (SIDE == 32) {
        im = vec_id >> 8;
        const int32_t rem = vec_id & 255;
        y = rem >> 3;
        x4 = (rem & 7) << 2;
      } else if constexpr (SIDE == 16) {
        im = vec_id >> 6;
        const int32_t rem = vec_id & 63;
        y = rem >> 2;
        x4 = (rem & 3) << 2;
      } else {
        im = vec_id >> 4;
        const int32_t rem = vec_id & 15;
        y = rem >> 1;
        x4 = (rem & 1) << 2;
      }
      const int32_t b = b_base + im;
      if (b < B_c) {
        const T *src = dy_ptr + (static_cast<int64_t>(b) * C_out + c) * kHW +
                       y * SIDE + x4;
        const Vec4 v = LoadConvVec<UseLdcs, T, 4>(src);
        smem[im][y + 1][x4 + 1] = common::cuda::Cast<float>(v.val[0]);
        smem[im][y + 1][x4 + 2] = common::cuda::Cast<float>(v.val[1]);
        smem[im][y + 1][x4 + 3] = common::cuda::Cast<float>(v.val[2]);
        smem[im][y + 1][x4 + 4] = common::cuda::Cast<float>(v.val[3]);
      }
    }
  }
  __syncthreads();

  const int32_t img = tid >> kTileShift;
  const int32_t tile_idx = tid & (kTilesPerImg - 1);
  const int32_t b = b_base + img;
  if (b >= B_c) {
    return;
  }
  const int32_t th = tile_idx >> kTwShift;
  const int32_t tw = tile_idx & (kTileW - 1);
  const int32_t P = B_c * kTilesPerImg;
  const int32_t p = b * kTilesPerImg + tile_idx;

  // Pass 1: d_ptr = A * dY[4x4] * A^T (split_k layout for dW GEMM)
  {
    const int32_t P_sub = p_sub_div.d;
    int32_t split_idx = 0;
    int32_t p_local = p;
    if (P_sub < P) {
      if (p_sub_shift >= 0) {
        split_idx = p >> p_sub_shift;
        p_local = p & ((1 << p_sub_shift) - 1);
      } else {
        p_sub_div.DivMod(p, split_idx, p_local);
      }
    }
    float t[6][4];
    if constexpr (kBf16Smem) {
      float g[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(
            &smem[img][th * 4 + 1 + i][tw * 4 + 2]);
        const float2 f01 = __bfloat1622float2(p2[0]);
        const float2 f23 = __bfloat1622float2(p2[1]);
        g[i][0] = f01.x;
        g[i][1] = f01.y;
        g[i][2] = f23.x;
        g[i][3] = f23.y;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g0 = g[0][j];
        const float g1 = g[1][j];
        const float g2 = g[2][j];
        const float g3 = g[3][j];
        const float e1 = fmaf(0.5625f, g2, g0);
        const float o1 = fmaf(0.75f, g1, 0.421875f * g3);
        const float e2 = fmaf(2.25f, g2, g0);
        const float o2 = fmaf(1.5f, g1, 3.375f * g3);
        t[0][j] = g0;
        t[1][j] = e1 + o1;
        t[2][j] = e1 - o1;
        t[3][j] = e2 + o2;
        t[4][j] = e2 - o2;
        t[5][j] = g3;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g0 = smem[img][th * 4 + 1][tw * 4 + 1 + j];
        const float g1 = smem[img][th * 4 + 2][tw * 4 + 1 + j];
        const float g2 = smem[img][th * 4 + 3][tw * 4 + 1 + j];
        const float g3 = smem[img][th * 4 + 4][tw * 4 + 1 + j];
        const float e1 = fmaf(0.5625f, g2, g0);
        const float o1 = fmaf(0.75f, g1, 0.421875f * g3);
        const float e2 = fmaf(2.25f, g2, g0);
        const float o2 = fmaf(1.5f, g1, 3.375f * g3);
        t[0][j] = g0;
        t[1][j] = e1 + o1;
        t[2][j] = e1 - o1;
        t[3][j] = e2 + o2;
        t[4][j] = e2 - o2;
        t[5][j] = g3;
      }
    }
    T *dst_d = d_ptr + static_cast<int64_t>(split_idx) * (36 * d_plane) +
               static_cast<int64_t>(c) * P_sub + p_local;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const float r0 = t[i][0];
      const float r1 = t[i][1];
      const float r2 = t[i][2];
      const float r3 = t[i][3];
      const float e1 = fmaf(0.5625f, r2, r0);
      const float o1 = fmaf(0.75f, r1, 0.421875f * r3);
      const float e2 = fmaf(2.25f, r2, r0);
      const float o2 = fmaf(1.5f, r1, 3.375f * r3);
      dst_d[static_cast<int64_t>(i * 6 + 0) * d_plane] =
          common::cuda::Cast<T>(r0);
      dst_d[static_cast<int64_t>(i * 6 + 1) * d_plane] =
          common::cuda::Cast<T>(e1 + o1);
      dst_d[static_cast<int64_t>(i * 6 + 2) * d_plane] =
          common::cuda::Cast<T>(e1 - o1);
      dst_d[static_cast<int64_t>(i * 6 + 3) * d_plane] =
          common::cuda::Cast<T>(e2 + o2);
      dst_d[static_cast<int64_t>(i * 6 + 4) * d_plane] =
          common::cuda::Cast<T>(e2 - o2);
      dst_d[static_cast<int64_t>(i * 6 + 5) * d_plane] =
          common::cuda::Cast<T>(r3);
    }
  }

  // Pass 2: v_dy_ptr = B^T * dY[6x6] * B (split_k=1 layout for dX GEMM)
  {
    float d[6][6];
#pragma unroll
    for (int r = 0; r < 6; ++r) {
      if constexpr (kBf16Smem) {
        const uint16_t *rp = &smem[img][th * 4 + r][tw * 4 + 1];
        d[r][0] = __bfloat162float(__ushort_as_bfloat16(rp[0]));
        const __nv_bfloat162 *p2 =
            reinterpret_cast<const __nv_bfloat162 *>(rp + 1);
        const float2 f12 = __bfloat1622float2(p2[0]);
        const float2 f34 = __bfloat1622float2(p2[1]);
        d[r][1] = f12.x;
        d[r][2] = f12.y;
        d[r][3] = f34.x;
        d[r][4] = f34.y;
        d[r][5] = __bfloat162float(__ushort_as_bfloat16(rp[5]));
      } else {
#pragma unroll
        for (int s = 0; s < 6; ++s) {
          d[r][s] = smem[img][th * 4 + r][tw * 4 + s];
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const float d0 = d[0][j];
      const float d1 = d[1][j];
      const float d2 = d[2][j];
      const float d3 = d[3][j];
      const float d4 = d[4][j];
      const float d5 = d[5][j];
      const float e1 = fmaf(-2.25f, d2, d4);
      const float o1 = fmaf(0.75f, d3, -1.6875f * d1);
      const float e2 = fmaf(-0.5625f, d2, d4);
      const float o2 = fmaf(1.5f, d3, -0.84375f * d1);
      d[0][j] = fmaf(1.265625f, d0, fmaf(-2.8125f, d2, d4));
      d[1][j] = e1 + o1;
      d[2][j] = e1 - o1;
      d[3][j] = e2 + o2;
      d[4][j] = e2 - o2;
      d[5][j] = fmaf(1.265625f, d1, fmaf(-2.8125f, d3, d5));
    }
    T *dst_v = v_dy_ptr + static_cast<int64_t>(c) * P + p;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const float r0 = d[i][0];
      const float r1 = d[i][1];
      const float r2 = d[i][2];
      const float r3 = d[i][3];
      const float r4 = d[i][4];
      const float r5 = d[i][5];
      const float e1 = fmaf(-2.25f, r2, r4);
      const float o1 = fmaf(0.75f, r3, -1.6875f * r1);
      const float e2 = fmaf(-0.5625f, r2, r4);
      const float o2 = fmaf(1.5f, r3, -0.84375f * r1);
      dst_v[static_cast<int64_t>(i * 6 + 0) * v_dy_plane] =
          common::cuda::Cast<T>(fmaf(1.265625f, r0, fmaf(-2.8125f, r2, r4)));
      dst_v[static_cast<int64_t>(i * 6 + 1) * v_dy_plane] =
          common::cuda::Cast<T>(e1 + o1);
      dst_v[static_cast<int64_t>(i * 6 + 2) * v_dy_plane] =
          common::cuda::Cast<T>(e1 - o1);
      dst_v[static_cast<int64_t>(i * 6 + 3) * v_dy_plane] =
          common::cuda::Cast<T>(e2 + o2);
      dst_v[static_cast<int64_t>(i * 6 + 4) * v_dy_plane] =
          common::cuda::Cast<T>(e2 - o2);
      dst_v[static_cast<int64_t>(i * 6 + 5) * v_dy_plane] =
          common::cuda::Cast<T>(fmaf(1.265625f, r1, fmaf(-2.8125f, r3, r5)));
    }
  }
}

template <int SIDE, typename T, bool UseLdcs = false, bool Bf16Smem = false>
__global__
__launch_bounds__(256) void WinogradF4x3DualGradOutputTransformSharedKernel(
    const T *__restrict__ dy_ptr, T *__restrict__ v_dy_ptr,
    T *__restrict__ d_ptr, int32_t B_c, int32_t C_out, FastDivMod p_sub_div,
    int32_t p_sub_shift, int64_t v_dy_plane, int64_t d_plane) {
  WinogradF4x3DualGradOutputTransformSharedBody<SIDE, T, UseLdcs, Bf16Smem>(
      dy_ptr, v_dy_ptr, d_ptr, B_c, C_out, p_sub_div, p_sub_shift, v_dy_plane,
      d_plane);
}

template <int SIDE, bool UseLdcs>
__global__
__launch_bounds__(256, 4) void WinogradF4x3DualGradOutputTransformSharedLb4Bf16Kernel(
    const __nv_bfloat16 *__restrict__ dy_ptr,
    __nv_bfloat16 *__restrict__ v_dy_ptr, __nv_bfloat16 *__restrict__ d_ptr,
    int32_t B_c, int32_t C_out, FastDivMod p_sub_div, int32_t p_sub_shift,
    int64_t v_dy_plane, int64_t d_plane) {
  WinogradF4x3DualGradOutputTransformSharedBody<SIDE, __nv_bfloat16, UseLdcs,
                                                true>(
      dy_ptr, v_dy_ptr, d_ptr, B_c, C_out, p_sub_div, p_sub_shift, v_dy_plane,
      d_plane);
}

template <typename T, int B_TILE>
__global__
__launch_bounds__(256) void WinogradF4x3DualGradOutputTransform4x4Kernel(
    const T *__restrict__ dy_ptr, T *__restrict__ v_dy_ptr,
    T *__restrict__ d_ptr, int32_t B_c, int32_t C_out, FastDivMod p_sub_div,
    int32_t p_sub_shift, int64_t v_dy_plane, int64_t d_plane) {
  static_assert(B_TILE == 128 || B_TILE == 64 || B_TILE == 32,
                "Supported B_TILE values are 128, 64, 32");
  constexpr int kBShift = (B_TILE == 128) ? 7 : (B_TILE == 64 ? 6 : 5);
  constexpr int kCTile = 256 / B_TILE;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lb = tid & (B_TILE - 1);
  const int32_t lc = tid >> kBShift;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * B_TILE + lb;
  const int32_t c = static_cast<int32_t>(blockIdx.y) * kCTile + lc;
  if (b >= B_c || c >= C_out) {
    return;
  }

  const T *dy_bc = dy_ptr + (static_cast<int64_t>(b) * C_out + c) * 16;
  float g[4][4];
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 raw0 = *reinterpret_cast<const uint4 *>(dy_bc);
    const uint4 raw1 = *reinterpret_cast<const uint4 *>(dy_bc + 8);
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
    g[0][0] = f00.x;
    g[0][1] = f00.y;
    g[0][2] = f01.x;
    g[0][3] = f01.y;
    g[1][0] = f10.x;
    g[1][1] = f10.y;
    g[1][2] = f11.x;
    g[1][3] = f11.y;
    g[2][0] = f20.x;
    g[2][1] = f20.y;
    g[2][2] = f21.x;
    g[2][3] = f21.y;
    g[3][0] = f30.x;
    g[3][1] = f30.y;
    g[3][2] = f31.x;
    g[3][3] = f31.y;
  } else {
    using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const Vec4 v = *reinterpret_cast<const Vec4 *>(dy_bc + i * 4);
      g[i][0] = common::cuda::Cast<float>(v.val[0]);
      g[i][1] = common::cuda::Cast<float>(v.val[1]);
      g[i][2] = common::cuda::Cast<float>(v.val[2]);
      g[i][3] = common::cuda::Cast<float>(v.val[3]);
    }
  }

  // Pass 1: d_ptr = A * g * A^T
  {
    float t[6][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g0 = g[0][j];
      const float g1 = g[1][j];
      const float g2 = g[2][j];
      const float g3 = g[3][j];
      const float e1 = fmaf(0.5625f, g2, g0);
      const float o1 = fmaf(0.75f, g1, 0.421875f * g3);
      const float e2 = fmaf(2.25f, g2, g0);
      const float o2 = fmaf(1.5f, g1, 3.375f * g3);
      t[0][j] = g0;
      t[1][j] = e1 + o1;
      t[2][j] = e1 - o1;
      t[3][j] = e2 + o2;
      t[4][j] = e2 - o2;
      t[5][j] = g3;
    }
    const int32_t P_sub = p_sub_div.d;
    int32_t split_idx = 0;
    int32_t p_local = b;
    if (P_sub < B_c) {
      if (p_sub_shift >= 0) {
        split_idx = b >> p_sub_shift;
        p_local = b & ((1 << p_sub_shift) - 1);
      } else {
        p_sub_div.DivMod(b, split_idx, p_local);
      }
    }
    T *dst_d = d_ptr + static_cast<int64_t>(split_idx) * (36 * d_plane) +
               static_cast<int64_t>(c) * P_sub + p_local;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const float r0 = t[i][0];
      const float r1 = t[i][1];
      const float r2 = t[i][2];
      const float r3 = t[i][3];
      const float e1 = fmaf(0.5625f, r2, r0);
      const float o1 = fmaf(0.75f, r1, 0.421875f * r3);
      const float e2 = fmaf(2.25f, r2, r0);
      const float o2 = fmaf(1.5f, r1, 3.375f * r3);
      dst_d[static_cast<int64_t>(i * 6 + 0) * d_plane] =
          common::cuda::Cast<T>(r0);
      dst_d[static_cast<int64_t>(i * 6 + 1) * d_plane] =
          common::cuda::Cast<T>(e1 + o1);
      dst_d[static_cast<int64_t>(i * 6 + 2) * d_plane] =
          common::cuda::Cast<T>(e1 - o1);
      dst_d[static_cast<int64_t>(i * 6 + 3) * d_plane] =
          common::cuda::Cast<T>(e2 + o2);
      dst_d[static_cast<int64_t>(i * 6 + 4) * d_plane] =
          common::cuda::Cast<T>(e2 - o2);
      dst_d[static_cast<int64_t>(i * 6 + 5) * d_plane] =
          common::cuda::Cast<T>(r3);
    }
  }

  // Pass 2: v_dy_ptr = B^T * pad(g) * B
  {
    float t[6][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float d1 = g[0][j];
      const float d2 = g[1][j];
      const float d3 = g[2][j];
      const float d4 = g[3][j];
      const float e1 = fmaf(-2.25f, d2, d4);
      const float o1 = fmaf(0.75f, d3, -1.6875f * d1);
      const float e2 = fmaf(-0.5625f, d2, d4);
      const float o2 = fmaf(1.5f, d3, -0.84375f * d1);
      t[0][j] = fmaf(-2.8125f, d2, d4);
      t[1][j] = e1 + o1;
      t[2][j] = e1 - o1;
      t[3][j] = e2 + o2;
      t[4][j] = e2 - o2;
      t[5][j] = fmaf(1.265625f, d1, -2.8125f * d3);
    }
    T *dst_v = v_dy_ptr + static_cast<int64_t>(c) * B_c + b;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const float r1 = t[i][0];
      const float r2 = t[i][1];
      const float r3 = t[i][2];
      const float r4 = t[i][3];
      const float e1 = fmaf(-2.25f, r2, r4);
      const float o1 = fmaf(0.75f, r3, -1.6875f * r1);
      const float e2 = fmaf(-0.5625f, r2, r4);
      const float o2 = fmaf(1.5f, r3, -0.84375f * r1);
      dst_v[static_cast<int64_t>(i * 6 + 0) * v_dy_plane] =
          common::cuda::Cast<T>(fmaf(-2.8125f, r2, r4));
      dst_v[static_cast<int64_t>(i * 6 + 1) * v_dy_plane] =
          common::cuda::Cast<T>(e1 + o1);
      dst_v[static_cast<int64_t>(i * 6 + 2) * v_dy_plane] =
          common::cuda::Cast<T>(e1 - o1);
      dst_v[static_cast<int64_t>(i * 6 + 3) * v_dy_plane] =
          common::cuda::Cast<T>(e2 + o2);
      dst_v[static_cast<int64_t>(i * 6 + 4) * v_dy_plane] =
          common::cuda::Cast<T>(e2 - o2);
      dst_v[static_cast<int64_t>(i * 6 + 5) * v_dy_plane] =
          common::cuda::Cast<T>(fmaf(1.265625f, r1, -2.8125f * r3));
    }
  }
}

template <typename T>
inline void LaunchWinogradF4x3DualGradOutputTransform(
    const T *dy_ptr, T *v_dy_ptr, T *d_ptr, int64_t cur_b, int64_t C_out,
    int64_t H, int64_t W, const FastDivMod &tw_div, const FastDivMod &tiles_div,
    const FastDivMod &p_sub_div, int64_t v_dy_plane, int64_t d_plane,
    cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  const int32_t p_sub_shift = ExactLog2OrNeg1(p_sub_div.d);
  if (UseWinogradDualDy() && Is16ByteAligned(dy_ptr)) {
    if constexpr (!std::is_same_v<T, double>) {
      const bool use_ldcs = UseWinoLdcs();
      const bool bf16_ldcs = UseWinoDualDyBf16Ldcs();
      const bool use_bf16_smem = UseWinoBf16Smem();
      const bool use_v26_lb = (GetV26Sm120LbMask() & 1) != 0;
      if (H == 32 && W == 32 && C_out <= 65535 && CEIL_DIV(cur_b, 4) <= 65535) {
        const dim3 grid(static_cast<unsigned int>(C_out),
                        static_cast<unsigned int>(CEIL_DIV(cur_b, 4)));
        DispatchBf16Smem<T>(use_bf16_smem, [&]<bool Bf16Smem>() {
          DispatchDeadWinoLdcs<T>(use_ldcs, bf16_ldcs, [&]<bool UseLdcs>() {
            if constexpr (Bf16Smem && std::is_same_v<T, __nv_bfloat16>) {
              if (use_v26_lb) {
                WinogradF4x3DualGradOutputTransformSharedLb4Bf16Kernel<32,
                                                                       UseLdcs>
                    <<<grid, kBlock, 0, stream>>>(
                        dy_ptr, v_dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                        static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                        v_dy_plane, d_plane);
                return;
              }
            }
            WinogradF4x3DualGradOutputTransformSharedKernel<32, T, UseLdcs,
                                                            Bf16Smem>
                <<<grid, kBlock, 0, stream>>>(
                    dy_ptr, v_dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                    static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                    v_dy_plane, d_plane);
          });
        });
        return;
      }
      if (H == 16 && W == 16 && C_out <= 65535 &&
          CEIL_DIV(cur_b, 16) <= 65535) {
        const dim3 grid(static_cast<unsigned int>(C_out),
                        static_cast<unsigned int>(CEIL_DIV(cur_b, 16)));
        DispatchBf16Smem<T>(use_bf16_smem, [&]<bool Bf16Smem>() {
          DispatchDeadWinoLdcs<T>(use_ldcs, bf16_ldcs, [&]<bool UseLdcs>() {
            if constexpr (Bf16Smem && std::is_same_v<T, __nv_bfloat16>) {
              if (use_v26_lb) {
                WinogradF4x3DualGradOutputTransformSharedLb4Bf16Kernel<16,
                                                                       UseLdcs>
                    <<<grid, kBlock, 0, stream>>>(
                        dy_ptr, v_dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                        static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                        v_dy_plane, d_plane);
                return;
              }
            }
            WinogradF4x3DualGradOutputTransformSharedKernel<16, T, UseLdcs,
                                                            Bf16Smem>
                <<<grid, kBlock, 0, stream>>>(
                    dy_ptr, v_dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                    static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                    v_dy_plane, d_plane);
          });
        });
        return;
      }
      if (H == 8 && W == 8 && C_out <= 65535 && CEIL_DIV(cur_b, 64) <= 65535) {
        const dim3 grid(static_cast<unsigned int>(C_out),
                        static_cast<unsigned int>(CEIL_DIV(cur_b, 64)));
        DispatchBf16Smem<T>(use_bf16_smem, [&]<bool Bf16Smem>() {
          DispatchDeadWinoLdcs<T>(use_ldcs, bf16_ldcs, [&]<bool UseLdcs>() {
            if constexpr (Bf16Smem && std::is_same_v<T, __nv_bfloat16>) {
              if (use_v26_lb) {
                WinogradF4x3DualGradOutputTransformSharedLb4Bf16Kernel<8,
                                                                       UseLdcs>
                    <<<grid, kBlock, 0, stream>>>(
                        dy_ptr, v_dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                        static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                        v_dy_plane, d_plane);
                return;
              }
            }
            WinogradF4x3DualGradOutputTransformSharedKernel<8, T, UseLdcs,
                                                            Bf16Smem>
                <<<grid, kBlock, 0, stream>>>(
                    dy_ptr, v_dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                    static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                    v_dy_plane, d_plane);
          });
        });
        return;
      }
      if (UseWinograd4x4Fast() && H == 4 && W == 4) {
        if (cur_b >= 128 && CEIL_DIV(cur_b, 128) <= 65535 &&
            CEIL_DIV(C_out, 2) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 128)),
                          static_cast<unsigned int>(CEIL_DIV(C_out, 2)));
          WinogradF4x3DualGradOutputTransform4x4Kernel<T, 128>
              <<<grid, kBlock, 0, stream>>>(
                  dy_ptr, v_dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                  static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                  v_dy_plane, d_plane);
          return;
        }
        if (cur_b >= 64 && CEIL_DIV(cur_b, 64) <= 65535 &&
            CEIL_DIV(C_out, 4) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 64)),
                          static_cast<unsigned int>(CEIL_DIV(C_out, 4)));
          WinogradF4x3DualGradOutputTransform4x4Kernel<T, 64>
              <<<grid, kBlock, 0, stream>>>(
                  dy_ptr, v_dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                  static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                  v_dy_plane, d_plane);
          return;
        }
        if (CEIL_DIV(cur_b, 32) <= 65535 && CEIL_DIV(C_out, 8) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 32)),
                          static_cast<unsigned int>(CEIL_DIV(C_out, 8)));
          WinogradF4x3DualGradOutputTransform4x4Kernel<T, 32>
              <<<grid, kBlock, 0, stream>>>(
                  dy_ptr, v_dy_ptr, d_ptr, static_cast<int32_t>(cur_b),
                  static_cast<int32_t>(C_out), p_sub_div, p_sub_shift,
                  v_dy_plane, d_plane);
          return;
        }
      }
    }
  }
  const FastDivMod p_full_div(cur_b * tiles_div.d);
  LaunchWinogradF4x3InputTransform<T>(dy_ptr, v_dy_ptr, cur_b, C_out, H, W,
                                      tw_div, tiles_div, p_full_div, v_dy_plane,
                                      stream);
  LaunchWinogradF4x3GradOutputTransform<T>(dy_ptr, d_ptr, cur_b, C_out, H, W,
                                           tw_div, tiles_div, p_sub_div,
                                           d_plane, stream);
}

template <typename TOut>
__global__ void WinogradF4x3GradWeightTransformKernel(
    const float *__restrict__ m_dw_ptr, TOut *__restrict__ dw_ptr,
    int32_t C_out, int32_t C_in, int64_t plane_stride, int32_t split_k) {
  constexpr float kG0 = 64.0f / 81.0f;
  constexpr float kG10 = -128.0f / 243.0f;
  constexpr float kG11 = -32.0f / 81.0f;
  constexpr float kG12 = -8.0f / 27.0f;
  constexpr float kG30 = 32.0f / 243.0f;
  constexpr float kG31 = 16.0f / 81.0f;
  constexpr float kG32 = 8.0f / 27.0f;

  const int64_t total = static_cast<int64_t>(C_out) * C_in;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t split_stride = 36 * plane_stride;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    // Stream column-by-column directly into t = G^T * m (saves 36 regs)
    const float *src_base = m_dw_ptr + idx;
    float t[3][6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      float m0 = src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride];
      float m1 = src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride];
      float m2 = src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride];
      float m3 = src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride];
      float m4 = src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride];
      float m5 = src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride];
      for (int32_t s = 1; s < split_k; ++s) {
        const float *sb = src_base + static_cast<int64_t>(s) * split_stride;
        m0 += sb[static_cast<int64_t>(0 * 6 + j) * plane_stride];
        m1 += sb[static_cast<int64_t>(1 * 6 + j) * plane_stride];
        m2 += sb[static_cast<int64_t>(2 * 6 + j) * plane_stride];
        m3 += sb[static_cast<int64_t>(3 * 6 + j) * plane_stride];
        m4 += sb[static_cast<int64_t>(4 * 6 + j) * plane_stride];
        m5 += sb[static_cast<int64_t>(5 * 6 + j) * plane_stride];
      }
      const float s12 = m1 + m2;
      const float d12 = m1 - m2;
      const float s34 = m3 + m4;
      const float d34 = m3 - m4;
      t[0][j] = fmaf(kG0, m0, fmaf(kG10, s12, kG30 * s34));
      t[1][j] = fmaf(kG11, d12, kG31 * d34);
      t[2][j] = fmaf(kG12, s12, fmaf(kG32, s34, m5));
    }

    // dw = t * G (3x3)
    TOut *dw_tile = dw_ptr + idx * 9;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const float s12 = t[i][1] + t[i][2];
      const float d12 = t[i][1] - t[i][2];
      const float s34 = t[i][3] + t[i][4];
      const float d34 = t[i][3] - t[i][4];
      dw_tile[i * 3 + 0] = common::cuda::Cast<TOut>(
          fmaf(kG0, t[i][0], fmaf(kG10, s12, kG30 * s34)));
      dw_tile[i * 3 + 1] =
          common::cuda::Cast<TOut>(fmaf(kG11, d12, kG31 * d34));
      dw_tile[i * 3 + 2] =
          common::cuda::Cast<TOut>(fmaf(kG12, s12, fmaf(kG32, s34, t[i][5])));
    }
  }
}

template <typename TOut, int FixedSplitK = 0>
__global__
__launch_bounds__(256) void WinogradF4x3GradWeightTransformCoalescedKernel(
    const float *__restrict__ m_dw_ptr, TOut *__restrict__ dw_ptr,
    int32_t C_out, int32_t C_in, int64_t plane_stride, int32_t split_k) {
  constexpr float kG0 = 64.0f / 81.0f;
  constexpr float kG10 = -128.0f / 243.0f;
  constexpr float kG11 = -32.0f / 81.0f;
  constexpr float kG12 = -8.0f / 27.0f;
  constexpr float kG30 = 32.0f / 243.0f;
  constexpr float kG31 = 16.0f / 81.0f;
  constexpr float kG32 = 8.0f / 27.0f;

  __shared__ float smem[256 * 9];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t total = static_cast<int64_t>(C_out) * C_in;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * 256;
  const int64_t split_stride = 36 * plane_stride;

  for (int64_t base = static_cast<int64_t>(blockIdx.x) * 256; base < total;
       base += grid_stride) {
    const int64_t rem = total - base;
    const int32_t count = rem < 256 ? static_cast<int32_t>(rem) : 256;
    if (tid < count) {
      const float *src_base = m_dw_ptr + base + tid;
      float t[3][6];
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        float m0 = src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride];
        float m1 = src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride];
        float m2 = src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride];
        float m3 = src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride];
        float m4 = src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride];
        float m5 = src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride];
        if constexpr (FixedSplitK > 0) {
#pragma unroll
          for (int s = 1; s < FixedSplitK; ++s) {
            const float *sb = src_base + static_cast<int64_t>(s) * split_stride;
            m0 += sb[static_cast<int64_t>(0 * 6 + j) * plane_stride];
            m1 += sb[static_cast<int64_t>(1 * 6 + j) * plane_stride];
            m2 += sb[static_cast<int64_t>(2 * 6 + j) * plane_stride];
            m3 += sb[static_cast<int64_t>(3 * 6 + j) * plane_stride];
            m4 += sb[static_cast<int64_t>(4 * 6 + j) * plane_stride];
            m5 += sb[static_cast<int64_t>(5 * 6 + j) * plane_stride];
          }
        } else {
          for (int32_t s = 1; s < split_k; ++s) {
            const float *sb = src_base + static_cast<int64_t>(s) * split_stride;
            m0 += sb[static_cast<int64_t>(0 * 6 + j) * plane_stride];
            m1 += sb[static_cast<int64_t>(1 * 6 + j) * plane_stride];
            m2 += sb[static_cast<int64_t>(2 * 6 + j) * plane_stride];
            m3 += sb[static_cast<int64_t>(3 * 6 + j) * plane_stride];
            m4 += sb[static_cast<int64_t>(4 * 6 + j) * plane_stride];
            m5 += sb[static_cast<int64_t>(5 * 6 + j) * plane_stride];
          }
        }
        const float s12 = m1 + m2;
        const float d12 = m1 - m2;
        const float s34 = m3 + m4;
        const float d34 = m3 - m4;
        t[0][j] = fmaf(kG0, m0, fmaf(kG10, s12, kG30 * s34));
        t[1][j] = fmaf(kG11, d12, kG31 * d34);
        t[2][j] = fmaf(kG12, s12, fmaf(kG32, s34, m5));
      }

      float *sm_tile = smem + tid * 9;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const float s12 = t[i][1] + t[i][2];
        const float d12 = t[i][1] - t[i][2];
        const float s34 = t[i][3] + t[i][4];
        const float d34 = t[i][3] - t[i][4];
        sm_tile[i * 3 + 0] = fmaf(kG0, t[i][0], fmaf(kG10, s12, kG30 * s34));
        sm_tile[i * 3 + 1] = fmaf(kG11, d12, kG31 * d34);
        sm_tile[i * 3 + 2] = fmaf(kG12, s12, fmaf(kG32, s34, t[i][5]));
      }
    }
    __syncthreads();

    const int32_t n_elems = count * 9;
    TOut *dw_base = dw_ptr + base * 9;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int32_t e = k * 256 + tid;
      if (e < n_elems) {
        dw_base[e] = common::cuda::Cast<TOut>(smem[e]);
      }
    }
    if (base + grid_stride < total) {
      __syncthreads();
    }
  }
}

template <typename TOut>
inline void LaunchWinogradF4x3GradWeightTransform(
    const float *m_dw_ptr, TOut *dw_ptr, int64_t C_out, int64_t C_in,
    int64_t plane_stride, int64_t split_k, cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  const int64_t w_pairs = C_out * C_in;
  const unsigned int grid = static_cast<unsigned int>(
      std::min<int64_t>(CEIL_DIV(w_pairs, kBlock), 65535));
  if (UseWinogradCoalescedW()) {
    if (split_k == 1) {
      WinogradF4x3GradWeightTransformCoalescedKernel<TOut, 1>
          <<<grid, kBlock, 0, stream>>>(
              m_dw_ptr, dw_ptr, static_cast<int32_t>(C_out),
              static_cast<int32_t>(C_in), plane_stride, 1);
    } else if (split_k == 4) {
      WinogradF4x3GradWeightTransformCoalescedKernel<TOut, 4>
          <<<grid, kBlock, 0, stream>>>(
              m_dw_ptr, dw_ptr, static_cast<int32_t>(C_out),
              static_cast<int32_t>(C_in), plane_stride, 4);
    } else {
      WinogradF4x3GradWeightTransformCoalescedKernel<TOut, 0>
          <<<grid, kBlock, 0, stream>>>(
              m_dw_ptr, dw_ptr, static_cast<int32_t>(C_out),
              static_cast<int32_t>(C_in), plane_stride,
              static_cast<int32_t>(split_k));
    }
    return;
  }
  WinogradF4x3GradWeightTransformKernel<TOut><<<grid, kBlock, 0, stream>>>(
      m_dw_ptr, dw_ptr, static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
      plane_stride, static_cast<int32_t>(split_k));
}

// ============================================================================
// Batch reduction kernel for Zero-Permute 1x1 Pointwise BackwardWeight
// ============================================================================

template <typename TOut>
__global__ void ReduceBatchSumKernel(const float *__restrict__ partial,
                                     TOut *__restrict__ out, int32_t N,
                                     int64_t W_elems) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= W_elems) {
    return;
  }
  float sum = 0.0f;
  for (int32_t b = 0; b < N; ++b) {
    sum += partial[static_cast<int64_t>(b) * W_elems + idx];
  }
  out[idx] = common::cuda::Cast<TOut>(sum);
}

__global__ void ReduceBatchSumVec4FP32Kernel(const float *__restrict__ partial,
                                             float *__restrict__ out, int32_t N,
                                             int64_t W_v) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= W_v) {
    return;
  }
  const float4 *src_v = reinterpret_cast<const float4 *>(partial);
  float4 *dst_v = reinterpret_cast<float4 *>(out);
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int32_t b = 0; b < N; ++b) {
    const float4 v = src_v[static_cast<int64_t>(b) * W_v + idx];
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  dst_v[idx] = acc;
}

__global__ void ReduceBatchSum2DVec4FP32Kernel(
    const float *__restrict__ partial, float *__restrict__ out, int32_t N,
    int64_t W_v) {
  __shared__ float sx[16][16];
  __shared__ float sy[16][16];
  __shared__ float sz[16][16];
  __shared__ float sw[16][16];
  const int32_t tx = static_cast<int32_t>(threadIdx.x);
  const int32_t ty = static_cast<int32_t>(threadIdx.y);
  const int64_t w_idx = static_cast<int64_t>(blockIdx.x) * 16 + tx;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (w_idx < W_v) {
    const float4 *src_v = reinterpret_cast<const float4 *>(partial);
    for (int32_t b = ty; b < N; b += 16) {
      const float4 v = src_v[static_cast<int64_t>(b) * W_v + w_idx];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
  }
  sx[ty][tx] = acc.x;
  sy[ty][tx] = acc.y;
  sz[ty][tx] = acc.z;
  sw[ty][tx] = acc.w;
  __syncthreads();
  if (ty == 0 && w_idx < W_v) {
    float rx = sx[0][tx];
    float ry = sy[0][tx];
    float rz = sz[0][tx];
    float rw = sw[0][tx];
#pragma unroll
    for (int i = 1; i < 16; ++i) {
      rx += sx[i][tx];
      ry += sy[i][tx];
      rz += sz[i][tx];
      rw += sw[i][tx];
    }
    reinterpret_cast<float4 *>(out)[w_idx] = make_float4(rx, ry, rz, rw);
  }
}

inline bool UseReduceBatchSum8x32() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_REDUCE_8X32");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

__global__ __launch_bounds__(256) void ReduceBatchSum2DVec4_8x32FP32Kernel(
    const float *__restrict__ partial, float *__restrict__ out, int32_t N,
    int64_t W_v) {
  __shared__ float sx[8][8];
  __shared__ float sy[8][8];
  __shared__ float sz[8][8];
  __shared__ float sw[8][8];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tx = tid & 7;
  const int32_t ty = tid >> 3;
  const int64_t w_idx = static_cast<int64_t>(blockIdx.x) * 8 + tx;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (w_idx < W_v) {
    const float4 *src_v = reinterpret_cast<const float4 *>(partial);
    for (int32_t b = ty; b < N; b += 32) {
      const float4 v = src_v[static_cast<int64_t>(b) * W_v + w_idx];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
  }
  acc.x += __shfl_down_sync(0xffffffffU, acc.x, 16);
  acc.y += __shfl_down_sync(0xffffffffU, acc.y, 16);
  acc.z += __shfl_down_sync(0xffffffffU, acc.z, 16);
  acc.w += __shfl_down_sync(0xffffffffU, acc.w, 16);
  acc.x += __shfl_down_sync(0xffffffffU, acc.x, 8);
  acc.y += __shfl_down_sync(0xffffffffU, acc.y, 8);
  acc.z += __shfl_down_sync(0xffffffffU, acc.z, 8);
  acc.w += __shfl_down_sync(0xffffffffU, acc.w, 8);

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (lane < 8) {
    sx[warp][lane] = acc.x;
    sy[warp][lane] = acc.y;
    sz[warp][lane] = acc.z;
    sw[warp][lane] = acc.w;
  }
  __syncthreads();
  if (tid < 8 && w_idx < W_v) {
    float rx = sx[0][tid];
    float ry = sy[0][tid];
    float rz = sz[0][tid];
    float rw = sw[0][tid];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      rx += sx[i][tid];
      ry += sy[i][tid];
      rz += sz[i][tid];
      rw += sw[i][tid];
    }
    reinterpret_cast<float4 *>(out)[w_idx] = make_float4(rx, ry, rz, rw);
  }
}

template <typename TOut>
inline void LaunchReduceBatchSum(const float *partial, TOut *out, int64_t N,
                                 int64_t W_elems, cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  if constexpr (std::is_same_v<TOut, float>) {
    if (W_elems >= 128 && (W_elems % 4) == 0 && Is16ByteAligned(partial) &&
        Is16ByteAligned(out)) {
      const int64_t W_v = W_elems / 4;
      if (UseReduceBatchSum8x32() && N >= 32 && W_v <= 65536) {
        const dim3 grid(static_cast<unsigned int>(CEIL_DIV(W_v, 8)));
        ReduceBatchSum2DVec4_8x32FP32Kernel<<<grid, 256, 0, stream>>>(
            partial, out, static_cast<int32_t>(N), W_v);
        return;
      }
      if (N >= 16 && W_v <= 65536) {
        const dim3 grid(static_cast<unsigned int>(CEIL_DIV(W_v, 16)));
        ReduceBatchSum2DVec4FP32Kernel<<<grid, dim3(16, 16), 0, stream>>>(
            partial, out, static_cast<int32_t>(N), W_v);
        return;
      }
      ReduceBatchSumVec4FP32Kernel<<<static_cast<unsigned int>(
                                         CEIL_DIV(W_v, kBlock)),
                                     kBlock, 0, stream>>>(
          partial, out, static_cast<int32_t>(N), W_v);
      return;
    }
  }
  ReduceBatchSumKernel<TOut>
      <<<static_cast<unsigned int>(CEIL_DIV(W_elems, kBlock)), kBlock, 0,
         stream>>>(partial, out, static_cast<int32_t>(N), W_elems);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void CpAsync16ZeroFill(uint32_t smem_addr,
                                                  const void *gmem_ptr,
                                                  bool valid) {
  const int src_bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void CpAsyncCommitGroup() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void CpAsyncWaitGroup() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void LdMatrixX4(uint32_t &r0, uint32_t &r1,
                                           uint32_t &r2, uint32_t &r3,
                                           uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void LdMatrixX4Trans(uint32_t &r0, uint32_t &r1,
                                                uint32_t &r2, uint32_t &r3,
                                                uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void MmaM16N8K16Bf16(float &d0, float &d1, float &d2,
                                                float &d3, uint32_t a0,
                                                uint32_t a1, uint32_t a2,
                                                uint32_t a3, uint32_t b0,
                                                uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t FloatBitsToTf32(uint32_t fbits) {
  const float f = __uint_as_float(fbits);
  uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(f));
  return out;
}

__device__ __forceinline__ void MmaM16N8K8Tf32(float &d0, float &d1, float &d2,
                                               float &d3, uint32_t a0,
                                               uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0,
                                               uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

template <int BK>
__device__ __forceinline__ int32_t SwizzleBf16Chunk(int32_t row,
                                                    int32_t chunk) {
  if constexpr (BK == 64) {
    return chunk ^ (row & 7);
  } else {
    return chunk ^ ((row >> 1) & 3);
  }
}

// V19-7A: Direct Strided-N BF16 TensorCore 1x1 Conv2d dW kernel.
// Computes dW[co, ci] = sum_{n, hw} dY[n, co, hw] * X[n, ci, hw] directly from
// NCHW tensors without permuting X/dY and without materializing N-sized FP32
// dw_batch[N, C_out, C_in] (~504 MB/step DRAM savings on MobileNetV2).
// When Is4x4=true (HW==16, BK==32), packs 2 consecutive 4x4 images per K-step.
template <int BM, int BN, int BK, int STAGES, bool Is4x4 = false>
__global__ __launch_bounds__(128) void Direct1x1PointwiseStridedNDwBf16Kernel(
    const __nv_bfloat16 *__restrict__ x_ptr,
    const __nv_bfloat16 *__restrict__ dy_ptr, float *__restrict__ out_ptr,
    int32_t N, int32_t C_out, int32_t C_in, int32_t HW, int32_t hw_steps,
    int32_t hw_steps_shift, int32_t split_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((BM == 32 || BM == 64) && (BN == 32 || BN == 64),
                "BM/BN must be 32 or 64");
  static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
  static_assert(STAGES == 2 || STAGES == 3 || STAGES == 4,
                "STAGES must be 2, 3, or 4");

  constexpr int kChunksPerRow = BK / 8;
  constexpr int kChunkShift = (BK == 64) ? 3 : 2;
  constexpr int kALoads = (BM * kChunksPerRow) / 128;
  constexpr int kBLoads = (BN * kChunksPerRow) / 128;
  constexpr int kWM = (BM / 2) / 16;
  constexpr int kWN2 = (BN / 2) / 16;
  constexpr int kKSub = BK / 16;

  __shared__ alignas(128) __nv_bfloat16 sA[STAGES][BM][BK];
  __shared__ alignas(128) __nv_bfloat16 sB[STAGES][BN][BK];

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t s = static_cast<int32_t>(blockIdx.z);
  int32_t n_start = 0;
  int32_t n_end = 0;
  int32_t step_start = 0;
  int32_t total_steps = 0;
  if constexpr (Is4x4) {
    const int32_t all_pairs = N >> 1;
    const int32_t pair_start = (s * all_pairs) / split_n;
    const int32_t pair_end = ((s + 1) * all_pairs) / split_n;
    n_start = pair_start << 1;
    n_end = pair_end << 1;
    total_steps = pair_end - pair_start;
  } else {
    const int32_t all_steps = N * hw_steps;
    step_start = (s * all_steps) / split_n;
    const int32_t step_end = ((s + 1) * all_steps) / split_n;
    total_steps = step_end - step_start;
  }
  if (total_steps <= 0) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 1;
  const int32_t warp_n = warp_id & 1;

  const int64_t x_img_stride = static_cast<int64_t>(C_in) * HW;
  const int64_t dy_img_stride = static_cast<int64_t>(C_out) * HW;

  auto load_stage = [&](int32_t stage, int32_t step) {
    if constexpr (Is4x4) {
      const int32_t n_pair = n_start + (step << 1);
#pragma unroll
      for (int i = 0; i < kALoads; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> 2;
        const int32_t chunk = idx & 3;
        const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
        const int32_t co = bm0 + row;
        const int32_t n = n_pair + (chunk >> 1);
        const int32_t hw_off = (chunk & 1) * 8;
        const bool valid = (co < C_out) && (n < n_end);
        const void *gptr =
            valid ? static_cast<const void *>(
                        dy_ptr + static_cast<int64_t>(n) * dy_img_stride +
                        static_cast<int64_t>(co) * 16 + hw_off)
                  : static_cast<const void *>(dy_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row][swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
#pragma unroll
      for (int i = 0; i < kBLoads; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> 2;
        const int32_t chunk = idx & 3;
        const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
        const int32_t ci = bn0 + row;
        const int32_t n = n_pair + (chunk >> 1);
        const int32_t hw_off = (chunk & 1) * 8;
        const bool valid = (ci < C_in) && (n < n_end);
        const void *gptr =
            valid ? static_cast<const void *>(
                        x_ptr + static_cast<int64_t>(n) * x_img_stride +
                        static_cast<int64_t>(ci) * 16 + hw_off)
                  : static_cast<const void *>(x_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[stage][row][swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
      return;
    }
    const int32_t gstep = step_start + step;
    int32_t n, hw_idx;
    if (hw_steps == 1) {
      n = gstep;
      hw_idx = 0;
    } else if (hw_steps_shift >= 0) {
      n = gstep >> hw_steps_shift;
      hw_idx = gstep & ((1 << hw_steps_shift) - 1);
    } else {
      n = gstep / hw_steps;
      hw_idx = gstep - n * hw_steps;
    }
    const int32_t hw_base = hw_idx * BK;
    const __nv_bfloat16 *dy_n =
        dy_ptr + static_cast<int64_t>(n) * dy_img_stride + hw_base;
    const __nv_bfloat16 *x_n =
        x_ptr + static_cast<int64_t>(n) * x_img_stride + hw_base;

#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t row = idx >> kChunkShift;
      const int32_t chunk = idx & (kChunksPerRow - 1);
      const int32_t swz = SwizzleBf16Chunk<BK>(row, chunk);
      const int32_t co = bm0 + row;
      const bool valid = (co < C_out);
      const void *gptr =
          valid ? static_cast<const void *>(
                      dy_n + static_cast<int64_t>(co) * HW + chunk * 8)
                : static_cast<const void *>(dy_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row][swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
#pragma unroll
    for (int i = 0; i < kBLoads; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t row = idx >> kChunkShift;
      const int32_t chunk = idx & (kChunksPerRow - 1);
      const int32_t swz = SwizzleBf16Chunk<BK>(row, chunk);
      const int32_t ci = bn0 + row;
      const bool valid = (ci < C_in);
      const void *gptr =
          valid ? static_cast<const void *>(
                      x_n + static_cast<int64_t>(ci) * HW + chunk * 8)
                : static_cast<const void *>(x_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][row][swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
  };

  float acc[kWM][kWN2 * 2][4];
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
    for (int wn = 0; wn < kWN2 * 2; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < total_steps) {
      load_stage(st, st);
    }
    CpAsyncCommitGroup();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < total_steps; ++step) {
    CpAsyncWaitGroup<STAGES - 2>();
    __syncthreads();

    const int32_t next_step = step + (STAGES - 1);
    const int32_t next_stage =
        (STAGES == 2)
            ? (cur_stage ^ 1)
            : ((STAGES == 4) ? ((cur_stage + 3) & 3)
                             : ((cur_stage == 0) ? 2 : (cur_stage - 1)));
    if (next_step < total_steps) {
      load_stage(next_stage, next_step);
    }
    CpAsyncCommitGroup();

#pragma unroll
    for (int ks = 0; ks < kKSub; ++ks) {
      uint32_t a_frag[kWM][4];
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
        const int32_t a_row = warp_m * (BM / 2) + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleBf16Chunk<BK>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_row][a_swz * 8]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
      }
      uint32_t b_frag[kWN2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < kWN2; ++wn2) {
        const int32_t b_row =
            warp_n * (BN / 2) + wn2 * 16 + (((lane >> 4) << 3) | (lane & 7));
        const int32_t b_chunk = ks * 2 + ((lane >> 3) & 1);
        const int32_t b_swz = SwizzleBf16Chunk<BK>(b_row, b_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_row][b_swz * 8]));
        LdMatrixX4(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                   b_frag[wn2][3], saddr);
      }
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < kWN2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }

    cur_stage =
        (STAGES == 2)
            ? (cur_stage ^ 1)
            : ((STAGES == 4) ? ((cur_stage + 1) & 3)
                             : ((cur_stage == 2) ? 0 : (cur_stage + 1)));
  }

  CpAsyncWaitGroup<0>();

  float *dst_base =
      out_ptr + static_cast<int64_t>(s) * static_cast<int64_t>(C_out) * C_in;
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
    const int32_t row0 = bm0 + warp_m * (BM / 2) + wm * 16 + group;
    const int32_t row1 = row0 + 8;
#pragma unroll
    for (int wn = 0; wn < kWN2 * 2; ++wn) {
      const int32_t col = bn0 + warp_n * (BN / 2) + wn * 8 + tid_g * 2;
      if (col + 1 < C_in) {
        if (row0 < C_out) {
          *reinterpret_cast<float2 *>(dst_base +
                                      static_cast<int64_t>(row0) * C_in + col) =
              make_float2(acc[wm][wn][0], acc[wm][wn][1]);
        }
        if (row1 < C_out) {
          *reinterpret_cast<float2 *>(dst_base +
                                      static_cast<int64_t>(row1) * C_in + col) =
              make_float2(acc[wm][wn][2], acc[wm][wn][3]);
        }
      } else if (col < C_in) {
        if (row0 < C_out) {
          dst_base[static_cast<int64_t>(row0) * C_in + col] = acc[wm][wn][0];
        }
        if (row1 < C_out) {
          dst_base[static_cast<int64_t>(row1) * C_in + col] = acc[wm][wn][2];
        }
      }
    }
  }
#else
  (void)x_ptr;
  (void)dy_ptr;
  (void)out_ptr;
  (void)N;
  (void)C_out;
  (void)C_in;
  (void)HW;
  (void)hw_steps;
  (void)hw_steps_shift;
  (void)split_n;
#endif
}

inline int32_t ChooseDirect1x1DwSplitN(int64_t N, int64_t C_out, int64_t C_in,
                                       int64_t HW, int64_t BM, int64_t BN,
                                       int64_t BK, int64_t target_ctas,
                                       int64_t sm_count) {
  const int64_t tiles = CEIL_DIV(C_out, BM) * CEIL_DIV(C_in, BN);
  const int64_t hw_steps = HW / BK;
  const int64_t all_steps = N * hw_steps;
  const int sk_mode = GetDirect1x1DwSplitKMode();
  if (sk_mode <= 0) {
    const int64_t max_s_k = std::max<int64_t>(1, all_steps / 16);
    const int64_t max_s_ws = std::max<int64_t>(
        1, (16LL << 20) / std::max<int64_t>(C_out * C_in * 4, 1));
    const int64_t max_s = std::min<int64_t>({N, 32, max_s_k, max_s_ws});
    int64_t want_s = std::min<int64_t>(
        max_s, std::max<int64_t>(1, CEIL_DIV(target_ctas, tiles)));
    int64_t best_s = 1;
    for (int64_t s = 1; s <= max_s; ++s) {
      if ((N % s) == 0 && s <= want_s) {
        best_s = s;
      }
    }
    if (best_s * 2 <= max_s && (N % (best_s * 2)) == 0 &&
        tiles * best_s < target_ctas / 2) {
      best_s *= 2;
    }
    return static_cast<int32_t>(best_s);
  }

  // V20-2 + V23-2A: Generalized wave-aligned split-K over all_steps = N * (HW /
  // BK). Eliminates SM starvation (32..160 CTAs) and tail-wave quantization on
  // 32x32 / 16x16 / 8x8 layers without requiring N % split == 0; lowers
  // min_steps_per_cta to 6 for small batches (N <= 64) for higher wave fill.
  const int64_t min_steps_per_cta =
      (sk_mode == 2 || sk_mode == 4 || N <= 64) ? 6 : ((BK >= 64) ? 8 : 12);
  const int64_t split_cap = (sk_mode >= 2) ? 340 : 256;
  const int64_t eff_target =
      (sk_mode == 3 || sk_mode == 4) ? (sm_count * 3) : target_ctas;
  const int64_t max_s_k = std::max<int64_t>(1, all_steps / min_steps_per_cta);
  const int64_t max_s_ws = std::max<int64_t>(
      1, (16LL << 20) / std::max<int64_t>(C_out * C_in * 4, 1));
  const int64_t max_s =
      std::min<int64_t>({all_steps, split_cap, max_s_k, max_s_ws});
  if (tiles >= eff_target || max_s <= 1) {
    return 1;
  }
  int64_t s_floor =
      std::min<int64_t>(max_s, std::max<int64_t>(1, eff_target / tiles));
  int64_t s_best = s_floor;
  if (s_floor < max_s && tiles * s_floor < sm_count) {
    s_best = std::min<int64_t>(max_s, CEIL_DIV(sm_count, tiles));
  }
  if (s_best > 1 && sm_count > 0) {
    const int64_t ctas = tiles * s_best;
    const int64_t rem = ctas % sm_count;
    if (ctas > sm_count && rem > 0 && rem * 4 < sm_count) {
      const int64_t s_down = (ctas / sm_count) * sm_count / tiles;
      if (s_down >= 1) {
        s_best = s_down;
      }
    }
  }
  return static_cast<int32_t>(s_best);
}

// V24-3B: Detect native Blackwell sm_120 SASS accurately via both binaryVersion
// and ptxVersion (>= 120) so compute_89 PTX JIT-compiled on RTX 5090 retains
// optimal sm_89 3-stage occupancy while native sm_120 AOT binaries use 4-stage
// (33,792B = exact 3 CTAs/SM) without hurting sm_89!
template <typename KernelFn>
inline bool KernelIsBlackwellSm120(KernelFn fn) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(fn)) !=
      cudaSuccess) {
    return false;
  }
  return attr.binaryVersion >= 120 && attr.ptxVersion >= 120;
}

inline int GetV24Sm120S4Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V24_SM120_S4");
    return env != nullptr ? std::atoi(env) : 2;  // V24-3B locked: S4 NoFragDb
  }();
  return mode;
}

inline int GetV24DirectS2_3x3Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V24_DIRECT_S2_3X3");
    return env != nullptr ? std::atoi(env) : 1;  // V24-5A/5C locked: M>=16384
  }();
  return mode;
}

inline int GetV25WinoFwdBk32Mask() {
  static const int mask = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V25_WINO_FWD_BK32");
    return env != nullptr ? std::atoi(env) : 5;
  }();
  return mask;
}

inline int GetV25WinoChunkBnBwdMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V25_WINO_CHUNK_BN_BWD");
    return env != nullptr ? std::atoi(env) : 3;
  }();
  return mode;
}

inline int GetV25Wino8x8_256Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V25_WINO_8X8_256");
    return env != nullptr ? std::atoi(env) : 1;
  }();
  return mode;
}

inline int GetV25S2BnStatsMode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V25_S2_BN_STATS");
    return env != nullptr ? std::atoi(env) : 2;
  }();
  return mode;
}

inline int GetV25Mult64x128S2Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V25_MULT64X128_S2");
    return env != nullptr ? std::atoi(env) : 1;
  }();
  return mode;
}

inline int GetV26WinoFwdLb3Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V26_WINO_FWD_LB3");
    return env != nullptr ? std::atoi(env)
                          : 1;  // V26-7 locked sm_120 (+54/+18)
  }();
  return mode;
}

inline int GetV26WinoFwdBn64Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V26_WINO_FWD_BN64");
    return env != nullptr ? std::atoi(env) : 1;  // V26-4 locked L4 N>=256
  }();
  return mode;
}

inline int GetV26WinoDw32x32Mode() {
  static const int mode = []() -> int {
    const char *env = std::getenv("INFINITRAIN_V26_WINO_DW_32X32");
    return env != nullptr ? std::atoi(env) : 1;  // V26-5 locked 4/4 (+36..+82)
  }();
  return mode;
}

inline bool LaunchDirect1x1PointwiseStridedNDwBf16(
    const Device &device, const __nv_bfloat16 *x_ptr,
    const __nv_bfloat16 *dy_ptr, float *dw_ptr, int64_t N, int64_t C_out,
    int64_t C_in, int64_t HW, cudaStream_t stream) {
  const int mode = GetDirect1x1DwTcMode();
  const bool is_4x4 =
      (HW == 16 && GetDirect1x1FwdDxTcMode() == 5 && (N % 2) == 0 && N >= 16);
  if (mode <= 0 || N < 2 || (!is_4x4 && (HW < 64 || (HW % 64) != 0)) ||
      (C_in % 2) != 0 || !Is16ByteAligned(x_ptr) || !Is16ByteAligned(dy_ptr) ||
      !Is16ByteAligned(dw_ptr) || !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const int64_t target_ctas = GetDirect1x1DwTargetCtas(device.index(), N);
  const int64_t w_elems = C_out * C_in;
  const int64_t sm_count = GetCachedSmCount(device.index());
  if (is_4x4) {
    int32_t split_n = 1;
    if (N <= 128) {
      split_n = ChooseDirect1x1DwSplitN(N / 2, C_out, C_in, 32, 64, 64, 32,
                                        target_ctas, sm_count);
    } else {
      const int64_t tiles = CEIL_DIV(C_out, 64) * CEIL_DIV(C_in, 64);
      const int64_t max_s_k = std::max<int64_t>(1, N / 16);
      const int64_t max_s_ws = std::max<int64_t>(
          1, (16LL << 20) / std::max<int64_t>(w_elems * 4, 1));
      const int64_t max_s = std::min<int64_t>({N / 2, 16, max_s_k, max_s_ws});
      const int64_t want_s = std::min<int64_t>(
          max_s, std::max<int64_t>(1, CEIL_DIV(target_ctas, tiles)));
      for (int64_t s = 1; s <= max_s; ++s) {
        if ((N % (s * 2)) == 0 && s <= want_s) {
          split_n = static_cast<int32_t>(s);
        }
      }
    }
    float *out_ptr = dw_ptr;
    if (split_n > 1) {
      out_ptr = static_cast<float *>(
          GetConvWorkspace(device, 0,
                           static_cast<size_t>(split_n) *
                               static_cast<size_t>(w_elems) * sizeof(float)));
    }
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(C_in, 64)),
                    static_cast<unsigned int>(CEIL_DIV(C_out, 64)),
                    static_cast<unsigned int>(split_n));
    // V24-1A (locked): 4x4 Pack2Img uses 2-stage 16KB SMEM (5-6 CTAs/SM).
    Direct1x1PointwiseStridedNDwBf16Kernel<64, 64, 32, 2, true>
        <<<grid, 128, 0, stream>>>(
            x_ptr, dy_ptr, out_ptr, static_cast<int32_t>(N),
            static_cast<int32_t>(C_out), static_cast<int32_t>(C_in), 16, 1, 0,
            split_n);
    if (split_n > 1) {
      LaunchReduceBatchSum<float>(out_ptr, dw_ptr, split_n, w_elems, stream);
    }
    return true;
  }
  const int64_t tiles64 = CEIL_DIV(C_out, 64) * CEIL_DIV(C_in, 64);

  auto dispatch = [&]<int BM, int BN, int BK, int STAGES>() {
    const int32_t split_n = ChooseDirect1x1DwSplitN(N, C_out, C_in, HW, BM, BN,
                                                    BK, target_ctas, sm_count);
    const int32_t hw_steps = static_cast<int32_t>(HW / BK);
    const int32_t hw_steps_shift = ExactLog2OrNeg1(hw_steps);
    float *out_ptr = dw_ptr;
    if (split_n > 1) {
      out_ptr = static_cast<float *>(
          GetConvWorkspace(device, 0,
                           static_cast<size_t>(split_n) *
                               static_cast<size_t>(w_elems) * sizeof(float)));
    }
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(C_in, BN)),
                    static_cast<unsigned int>(CEIL_DIV(C_out, BM)),
                    static_cast<unsigned int>(split_n));
    Direct1x1PointwiseStridedNDwBf16Kernel<BM, BN, BK, STAGES>
        <<<grid, 128, 0, stream>>>(
            x_ptr, dy_ptr, out_ptr, static_cast<int32_t>(N),
            static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
            static_cast<int32_t>(HW), hw_steps, hw_steps_shift, split_n);
    if (split_n > 1) {
      LaunchReduceBatchSum<float>(out_ptr, dw_ptr, split_n, w_elems, stream);
    }
  };

  static const bool is_sm120 = KernelIsBlackwellSm120(
      Direct1x1PointwiseStridedNDwBf16Kernel<32, 32, 64, 3>);
  const bool use_sm120_s4 = (GetV24Sm120S4Mode() > 0) && is_sm120;
  const bool use_64 =
      (mode != 3) &&
      ((mode == 4 && C_out >= 48 && C_in >= 48) || tiles64 >= 12);
  if (use_64) {
    if (use_sm120_s4) {
      dispatch.template operator()<64, 64, 32, 4>();
    } else {
      dispatch.template operator()<64, 64, 32, 3>();
    }
  } else {
    if (use_sm120_s4) {
      dispatch.template operator()<32, 32, 64, 4>();
    } else {
      dispatch.template operator()<32, 32, 64, 3>();
    }
  }
  return true;
}

template <int BK>
__device__ __forceinline__ int32_t SwizzleF32Chunk(int32_t row, int32_t chunk) {
  if constexpr (BK == 32) {
    return chunk ^ (row & 7);
  } else {
    return chunk ^ ((row >> 1) & 3);
  }
}

// V19-7C: Direct Strided-N TF32 TensorCore 1x1 Conv2d dW kernel.
// Active only under INFINITRAIN_ALLOW_TF32=1; preserves strict IEEE FP32.
template <int BM, int BN, int BK, int STAGES>
__global__ __launch_bounds__(128) void Direct1x1PointwiseStridedNDwTf32Kernel(
    const float *__restrict__ x_ptr, const float *__restrict__ dy_ptr,
    float *__restrict__ out_ptr, int32_t N, int32_t C_out, int32_t C_in,
    int32_t HW, int32_t hw_steps, int32_t hw_steps_shift, int32_t split_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((BM == 32 || BM == 64) && (BN == 32 || BN == 64),
                "BM/BN must be 32 or 64");
  static_assert(BK == 16 || BK == 32, "BK must be 16 or 32");
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");

  constexpr int kChunksPerRow = BK / 4;
  constexpr int kChunkShift = (BK == 32) ? 3 : 2;
  constexpr int kALoads = (BM * kChunksPerRow) / 128;
  constexpr int kBLoads = (BN * kChunksPerRow) / 128;
  constexpr int kWM = (BM / 2) / 16;
  constexpr int kWN2 = (BN / 2) / 16;
  constexpr int kKSub = BK / 8;

  __shared__ alignas(128) float sA[STAGES][BM][BK];
  __shared__ alignas(128) float sB[STAGES][BN][BK];

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t s = static_cast<int32_t>(blockIdx.z);
  const int32_t all_steps = N * hw_steps;
  const int32_t step_start = (s * all_steps) / split_n;
  const int32_t step_end = ((s + 1) * all_steps) / split_n;
  const int32_t total_steps = step_end - step_start;
  if (total_steps <= 0) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 1;
  const int32_t warp_n = warp_id & 1;

  const int64_t x_img_stride = static_cast<int64_t>(C_in) * HW;
  const int64_t dy_img_stride = static_cast<int64_t>(C_out) * HW;

  auto load_stage = [&](int32_t stage, int32_t step) {
    const int32_t gstep = step_start + step;
    int32_t n, hw_idx;
    if (hw_steps == 1) {
      n = gstep;
      hw_idx = 0;
    } else if (hw_steps_shift >= 0) {
      n = gstep >> hw_steps_shift;
      hw_idx = gstep & ((1 << hw_steps_shift) - 1);
    } else {
      n = gstep / hw_steps;
      hw_idx = gstep - n * hw_steps;
    }
    const int32_t hw_base = hw_idx * BK;
    const float *dy_n =
        dy_ptr + static_cast<int64_t>(n) * dy_img_stride + hw_base;
    const float *x_n = x_ptr + static_cast<int64_t>(n) * x_img_stride + hw_base;

#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t row = idx >> kChunkShift;
      const int32_t chunk = idx & (kChunksPerRow - 1);
      const int32_t swz = SwizzleF32Chunk<BK>(row, chunk);
      const int32_t co = bm0 + row;
      const bool valid = (co < C_out);
      const void *gptr =
          valid ? static_cast<const void *>(
                      dy_n + static_cast<int64_t>(co) * HW + chunk * 4)
                : static_cast<const void *>(dy_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row][swz * 4]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
#pragma unroll
    for (int i = 0; i < kBLoads; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t row = idx >> kChunkShift;
      const int32_t chunk = idx & (kChunksPerRow - 1);
      const int32_t swz = SwizzleF32Chunk<BK>(row, chunk);
      const int32_t ci = bn0 + row;
      const bool valid = (ci < C_in);
      const void *gptr =
          valid ? static_cast<const void *>(
                      x_n + static_cast<int64_t>(ci) * HW + chunk * 4)
                : static_cast<const void *>(x_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][row][swz * 4]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
  };

  float acc[kWM][kWN2 * 2][4];
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
    for (int wn = 0; wn < kWN2 * 2; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < total_steps) {
      load_stage(st, st);
    }
    CpAsyncCommitGroup();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < total_steps; ++step) {
    CpAsyncWaitGroup<STAGES - 2>();
    __syncthreads();

    const int32_t next_step = step + (STAGES - 1);
    const int32_t next_stage = (STAGES == 2)
                                   ? (cur_stage ^ 1)
                                   : ((cur_stage == 0) ? 2 : (cur_stage - 1));
    if (next_step < total_steps) {
      load_stage(next_stage, next_step);
    }
    CpAsyncCommitGroup();

#pragma unroll
    for (int ks = 0; ks < kKSub; ++ks) {
      uint32_t a_frag[kWM][4];
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
        const int32_t a_row = warp_m * (BM / 2) + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleF32Chunk<BK>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_row][a_swz * 4]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
        a_frag[wm][0] = FloatBitsToTf32(a_frag[wm][0]);
        a_frag[wm][1] = FloatBitsToTf32(a_frag[wm][1]);
        a_frag[wm][2] = FloatBitsToTf32(a_frag[wm][2]);
        a_frag[wm][3] = FloatBitsToTf32(a_frag[wm][3]);
      }
      uint32_t b_frag[kWN2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < kWN2; ++wn2) {
        const int32_t b_row =
            warp_n * (BN / 2) + wn2 * 16 + (((lane >> 4) << 3) | (lane & 7));
        const int32_t b_chunk = ks * 2 + ((lane >> 3) & 1);
        const int32_t b_swz = SwizzleF32Chunk<BK>(b_row, b_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_row][b_swz * 4]));
        LdMatrixX4(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                   b_frag[wn2][3], saddr);
        b_frag[wn2][0] = FloatBitsToTf32(b_frag[wn2][0]);
        b_frag[wn2][1] = FloatBitsToTf32(b_frag[wn2][1]);
        b_frag[wn2][2] = FloatBitsToTf32(b_frag[wn2][2]);
        b_frag[wn2][3] = FloatBitsToTf32(b_frag[wn2][3]);
      }
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < kWN2; ++wn2) {
          MmaM16N8K8Tf32(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                         acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                         a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                         a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K8Tf32(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                         acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                         a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                         a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }

    cur_stage = (STAGES == 2) ? (cur_stage ^ 1)
                              : ((cur_stage == 2) ? 0 : (cur_stage + 1));
  }

  CpAsyncWaitGroup<0>();

  float *dst_base =
      out_ptr + static_cast<int64_t>(s) * static_cast<int64_t>(C_out) * C_in;
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
    const int32_t row0 = bm0 + warp_m * (BM / 2) + wm * 16 + group;
    const int32_t row1 = row0 + 8;
#pragma unroll
    for (int wn = 0; wn < kWN2 * 2; ++wn) {
      const int32_t col = bn0 + warp_n * (BN / 2) + wn * 8 + tid_g * 2;
      if (col + 1 < C_in) {
        if (row0 < C_out) {
          *reinterpret_cast<float2 *>(dst_base +
                                      static_cast<int64_t>(row0) * C_in + col) =
              make_float2(acc[wm][wn][0], acc[wm][wn][1]);
        }
        if (row1 < C_out) {
          *reinterpret_cast<float2 *>(dst_base +
                                      static_cast<int64_t>(row1) * C_in + col) =
              make_float2(acc[wm][wn][2], acc[wm][wn][3]);
        }
      } else if (col < C_in) {
        if (row0 < C_out) {
          dst_base[static_cast<int64_t>(row0) * C_in + col] = acc[wm][wn][0];
        }
        if (row1 < C_out) {
          dst_base[static_cast<int64_t>(row1) * C_in + col] = acc[wm][wn][2];
        }
      }
    }
  }
#else
  (void)x_ptr;
  (void)dy_ptr;
  (void)out_ptr;
  (void)N;
  (void)C_out;
  (void)C_in;
  (void)HW;
  (void)hw_steps;
  (void)hw_steps_shift;
  (void)split_n;
#endif
}

inline bool LaunchDirect1x1PointwiseStridedNDwTf32(
    const Device &device, const float *x_ptr, const float *dy_ptr,
    float *dw_ptr, int64_t N, int64_t C_out, int64_t C_in, int64_t HW,
    cudaStream_t stream) {
  const int mode = GetDirect1x1DwTf32Mode();
  const int64_t min_hw = (mode >= 2) ? 16 : 64;
  if (!AllowConvTf32Env() || mode <= 0 || N < 2 || HW < min_hw ||
      (HW % 16) != 0 || (HW >= 32 && mode == 1 && (HW % 32) != 0) ||
      (C_in % 2) != 0 || !Is16ByteAligned(x_ptr) || !Is16ByteAligned(dy_ptr) ||
      !Is16ByteAligned(dw_ptr) || !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const int64_t target_ctas = GetDirect1x1DwTargetCtas(device.index(), N);
  const int64_t sm_count = GetCachedSmCount(device.index());
  const int64_t w_elems = C_out * C_in;
  const int64_t tiles64 = CEIL_DIV(C_out, 64) * CEIL_DIV(C_in, 64);

  auto dispatch = [&]<int BM, int BN, int BK, int STAGES>() {
    const int32_t split_n = ChooseDirect1x1DwSplitN(N, C_out, C_in, HW, BM, BN,
                                                    BK, target_ctas, sm_count);
    const int32_t hw_steps = static_cast<int32_t>(HW / BK);
    const int32_t hw_steps_shift = ExactLog2OrNeg1(hw_steps);
    float *out_ptr = dw_ptr;
    if (split_n > 1) {
      out_ptr = static_cast<float *>(
          GetConvWorkspace(device, 0,
                           static_cast<size_t>(split_n) *
                               static_cast<size_t>(w_elems) * sizeof(float)));
    }
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(C_in, BN)),
                    static_cast<unsigned int>(CEIL_DIV(C_out, BM)),
                    static_cast<unsigned int>(split_n));
    Direct1x1PointwiseStridedNDwTf32Kernel<BM, BN, BK, STAGES>
        <<<grid, 128, 0, stream>>>(
            x_ptr, dy_ptr, out_ptr, static_cast<int32_t>(N),
            static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
            static_cast<int32_t>(HW), hw_steps, hw_steps_shift, split_n);
    if (split_n > 1) {
      LaunchReduceBatchSum<float>(out_ptr, dw_ptr, split_n, w_elems, stream);
    }
  };

  if ((HW % 32) != 0) {
    dispatch.template operator()<64, 64, 16, 3>();
  } else if (mode == 3) {
    dispatch.template operator()<32, 32, 32, 3>();
  } else if (tiles64 >= 12) {
    dispatch.template operator()<64, 64, 16, 3>();
  } else {
    dispatch.template operator()<32, 32, 32, 3>();
  }
  return true;
}

__device__ __forceinline__ uint32_t PackBf16x2(__nv_bfloat16 lo,
                                               __nv_bfloat16 hi) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

// V21-3: Pure-CUDA PTX TensorCore Direct Stem Conv2d (C_in=3, 3x3, s=1, p=1,
// W=32, H%4==0, C_out in {32, 64}, BF16). Eliminates Im2ColFlat3x3S1P1,
// PermuteCBHW/BCHW, and Turing sm_75 align1 cutlass fallback on BOTH ResNet-18
// (3->64) and MobileNetV2 (3->32) CIFAR stems.
template <int COut>
__global__ __launch_bounds__(
    (COut == 64) ? 256 : 128,
    2) void DirectConv3x3S1P1CIn3FwdBf16Kernel(const __nv_bfloat16
                                                   *__restrict__ x_ptr,
                                               const __nv_bfloat16
                                                   *__restrict__ w_ptr,
                                               __nv_bfloat16
                                                   *__restrict__ y_ptr,
                                               int32_t N, int32_t H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(COut == 32 || COut == 64);
  constexpr int kThreads = (COut == 64) ? 256 : 128;
  constexpr int kOutVecs = (COut == 64) ? 512 : 256;

  union SharedStorage {
    struct {
      alignas(128) __nv_bfloat16 sA[COut][32];
      alignas(128) __nv_bfloat16 sB[32][128];
      alignas(128) __nv_bfloat16 sX[3][6][34];
    } ab;
    alignas(128) __nv_bfloat16 sC[(COut == 64) ? 32 : 16][136];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB = smem.ab.sB;
  auto &sX = smem.ab.sX;

  const int32_t y0 = static_cast<int32_t>(blockIdx.x) * 4;
  const int32_t n = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 2;
  const int32_t warp_n = warp_id & 3;
  const int32_t HW = H * 32;
  const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);

#pragma unroll
  for (int idx = tid; idx < COut * 32; idx += kThreads) {
    const int32_t row = idx >> 5;
    const int32_t k = idx & 31;
    const int32_t chunk = k >> 3;
    const int32_t off = k & 7;
    const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
    sA[row][swz * 8 + off] = (k < 27) ? w_ptr[row * 27 + k] : zero_bf16;
  }

  const __nv_bfloat16 *x_n = x_ptr + static_cast<int64_t>(n) * 3 * HW;
  for (int idx = tid; idx < 3 * 6 * 34; idx += kThreads) {
    const int32_t c = idx / 204;
    const int32_t rem = idx - c * 204;
    const int32_t ry = rem / 34;
    const int32_t rx = rem - ry * 34;
    const int32_t ih = y0 - 1 + ry;
    const int32_t iw = rx - 1;
    sX[c][ry][rx] = (ih >= 0 && ih < H && iw >= 0 && iw < 32)
                        ? x_n[static_cast<int64_t>(c) * HW + ih * 32 + iw]
                        : zero_bf16;
  }
  __syncthreads();

#pragma unroll
  for (int idx = tid; idx < 512; idx += kThreads) {
    const int32_t k_row = idx >> 4;
    const int32_t n_chunk = idx & 15;
    const int32_t swz = n_chunk ^ (k_row & 7);
    if (k_row < 27) {
      const int32_t c = k_row / 9;
      const int32_t r = k_row - c * 9;
      const int32_t kh = r / 3;
      const int32_t kw = r - kh * 3;
      const int32_t dy = n_chunk >> 2;
      const int32_t dx_base = (n_chunk & 3) << 3;
      const __nv_bfloat16 *sx_row = &sX[c][dy + kh][dx_base + kw];
      const uint32_t u0 = PackBf16x2(sx_row[0], sx_row[1]);
      const uint32_t u1 = PackBf16x2(sx_row[2], sx_row[3]);
      const uint32_t u2 = PackBf16x2(sx_row[4], sx_row[5]);
      const uint32_t u3 = PackBf16x2(sx_row[6], sx_row[7]);
      *reinterpret_cast<uint4 *>(&sB[k_row][swz * 8]) =
          make_uint4(u0, u1, u2, u3);
    } else {
      *reinterpret_cast<uint4 *>(&sB[k_row][swz * 8]) =
          make_uint4(0U, 0U, 0U, 0U);
    }
  }
  __syncthreads();

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    uint32_t a_frag[2][4];
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
      const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
      const int32_t a_chunk = ks * 2 + (lane >> 4);
      const int32_t a_swz = SwizzleBf16Chunk<32>(a_row, a_chunk);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[a_row][a_swz * 8]));
      LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                 saddr);
    }
    uint32_t b_frag[2][4];
#pragma unroll
    for (int wn2 = 0; wn2 < 2; ++wn2) {
      const int32_t b_k_row = ks * 16 + (lane & 15);
      const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
      const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[b_k_row][b_swz * 8]));
      LdMatrixX4Trans(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                      b_frag[wn2][3], saddr);
    }
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                        acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                        a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                        a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
        MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                        acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                        a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                        a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
      }
    }
  }
  __syncthreads();

  __nv_bfloat16 *y_n = y_ptr + static_cast<int64_t>(n) * COut * HW +
                       static_cast<int64_t>(y0) * 32;
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC[lrow0][col]) =
          __float22bfloat162_rn(make_float2(acc[wm][wn][0], acc[wm][wn][1]));
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC[lrow1][col]) =
          __float22bfloat162_rn(make_float2(acc[wm][wn][2], acc[wm][wn][3]));
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < kOutVecs; idx += kThreads) {
      const int32_t lrow = idx >> 4;
      const int32_t col = (idx & 15) << 3;
      const int32_t g_row = (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
      *reinterpret_cast<uint4 *>(y_n + static_cast<int64_t>(g_row) * HW + col) =
          *reinterpret_cast<const uint4 *>(&smem.sC[lrow][col]);
    }
    if (wm == 0) {
      __syncthreads();
    }
  }
#else
  (void)x_ptr;
  (void)w_ptr;
  (void)y_ptr;
  (void)N;
  (void)H;
#endif
}

template <int COut>
__global__ __launch_bounds__(128, 2) void DirectConv3x3S1P1CIn3DwBf16Kernel(
    const __nv_bfloat16 *__restrict__ x_ptr,
    const __nv_bfloat16 *__restrict__ dy_ptr, float *__restrict__ out_ptr,
    int32_t N, int32_t H, int32_t strips_per_img, int32_t split_s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(COut == 32 || COut == 64);
  constexpr int kWM = (COut == 64) ? 2 : 1;
  constexpr int kALoads = (COut * 8) / 128;

  __shared__ alignas(128) __nv_bfloat16 sA[COut][64];
  __shared__ alignas(128) __nv_bfloat16 sB[32][64];
  __shared__ alignas(128) __nv_bfloat16 sX[3][6][34];

  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const int32_t all_strips = N * strips_per_img;
  const int32_t st_start = (s * all_strips) / split_s;
  const int32_t st_end = ((s + 1) * all_strips) / split_s;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 1;
  const int32_t warp_n = warp_id & 1;
  const int32_t HW = H * 32;
  const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);

  float acc[kWM][2][4];
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

  for (int32_t st = st_start; st < st_end; ++st) {
    const int32_t n = st / strips_per_img;
    const int32_t y_tile = st - n * strips_per_img;
    const int32_t y0 = y_tile * 4;
    const __nv_bfloat16 *x_n = x_ptr + static_cast<int64_t>(n) * 3 * HW;
    const __nv_bfloat16 *dy_n = dy_ptr + static_cast<int64_t>(n) * COut * HW;

    for (int idx = tid; idx < 3 * 6 * 34; idx += 128) {
      const int32_t c = idx / 204;
      const int32_t rem = idx - c * 204;
      const int32_t ry = rem / 34;
      const int32_t rx = rem - ry * 34;
      const int32_t ih = y0 - 1 + ry;
      const int32_t iw = rx - 1;
      sX[c][ry][rx] = (ih >= 0 && ih < H && iw >= 0 && iw < 32)
                          ? x_n[static_cast<int64_t>(c) * HW + ih * 32 + iw]
                          : zero_bf16;
    }
    __syncthreads();

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int32_t pix_base = (y0 + half * 2) * 32;
#pragma unroll
      for (int i = 0; i < kALoads; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> 3;
        const int32_t chunk = idx & 7;
        const int32_t swz = SwizzleBf16Chunk<64>(row, chunk);
        const void *gptr = static_cast<const void *>(
            dy_n + static_cast<int64_t>(row) * HW + pix_base + chunk * 8);
        const uint32_t saddr =
            static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][swz * 8]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :
                     : "r"(saddr), "l"(gptr));
      }
      CpAsyncCommitGroup();

#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t k_row = idx >> 3;
        const int32_t chunk = idx & 7;
        const int32_t swz = SwizzleBf16Chunk<64>(k_row, chunk);
        if (k_row < 27) {
          const int32_t c = k_row / 9;
          const int32_t r = k_row - c * 9;
          const int32_t kh = r / 3;
          const int32_t kw = r - kh * 3;
          const int32_t dy = half * 2 + (chunk >> 2);
          const int32_t dx_base = (chunk & 3) << 3;
          const __nv_bfloat16 *sx_row = &sX[c][dy + kh][dx_base + kw];
          const uint32_t u0 = PackBf16x2(sx_row[0], sx_row[1]);
          const uint32_t u1 = PackBf16x2(sx_row[2], sx_row[3]);
          const uint32_t u2 = PackBf16x2(sx_row[4], sx_row[5]);
          const uint32_t u3 = PackBf16x2(sx_row[6], sx_row[7]);
          *reinterpret_cast<uint4 *>(&sB[k_row][swz * 8]) =
              make_uint4(u0, u1, u2, u3);
        } else {
          *reinterpret_cast<uint4 *>(&sB[k_row][swz * 8]) =
              make_uint4(0U, 0U, 0U, 0U);
        }
      }
      CpAsyncWaitGroup<0>();
      __syncthreads();

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a_frag[kWM][4];
#pragma unroll
        for (int wm = 0; wm < kWM; ++wm) {
          const int32_t a_row = warp_m * (COut / 2) + wm * 16 + (lane & 15);
          const int32_t a_chunk = ks * 2 + (lane >> 4);
          const int32_t a_swz = SwizzleBf16Chunk<64>(a_row, a_chunk);
          const uint32_t saddr = static_cast<uint32_t>(
              __cvta_generic_to_shared(&sA[a_row][a_swz * 8]));
          LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                     saddr);
        }
        uint32_t b_frag[4];
        const int32_t b_row = warp_n * 16 + (((lane >> 4) << 3) | (lane & 7));
        const int32_t b_chunk = ks * 2 + ((lane >> 3) & 1);
        const int32_t b_swz = SwizzleBf16Chunk<64>(b_row, b_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[b_row][b_swz * 8]));
        LdMatrixX4(b_frag[0], b_frag[1], b_frag[2], b_frag[3], saddr);
#pragma unroll
        for (int wm = 0; wm < kWM; ++wm) {
          MmaM16N8K16Bf16(acc[wm][0][0], acc[wm][0][1], acc[wm][0][2],
                          acc[wm][0][3], a_frag[wm][0], a_frag[wm][1],
                          a_frag[wm][2], a_frag[wm][3], b_frag[0], b_frag[1]);
          MmaM16N8K16Bf16(acc[wm][1][0], acc[wm][1][1], acc[wm][1][2],
                          acc[wm][1][3], a_frag[wm][0], a_frag[wm][1],
                          a_frag[wm][2], a_frag[wm][3], b_frag[2], b_frag[3]);
        }
      }
      __syncthreads();
    }
  }

  float *dst_base = out_ptr + static_cast<int64_t>(s) * (COut * 27);
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
    const int32_t row0 = warp_m * (COut / 2) + wm * 16 + group;
    const int32_t row1 = row0 + 8;
#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
      const int32_t col = warp_n * 16 + wn * 8 + tid_g * 2;
      if (col < 27) {
        dst_base[row0 * 27 + col] = acc[wm][wn][0];
        dst_base[row1 * 27 + col] = acc[wm][wn][2];
      }
      if (col + 1 < 27) {
        dst_base[row0 * 27 + col + 1] = acc[wm][wn][1];
        dst_base[row1 * 27 + col + 1] = acc[wm][wn][3];
      }
    }
  }
#else
  (void)x_ptr;
  (void)dy_ptr;
  (void)out_ptr;
  (void)N;
  (void)H;
  (void)strips_per_img;
  (void)split_s;
#endif
}

inline bool LaunchDirectConv3x3S1P1CIn3FwdBf16(
    const Device &device, const __nv_bfloat16 *x_ptr,
    const __nv_bfloat16 *w_ptr, __nv_bfloat16 *y_ptr, int64_t N, int64_t C_out,
    int64_t C_in, int64_t H_in, int64_t W_in, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW,
    int64_t groups, cudaStream_t stream) {
  if (GetDirectCIn3TcMode() <= 0 || groups != 1 || C_in != 3 ||
      (C_out != 32 && C_out != 64) || kH != 3 || kW != 3 || sH != 1 ||
      sW != 1 || pH != 1 || pW != 1 || dH != 1 || dW != 1 || W_in != 32 ||
      H_in < 4 || (H_in % 4) != 0 || N < 1 || !Is16ByteAligned(y_ptr) ||
      !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>(H_in / 4),
                  static_cast<unsigned int>(N), 1);
  if (C_out == 64) {
    DirectConv3x3S1P1CIn3FwdBf16Kernel<64>
        <<<grid, 256, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(N),
                                   static_cast<int32_t>(H_in));
  } else {
    DirectConv3x3S1P1CIn3FwdBf16Kernel<32>
        <<<grid, 128, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(N),
                                   static_cast<int32_t>(H_in));
  }
  return true;
}

inline bool LaunchDirectConv3x3S1P1CIn3DwBf16(
    const Device &device, const __nv_bfloat16 *x_ptr,
    const __nv_bfloat16 *dy_ptr, float *dw_ptr, int64_t N, int64_t C_out,
    int64_t C_in, int64_t H_in, int64_t W_in, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW,
    int64_t groups, cudaStream_t stream) {
  const int mode = GetDirectCIn3TcMode();
  if (mode <= 0 || groups != 1 || C_in != 3 || (C_out != 32 && C_out != 64) ||
      kH != 3 || kW != 3 || sH != 1 || sW != 1 || pH != 1 || pW != 1 ||
      dH != 1 || dW != 1 || W_in != 32 || H_in < 4 || (H_in % 4) != 0 ||
      N < 1 || !Is16ByteAligned(dy_ptr) || !Is16ByteAligned(dw_ptr) ||
      !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const int64_t strips_per_img = H_in / 4;
  const int64_t all_strips = N * strips_per_img;
  const int64_t sm_count = GetCachedSmCount(device.index());
  int64_t want_s = sm_count;
  if (mode == 2) {
    want_s = sm_count * 2;
  } else if (mode == 3) {
    want_s = 512;
  } else if (mode == 4) {
    want_s = 256;
  }
  const int32_t split_s =
      static_cast<int32_t>(std::max<int64_t>(1, std::min(all_strips, want_s)));
  const int64_t w_elems = C_out * 27;
  float *out_ptr = dw_ptr;
  if (split_s > 1) {
    out_ptr = static_cast<float *>(
        GetConvWorkspace(device, 0,
                         static_cast<size_t>(split_s) *
                             static_cast<size_t>(w_elems) * sizeof(float)));
  }
  const dim3 grid(static_cast<unsigned int>(split_s), 1, 1);
  if (C_out == 64) {
    DirectConv3x3S1P1CIn3DwBf16Kernel<64><<<grid, 128, 0, stream>>>(
        x_ptr, dy_ptr, out_ptr, static_cast<int32_t>(N),
        static_cast<int32_t>(H_in), static_cast<int32_t>(strips_per_img),
        split_s);
  } else {
    DirectConv3x3S1P1CIn3DwBf16Kernel<32><<<grid, 128, 0, stream>>>(
        x_ptr, dy_ptr, out_ptr, static_cast<int32_t>(N),
        static_cast<int32_t>(H_in), static_cast<int32_t>(strips_per_img),
        split_s);
  }
  if (split_s > 1) {
    LaunchReduceBatchSum<float>(out_ptr, dw_ptr, split_s, w_elems, stream);
  }
  return true;
}

__device__ __forceinline__ uint32_t PackLow16Pair(uint32_t a, uint32_t b) {
  return (a & 0xFFFFU) | ((b & 0xFFFFU) << 16);
}

__device__ __forceinline__ uint4 PackEven8Bf16(uint4 v0, uint4 v1) {
  return make_uint4(PackLow16Pair(v0.x, v0.y), PackLow16Pair(v0.z, v0.w),
                    PackLow16Pair(v1.x, v1.y), PackLow16Pair(v1.z, v1.w));
}

__device__ __forceinline__ uint32_t PackHigh16Pair(uint32_t a, uint32_t b) {
  return (a >> 16) | (b & 0xFFFF0000U);
}

__device__ __forceinline__ uint4 PackOdd8Bf16(uint4 v0, uint4 v1) {
  return make_uint4(PackHigh16Pair(v0.x, v0.y), PackHigh16Pair(v0.z, v0.w),
                    PackHigh16Pair(v1.x, v1.y), PackHigh16Pair(v1.z, v1.w));
}

__device__ __forceinline__ void PackEvenOdd8Bf16(uint4 v0, uint4 v1,
                                                 uint4 &even8, uint4 &odd8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  even8 = make_uint4(
      __byte_perm(v0.x, v0.y, 0x5410U), __byte_perm(v0.z, v0.w, 0x5410U),
      __byte_perm(v1.x, v1.y, 0x5410U), __byte_perm(v1.z, v1.w, 0x5410U));
  odd8 = make_uint4(
      __byte_perm(v0.x, v0.y, 0x7632U), __byte_perm(v0.z, v0.w, 0x7632U),
      __byte_perm(v1.x, v1.y, 0x7632U), __byte_perm(v1.z, v1.w, 0x7632U));
#else
  even8 = PackEven8Bf16(v0, v1);
  odd8 = PackOdd8Bf16(v0, v1);
#endif
}

inline bool CanBypassS2_3x3Bf16Cache(DataType dtype, int64_t N, int64_t C_out,
                                     int64_t C_in, int64_t H_in, int64_t W_in,
                                     int64_t H_out, int64_t W_out, int64_t kH,
                                     int64_t kW, int64_t sH, int64_t sW,
                                     int64_t pH, int64_t pW, int64_t dH,
                                     int64_t dW, int64_t groups, bool has_bias,
                                     int device_idx) {
  const int mode = GetV24DirectS2_3x3Mode();
  if (mode <= 0) {
    return false;
  }
  const int64_t m_flat = N * H_out * W_out;
  const bool side_ok = (W_out == 8 || W_out == 16) && m_flat >= 16384;
  return dtype == DataType::kBFLOAT16 && !has_bias && groups == 1 && kH == 3 &&
         kW == 3 && sH == 2 && sW == 2 && pH == 1 && pW == 1 && dH == 1 &&
         dW == 1 && H_in == 2 * H_out && W_in == 2 * W_out && H_out == W_out &&
         side_ok && (C_in % 32) == 0 && (C_out % 32) == 0 && C_in >= 64 &&
         C_out >= 64 && N >= 2 && (N % 2) == 0 &&
         DeviceSupportsAmpereMma(device_idx);
}

__device__ __forceinline__ uint32_t AddBf16LowLane(uint32_t pair, float delta) {
  const __nv_bfloat16 lo =
      __ushort_as_bfloat16(static_cast<unsigned short>(pair & 0xFFFFU));
  const __nv_bfloat16 sum = __float2bfloat16(__bfloat162float(lo) + delta);
  return (pair & 0xFFFF0000U) |
         static_cast<uint32_t>(__bfloat16_as_ushort(sum));
}

inline bool CanBypassS2_1x1Bf16Cache(DataType dtype, int64_t N, int64_t C_out,
                                     int64_t C_in, int64_t H_in, int64_t W_in,
                                     int64_t H_out, int64_t W_out, int64_t kH,
                                     int64_t kW, int64_t sH, int64_t sW,
                                     int64_t pH, int64_t pW, int64_t dH,
                                     int64_t dW, int64_t groups, bool has_bias,
                                     int device_idx) {
  const int64_t HW_out = H_out * W_out;
  const bool valid_hw = (HW_out >= 64 && (HW_out & (HW_out - 1)) == 0) ||
                        (HW_out == 16 && (N % 2) == 0 && N >= 2);
  return GetDirect1x1S2TcMode() > 0 && dtype == DataType::kBFLOAT16 &&
         !has_bias && groups == 1 && kH == 1 && kW == 1 && sH == 2 && sW == 2 &&
         pH == 0 && pW == 0 && dH == 1 && dW == 1 && H_in == 2 * H_out &&
         W_in == 2 * W_out && W_out >= 4 && (W_out & (W_out - 1)) == 0 &&
         valid_hw && (C_in % 8) == 0 && (C_out % 8) == 0 && C_in >= 32 &&
         C_out >= 32 && N >= 1 && DeviceSupportsAmpereMma(device_idx);
}

// V21-4: Direct Pure-CUDA PTX TensorCore 1x1 Stride-2 Forward (BF16).
// Eliminates Im2ColFlat1x1S2, cached_col allocation (~14.7 MB on ResNet-18),
// cuBLAS/CUTLASS GEMM, and PermuteCBHWtoBCHW in one fused kernel.
template <int BN>
__global__ __launch_bounds__(
    (BN == 128) ? 256 : 128,
    2) void Direct1x1S2FwdBf16Kernel(const __nv_bfloat16 *__restrict__ w_ptr,
                                     const __nv_bfloat16 *__restrict__ x_ptr,
                                     __nv_bfloat16 *__restrict__ y_ptr,
                                     int32_t N, int32_t C_out, int32_t C_in,
                                     int32_t W_in, int32_t HW_in, int32_t W_out,
                                     int32_t w_out_shift, int32_t HW_out,
                                     int32_t hw_out_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(BN == 64 || BN == 128);
  constexpr int BM = 64;
  constexpr int BK = 32;
  constexpr int kThreads = (BN == 128) ? 256 : 128;
  constexpr int kWarpNShift = (BN == 128) ? 2 : 1;
  constexpr int kALoads = (BM * 4) / kThreads;
  constexpr int kBChunks = BN / 8;
  constexpr int kBChunkShift = (BN == 128) ? 4 : 3;

  union SharedStorage {
    struct {
      alignas(128) __nv_bfloat16 sA[2][BM * BK];
      alignas(128) __nv_bfloat16 sB[2][BK][BN];
    } ab;
    alignas(128) __nv_bfloat16 sC[32][BN + 8];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB = smem.ab.sB;

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> kWarpNShift;
  const int32_t warp_n = warp_id & ((1 << kWarpNShift) - 1);

  const int32_t k_steps = (C_in + BK - 1) / BK;
  const int32_t hw_out_mask = HW_out - 1;
  const int32_t w_out_mask = W_out - 1;
  const int32_t second_off = (W_out == 4) ? 16 : 8;
  const int64_t x_img_stride = static_cast<int64_t>(C_in) * HW_in;
  const int64_t y_img_stride = static_cast<int64_t>(C_out) * HW_out;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t row = idx >> 2;
      const int32_t chunk = idx & 3;
      const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
      const int32_t m_idx = bm0 + row;
      const int32_t k_idx = bk0 + chunk * 8;
      const bool valid = (m_idx < C_out) && (k_idx < C_in);
      const void *gptr =
          valid ? static_cast<const void *>(
                      w_ptr + static_cast<int64_t>(m_idx) * C_in + k_idx)
                : static_cast<const void *>(w_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row * 32 + swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
    CpAsyncCommitGroup();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t k_row = idx >> kBChunkShift;
      const int32_t n_chunk = idx & (kBChunks - 1);
      const int32_t swz = n_chunk ^ (k_row & 7);
      const int32_t k_idx = bk0 + k_row;
      const int32_t scol = bn0 + n_chunk * 8;
      const int32_t n_img = scol >> hw_out_shift;
      const int32_t hw_off = scol & hw_out_mask;
      if (k_idx < C_in && n_img < N) {
        const int32_t oh = hw_off >> w_out_shift;
        const int32_t ow = hw_off & w_out_mask;
        const __nv_bfloat16 *p0 =
            x_ptr + static_cast<int64_t>(n_img) * x_img_stride +
            static_cast<int64_t>(k_idx) * HW_in +
            static_cast<int64_t>(oh * 2) * W_in + (ow * 2);
        const uint4 v0 = *reinterpret_cast<const uint4 *>(p0);
        const uint4 v1 = *reinterpret_cast<const uint4 *>(p0 + second_off);
        *reinterpret_cast<uint4 *>(&sB[stage][k_row][swz * 8]) =
            PackEven8Bf16(v0, v1);
      } else {
        *reinterpret_cast<uint4 *>(&sB[stage][k_row][swz * 8]) =
            make_uint4(0U, 0U, 0U, 0U);
      }
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

  if (k_steps > 0) {
    load_stage(0, 0);
    CpAsyncWaitGroup<0>();
    __syncthreads();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < k_steps; ++step) {
    const int32_t next_step = step + 1;
    const int32_t next_stage = cur_stage ^ 1;
    if (next_step < k_steps) {
      load_stage(next_stage, next_step);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleBf16Chunk<32>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_row * 32 + a_swz * 8]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
      }
      uint32_t b_frag[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_k_row = ks * 16 + (lane & 15);
        const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
        const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_k_row][b_swz * 8]));
        LdMatrixX4Trans(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                        b_frag[wn2][3], saddr);
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }

    if (next_step < k_steps) {
      CpAsyncWaitGroup<0>();
    }
    __syncthreads();
    cur_stage = next_stage;
  }

  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
  constexpr int kOutChunks = 32 * kBChunks;
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC[lrow0][col]) =
          __float22bfloat162_rn(make_float2(acc[wm][wn][0], acc[wm][wn][1]));
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC[lrow1][col]) =
          __float22bfloat162_rn(make_float2(acc[wm][wn][2], acc[wm][wn][3]));
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < kOutChunks; idx += kThreads) {
      const int32_t lrow = idx >> kBChunkShift;
      const int32_t col = (idx & (kBChunks - 1)) << 3;
      const int32_t g_row = bm0 + (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
      const int32_t scol = bn0 + col;
      const int32_t n_img = scol >> hw_out_shift;
      const int32_t hw_off = scol & hw_out_mask;
      if (g_row < C_out && n_img < N) {
        *reinterpret_cast<uint4 *>(
            y_ptr + static_cast<int64_t>(n_img) * y_img_stride +
            static_cast<int64_t>(g_row) * HW_out + hw_off) =
            *reinterpret_cast<const uint4 *>(&smem.sC[lrow][col]);
      }
    }
    if (wm == 0) {
      __syncthreads();
    }
  }
#else
  (void)w_ptr;
  (void)x_ptr;
  (void)y_ptr;
  (void)N;
  (void)C_out;
  (void)C_in;
  (void)W_in;
  (void)HW_in;
  (void)W_out;
  (void)w_out_shift;
  (void)HW_out;
  (void)hw_out_shift;
#endif
}

// V21-4: Direct Pure-CUDA PTX TensorCore 1x1 Stride-2 BackwardInput (BF16).
// 3-stage cp.async on W^T and contiguous dY, with coalesced stride-2 scatte
// (Accum=false zeros odd rows & odd cols in-place; Accum=true performs 16B
// even-lane FP32 RMW leaving odd cols & odd rows completely untouched).
template <int BN, bool Accum>
__global__ __launch_bounds__(
    (BN == 128) ? 256 : 128,
    2) void Direct1x1S2BwdInputBf16Kernel(const __nv_bfloat16
                                              *__restrict__ w_ptr,
                                          const __nv_bfloat16
                                              *__restrict__ dy_ptr,
                                          __nv_bfloat16 *__restrict__ dx_ptr,
                                          int32_t N, int32_t C_in,
                                          int32_t C_out, int32_t W_in,
                                          int32_t HW_in, int32_t W_out,
                                          int32_t w_out_shift, int32_t HW_out,
                                          int32_t hw_out_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(BN == 64 || BN == 128);
  constexpr int BM = 64;
  constexpr int BK = 32;
  constexpr int STAGES = 3;
  constexpr int kThreads = (BN == 128) ? 256 : 128;
  constexpr int kWarpNShift = (BN == 128) ? 2 : 1;
  constexpr int kALoads = (BM * 4) / kThreads;
  constexpr int kBChunks = BN / 8;
  constexpr int kBChunkShift = (BN == 128) ? 4 : 3;

  union SharedStorage {
    struct {
      alignas(128) __nv_bfloat16 sA[STAGES][BM * BK];
      alignas(128) __nv_bfloat16 sB[STAGES][BK][BN];
    } ab;
    alignas(128) __nv_bfloat16 sC_bf16[32][BN + 8];
    alignas(128) float sC_f32[32][BN + 4];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB = smem.ab.sB;

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> kWarpNShift;
  const int32_t warp_n = warp_id & ((1 << kWarpNShift) - 1);

  const int32_t k_steps = (C_out + BK - 1) / BK;
  const int32_t hw_out_mask = HW_out - 1;
  const int32_t w_out_mask = W_out - 1;
  const int32_t second_off = (W_out == 4) ? 16 : 8;
  const int64_t dy_img_stride = static_cast<int64_t>(C_out) * HW_out;
  const int64_t dx_img_stride = static_cast<int64_t>(C_in) * HW_in;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t row = idx >> 3;
      const int32_t chunk = idx & 7;
      const int32_t swz = SwizzleBf16Chunk<64>(row, chunk);
      const int32_t k_idx = bk0 + row;
      const int32_t m_idx = bm0 + chunk * 8;
      const bool valid = (k_idx < C_out) && (m_idx < C_in);
      const void *gptr =
          valid ? static_cast<const void *>(
                      w_ptr + static_cast<int64_t>(k_idx) * C_in + m_idx)
                : static_cast<const void *>(w_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row * 64 + swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t k_row = idx >> kBChunkShift;
      const int32_t n_chunk = idx & (kBChunks - 1);
      const int32_t swz = n_chunk ^ (k_row & 7);
      const int32_t k_idx = bk0 + k_row;
      const int32_t scol = bn0 + n_chunk * 8;
      const int32_t n_img = scol >> hw_out_shift;
      const int32_t hw_off = scol & hw_out_mask;
      const bool valid = (k_idx < C_out) && (n_img < N);
      const void *gptr =
          valid ? static_cast<const void *>(
                      dy_ptr + static_cast<int64_t>(n_img) * dy_img_stride +
                      static_cast<int64_t>(k_idx) * HW_out + hw_off)
                : static_cast<const void *>(dy_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][k_row][swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < k_steps) {
      load_stage(st, st);
    }
    CpAsyncCommitGroup();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < k_steps; ++step) {
    CpAsyncWaitGroup<STAGES - 2>();
    __syncthreads();

    const int32_t next_step = step + (STAGES - 1);
    const int32_t next_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
    if (next_step < k_steps) {
      load_stage(next_stage, next_step);
    }
    CpAsyncCommitGroup();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
        const int32_t a_m_chunk =
            ((warp_m * 32 + wm * 16) >> 3) + ((lane >> 3) & 1);
        const int32_t a_swz = SwizzleBf16Chunk<64>(a_k_row, a_m_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_k_row * 64 + a_swz * 8]));
        LdMatrixX4Trans(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                        a_frag[wm][3], saddr);
      }
      uint32_t b_frag[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_k_row = ks * 16 + (lane & 15);
        const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
        const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_k_row][b_swz * 8]));
        LdMatrixX4Trans(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                        b_frag[wn2][3], saddr);
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }

    cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
  }

  CpAsyncWaitGroup<0>();
  __syncthreads();

  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
  constexpr int kOutChunks = 32 * kBChunks;
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
    if constexpr (!Accum) {
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
        *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow0][col]) =
            __float22bfloat162_rn(make_float2(acc[wm][wn][0], acc[wm][wn][1]));
        *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow1][col]) =
            __float22bfloat162_rn(make_float2(acc[wm][wn][2], acc[wm][wn][3]));
      }
      __syncthreads();
#pragma unroll
      for (int idx = tid; idx < kOutChunks; idx += kThreads) {
        const int32_t lrow = idx >> kBChunkShift;
        const int32_t col = (idx & (kBChunks - 1)) << 3;
        const int32_t g_row = bm0 + (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
        const int32_t scol = bn0 + col;
        const int32_t n_img = scol >> hw_out_shift;
        const int32_t hw_off = scol & hw_out_mask;
        if (g_row < C_in && n_img < N) {
          const int32_t oh = hw_off >> w_out_shift;
          const int32_t ow = hw_off & w_out_mask;
          __nv_bfloat16 *p0 = dx_ptr +
                              static_cast<int64_t>(n_img) * dx_img_stride +
                              static_cast<int64_t>(g_row) * HW_in +
                              static_cast<int64_t>(oh * 2) * W_in + (ow * 2);
          __nv_bfloat16 *p1 = p0 + second_off;
          const uint4 val =
              *reinterpret_cast<const uint4 *>(&smem.sC_bf16[lrow][col]);
          *reinterpret_cast<uint4 *>(p0) = make_uint4(
              val.x & 0xFFFFU, val.x >> 16, val.y & 0xFFFFU, val.y >> 16);
          *reinterpret_cast<uint4 *>(p1) = make_uint4(
              val.z & 0xFFFFU, val.z >> 16, val.w & 0xFFFFU, val.w >> 16);
          const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
          *reinterpret_cast<uint4 *>(p0 + W_in) = z4;
          *reinterpret_cast<uint4 *>(p1 + W_in) = z4;
        }
      }
    } else {
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
        smem.sC_f32[lrow0][col] = acc[wm][wn][0];
        smem.sC_f32[lrow0][col + 1] = acc[wm][wn][1];
        smem.sC_f32[lrow1][col] = acc[wm][wn][2];
        smem.sC_f32[lrow1][col + 1] = acc[wm][wn][3];
      }
      __syncthreads();
#pragma unroll
      for (int idx = tid; idx < kOutChunks; idx += kThreads) {
        const int32_t lrow = idx >> kBChunkShift;
        const int32_t col = (idx & (kBChunks - 1)) << 3;
        const int32_t g_row = bm0 + (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
        const int32_t scol = bn0 + col;
        const int32_t n_img = scol >> hw_out_shift;
        const int32_t hw_off = scol & hw_out_mask;
        if (g_row < C_in && n_img < N) {
          const int32_t oh = hw_off >> w_out_shift;
          const int32_t ow = hw_off & w_out_mask;
          __nv_bfloat16 *p0 = dx_ptr +
                              static_cast<int64_t>(n_img) * dx_img_stride +
                              static_cast<int64_t>(g_row) * HW_in +
                              static_cast<int64_t>(oh * 2) * W_in + (ow * 2);
          __nv_bfloat16 *p1 = p0 + second_off;
          uint4 old0 = *reinterpret_cast<const uint4 *>(p0);
          uint4 old1 = *reinterpret_cast<const uint4 *>(p1);
          const float4 f0 =
              *reinterpret_cast<const float4 *>(&smem.sC_f32[lrow][col]);
          const float4 f1 =
              *reinterpret_cast<const float4 *>(&smem.sC_f32[lrow][col + 4]);
          old0.x = AddBf16LowLane(old0.x, f0.x);
          old0.y = AddBf16LowLane(old0.y, f0.y);
          old0.z = AddBf16LowLane(old0.z, f0.z);
          old0.w = AddBf16LowLane(old0.w, f0.w);
          old1.x = AddBf16LowLane(old1.x, f1.x);
          old1.y = AddBf16LowLane(old1.y, f1.y);
          old1.z = AddBf16LowLane(old1.z, f1.z);
          old1.w = AddBf16LowLane(old1.w, f1.w);
          *reinterpret_cast<uint4 *>(p0) = old0;
          *reinterpret_cast<uint4 *>(p1) = old1;
        }
      }
    }
    if (wm == 0) {
      __syncthreads();
    }
  }
#else
  (void)w_ptr;
  (void)dy_ptr;
  (void)dx_ptr;
  (void)N;
  (void)C_in;
  (void)C_out;
  (void)W_in;
  (void)HW_in;
  (void)W_out;
  (void)w_out_shift;
  (void)HW_out;
  (void)hw_out_shift;
#endif
}

// V21-4 + V23-3E: Direct Pure-CUDA PTX TensorCore 1x1 Stride-2 BackwardWeight
// (BF16). Eliminates cached_col read, PermuteBCHWtoCBHW on dY, and cuBLAS GEMM.
// Supports BK=32 (!Is4x4) with 16KB SMEM (4 CTAs/SM) and register-prefetched X
// loads overlapped with TensorCore MMA!
template <int BK, bool Is4x4>
__global__ __launch_bounds__(
    128, (!Is4x4 && BK == 32)
             ? 3
             : 2) void Direct1x1S2DwBf16Kernel(const __nv_bfloat16
                                                   *__restrict__ x_ptr,
                                               const __nv_bfloat16
                                                   *__restrict__ dy_ptr,
                                               float *__restrict__ out_ptr,
                                               int32_t N, int32_t C_out,
                                               int32_t C_in, int32_t W_in,
                                               int32_t HW_in, int32_t W_out,
                                               int32_t w_out_shift,
                                               int32_t HW_out, int32_t hw_steps,
                                               int32_t hw_steps_shift,
                                               int32_t split_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((!Is4x4 && (BK == 64 || BK == 32)) || (Is4x4 && BK == 32));
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int kChunksPerRow = BK / 8;
  constexpr int kChunkShift = (BK == 64) ? 3 : 2;
  constexpr int kALoads = (BM * kChunksPerRow) / 128;
  constexpr int kBLoads = (BN * kChunksPerRow) / 128;
  constexpr int kKSub = BK / 16;

  __shared__ alignas(128) __nv_bfloat16 sA[2][BM][BK];
  __shared__ alignas(128) __nv_bfloat16 sB[2][BN][BK];

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t s = static_cast<int32_t>(blockIdx.z);
  const int32_t all_steps = Is4x4 ? (N >> 1) : (N * hw_steps);
  const int32_t step_start = (s * all_steps) / split_n;
  const int32_t step_end = ((s + 1) * all_steps) / split_n;
  const int32_t total_steps = step_end - step_start;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 1;
  const int32_t warp_n = warp_id & 1;

  const int32_t w_out_mask = W_out - 1;
  const int32_t second_off = (W_out == 4) ? 16 : 8;
  const int64_t x_img_stride = static_cast<int64_t>(C_in) * HW_in;
  const int64_t dy_img_stride = static_cast<int64_t>(C_out) * HW_out;

  auto load_a_stage = [&](int32_t stage, int32_t local_step) {
    const int32_t gstep = step_start + local_step;
    if constexpr (Is4x4) {
      const int32_t n_base = gstep * 2;
#pragma unroll
      for (int i = 0; i < kALoads; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> kChunkShift;
        const int32_t chunk = idx & (kChunksPerRow - 1);
        const int32_t swz = SwizzleBf16Chunk<BK>(row, chunk);
        const int32_t co = bm0 + row;
        const int32_t n_img = n_base + (chunk >> 1);
        const int32_t half_img = chunk & 1;
        const bool valid = (co < C_out) && (n_img < N);
        const void *gptr =
            valid ? static_cast<const void *>(
                        dy_ptr + static_cast<int64_t>(n_img) * dy_img_stride +
                        static_cast<int64_t>(co) * 16 + half_img * 8)
                  : static_cast<const void *>(dy_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row][swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
      CpAsyncCommitGroup();
    } else {
      const int32_t n_img = gstep >> hw_steps_shift;
      const int32_t hw_base = (gstep & (hw_steps - 1)) * BK;
      const __nv_bfloat16 *dy_n =
          dy_ptr + static_cast<int64_t>(n_img) * dy_img_stride + hw_base;
#pragma unroll
      for (int i = 0; i < kALoads; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> kChunkShift;
        const int32_t chunk = idx & (kChunksPerRow - 1);
        const int32_t swz = SwizzleBf16Chunk<BK>(row, chunk);
        const int32_t co = bm0 + row;
        const bool valid = (co < C_out);
        const void *gptr =
            valid ? static_cast<const void *>(
                        dy_n + static_cast<int64_t>(co) * HW_out + chunk * 8)
                  : static_cast<const void *>(dy_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row][swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
      CpAsyncCommitGroup();
    }
  };

  auto load_b_stage = [&](int32_t stage, int32_t local_step) {
    const int32_t gstep = step_start + local_step;
    if constexpr (Is4x4) {
      const int32_t n_base = gstep * 2;
#pragma unroll
      for (int i = 0; i < kBLoads; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> kChunkShift;
        const int32_t chunk = idx & (kChunksPerRow - 1);
        const int32_t swz = SwizzleBf16Chunk<BK>(row, chunk);
        const int32_t ci = bn0 + row;
        const int32_t n_img = n_base + (chunk >> 1);
        const int32_t half_img = chunk & 1;
        if (ci < C_in && n_img < N) {
          const __nv_bfloat16 *p0 =
              x_ptr + static_cast<int64_t>(n_img) * x_img_stride +
              static_cast<int64_t>(ci) * 64 + half_img * 32;
          const uint4 v0 = *reinterpret_cast<const uint4 *>(p0);
          const uint4 v1 = *reinterpret_cast<const uint4 *>(p0 + 16);
          *reinterpret_cast<uint4 *>(&sB[stage][row][swz * 8]) =
              PackEven8Bf16(v0, v1);
        } else {
          *reinterpret_cast<uint4 *>(&sB[stage][row][swz * 8]) =
              make_uint4(0U, 0U, 0U, 0U);
        }
      }
    } else {
      const int32_t n_img = gstep >> hw_steps_shift;
      const int32_t hw_base = (gstep & (hw_steps - 1)) * BK;
      const __nv_bfloat16 *x_n =
          x_ptr + static_cast<int64_t>(n_img) * x_img_stride;
#pragma unroll
      for (int i = 0; i < kBLoads; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> kChunkShift;
        const int32_t chunk = idx & (kChunksPerRow - 1);
        const int32_t swz = SwizzleBf16Chunk<BK>(row, chunk);
        const int32_t ci = bn0 + row;
        if (ci < C_in) {
          const int32_t hw_off = hw_base + chunk * 8;
          const int32_t oh = hw_off >> w_out_shift;
          const int32_t ow = hw_off & w_out_mask;
          const __nv_bfloat16 *p0 = x_n + static_cast<int64_t>(ci) * HW_in +
                                    static_cast<int64_t>(oh * 2) * W_in +
                                    (ow * 2);
          const uint4 v0 = *reinterpret_cast<const uint4 *>(p0);
          const uint4 v1 = *reinterpret_cast<const uint4 *>(p0 + second_off);
          *reinterpret_cast<uint4 *>(&sB[stage][row][swz * 8]) =
              PackEven8Bf16(v0, v1);
        } else {
          *reinterpret_cast<uint4 *>(&sB[stage][row][swz * 8]) =
              make_uint4(0U, 0U, 0U, 0U);
        }
      }
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

  if (total_steps > 0) {
    load_a_stage(0, 0);
    load_b_stage(0, 0);
    CpAsyncWaitGroup<0>();
    __syncthreads();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < total_steps; ++step) {
    const int32_t next_step = step + 1;
    const int32_t next_stage = cur_stage ^ 1;
    uint4 pref_v0[2], pref_v1[2];
    if (next_step < total_steps) {
      load_a_stage(next_stage, next_step);
      if constexpr (!Is4x4 && BK == 32) {
        const int32_t gstep = step_start + next_step;
        const int32_t n_img = gstep >> hw_steps_shift;
        const int32_t hw_base = (gstep & (hw_steps - 1)) * 32;
        const __nv_bfloat16 *x_n =
            x_ptr + static_cast<int64_t>(n_img) * x_img_stride;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int32_t idx = tid + i * 128;
          const int32_t row = idx >> 2;
          const int32_t chunk = idx & 3;
          const int32_t ci = bn0 + row;
          if (ci < C_in) {
            const int32_t hw_off = hw_base + chunk * 8;
            const int32_t oh = hw_off >> w_out_shift;
            const int32_t ow = hw_off & w_out_mask;
            const __nv_bfloat16 *p0 = x_n + static_cast<int64_t>(ci) * HW_in +
                                      static_cast<int64_t>(oh * 2) * W_in +
                                      (ow * 2);
            pref_v0[i] = *reinterpret_cast<const uint4 *>(p0);
            pref_v1[i] = *reinterpret_cast<const uint4 *>(p0 + second_off);
          } else {
            pref_v0[i] = make_uint4(0U, 0U, 0U, 0U);
            pref_v1[i] = make_uint4(0U, 0U, 0U, 0U);
          }
        }
      } else {
        load_b_stage(next_stage, next_step);
      }
    }

#pragma unroll
    for (int ks = 0; ks < kKSub; ++ks) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleBf16Chunk<BK>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_row][a_swz * 8]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
      }
      uint32_t b_frag[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_row =
            warp_n * 32 + wn2 * 16 + (((lane >> 4) << 3) | (lane & 7));
        const int32_t b_chunk = ks * 2 + ((lane >> 3) & 1);
        const int32_t b_swz = SwizzleBf16Chunk<BK>(b_row, b_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_row][b_swz * 8]));
        LdMatrixX4(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                   b_frag[wn2][3], saddr);
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }

    if (next_step < total_steps) {
      if constexpr (!Is4x4 && BK == 32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int32_t idx = tid + i * 128;
          const int32_t row = idx >> 2;
          const int32_t chunk = idx & 3;
          const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
          *reinterpret_cast<uint4 *>(&sB[next_stage][row][swz * 8]) =
              PackEven8Bf16(pref_v0[i], pref_v1[i]);
        }
      }
      CpAsyncWaitGroup<0>();
    }
    __syncthreads();
    cur_stage = next_stage;
  }

  float *dst_base =
      out_ptr + static_cast<int64_t>(s) * (static_cast<int64_t>(C_out) * C_in);
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int32_t row0 = bm0 + warp_m * 32 + wm * 16 + group;
    const int32_t row1 = row0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col = bn0 + warp_n * 32 + wn * 8 + tid_g * 2;
      if (col + 1 < C_in) {
        if (row0 < C_out) {
          *reinterpret_cast<float2 *>(dst_base +
                                      static_cast<int64_t>(row0) * C_in + col) =
              make_float2(acc[wm][wn][0], acc[wm][wn][1]);
        }
        if (row1 < C_out) {
          *reinterpret_cast<float2 *>(dst_base +
                                      static_cast<int64_t>(row1) * C_in + col) =
              make_float2(acc[wm][wn][2], acc[wm][wn][3]);
        }
      }
    }
  }
#else
  (void)x_ptr;
  (void)dy_ptr;
  (void)out_ptr;
  (void)N;
  (void)C_out;
  (void)C_in;
  (void)W_in;
  (void)HW_in;
  (void)W_out;
  (void)w_out_shift;
  (void)HW_out;
  (void)hw_steps;
  (void)hw_steps_shift;
  (void)split_n;
#endif
}

inline bool LaunchDirect1x1S2FwdBf16(
    const Device &device, const __nv_bfloat16 *x_ptr,
    const __nv_bfloat16 *w_ptr, __nv_bfloat16 *y_ptr, int64_t N, int64_t C_out,
    int64_t C_in, int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW,
    int64_t dH, int64_t dW, int64_t groups, cudaStream_t stream) {
  const int64_t HW_out = H_out * W_out;
  const int32_t w_out_shift = ExactLog2OrNeg1(W_out);
  const int32_t hw_out_shift = ExactLog2OrNeg1(HW_out);
  if (GetDirect1x1S2TcMode() <= 0 || groups != 1 || kH != 1 || kW != 1 ||
      sH != 2 || sW != 2 || pH != 0 || pW != 0 || dH != 1 || dW != 1 ||
      H_in != 2 * H_out || W_in != 2 * W_out || W_out < 4 || w_out_shift < 2 ||
      HW_out < 16 || hw_out_shift < 4 || (C_in % 8) != 0 || (C_out % 8) != 0 ||
      C_in < 32 || C_out < 32 || N < 1 || !Is16ByteAligned(x_ptr) ||
      !Is16ByteAligned(w_ptr) || !Is16ByteAligned(y_ptr) ||
      !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const int64_t M_flat = N * HW_out;
  const int64_t HW_in = H_in * W_in;
  const int64_t sm_count = GetCachedSmCount(device.index());
  const int64_t ctas_128 = CEIL_DIV(M_flat, 128) * CEIL_DIV(C_out, 64);
  if (ctas_128 < sm_count * 2) {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(M_flat, 64)),
                    static_cast<unsigned int>(CEIL_DIV(C_out, 64)), 1);
    Direct1x1S2FwdBf16Kernel<64><<<grid, 128, 0, stream>>>(
        w_ptr, x_ptr, y_ptr, static_cast<int32_t>(N),
        static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
        static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in),
        static_cast<int32_t>(W_out), w_out_shift, static_cast<int32_t>(HW_out),
        hw_out_shift);
  } else {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(M_flat, 128)),
                    static_cast<unsigned int>(CEIL_DIV(C_out, 64)), 1);
    Direct1x1S2FwdBf16Kernel<128><<<grid, 256, 0, stream>>>(
        w_ptr, x_ptr, y_ptr, static_cast<int32_t>(N),
        static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
        static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in),
        static_cast<int32_t>(W_out), w_out_shift, static_cast<int32_t>(HW_out),
        hw_out_shift);
  }
  return true;
}

inline bool LaunchDirect1x1S2BwdInputBf16(
    const Device &device, const __nv_bfloat16 *w_ptr,
    const __nv_bfloat16 *dy_ptr, __nv_bfloat16 *dx_ptr, bool accum, int64_t N,
    int64_t C_out, int64_t C_in, int64_t H_in, int64_t W_in, int64_t H_out,
    int64_t W_out, int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups, cudaStream_t stream) {
  const int64_t HW_out = H_out * W_out;
  const int32_t w_out_shift = ExactLog2OrNeg1(W_out);
  const int32_t hw_out_shift = ExactLog2OrNeg1(HW_out);
  if (GetDirect1x1S2TcMode() <= 0 || groups != 1 || kH != 1 || kW != 1 ||
      sH != 2 || sW != 2 || pH != 0 || pW != 0 || dH != 1 || dW != 1 ||
      H_in != 2 * H_out || W_in != 2 * W_out || W_out < 4 || w_out_shift < 2 ||
      HW_out < 16 || hw_out_shift < 4 || (C_in % 8) != 0 || (C_out % 8) != 0 ||
      C_in < 32 || C_out < 32 || N < 1 || !Is16ByteAligned(w_ptr) ||
      !Is16ByteAligned(dy_ptr) || !Is16ByteAligned(dx_ptr) ||
      !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const int64_t M_flat = N * HW_out;
  const int64_t HW_in = H_in * W_in;
  const int64_t sm_count = GetCachedSmCount(device.index());
  const int64_t ctas_128 = CEIL_DIV(M_flat, 128) * CEIL_DIV(C_in, 64);
  if (ctas_128 < sm_count * 2) {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(M_flat, 64)),
                    static_cast<unsigned int>(CEIL_DIV(C_in, 64)), 1);
    if (accum) {
      Direct1x1S2BwdInputBf16Kernel<64, true><<<grid, 128, 0, stream>>>(
          w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
          static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
          static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in),
          static_cast<int32_t>(W_out), w_out_shift,
          static_cast<int32_t>(HW_out), hw_out_shift);
    } else {
      Direct1x1S2BwdInputBf16Kernel<64, false><<<grid, 128, 0, stream>>>(
          w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
          static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
          static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in),
          static_cast<int32_t>(W_out), w_out_shift,
          static_cast<int32_t>(HW_out), hw_out_shift);
    }
  } else {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(M_flat, 128)),
                    static_cast<unsigned int>(CEIL_DIV(C_in, 64)), 1);
    if (accum) {
      Direct1x1S2BwdInputBf16Kernel<128, true><<<grid, 256, 0, stream>>>(
          w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
          static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
          static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in),
          static_cast<int32_t>(W_out), w_out_shift,
          static_cast<int32_t>(HW_out), hw_out_shift);
    } else {
      Direct1x1S2BwdInputBf16Kernel<128, false><<<grid, 256, 0, stream>>>(
          w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
          static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
          static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in),
          static_cast<int32_t>(W_out), w_out_shift,
          static_cast<int32_t>(HW_out), hw_out_shift);
    }
  }
  return true;
}

inline bool LaunchDirect1x1S2DwBf16(
    const Device &device, const __nv_bfloat16 *x_ptr,
    const __nv_bfloat16 *dy_ptr, float *dw_ptr, int64_t N, int64_t C_out,
    int64_t C_in, int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW,
    int64_t dH, int64_t dW, int64_t groups, cudaStream_t stream) {
  const int64_t HW_out = H_out * W_out;
  const int32_t w_out_shift = ExactLog2OrNeg1(W_out);
  const bool is_4x4 = (HW_out == 16 && (N % 2) == 0 && N >= 2);
  if (GetDirect1x1S2TcMode() <= 0 || groups != 1 || kH != 1 || kW != 1 ||
      sH != 2 || sW != 2 || pH != 0 || pW != 0 || dH != 1 || dW != 1 ||
      H_in != 2 * H_out || W_in != 2 * W_out || W_out < 4 || w_out_shift < 2 ||
      (!is_4x4 && (HW_out < 64 || (HW_out & (HW_out - 1)) != 0)) ||
      (C_in % 8) != 0 || (C_out % 8) != 0 || C_in < 32 || C_out < 32 || N < 1 ||
      !Is16ByteAligned(x_ptr) || !Is16ByteAligned(dy_ptr) ||
      !Is16ByteAligned(dw_ptr) || !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const int64_t HW_in = H_in * W_in;
  const int64_t w_elems = C_out * C_in;
  const int64_t sm_count = GetCachedSmCount(device.index());
  const int64_t target_ctas = GetDirect1x1DwTargetCtas(device.index(), N);
  if (is_4x4) {
    const int64_t tiles = CEIL_DIV(C_out, 64) * CEIL_DIV(C_in, 64);
    const int64_t n_pairs = N / 2;
    const int64_t max_s_ws =
        std::max<int64_t>(1, (16LL << 20) / std::max<int64_t>(w_elems * 4, 1));
    const int64_t max_s = std::min<int64_t>({n_pairs, 32, max_s_ws});
    int64_t s_best = std::min<int64_t>(
        max_s, std::max<int64_t>(1, CEIL_DIV(target_ctas, tiles)));
    if (s_best > 1 && sm_count > 0) {
      const int64_t ctas = tiles * s_best;
      const int64_t rem = ctas % sm_count;
      if (ctas > sm_count && rem > 0 && rem * 4 < sm_count) {
        const int64_t s_down = (ctas / sm_count) * sm_count / tiles;
        if (s_down >= 1) {
          s_best = s_down;
        }
      }
    }
    const int32_t split_n = static_cast<int32_t>(s_best);
    float *out_ptr = dw_ptr;
    if (split_n > 1) {
      out_ptr = static_cast<float *>(
          GetConvWorkspace(device, 0,
                           static_cast<size_t>(split_n) *
                               static_cast<size_t>(w_elems) * sizeof(float)));
    }
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(C_in, 64)),
                    static_cast<unsigned int>(CEIL_DIV(C_out, 64)),
                    static_cast<unsigned int>(split_n));
    Direct1x1S2DwBf16Kernel<32, true><<<grid, 128, 0, stream>>>(
        x_ptr, dy_ptr, out_ptr, static_cast<int32_t>(N),
        static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
        static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in),
        static_cast<int32_t>(W_out), w_out_shift, 16, 1, 0, split_n);
    if (split_n > 1) {
      LaunchReduceBatchSum<float>(out_ptr, dw_ptr, split_n, w_elems, stream);
    }
    return true;
  }
  // V23-3E: BK=32 (16KB SMEM, 4 CTAs/SM, register-prefetched X overlapped with
  // MMA, 2x K-steps for full 2-wave 336-340 CTA fill on 170 SMs).
  const int32_t split_n = ChooseDirect1x1DwSplitN(
      N, C_out, C_in, HW_out, 64, 64, 32, target_ctas, sm_count);
  const int32_t hw_steps = static_cast<int32_t>(HW_out / 32);
  const int32_t hw_steps_shift = ExactLog2OrNeg1(hw_steps);
  float *out_ptr = dw_ptr;
  if (split_n > 1) {
    out_ptr = static_cast<float *>(
        GetConvWorkspace(device, 0,
                         static_cast<size_t>(split_n) *
                             static_cast<size_t>(w_elems) * sizeof(float)));
  }
  const dim3 grid(static_cast<unsigned int>(CEIL_DIV(C_in, 64)),
                  static_cast<unsigned int>(CEIL_DIV(C_out, 64)),
                  static_cast<unsigned int>(split_n));
  Direct1x1S2DwBf16Kernel<32, false><<<grid, 128, 0, stream>>>(
      x_ptr, dy_ptr, out_ptr, static_cast<int32_t>(N),
      static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
      static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in),
      static_cast<int32_t>(W_out), w_out_shift, static_cast<int32_t>(HW_out),
      hw_steps, hw_steps_shift, split_n);
  if (split_n > 1) {
    LaunchReduceBatchSum<float>(out_ptr, dw_ptr, split_n, w_elems, stream);
  }
  return true;
}

__device__ __forceinline__ uint32_t AddBf16Pair(uint32_t old_pair, float d0,
                                                float d1) {
  const __nv_bfloat16 lo =
      __ushort_as_bfloat16(static_cast<unsigned short>(old_pair & 0xFFFFU));
  const __nv_bfloat16 hi =
      __ushort_as_bfloat16(static_cast<unsigned short>(old_pair >> 16));
  const __nv_bfloat162 out = __float22bfloat162_rn(
      make_float2(__bfloat162float(lo) + d0, __bfloat162float(hi) + d1));
  return *reinterpret_cast<const uint32_t *>(&out);
}

// V21-5B v3: Coalesced 16B weight unpack [C_out, C_in, 9] -> [9, C_out, C_in]
// into scratch workspace (~2 us for 2.3 MB). Unlocks 100% coalesced 16B
// cp.async and 2-stage pipelining in 4-phase row-parity BwdInput.
__global__ __launch_bounds__(256, 4) void PackW3x3ToTapsBf16Kernel(
    const __nv_bfloat16 *__restrict__ w_ptr,
    __nv_bfloat16 *__restrict__ w_taps_ptr, int32_t C_out, int32_t C_in) {
  __shared__ alignas(128) __nv_bfloat16 sW[32][72];
  const int32_t ci0 = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t co0 = static_cast<int32_t>(blockIdx.y) * 32;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t k_stride = static_cast<int64_t>(C_in) * 9;
  const int64_t tap_stride = static_cast<int64_t>(C_out) * C_in;

  for (int32_t idx = tid; idx < 288; idx += 256) {
    const int32_t r = (idx * 7282) >> 16;
    const int32_t u = idx - r * 9;
    const int32_t co = co0 + r;
    if (co < C_out) {
      *reinterpret_cast<uint4 *>(&sW[r][u * 8]) =
          *reinterpret_cast<const uint4 *>(
              w_ptr + co * k_stride + static_cast<int64_t>(ci0) * 9 + u * 8);
    }
  }
  __syncthreads();

  for (int32_t idx = tid; idx < 288; idx += 256) {
    const int32_t tap = idx >> 5;
    const int32_t r = idx & 31;
    const int32_t co = co0 + r;
    if (co < C_out) {
      const __nv_bfloat16 *row_w = &sW[r][tap];
      const uint32_t u0 = PackBf16x2(row_w[0], row_w[9]);
      const uint32_t u1 = PackBf16x2(row_w[18], row_w[27]);
      const uint32_t u2 = PackBf16x2(row_w[36], row_w[45]);
      const uint32_t u3 = PackBf16x2(row_w[54], row_w[63]);
      *reinterpret_cast<uint4 *>(w_taps_ptr + tap * tap_stride +
                                 static_cast<int64_t>(co) * C_in + ci0) =
          make_uint4(u0, u1, u2, u3);
    }
  }
}

// V21-5B v3 + V23-3A: Pure-CUDA PTX 2-Stage cp.async + Warp-Shuffle 4-Phase
// Row-Parity 3x3 Stride-2 Pad-1 BackwardInput (BF16, W_out in {4, 8, 16}).
// Launches heavy rh=1 (2*k_steps) before light rh=0 (k_steps) to eliminate
// 2:1 tail straggler imbalance.
template <bool Accum, int MinBlocks = 2>
__global__
__launch_bounds__(256, MinBlocks) void DirectConv3x3S2P1BwdInputBf16Kernel(
    const __nv_bfloat16 *__restrict__ w_taps_ptr,
    const __nv_bfloat16 *__restrict__ dy_ptr,
    __nv_bfloat16 *__restrict__ dx_ptr, int32_t N, int32_t C_in, int32_t C_out,
    int32_t H_out, int32_t W_out, int32_t w_out_shift, int32_t HW_out,
    int32_t hw_out_shift, int32_t W_in, int32_t HW_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 32;

  union SharedStorage {
    struct {
      alignas(128) __nv_bfloat16 sA[2][3][BK * BM];
      alignas(128) __nv_bfloat16 sB[2][BK][BN];
    } ab;
    alignas(128) __nv_bfloat16 sC_bf16[BM][BN * 2 + 8];
    alignas(128) float sC_f32[32][BN * 2 + 4];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB = smem.ab.sB;

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t rh = 1 - static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 1;  // 0..3 (16 C_in rows each)
  const int32_t warp_n = warp_id & 1;   // 0..1 (32 N_flat cols each)
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;

  const int32_t k_steps = (C_out + BK - 1) / BK;
  const int32_t total_steps = (rh == 0) ? k_steps : (2 * k_steps);
  const int32_t hw_out_mask = HW_out - 1;
  const int32_t w_out_mask = W_out - 1;
  const int32_t second_off = (W_out == 4) ? 16 : 8;
  const int64_t tap_stride = static_cast<int64_t>(C_out) * C_in;
  const int64_t dy_img_stride = static_cast<int64_t>(C_out) * HW_out;
  const int64_t dx_img_stride = static_cast<int64_t>(C_in) * HW_in;

  const int32_t row = tid >> 3;
  const int32_t chunk = tid & 7;
  const int32_t a_swz = SwizzleBf16Chunk<64>(row, chunk);
  const int32_t b_swz = chunk ^ (row & 7);
  const int32_t ci_base = bm0 + chunk * 8;
  const int32_t scol = bn0 + chunk * 8;
  const int32_t n_img = scol >> hw_out_shift;
  const int32_t hw_off = scol & hw_out_mask;
  const int32_t oh = hw_off >> w_out_shift;
  const int32_t ow = hw_off & w_out_mask;

  auto load_stage = [&](int32_t stage, int32_t gstep) {
    int32_t kh = 1;
    int32_t d_oh = 0;
    int32_t k_step = gstep;
    if (rh != 0) {
      if (gstep < k_steps) {
        kh = 2;
        d_oh = 0;
        k_step = gstep;
      } else {
        kh = 0;
        d_oh = 1;
        k_step = gstep - k_steps;
      }
    }
    const int32_t co = k_step * BK + row;
    const bool valid_a = (co < C_out) && (ci_base < C_in);
    const int64_t w_off = static_cast<int64_t>(co) * C_in + ci_base;
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      const void *gptr =
          valid_a ? static_cast<const void *>(
                        w_taps_ptr + (kh * 3 + kw) * tap_stride + w_off)
                  : static_cast<const void *>(w_taps_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][kw][row * 64 + a_swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid_a);
    }

    if (W_out == 4 && d_oh != 0) {
      CpAsyncCommitGroup();
      if (co < C_out && n_img < N) {
        const __nv_bfloat16 *dy_nc =
            dy_ptr + static_cast<int64_t>(n_img) * dy_img_stride +
            static_cast<int64_t>(co) * HW_out;
        const int32_t oh0 = oh + 1;
        const int32_t oh1 = oh + 2;
        const uint2 u0 = (oh0 < H_out)
                             ? *reinterpret_cast<const uint2 *>(dy_nc + oh0 * 4)
                             : make_uint2(0U, 0U);
        const uint2 u1 = (oh1 < H_out)
                             ? *reinterpret_cast<const uint2 *>(dy_nc + oh1 * 4)
                             : make_uint2(0U, 0U);
        *reinterpret_cast<uint4 *>(&sB[stage][row][b_swz * 8]) =
            make_uint4(u0.x, u0.y, u1.x, u1.y);
      } else {
        *reinterpret_cast<uint4 *>(&sB[stage][row][b_swz * 8]) =
            make_uint4(0U, 0U, 0U, 0U);
      }
    } else {
      const int32_t oh_src = oh + d_oh;
      const bool valid_b = (co < C_out) && (n_img < N) && (oh_src < H_out);
      const void *gptr =
          valid_b ? static_cast<const void *>(
                        dy_ptr + static_cast<int64_t>(n_img) * dy_img_stride +
                        static_cast<int64_t>(co) * HW_out +
                        static_cast<int64_t>(oh_src) * W_out + ow)
                  : static_cast<const void *>(dy_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][row][b_swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid_b);
      CpAsyncCommitGroup();
    }
  };

  float acc_e[4][4];
  float acc_o[4][4];
#pragma unroll
  for (int wn = 0; wn < 4; ++wn) {
    acc_e[wn][0] = 0.0f;
    acc_e[wn][1] = 0.0f;
    acc_e[wn][2] = 0.0f;
    acc_e[wn][3] = 0.0f;
    acc_o[wn][0] = 0.0f;
    acc_o[wn][1] = 0.0f;
    acc_o[wn][2] = 0.0f;
    acc_o[wn][3] = 0.0f;
  }

  if (total_steps > 0) {
    load_stage(0, 0);
    CpAsyncWaitGroup<0>();
    __syncthreads();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < total_steps; ++step) {
    const int32_t next_step = step + 1;
    const int32_t next_stage = cur_stage ^ 1;
    if (next_step < total_steps) {
      load_stage(next_stage, next_step);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
      const int32_t a_m_chunk = ((warp_m * 16) >> 3) + ((lane >> 3) & 1);
      const int32_t a_l_swz = SwizzleBf16Chunk<64>(a_k_row, a_m_chunk);
      uint32_t b_cur[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_k_row = ks * 16 + (lane & 15);
        const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
        const int32_t b_l_swz = b_n_chunk ^ (b_k_row & 7);
        const uint32_t sb_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_k_row][b_l_swz * 8]));
        LdMatrixX4Trans(b_cur[wn2][0], b_cur[wn2][1], b_cur[wn2][2],
                        b_cur[wn2][3], sb_addr);
      }

      uint32_t a_frag[4];
      {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sA[cur_stage][1][a_k_row * 64 + a_l_swz * 8]));
        LdMatrixX4Trans(a_frag[0], a_frag[1], a_frag[2], a_frag[3], sa_addr);
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc_e[wn2 * 2 + 0][0], acc_e[wn2 * 2 + 0][1],
                          acc_e[wn2 * 2 + 0][2], acc_e[wn2 * 2 + 0][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                          b_cur[wn2][0], b_cur[wn2][1]);
          MmaM16N8K16Bf16(acc_e[wn2 * 2 + 1][0], acc_e[wn2 * 2 + 1][1],
                          acc_e[wn2 * 2 + 1][2], acc_e[wn2 * 2 + 1][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                          b_cur[wn2][2], b_cur[wn2][3]);
        }
      }
      {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sA[cur_stage][2][a_k_row * 64 + a_l_swz * 8]));
        LdMatrixX4Trans(a_frag[0], a_frag[1], a_frag[2], a_frag[3], sa_addr);
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc_o[wn2 * 2 + 0][0], acc_o[wn2 * 2 + 0][1],
                          acc_o[wn2 * 2 + 0][2], acc_o[wn2 * 2 + 0][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                          b_cur[wn2][0], b_cur[wn2][1]);
          MmaM16N8K16Bf16(acc_o[wn2 * 2 + 1][0], acc_o[wn2 * 2 + 1][1],
                          acc_o[wn2 * 2 + 1][2], acc_o[wn2 * 2 + 1][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                          b_cur[wn2][2], b_cur[wn2][3]);
        }
      }
      {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sA[cur_stage][0][a_k_row * 64 + a_l_swz * 8]));
        LdMatrixX4Trans(a_frag[0], a_frag[1], a_frag[2], a_frag[3], sa_addr);
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          uint32_t br0 = __shfl_down_sync(0xffffffffU, b_cur[wn2][0], 4);
          uint32_t br1 = __shfl_down_sync(0xffffffffU, b_cur[wn2][1], 4);
          uint32_t br2 = __shfl_down_sync(0xffffffffU, b_cur[wn2][2], 4);
          uint32_t br3 = __shfl_down_sync(0xffffffffU, b_cur[wn2][3], 4);
          if (W_out == 16) {
            const uint32_t c8_0 =
                __shfl_sync(0xffffffffU, b_cur[wn2][2], tid_g);
            const uint32_t c8_1 =
                __shfl_sync(0xffffffffU, b_cur[wn2][3], tid_g);
            if (group == 7) {
              br0 = c8_0;
              br1 = c8_1;
              br2 = 0U;
              br3 = 0U;
            }
          } else if (W_out == 8) {
            if (group == 7) {
              br0 = 0U;
              br1 = 0U;
              br2 = 0U;
              br3 = 0U;
            }
          } else {
            if ((group & 3) == 3) {
              br0 = 0U;
              br1 = 0U;
              br2 = 0U;
              br3 = 0U;
            }
          }
          MmaM16N8K16Bf16(acc_o[wn2 * 2 + 0][0], acc_o[wn2 * 2 + 0][1],
                          acc_o[wn2 * 2 + 0][2], acc_o[wn2 * 2 + 0][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3], br0, br1);
          MmaM16N8K16Bf16(acc_o[wn2 * 2 + 1][0], acc_o[wn2 * 2 + 1][1],
                          acc_o[wn2 * 2 + 1][2], acc_o[wn2 * 2 + 1][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3], br2, br3);
        }
      }
    }

    if (next_step < total_steps) {
      CpAsyncWaitGroup<0>();
    }
    __syncthreads();
    cur_stage = next_stage;
  }

  if constexpr (!Accum) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col2 = (warp_n * 32 + wn * 8 + tid_g * 2) * 2;
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow0][col2]) =
          __float22bfloat162_rn(make_float2(acc_e[wn][0], acc_o[wn][0]));
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow0][col2 + 2]) =
          __float22bfloat162_rn(make_float2(acc_e[wn][1], acc_o[wn][1]));
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow1][col2]) =
          __float22bfloat162_rn(make_float2(acc_e[wn][2], acc_o[wn][2]));
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow1][col2 + 2]) =
          __float22bfloat162_rn(make_float2(acc_e[wn][3], acc_o[wn][3]));
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < BM * 16; idx += 256) {
      const int32_t lrow = idx >> 4;
      const int32_t chunk16 = idx & 15;
      const int32_t n_chunk = chunk16 >> 1;
      const int32_t sub = chunk16 & 1;
      const int32_t g_row = bm0 + lrow;
      const int32_t scol2 = bn0 + n_chunk * 8;
      const int32_t n_img2 = scol2 >> hw_out_shift;
      const int32_t hw_off2 = scol2 & hw_out_mask;
      if (g_row < C_in && n_img2 < N) {
        const int32_t oh2 = hw_off2 >> w_out_shift;
        const int32_t ow2 = hw_off2 & w_out_mask;
        __nv_bfloat16 *dst = dx_ptr +
                             static_cast<int64_t>(n_img2) * dx_img_stride +
                             static_cast<int64_t>(g_row) * HW_in +
                             static_cast<int64_t>(oh2 * 2 + rh) * W_in +
                             (ow2 * 2) + sub * second_off;
        *reinterpret_cast<uint4 *>(dst) =
            *reinterpret_cast<const uint4 *>(&smem.sC_bf16[lrow][chunk16 * 8]);
      }
    }
  } else {
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if ((warp_m >> 1) == half_m) {
        const int32_t lrow0 = (warp_m & 1) * 16 + group;
        const int32_t lrow1 = lrow0 + 8;
#pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
          const int32_t col2 = (warp_n * 32 + wn * 8 + tid_g * 2) * 2;
          smem.sC_f32[lrow0][col2] = acc_e[wn][0];
          smem.sC_f32[lrow0][col2 + 1] = acc_o[wn][0];
          smem.sC_f32[lrow0][col2 + 2] = acc_e[wn][1];
          smem.sC_f32[lrow0][col2 + 3] = acc_o[wn][1];
          smem.sC_f32[lrow1][col2] = acc_e[wn][2];
          smem.sC_f32[lrow1][col2 + 1] = acc_o[wn][2];
          smem.sC_f32[lrow1][col2 + 2] = acc_e[wn][3];
          smem.sC_f32[lrow1][col2 + 3] = acc_o[wn][3];
        }
      }
      __syncthreads();
#pragma unroll
      for (int idx = tid; idx < 32 * 16; idx += 256) {
        const int32_t lrow = idx >> 4;
        const int32_t chunk16 = idx & 15;
        const int32_t n_chunk = chunk16 >> 1;
        const int32_t sub = chunk16 & 1;
        const int32_t g_row = bm0 + half_m * 32 + lrow;
        const int32_t scol2 = bn0 + n_chunk * 8;
        const int32_t n_img2 = scol2 >> hw_out_shift;
        const int32_t hw_off2 = scol2 & hw_out_mask;
        if (g_row < C_in && n_img2 < N) {
          const int32_t oh2 = hw_off2 >> w_out_shift;
          const int32_t ow2 = hw_off2 & w_out_mask;
          __nv_bfloat16 *dst = dx_ptr +
                               static_cast<int64_t>(n_img2) * dx_img_stride +
                               static_cast<int64_t>(g_row) * HW_in +
                               static_cast<int64_t>(oh2 * 2 + rh) * W_in +
                               (ow2 * 2) + sub * second_off;
          uint4 old = *reinterpret_cast<const uint4 *>(dst);
          const float4 f0 = *reinterpret_cast<const float4 *>(
              &smem.sC_f32[lrow][chunk16 * 8]);
          const float4 f1 = *reinterpret_cast<const float4 *>(
              &smem.sC_f32[lrow][chunk16 * 8 + 4]);
          old.x = AddBf16Pair(old.x, f0.x, f0.y);
          old.y = AddBf16Pair(old.y, f0.z, f0.w);
          old.z = AddBf16Pair(old.z, f1.x, f1.y);
          old.w = AddBf16Pair(old.w, f1.z, f1.w);
          *reinterpret_cast<uint4 *>(dst) = old;
        }
      }
      if (half_m == 0) {
        __syncthreads();
      }
    }
  }
#else
  (void)w_taps_ptr;
  (void)dy_ptr;
  (void)dx_ptr;
  (void)N;
  (void)C_in;
  (void)C_out;
  (void)H_out;
  (void)W_out;
  (void)w_out_shift;
  (void)HW_out;
  (void)hw_out_shift;
  (void)W_in;
  (void)HW_in;
#endif
}

// V23-3A: BN=32 specialization of DirectConv3x3S2P1BwdInputBf16Kernel fo
// small-spatial layers (e.g. layer4 4x4 M_flat=2048 -> 512 CTAs instead of 256,
// 128 threads, 28KB SMEM -> 3 CTAs/SM, long rh=1 launched first, 8B cp.async).
__device__ __forceinline__ void CpAsync8ZeroFill(uint32_t saddr,
                                                 const void *gptr, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int32_t src_bytes = valid ? 8 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               :
               : "r"(saddr), "l"(gptr), "r"(src_bytes));
#else
  (void)saddr;
  (void)gptr;
  (void)valid;
#endif
}

template <bool Accum>
__global__
__launch_bounds__(128, 3) void DirectConv3x3S2P1BwdInputBN32Bf16Kernel(
    const __nv_bfloat16 *__restrict__ w_taps_ptr,
    const __nv_bfloat16 *__restrict__ dy_ptr,
    __nv_bfloat16 *__restrict__ dx_ptr, int32_t N, int32_t C_in, int32_t C_out,
    int32_t H_out, int32_t W_out, int32_t w_out_shift, int32_t HW_out,
    int32_t hw_out_shift, int32_t W_in, int32_t HW_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64;
  constexpr int BN = 32;
  constexpr int BK = 32;

  union SharedStorage {
    struct {
      alignas(128) __nv_bfloat16 sA[2][3][BK * BM];
      alignas(128) __nv_bfloat16 sB[2][BK][BN];
    } ab;
    alignas(128) __nv_bfloat16 sC_bf16[BM][BN * 2 + 8];
    alignas(128) float sC_f32[32][BN * 2 + 4];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB = smem.ab.sB;

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t rh = 1 - static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_m = tid >> 5;  // 0..3 (16 C_in rows each)
  const int32_t lane = tid & 31;
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;

  const int32_t k_steps = (C_out + BK - 1) / BK;
  const int32_t total_steps = (rh == 0) ? k_steps : (2 * k_steps);
  const int32_t hw_out_mask = HW_out - 1;
  const int32_t w_out_mask = W_out - 1;
  const int32_t second_off = (W_out == 4) ? 16 : 8;
  const int64_t tap_stride = static_cast<int64_t>(C_out) * C_in;
  const int64_t dy_img_stride = static_cast<int64_t>(C_out) * HW_out;
  const int64_t dx_img_stride = static_cast<int64_t>(C_in) * HW_in;

  const int32_t b_row = tid >> 2;
  const int32_t b_chunk = tid & 3;
  const int32_t b_swz = SwizzleBf16Chunk<32>(b_row, b_chunk);
  const int32_t scol = bn0 + b_chunk * 8;
  const int32_t n_img = scol >> hw_out_shift;
  const int32_t hw_off = scol & hw_out_mask;
  const int32_t oh = hw_off >> w_out_shift;
  const int32_t ow = hw_off & w_out_mask;

  auto load_stage = [&](int32_t stage, int32_t gstep) {
    int32_t kh = 1;
    int32_t d_oh = 0;
    int32_t k_step = gstep;
    if (rh != 0) {
      if (gstep < k_steps) {
        kh = 2;
        d_oh = 0;
        k_step = gstep;
      } else {
        kh = 0;
        d_oh = 1;
        k_step = gstep - k_steps;
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t row = idx >> 3;
      const int32_t chunk = idx & 7;
      const int32_t a_swz = SwizzleBf16Chunk<64>(row, chunk);
      const int32_t co = k_step * BK + row;
      const int32_t ci_base = bm0 + chunk * 8;
      const bool valid_a = (co < C_out) && (ci_base < C_in);
      const int64_t w_off = static_cast<int64_t>(co) * C_in + ci_base;
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        const void *gptr =
            valid_a ? static_cast<const void *>(
                          w_taps_ptr + (kh * 3 + kw) * tap_stride + w_off)
                    : static_cast<const void *>(w_taps_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][kw][row * 64 + a_swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid_a);
      }
    }

    const int32_t b_co = k_step * BK + b_row;
    if (W_out == 4 && d_oh != 0) {
      const __nv_bfloat16 *dy_nc = dy_ptr +
                                   static_cast<int64_t>(n_img) * dy_img_stride +
                                   static_cast<int64_t>(b_co) * HW_out;
      const int32_t oh0 = oh + 1;
      const int32_t oh1 = oh + 2;
      const bool v0 = (b_co < C_out) && (n_img < N) && (oh0 < H_out);
      const bool v1 = (b_co < C_out) && (n_img < N) && (oh1 < H_out);
      CpAsync8ZeroFill(static_cast<uint32_t>(__cvta_generic_to_shared(
                           &sB[stage][b_row][b_swz * 8])),
                       v0 ? static_cast<const void *>(dy_nc + oh0 * 4)
                          : static_cast<const void *>(dy_ptr),
                       v0);
      CpAsync8ZeroFill(static_cast<uint32_t>(__cvta_generic_to_shared(
                           &sB[stage][b_row][b_swz * 8 + 4])),
                       v1 ? static_cast<const void *>(dy_nc + oh1 * 4)
                          : static_cast<const void *>(dy_ptr),
                       v1);
    } else {
      const int32_t oh_src = oh + d_oh;
      const bool valid_b = (b_co < C_out) && (n_img < N) && (oh_src < H_out);
      const void *gptr =
          valid_b ? static_cast<const void *>(
                        dy_ptr + static_cast<int64_t>(n_img) * dy_img_stride +
                        static_cast<int64_t>(b_co) * HW_out +
                        static_cast<int64_t>(oh_src) * W_out + ow)
                  : static_cast<const void *>(dy_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][b_row][b_swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid_b);
    }
    CpAsyncCommitGroup();
  };

  float acc_e[4][4];
  float acc_o[4][4];
#pragma unroll
  for (int wn = 0; wn < 4; ++wn) {
    acc_e[wn][0] = 0.0f;
    acc_e[wn][1] = 0.0f;
    acc_e[wn][2] = 0.0f;
    acc_e[wn][3] = 0.0f;
    acc_o[wn][0] = 0.0f;
    acc_o[wn][1] = 0.0f;
    acc_o[wn][2] = 0.0f;
    acc_o[wn][3] = 0.0f;
  }

  if (total_steps > 0) {
    load_stage(0, 0);
    CpAsyncWaitGroup<0>();
    __syncthreads();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < total_steps; ++step) {
    const int32_t next_step = step + 1;
    const int32_t next_stage = cur_stage ^ 1;
    if (next_step < total_steps) {
      load_stage(next_stage, next_step);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
      const int32_t a_m_chunk = ((warp_m * 16) >> 3) + ((lane >> 3) & 1);
      const int32_t a_l_swz = SwizzleBf16Chunk<64>(a_k_row, a_m_chunk);
      uint32_t b_cur[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_k_row = ks * 16 + (lane & 15);
        const int32_t b_n_chunk = ((wn2 * 16) >> 3) + (lane >> 4);
        const int32_t b_l_swz = SwizzleBf16Chunk<32>(b_k_row, b_n_chunk);
        const uint32_t sb_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_k_row][b_l_swz * 8]));
        LdMatrixX4Trans(b_cur[wn2][0], b_cur[wn2][1], b_cur[wn2][2],
                        b_cur[wn2][3], sb_addr);
      }

      uint32_t a_frag[4];
      {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sA[cur_stage][1][a_k_row * 64 + a_l_swz * 8]));
        LdMatrixX4Trans(a_frag[0], a_frag[1], a_frag[2], a_frag[3], sa_addr);
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc_e[wn2 * 2 + 0][0], acc_e[wn2 * 2 + 0][1],
                          acc_e[wn2 * 2 + 0][2], acc_e[wn2 * 2 + 0][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                          b_cur[wn2][0], b_cur[wn2][1]);
          MmaM16N8K16Bf16(acc_e[wn2 * 2 + 1][0], acc_e[wn2 * 2 + 1][1],
                          acc_e[wn2 * 2 + 1][2], acc_e[wn2 * 2 + 1][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                          b_cur[wn2][2], b_cur[wn2][3]);
        }
      }
      {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sA[cur_stage][2][a_k_row * 64 + a_l_swz * 8]));
        LdMatrixX4Trans(a_frag[0], a_frag[1], a_frag[2], a_frag[3], sa_addr);
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc_o[wn2 * 2 + 0][0], acc_o[wn2 * 2 + 0][1],
                          acc_o[wn2 * 2 + 0][2], acc_o[wn2 * 2 + 0][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                          b_cur[wn2][0], b_cur[wn2][1]);
          MmaM16N8K16Bf16(acc_o[wn2 * 2 + 1][0], acc_o[wn2 * 2 + 1][1],
                          acc_o[wn2 * 2 + 1][2], acc_o[wn2 * 2 + 1][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                          b_cur[wn2][2], b_cur[wn2][3]);
        }
      }
      {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sA[cur_stage][0][a_k_row * 64 + a_l_swz * 8]));
        LdMatrixX4Trans(a_frag[0], a_frag[1], a_frag[2], a_frag[3], sa_addr);
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          uint32_t br0 = __shfl_down_sync(0xffffffffU, b_cur[wn2][0], 4);
          uint32_t br1 = __shfl_down_sync(0xffffffffU, b_cur[wn2][1], 4);
          uint32_t br2 = __shfl_down_sync(0xffffffffU, b_cur[wn2][2], 4);
          uint32_t br3 = __shfl_down_sync(0xffffffffU, b_cur[wn2][3], 4);
          if (W_out == 16) {
            const uint32_t c8_0 =
                __shfl_sync(0xffffffffU, b_cur[wn2][2], tid_g);
            const uint32_t c8_1 =
                __shfl_sync(0xffffffffU, b_cur[wn2][3], tid_g);
            if (group == 7) {
              br0 = c8_0;
              br1 = c8_1;
              br2 = 0U;
              br3 = 0U;
            }
          } else if (W_out == 8) {
            if (group == 7) {
              br0 = 0U;
              br1 = 0U;
              br2 = 0U;
              br3 = 0U;
            }
          } else {
            if ((group & 3) == 3) {
              br0 = 0U;
              br1 = 0U;
              br2 = 0U;
              br3 = 0U;
            }
          }
          MmaM16N8K16Bf16(acc_o[wn2 * 2 + 0][0], acc_o[wn2 * 2 + 0][1],
                          acc_o[wn2 * 2 + 0][2], acc_o[wn2 * 2 + 0][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3], br0, br1);
          MmaM16N8K16Bf16(acc_o[wn2 * 2 + 1][0], acc_o[wn2 * 2 + 1][1],
                          acc_o[wn2 * 2 + 1][2], acc_o[wn2 * 2 + 1][3],
                          a_frag[0], a_frag[1], a_frag[2], a_frag[3], br2, br3);
        }
      }
    }

    if (next_step < total_steps) {
      CpAsyncWaitGroup<0>();
    }
    __syncthreads();
    cur_stage = next_stage;
  }

  if constexpr (!Accum) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col2 = (wn * 8 + tid_g * 2) * 2;
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow0][col2]) =
          __float22bfloat162_rn(make_float2(acc_e[wn][0], acc_o[wn][0]));
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow0][col2 + 2]) =
          __float22bfloat162_rn(make_float2(acc_e[wn][1], acc_o[wn][1]));
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow1][col2]) =
          __float22bfloat162_rn(make_float2(acc_e[wn][2], acc_o[wn][2]));
      *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow1][col2 + 2]) =
          __float22bfloat162_rn(make_float2(acc_e[wn][3], acc_o[wn][3]));
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < BM * 8; idx += 128) {
      const int32_t lrow = idx >> 3;
      const int32_t chunk8 = idx & 7;
      const int32_t n_chunk = chunk8 >> 1;
      const int32_t sub = chunk8 & 1;
      const int32_t g_row = bm0 + lrow;
      const int32_t scol2 = bn0 + n_chunk * 8;
      const int32_t n_img2 = scol2 >> hw_out_shift;
      const int32_t hw_off2 = scol2 & hw_out_mask;
      if (g_row < C_in && n_img2 < N) {
        const int32_t oh2 = hw_off2 >> w_out_shift;
        const int32_t ow2 = hw_off2 & w_out_mask;
        __nv_bfloat16 *dst = dx_ptr +
                             static_cast<int64_t>(n_img2) * dx_img_stride +
                             static_cast<int64_t>(g_row) * HW_in +
                             static_cast<int64_t>(oh2 * 2 + rh) * W_in +
                             (ow2 * 2) + sub * second_off;
        *reinterpret_cast<uint4 *>(dst) =
            *reinterpret_cast<const uint4 *>(&smem.sC_bf16[lrow][chunk8 * 8]);
      }
    }
  } else {
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if ((warp_m >> 1) == half_m) {
        const int32_t lrow0 = (warp_m & 1) * 16 + group;
        const int32_t lrow1 = lrow0 + 8;
#pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
          const int32_t col2 = (wn * 8 + tid_g * 2) * 2;
          smem.sC_f32[lrow0][col2] = acc_e[wn][0];
          smem.sC_f32[lrow0][col2 + 1] = acc_o[wn][0];
          smem.sC_f32[lrow0][col2 + 2] = acc_e[wn][1];
          smem.sC_f32[lrow0][col2 + 3] = acc_o[wn][1];
          smem.sC_f32[lrow1][col2] = acc_e[wn][2];
          smem.sC_f32[lrow1][col2 + 1] = acc_o[wn][2];
          smem.sC_f32[lrow1][col2 + 2] = acc_e[wn][3];
          smem.sC_f32[lrow1][col2 + 3] = acc_o[wn][3];
        }
      }
      __syncthreads();
#pragma unroll
      for (int idx = tid; idx < 32 * 8; idx += 128) {
        const int32_t lrow = idx >> 3;
        const int32_t chunk8 = idx & 7;
        const int32_t n_chunk = chunk8 >> 1;
        const int32_t sub = chunk8 & 1;
        const int32_t g_row = bm0 + half_m * 32 + lrow;
        const int32_t scol2 = bn0 + n_chunk * 8;
        const int32_t n_img2 = scol2 >> hw_out_shift;
        const int32_t hw_off2 = scol2 & hw_out_mask;
        if (g_row < C_in && n_img2 < N) {
          const int32_t oh2 = hw_off2 >> w_out_shift;
          const int32_t ow2 = hw_off2 & w_out_mask;
          __nv_bfloat16 *dst = dx_ptr +
                               static_cast<int64_t>(n_img2) * dx_img_stride +
                               static_cast<int64_t>(g_row) * HW_in +
                               static_cast<int64_t>(oh2 * 2 + rh) * W_in +
                               (ow2 * 2) + sub * second_off;
          uint4 old = *reinterpret_cast<const uint4 *>(dst);
          const float4 f0 =
              *reinterpret_cast<const float4 *>(&smem.sC_f32[lrow][chunk8 * 8]);
          const float4 f1 = *reinterpret_cast<const float4 *>(
              &smem.sC_f32[lrow][chunk8 * 8 + 4]);
          old.x = AddBf16Pair(old.x, f0.x, f0.y);
          old.y = AddBf16Pair(old.y, f0.z, f0.w);
          old.z = AddBf16Pair(old.z, f1.x, f1.y);
          old.w = AddBf16Pair(old.w, f1.z, f1.w);
          *reinterpret_cast<uint4 *>(dst) = old;
        }
      }
      if (half_m == 0) {
        __syncthreads();
      }
    }
  }
#else
  (void)w_taps_ptr;
  (void)dy_ptr;
  (void)dx_ptr;
  (void)N;
  (void)C_in;
  (void)C_out;
  (void)H_out;
  (void)W_out;
  (void)w_out_shift;
  (void)HW_out;
  (void)hw_out_shift;
  (void)W_in;
  (void)HW_in;
#endif
}

inline __nv_bfloat16 *LaunchPackW3x3ToTapsBf16(const Device &device,
                                               const __nv_bfloat16 *w_ptr,
                                               int64_t C_out, int64_t C_in,
                                               cudaStream_t stream) {
  auto *w_taps = static_cast<__nv_bfloat16 *>(GetConvWorkspace(
      device, 2,
      static_cast<size_t>(9 * C_out * C_in) * sizeof(__nv_bfloat16)));
  const dim3 grid(static_cast<unsigned int>(C_in / 8),
                  static_cast<unsigned int>(CEIL_DIV(C_out, 32)), 1);
  PackW3x3ToTapsBf16Kernel<<<grid, 256, 0, stream>>>(
      w_ptr, w_taps, static_cast<int32_t>(C_out), static_cast<int32_t>(C_in));
  return w_taps;
}

inline bool LaunchDirectConv3x3S2P1BwdInputBf16(
    const Device &device, const __nv_bfloat16 *w_ptr,
    const __nv_bfloat16 *dy_ptr, __nv_bfloat16 *dx_ptr, bool accum, int64_t N,
    int64_t C_out, int64_t C_in, int64_t H_in, int64_t W_in, int64_t H_out,
    int64_t W_out, int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups, cudaStream_t stream) {
  const int64_t HW_out = H_out * W_out;
  const int32_t w_out_shift = ExactLog2OrNeg1(W_out);
  const int32_t hw_out_shift = ExactLog2OrNeg1(HW_out);
  if (GetDirect3x3S2BwdInTcMode() <= 0 || groups != 1 || kH != 3 || kW != 3 ||
      sH != 2 || sW != 2 || pH != 1 || pW != 1 || dH != 1 || dW != 1 ||
      H_in != 2 * H_out || W_in != 2 * W_out ||
      (W_out != 4 && W_out != 8 && W_out != 16) || w_out_shift < 2 ||
      HW_out < 16 || hw_out_shift < 4 || (C_in % 8) != 0 || (C_out % 8) != 0 ||
      C_in < 32 || C_out < 32 || N < 1 || !Is16ByteAligned(w_ptr) ||
      !Is16ByteAligned(dy_ptr) || !Is16ByteAligned(dx_ptr) ||
      !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  __nv_bfloat16 *w_taps =
      LaunchPackW3x3ToTapsBf16(device, w_ptr, C_out, C_in, stream);
  const int64_t M_flat = N * HW_out;
  const int64_t HW_in = H_in * W_in;
  if (M_flat <= 2048 && (M_flat % 32) == 0) {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(M_flat, 32)),
                    static_cast<unsigned int>(CEIL_DIV(C_in, 64)), 2);
    if (accum) {
      DirectConv3x3S2P1BwdInputBN32Bf16Kernel<true><<<grid, 128, 0, stream>>>(
          w_taps, dy_ptr, dx_ptr, static_cast<int32_t>(N),
          static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
          static_cast<int32_t>(H_out), static_cast<int32_t>(W_out), w_out_shift,
          static_cast<int32_t>(HW_out), hw_out_shift,
          static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in));
    } else {
      DirectConv3x3S2P1BwdInputBN32Bf16Kernel<false><<<grid, 128, 0, stream>>>(
          w_taps, dy_ptr, dx_ptr, static_cast<int32_t>(N),
          static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
          static_cast<int32_t>(H_out), static_cast<int32_t>(W_out), w_out_shift,
          static_cast<int32_t>(HW_out), hw_out_shift,
          static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in));
    }
    return true;
  }
  const dim3 grid(static_cast<unsigned int>(CEIL_DIV(M_flat, 64)),
                  static_cast<unsigned int>(CEIL_DIV(C_in, 64)), 2);
  static const bool is_sm120 =
      KernelIsBlackwellSm120(DirectConv3x3S2P1BwdInputBf16Kernel<false, 3>);
  const bool use_lb3 =
      ((GetV26Sm120LbMask() & 2) != 0) && (!is_sm120 || N <= 128);
  if (use_lb3) {
    if (accum) {
      DirectConv3x3S2P1BwdInputBf16Kernel<true, 3><<<grid, 256, 0, stream>>>(
          w_taps, dy_ptr, dx_ptr, static_cast<int32_t>(N),
          static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
          static_cast<int32_t>(H_out), static_cast<int32_t>(W_out), w_out_shift,
          static_cast<int32_t>(HW_out), hw_out_shift,
          static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in));
    } else {
      DirectConv3x3S2P1BwdInputBf16Kernel<false, 3><<<grid, 256, 0, stream>>>(
          w_taps, dy_ptr, dx_ptr, static_cast<int32_t>(N),
          static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
          static_cast<int32_t>(H_out), static_cast<int32_t>(W_out), w_out_shift,
          static_cast<int32_t>(HW_out), hw_out_shift,
          static_cast<int32_t>(W_in), static_cast<int32_t>(HW_in));
    }
    return true;
  }
  if (accum) {
    DirectConv3x3S2P1BwdInputBf16Kernel<true, 2><<<grid, 256, 0, stream>>>(
        w_taps, dy_ptr, dx_ptr, static_cast<int32_t>(N),
        static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
        static_cast<int32_t>(H_out), static_cast<int32_t>(W_out), w_out_shift,
        static_cast<int32_t>(HW_out), hw_out_shift, static_cast<int32_t>(W_in),
        static_cast<int32_t>(HW_in));
  } else {
    DirectConv3x3S2P1BwdInputBf16Kernel<false, 2><<<grid, 256, 0, stream>>>(
        w_taps, dy_ptr, dx_ptr, static_cast<int32_t>(N),
        static_cast<int32_t>(C_in), static_cast<int32_t>(C_out),
        static_cast<int32_t>(H_out), static_cast<int32_t>(W_out), w_out_shift,
        static_cast<int32_t>(HW_out), hw_out_shift, static_cast<int32_t>(W_in),
        static_cast<int32_t>(HW_in));
  }
  return true;
}

// V24-5A: Direct Pure-CUDA PTX TensorCore 3x3 Stride-2 Pad-1 Forward (BF16).
// Eliminates Im2ColFlat3x3S2P1, ~50MB cached_col, cuBLAS GEMM, and
// PermuteCBHWtoBCHW on ResNet-18 layer2.0/3.0/4.0 stride-2 convolutions.
// Loads each X input row ONCE via 16B uint4, de-interleaves into even (kw=1)
// and odd (kw=2) SMEM tiles, and synthesizes kw=0 in registers via
// __shfl_up_sync(..., 4) with zero extra global loads!
template <int BN, bool FuseBnStats = false>
__global__ __launch_bounds__(
    (BN == 64) ? 256 : 128,
    (BN == 64)
        ? 2
        : 3) void DirectConv3x3S2P1FwdBf16Kernel(const __nv_bfloat16
                                                     *__restrict__ w_taps_ptr,
                                                 const __nv_bfloat16
                                                     *__restrict__ x_ptr,
                                                 __nv_bfloat16
                                                     *__restrict__ y_ptr,
                                                 int32_t N, int32_t C_out,
                                                 int32_t C_in, int32_t H_in,
                                                 int32_t W_in, int32_t HW_in,
                                                 int32_t W_out,
                                                 int32_t w_out_shift,
                                                 int32_t HW_out,
                                                 int32_t hw_out_shift,
                                                 float2 *__restrict__ partials =
                                                     nullptr,
                                                 int32_t total_blocks = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(BN == 32 || BN == 64);
  constexpr int BM = 64;
  constexpr int BK = 32;
  constexpr int kThreads = (BN == 64) ? 256 : 128;
  constexpr int kWarpNShift = (BN == 64) ? 1 : 0;
  constexpr int kALoads = 256 / kThreads;
  constexpr int kBChunks = BN / 8;
  constexpr int kBChunkShift = (BN == 64) ? 3 : 2;

  union SharedStorage {
    struct {
      alignas(128) __nv_bfloat16 sA[2][3][BM * BK];
      alignas(128) __nv_bfloat16 sB_e[2][BK][BN];
      alignas(128) __nv_bfloat16 sB_o[2][BK][BN];
    } ab;
    alignas(128) __nv_bfloat16 sC_bf16[BM][BN + 8];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB_e = smem.ab.sB_e;
  auto &sB_o = smem.ab.sB_o;

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> kWarpNShift;
  const int32_t warp_n = warp_id & ((1 << kWarpNShift) - 1);
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;

  const int32_t k_steps = (C_in + BK - 1) / BK;
  const int32_t total_steps = 3 * k_steps;
  const int32_t hw_out_mask = HW_out - 1;
  const int32_t w_out_mask = W_out - 1;
  const int64_t tap_stride = static_cast<int64_t>(C_out) * C_in;
  const int64_t x_img_stride = static_cast<int64_t>(C_in) * HW_in;
  const int64_t y_img_stride = static_cast<int64_t>(C_out) * HW_out;

  const int32_t b_row = tid >> kBChunkShift;
  const int32_t b_chunk = tid & (kBChunks - 1);
  const int32_t b_swz = SwizzleBf16Chunk<BN>(b_row, b_chunk);
  const int32_t scol = bn0 + b_chunk * 8;
  const int32_t n_img = scol >> hw_out_shift;
  const int32_t hw_off = scol & hw_out_mask;
  const int32_t oh = hw_off >> w_out_shift;
  const int32_t ow = hw_off & w_out_mask;

  auto load_a_stage = [&](int32_t stage, int32_t kh, int32_t k_step) {
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t a_row = idx >> 2;
      const int32_t a_chunk = idx & 3;
      const int32_t a_swz = SwizzleBf16Chunk<32>(a_row, a_chunk);
      const int32_t co = bm0 + a_row;
      const int32_t ci_a = k_step * BK + a_chunk * 8;
      const bool valid_a = (co < C_out) && (ci_a < C_in);
      const int64_t w_off = static_cast<int64_t>(co) * C_in + ci_a;
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        const void *gptr =
            valid_a ? static_cast<const void *>(
                          w_taps_ptr + (kh * 3 + kw) * tap_stride + w_off)
                    : static_cast<const void *>(w_taps_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][kw][a_row * 32 + a_swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid_a);
      }
    }
    CpAsyncCommitGroup();
  };

  auto load_x_regs = [&](int32_t kh, int32_t k_step, uint4 &v0, uint4 &v1) {
    const int32_t ci_b = k_step * BK + b_row;
    if (ci_b < C_in && n_img < N) {
      if (W_out == 4) {
        const __nv_bfloat16 *x_nc = x_ptr +
                                    static_cast<int64_t>(n_img) * x_img_stride +
                                    static_cast<int64_t>(ci_b) * HW_in;
        const int32_t ih0 = oh * 2 + kh - 1;
        const int32_t ih1 = ih0 + 2;
        v0 = (static_cast<uint32_t>(ih0) < static_cast<uint32_t>(H_in))
                 ? *reinterpret_cast<const uint4 *>(x_nc + ih0 * 8)
                 : make_uint4(0U, 0U, 0U, 0U);
        v1 = (static_cast<uint32_t>(ih1) < static_cast<uint32_t>(H_in))
                 ? *reinterpret_cast<const uint4 *>(x_nc + ih1 * 8)
                 : make_uint4(0U, 0U, 0U, 0U);
      } else {
        const int32_t ih = oh * 2 + kh - 1;
        if (static_cast<uint32_t>(ih) < static_cast<uint32_t>(H_in)) {
          const __nv_bfloat16 *p = x_ptr +
                                   static_cast<int64_t>(n_img) * x_img_stride +
                                   static_cast<int64_t>(ci_b) * HW_in +
                                   static_cast<int64_t>(ih) * W_in + (ow * 2);
          v0 = *reinterpret_cast<const uint4 *>(p);
          v1 = *reinterpret_cast<const uint4 *>(p + 8);
        } else {
          v0 = make_uint4(0U, 0U, 0U, 0U);
          v1 = make_uint4(0U, 0U, 0U, 0U);
        }
      }
    } else {
      v0 = make_uint4(0U, 0U, 0U, 0U);
      v1 = make_uint4(0U, 0U, 0U, 0U);
    }
  };

  auto store_x_smem = [&](int32_t stage, uint4 v0, uint4 v1) {
    uint4 even8, odd8;
    PackEvenOdd8Bf16(v0, v1, even8, odd8);
    *reinterpret_cast<uint4 *>(&sB_e[stage][b_row][b_swz * 8]) = even8;
    *reinterpret_cast<uint4 *>(&sB_o[stage][b_row][b_swz * 8]) = odd8;
  };

  float acc[4][4];
#pragma unroll
  for (int wn = 0; wn < 4; ++wn) {
    acc[wn][0] = 0.0f;
    acc[wn][1] = 0.0f;
    acc[wn][2] = 0.0f;
    acc[wn][3] = 0.0f;
  }

  if (total_steps > 0) {
    load_a_stage(0, 0, 0);
    uint4 v0, v1;
    load_x_regs(0, 0, v0, v1);
    store_x_smem(0, v0, v1);
    CpAsyncWaitGroup<0>();
    __syncthreads();
  }

  int32_t cur_stage = 0;
  int32_t cur_kh = 0;
  int32_t cur_k = 0;
  for (int32_t step = 0; step < total_steps; ++step) {
    const int32_t next_step = step + 1;
    const int32_t next_stage = cur_stage ^ 1;
    int32_t next_kh = cur_kh;
    int32_t next_k = cur_k + 1;
    if (next_k == k_steps) {
      next_k = 0;
      ++next_kh;
    }
    uint4 pref_v0, pref_v1;
    if (next_step < total_steps) {
      load_a_stage(next_stage, next_kh, next_k);
      load_x_regs(next_kh, next_k, pref_v0, pref_v1);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t a_row_ld = warp_m * 16 + (lane & 15);
      const int32_t a_chunk_ld = ks * 2 + (lane >> 4);
      const int32_t a_l_swz = SwizzleBf16Chunk<32>(a_row_ld, a_chunk_ld);

      uint32_t b_even[2][4];
      uint32_t b_odd[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_k_row = ks * 16 + (lane & 15);
        const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
        const int32_t b_l_swz = SwizzleBf16Chunk<BN>(b_k_row, b_n_chunk);
        const uint32_t sbe_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB_e[cur_stage][b_k_row][b_l_swz * 8]));
        const uint32_t sbo_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB_o[cur_stage][b_k_row][b_l_swz * 8]));
        LdMatrixX4Trans(b_even[wn2][0], b_even[wn2][1], b_even[wn2][2],
                        b_even[wn2][3], sbe_addr);
        LdMatrixX4Trans(b_odd[wn2][0], b_odd[wn2][1], b_odd[wn2][2],
                        b_odd[wn2][3], sbo_addr);
      }

      uint32_t a_frag[4];
      // kw = 1: even X columns (2*ow)
      {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sA[cur_stage][1][a_row_ld * 32 + a_l_swz * 8]));
        LdMatrixX4(a_frag[0], a_frag[1], a_frag[2], a_frag[3], sa_addr);
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wn2 * 2 + 0][0], acc[wn2 * 2 + 0][1],
                          acc[wn2 * 2 + 0][2], acc[wn2 * 2 + 0][3], a_frag[0],
                          a_frag[1], a_frag[2], a_frag[3], b_even[wn2][0],
                          b_even[wn2][1]);
          MmaM16N8K16Bf16(acc[wn2 * 2 + 1][0], acc[wn2 * 2 + 1][1],
                          acc[wn2 * 2 + 1][2], acc[wn2 * 2 + 1][3], a_frag[0],
                          a_frag[1], a_frag[2], a_frag[3], b_even[wn2][2],
                          b_even[wn2][3]);
        }
      }
      // kw = 2: odd X columns (2*ow + 1)
      {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sA[cur_stage][2][a_row_ld * 32 + a_l_swz * 8]));
        LdMatrixX4(a_frag[0], a_frag[1], a_frag[2], a_frag[3], sa_addr);
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wn2 * 2 + 0][0], acc[wn2 * 2 + 0][1],
                          acc[wn2 * 2 + 0][2], acc[wn2 * 2 + 0][3], a_frag[0],
                          a_frag[1], a_frag[2], a_frag[3], b_odd[wn2][0],
                          b_odd[wn2][1]);
          MmaM16N8K16Bf16(acc[wn2 * 2 + 1][0], acc[wn2 * 2 + 1][1],
                          acc[wn2 * 2 + 1][2], acc[wn2 * 2 + 1][3], a_frag[0],
                          a_frag[1], a_frag[2], a_frag[3], b_odd[wn2][2],
                          b_odd[wn2][3]);
        }
      }
      // kw = 0: shifted odd X columns (2*ow - 1) via warp shuffle
      {
        const uint32_t sa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sA[cur_stage][0][a_row_ld * 32 + a_l_swz * 8]));
        LdMatrixX4(a_frag[0], a_frag[1], a_frag[2], a_frag[3], sa_addr);
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          uint32_t bl0 = __shfl_up_sync(0xffffffffU, b_odd[wn2][0], 4);
          uint32_t bl1 = __shfl_up_sync(0xffffffffU, b_odd[wn2][1], 4);
          uint32_t bl2 = __shfl_up_sync(0xffffffffU, b_odd[wn2][2], 4);
          uint32_t bl3 = __shfl_up_sync(0xffffffffU, b_odd[wn2][3], 4);
          if (W_out == 16) {
            const uint32_t c7_0 =
                __shfl_sync(0xffffffffU, b_odd[wn2][0], 28 | tid_g);
            const uint32_t c7_1 =
                __shfl_sync(0xffffffffU, b_odd[wn2][1], 28 | tid_g);
            if (group == 0) {
              bl0 = 0U;
              bl1 = 0U;
              bl2 = c7_0;
              bl3 = c7_1;
            }
          } else if (W_out == 8) {
            if (group == 0) {
              bl0 = 0U;
              bl1 = 0U;
              bl2 = 0U;
              bl3 = 0U;
            }
          } else {
            if ((group & 3) == 0) {
              bl0 = 0U;
              bl1 = 0U;
              bl2 = 0U;
              bl3 = 0U;
            }
          }
          MmaM16N8K16Bf16(acc[wn2 * 2 + 0][0], acc[wn2 * 2 + 0][1],
                          acc[wn2 * 2 + 0][2], acc[wn2 * 2 + 0][3], a_frag[0],
                          a_frag[1], a_frag[2], a_frag[3], bl0, bl1);
          MmaM16N8K16Bf16(acc[wn2 * 2 + 1][0], acc[wn2 * 2 + 1][1],
                          acc[wn2 * 2 + 1][2], acc[wn2 * 2 + 1][3], a_frag[0],
                          a_frag[1], a_frag[2], a_frag[3], bl2, bl3);
        }
      }
    }

    if (next_step < total_steps) {
      store_x_smem(next_stage, pref_v0, pref_v1);
      CpAsyncWaitGroup<0>();
    }
    __syncthreads();
    cur_stage = next_stage;
    cur_kh = next_kh;
    cur_k = next_k;
  }

  const int32_t lrow0 = warp_m * 16 + group;
  const int32_t lrow1 = lrow0 + 8;
#pragma unroll
  for (int wn = 0; wn < 4; ++wn) {
    const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
    *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow0][col]) =
        __float22bfloat162_rn(make_float2(acc[wn][0], acc[wn][1]));
    *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow1][col]) =
        __float22bfloat162_rn(make_float2(acc[wn][2], acc[wn][3]));
  }
  __syncthreads();

  constexpr int kOutChunks = BM * kBChunks;
#pragma unroll
  for (int idx = tid; idx < kOutChunks; idx += kThreads) {
    const int32_t lrow = idx >> kBChunkShift;
    const int32_t n_chunk = idx & (kBChunks - 1);
    const int32_t g_co = bm0 + lrow;
    const int32_t scol2 = bn0 + n_chunk * 8;
    const int32_t n_img2 = scol2 >> hw_out_shift;
    const int32_t hw_off2 = scol2 & hw_out_mask;
    float ps = 0.0f;
    float pq = 0.0f;
    if (g_co < C_out && n_img2 < N) {
      const uint4 out_u4 =
          *reinterpret_cast<const uint4 *>(&smem.sC_bf16[lrow][n_chunk * 8]);
      *reinterpret_cast<uint4 *>(
          y_ptr + static_cast<int64_t>(n_img2) * y_img_stride +
          static_cast<int64_t>(g_co) * HW_out + hw_off2) = out_u4;
      if constexpr (FuseBnStats) {
        const __nv_bfloat162 *p2 =
            reinterpret_cast<const __nv_bfloat162 *>(&out_u4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(p2[k]);
          ps += f.x + f.y;
          pq = fmaf(f.x, f.x, fmaf(f.y, f.y, pq));
        }
      }
    }
    if constexpr (FuseBnStats) {
      static_assert(BN == 64, "FuseBnStats requires BN == 64");
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        ps += __shfl_down_sync(0xffffffffU, ps, off);
        pq += __shfl_down_sync(0xffffffffU, pq, off);
      }
      if ((tid & 7) == 0 && g_co < C_out) {
        partials[static_cast<int64_t>(g_co) * total_blocks +
                 static_cast<int32_t>(blockIdx.x)] = make_float2(ps, pq);
      }
    }
  }
#else
  (void)w_taps_ptr;
  (void)x_ptr;
  (void)y_ptr;
  (void)N;
  (void)C_out;
  (void)C_in;
  (void)H_in;
  (void)W_in;
  (void)HW_in;
  (void)W_out;
  (void)w_out_shift;
  (void)HW_out;
  (void)hw_out_shift;
  (void)partials;
  (void)total_blocks;
#endif
}

template <bool Is4x4>
__device__ __forceinline__ uint4 ExtractS2Tap8Bf16(uint4 v0, uint4 v1,
                                                   uint32_t x_prev,
                                                   int32_t kw) {
  if (kw == 1) {
    return PackEven8Bf16(v0, v1);
  }
  const uint4 odd = PackOdd8Bf16(v0, v1);
  if (kw == 2) {
    return odd;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (Is4x4) {
    return make_uint4(odd.x << 16, __byte_perm(odd.x, odd.y, 0x5432U),
                      odd.z << 16, __byte_perm(odd.z, odd.w, 0x5432U));
  } else {
    return make_uint4(
        (odd.x << 16) | x_prev, __byte_perm(odd.x, odd.y, 0x5432U),
        __byte_perm(odd.y, odd.z, 0x5432U), __byte_perm(odd.z, odd.w, 0x5432U));
  }
#else
  (void)x_prev;
  return odd;
#endif
}

// V24-5A: Direct Pure-CUDA PTX TensorCore 3x3 Stride-2 Pad-1 BackwardWeight
// (BF16). Eliminates cached_col read (~50MB), PermuteBCHWtoCBHW on dY, and
// cuBLAS GEMM. Grid = (C_in/64, C_out/64, 9 * split_n) -> 288-324 CTAs
// saturating RTX 5090 (170 SMs) at 16KB SMEM (4-5 CTAs/SM) with register-
// prefetched X overlapped with TensorCore MMA!
template <bool Is4x4>
__global__ __launch_bounds__(128, 3) void DirectConv3x3S2P1DwBf16Kernel(
    const __nv_bfloat16 *__restrict__ x_ptr,
    const __nv_bfloat16 *__restrict__ dy_ptr, float *__restrict__ partial_ptr,
    int32_t N, int32_t C_out, int32_t C_in, int32_t H_in, int32_t W_in,
    int32_t HW_in, int32_t W_out, int32_t w_out_shift, int32_t HW_out,
    int32_t hw_steps, int32_t hw_steps_shift, int32_t split_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 32;

  __shared__ alignas(128) __nv_bfloat16 sA[2][BM][BK];
  __shared__ alignas(128) __nv_bfloat16 sB[2][BN][BK];

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t bz = static_cast<int32_t>(blockIdx.z);
  const int32_t tap = bz / split_n;
  const int32_t s = bz - tap * split_n;
  const int32_t kh = (tap < 3) ? 0 : ((tap < 6) ? 1 : 2);
  const int32_t kw = tap - kh * 3;

  const int32_t all_steps = Is4x4 ? (N >> 1) : (N * hw_steps);
  const int32_t step_start = (s * all_steps) / split_n;
  const int32_t step_end = ((s + 1) * all_steps) / split_n;
  const int32_t total_steps = step_end - step_start;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 1;
  const int32_t warp_n = warp_id & 1;

  const int32_t w_out_mask = W_out - 1;
  const int64_t x_img_stride = static_cast<int64_t>(C_in) * HW_in;
  const int64_t dy_img_stride = static_cast<int64_t>(C_out) * HW_out;

  auto load_a_stage = [&](int32_t stage, int32_t local_step) {
    const int32_t gstep = step_start + local_step;
    if constexpr (Is4x4) {
      const int32_t n_base = gstep * 2;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> 2;
        const int32_t chunk = idx & 3;
        const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
        const int32_t co = bm0 + row;
        const int32_t n_img = n_base + (chunk >> 1);
        const int32_t half_img = chunk & 1;
        const bool valid = (co < C_out) && (n_img < N);
        const void *gptr =
            valid ? static_cast<const void *>(
                        dy_ptr + static_cast<int64_t>(n_img) * dy_img_stride +
                        static_cast<int64_t>(co) * 16 + half_img * 8)
                  : static_cast<const void *>(dy_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row][swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
      CpAsyncCommitGroup();
    } else {
      const int32_t n_img = gstep >> hw_steps_shift;
      const int32_t hw_base = (gstep & (hw_steps - 1)) * 32;
      const __nv_bfloat16 *dy_n =
          dy_ptr + static_cast<int64_t>(n_img) * dy_img_stride + hw_base;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> 2;
        const int32_t chunk = idx & 3;
        const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
        const int32_t co = bm0 + row;
        const bool valid = (co < C_out);
        const void *gptr =
            valid ? static_cast<const void *>(
                        dy_n + static_cast<int64_t>(co) * HW_out + chunk * 8)
                  : static_cast<const void *>(dy_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row][swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
      CpAsyncCommitGroup();
    }
  };

  auto load_x_regs = [&](int32_t local_step, uint4 v0[2], uint4 v1[2],
                         uint32_t xprev[2]) {
    const int32_t gstep = step_start + local_step;
    if constexpr (Is4x4) {
      const int32_t n_base = gstep * 2;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> 2;
        const int32_t chunk = idx & 3;
        const int32_t ci = bn0 + row;
        const int32_t n_img = n_base + (chunk >> 1);
        const int32_t half_img = chunk & 1;
        xprev[i] = 0U;
        if (ci < C_in && n_img < N) {
          const __nv_bfloat16 *x_nc =
              x_ptr + static_cast<int64_t>(n_img) * x_img_stride +
              static_cast<int64_t>(ci) * 64;
          const int32_t ih0 = half_img * 4 + kh - 1;
          const int32_t ih1 = ih0 + 2;
          v0[i] = (static_cast<uint32_t>(ih0) < static_cast<uint32_t>(H_in))
                      ? *reinterpret_cast<const uint4 *>(x_nc + ih0 * 8)
                      : make_uint4(0U, 0U, 0U, 0U);
          v1[i] = (static_cast<uint32_t>(ih1) < static_cast<uint32_t>(H_in))
                      ? *reinterpret_cast<const uint4 *>(x_nc + ih1 * 8)
                      : make_uint4(0U, 0U, 0U, 0U);
        } else {
          v0[i] = make_uint4(0U, 0U, 0U, 0U);
          v1[i] = make_uint4(0U, 0U, 0U, 0U);
        }
      }
    } else {
      const int32_t n_img = gstep >> hw_steps_shift;
      const int32_t hw_base = (gstep & (hw_steps - 1)) * 32;
      const __nv_bfloat16 *x_n =
          x_ptr + static_cast<int64_t>(n_img) * x_img_stride;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t row = idx >> 2;
        const int32_t chunk = idx & 3;
        const int32_t ci = bn0 + row;
        const int32_t hw_off = hw_base + chunk * 8;
        const int32_t oh = hw_off >> w_out_shift;
        const int32_t ow = hw_off & w_out_mask;
        const int32_t ih = oh * 2 + kh - 1;
        if (ci < C_in &&
            static_cast<uint32_t>(ih) < static_cast<uint32_t>(H_in)) {
          const __nv_bfloat16 *p0 = x_n + static_cast<int64_t>(ci) * HW_in +
                                    static_cast<int64_t>(ih) * W_in + (ow * 2);
          v0[i] = *reinterpret_cast<const uint4 *>(p0);
          v1[i] = *reinterpret_cast<const uint4 *>(p0 + 8);
          xprev[i] = (kw == 0 && ow > 0)
                         ? static_cast<uint32_t>(
                               *reinterpret_cast<const uint16_t *>(p0 - 1))
                         : 0U;
        } else {
          v0[i] = make_uint4(0U, 0U, 0U, 0U);
          v1[i] = make_uint4(0U, 0U, 0U, 0U);
          xprev[i] = 0U;
        }
      }
    }
  };

  auto store_x_smem = [&](int32_t stage, const uint4 v0[2], const uint4 v1[2],
                          const uint32_t xprev[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t row = idx >> 2;
      const int32_t chunk = idx & 3;
      const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
      *reinterpret_cast<uint4 *>(&sB[stage][row][swz * 8]) =
          ExtractS2Tap8Bf16<Is4x4>(v0[i], v1[i], xprev[i], kw);
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

  if (total_steps > 0) {
    load_a_stage(0, 0);
    uint4 v0[2], v1[2];
    uint32_t xprev[2];
    load_x_regs(0, v0, v1, xprev);
    store_x_smem(0, v0, v1, xprev);
    CpAsyncWaitGroup<0>();
    __syncthreads();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < total_steps; ++step) {
    const int32_t next_step = step + 1;
    const int32_t next_stage = cur_stage ^ 1;
    uint4 pref_v0[2], pref_v1[2];
    uint32_t pref_xprev[2];
    if (next_step < total_steps) {
      load_a_stage(next_stage, next_step);
      load_x_regs(next_step, pref_v0, pref_v1, pref_xprev);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleBf16Chunk<32>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_row][a_swz * 8]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
      }
      uint32_t b_frag[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_row =
            warp_n * 32 + wn2 * 16 + (((lane >> 4) << 3) | (lane & 7));
        const int32_t b_chunk = ks * 2 + ((lane >> 3) & 1);
        const int32_t b_swz = SwizzleBf16Chunk<32>(b_row, b_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_row][b_swz * 8]));
        LdMatrixX4(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                   b_frag[wn2][3], saddr);
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }

    if (next_step < total_steps) {
      store_x_smem(next_stage, pref_v0, pref_v1, pref_xprev);
      CpAsyncWaitGroup<0>();
    }
    __syncthreads();
    cur_stage = next_stage;
  }

  float *dst_base = partial_ptr + (static_cast<int64_t>(s) * 9 + tap) *
                                      (static_cast<int64_t>(C_out) * C_in);
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int32_t row0 = bm0 + warp_m * 32 + wm * 16 + group;
    const int32_t row1 = row0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col = bn0 + warp_n * 32 + wn * 8 + tid_g * 2;
      if (col + 1 < C_in) {
        if (row0 < C_out) {
          *reinterpret_cast<float2 *>(dst_base +
                                      static_cast<int64_t>(row0) * C_in + col) =
              make_float2(acc[wm][wn][0], acc[wm][wn][1]);
        }
        if (row1 < C_out) {
          *reinterpret_cast<float2 *>(dst_base +
                                      static_cast<int64_t>(row1) * C_in + col) =
              make_float2(acc[wm][wn][2], acc[wm][wn][3]);
        }
      }
    }
  }
#else
  (void)x_ptr;
  (void)dy_ptr;
  (void)partial_ptr;
  (void)N;
  (void)C_out;
  (void)C_in;
  (void)H_in;
  (void)W_in;
  (void)HW_in;
  (void)W_out;
  (void)w_out_shift;
  (void)HW_out;
  (void)hw_steps;
  (void)hw_steps_shift;
  (void)split_n;
#endif
}

// Coalesced Split-N Reduction + Tap Transpose: [split_n, 9, C_out, C_in] ->
// [C_out, C_in, 9] (FP32). 100% coalesced reads and 100% coalesced writes!
__global__ __launch_bounds__(256, 4) void ReducePackDw3x3TapsKernel(
    const float *__restrict__ partial_ptr, float *__restrict__ dw_ptr,
    int32_t C_out, int32_t C_in, int32_t split_n) {
  __shared__ float sDW[32][72];
  const int32_t ci0 = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t co0 = static_cast<int32_t>(blockIdx.y) * 32;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t r = tid >> 3;
  const int32_t u = tid & 7;
  const int32_t co = co0 + r;
  const int32_t ci = ci0 + u;
  const int64_t tap_stride = static_cast<int64_t>(C_out) * C_in;
  const int64_t split_stride = tap_stride * 9;

  if (co < C_out && ci < C_in) {
    const int64_t base_off = static_cast<int64_t>(co) * C_in + ci;
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
      float sum = 0.0f;
      for (int32_t s = 0; s < split_n; ++s) {
        sum += partial_ptr[s * split_stride + tap * tap_stride + base_off];
      }
      sDW[r][u * 9 + tap] = sum;
    }
  }
  __syncthreads();

  if (co < C_out && ci0 + 8 <= C_in) {
    float *dst_row = dw_ptr + (static_cast<int64_t>(co) * C_in + ci0) * 9;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      dst_row[k * 8 + u] = sDW[r][k * 8 + u];
    }
  }
}

inline bool LaunchDirectConv3x3S2P1FwdBf16(
    const Device &device, const __nv_bfloat16 *x_ptr,
    const __nv_bfloat16 *w_ptr, __nv_bfloat16 *y_ptr, int64_t N, int64_t C_out,
    int64_t C_in, int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW,
    int64_t dH, int64_t dW, int64_t groups, cudaStream_t stream) {
  if (!CanBypassS2_3x3Bf16Cache(DataType::kBFLOAT16, N, C_out, C_in, H_in, W_in,
                                H_out, W_out, kH, kW, sH, sW, pH, pW, dH, dW,
                                groups, false, device.index()) ||
      !Is16ByteAligned(x_ptr) || !Is16ByteAligned(w_ptr) ||
      !Is16ByteAligned(y_ptr)) {
    return false;
  }
  __nv_bfloat16 *w_taps =
      LaunchPackW3x3ToTapsBf16(device, w_ptr, C_out, C_in, stream);
  const int64_t HW_out = H_out * W_out;
  const int64_t HW_in = H_in * W_in;
  const int64_t M_flat = N * HW_out;
  const int32_t w_out_shift = ExactLog2OrNeg1(W_out);
  const int32_t hw_out_shift = ExactLog2OrNeg1(HW_out);
  const dim3 grid(static_cast<unsigned int>(CEIL_DIV(M_flat, 64)),
                  static_cast<unsigned int>(CEIL_DIV(C_out, 64)), 1);
  DirectConv3x3S2P1FwdBf16Kernel<64><<<grid, 256, 0, stream>>>(
      w_taps, x_ptr, y_ptr, static_cast<int32_t>(N),
      static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
      static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
      static_cast<int32_t>(HW_in), static_cast<int32_t>(W_out), w_out_shift,
      static_cast<int32_t>(HW_out), hw_out_shift);
  return true;
}

inline bool LaunchDirectConv3x3S2P1DwBf16(
    const Device &device, const __nv_bfloat16 *x_ptr,
    const __nv_bfloat16 *dy_ptr, float *dw_ptr, int64_t N, int64_t C_out,
    int64_t C_in, int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
    int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW,
    int64_t dH, int64_t dW, int64_t groups, cudaStream_t stream) {
  if (!CanBypassS2_3x3Bf16Cache(DataType::kBFLOAT16, N, C_out, C_in, H_in, W_in,
                                H_out, W_out, kH, kW, sH, sW, pH, pW, dH, dW,
                                groups, false, device.index()) ||
      !Is16ByteAligned(x_ptr) || !Is16ByteAligned(dy_ptr) ||
      !Is16ByteAligned(dw_ptr)) {
    return false;
  }
  const int64_t HW_out = H_out * W_out;
  const int64_t HW_in = H_in * W_in;
  const int32_t w_out_shift = ExactLog2OrNeg1(W_out);
  const int64_t w_elems = 9 * C_out * C_in;
  const int64_t tiles = CEIL_DIV(C_out, 64) * CEIL_DIV(C_in, 64) * 9;
  const int64_t all_steps = N * (HW_out / 32);
  const int64_t sm_count = GetCachedSmCount(device.index());
  const int64_t target_ctas = (sm_count > 0) ? (sm_count * 2) : 340;
  const int64_t max_s_k = std::max<int64_t>(1, all_steps / 16);
  const int64_t max_s_ws =
      std::max<int64_t>(1, (16LL << 20) / std::max<int64_t>(w_elems * 4, 1));
  const int64_t max_s = std::min<int64_t>({all_steps, max_s_k, max_s_ws, 32});
  const int32_t split_n = static_cast<int32_t>(
      std::min<int64_t>(max_s, std::max<int64_t>(1, target_ctas / tiles)));

  float *partial_ptr = static_cast<float *>(
      GetConvWorkspace(device, 0,
                       static_cast<size_t>(split_n) *
                           static_cast<size_t>(w_elems) * sizeof(float)));
  const dim3 grid(static_cast<unsigned int>(CEIL_DIV(C_in, 64)),
                  static_cast<unsigned int>(CEIL_DIV(C_out, 64)),
                  static_cast<unsigned int>(9 * split_n));
  const int32_t hw_steps = static_cast<int32_t>(HW_out / 32);
  const int32_t hw_steps_shift = ExactLog2OrNeg1(hw_steps);
  DirectConv3x3S2P1DwBf16Kernel<false><<<grid, 128, 0, stream>>>(
      x_ptr, dy_ptr, partial_ptr, static_cast<int32_t>(N),
      static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
      static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
      static_cast<int32_t>(HW_in), static_cast<int32_t>(W_out), w_out_shift,
      static_cast<int32_t>(HW_out), hw_steps, hw_steps_shift, split_n);
  const dim3 pack_grid(static_cast<unsigned int>(C_in / 8),
                       static_cast<unsigned int>(CEIL_DIV(C_out, 32)), 1);
  ReducePackDw3x3TapsKernel<<<pack_grid, 256, 0, stream>>>(
      partial_ptr, dw_ptr, static_cast<int32_t>(C_out),
      static_cast<int32_t>(C_in), split_n);
  return true;
}
// dX kernel. Supports BN=128 (256 threads, 37KB SMEM) and BN=64 (128 threads,
// 24KB SMEM, 2x CTAs for narrow projection layers on 4x4/8x8).
// V19-8A + V19-9A + V20-3c + V20-5A: Multi-Image Strided-N BF16 TensorCore 1x1
// Conv2d Forward & dX kernel. Supports:
// - BM=64, BN=128 (256 threads, 36KB SMEM)
// - BM=64, BN=64  (128 threads, 24KB SMEM)
// - BM=32, BN=64  (128 threads, 18KB SMEM, 0% M-padding on C=64/96/160 & 2x
//   CTAs on narrow 4x4/8x8 projections!)
template <int BM, int BN, bool TransW, bool Accum, int STAGES = 3,
          bool FragDb = false>
__global__
__launch_bounds__((BN == 128) ? 256 : 128) void Direct1x1PointwiseMultiImgFwdDxBf16Kernel(
    const __nv_bfloat16 *__restrict__ w_ptr,
    const __nv_bfloat16 *__restrict__ in_ptr,
    __nv_bfloat16 *__restrict__ out_ptr, int32_t N, int32_t M_dim,
    int32_t K_dim, int32_t HW, int32_t hw_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((BM == 64 && (BN == 128 || BN == 64)) ||
                (BM == 32 && BN == 64));
  static_assert(STAGES == 2 || STAGES == 3 || STAGES == 4);
  constexpr int BK = 32;
  constexpr int kThreads = (BN == 128) ? 256 : 128;
  constexpr int kWarpNShift = (BN == 128) ? 2 : 1;
  constexpr int kWarpTileM = BM / 2;
  constexpr int kWM = kWarpTileM / 16;
  constexpr int kALoads = (BM * 4) / kThreads;
  constexpr int kBChunks = BN / 8;
  constexpr int kBChunkShift = (BN == 128) ? 4 : 3;

  union SharedStorage {
    struct {
      alignas(128) __nv_bfloat16 sA[STAGES][BM * BK];
      alignas(128) __nv_bfloat16 sB[STAGES][BK][BN];
    } ab;
    alignas(128) __nv_bfloat16 sC_bf16[32][BN + 8];
    alignas(128) float sC_f32[32][BN + 4];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB = smem.ab.sB;

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> kWarpNShift;
  const int32_t warp_n = warp_id & ((1 << kWarpNShift) - 1);

  const int32_t k_steps = (K_dim + BK - 1) / BK;
  const int32_t hw_mask = HW - 1;
  const int64_t in_img_stride = static_cast<int64_t>(K_dim) * HW;
  const int64_t out_img_stride = static_cast<int64_t>(M_dim) * HW;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
    if constexpr (!TransW) {
#pragma unroll
      for (int i = 0; i < kALoads; ++i) {
        const int32_t idx = tid + i * kThreads;
        const int32_t row = idx >> 2;
        const int32_t chunk = idx & 3;
        const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
        const int32_t m_idx = bm0 + row;
        const int32_t k_idx = bk0 + chunk * 8;
        const bool valid = (m_idx < M_dim) && (k_idx < K_dim);
        const void *gptr =
            valid ? static_cast<const void *>(
                        w_ptr + static_cast<int64_t>(m_idx) * K_dim + k_idx)
                  : static_cast<const void *>(w_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row * 32 + swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
    } else if constexpr (BM == 32) {
      const int32_t row = tid >> 2;
      const int32_t chunk = tid & 3;
      const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
      const int32_t k_idx = bk0 + row;
      const int32_t m_idx = bm0 + chunk * 8;
      const bool valid = (k_idx < K_dim) && (m_idx < M_dim);
      const void *gptr =
          valid ? static_cast<const void *>(
                      w_ptr + static_cast<int64_t>(k_idx) * M_dim + m_idx)
                : static_cast<const void *>(w_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row * 32 + swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    } else {
#pragma unroll
      for (int i = 0; i < kALoads; ++i) {
        const int32_t idx = tid + i * kThreads;
        const int32_t row = idx >> 3;
        const int32_t chunk = idx & 7;
        const int32_t swz = SwizzleBf16Chunk<64>(row, chunk);
        const int32_t k_idx = bk0 + row;
        const int32_t m_idx = bm0 + chunk * 8;
        const bool valid = (k_idx < K_dim) && (m_idx < M_dim);
        const void *gptr =
            valid ? static_cast<const void *>(
                        w_ptr + static_cast<int64_t>(k_idx) * M_dim + m_idx)
                  : static_cast<const void *>(w_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row * 64 + swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t k_row = idx >> kBChunkShift;
      const int32_t n_chunk = idx & (kBChunks - 1);
      const int32_t swz = n_chunk ^ (k_row & 7);
      const int32_t k_idx = bk0 + k_row;
      const int32_t scol = bn0 + n_chunk * 8;
      const int32_t n_img = scol >> hw_shift;
      const int32_t hw_off = scol & hw_mask;
      const bool valid = (k_idx < K_dim) && (n_img < N);
      const void *gptr =
          valid ? static_cast<const void *>(
                      in_ptr + static_cast<int64_t>(n_img) * in_img_stride +
                      static_cast<int64_t>(k_idx) * HW + hw_off)
                : static_cast<const void *>(in_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][k_row][swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
  };

  float acc[kWM][4][4];
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < k_steps) {
      load_stage(st, st);
    }
    CpAsyncCommitGroup();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < k_steps; ++step) {
    CpAsyncWaitGroup<STAGES - 2>();
    __syncthreads();

    const int32_t next_step = step + (STAGES - 1);
    const int32_t next_stage =
        (STAGES == 4)
            ? ((cur_stage + 3) & 3)
            : ((STAGES == 2) ? (cur_stage ^ 1)
                             : ((cur_stage == 0) ? 2 : (cur_stage - 1)));
    if (next_step < k_steps) {
      load_stage(next_stage, next_step);
    }
    CpAsyncCommitGroup();

    if constexpr (FragDb) {
      uint32_t a_frag[2][kWM][4];
      uint32_t b_frag[2][2][4];
      auto load_frags = [&](int ks, int buf) {
#pragma unroll
        for (int wm = 0; wm < kWM; ++wm) {
          if constexpr (!TransW) {
            const int32_t a_row = warp_m * kWarpTileM + wm * 16 + (lane & 15);
            const int32_t a_chunk = ks * 2 + (lane >> 4);
            const int32_t a_swz = SwizzleBf16Chunk<32>(a_row, a_chunk);
            const uint32_t saddr =
                static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sA[cur_stage][a_row * 32 + a_swz * 8]));
            LdMatrixX4(a_frag[buf][wm][0], a_frag[buf][wm][1],
                       a_frag[buf][wm][2], a_frag[buf][wm][3], saddr);
          } else if constexpr (BM == 32) {
            const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
            const int32_t a_m_chunk =
                ((warp_m * kWarpTileM) >> 3) + ((lane >> 3) & 1);
            const int32_t a_swz = SwizzleBf16Chunk<32>(a_k_row, a_m_chunk);
            const uint32_t saddr =
                static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sA[cur_stage][a_k_row * 32 + a_swz * 8]));
            LdMatrixX4Trans(a_frag[buf][wm][0], a_frag[buf][wm][1],
                            a_frag[buf][wm][2], a_frag[buf][wm][3], saddr);
          } else {
            const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
            const int32_t a_m_chunk =
                ((warp_m * 32 + wm * 16) >> 3) + ((lane >> 3) & 1);
            const int32_t a_swz = SwizzleBf16Chunk<64>(a_k_row, a_m_chunk);
            const uint32_t saddr =
                static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sA[cur_stage][a_k_row * 64 + a_swz * 8]));
            LdMatrixX4Trans(a_frag[buf][wm][0], a_frag[buf][wm][1],
                            a_frag[buf][wm][2], a_frag[buf][wm][3], saddr);
          }
        }
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          const int32_t b_k_row = ks * 16 + (lane & 15);
          const int32_t b_n_chunk =
              ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
          const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
          const uint32_t saddr = static_cast<uint32_t>(
              __cvta_generic_to_shared(&sB[cur_stage][b_k_row][b_swz * 8]));
          LdMatrixX4Trans(b_frag[buf][wn2][0], b_frag[buf][wn2][1],
                          b_frag[buf][wn2][2], b_frag[buf][wn2][3], saddr);
        }
      };
      load_frags(0, 0);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < 2) {
          load_frags(ks + 1, cur ^ 1);
        }
#pragma unroll
        for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
          for (int wn2 = 0; wn2 < 2; ++wn2) {
            MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                            acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                            a_frag[cur][wm][0], a_frag[cur][wm][1],
                            a_frag[cur][wm][2], a_frag[cur][wm][3],
                            b_frag[cur][wn2][0], b_frag[cur][wn2][1]);
            MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                            acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                            a_frag[cur][wm][0], a_frag[cur][wm][1],
                            a_frag[cur][wm][2], a_frag[cur][wm][3],
                            b_frag[cur][wn2][2], b_frag[cur][wn2][3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t a_frag[kWM][4];
#pragma unroll
        for (int wm = 0; wm < kWM; ++wm) {
          if constexpr (!TransW) {
            const int32_t a_row = warp_m * kWarpTileM + wm * 16 + (lane & 15);
            const int32_t a_chunk = ks * 2 + (lane >> 4);
            const int32_t a_swz = SwizzleBf16Chunk<32>(a_row, a_chunk);
            const uint32_t saddr =
                static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sA[cur_stage][a_row * 32 + a_swz * 8]));
            LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                       a_frag[wm][3], saddr);
          } else if constexpr (BM == 32) {
            const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
            const int32_t a_m_chunk =
                ((warp_m * kWarpTileM) >> 3) + ((lane >> 3) & 1);
            const int32_t a_swz = SwizzleBf16Chunk<32>(a_k_row, a_m_chunk);
            const uint32_t saddr =
                static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sA[cur_stage][a_k_row * 32 + a_swz * 8]));
            LdMatrixX4Trans(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                            a_frag[wm][3], saddr);
          } else {
            const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
            const int32_t a_m_chunk =
                ((warp_m * 32 + wm * 16) >> 3) + ((lane >> 3) & 1);
            const int32_t a_swz = SwizzleBf16Chunk<64>(a_k_row, a_m_chunk);
            const uint32_t saddr =
                static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sA[cur_stage][a_k_row * 64 + a_swz * 8]));
            LdMatrixX4Trans(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                            a_frag[wm][3], saddr);
          }
        }
        uint32_t b_frag[2][4];
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          const int32_t b_k_row = ks * 16 + (lane & 15);
          const int32_t b_n_chunk =
              ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
          const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
          const uint32_t saddr = static_cast<uint32_t>(
              __cvta_generic_to_shared(&sB[cur_stage][b_k_row][b_swz * 8]));
          LdMatrixX4Trans(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                          b_frag[wn2][3], saddr);
        }
#pragma unroll
        for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
          for (int wn2 = 0; wn2 < 2; ++wn2) {
            MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                            acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                            a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                            a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
            MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                            acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                            a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                            a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
          }
        }
      }
    }

    cur_stage =
        (STAGES == 4)
            ? ((cur_stage + 1) & 3)
            : ((STAGES == 2) ? (cur_stage ^ 1)
                             : ((cur_stage == 2) ? 0 : (cur_stage + 1)));
  }

  CpAsyncWaitGroup<0>();
  __syncthreads();

  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
  constexpr int kOutChunks = 32 * kBChunks;  // 32 rows * (BN / 8) uint4s
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
    if constexpr (!Accum) {
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
        *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow0][col]) =
            __float22bfloat162_rn(make_float2(acc[wm][wn][0], acc[wm][wn][1]));
        *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow1][col]) =
            __float22bfloat162_rn(make_float2(acc[wm][wn][2], acc[wm][wn][3]));
      }
      __syncthreads();
#pragma unroll
      for (int idx = tid; idx < kOutChunks; idx += kThreads) {
        const int32_t lrow = idx >> kBChunkShift;
        const int32_t col = (idx & (kBChunks - 1)) << 3;
        const int32_t g_row =
            bm0 +
            ((BM == 32) ? lrow : ((lrow >> 4) * 32 + wm * 16 + (lrow & 15)));
        const int32_t scol = bn0 + col;
        const int32_t n_img = scol >> hw_shift;
        if (g_row < M_dim && n_img < N) {
          const int32_t hw_off = scol & hw_mask;
          *reinterpret_cast<uint4 *>(
              out_ptr + static_cast<int64_t>(n_img) * out_img_stride +
              static_cast<int64_t>(g_row) * HW + hw_off) =
              *reinterpret_cast<const uint4 *>(&smem.sC_bf16[lrow][col]);
        }
      }
    } else {
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
        smem.sC_f32[lrow0][col + 0] = acc[wm][wn][0];
        smem.sC_f32[lrow0][col + 1] = acc[wm][wn][1];
        smem.sC_f32[lrow1][col + 0] = acc[wm][wn][2];
        smem.sC_f32[lrow1][col + 1] = acc[wm][wn][3];
      }
      __syncthreads();
#pragma unroll
      for (int idx = tid; idx < kOutChunks; idx += kThreads) {
        const int32_t lrow = idx >> kBChunkShift;
        const int32_t col = (idx & (kBChunks - 1)) << 3;
        const int32_t g_row =
            bm0 +
            ((BM == 32) ? lrow : ((lrow >> 4) * 32 + wm * 16 + (lrow & 15)));
        const int32_t scol = bn0 + col;
        const int32_t n_img = scol >> hw_shift;
        if (g_row < M_dim && n_img < N) {
          const int32_t hw_off = scol & hw_mask;
          uint4 *dst = reinterpret_cast<uint4 *>(
              out_ptr + static_cast<int64_t>(n_img) * out_img_stride +
              static_cast<int64_t>(g_row) * HW + hw_off);
          const uint4 prev_raw = *dst;
          const __nv_bfloat162 *pp =
              reinterpret_cast<const __nv_bfloat162 *>(&prev_raw);
          __nv_bfloat162 out_p[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 pf = __bfloat1622float2(pp[k]);
            out_p[k] = __float22bfloat162_rn(
                make_float2(pf.x + smem.sC_f32[lrow][col + k * 2],
                            pf.y + smem.sC_f32[lrow][col + k * 2 + 1]));
          }
          *dst = *reinterpret_cast<const uint4 *>(out_p);
        }
      }
    }
    if (wm + 1 < kWM) {
      __syncthreads();
    }
  }
#else
  (void)w_ptr;
  (void)in_ptr;
  (void)out_ptr;
  (void)N;
  (void)M_dim;
  (void)K_dim;
  (void)HW;
  (void)hw_shift;
#endif
}

// V20-3: Single-Image Strided-N BF16 TensorCore 1x1 Conv2d Forward & dX kernel
// for HW >= 128 (e.g. 16x16 HW=256 and 32x32 HW=1024), replacing cuBLASLt's
// 1-stage wmma_32x32 fallback on narrow/expand pointwise layers.
// Supports BM in {32, 48, 64} (0% M-padding on C=16/32/96/144/192) and
// STAGES=1 fast path when K <= 32 (10-12KB SMEM, zero pipeline loop).
template <int BM, int STAGES, bool TransW, bool Accum>
__global__
__launch_bounds__((BM == 64) ? 256 : 128) void Direct1x1PointwiseSingleImgFwdDxBf16Kernel(
    const __nv_bfloat16 *__restrict__ w_ptr,
    const __nv_bfloat16 *__restrict__ in_ptr,
    __nv_bfloat16 *__restrict__ out_ptr, int32_t M_dim, int32_t K_dim,
    int32_t HW, int32_t tiles_per_img, int32_t tiles_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(BM == 32 || BM == 48 || BM == 64);
  static_assert(STAGES == 1 || STAGES == 3);
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int kThreads = (BM == 64) ? 256 : 128;
  constexpr int kWarpTileM = (BM == 64) ? 32 : BM;
  constexpr int kWM = kWarpTileM / 16;
  constexpr int kAWidth = (!TransW) ? 32 : ((BM == 32) ? 32 : 64);
  constexpr int kASize = (!TransW) ? (BM * 32) : (32 * kAWidth);
  constexpr int kBLoads = (BK * (BN / 8)) / kThreads;

  constexpr int kStageOutRows = (BM == 64 && !Accum) ? 32 : 16;
  union SharedStorage {
    struct {
      alignas(128) __nv_bfloat16 sA[STAGES][kASize];
      alignas(128) __nv_bfloat16 sB[STAGES][BK][BN];
    } ab;
    alignas(128) __nv_bfloat16 sC_bf16[kStageOutRows][BN + 8];
    alignas(128) float sC_f32[16][BN + 4];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB = smem.ab.sB;

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  int32_t n_img, tile_in_img;
  if (tiles_shift >= 0) {
    n_img = bx >> tiles_shift;
    tile_in_img = bx & ((1 << tiles_shift) - 1);
  } else {
    n_img = bx / tiles_per_img;
    tile_in_img = bx - n_img * tiles_per_img;
  }
  const int32_t hw_base = tile_in_img << 7;
  const __nv_bfloat16 *in_base =
      in_ptr + static_cast<int64_t>(n_img) * static_cast<int64_t>(K_dim) * HW +
      hw_base;
  __nv_bfloat16 *out_base =
      out_ptr + static_cast<int64_t>(n_img) * static_cast<int64_t>(M_dim) * HW +
      hw_base;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = (BM == 64) ? (warp_id >> 2) : 0;
  const int32_t warp_n = warp_id & 3;

  const int32_t k_steps = (K_dim + BK - 1) / BK;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
    if constexpr (!TransW) {
      constexpr int kAChunks = BM * 4;
#pragma unroll
      for (int idx = tid; idx < kAChunks; idx += kThreads) {
        const int32_t row = idx >> 2;
        const int32_t chunk = idx & 3;
        const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
        const int32_t m_idx = bm0 + row;
        const int32_t k_idx = bk0 + chunk * 8;
        const bool valid = (m_idx < M_dim) && (k_idx < K_dim);
        const void *gptr =
            valid ? static_cast<const void *>(
                        w_ptr + static_cast<int64_t>(m_idx) * K_dim + k_idx)
                  : static_cast<const void *>(w_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row * 32 + swz * 8]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
    } else if constexpr (BM == 32) {
      const int32_t row = tid >> 2;
      const int32_t chunk = tid & 3;
      const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
      const int32_t k_idx = bk0 + row;
      const int32_t m_idx = bm0 + chunk * 8;
      const bool valid = (k_idx < K_dim) && (m_idx < M_dim);
      const void *gptr =
          valid ? static_cast<const void *>(
                      w_ptr + static_cast<int64_t>(k_idx) * M_dim + m_idx)
                : static_cast<const void *>(w_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row * 32 + swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    } else {
      constexpr int kMaxChunk = BM / 8;
#pragma unroll
      for (int idx = tid; idx < 256; idx += kThreads) {
        const int32_t row = idx >> 3;
        const int32_t chunk = idx & 7;
        if (chunk < kMaxChunk) {
          const int32_t swz = SwizzleBf16Chunk<64>(row, chunk);
          const int32_t k_idx = bk0 + row;
          const int32_t m_idx = bm0 + chunk * 8;
          const bool valid = (k_idx < K_dim) && (m_idx < M_dim);
          const void *gptr =
              valid ? static_cast<const void *>(
                          w_ptr + static_cast<int64_t>(k_idx) * M_dim + m_idx)
                    : static_cast<const void *>(w_ptr);
          const uint32_t saddr = static_cast<uint32_t>(
              __cvta_generic_to_shared(&sA[stage][row * 64 + swz * 8]));
          CpAsync16ZeroFill(saddr, gptr, valid);
        }
      }
    }

#pragma unroll
    for (int i = 0; i < kBLoads; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t k_row = idx >> 4;
      const int32_t n_chunk = idx & 15;
      const int32_t swz = n_chunk ^ (k_row & 7);
      const int32_t k_idx = bk0 + k_row;
      const bool valid = (k_idx < K_dim);
      const void *gptr =
          valid ? static_cast<const void *>(
                      in_base + static_cast<int64_t>(k_idx) * HW + n_chunk * 8)
                : static_cast<const void *>(in_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][k_row][swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
  };

  float acc[kWM][4][4];
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

  auto compute_stage = [&](int32_t stage) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[kWM][4];
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
        if constexpr (!TransW) {
          const int32_t a_row = warp_m * kWarpTileM + wm * 16 + (lane & 15);
          const int32_t a_chunk = ks * 2 + (lane >> 4);
          const int32_t a_swz = SwizzleBf16Chunk<32>(a_row, a_chunk);
          const uint32_t saddr = static_cast<uint32_t>(
              __cvta_generic_to_shared(&sA[stage][a_row * 32 + a_swz * 8]));
          LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                     saddr);
        } else if constexpr (BM == 32) {
          const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
          const int32_t a_m_chunk = (wm * 2) + ((lane >> 3) & 1);
          const int32_t a_swz = SwizzleBf16Chunk<32>(a_k_row, a_m_chunk);
          const uint32_t saddr = static_cast<uint32_t>(
              __cvta_generic_to_shared(&sA[stage][a_k_row * 32 + a_swz * 8]));
          LdMatrixX4Trans(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], saddr);
        } else {
          const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
          const int32_t a_m_chunk =
              ((warp_m * kWarpTileM + wm * 16) >> 3) + ((lane >> 3) & 1);
          const int32_t a_swz = SwizzleBf16Chunk<64>(a_k_row, a_m_chunk);
          const uint32_t saddr = static_cast<uint32_t>(
              __cvta_generic_to_shared(&sA[stage][a_k_row * 64 + a_swz * 8]));
          LdMatrixX4Trans(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], saddr);
        }
      }
      uint32_t b_frag[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_k_row = ks * 16 + (lane & 15);
        const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
        const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[stage][b_k_row][b_swz * 8]));
        LdMatrixX4Trans(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                        b_frag[wn2][3], saddr);
      }
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }
  };

  if constexpr (STAGES == 1) {
    load_stage(0, 0);
    CpAsyncCommitGroup();
    CpAsyncWaitGroup<0>();
    __syncthreads();
    compute_stage(0);
    __syncthreads();
  } else {
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
      if (st < k_steps) {
        load_stage(st, st);
      }
      CpAsyncCommitGroup();
    }
    int32_t cur_stage = 0;
    for (int32_t step = 0; step < k_steps; ++step) {
      CpAsyncWaitGroup<STAGES - 2>();
      __syncthreads();
      const int32_t next_step = step + (STAGES - 1);
      const int32_t next_stage = (STAGES == 2)
                                     ? (cur_stage ^ 1)
                                     : ((cur_stage == 0) ? 2 : (cur_stage - 1));
      if (next_step < k_steps) {
        load_stage(next_stage, next_step);
      }
      CpAsyncCommitGroup();
      compute_stage(cur_stage);
      cur_stage = (STAGES == 2) ? (cur_stage ^ 1)
                                : ((cur_stage == 2) ? 0 : (cur_stage + 1));
    }
    CpAsyncWaitGroup<0>();
    __syncthreads();
  }

  // Coalesced 128-byte (uint4 = 8 BF16s/thread, 16 threads/row) SMEM epilogue.
  // Eliminates 16B half-sector write amplification on 16x16/32x32 NCHW rows.
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
  if constexpr (!Accum) {
    constexpr int kRowsPerStage = (BM == 64) ? 32 : 16;
    constexpr int kOutChunks =
        kRowsPerStage * 16;  // 16 uint4s per 128-BF16 row
#pragma unroll
    for (int wm = 0; wm < kWM; ++wm) {
      const int32_t lrow0 = warp_m * 16 + group;
      const int32_t lrow1 = lrow0 + 8;
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
        *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow0][col]) =
            __float22bfloat162_rn(make_float2(acc[wm][wn][0], acc[wm][wn][1]));
        *reinterpret_cast<__nv_bfloat162 *>(&smem.sC_bf16[lrow1][col]) =
            __float22bfloat162_rn(make_float2(acc[wm][wn][2], acc[wm][wn][3]));
      }
      __syncthreads();
#pragma unroll
      for (int idx = tid; idx < kOutChunks; idx += kThreads) {
        const int32_t lrow = idx >> 4;
        const int32_t col = (idx & 15) << 3;
        const int32_t g_row =
            bm0 + ((BM == 64) ? ((lrow >> 4) * 32 + wm * 16 + (lrow & 15))
                              : (wm * 16 + lrow));
        if (g_row < M_dim) {
          *reinterpret_cast<uint4 *>(out_base +
                                     static_cast<int64_t>(g_row) * HW + col) =
              *reinterpret_cast<const uint4 *>(&smem.sC_bf16[lrow][col]);
        }
      }
      if (wm + 1 < kWM) {
        __syncthreads();
      }
    }
  } else {
    constexpr int kWarpMs = (BM == 64) ? 2 : 1;
#pragma unroll
    for (int wm_grp = 0; wm_grp < kWarpMs; ++wm_grp) {
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
        if (warp_m == wm_grp) {
          const int32_t lrow0 = group;
          const int32_t lrow1 = group + 8;
#pragma unroll
          for (int wn = 0; wn < 4; ++wn) {
            const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
            smem.sC_f32[lrow0][col + 0] = acc[wm][wn][0];
            smem.sC_f32[lrow0][col + 1] = acc[wm][wn][1];
            smem.sC_f32[lrow1][col + 0] = acc[wm][wn][2];
            smem.sC_f32[lrow1][col + 1] = acc[wm][wn][3];
          }
        }
        __syncthreads();
#pragma unroll
        for (int idx = tid; idx < 256; idx += kThreads) {
          const int32_t lrow = idx >> 4;
          const int32_t col = (idx & 15) << 3;
          const int32_t g_row = bm0 + wm_grp * kWarpTileM + wm * 16 + lrow;
          if (g_row < M_dim) {
            uint4 *dst = reinterpret_cast<uint4 *>(
                out_base + static_cast<int64_t>(g_row) * HW + col);
            const uint4 prev_raw = *dst;
            const __nv_bfloat162 *pp =
                reinterpret_cast<const __nv_bfloat162 *>(&prev_raw);
            __nv_bfloat162 out_p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 pf = __bfloat1622float2(pp[k]);
              out_p[k] = __float22bfloat162_rn(
                  make_float2(pf.x + smem.sC_f32[lrow][col + k * 2],
                              pf.y + smem.sC_f32[lrow][col + k * 2 + 1]));
            }
            *dst = *reinterpret_cast<const uint4 *>(out_p);
          }
        }
        __syncthreads();
      }
    }
  }
#else
  (void)w_ptr;
  (void)in_ptr;
  (void)out_ptr;
  (void)M_dim;
  (void)K_dim;
  (void)HW;
  (void)tiles_per_img;
  (void)tiles_shift;
#endif
}

// V20-6A: Persistent-B Single-Image Expand BF16 TensorCore 1x1 Conv2d kernel
// for K <= 32, M > 32, HW >= 128 (MV2's expand & project-dX layers).
template <bool TransW, bool Accum>
__global__
__launch_bounds__(256) void Direct1x1PointwiseSingleImgExpandBf16Kernel(
    const __nv_bfloat16 *__restrict__ w_ptr,
    const __nv_bfloat16 *__restrict__ in_ptr,
    __nv_bfloat16 *__restrict__ out_ptr, int32_t M_dim, int32_t K_dim,
    int32_t HW, int32_t tiles_per_img, int32_t tiles_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ alignas(128) __nv_bfloat16 sB[32][128];
  __shared__ alignas(128) __nv_bfloat16 sA[2][TransW ? (32 * 64) : (64 * 32)];
  union OutStorage {
    alignas(128) __nv_bfloat16 bf16[32][136];
    alignas(128) float f32[16][132];
  };
  __shared__ OutStorage sC;

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  int32_t n_img, tile_in_img;
  if (tiles_shift >= 0) {
    n_img = bx >> tiles_shift;
    tile_in_img = bx & ((1 << tiles_shift) - 1);
  } else {
    n_img = bx / tiles_per_img;
    tile_in_img = bx - n_img * tiles_per_img;
  }
  const int32_t hw_base = tile_in_img << 7;
  const __nv_bfloat16 *in_base =
      in_ptr + static_cast<int64_t>(n_img) * static_cast<int64_t>(K_dim) * HW +
      hw_base;
  __nv_bfloat16 *out_base =
      out_ptr + static_cast<int64_t>(n_img) * static_cast<int64_t>(M_dim) * HW +
      hw_base;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 2;
  const int32_t warp_n = warp_id & 3;
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;

  auto load_a = [&](int32_t stage, int32_t bm0) {
    if constexpr (!TransW) {
      const int32_t row = tid >> 2;
      const int32_t chunk = tid & 3;
      const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
      const int32_t m_idx = bm0 + row;
      const int32_t k_idx = chunk * 8;
      const bool valid = (m_idx < M_dim) && (k_idx < K_dim);
      const void *gptr =
          valid ? static_cast<const void *>(
                      w_ptr + static_cast<int64_t>(m_idx) * K_dim + k_idx)
                : static_cast<const void *>(w_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row * 32 + swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    } else {
      const int32_t row = tid >> 3;
      const int32_t chunk = tid & 7;
      const int32_t swz = SwizzleBf16Chunk<64>(row, chunk);
      const int32_t k_idx = row;
      const int32_t m_idx = bm0 + chunk * 8;
      const bool valid = (k_idx < K_dim) && (m_idx < M_dim);
      const void *gptr =
          valid ? static_cast<const void *>(
                      w_ptr + static_cast<int64_t>(k_idx) * M_dim + m_idx)
                : static_cast<const void *>(w_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row * 64 + swz * 8]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
  };

  // Load B[32, 128] ONCE + first A[64, 32] tile
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int32_t idx = tid + i * 256;
    const int32_t k_row = idx >> 4;
    const int32_t n_chunk = idx & 15;
    const int32_t swz = n_chunk ^ (k_row & 7);
    const bool valid = (k_row < K_dim);
    const void *gptr =
        valid ? static_cast<const void *>(
                    in_base + static_cast<int64_t>(k_row) * HW + n_chunk * 8)
              : static_cast<const void *>(in_ptr);
    const uint32_t saddr =
        static_cast<uint32_t>(__cvta_generic_to_shared(&sB[k_row][swz * 8]));
    CpAsync16ZeroFill(saddr, gptr, valid);
  }
  load_a(0, 0);
  CpAsyncCommitGroup();
  CpAsyncWaitGroup<0>();
  __syncthreads();

  // Preload B fragments into registers ONCE across all M-tiles! (16 regs)
  uint32_t b_frag[2][2][4];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
    for (int wn2 = 0; wn2 < 2; ++wn2) {
      const int32_t b_k_row = ks * 16 + (lane & 15);
      const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
      const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[b_k_row][b_swz * 8]));
      LdMatrixX4Trans(b_frag[ks][wn2][0], b_frag[ks][wn2][1],
                      b_frag[ks][wn2][2], b_frag[ks][wn2][3], saddr);
    }
  }

  int32_t cur_stage = 0;
  for (int32_t bm0 = 0; bm0 < M_dim; bm0 += 64) {
    if (bm0 + 64 < M_dim) {
      load_a(cur_stage ^ 1, bm0 + 64);
      CpAsyncCommitGroup();
    }

    float acc[2][4][4];
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        acc[wm][wn][0] = 0.0f;
        acc[wm][wn][1] = 0.0f;
        acc[wm][wn][2] = 0.0f;
        acc[wm][wn][3] = 0.0f;
      }
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        if constexpr (!TransW) {
          const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
          const int32_t a_chunk = ks * 2 + (lane >> 4);
          const int32_t a_swz = SwizzleBf16Chunk<32>(a_row, a_chunk);
          const uint32_t saddr = static_cast<uint32_t>(
              __cvta_generic_to_shared(&sA[cur_stage][a_row * 32 + a_swz * 8]));
          LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                     saddr);
        } else {
          const int32_t a_k_row = ks * 16 + (((lane >> 4) << 3) | (lane & 7));
          const int32_t a_m_chunk =
              ((warp_m * 32 + wm * 16) >> 3) + ((lane >> 3) & 1);
          const int32_t a_swz = SwizzleBf16Chunk<64>(a_k_row, a_m_chunk);
          const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(
              &sA[cur_stage][a_k_row * 64 + a_swz * 8]));
          LdMatrixX4Trans(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], saddr);
        }
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[ks][wn2][0],
                          b_frag[ks][wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[ks][wn2][2],
                          b_frag[ks][wn2][3]);
        }
      }
    }

    if constexpr (!Accum) {
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        const int32_t lrow0 = warp_m * 16 + group;
        const int32_t lrow1 = lrow0 + 8;
#pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
          const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
          *reinterpret_cast<__nv_bfloat162 *>(&sC.bf16[lrow0][col]) =
              __float22bfloat162_rn(
                  make_float2(acc[wm][wn][0], acc[wm][wn][1]));
          *reinterpret_cast<__nv_bfloat162 *>(&sC.bf16[lrow1][col]) =
              __float22bfloat162_rn(
                  make_float2(acc[wm][wn][2], acc[wm][wn][3]));
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int32_t idx = tid + i * 256;
          const int32_t lrow = idx >> 4;
          const int32_t col = (idx & 15) << 3;
          const int32_t g_row = bm0 + (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
          if (g_row < M_dim) {
            *reinterpret_cast<uint4 *>(out_base +
                                       static_cast<int64_t>(g_row) * HW + col) =
                *reinterpret_cast<const uint4 *>(&sC.bf16[lrow][col]);
          }
        }
        if (wm == 0) {
          __syncthreads();
        }
      }
    } else {
#pragma unroll
      for (int wm_grp = 0; wm_grp < 2; ++wm_grp) {
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
          if (warp_m == wm_grp) {
            const int32_t lrow0 = group;
            const int32_t lrow1 = group + 8;
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
              const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
              sC.f32[lrow0][col + 0] = acc[wm][wn][0];
              sC.f32[lrow0][col + 1] = acc[wm][wn][1];
              sC.f32[lrow1][col + 0] = acc[wm][wn][2];
              sC.f32[lrow1][col + 1] = acc[wm][wn][3];
            }
          }
          __syncthreads();
          const int32_t lrow = tid >> 4;
          const int32_t col = (tid & 15) << 3;
          const int32_t g_row = bm0 + wm_grp * 32 + wm * 16 + lrow;
          if (g_row < M_dim) {
            uint4 *dst = reinterpret_cast<uint4 *>(
                out_base + static_cast<int64_t>(g_row) * HW + col);
            const uint4 prev_raw = *dst;
            const __nv_bfloat162 *pp =
                reinterpret_cast<const __nv_bfloat162 *>(&prev_raw);
            __nv_bfloat162 out_p[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 pf = __bfloat1622float2(pp[k]);
              out_p[k] = __float22bfloat162_rn(
                  make_float2(pf.x + sC.f32[lrow][col + k * 2],
                              pf.y + sC.f32[lrow][col + k * 2 + 1]));
            }
            *dst = *reinterpret_cast<const uint4 *>(out_p);
          }
          if (!(wm_grp == 1 && wm == 1)) {
            __syncthreads();
          }
        }
      }
    }

    if (bm0 + 64 < M_dim) {
      CpAsyncWaitGroup<0>();
      __syncthreads();
      cur_stage ^= 1;
    }
  }
#else
  (void)w_ptr;
  (void)in_ptr;
  (void)out_ptr;
  (void)M_dim;
  (void)K_dim;
  (void)HW;
  (void)tiles_per_img;
  (void)tiles_shift;
#endif
}

template <bool TransW, bool Accum>
inline bool LaunchDirect1x1PointwiseSingleImgFwdDxBf16(
    const Device &device, const __nv_bfloat16 *w_ptr,
    const __nv_bfloat16 *in_ptr, __nv_bfloat16 *out_ptr, int64_t N,
    int64_t M_dim, int64_t K_dim, int64_t HW, cudaStream_t stream) {
  const int smode = GetDirect1x1SingleImgTcMode();
  if (smode <= 0 || N < 1 || HW < 128 || (HW % 128) != 0 || (M_dim % 8) != 0 ||
      (K_dim % 8) != 0 || !Is16ByteAligned(w_ptr) || !Is16ByteAligned(in_ptr) ||
      !Is16ByteAligned(out_ptr) || !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const bool hw_ok = (smode == 1 || smode == 4) ? (HW == 256 || HW == 1024)
                     : (smode == 2)             ? (HW == 1024)
                     : (smode == 3)             ? (HW == 256)
                                                : false;
  if (!hw_ok) {
    return false;
  }
  const int32_t tiles_per_img = static_cast<int32_t>(HW / 128);
  const int32_t tiles_shift = ExactLog2OrNeg1(tiles_per_img);
  const unsigned int gx = static_cast<unsigned int>(N * tiles_per_img);
  const bool k_single = (K_dim <= 32);

  auto launch = [&]<int BM, int STAGES>() {
    constexpr unsigned int kThreads = (BM == 64) ? 256 : 128;
    const dim3 grid(gx, static_cast<unsigned int>(CEIL_DIV(M_dim, BM)));
    Direct1x1PointwiseSingleImgFwdDxBf16Kernel<BM, STAGES, TransW, Accum>
        <<<grid, kThreads, 0, stream>>>(
            w_ptr, in_ptr, out_ptr, static_cast<int32_t>(M_dim),
            static_cast<int32_t>(K_dim), static_cast<int32_t>(HW),
            tiles_per_img, tiles_shift);
  };

  if (M_dim <= 32) {
    if (k_single) {
      launch.template operator()<32, 1>();
    } else {
      launch.template operator()<32, 3>();
    }
  } else {
    if (k_single && UseDirect1x1SingleImgExpand() && gx >= 170) {
      Direct1x1PointwiseSingleImgExpandBf16Kernel<TransW, Accum>
          <<<gx, 256, 0, stream>>>(
              w_ptr, in_ptr, out_ptr, static_cast<int32_t>(M_dim),
              static_cast<int32_t>(K_dim), static_cast<int32_t>(HW),
              tiles_per_img, tiles_shift);
    } else if (k_single) {
      launch.template operator()<64, 1>();
    } else {
      launch.template operator()<64, 3>();
    }
  }
  return true;
}

template <bool TransW, bool Accum>
inline bool LaunchDirect1x1PointwiseMultiImgFwdDxBf16(
    const Device &device, const __nv_bfloat16 *w_ptr,
    const __nv_bfloat16 *in_ptr, __nv_bfloat16 *out_ptr, int64_t N,
    int64_t M_dim, int64_t K_dim, int64_t HW, cudaStream_t stream) {
  if (LaunchDirect1x1PointwiseSingleImgFwdDxBf16<TransW, Accum>(
          device, w_ptr, in_ptr, out_ptr, N, M_dim, K_dim, HW, stream)) {
    return true;
  }
  const int mode = GetDirect1x1FwdDxTcMode();
  if (mode <= 0 || N < 2 || (M_dim % 8) != 0 || (K_dim % 8) != 0 ||
      !Is16ByteAligned(w_ptr) || !Is16ByteAligned(in_ptr) ||
      !Is16ByteAligned(out_ptr) || !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const int32_t hw_shift = ExactLog2OrNeg1(HW);
  if (hw_shift < 4) {
    return false;
  }
  const bool hw_ok = (mode == 1)   ? (HW == 64)
                     : (mode == 2) ? (HW == 64 || HW == 256)
                     : (mode == 3) ? (HW == 64 || HW == 256 || HW == 1024)
                     : (mode == 4) ? (HW == 64)
                     : (mode == 5) ? (HW == 16 || HW == 64)
                                   : false;
  if (!hw_ok) {
    return false;
  }
  const int64_t min_m = (mode == 4) ? 16 : 48;
  if (M_dim < min_m) {
    return false;
  }
  const int64_t total_spatial = N * HW;
  const int64_t ctas_128 = CEIL_DIV(total_spatial, 128) * CEIL_DIV(M_dim, 64);
  const int64_t ctas_64 = CEIL_DIV(total_spatial, 64) * CEIL_DIV(M_dim, 64);
  const int bn64_mode = GetDirect1x1FwdDxBn64Mode();
  const int bm32_mode = GetDirect1x1FwdDxBm32Mode();
  const int sm_count = GetCachedSmCount(device.index());
  // V23-2C: Cap BM=32 dispatch at ctas_64 < 128 (avoids 2-wave 256-CTA
  // quantization + 2x X reads on M=64, 8x8, bs=128 while preserving full BM=32
  // speedups on bs=32/64).
  const int64_t bm32_lim = std::min<int64_t>(sm_count, 128);
  const bool use_bm32 =
      (bm32_mode == 1 && ctas_64 < bm32_lim) ||
      (bm32_mode == 2 &&
       (ctas_64 < bm32_lim ||
        ((M_dim % 64) != 0 && ctas_64 < static_cast<int64_t>(sm_count) * 2))) ||
      (bm32_mode == 3 && ctas_64 < static_cast<int64_t>(sm_count) * 2);
  const bool use_bn64 =
      (bn64_mode == 3) || (bn64_mode == 1 && ctas_128 < sm_count) ||
      (bn64_mode == 2 && ctas_128 < static_cast<int64_t>(sm_count) * 2);
  if (use_bm32) {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(total_spatial, 64)),
                    static_cast<unsigned int>(CEIL_DIV(M_dim, 32)));
    Direct1x1PointwiseMultiImgFwdDxBf16Kernel<32, 64, TransW, Accum>
        <<<grid, 128, 0, stream>>>(
            w_ptr, in_ptr, out_ptr, static_cast<int32_t>(N),
            static_cast<int32_t>(M_dim), static_cast<int32_t>(K_dim),
            static_cast<int32_t>(HW), hw_shift);
  } else if (use_bn64) {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(total_spatial, 64)),
                    static_cast<unsigned int>(CEIL_DIV(M_dim, 64)));
    static const bool is_sm120 = KernelIsBlackwellSm120(
        Direct1x1PointwiseMultiImgFwdDxBf16Kernel<64, 64, TransW, Accum, 3,
                                                  true>);
    if (GetV24Sm120S4Mode() > 0 && is_sm120) {
      // V24-3B (locked): native Blackwell sm_120 4-stage NoFragDb (33,792B,
      // exact 3 CTAs/SM, REG:86->76).
      Direct1x1PointwiseMultiImgFwdDxBf16Kernel<64, 64, TransW, Accum, 4, false>
          <<<grid, 128, 0, stream>>>(
              w_ptr, in_ptr, out_ptr, static_cast<int32_t>(N),
              static_cast<int32_t>(M_dim), static_cast<int32_t>(K_dim),
              static_cast<int32_t>(HW), hw_shift);
    } else {
      // V24-3A (locked 4/4 win): fragment double-buffering on M64x64.
      Direct1x1PointwiseMultiImgFwdDxBf16Kernel<64, 64, TransW, Accum, 3, true>
          <<<grid, 128, 0, stream>>>(
              w_ptr, in_ptr, out_ptr, static_cast<int32_t>(N),
              static_cast<int32_t>(M_dim), static_cast<int32_t>(K_dim),
              static_cast<int32_t>(HW), hw_shift);
    }
  } else {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(total_spatial, 128)),
                    static_cast<unsigned int>(CEIL_DIV(M_dim, 64)));
    // V25-5 (locked bit-exact win): on N <= 128 when total CTAs fit in 1 wave
    // at 4 CTAs/SM (<= sm_count * 4, e.g. MV2 bs=128 8x8), 24KB STAGES=2 halves
    // wave count vs 36KB STAGES=3 (2 CTAs/SM); larger N/grids keep STAGES=3.
    if (GetV25Mult64x128S2Mode() > 0 && N <= 128 &&
        ctas_128 <= static_cast<int64_t>(sm_count) * 4) {
      Direct1x1PointwiseMultiImgFwdDxBf16Kernel<64, 128, TransW, Accum, 2,
                                                false>
          <<<grid, 256, 0, stream>>>(
              w_ptr, in_ptr, out_ptr, static_cast<int32_t>(N),
              static_cast<int32_t>(M_dim), static_cast<int32_t>(K_dim),
              static_cast<int32_t>(HW), hw_shift);
    } else {
      Direct1x1PointwiseMultiImgFwdDxBf16Kernel<64, 128, TransW, Accum, 3,
                                                false>
          <<<grid, 256, 0, stream>>>(
              w_ptr, in_ptr, out_ptr, static_cast<int32_t>(N),
              static_cast<int32_t>(M_dim), static_cast<int32_t>(K_dim),
              static_cast<int32_t>(HW), hw_shift);
    }
  }
  return true;
}

// V20-4A: Pure-CUDA PTX TensorCore Winograd Batched Fwd/dX BF16 GEMM kernel.
// Computes row-major C[b, M, N] = A[b, M, K] * B[b, K, N] with 128B-coalesced
// uint4 SMEM epilogue, cp.async.cg, XOR swizzle, ldmatrix.x4, mma.m16n8k16.
// Requires exact tile divisibility (M%64==0, N%128==0, K%BK==0) and 16B align.
template <int BK, int STAGES>
__device__ __forceinline__ void WinogradBatchedFwdDxBf16Body(
    const __nv_bfloat16 *__restrict__ a_ptr,
    const __nv_bfloat16 *__restrict__ b_ptr, __nv_bfloat16 *__restrict__ c_ptr,
    int32_t M, int32_t N, int32_t K, int64_t stride_a, int64_t stride_b,
    int64_t stride_c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((BK == 32 && (STAGES == 2 || STAGES == 3)) ||
                (BK == 64 && STAGES == 1) || (BK == 64 && STAGES == 2));
  constexpr int BM = 64;
  constexpr int BN = 128;
  constexpr int kAChunksPerRow = BK / 8;
  constexpr int kAChunkShift = (BK == 64) ? 3 : 2;
  constexpr int kALoads = (BM * kAChunksPerRow) / 256;
  constexpr int kBLoads = (BK * 16) / 256;
  constexpr int kKSub = BK / 16;

  constexpr size_t kSABytes = static_cast<size_t>(STAGES) * BM * BK * 2;
  constexpr size_t kTotalSmem =
      static_cast<size_t>(STAGES) * (BM * BK + BK * BN) * 2;
  __shared__ alignas(128)
      uint8_t static_smem[(kTotalSmem <= 48000) ? kTotalSmem : 128];
  extern __shared__ __align__(128) uint8_t dyn_smem[];
  uint8_t *smem_raw = (kTotalSmem <= 48000) ? static_smem : dyn_smem;
  auto *sA = reinterpret_cast<__nv_bfloat16(*)[BM][BK]>(smem_raw);
  auto *sB = reinterpret_cast<__nv_bfloat16(*)[BK][BN]>(smem_raw + kSABytes);
  auto *sC = reinterpret_cast<__nv_bfloat16(*)[BN + 8]>(smem_raw);

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t batch = static_cast<int32_t>(blockIdx.z);
  const __nv_bfloat16 *a_b = a_ptr + static_cast<int64_t>(batch) * stride_a;
  const __nv_bfloat16 *b_b = b_ptr + static_cast<int64_t>(batch) * stride_b;
  __nv_bfloat16 *c_b = c_ptr + static_cast<int64_t>(batch) * stride_c;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 2;
  const int32_t warp_n = warp_id & 3;
  const int32_t k_steps = K / BK;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t row = idx >> kAChunkShift;
      const int32_t chunk = idx & (kAChunksPerRow - 1);
      const int32_t swz = SwizzleBf16Chunk<BK>(row, chunk);
      const void *gptr = static_cast<const void *>(
          a_b + static_cast<int64_t>(bm0 + row) * K + bk0 + chunk * 8);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row][swz * 8]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
#pragma unroll
    for (int i = 0; i < kBLoads; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t k_row = idx >> 4;
      const int32_t n_chunk = idx & 15;
      const int32_t swz = n_chunk ^ (k_row & 7);
      const void *gptr = static_cast<const void *>(
          b_b + static_cast<int64_t>(bk0 + k_row) * N + bn0 + n_chunk * 8);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][k_row][swz * 8]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

  auto compute_stage = [&](int32_t stage) {
#pragma unroll
    for (int ks = 0; ks < kKSub; ++ks) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleBf16Chunk<BK>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][a_row][a_swz * 8]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
      }
      uint32_t b_frag[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_k_row = ks * 16 + (lane & 15);
        const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
        const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[stage][b_k_row][b_swz * 8]));
        LdMatrixX4Trans(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                        b_frag[wn2][3], saddr);
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }
  };

  if constexpr (STAGES == 1) {
    load_stage(0, 0);
    CpAsyncCommitGroup();
    CpAsyncWaitGroup<0>();
    __syncthreads();
    compute_stage(0);
    __syncthreads();
  } else {
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
      if (st < k_steps) {
        load_stage(st, st);
      }
      CpAsyncCommitGroup();
    }
    int32_t cur_stage = 0;
    for (int32_t step = 0; step < k_steps; ++step) {
      CpAsyncWaitGroup<STAGES - 2>();
      __syncthreads();
      const int32_t next_step = step + (STAGES - 1);
      const int32_t next_stage = (STAGES == 2)
                                     ? (cur_stage ^ 1)
                                     : ((cur_stage == 0) ? 2 : (cur_stage - 1));
      if (next_step < k_steps) {
        load_stage(next_stage, next_step);
      }
      CpAsyncCommitGroup();
      compute_stage(cur_stage);
      cur_stage = (STAGES == 2) ? (cur_stage ^ 1)
                                : ((cur_stage == 2) ? 0 : (cur_stage + 1));
    }
    CpAsyncWaitGroup<0>();
    __syncthreads();
  }

  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
      *reinterpret_cast<__nv_bfloat162 *>(&sC[lrow0][col]) =
          __float22bfloat162_rn(make_float2(acc[wm][wn][0], acc[wm][wn][1]));
      *reinterpret_cast<__nv_bfloat162 *>(&sC[lrow1][col]) =
          __float22bfloat162_rn(make_float2(acc[wm][wn][2], acc[wm][wn][3]));
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t lrow = idx >> 4;
      const int32_t col = (idx & 15) << 3;
      const int32_t g_row = bm0 + (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
      *reinterpret_cast<uint4 *>(c_b + static_cast<int64_t>(g_row) * N + bn0 +
                                 col) =
          *reinterpret_cast<const uint4 *>(&sC[lrow][col]);
    }
    if (wm == 0) {
      __syncthreads();
    }
  }
#else
  (void)a_ptr;
  (void)b_ptr;
  (void)c_ptr;
  (void)M;
  (void)N;
  (void)K;
  (void)stride_a;
  (void)stride_b;
  (void)stride_c;
#endif
}

template <int BK, int STAGES>
__global__ __launch_bounds__(256) void WinogradBatchedFwdDxBf16Kernel(
    const __nv_bfloat16 *__restrict__ a_ptr,
    const __nv_bfloat16 *__restrict__ b_ptr, __nv_bfloat16 *__restrict__ c_ptr,
    int32_t M, int32_t N, int32_t K, int64_t stride_a, int64_t stride_b,
    int64_t stride_c) {
  WinogradBatchedFwdDxBf16Body<BK, STAGES>(a_ptr, b_ptr, c_ptr, M, N, K,
                                           stride_a, stride_b, stride_c);
}

template <int BK, int STAGES>
__global__ __launch_bounds__(256, 3) void WinogradBatchedFwdDxLb3Bf16Kernel(
    const __nv_bfloat16 *__restrict__ a_ptr,
    const __nv_bfloat16 *__restrict__ b_ptr, __nv_bfloat16 *__restrict__ c_ptr,
    int32_t M, int32_t N, int32_t K, int64_t stride_a, int64_t stride_b,
    int64_t stride_c) {
  WinogradBatchedFwdDxBf16Body<BK, STAGES>(a_ptr, b_ptr, c_ptr, M, N, K,
                                           stride_a, stride_b, stride_c);
}

// V26-4B: 64x64 128-thread Winograd Batched Fwd/dX BF16 GEMM (doubles CTA count
// on layer4 bs=128 from 288 -> 576 CTAs = 1 full wave on 170 SMs, 0 tail!).
template <int STAGES>
__global__ __launch_bounds__(128) void WinogradBatchedFwdDx64x64Bf16Kernel(
    const __nv_bfloat16 *__restrict__ a_ptr,
    const __nv_bfloat16 *__restrict__ b_ptr, __nv_bfloat16 *__restrict__ c_ptr,
    int32_t M, int32_t N, int32_t K, int64_t stride_a, int64_t stride_b,
    int64_t stride_c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(STAGES == 3 || STAGES == 4);
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr size_t kSABytes = static_cast<size_t>(STAGES) * BM * BK * 2;
  constexpr size_t kTotalSmem =
      static_cast<size_t>(STAGES) * (BM * BK + BK * BN) * 2;
  __shared__ alignas(128) uint8_t smem_raw[kTotalSmem];
  auto *sA = reinterpret_cast<__nv_bfloat16(*)[BM][BK]>(smem_raw);
  auto *sB = reinterpret_cast<__nv_bfloat16(*)[BK][BN]>(smem_raw + kSABytes);
  auto *sC = reinterpret_cast<__nv_bfloat16(*)[BN + 8]>(smem_raw);

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t batch = static_cast<int32_t>(blockIdx.z);
  const __nv_bfloat16 *a_b = a_ptr + static_cast<int64_t>(batch) * stride_a;
  const __nv_bfloat16 *b_b = b_ptr + static_cast<int64_t>(batch) * stride_b;
  __nv_bfloat16 *c_b = c_ptr + static_cast<int64_t>(batch) * stride_c;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 1;
  const int32_t warp_n = warp_id & 1;
  const int32_t k_steps = K / BK;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t row = idx >> 2;
      const int32_t chunk = idx & 3;
      const int32_t swz = SwizzleBf16Chunk<32>(row, chunk);
      const void *gptr = static_cast<const void *>(
          a_b + static_cast<int64_t>(bm0 + row) * K + bk0 + chunk * 8);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row][swz * 8]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t k_row = idx >> 3;
      const int32_t n_chunk = idx & 7;
      const int32_t swz = n_chunk ^ (k_row & 7);
      const void *gptr = static_cast<const void *>(
          b_b + static_cast<int64_t>(bk0 + k_row) * N + bn0 + n_chunk * 8);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][k_row][swz * 8]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < k_steps) {
      load_stage(st, st);
    }
    CpAsyncCommitGroup();
  }
  int32_t cur_stage = 0;
  for (int32_t step = 0; step < k_steps; ++step) {
    CpAsyncWaitGroup<STAGES - 2>();
    __syncthreads();
    const int32_t next_step = step + (STAGES - 1);
    const int32_t next_stage = (STAGES == 4)
                                   ? ((cur_stage + 3) & 3)
                                   : ((cur_stage == 0) ? 2 : (cur_stage - 1));
    if (next_step < k_steps) {
      load_stage(next_stage, next_step);
    }
    CpAsyncCommitGroup();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleBf16Chunk<32>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_row][a_swz * 8]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
      }
      uint32_t b_frag[2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_k_row = ks * 16 + (lane & 15);
        const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
        const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_k_row][b_swz * 8]));
        LdMatrixX4Trans(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                        b_frag[wn2][3], saddr);
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }
    cur_stage = (STAGES == 4) ? ((cur_stage + 1) & 3)
                              : ((cur_stage == 2) ? 0 : (cur_stage + 1));
  }
  CpAsyncWaitGroup<0>();
  __syncthreads();

  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
      *reinterpret_cast<__nv_bfloat162 *>(&sC[lrow0][col]) =
          __float22bfloat162_rn(make_float2(acc[wm][wn][0], acc[wm][wn][1]));
      *reinterpret_cast<__nv_bfloat162 *>(&sC[lrow1][col]) =
          __float22bfloat162_rn(make_float2(acc[wm][wn][2], acc[wm][wn][3]));
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t lrow = idx >> 3;
      const int32_t col = (idx & 7) << 3;
      const int32_t g_row = bm0 + (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
      *reinterpret_cast<uint4 *>(c_b + static_cast<int64_t>(g_row) * N + bn0 +
                                 col) =
          *reinterpret_cast<const uint4 *>(&sC[lrow][col]);
    }
    if (wm == 0) {
      __syncthreads();
    }
  }
#else
  (void)a_ptr;
  (void)b_ptr;
  (void)c_ptr;
  (void)M;
  (void)N;
  (void)K;
  (void)stride_a;
  (void)stride_b;
  (void)stride_c;
#endif
}

// V20-4C + V22-3c: Register-Persistent-A Winograd Batched Fwd/dX kernel fo
// M==64, K==64. Loads U[b, 64, 64] (8KB) ONCE into SMEM, caches all 4 ks-slices
// in warp registers a_persist[4][2][4], aliases sC onto sA (40KB total SMEM,
// zero cudaFuncSetAttribute overhead), and double-buffers b_frag[2][2][4] while
// sweeping NLoop consecutive BN=128 tiles of V[b, 64, N].
template <int NLoop>
__global__ __launch_bounds__(256) void WinogradBatchedFwdDxK64PersistBf16Kernel(
    const __nv_bfloat16 *__restrict__ a_ptr,
    const __nv_bfloat16 *__restrict__ b_ptr, __nv_bfloat16 *__restrict__ c_ptr,
    int32_t N, int64_t stride_a, int64_t stride_b, int64_t stride_c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(128) uint8_t dyn_smem[];
  auto *sA = reinterpret_cast<__nv_bfloat16(*)[64]>(dyn_smem);
  auto *sB = reinterpret_cast<__nv_bfloat16(*)[64][128]>(dyn_smem + 8192);
  auto *sC = reinterpret_cast<__nv_bfloat16(*)[128]>(dyn_smem);

  const int32_t bn_base = static_cast<int32_t>(blockIdx.x) * (128 * NLoop);
  const int32_t batch = static_cast<int32_t>(blockIdx.z);
  const __nv_bfloat16 *a_b = a_ptr + static_cast<int64_t>(batch) * stride_a;
  const __nv_bfloat16 *b_b = b_ptr + static_cast<int64_t>(batch) * stride_b;
  __nv_bfloat16 *c_b = c_ptr + static_cast<int64_t>(batch) * stride_c;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 2;
  const int32_t warp_n = warp_id & 3;
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;

  auto load_b = [&](int32_t stage, int32_t bn0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t k_row = idx >> 4;
      const int32_t n_chunk = idx & 15;
      const int32_t swz = n_chunk ^ (k_row & 7);
      const void *gptr = static_cast<const void *>(
          b_b + static_cast<int64_t>(k_row) * N + bn0 + n_chunk * 8);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][k_row][swz * 8]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
  };

  // Load A[64, 64] ONCE + B tile 0
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int32_t idx = tid + i * 256;
    const int32_t row = idx >> 3;
    const int32_t chunk = idx & 7;
    const int32_t swz = SwizzleBf16Chunk<64>(row, chunk);
    const void *gptr = static_cast<const void *>(
        a_b + static_cast<int64_t>(row) * 64 + chunk * 8);
    const uint32_t saddr =
        static_cast<uint32_t>(__cvta_generic_to_shared(&sA[row][swz * 8]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(saddr), "l"(gptr));
  }
  load_b(0, bn_base);
  CpAsyncCommitGroup();
  CpAsyncWaitGroup<0>();
  __syncthreads();

  uint32_t a_persist[4][2][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
      const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
      const int32_t a_chunk = ks * 2 + (lane >> 4);
      const int32_t a_swz = SwizzleBf16Chunk<64>(a_row, a_chunk);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[a_row][a_swz * 8]));
      LdMatrixX4(a_persist[ks][wm][0], a_persist[ks][wm][1],
                 a_persist[ks][wm][2], a_persist[ks][wm][3], saddr);
    }
  }
  __syncthreads();

  int32_t cur_stage = 0;
#pragma unroll
  for (int nt = 0; nt < NLoop; ++nt) {
    if (nt > 0) {
      CpAsyncWaitGroup<0>();
      __syncthreads();
    }
    if (nt + 1 < NLoop) {
      load_b(cur_stage ^ 1, bn_base + (nt + 1) * 128);
      CpAsyncCommitGroup();
    }

    float acc[2][4][4];
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        acc[wm][wn][0] = 0.0f;
        acc[wm][wn][1] = 0.0f;
        acc[wm][wn][2] = 0.0f;
        acc[wm][wn][3] = 0.0f;
      }
    }

    uint32_t b_frag[2][2][4];
    auto load_b_frag = [&](int ks, int buf) {
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int32_t b_k_row = ks * 16 + (lane & 15);
        const int32_t b_n_chunk = ((warp_n * 32 + wn2 * 16) >> 3) + (lane >> 4);
        const int32_t b_swz = b_n_chunk ^ (b_k_row & 7);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_k_row][b_swz * 8]));
        LdMatrixX4Trans(b_frag[buf][wn2][0], b_frag[buf][wn2][1],
                        b_frag[buf][wn2][2], b_frag[buf][wn2][3], saddr);
      }
    };
    load_b_frag(0, 0);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < 4) {
        load_b_frag(ks + 1, cur ^ 1);
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_persist[ks][wm][0], a_persist[ks][wm][1],
                          a_persist[ks][wm][2], a_persist[ks][wm][3],
                          b_frag[cur][wn2][0], b_frag[cur][wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_persist[ks][wm][0], a_persist[ks][wm][1],
                          a_persist[ks][wm][2], a_persist[ks][wm][3],
                          b_frag[cur][wn2][2], b_frag[cur][wn2][3]);
        }
      }
    }

    const int32_t bn0 = bn_base + nt * 128;
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
      const int32_t lrow0 = warp_m * 16 + group;
      const int32_t lrow1 = lrow0 + 8;
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
        const int32_t c0 = ((col >> 3) ^ (lrow0 & 7)) << 3 | (col & 7);
        const int32_t c1 = ((col >> 3) ^ (lrow1 & 7)) << 3 | (col & 7);
        *reinterpret_cast<__nv_bfloat162 *>(&sC[lrow0][c0]) =
            __float22bfloat162_rn(make_float2(acc[wm][wn][0], acc[wm][wn][1]));
        *reinterpret_cast<__nv_bfloat162 *>(&sC[lrow1][c1]) =
            __float22bfloat162_rn(make_float2(acc[wm][wn][2], acc[wm][wn][3]));
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t idx = tid + i * 256;
        const int32_t lrow = idx >> 4;
        const int32_t chunk = idx & 15;
        const int32_t col = chunk << 3;
        const int32_t swz_col = (chunk ^ (lrow & 7)) << 3;
        const int32_t g_row = (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
        *reinterpret_cast<uint4 *>(c_b + static_cast<int64_t>(g_row) * N + bn0 +
                                   col) =
            *reinterpret_cast<const uint4 *>(&sC[lrow][swz_col]);
      }
      if (wm == 0) {
        __syncthreads();
      }
    }
    cur_stage ^= 1;
  }
#else
  (void)a_ptr;
  (void)b_ptr;
  (void)c_ptr;
  (void)N;
  (void)stride_a;
  (void)stride_b;
  (void)stride_c;
#endif
}

// V20-5B: Pure-CUDA PTX TF32 TensorCore Winograd Batched Fwd/dX GEMM kernel.
// Active ONLY under INFINITRAIN_ALLOW_TF32=1 (strict IEEE FP32 untouched).
// Computes row-major C[b, M, N] = A[b, M, K] * B[b, K, N] with 128B-coalesced
// float4 SMEM epilogue, cp.async.cg, cvt.rna.tf32.f32, mma.m16n8k8.tf32.
__global__ __launch_bounds__(256) void WinogradBatchedFwdDxTf32Kernel(
    const float *__restrict__ a_ptr, const float *__restrict__ b_ptr,
    float *__restrict__ c_ptr, int32_t M, int32_t N, int32_t K,
    int64_t stride_a, int64_t stride_b, int64_t stride_c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64;
  constexpr int BN = 128;
  constexpr int BK = 16;
  constexpr int STAGES = 3;
  constexpr int kBPadStr = BN + 8;  // 136 floats (16B aligned, 0-way conflict)

  union SharedStorage {
    struct {
      alignas(128) float sA[STAGES][BM][BK];
      alignas(128) float sB[STAGES][BK][kBPadStr];
    } ab;
    alignas(128) float sC[32][BN + 4];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB = smem.ab.sB;

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t batch = static_cast<int32_t>(blockIdx.z);
  const float *a_b = a_ptr + static_cast<int64_t>(batch) * stride_a;
  const float *b_b = b_ptr + static_cast<int64_t>(batch) * stride_b;
  float *c_b = c_ptr + static_cast<int64_t>(batch) * stride_c;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 2;
  const int32_t warp_n = warp_id & 3;
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
  const int32_t k_steps = K / BK;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
    {
      const int32_t row = tid >> 2;
      const int32_t chunk = tid & 3;
      const int32_t swz = SwizzleF32Chunk<16>(row, chunk);
      const void *gptr = static_cast<const void *>(
          a_b + static_cast<int64_t>(bm0 + row) * K + bk0 + chunk * 4);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row][swz * 4]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t k_row = idx >> 5;
      const int32_t n_chunk = idx & 31;
      const void *gptr = static_cast<const void *>(
          b_b + static_cast<int64_t>(bk0 + k_row) * N + bn0 + n_chunk * 4);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][k_row][n_chunk * 4]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < k_steps) {
      load_stage(st, st);
    }
    CpAsyncCommitGroup();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < k_steps; ++step) {
    CpAsyncWaitGroup<STAGES - 2>();
    __syncthreads();
    const int32_t next_step = step + (STAGES - 1);
    const int32_t next_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
    if (next_step < k_steps) {
      load_stage(next_stage, next_step);
    }
    CpAsyncCommitGroup();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleF32Chunk<16>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_row][a_swz * 4]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
        a_frag[wm][0] = FloatBitsToTf32(a_frag[wm][0]);
        a_frag[wm][1] = FloatBitsToTf32(a_frag[wm][1]);
        a_frag[wm][2] = FloatBitsToTf32(a_frag[wm][2]);
        a_frag[wm][3] = FloatBitsToTf32(a_frag[wm][3]);
      }
      uint32_t b_frag[4][2];
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        const int32_t n_col = warp_n * 32 + wn * 8 + group;
        const int32_t k0 = ks * 8 + tid_g;
        b_frag[wn][0] =
            FloatBitsToTf32(__float_as_uint(sB[cur_stage][k0][n_col]));
        b_frag[wn][1] =
            FloatBitsToTf32(__float_as_uint(sB[cur_stage][k0 + 4][n_col]));
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
          MmaM16N8K8Tf32(acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2],
                         acc[wm][wn][3], a_frag[wm][0], a_frag[wm][1],
                         a_frag[wm][2], a_frag[wm][3], b_frag[wn][0],
                         b_frag[wn][1]);
        }
      }
    }

    cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
  }

  CpAsyncWaitGroup<0>();
  __syncthreads();

#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
      smem.sC[lrow0][col + 0] = acc[wm][wn][0];
      smem.sC[lrow0][col + 1] = acc[wm][wn][1];
      smem.sC[lrow1][col + 0] = acc[wm][wn][2];
      smem.sC[lrow1][col + 1] = acc[wm][wn][3];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t lrow = idx >> 5;
      const int32_t col = (idx & 31) << 2;
      const int32_t g_row = bm0 + (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
      *reinterpret_cast<float4 *>(c_b + static_cast<int64_t>(g_row) * N + bn0 +
                                  col) =
          *reinterpret_cast<const float4 *>(&smem.sC[lrow][col]);
    }
    if (wm == 0) {
      __syncthreads();
    }
  }
#else
  (void)a_ptr;
  (void)b_ptr;
  (void)c_ptr;
  (void)M;
  (void)N;
  (void)K;
  (void)stride_a;
  (void)stride_b;
  (void)stride_c;
#endif
}

template <typename T>
inline bool LaunchWinogradBatchedFwdDxBf16(const Device &device, const T *u_ptr,
                                           const T *v_ptr, T *m_ptr, int64_t M,
                                           int64_t N, int64_t K, int64_t batch,
                                           int64_t stride_u, int64_t stride_v,
                                           int64_t stride_m,
                                           cudaStream_t stream) {
  if constexpr (std::is_same_v<T, float>) {
    const int mask = GetWinogradTf32FwdDxMask();
    if (!AllowConvTf32Env() || mask <= 0 || batch < 1 || (M % 64) != 0 ||
        (N % 128) != 0 || (K % 16) != 0 || !Is16ByteAligned(u_ptr) ||
        !Is16ByteAligned(v_ptr) || !Is16ByteAligned(m_ptr) ||
        (stride_u % 4) != 0 || (stride_v % 4) != 0 || (stride_m % 4) != 0 ||
        !DeviceSupportsAmpereMma(device.index())) {
      return false;
    }
    const int bit = (M == 64 && K == 64)     ? 1
                    : (M == 128 && K == 128) ? 2
                    : (M == 256 && K == 256) ? 4
                    : (M == 512 && K == 512) ? 8
                                             : 0;
    if (bit == 0 || (mask & bit) == 0) {
      return false;
    }
    const dim3 grid(static_cast<unsigned int>(N / 128),
                    static_cast<unsigned int>(M / 64),
                    static_cast<unsigned int>(batch));
    WinogradBatchedFwdDxTf32Kernel<<<grid, 256, 0, stream>>>(
        u_ptr, v_ptr, m_ptr, static_cast<int32_t>(M), static_cast<int32_t>(N),
        static_cast<int32_t>(K), stride_u, stride_v, stride_m);
    return true;
  } else if constexpr (!std::is_same_v<T, __nv_bfloat16>) {
    (void)device;
    (void)u_ptr;
    (void)v_ptr;
    (void)m_ptr;
    (void)M;
    (void)N;
    (void)K;
    (void)batch;
    (void)stride_u;
    (void)stride_v;
    (void)stride_m;
    (void)stream;
    return false;
  } else {
    const int mask = GetWinogradTcFwdDxMask();
    if (mask <= 0 || batch < 1 || (M % 64) != 0 || (N % 128) != 0 ||
        (K % 32) != 0 || !Is16ByteAligned(u_ptr) || !Is16ByteAligned(v_ptr) ||
        !Is16ByteAligned(m_ptr) || (stride_u % 8) != 0 || (stride_v % 8) != 0 ||
        (stride_m % 8) != 0 || !DeviceSupportsAmpereMma(device.index())) {
      return false;
    }
    const int bit = (M == 64 && K == 64)     ? 1
                    : (M == 128 && K == 128) ? 2
                    : (M == 256 && K == 256) ? 4
                    : (M == 512 && K == 512) ? 8
                                             : 0;
    if (bit == 0 || (mask & bit) == 0) {
      return false;
    }
    auto ensure_smem = [](auto fn, size_t bytes) {
      if (bytes > 48000) {
        static thread_local const void *last_fn = nullptr;
        if (last_fn != reinterpret_cast<const void *>(fn)) {
          cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(bytes));
          last_fn = reinterpret_cast<const void *>(fn);
        }
      }
    };
    if (M == 64 && K == 64 && (N % 512) == 0 && (mask & 32) != 0) {
      constexpr size_t kSmem = 8192 + 32768;
      const dim3 grid(static_cast<unsigned int>(N / 512), 1,
                      static_cast<unsigned int>(batch));
      WinogradBatchedFwdDxK64PersistBf16Kernel<4><<<grid, 256, kSmem, stream>>>(
          u_ptr, v_ptr, m_ptr, static_cast<int32_t>(N), stride_u, stride_v,
          stride_m);
      return true;
    }
    if (GetV26WinoFwdBn64Mode() > 0 && M == 512 && K == 512 && N >= 256 &&
        (N % 64) == 0) {
      // V26-4 (locked bit-exact 0.000e+00 win): 64x64 128-thread 3-stage
      // Winograd Fwd/dX on layer4 N>=256 (+230 sm_89 / +61 sm_120).
      const dim3 grid64(static_cast<unsigned int>(N / 64),
                        static_cast<unsigned int>(M / 64),
                        static_cast<unsigned int>(batch));
      WinogradBatchedFwdDx64x64Bf16Kernel<3><<<grid64, 128, 0, stream>>>(
          u_ptr, v_ptr, m_ptr, static_cast<int32_t>(M), static_cast<int32_t>(N),
          static_cast<int32_t>(K), stride_u, stride_v, stride_m);
      return true;
    }
    const dim3 grid(static_cast<unsigned int>(N / 128),
                    static_cast<unsigned int>(M / 64),
                    static_cast<unsigned int>(batch));
    const int v25_bk32 = GetV25WinoFwdBk32Mask();
    const bool use_v26_lb3 = GetV26WinoFwdLb3Mode() > 0;
    static const bool is_sm120 =
        KernelIsBlackwellSm120(WinogradBatchedFwdDxBf16Kernel<32, 2>);
    auto launch_bk32_s2 = [&]() {
      if (use_v26_lb3 && is_sm120) {
        // V26-7 (locked native sm_120 win): explicit 3-CTA/SM launch bounds.
        WinogradBatchedFwdDxLb3Bf16Kernel<32, 2><<<grid, 256, 0, stream>>>(
            u_ptr, v_ptr, m_ptr, static_cast<int32_t>(M),
            static_cast<int32_t>(N), static_cast<int32_t>(K), stride_u,
            stride_v, stride_m);
      } else {
        WinogradBatchedFwdDxBf16Kernel<32, 2><<<grid, 256, 0, stream>>>(
            u_ptr, v_ptr, m_ptr, static_cast<int32_t>(M),
            static_cast<int32_t>(N), static_cast<int32_t>(K), stride_u,
            stride_v, stride_m);
      }
    };
    if (K == 64 && (mask & 16) != 0) {
      WinogradBatchedFwdDxBf16Kernel<64, 1><<<grid, 256, 0, stream>>>(
          u_ptr, v_ptr, m_ptr, static_cast<int32_t>(M), static_cast<int32_t>(N),
          static_cast<int32_t>(K), stride_u, stride_v, stride_m);
    } else if (K == 256 && M == 256) {
      // V24-1B (locked 8/8 win): 24KB 3-CTA/SM BK=32 STAGES=2 on layer3.
      launch_bk32_s2();
    } else if ((K == 128 && M == 128 && (v25_bk32 & 1) != 0) ||
               (K == 512 && M == 512 &&
                ((v25_bk32 & 2) != 0 || ((v25_bk32 & 4) != 0 && is_sm120)))) {
      // V25-1 (locked 4/4 bit-exact win): 24KB 3-CTA/SM BK=32 STAGES=2 on
      // layer2 (all archs) + layer4 (native Blackwell sm_120).
      launch_bk32_s2();
    } else if (K >= 128 && (K % 64) == 0 && (mask & 64) != 0) {
      constexpr size_t kSmem = 2 * (64 * 64 + 64 * 128) * 2;
      ensure_smem(WinogradBatchedFwdDxBf16Kernel<64, 2>, kSmem);
      WinogradBatchedFwdDxBf16Kernel<64, 2><<<grid, 256, kSmem, stream>>>(
          u_ptr, v_ptr, m_ptr, static_cast<int32_t>(M), static_cast<int32_t>(N),
          static_cast<int32_t>(K), stride_u, stride_v, stride_m);
    } else {
      WinogradBatchedFwdDxBf16Kernel<32, 3><<<grid, 256, 0, stream>>>(
          u_ptr, v_ptr, m_ptr, static_cast<int32_t>(M), static_cast<int32_t>(N),
          static_cast<int32_t>(K), stride_u, stride_v, stride_m);
    }
    return true;
  }
}

// V20-4B: Pure-CUDA PTX TensorCore Winograd Batched dW BF16->FP32 GEMM kernel.
// Computes row-major FP32 C[b, M, N] = (BetaOne?C:0) + A[b, M, K] * B^T[b, K,
// N] where A=d_ptr [batch, C_out, P_sub], B=v_ptr [batch, C_in, P_sub],
// C=m_dw_ptr [batch, C_out, C_in].
template <int BM, int BN, int BK, int STAGES, bool BetaOne>
__global__
__launch_bounds__((BN == 128) ? 256 : 128) void WinogradBatchedDwBf16Kernel(
    const __nv_bfloat16 *__restrict__ a_ptr,
    const __nv_bfloat16 *__restrict__ b_ptr, float *__restrict__ c_ptr,
    int32_t M, int32_t N, int32_t K, int64_t stride_a, int64_t stride_b,
    int64_t stride_c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((BM == 32 || BM == 64 || BM == 128) &&
                (BN == 32 || BN == 64 || BN == 128));
  static_assert(BK == 32 || BK == 64);
  static_assert(STAGES == 2 || STAGES == 3 || STAGES == 4);
  constexpr int kThreads = (BN == 128) ? 256 : 128;
  constexpr int kWarpNShift = (BM == 128) ? 1 : ((BN == 128) ? 2 : 1);
  constexpr int kWarpMDiv = (BM == 128) ? 4 : 2;
  constexpr int kChunksPerRow = BK / 8;
  constexpr int kChunkShift = (BK == 64) ? 3 : 2;
  constexpr int kALoads = (BM * kChunksPerRow) / kThreads;
  constexpr int kBLoads = (BN * kChunksPerRow) / kThreads;
  constexpr int kWM = (BM / kWarpMDiv) / 16;
  constexpr int kWN2 = (BN / (1 << kWarpNShift)) / 16;
  constexpr int kKSub = BK / 16;

  constexpr size_t kSABytes = static_cast<size_t>(STAGES) * BM * BK * 2;
  constexpr size_t kTotalSmem =
      static_cast<size_t>(STAGES) * (BM + BN) * BK * 2;
  __shared__ alignas(128)
      uint8_t static_smem[(kTotalSmem <= 48000) ? kTotalSmem : 128];
  extern __shared__ __align__(128) uint8_t dyn_smem[];
  uint8_t *smem_raw = (kTotalSmem <= 48000) ? static_smem : dyn_smem;
  auto *sA = reinterpret_cast<__nv_bfloat16(*)[BM][BK]>(smem_raw);
  auto *sB = reinterpret_cast<__nv_bfloat16(*)[BN][BK]>(smem_raw + kSABytes);

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t batch = static_cast<int32_t>(blockIdx.z);
  const __nv_bfloat16 *a_b = a_ptr + static_cast<int64_t>(batch) * stride_a;
  const __nv_bfloat16 *b_b = b_ptr + static_cast<int64_t>(batch) * stride_b;
  float *c_b = c_ptr + static_cast<int64_t>(batch) * stride_c;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> kWarpNShift;
  const int32_t warp_n = warp_id & ((1 << kWarpNShift) - 1);
  const int32_t k_steps = K / BK;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t row = idx >> kChunkShift;
      const int32_t chunk = idx & (kChunksPerRow - 1);
      const int32_t swz = SwizzleBf16Chunk<BK>(row, chunk);
      const void *gptr = static_cast<const void *>(
          a_b + static_cast<int64_t>(bm0 + row) * K + bk0 + chunk * 8);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row][swz * 8]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
#pragma unroll
    for (int i = 0; i < kBLoads; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t row = idx >> kChunkShift;
      const int32_t chunk = idx & (kChunksPerRow - 1);
      const int32_t swz = SwizzleBf16Chunk<BK>(row, chunk);
      const void *gptr = static_cast<const void *>(
          b_b + static_cast<int64_t>(bn0 + row) * K + bk0 + chunk * 8);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][row][swz * 8]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
  };

  float acc[kWM][kWN2 * 2][4];
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
    for (int wn = 0; wn < kWN2 * 2; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < k_steps) {
      load_stage(st, st);
    }
    CpAsyncCommitGroup();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < k_steps; ++step) {
    CpAsyncWaitGroup<STAGES - 2>();
    __syncthreads();
    const int32_t next_step = step + (STAGES - 1);
    const int32_t next_stage =
        (STAGES == 2)
            ? (cur_stage ^ 1)
            : ((STAGES == 4) ? ((cur_stage + 3) & 3)
                             : ((cur_stage == 0) ? 2 : (cur_stage - 1)));
    if (next_step < k_steps) {
      load_stage(next_stage, next_step);
    }
    CpAsyncCommitGroup();

#pragma unroll
    for (int ks = 0; ks < kKSub; ++ks) {
      uint32_t a_frag[kWM][4];
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
        const int32_t a_row = warp_m * (BM / kWarpMDiv) + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleBf16Chunk<BK>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_row][a_swz * 8]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
      }
      uint32_t b_frag[kWN2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < kWN2; ++wn2) {
        const int32_t b_row = warp_n * (BN >> kWarpNShift) + wn2 * 16 +
                              (((lane >> 4) << 3) | (lane & 7));
        const int32_t b_chunk = ks * 2 + ((lane >> 3) & 1);
        const int32_t b_swz = SwizzleBf16Chunk<BK>(b_row, b_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_row][b_swz * 8]));
        LdMatrixX4(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                   b_frag[wn2][3], saddr);
      }
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < kWN2; ++wn2) {
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                          acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K16Bf16(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                          acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                          a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                          a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }

    cur_stage =
        (STAGES == 2)
            ? (cur_stage ^ 1)
            : ((STAGES == 4) ? ((cur_stage + 1) & 3)
                             : ((cur_stage == 2) ? 0 : (cur_stage + 1)));
  }

  CpAsyncWaitGroup<0>();

  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
    const int32_t row0 = bm0 + warp_m * (BM / kWarpMDiv) + wm * 16 + group;
    const int32_t row1 = row0 + 8;
#pragma unroll
    for (int wn = 0; wn < kWN2 * 2; ++wn) {
      const int32_t col =
          bn0 + warp_n * (BN >> kWarpNShift) + wn * 8 + tid_g * 2;
      float2 *dst0 = reinterpret_cast<float2 *>(
          c_b + static_cast<int64_t>(row0) * N + col);
      float2 *dst1 = reinterpret_cast<float2 *>(
          c_b + static_cast<int64_t>(row1) * N + col);
      if constexpr (BetaOne) {
        const float2 p0 = *dst0;
        const float2 p1 = *dst1;
        *dst0 = make_float2(p0.x + acc[wm][wn][0], p0.y + acc[wm][wn][1]);
        *dst1 = make_float2(p1.x + acc[wm][wn][2], p1.y + acc[wm][wn][3]);
      } else {
        *dst0 = make_float2(acc[wm][wn][0], acc[wm][wn][1]);
        *dst1 = make_float2(acc[wm][wn][2], acc[wm][wn][3]);
      }
    }
  }
#else
  (void)a_ptr;
  (void)b_ptr;
  (void)c_ptr;
  (void)M;
  (void)N;
  (void)K;
  (void)stride_a;
  (void)stride_b;
  (void)stride_c;
#endif
}

// V20-5B: Pure-CUDA PTX TF32 TensorCore Winograd Batched dW GEMM kernel.
// Active ONLY under INFINITRAIN_ALLOW_TF32=1 (strict IEEE FP32 untouched).
template <int BM, int BN, int BK, int STAGES, bool BetaOne>
__global__ __launch_bounds__(128) void WinogradBatchedDwTf32Kernel(
    const float *__restrict__ a_ptr, const float *__restrict__ b_ptr,
    float *__restrict__ c_ptr, int32_t M, int32_t N, int32_t K,
    int64_t stride_a, int64_t stride_b, int64_t stride_c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((BM == 32 || BM == 64) && BN == 64);
  static_assert(BK == 16 || BK == 32);
  static_assert(STAGES == 3);
  constexpr int kChunksPerRow = BK / 4;
  constexpr int kChunkShift = (BK == 32) ? 3 : 2;
  constexpr int kALoads = (BM * kChunksPerRow) / 128;
  constexpr int kBLoads = (BN * kChunksPerRow) / 128;
  constexpr int kWM = (BM / 2) / 16;
  constexpr int kWN2 = (BN / 2) / 16;
  constexpr int kKSub = BK / 8;

  __shared__ alignas(128) float sA[STAGES][BM][BK];
  __shared__ alignas(128) float sB[STAGES][BN][BK];

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t batch = static_cast<int32_t>(blockIdx.z);
  const float *a_b = a_ptr + static_cast<int64_t>(batch) * stride_a;
  const float *b_b = b_ptr + static_cast<int64_t>(batch) * stride_b;
  float *c_b = c_ptr + static_cast<int64_t>(batch) * stride_c;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> 1;
  const int32_t warp_n = warp_id & 1;
  const int32_t k_steps = K / BK;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t row = idx >> kChunkShift;
      const int32_t chunk = idx & (kChunksPerRow - 1);
      const int32_t swz = SwizzleF32Chunk<BK>(row, chunk);
      const void *gptr = static_cast<const void *>(
          a_b + static_cast<int64_t>(bm0 + row) * K + bk0 + chunk * 4);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sA[stage][row][swz * 4]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
#pragma unroll
    for (int i = 0; i < kBLoads; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t row = idx >> kChunkShift;
      const int32_t chunk = idx & (kChunksPerRow - 1);
      const int32_t swz = SwizzleF32Chunk<BK>(row, chunk);
      const void *gptr = static_cast<const void *>(
          b_b + static_cast<int64_t>(bn0 + row) * K + bk0 + chunk * 4);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][row][swz * 4]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(saddr), "l"(gptr));
    }
  };

  float acc[kWM][kWN2 * 2][4];
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
    for (int wn = 0; wn < kWN2 * 2; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < k_steps) {
      load_stage(st, st);
    }
    CpAsyncCommitGroup();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < k_steps; ++step) {
    CpAsyncWaitGroup<STAGES - 2>();
    __syncthreads();
    const int32_t next_step = step + (STAGES - 1);
    const int32_t next_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
    if (next_step < k_steps) {
      load_stage(next_stage, next_step);
    }
    CpAsyncCommitGroup();

#pragma unroll
    for (int ks = 0; ks < kKSub; ++ks) {
      uint32_t a_frag[kWM][4];
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
        const int32_t a_row = warp_m * (BM / 2) + wm * 16 + (lane & 15);
        const int32_t a_chunk = ks * 2 + (lane >> 4);
        const int32_t a_swz = SwizzleF32Chunk<BK>(a_row, a_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[cur_stage][a_row][a_swz * 4]));
        LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                   saddr);
        a_frag[wm][0] = FloatBitsToTf32(a_frag[wm][0]);
        a_frag[wm][1] = FloatBitsToTf32(a_frag[wm][1]);
        a_frag[wm][2] = FloatBitsToTf32(a_frag[wm][2]);
        a_frag[wm][3] = FloatBitsToTf32(a_frag[wm][3]);
      }
      uint32_t b_frag[kWN2][4];
#pragma unroll
      for (int wn2 = 0; wn2 < kWN2; ++wn2) {
        const int32_t b_row =
            warp_n * (BN / 2) + wn2 * 16 + (((lane >> 4) << 3) | (lane & 7));
        const int32_t b_chunk = ks * 2 + ((lane >> 3) & 1);
        const int32_t b_swz = SwizzleF32Chunk<BK>(b_row, b_chunk);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sB[cur_stage][b_row][b_swz * 4]));
        LdMatrixX4(b_frag[wn2][0], b_frag[wn2][1], b_frag[wn2][2],
                   b_frag[wn2][3], saddr);
        b_frag[wn2][0] = FloatBitsToTf32(b_frag[wn2][0]);
        b_frag[wn2][1] = FloatBitsToTf32(b_frag[wn2][1]);
        b_frag[wn2][2] = FloatBitsToTf32(b_frag[wn2][2]);
        b_frag[wn2][3] = FloatBitsToTf32(b_frag[wn2][3]);
      }
#pragma unroll
      for (int wm = 0; wm < kWM; ++wm) {
#pragma unroll
        for (int wn2 = 0; wn2 < kWN2; ++wn2) {
          MmaM16N8K8Tf32(acc[wm][wn2 * 2 + 0][0], acc[wm][wn2 * 2 + 0][1],
                         acc[wm][wn2 * 2 + 0][2], acc[wm][wn2 * 2 + 0][3],
                         a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                         a_frag[wm][3], b_frag[wn2][0], b_frag[wn2][1]);
          MmaM16N8K8Tf32(acc[wm][wn2 * 2 + 1][0], acc[wm][wn2 * 2 + 1][1],
                         acc[wm][wn2 * 2 + 1][2], acc[wm][wn2 * 2 + 1][3],
                         a_frag[wm][0], a_frag[wm][1], a_frag[wm][2],
                         a_frag[wm][3], b_frag[wn2][2], b_frag[wn2][3]);
        }
      }
    }

    cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
  }

  CpAsyncWaitGroup<0>();

  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;
#pragma unroll
  for (int wm = 0; wm < kWM; ++wm) {
    const int32_t row0 = bm0 + warp_m * (BM / 2) + wm * 16 + group;
    const int32_t row1 = row0 + 8;
#pragma unroll
    for (int wn = 0; wn < kWN2 * 2; ++wn) {
      const int32_t col = bn0 + warp_n * (BN / 2) + wn * 8 + tid_g * 2;
      float2 *dst0 = reinterpret_cast<float2 *>(
          c_b + static_cast<int64_t>(row0) * N + col);
      float2 *dst1 = reinterpret_cast<float2 *>(
          c_b + static_cast<int64_t>(row1) * N + col);
      if constexpr (BetaOne) {
        const float2 p0 = *dst0;
        const float2 p1 = *dst1;
        *dst0 = make_float2(p0.x + acc[wm][wn][0], p0.y + acc[wm][wn][1]);
        *dst1 = make_float2(p1.x + acc[wm][wn][2], p1.y + acc[wm][wn][3]);
      } else {
        *dst0 = make_float2(acc[wm][wn][0], acc[wm][wn][1]);
        *dst1 = make_float2(acc[wm][wn][2], acc[wm][wn][3]);
      }
    }
  }
#else
  (void)a_ptr;
  (void)b_ptr;
  (void)c_ptr;
  (void)M;
  (void)N;
  (void)K;
  (void)stride_a;
  (void)stride_b;
  (void)stride_c;
#endif
}

template <typename TIn>
inline bool LaunchWinogradBatchedDwBf16(const Device &device, const TIn *d_ptr,
                                        const TIn *v_ptr, float *m_dw_ptr,
                                        int64_t M, int64_t N, int64_t K,
                                        int64_t batch, int64_t stride_d,
                                        int64_t stride_v, int64_t stride_c,
                                        bool beta_one, cudaStream_t stream) {
  if constexpr (std::is_same_v<TIn, float>) {
    const int mask = GetWinogradTf32DwMask();
    if (!AllowConvTf32Env() || mask <= 0 || batch < 1 || (M % 64) != 0 ||
        (N % 64) != 0 || (K % 32) != 0 || !Is16ByteAligned(d_ptr) ||
        !Is16ByteAligned(v_ptr) || !Is16ByteAligned(m_dw_ptr) ||
        (stride_d % 4) != 0 || (stride_v % 4) != 0 || (stride_c % 4) != 0 ||
        !DeviceSupportsAmpereMma(device.index())) {
      return false;
    }
    const int bit = (M == 64 && N == 64)     ? 1
                    : (M == 128 && N == 128) ? 2
                    : (M == 256 && N == 256) ? 4
                    : (M == 512 && N == 512) ? 8
                                             : 0;
    if (bit == 0 || (mask & bit) == 0) {
      return false;
    }
    auto dispatch_tf32 = [&]<int BM, int BN, int BK, int STAGES>() {
      const dim3 grid(static_cast<unsigned int>(N / BN),
                      static_cast<unsigned int>(M / BM),
                      static_cast<unsigned int>(batch));
      if (beta_one) {
        WinogradBatchedDwTf32Kernel<BM, BN, BK, STAGES, true>
            <<<grid, 128, 0, stream>>>(
                d_ptr, v_ptr, m_dw_ptr, static_cast<int32_t>(M),
                static_cast<int32_t>(N), static_cast<int32_t>(K), stride_d,
                stride_v, stride_c);
      } else {
        WinogradBatchedDwTf32Kernel<BM, BN, BK, STAGES, false>
            <<<grid, 128, 0, stream>>>(
                d_ptr, v_ptr, m_dw_ptr, static_cast<int32_t>(M),
                static_cast<int32_t>(N), static_cast<int32_t>(K), stride_d,
                stride_v, stride_c);
      }
    };
    if (bit == 1) {
      dispatch_tf32.template operator()<32, 64, 32, 3>();
    } else {
      dispatch_tf32.template operator()<64, 64, 16, 3>();
    }
    return true;
  } else if constexpr (!std::is_same_v<TIn, __nv_bfloat16>) {
    (void)device;
    (void)d_ptr;
    (void)v_ptr;
    (void)m_dw_ptr;
    (void)M;
    (void)N;
    (void)K;
    (void)batch;
    (void)stride_d;
    (void)stride_v;
    (void)stride_c;
    (void)beta_one;
    (void)stream;
    return false;
  } else {
    const int mask = GetWinogradTcDwMask();
    if (mask <= 0 || batch < 1 || (M % 64) != 0 || (N % 64) != 0 ||
        (K % 64) != 0 || !Is16ByteAligned(d_ptr) || !Is16ByteAligned(v_ptr) ||
        !Is16ByteAligned(m_dw_ptr) || (stride_d % 8) != 0 ||
        (stride_v % 8) != 0 || (stride_c % 4) != 0 ||
        !DeviceSupportsAmpereMma(device.index())) {
      return false;
    }
    const int bit = (M == 64 && N == 64)     ? 1
                    : (M == 128 && N == 128) ? 2
                    : (M == 256 && N == 256) ? 4
                    : (M == 512 && N == 512) ? 8
                                             : 0;
    if (bit == 0 || (mask & bit) == 0) {
      return false;
    }
    auto dispatch = [&]<int BM, int BN, int BK, int STAGES>() {
      constexpr unsigned int kThreads = (BN == 128) ? 256 : 128;
      constexpr size_t kSmem =
          static_cast<size_t>(STAGES) * (BM + BN) * BK * sizeof(__nv_bfloat16);
      constexpr size_t kDynSmem = (kSmem > 48000) ? kSmem : 0;
      const dim3 grid(static_cast<unsigned int>(N / BN),
                      static_cast<unsigned int>(M / BM),
                      static_cast<unsigned int>(batch));
      if (beta_one) {
        if constexpr (kSmem > 48000) {
          static thread_local bool set_attr = false;
          if (!set_attr) {
            cudaFuncSetAttribute(
                WinogradBatchedDwBf16Kernel<BM, BN, BK, STAGES, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kSmem));
            set_attr = true;
          }
        }
        WinogradBatchedDwBf16Kernel<BM, BN, BK, STAGES, true>
            <<<grid, kThreads, kDynSmem, stream>>>(
                d_ptr, v_ptr, m_dw_ptr, static_cast<int32_t>(M),
                static_cast<int32_t>(N), static_cast<int32_t>(K), stride_d,
                stride_v, stride_c);
      } else {
        if constexpr (kSmem > 48000) {
          static thread_local bool set_attr = false;
          if (!set_attr) {
            cudaFuncSetAttribute(
                WinogradBatchedDwBf16Kernel<BM, BN, BK, STAGES, false>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kSmem));
            set_attr = true;
          }
        }
        WinogradBatchedDwBf16Kernel<BM, BN, BK, STAGES, false>
            <<<grid, kThreads, kDynSmem, stream>>>(
                d_ptr, v_ptr, m_dw_ptr, static_cast<int32_t>(M),
                static_cast<int32_t>(N), static_cast<int32_t>(K), stride_d,
                stride_v, stride_c);
      }
    };
    if (bit == 1) {
      if (GetV26WinoDw32x32Mode() > 0) {
        dispatch.template operator()<32, 32, 64, 3>();
      } else {
        dispatch.template operator()<32, 64, 64, 3>();
      }
    } else if (bit == 8 && (mask & 64) != 0) {
      dispatch.template operator()<64, 128, 64, 2>();
    } else {
      // V24-2A (locked 4/4 win): 4-stage 32KB (33.8KB sm120 = 3 CTAs/SM).
      dispatch.template operator()<64, 64, 32, 4>();
    }
    return true;
  }
}

// V19-8C + V19-9A + V21-6C: Multi-Image Strided-N TF32 TensorCore 1x1 Conv2d
// Forward & dX kernel. Active only under INFINITRAIN_ALLOW_TF32=1. Supports
// (BM, BN) in {(64, 128), (64, 64), (32, 128)} covering all HW in {16, 64,
// 256, 1024} and narrow projection channels M <= 32 without wasting warps.
template <int BM, int BN, bool TransW, bool Accum>
__global__ __launch_bounds__(
    (BM == 64 && BN == 128) ? 256 : 128,
    (BM == 64 && BN == 64)
        ? 3
        : 2) void Direct1x1PointwiseMultiImgFwdDxTf32Kernel(const float
                                                                *__restrict__ w_ptr,
                                                            const float
                                                                *__restrict__ in_ptr,
                                                            float
                                                                *__restrict__ out_ptr,
                                                            int32_t N,
                                                            int32_t M_dim,
                                                            int32_t K_dim,
                                                            int32_t HW,
                                                            int32_t hw_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert((BM == 64 && (BN == 128 || BN == 64)) ||
                (BM == 32 && BN == 128));
  constexpr int BK = 16;
  constexpr int STAGES = 3;
  constexpr int kThreads = (BM == 64 && BN == 128) ? 256 : 128;
  constexpr int kWarpNShift = (BN == 128) ? 2 : 1;
  constexpr int kALoads = (BM * BK / 4) / kThreads;
  constexpr int kBChunks = BN / 4;
  constexpr int kBChunkShift = (BN == 128) ? 5 : 4;
  constexpr int kBLoads = (BK * kBChunks) / kThreads;
  constexpr int kMChunks = BM / 4;
  constexpr int kMChunkShift = (BM == 64) ? 4 : 3;
  constexpr int kAPadStr = TransW ? (BM + 8) : BK;  // 72/40 or 16
  constexpr int kARows = TransW ? BK : BM;
  constexpr int kBPadStr = BN + 8;  // 136 or 72 floats (16B aligned, 0 conf)
  constexpr int kCRows = BM / 2;    // 32 or 16

  union SharedStorage {
    struct {
      alignas(128) float sA[STAGES][kARows * kAPadStr];
      alignas(128) float sB[STAGES][BK][kBPadStr];
    } ab;
    alignas(128) float sC[kCRows][BN + 4];
  };
  __shared__ SharedStorage smem;
  auto &sA = smem.ab.sA;
  auto &sB = smem.ab.sB;

  const int32_t bn0 = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t bm0 = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t warp_m = warp_id >> kWarpNShift;
  const int32_t warp_n = warp_id & ((1 << kWarpNShift) - 1);
  const int32_t group = lane >> 2;
  const int32_t tid_g = lane & 3;

  const int32_t k_steps = (K_dim + BK - 1) / BK;
  const int32_t hw_mask = HW - 1;
  const int64_t in_img_stride = static_cast<int64_t>(K_dim) * HW;
  const int64_t out_img_stride = static_cast<int64_t>(M_dim) * HW;

  auto load_stage = [&](int32_t stage, int32_t k_step) {
    const int32_t bk0 = k_step * BK;
    if constexpr (!TransW) {
#pragma unroll
      for (int i = 0; i < kALoads; ++i) {
        const int32_t idx = tid + i * kThreads;
        const int32_t row = idx >> 2;
        const int32_t chunk = idx & 3;
        const int32_t swz = SwizzleF32Chunk<16>(row, chunk);
        const int32_t m_idx = bm0 + row;
        const int32_t k_idx = bk0 + chunk * 4;
        const bool valid = (m_idx < M_dim) && (k_idx < K_dim);
        const void *gptr =
            valid ? static_cast<const void *>(
                        w_ptr + static_cast<int64_t>(m_idx) * K_dim + k_idx)
                  : static_cast<const void *>(w_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row * kAPadStr + swz * 4]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kALoads; ++i) {
        const int32_t idx = tid + i * kThreads;
        const int32_t row = idx >> kMChunkShift;
        const int32_t chunk = idx & (kMChunks - 1);
        const int32_t k_idx = bk0 + row;
        const int32_t m_idx = bm0 + chunk * 4;
        const bool valid = (k_idx < K_dim) && (m_idx < M_dim);
        const void *gptr =
            valid ? static_cast<const void *>(
                        w_ptr + static_cast<int64_t>(k_idx) * M_dim + m_idx)
                  : static_cast<const void *>(w_ptr);
        const uint32_t saddr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sA[stage][row * kAPadStr + chunk * 4]));
        CpAsync16ZeroFill(saddr, gptr, valid);
      }
    }

#pragma unroll
    for (int i = 0; i < kBLoads; ++i) {
      const int32_t idx = tid + i * kThreads;
      const int32_t k_row = idx >> kBChunkShift;
      const int32_t n_chunk = idx & (kBChunks - 1);
      const int32_t k_idx = bk0 + k_row;
      const int32_t scol = bn0 + n_chunk * 4;
      const int32_t n_img = scol >> hw_shift;
      const int32_t hw_off = scol & hw_mask;
      const bool valid = (k_idx < K_dim) && (n_img < N);
      const void *gptr =
          valid ? static_cast<const void *>(
                      in_ptr + static_cast<int64_t>(n_img) * in_img_stride +
                      static_cast<int64_t>(k_idx) * HW + hw_off)
                : static_cast<const void *>(in_ptr);
      const uint32_t saddr = static_cast<uint32_t>(
          __cvta_generic_to_shared(&sB[stage][k_row][n_chunk * 4]));
      CpAsync16ZeroFill(saddr, gptr, valid);
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = 0.0f;
      acc[wm][wn][1] = 0.0f;
      acc[wm][wn][2] = 0.0f;
      acc[wm][wn][3] = 0.0f;
    }
  }

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < k_steps) {
      load_stage(st, st);
    }
    CpAsyncCommitGroup();
  }

  int32_t cur_stage = 0;
  for (int32_t step = 0; step < k_steps; ++step) {
    CpAsyncWaitGroup<STAGES - 2>();
    __syncthreads();

    const int32_t next_step = step + (STAGES - 1);
    const int32_t next_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
    if (next_step < k_steps) {
      load_stage(next_stage, next_step);
    }
    CpAsyncCommitGroup();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[2][4];
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
        if constexpr (!TransW) {
          const int32_t a_row = warp_m * 32 + wm * 16 + (lane & 15);
          const int32_t a_chunk = ks * 2 + (lane >> 4);
          const int32_t a_swz = SwizzleF32Chunk<16>(a_row, a_chunk);
          const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(
              &sA[cur_stage][a_row * kAPadStr + a_swz * 4]));
          LdMatrixX4(a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                     saddr);
          a_frag[wm][0] = FloatBitsToTf32(a_frag[wm][0]);
          a_frag[wm][1] = FloatBitsToTf32(a_frag[wm][1]);
          a_frag[wm][2] = FloatBitsToTf32(a_frag[wm][2]);
          a_frag[wm][3] = FloatBitsToTf32(a_frag[wm][3]);
        } else {
          const int32_t m_base = warp_m * 32 + wm * 16 + group;
          const int32_t k0 = ks * 8 + tid_g;
          const int32_t k1 = k0 + 4;
          a_frag[wm][0] = FloatBitsToTf32(
              __float_as_uint(sA[cur_stage][k0 * kAPadStr + m_base]));
          a_frag[wm][1] = FloatBitsToTf32(
              __float_as_uint(sA[cur_stage][k0 * kAPadStr + m_base + 8]));
          a_frag[wm][2] = FloatBitsToTf32(
              __float_as_uint(sA[cur_stage][k1 * kAPadStr + m_base]));
          a_frag[wm][3] = FloatBitsToTf32(
              __float_as_uint(sA[cur_stage][k1 * kAPadStr + m_base + 8]));
        }
      }
      uint32_t b_frag[4][2];
#pragma unroll
      for (int wn = 0; wn < 4; ++wn) {
        const int32_t n_col = warp_n * 32 + wn * 8 + group;
        const int32_t k0 = ks * 8 + tid_g;
        b_frag[wn][0] =
            FloatBitsToTf32(__float_as_uint(sB[cur_stage][k0][n_col]));
        b_frag[wn][1] =
            FloatBitsToTf32(__float_as_uint(sB[cur_stage][k0 + 4][n_col]));
      }
#pragma unroll
      for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
          MmaM16N8K8Tf32(acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2],
                         acc[wm][wn][3], a_frag[wm][0], a_frag[wm][1],
                         a_frag[wm][2], a_frag[wm][3], b_frag[wn][0],
                         b_frag[wn][1]);
        }
      }
    }

    cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
  }

  CpAsyncWaitGroup<0>();
  __syncthreads();

  constexpr int kOutChunks = kCRows * kBChunks;
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int32_t lrow0 = warp_m * 16 + group;
    const int32_t lrow1 = lrow0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int32_t col = warp_n * 32 + wn * 8 + tid_g * 2;
      smem.sC[lrow0][col + 0] = acc[wm][wn][0];
      smem.sC[lrow0][col + 1] = acc[wm][wn][1];
      smem.sC[lrow1][col + 0] = acc[wm][wn][2];
      smem.sC[lrow1][col + 1] = acc[wm][wn][3];
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < kOutChunks; idx += kThreads) {
      const int32_t lrow = idx >> kBChunkShift;
      const int32_t col = (idx & (kBChunks - 1)) << 2;
      const int32_t g_row = bm0 + (lrow >> 4) * 32 + wm * 16 + (lrow & 15);
      const int32_t scol = bn0 + col;
      const int32_t n_img = scol >> hw_shift;
      if (g_row < M_dim && n_img < N) {
        const int32_t hw_off = scol & hw_mask;
        float4 *dst = reinterpret_cast<float4 *>(
            out_ptr + static_cast<int64_t>(n_img) * out_img_stride +
            static_cast<int64_t>(g_row) * HW + hw_off);
        float4 v = *reinterpret_cast<const float4 *>(&smem.sC[lrow][col]);
        if constexpr (Accum) {
          const float4 p = *dst;
          v.x += p.x;
          v.y += p.y;
          v.z += p.z;
          v.w += p.w;
        }
        *dst = v;
      }
    }
    if (wm == 0) {
      __syncthreads();
    }
  }
#else
  (void)w_ptr;
  (void)in_ptr;
  (void)out_ptr;
  (void)N;
  (void)M_dim;
  (void)K_dim;
  (void)HW;
  (void)hw_shift;
#endif
}

template <bool TransW, bool Accum>
inline bool LaunchDirect1x1PointwiseMultiImgFwdDxTf32(
    const Device &device, const float *w_ptr, const float *in_ptr,
    float *out_ptr, int64_t N, int64_t M_dim, int64_t K_dim, int64_t HW,
    cudaStream_t stream) {
  const int mode = GetDirect1x1FwdDxTf32Mode();
  if (!AllowConvTf32Env() || mode <= 0 || N < 2 || (M_dim % 4) != 0 ||
      (K_dim % 4) != 0 || !Is16ByteAligned(w_ptr) || !Is16ByteAligned(in_ptr) ||
      !Is16ByteAligned(out_ptr) || !DeviceSupportsAmpereMma(device.index())) {
    return false;
  }
  const int32_t hw_shift = ExactLog2OrNeg1(HW);
  if (hw_shift < 4) {
    return false;
  }
  const bool hw_ok = (mode == 1)   ? (HW == 64)
                     : (mode == 2) ? (HW == 64 || HW == 256)
                     : (mode == 3)
                         ? (HW == 16 || HW == 64 || HW == 256 || HW == 1024)
                     : (mode == 4) ? (HW == 16 || HW == 64 || HW == 256)
                     : (mode == 5) ? (HW == 16 || HW == 64)
                                   : false;
  if (!hw_ok || (mode <= 2 && M_dim < 48) || M_dim < 16) {
    return false;
  }
  const int64_t total_spatial = N * HW;
  if (M_dim <= 32) {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(total_spatial, 128)),
                    static_cast<unsigned int>(CEIL_DIV(M_dim, 32)));
    Direct1x1PointwiseMultiImgFwdDxTf32Kernel<32, 128, TransW, Accum>
        <<<grid, 128, 0, stream>>>(
            w_ptr, in_ptr, out_ptr, static_cast<int32_t>(N),
            static_cast<int32_t>(M_dim), static_cast<int32_t>(K_dim),
            static_cast<int32_t>(HW), hw_shift);
    return true;
  }
  const int64_t ctas_128 = CEIL_DIV(total_spatial, 128) * CEIL_DIV(M_dim, 64);
  const int bn64_mode = GetDirect1x1FwdDxBn64Mode();
  const int sm_count = GetCachedSmCount(device.index());
  const bool use_bn64 =
      (bn64_mode == 3) || (bn64_mode == 1 && ctas_128 < sm_count) ||
      (bn64_mode == 2 && ctas_128 < static_cast<int64_t>(sm_count) * 2);
  if (use_bn64) {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(total_spatial, 64)),
                    static_cast<unsigned int>(CEIL_DIV(M_dim, 64)));
    Direct1x1PointwiseMultiImgFwdDxTf32Kernel<64, 64, TransW, Accum>
        <<<grid, 128, 0, stream>>>(
            w_ptr, in_ptr, out_ptr, static_cast<int32_t>(N),
            static_cast<int32_t>(M_dim), static_cast<int32_t>(K_dim),
            static_cast<int32_t>(HW), hw_shift);
  } else {
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(total_spatial, 128)),
                    static_cast<unsigned int>(CEIL_DIV(M_dim, 64)));
    Direct1x1PointwiseMultiImgFwdDxTf32Kernel<64, 128, TransW, Accum>
        <<<grid, 256, 0, stream>>>(
            w_ptr, in_ptr, out_ptr, static_cast<int32_t>(N),
            static_cast<int32_t>(M_dim), static_cast<int32_t>(K_dim),
            static_cast<int32_t>(HW), hw_shift);
  }
  return true;
}

// ============================================================================
// Depthwise 3x3 kernels: shared-memory halo tiling for s=1,p=1 (large &
// 8x8/4x4) & single-pass 9-tap-register split-M BackwardWeight (9x less global
// traffic).
// ============================================================================

template <typename T>
__global__ void DepthwiseConv2d3x3S1P1SharedForwardKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ w_ptr,
    const T *__restrict__ b_ptr, T *__restrict__ y_ptr, int32_t N, int32_t C,
    int32_t H, int32_t W, int32_t tiles_w, int32_t tiles_per_img) {
  __shared__ float smem[18][18];
  __shared__ float sw[9];
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  const int32_t blk_x = static_cast<int32_t>(blockIdx.x);
  const int32_t n = blk_x / tiles_per_img;
  const int32_t tile_idx = blk_x - n * tiles_per_img;
  const int32_t ty_blk = tile_idx / tiles_w;
  const int32_t tx_blk = tile_idx - ty_blk * tiles_w;
  if (n >= N || c >= C) {
    return;
  }

  const int32_t base_h = ty_blk * 16;
  const int32_t base_w = tx_blk * 16;
  const int32_t HW = H * W;
  const T *x_nc = x_ptr + (static_cast<int64_t>(n) * C + c) * HW;

  const int32_t tid = static_cast<int32_t>(threadIdx.y) * 16 +
                      static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    sw[tid] =
        common::cuda::Cast<float>(w_ptr[static_cast<int64_t>(c) * 9 + tid]);
  }
  for (int32_t s_idx = tid; s_idx < 18 * 18; s_idx += 256) {
    const int32_t sh = s_idx / 18;
    const int32_t sw_i = s_idx - sh * 18;
    const int32_t ih = base_h + sh - 1;
    const int32_t iw = base_w + sw_i - 1;
    smem[sh][sw_i] = (static_cast<uint32_t>(ih) < static_cast<uint32_t>(H) &&
                      static_cast<uint32_t>(iw) < static_cast<uint32_t>(W))
                         ? common::cuda::Cast<float>(x_nc[ih * W + iw])
                         : 0.0f;
  }
  __syncthreads();

  const int32_t oh = base_h + static_cast<int32_t>(threadIdx.y);
  const int32_t ow = base_w + static_cast<int32_t>(threadIdx.x);
  if (oh < H && ow < W) {
    float acc = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
    const int32_t sy = static_cast<int32_t>(threadIdx.y);
    const int32_t sx = static_cast<int32_t>(threadIdx.x);
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        acc = fmaf(smem[sy + kh][sx + kw], sw[kh * 3 + kw], acc);
      }
    }
    y_ptr[(static_cast<int64_t>(n) * C + c) * HW + oh * W + ow] =
        common::cuda::Cast<T>(acc);
  }
}

template <typename TIn, typename TOut>
__global__ void DepthwiseConv2d3x3S1P1SharedBackwardInputKernel(
    const TIn *__restrict__ w_ptr, const TIn *__restrict__ dy_ptr,
    TOut *__restrict__ dx_ptr, int32_t N, int32_t C, int32_t H, int32_t W,
    int32_t tiles_w, int32_t tiles_per_img) {
  __shared__ float smem[18][18];
  __shared__ float sw[9];
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  const int32_t blk_x = static_cast<int32_t>(blockIdx.x);
  const int32_t n = blk_x / tiles_per_img;
  const int32_t tile_idx = blk_x - n * tiles_per_img;
  const int32_t ty_blk = tile_idx / tiles_w;
  const int32_t tx_blk = tile_idx - ty_blk * tiles_w;
  if (n >= N || c >= C) {
    return;
  }

  const int32_t base_h = ty_blk * 16;
  const int32_t base_w = tx_blk * 16;
  const int32_t HW = H * W;
  const TIn *dy_nc = dy_ptr + (static_cast<int64_t>(n) * C + c) * HW;

  const int32_t tid = static_cast<int32_t>(threadIdx.y) * 16 +
                      static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    const int kh = tid / 3;
    const int kw = tid - kh * 3;
    sw[tid] = common::cuda::Cast<float>(
        w_ptr[static_cast<int64_t>(c) * 9 + (2 - kh) * 3 + (2 - kw)]);
  }
  for (int32_t s_idx = tid; s_idx < 18 * 18; s_idx += 256) {
    const int32_t sh = s_idx / 18;
    const int32_t sw_i = s_idx - sh * 18;
    const int32_t oh = base_h + sh - 1;
    const int32_t ow = base_w + sw_i - 1;
    smem[sh][sw_i] = (static_cast<uint32_t>(oh) < static_cast<uint32_t>(H) &&
                      static_cast<uint32_t>(ow) < static_cast<uint32_t>(W))
                         ? common::cuda::Cast<float>(dy_nc[oh * W + ow])
                         : 0.0f;
  }
  __syncthreads();

  const int32_t ih = base_h + static_cast<int32_t>(threadIdx.y);
  const int32_t iw = base_w + static_cast<int32_t>(threadIdx.x);
  if (ih < H && iw < W) {
    float acc = 0.0f;
    const int32_t sy = static_cast<int32_t>(threadIdx.y);
    const int32_t sx = static_cast<int32_t>(threadIdx.x);
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        acc = fmaf(smem[sy + kh][sx + kw], sw[kh * 3 + kw], acc);
      }
    }
    dx_ptr[(static_cast<int64_t>(n) * C + c) * HW + ih * W + iw] =
        common::cuda::Cast<TOut>(acc);
  }
}

inline bool UseDepthwiseVec() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_DW_VEC");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

inline int GetConvDeviceSmCount(int device_idx) {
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

inline int GetDwWaveSplitMult() {
  static const int mult = []() -> int {
    const char *env = std::getenv("INFINITRAIN_DW_WAVE_MULT");
    if (env != nullptr) {
      const long long v = std::strtoll(env, nullptr, 10);
      if (v >= 0 && v <= 64) {
        return static_cast<int>(v);
      }
    }
    return 4;
  }();
  return mult;
}

inline int64_t ChooseDwWaveSplitBlocks(int64_t N, int64_t C_out, int64_t M,
                                       int64_t imgs_per_iter, int sm_count) {
  const int mult = GetDwWaveSplitMult();
  if (mult <= 0 || M <= 4096 || sm_count <= 0 || N <= 1 || C_out <= 0) {
    return 0;
  }
  const int64_t target_blocks = static_cast<int64_t>(sm_count) * mult;
  const int64_t max_b =
      std::min<int64_t>(32, N / std::max<int64_t>(imgs_per_iter, 1));
  int64_t best = 1;
  for (int64_t b = 2; b <= max_b; b *= 2) {
    if ((N % b) == 0 && C_out * b <= target_blocks) {
      best = b;
    }
  }
  return best;
}

inline bool UseDepthwiseV13() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_DW_V13");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

template <int SIDE, typename TIn, typename TOut, bool FlipWeight,
          bool UseLdcs = false>
__global__ __launch_bounds__(256) void DepthwiseConv2d3x3S1P1Vec8Kernel(
    const TIn *__restrict__ in_ptr, const TIn *__restrict__ w_ptr,
    const TIn *__restrict__ b_ptr, TOut *__restrict__ out_ptr, int32_t N,
    int32_t C) {
  static_assert(SIDE == 32 || SIDE == 16 || SIDE == 8,
                "Supported SIDE values are 32, 16, 8");
  constexpr int kSegsPerRow = SIDE / 8;
  constexpr int kSegsPerImg = SIDE * kSegsPerRow;
  constexpr int kImgsPerBlk = 256 / kSegsPerImg;
  constexpr int kPadH = SIDE + 2;
  constexpr int kPadW = SIDE + 3;
  constexpr int kHW = SIDE * SIDE;
  constexpr int kSegShift = (SIDE == 32) ? 7 : (SIDE == 16 ? 5 : 3);
  constexpr int kRowShift = (SIDE == 32) ? 2 : (SIDE == 16 ? 1 : 0);
  __shared__ float smem[kImgsPerBlk][kPadH][kPadW];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t n_base = static_cast<int32_t>(blockIdx.y) * kImgsPerBlk;
  if (c >= C || n_base >= N) {
    return;
  }

  const TIn *w_c = w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[FlipWeight ? 8 : 0]);
  const float w1 = common::cuda::Cast<float>(w_c[FlipWeight ? 7 : 1]);
  const float w2 = common::cuda::Cast<float>(w_c[FlipWeight ? 6 : 2]);
  const float w3 = common::cuda::Cast<float>(w_c[FlipWeight ? 5 : 3]);
  const float w4 = common::cuda::Cast<float>(w_c[FlipWeight ? 4 : 4]);
  const float w5 = common::cuda::Cast<float>(w_c[FlipWeight ? 3 : 5]);
  const float w6 = common::cuda::Cast<float>(w_c[FlipWeight ? 2 : 6]);
  const float w7 = common::cuda::Cast<float>(w_c[FlipWeight ? 1 : 7]);
  const float w8 = common::cuda::Cast<float>(w_c[FlipWeight ? 0 : 8]);
  const float bias_val =
      (!FlipWeight && b_ptr) ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> kSegShift;
  const int32_t rem = tid & (kSegsPerImg - 1);
  const int32_t row = rem >> kRowShift;
  const int32_t seg = rem & (kSegsPerRow - 1);
  const int32_t col0 = seg << 3;
  const int32_t n = n_base + im;

  if (n < N) {
    if (row == 0) {
      if (seg == 0) {
        smem[im][0][0] = 0.0f;
      }
      if (seg == kSegsPerRow - 1) {
        smem[im][0][SIDE + 1] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][0][col0 + 1 + j] = 0.0f;
      }
    }
    if (row == SIDE - 1) {
      if (seg == 0) {
        smem[im][SIDE + 1][0] = 0.0f;
      }
      if (seg == kSegsPerRow - 1) {
        smem[im][SIDE + 1][SIDE + 1] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][SIDE + 1][col0 + 1 + j] = 0.0f;
      }
    }
    if (seg == 0) {
      smem[im][row + 1][0] = 0.0f;
    }
    if (seg == kSegsPerRow - 1) {
      smem[im][row + 1][SIDE + 1] = 0.0f;
    }

    const TIn *src =
        in_ptr + (static_cast<int64_t>(n) * C + c) * kHW + row * SIDE + col0;
    if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
      const uint4 raw = *reinterpret_cast<const uint4 *>(src);
      const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(p[k]);
        smem[im][row + 1][col0 + 1 + k * 2] = f.x;
        smem[im][row + 1][col0 + 2 + k * 2] = f.y;
      }
    } else if constexpr (sizeof(TIn) == 2) {
      using Vec8 = AlignedConvVec<TIn, 8>;
      const Vec8 v = *reinterpret_cast<const Vec8 *>(src);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem[im][row + 1][col0 + 1 + j] = common::cuda::Cast<float>(v.val[j]);
      }
    } else {
      using Vec4 = AlignedConvVec<TIn, 4>;
      const Vec4 v0 = LoadConvVec<UseLdcs, TIn, 4>(src);
      const Vec4 v1 = LoadConvVec<UseLdcs, TIn, 4>(src + 4);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        smem[im][row + 1][col0 + 1 + j] = common::cuda::Cast<float>(v0.val[j]);
        smem[im][row + 1][col0 + 5 + j] = common::cuda::Cast<float>(v1.val[j]);
      }
    }
  }
  if constexpr (SIDE == 32) {
    __syncthreads();
  } else {
    __syncwarp();
  }

  if (n >= N) {
    return;
  }

  const float *r0 = &smem[im][row][col0];
  const float *r1 = &smem[im][row + 1][col0];
  const float *r2 = &smem[im][row + 2][col0];
  float a0 = r0[0];
  float a1 = r0[1];
  float b0 = r1[0];
  float b1 = r1[1];
  float c0 = r2[0];
  float c1 = r2[1];
  float out_f[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a2 = r0[j + 2];
    const float b2 = r1[j + 2];
    const float c2 = r2[j + 2];
    float acc = bias_val;
    acc = fmaf(a0, w0, acc);
    acc = fmaf(a1, w1, acc);
    acc = fmaf(a2, w2, acc);
    acc = fmaf(b0, w3, acc);
    acc = fmaf(b1, w4, acc);
    acc = fmaf(b2, w5, acc);
    acc = fmaf(c0, w6, acc);
    acc = fmaf(c1, w7, acc);
    acc = fmaf(c2, w8, acc);
    out_f[j] = acc;
    a0 = a1;
    a1 = a2;
    b0 = b1;
    b1 = b2;
    c0 = c1;
    c1 = c2;
  }

  TOut *dst =
      out_ptr + (static_cast<int64_t>(n) * C + c) * kHW + row * SIDE + col0;
  if constexpr (std::is_same_v<TOut, __nv_bfloat16>) {
    __nv_bfloat162 vo[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      vo[k] =
          __float22bfloat162_rn(make_float2(out_f[k * 2], out_f[k * 2 + 1]));
    }
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(vo);
  } else if constexpr (sizeof(TOut) == 2) {
    using Vec8 = AlignedConvVec<TOut, 8>;
    Vec8 vo;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      vo.val[j] = common::cuda::Cast<TOut>(out_f[j]);
    }
    *reinterpret_cast<Vec8 *>(dst) = vo;
  } else {
    using Vec4 = AlignedConvVec<TOut, 4>;
    Vec4 vo0, vo1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      vo0.val[j] = common::cuda::Cast<TOut>(out_f[j]);
      vo1.val[j] = common::cuda::Cast<TOut>(out_f[j + 4]);
    }
    *reinterpret_cast<Vec4 *>(dst) = vo0;
    *reinterpret_cast<Vec4 *>(dst + 4) = vo1;
  }
}

template <typename TIn, typename TOut, bool FlipWeight>
__global__ void DepthwiseConv2d3x3S1P1Vec4Kernel4x4(
    const TIn *__restrict__ in_ptr, const TIn *__restrict__ w_ptr,
    const TIn *__restrict__ b_ptr, TOut *__restrict__ out_ptr, int32_t N,
    int32_t C) {
  constexpr int kImgsPerBlk = 64;
  __shared__ float smem[kImgsPerBlk][6][7];

  const int32_t c = static_cast<int32_t>(blockIdx.y);
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kImgsPerBlk;
  if (c >= C || n_base >= N) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> 2;
  const int32_t row = tid & 3;
  const int32_t n = n_base + im;

  if (n < N) {
    if (row == 0) {
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        smem[im][0][j] = 0.0f;
      }
    }
    if (row == 3) {
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        smem[im][5][j] = 0.0f;
      }
    }
    smem[im][row + 1][0] = 0.0f;
    smem[im][row + 1][5] = 0.0f;

    using Vec4 = AlignedConvVec<TIn, 4>;
    const Vec4 v = *reinterpret_cast<const Vec4 *>(
        in_ptr + (static_cast<int64_t>(n) * C + c) * 16 + row * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      smem[im][row + 1][1 + j] = common::cuda::Cast<float>(v.val[j]);
    }
  }
  __syncthreads();

  if (n >= N) {
    return;
  }

  const TIn *w_c = w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[FlipWeight ? 8 : 0]);
  const float w1 = common::cuda::Cast<float>(w_c[FlipWeight ? 7 : 1]);
  const float w2 = common::cuda::Cast<float>(w_c[FlipWeight ? 6 : 2]);
  const float w3 = common::cuda::Cast<float>(w_c[FlipWeight ? 5 : 3]);
  const float w4 = common::cuda::Cast<float>(w_c[FlipWeight ? 4 : 4]);
  const float w5 = common::cuda::Cast<float>(w_c[FlipWeight ? 3 : 5]);
  const float w6 = common::cuda::Cast<float>(w_c[FlipWeight ? 2 : 6]);
  const float w7 = common::cuda::Cast<float>(w_c[FlipWeight ? 1 : 7]);
  const float w8 = common::cuda::Cast<float>(w_c[FlipWeight ? 0 : 8]);
  const float bias_val =
      (!FlipWeight && b_ptr) ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;

  const float *r0 = &smem[im][row][0];
  const float *r1 = &smem[im][row + 1][0];
  const float *r2 = &smem[im][row + 2][0];
  float a0 = r0[0];
  float a1 = r0[1];
  float b0 = r1[0];
  float b1 = r1[1];
  float c0 = r2[0];
  float c1 = r2[1];
  using Vec4Out = AlignedConvVec<TOut, 4>;
  Vec4Out vo;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a2 = r0[j + 2];
    const float b2 = r1[j + 2];
    const float c2 = r2[j + 2];
    float acc = bias_val;
    acc = fmaf(a0, w0, acc);
    acc = fmaf(a1, w1, acc);
    acc = fmaf(a2, w2, acc);
    acc = fmaf(b0, w3, acc);
    acc = fmaf(b1, w4, acc);
    acc = fmaf(b2, w5, acc);
    acc = fmaf(c0, w6, acc);
    acc = fmaf(c1, w7, acc);
    acc = fmaf(c2, w8, acc);
    vo.val[j] = common::cuda::Cast<TOut>(acc);
    a0 = a1;
    a1 = a2;
    b0 = b1;
    b1 = b2;
    c0 = c1;
    c1 = c2;
  }
  *reinterpret_cast<Vec4Out *>(
      out_ptr + (static_cast<int64_t>(n) * C + c) * 16 + row * 4) = vo;
}

template <typename TIn, typename TOut, bool FlipWeight>
__global__ __launch_bounds__(256) void DepthwiseConv2d3x3S1P1Reg4x4Kernel(
    const TIn *__restrict__ in_ptr, const TIn *__restrict__ w_ptr,
    const TIn *__restrict__ b_ptr, TOut *__restrict__ out_ptr, int32_t N,
    int32_t C) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lc = tid & 31;
  const int32_t ln = tid >> 5;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 32 + lc;
  const int32_t n = static_cast<int32_t>(blockIdx.y) * 8 + ln;
  if (c >= C || n >= N) {
    return;
  }

  const TIn *w_c = w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[FlipWeight ? 8 : 0]);
  const float w1 = common::cuda::Cast<float>(w_c[FlipWeight ? 7 : 1]);
  const float w2 = common::cuda::Cast<float>(w_c[FlipWeight ? 6 : 2]);
  const float w3 = common::cuda::Cast<float>(w_c[FlipWeight ? 5 : 3]);
  const float w4 = common::cuda::Cast<float>(w_c[FlipWeight ? 4 : 4]);
  const float w5 = common::cuda::Cast<float>(w_c[FlipWeight ? 3 : 5]);
  const float w6 = common::cuda::Cast<float>(w_c[FlipWeight ? 2 : 6]);
  const float w7 = common::cuda::Cast<float>(w_c[FlipWeight ? 1 : 7]);
  const float w8 = common::cuda::Cast<float>(w_c[FlipWeight ? 0 : 8]);
  const float bias_val =
      (!FlipWeight && b_ptr) ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;

  const int64_t off = (static_cast<int64_t>(n) * C + c) * 16;
  const TIn *src = in_ptr + off;
  float x[4][4];
  if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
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
    using Vec4 = AlignedConvVec<TIn, 4>;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const Vec4 v = *reinterpret_cast<const Vec4 *>(src + r * 4);
      x[r][0] = common::cuda::Cast<float>(v.val[0]);
      x[r][1] = common::cuda::Cast<float>(v.val[1]);
      x[r][2] = common::cuda::Cast<float>(v.val[2]);
      x[r][3] = common::cuda::Cast<float>(v.val[3]);
    }
  }

  float o[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float acc = bias_val;
      if (r > 0) {
        if (s > 0) acc = fmaf(x[r - 1][s - 1], w0, acc);
        acc = fmaf(x[r - 1][s], w1, acc);
        if (s < 3) acc = fmaf(x[r - 1][s + 1], w2, acc);
      }
      if (s > 0) acc = fmaf(x[r][s - 1], w3, acc);
      acc = fmaf(x[r][s], w4, acc);
      if (s < 3) acc = fmaf(x[r][s + 1], w5, acc);
      if (r < 3) {
        if (s > 0) acc = fmaf(x[r + 1][s - 1], w6, acc);
        acc = fmaf(x[r + 1][s], w7, acc);
        if (s < 3) acc = fmaf(x[r + 1][s + 1], w8, acc);
      }
      o[r][s] = acc;
    }
  }

  TOut *dst = out_ptr + off;
  if constexpr (std::is_same_v<TOut, __nv_bfloat16>) {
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
    using Vec4Out = AlignedConvVec<TOut, 4>;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      Vec4Out vo;
      vo.val[0] = common::cuda::Cast<TOut>(o[r][0]);
      vo.val[1] = common::cuda::Cast<TOut>(o[r][1]);
      vo.val[2] = common::cuda::Cast<TOut>(o[r][2]);
      vo.val[3] = common::cuda::Cast<TOut>(o[r][3]);
      *reinterpret_cast<Vec4Out *>(dst + r * 4) = vo;
    }
  }
}

template <int SIDE, typename TIn, typename TOut, bool UseLdcs = false>
__global__
__launch_bounds__(256) void DepthwiseConv2d3x3S1P1SharedBackwardWeightVec4Kernel(
    const TIn *__restrict__ x_ptr, const TIn *__restrict__ dy_ptr,
    float *__restrict__ partial_ptr, TOut *__restrict__ direct_dw_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c) {
  static_assert(SIDE == 32 || SIDE == 16 || SIDE == 8 || SIDE == 4,
                "Supported SIDE values are 32, 16, 8, 4");
  using Vec4 = AlignedConvVec<TIn, 4>;
  constexpr int kSegsPerRow = SIDE / 4;
  constexpr int kSegsPerImg = SIDE * kSegsPerRow;
  constexpr int kImgsPerIter = 256 / kSegsPerImg;
  constexpr bool kWarpLocal = (SIDE == 8 || SIDE == 4);
  constexpr int kPadH = SIDE + 2;
  constexpr int kPadW = SIDE + 3;
  constexpr int kHW = SIDE * SIDE;
  constexpr int kSegShift =
      (SIDE == 32) ? 8 : (SIDE == 16 ? 6 : (SIDE == 8 ? 4 : 2));
  constexpr int kRowShift =
      (SIDE == 32) ? 3 : (SIDE == 16 ? 2 : (SIDE == 8 ? 1 : 0));
  __shared__ float smem[kImgsPerIter][kPadH][kPadW];
  __shared__ float warp_sums[8][9];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> kSegShift;
  const int32_t rem = tid & (kSegsPerImg - 1);
  const int32_t row = rem >> kRowShift;
  const int32_t seg = rem & (kSegsPerRow - 1);
  const int32_t col0 = seg << 2;

  // Zero static halo borders once across all images in [n_start, n_end).
  if (row == 0) {
    if (seg == 0) {
      smem[im][0][0] = 0.0f;
    }
    if (seg == kSegsPerRow - 1) {
      smem[im][0][SIDE + 1] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      smem[im][0][col0 + 1 + j] = 0.0f;
    }
  }
  if (row == SIDE - 1) {
    if (seg == 0) {
      smem[im][SIDE + 1][0] = 0.0f;
    }
    if (seg == kSegsPerRow - 1) {
      smem[im][SIDE + 1][SIDE + 1] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      smem[im][SIDE + 1][col0 + 1 + j] = 0.0f;
    }
  }
  if (seg == 0) {
    smem[im][row + 1][0] = 0.0f;
  }
  if (seg == kSegsPerRow - 1) {
    smem[im][row + 1][SIDE + 1] = 0.0f;
  }
  if constexpr (kWarpLocal) {
    __syncwarp();
  } else {
    __syncthreads();
  }

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t n0 = n_start; n0 < n_end; n0 += kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < n_end);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * kHW + row * SIDE + col0;
    Vec4 vdy{};
    if (active) {
      const Vec4 vx = LoadConvVec<UseLdcs, TIn, 4>(x_ptr + off);
      vdy = LoadConvVec<UseLdcs, TIn, 4>(dy_ptr + off);
      if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
        const __nv_bfloat162 *px =
            reinterpret_cast<const __nv_bfloat162 *>(&vx);
        const float2 fx0 = __bfloat1622float2(px[0]);
        const float2 fx1 = __bfloat1622float2(px[1]);
        smem[im][row + 1][col0 + 1] = fx0.x;
        smem[im][row + 1][col0 + 2] = fx0.y;
        smem[im][row + 1][col0 + 3] = fx1.x;
        smem[im][row + 1][col0 + 4] = fx1.y;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          smem[im][row + 1][col0 + 1 + j] =
              common::cuda::Cast<float>(vx.val[j]);
        }
      }
    }
    if constexpr (kWarpLocal) {
      __syncwarp();
    } else {
      __syncthreads();
    }
    if (active) {
      float dyf[4];
      if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
        const __nv_bfloat162 *pd =
            reinterpret_cast<const __nv_bfloat162 *>(&vdy);
        const float2 fd0 = __bfloat1622float2(pd[0]);
        const float2 fd1 = __bfloat1622float2(pd[1]);
        dyf[0] = fd0.x;
        dyf[1] = fd0.y;
        dyf[2] = fd1.x;
        dyf[3] = fd1.y;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dyf[j] = common::cuda::Cast<float>(vdy.val[j]);
        }
      }
      const float *r0 = &smem[im][row][col0];
      const float *r1 = &smem[im][row + 1][col0];
      const float *r2 = &smem[im][row + 2][col0];
      float a0 = r0[0];
      float a1 = r0[1];
      float b0 = r1[0];
      float b1 = r1[1];
      float c0 = r2[0];
      float c1 = r2[1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float dy = dyf[j];
        const float a2 = r0[j + 2];
        const float b2 = r1[j + 2];
        const float c2 = r2[j + 2];
        acc[0] = fmaf(dy, a0, acc[0]);
        acc[1] = fmaf(dy, a1, acc[1]);
        acc[2] = fmaf(dy, a2, acc[2]);
        acc[3] = fmaf(dy, b0, acc[3]);
        acc[4] = fmaf(dy, b1, acc[4]);
        acc[5] = fmaf(dy, b2, acc[5]);
        acc[6] = fmaf(dy, c0, acc[6]);
        acc[7] = fmaf(dy, c1, acc[7]);
        acc[8] = fmaf(dy, c2, acc[8]);
        a0 = a1;
        a1 = a2;
        b0 = b1;
        b1 = b2;
        c0 = c1;
        c1 = c2;
      }
    }
    if (n0 + kImgsPerIter < n_end) {
      if constexpr (kWarpLocal) {
        __syncwarp();
      } else {
        __syncthreads();
      }
    }
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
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

  if (tid < 9) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sum += warp_sums[w][tid];
    }
    if (blocks_per_c == 1) {
      direct_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TOut>(sum);
    } else {
      partial_ptr[(static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid] =
          sum;
    }
  }
}

template <int SIDE, typename TIn, typename TOut>
__global__
__launch_bounds__(256) void DepthwiseConv2d3x3S1P1SharedBackwardWeightVec8Kernel(
    const TIn *__restrict__ x_ptr, const TIn *__restrict__ dy_ptr,
    float *__restrict__ partial_ptr, TOut *__restrict__ direct_dw_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c) {
  static_assert(SIDE == 32 || SIDE == 16 || SIDE == 8,
                "Supported SIDE values are 32, 16, 8");
  using Vec8 = AlignedConvVec<TIn, 8>;
  constexpr int kSegsPerRow = SIDE / 8;
  constexpr int kSegsPerImg = SIDE * kSegsPerRow;
  constexpr int kImgsPerIter = 256 / kSegsPerImg;
  constexpr bool kWarpLocal = (SIDE == 16 || SIDE == 8);
  constexpr int kPadH = SIDE + 2;
  constexpr int kPadW = SIDE + 3;
  constexpr int kHW = SIDE * SIDE;
  constexpr int kSegShift = (SIDE == 32) ? 7 : (SIDE == 16 ? 5 : 3);
  constexpr int kRowShift = (SIDE == 32) ? 2 : (SIDE == 16 ? 1 : 0);
  __shared__ float smem[kImgsPerIter][kPadH][kPadW];
  __shared__ float warp_sums[8][9];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t im = tid >> kSegShift;
  const int32_t rem = tid & (kSegsPerImg - 1);
  const int32_t row = rem >> kRowShift;
  const int32_t seg = rem & (kSegsPerRow - 1);
  const int32_t col0 = seg << 3;

  if (row == 0) {
    if (seg == 0) {
      smem[im][0][0] = 0.0f;
    }
    if (seg == kSegsPerRow - 1) {
      smem[im][0][SIDE + 1] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      smem[im][0][col0 + 1 + j] = 0.0f;
    }
  }
  if (row == SIDE - 1) {
    if (seg == 0) {
      smem[im][SIDE + 1][0] = 0.0f;
    }
    if (seg == kSegsPerRow - 1) {
      smem[im][SIDE + 1][SIDE + 1] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      smem[im][SIDE + 1][col0 + 1 + j] = 0.0f;
    }
  }
  if (seg == 0) {
    smem[im][row + 1][0] = 0.0f;
  }
  if (seg == kSegsPerRow - 1) {
    smem[im][row + 1][SIDE + 1] = 0.0f;
  }
  if constexpr (kWarpLocal) {
    __syncwarp();
  } else {
    __syncthreads();
  }

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t n0 = n_start; n0 < n_end; n0 += kImgsPerIter) {
    const int32_t n = n0 + im;
    const bool active = (n < n_end);
    const int64_t off =
        (static_cast<int64_t>(n) * C + c) * kHW + row * SIDE + col0;
    Vec8 vdy{};
    if (active) {
      const Vec8 vx = *reinterpret_cast<const Vec8 *>(x_ptr + off);
      vdy = *reinterpret_cast<const Vec8 *>(dy_ptr + off);
      if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
        const __nv_bfloat162 *px =
            reinterpret_cast<const __nv_bfloat162 *>(&vx);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(px[k]);
          smem[im][row + 1][col0 + 1 + k * 2] = f.x;
          smem[im][row + 1][col0 + 2 + k * 2] = f.y;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          smem[im][row + 1][col0 + 1 + j] =
              common::cuda::Cast<float>(vx.val[j]);
        }
      }
    }
    if constexpr (kWarpLocal) {
      __syncwarp();
    } else {
      __syncthreads();
    }
    if (active) {
      float dyf[8];
      if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
        const __nv_bfloat162 *pd =
            reinterpret_cast<const __nv_bfloat162 *>(&vdy);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(pd[k]);
          dyf[k * 2] = f.x;
          dyf[k * 2 + 1] = f.y;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          dyf[j] = common::cuda::Cast<float>(vdy.val[j]);
        }
      }
      const float *r0 = &smem[im][row][col0];
      const float *r1 = &smem[im][row + 1][col0];
      const float *r2 = &smem[im][row + 2][col0];
      float a0 = r0[0];
      float a1 = r0[1];
      float b0 = r1[0];
      float b1 = r1[1];
      float c0 = r2[0];
      float c1 = r2[1];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float dy = dyf[j];
        const float a2 = r0[j + 2];
        const float b2 = r1[j + 2];
        const float c2 = r2[j + 2];
        acc[0] = fmaf(dy, a0, acc[0]);
        acc[1] = fmaf(dy, a1, acc[1]);
        acc[2] = fmaf(dy, a2, acc[2]);
        acc[3] = fmaf(dy, b0, acc[3]);
        acc[4] = fmaf(dy, b1, acc[4]);
        acc[5] = fmaf(dy, b2, acc[5]);
        acc[6] = fmaf(dy, c0, acc[6]);
        acc[7] = fmaf(dy, c1, acc[7]);
        acc[8] = fmaf(dy, c2, acc[8]);
        a0 = a1;
        a1 = a2;
        b0 = b1;
        b1 = b2;
        c0 = c1;
        c1 = c2;
      }
    }
    if (n0 + kImgsPerIter < n_end) {
      if constexpr (kWarpLocal) {
        __syncwarp();
      } else {
        __syncthreads();
      }
    }
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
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

  if (tid < 9) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sum += warp_sums[w][tid];
    }
    if (blocks_per_c == 1) {
      direct_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TOut>(sum);
    } else {
      partial_ptr[(static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid] =
          sum;
    }
  }
}

template <typename TIn, typename TOut>
__global__
__launch_bounds__(128) void DepthwiseConv2d3x3S1P1RegBackwardWeight4x4Kernel(
    const TIn *__restrict__ x_ptr, const TIn *__restrict__ dy_ptr,
    float *__restrict__ partial_ptr, TOut *__restrict__ direct_dw_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c) {
  __shared__ float warp_sums[4][9];
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t n = n_start + tid; n < n_end; n += 128) {
    const int64_t off = (static_cast<int64_t>(n) * C + c) * 16;
    float x[4][4];
    float dy[4][4];
    if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
      const uint4 rx0 = *reinterpret_cast<const uint4 *>(x_ptr + off);
      const uint4 rx1 = *reinterpret_cast<const uint4 *>(x_ptr + off + 8);
      const uint4 rd0 = *reinterpret_cast<const uint4 *>(dy_ptr + off);
      const uint4 rd1 = *reinterpret_cast<const uint4 *>(dy_ptr + off + 8);
      const __nv_bfloat162 *px0 =
          reinterpret_cast<const __nv_bfloat162 *>(&rx0);
      const __nv_bfloat162 *px1 =
          reinterpret_cast<const __nv_bfloat162 *>(&rx1);
      const __nv_bfloat162 *pd0 =
          reinterpret_cast<const __nv_bfloat162 *>(&rd0);
      const __nv_bfloat162 *pd1 =
          reinterpret_cast<const __nv_bfloat162 *>(&rd1);
      const float2 fx00 = __bfloat1622float2(px0[0]);
      const float2 fx01 = __bfloat1622float2(px0[1]);
      const float2 fx10 = __bfloat1622float2(px0[2]);
      const float2 fx11 = __bfloat1622float2(px0[3]);
      const float2 fx20 = __bfloat1622float2(px1[0]);
      const float2 fx21 = __bfloat1622float2(px1[1]);
      const float2 fx30 = __bfloat1622float2(px1[2]);
      const float2 fx31 = __bfloat1622float2(px1[3]);
      x[0][0] = fx00.x;
      x[0][1] = fx00.y;
      x[0][2] = fx01.x;
      x[0][3] = fx01.y;
      x[1][0] = fx10.x;
      x[1][1] = fx10.y;
      x[1][2] = fx11.x;
      x[1][3] = fx11.y;
      x[2][0] = fx20.x;
      x[2][1] = fx20.y;
      x[2][2] = fx21.x;
      x[2][3] = fx21.y;
      x[3][0] = fx30.x;
      x[3][1] = fx30.y;
      x[3][2] = fx31.x;
      x[3][3] = fx31.y;
      const float2 fd00 = __bfloat1622float2(pd0[0]);
      const float2 fd01 = __bfloat1622float2(pd0[1]);
      const float2 fd10 = __bfloat1622float2(pd0[2]);
      const float2 fd11 = __bfloat1622float2(pd0[3]);
      const float2 fd20 = __bfloat1622float2(pd1[0]);
      const float2 fd21 = __bfloat1622float2(pd1[1]);
      const float2 fd30 = __bfloat1622float2(pd1[2]);
      const float2 fd31 = __bfloat1622float2(pd1[3]);
      dy[0][0] = fd00.x;
      dy[0][1] = fd00.y;
      dy[0][2] = fd01.x;
      dy[0][3] = fd01.y;
      dy[1][0] = fd10.x;
      dy[1][1] = fd10.y;
      dy[1][2] = fd11.x;
      dy[1][3] = fd11.y;
      dy[2][0] = fd20.x;
      dy[2][1] = fd20.y;
      dy[2][2] = fd21.x;
      dy[2][3] = fd21.y;
      dy[3][0] = fd30.x;
      dy[3][1] = fd30.y;
      dy[3][2] = fd31.x;
      dy[3][3] = fd31.y;
    } else {
      using Vec4 = AlignedConvVec<TIn, 4>;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const Vec4 vx = *reinterpret_cast<const Vec4 *>(x_ptr + off + r * 4);
        const Vec4 vd = *reinterpret_cast<const Vec4 *>(dy_ptr + off + r * 4);
        x[r][0] = common::cuda::Cast<float>(vx.val[0]);
        x[r][1] = common::cuda::Cast<float>(vx.val[1]);
        x[r][2] = common::cuda::Cast<float>(vx.val[2]);
        x[r][3] = common::cuda::Cast<float>(vx.val[3]);
        dy[r][0] = common::cuda::Cast<float>(vd.val[0]);
        dy[r][1] = common::cuda::Cast<float>(vd.val[1]);
        dy[r][2] = common::cuda::Cast<float>(vd.val[2]);
        dy[r][3] = common::cuda::Cast<float>(vd.val[3]);
      }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float d = dy[r][s];
        if (r > 0) {
          if (s > 0) acc[0] = fmaf(d, x[r - 1][s - 1], acc[0]);
          acc[1] = fmaf(d, x[r - 1][s], acc[1]);
          if (s < 3) acc[2] = fmaf(d, x[r - 1][s + 1], acc[2]);
        }
        if (s > 0) acc[3] = fmaf(d, x[r][s - 1], acc[3]);
        acc[4] = fmaf(d, x[r][s], acc[4]);
        if (s < 3) acc[5] = fmaf(d, x[r][s + 1], acc[5]);
        if (r < 3) {
          if (s > 0) acc[6] = fmaf(d, x[r + 1][s - 1], acc[6]);
          acc[7] = fmaf(d, x[r + 1][s], acc[7]);
          if (s < 3) acc[8] = fmaf(d, x[r + 1][s + 1], acc[8]);
        }
      }
    }
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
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

  if (tid < 9) {
    const float sum = warp_sums[0][tid] + warp_sums[1][tid] +
                      warp_sums[2][tid] + warp_sums[3][tid];
    if (blocks_per_c == 1) {
      direct_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TOut>(sum);
    } else {
      partial_ptr[(static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid] =
          sum;
    }
  }
}

template <typename TIn, typename TOut, bool FlipWeight>
__global__ void DepthwiseConv2d3x3S1P1Full32x32Kernel(
    const TIn *__restrict__ in_ptr, const TIn *__restrict__ w_ptr,
    const TIn *__restrict__ b_ptr, TOut *__restrict__ out_ptr, int32_t N,
    int32_t C) {
  __shared__ float smem[34][34];
  __shared__ float sw[9];

  const int32_t n = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (n >= N || c >= C) {
    return;
  }

  const int32_t tx = static_cast<int32_t>(threadIdx.x);
  const int32_t ty = static_cast<int32_t>(threadIdx.y);
  const int32_t tid = ty * 32 + tx;

  if (tid < 9) {
    const int kh = tid / 3;
    const int kw = tid - kh * 3;
    const int src_k = FlipWeight ? ((2 - kh) * 3 + (2 - kw)) : tid;
    sw[tid] =
        common::cuda::Cast<float>(w_ptr[static_cast<int64_t>(c) * 9 + src_k]);
  }
  if (tid < 34) {
    smem[0][tid] = 0.0f;
    smem[33][tid] = 0.0f;
  } else if (tid < 66) {
    const int row = tid - 33;
    smem[row][0] = 0.0f;
    smem[row][33] = 0.0f;
  }

  const int64_t nc_off = (static_cast<int64_t>(n) * C + c) * 1024;
  const TIn *in_nc = in_ptr + nc_off;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int y = ty + r * 8;
    smem[y + 1][tx + 1] = common::cuda::Cast<float>(in_nc[y * 32 + tx]);
  }
  __syncthreads();

  const float bias_val =
      (!FlipWeight && b_ptr) ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
  TOut *out_nc = out_ptr + nc_off;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int y = ty + r * 8;
    float acc = bias_val;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        acc = fmaf(smem[y + kh][tx + kw], sw[kh * 3 + kw], acc);
      }
    }
    out_nc[y * 32 + tx] = common::cuda::Cast<TOut>(acc);
  }
}

template <typename TIn, typename TOut, bool FlipWeight>
__global__ void DepthwiseConv2d3x3S1P1Full16x16Kernel(
    const TIn *__restrict__ in_ptr, const TIn *__restrict__ w_ptr,
    const TIn *__restrict__ b_ptr, TOut *__restrict__ out_ptr, int32_t N,
    int32_t C) {
  __shared__ float smem[18][18];
  __shared__ float sw[9];

  const int32_t n = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (n >= N || c >= C) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tx = tid & 15;
  const int32_t ty = tid >> 4;

  if (tid < 9) {
    const int kh = tid / 3;
    const int kw = tid - kh * 3;
    const int src_k = FlipWeight ? ((2 - kh) * 3 + (2 - kw)) : tid;
    sw[tid] =
        common::cuda::Cast<float>(w_ptr[static_cast<int64_t>(c) * 9 + src_k]);
  }
  if (tid < 18) {
    smem[0][tid] = 0.0f;
    smem[17][tid] = 0.0f;
  } else if (tid < 34) {
    const int row = tid - 17;
    smem[row][0] = 0.0f;
    smem[row][17] = 0.0f;
  }

  const int64_t nc_off = (static_cast<int64_t>(n) * C + c) * 256;
  smem[ty + 1][tx + 1] = common::cuda::Cast<float>(in_ptr[nc_off + tid]);
  __syncthreads();

  float acc =
      (!FlipWeight && b_ptr) ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
    for (int kw = 0; kw < 3; ++kw) {
      acc = fmaf(smem[ty + kh][tx + kw], sw[kh * 3 + kw], acc);
    }
  }
  out_ptr[nc_off + tid] = common::cuda::Cast<TOut>(acc);
}

template <int SIDE, typename TIn, typename TOut>
__global__ void DepthwiseConv2d3x3S1P1SharedBackwardWeightKernel(
    const TIn *__restrict__ x_ptr, const TIn *__restrict__ dy_ptr,
    float *__restrict__ partial_ptr, TOut *__restrict__ direct_dw_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c) {
  static_assert(SIDE == 32 || SIDE == 16 || SIDE == 8,
                "Supported SIDE values are 32, 16, 8");
  constexpr int kImgsPerIter = (SIDE == 8) ? 4 : 1;
  constexpr int kPad = SIDE + 2;
  constexpr int kHW = SIDE * SIDE;
  __shared__ float smem[kImgsPerIter][kPad][kPad];
  __shared__ float warp_sums[8][9];

  const int32_t bc = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  // Zero static halo borders once across all images in [n_start, n_end).
  for (int32_t img = 0; img < kImgsPerIter; ++img) {
    if (tid < kPad) {
      smem[img][0][tid] = 0.0f;
      smem[img][kPad - 1][tid] = 0.0f;
    } else if (tid < kPad + SIDE) {
      const int32_t row = tid - kPad + 1;
      smem[img][row][0] = 0.0f;
      smem[img][row][kPad - 1] = 0.0f;
    }
  }
  __syncthreads();

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (SIDE == 32) {
    const int32_t tx = tid & 31;
    const int32_t ty = tid >> 5;
    for (int32_t n = n_start; n < n_end; ++n) {
      const int64_t nc_off = (static_cast<int64_t>(n) * C + c) * kHW;
      const TIn *x_nc = x_ptr + nc_off;
      const TIn *dy_nc = dy_ptr + nc_off;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int32_t y = ty + r * 8;
        smem[0][y + 1][tx + 1] = common::cuda::Cast<float>(x_nc[y * 32 + tx]);
      }
      __syncthreads();
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int32_t y = ty + r * 8;
        const float dy = common::cuda::Cast<float>(dy_nc[y * 32 + tx]);
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            acc[kh * 3 + kw] =
                fmaf(dy, smem[0][y + kh][tx + kw], acc[kh * 3 + kw]);
          }
        }
      }
      __syncthreads();
    }
  } else if constexpr (SIDE == 16) {
    const int32_t tx = tid & 15;
    const int32_t ty = tid >> 4;
    for (int32_t n = n_start; n < n_end; ++n) {
      const int64_t nc_off = (static_cast<int64_t>(n) * C + c) * kHW;
      smem[0][ty + 1][tx + 1] = common::cuda::Cast<float>(x_ptr[nc_off + tid]);
      __syncthreads();
      const float dy = common::cuda::Cast<float>(dy_ptr[nc_off + tid]);
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
          acc[kh * 3 + kw] =
              fmaf(dy, smem[0][ty + kh][tx + kw], acc[kh * 3 + kw]);
        }
      }
      __syncthreads();
    }
  } else {
    const int32_t img = tid >> 6;
    const int32_t rem = tid & 63;
    const int32_t ty = rem >> 3;
    const int32_t tx = rem & 7;
    for (int32_t n0 = n_start; n0 < n_end; n0 += kImgsPerIter) {
      const int32_t n = n0 + img;
      const bool active = (n < n_end);
      const int64_t nc_off = (static_cast<int64_t>(n) * C + c) * kHW;
      smem[img][ty + 1][tx + 1] =
          active ? common::cuda::Cast<float>(x_ptr[nc_off + rem]) : 0.0f;
      __syncthreads();
      if (active) {
        const float dy = common::cuda::Cast<float>(dy_ptr[nc_off + rem]);
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            acc[kh * 3 + kw] =
                fmaf(dy, smem[img][ty + kh][tx + kw], acc[kh * 3 + kw]);
          }
        }
      }
      __syncthreads();
    }
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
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

  if (tid < 9) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sum += warp_sums[w][tid];
    }
    if (blocks_per_c == 1) {
      direct_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TOut>(sum);
    } else {
      partial_ptr[(static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid] =
          sum;
    }
  }
}

template <int SIDE, int IMGS_PER_BLK, typename TIn, typename TOut,
          bool FlipWeight>
__global__ void DepthwiseConv2d3x3S1P1SmallSharedKernel(
    const TIn *__restrict__ in_ptr, const TIn *__restrict__ w_ptr,
    const TIn *__restrict__ b_ptr, TOut *__restrict__ out_ptr, int32_t N,
    int32_t C) {
  constexpr int kPadSide = SIDE + 2;
  constexpr int kHW = SIDE * SIDE;
  constexpr int kTotalSmem = IMGS_PER_BLK * kPadSide * kPadSide;
  __shared__ float smem[IMGS_PER_BLK][kPadSide][kPadSide];
  __shared__ float sw[9];

  const int32_t c = static_cast<int32_t>(blockIdx.y);
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * IMGS_PER_BLK;
  if (c >= C || n_base >= N) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    const int kh = tid / 3;
    const int kw = tid - kh * 3;
    const int src_k = FlipWeight ? ((2 - kh) * 3 + (2 - kw)) : tid;
    sw[tid] =
        common::cuda::Cast<float>(w_ptr[static_cast<int64_t>(c) * 9 + src_k]);
  }
  for (int32_t s_idx = tid; s_idx < kTotalSmem; s_idx += 256) {
    const int32_t img = s_idx / (kPadSide * kPadSide);
    const int32_t rem = s_idx - img * (kPadSide * kPadSide);
    const int32_t sh = rem / kPadSide;
    const int32_t sw_i = rem - sh * kPadSide;
    const int32_t n = n_base + img;
    const int32_t ih = sh - 1;
    const int32_t iw = sw_i - 1;
    smem[img][sh][sw_i] =
        (n < N && static_cast<uint32_t>(ih) < static_cast<uint32_t>(SIDE) &&
         static_cast<uint32_t>(iw) < static_cast<uint32_t>(SIDE))
            ? common::cuda::Cast<float>(
                  in_ptr[(static_cast<int64_t>(n) * C + c) * kHW + ih * SIDE +
                         iw])
            : 0.0f;
  }
  __syncthreads();

  const int32_t img = tid / kHW;
  const int32_t rem = tid - img * kHW;
  const int32_t oh = rem / SIDE;
  const int32_t ow = rem - oh * SIDE;
  const int32_t n = n_base + img;
  if (n < N) {
    float acc =
        (!FlipWeight && b_ptr) ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        acc = fmaf(smem[img][oh + kh][ow + kw], sw[kh * 3 + kw], acc);
      }
    }
    out_ptr[(static_cast<int64_t>(n) * C + c) * kHW + rem] =
        common::cuda::Cast<TOut>(acc);
  }
}

template <int SIDE_IN, typename T>
__global__ void DepthwiseConv2d3x3S2P1SharedForwardKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ w_ptr,
    const T *__restrict__ b_ptr, T *__restrict__ y_ptr, int32_t N, int32_t C) {
  static_assert(SIDE_IN == 32 || SIDE_IN == 16 || SIDE_IN == 8,
                "Supported SIDE_IN values are 32, 16, 8");
  constexpr int kSideOut = SIDE_IN / 2;
  constexpr int kHWIn = SIDE_IN * SIDE_IN;
  constexpr int kHWOut = kSideOut * kSideOut;
  constexpr int kImgsPerBlk = 256 / kHWOut;
  constexpr int kPadH = SIDE_IN + 2;
  // Odd padded width eliminates 2-way shared-memory bank conflicts on stride-2.
  constexpr int kPadW = SIDE_IN + 3;
  __shared__ float smem[kImgsPerBlk][kPadH][kPadW];
  __shared__ float sw[9];

  const int32_t c = static_cast<int32_t>(blockIdx.y);
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kImgsPerBlk;
  if (c >= C || n_base >= N) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    sw[tid] =
        common::cuda::Cast<float>(w_ptr[static_cast<int64_t>(c) * 9 + tid]);
  }
  for (int32_t img = 0; img < kImgsPerBlk; ++img) {
    if (tid < kPadH) {
      smem[img][0][tid] = 0.0f;
      smem[img][kPadH - 1][tid] = 0.0f;
    } else if (tid < kPadH + SIDE_IN) {
      const int32_t row = tid - kPadH + 1;
      smem[img][row][0] = 0.0f;
      smem[img][row][kPadH - 1] = 0.0f;
    }
  }

  if constexpr (SIDE_IN == 32) {
    const int32_t tx = tid & 31;
    const int32_t ty = tid >> 5;
    const T *x_nc = x_ptr + (static_cast<int64_t>(n_base) * C + c) * kHWIn;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int32_t y = ty + r * 8;
      smem[0][y + 1][tx + 1] = common::cuda::Cast<float>(x_nc[y * 32 + tx]);
    }
  } else if constexpr (SIDE_IN == 16) {
    const int32_t img = tid >> 6;
    const int32_t rem = tid & 63;
    const int32_t tx = rem & 15;
    const int32_t ty = rem >> 4;
    const int32_t n = n_base + img;
    if (n < N) {
      const T *x_nc = x_ptr + (static_cast<int64_t>(n) * C + c) * kHWIn;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int32_t y = ty + r * 4;
        smem[img][y + 1][tx + 1] = common::cuda::Cast<float>(x_nc[y * 16 + tx]);
      }
    }
  } else {
    const int32_t img = tid >> 4;
    const int32_t rem = tid & 15;
    const int32_t tx = rem & 7;
    const int32_t ty = rem >> 3;
    const int32_t n = n_base + img;
    if (n < N) {
      const T *x_nc = x_ptr + (static_cast<int64_t>(n) * C + c) * kHWIn;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int32_t y = ty + r * 2;
        smem[img][y + 1][tx + 1] = common::cuda::Cast<float>(x_nc[y * 8 + tx]);
      }
    }
  }
  __syncthreads();

  const int32_t img = tid / kHWOut;
  const int32_t rem = tid - img * kHWOut;
  const int32_t oh = rem / kSideOut;
  const int32_t ow = rem - oh * kSideOut;
  const int32_t n = n_base + img;
  if (n < N) {
    float acc = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        acc = fmaf(smem[img][oh * 2 + kh][ow * 2 + kw], sw[kh * 3 + kw], acc);
      }
    }
    y_ptr[(static_cast<int64_t>(n) * C + c) * kHWOut + rem] =
        common::cuda::Cast<T>(acc);
  }
}

template <int SIDE_IN, typename T, bool UseLdcs = false>
__global__
__launch_bounds__(256) void DepthwiseConv2d3x3S2P1SharedForwardVecKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ w_ptr,
    const T *__restrict__ b_ptr, T *__restrict__ y_ptr, int32_t N, int32_t C) {
  static_assert(SIDE_IN == 32 || SIDE_IN == 16 || SIDE_IN == 8,
                "Supported SIDE_IN values are 32, 16, 8");
  constexpr int kSideOut = SIDE_IN / 2;
  constexpr int kHWIn = SIDE_IN * SIDE_IN;
  constexpr int kHWOut = kSideOut * kSideOut;
  constexpr int kSegsPerRow = kSideOut / 4;
  constexpr int kSegsPerImg = kSideOut * kSegsPerRow;
  constexpr int kImgsPerBlk = 256 / kSegsPerImg;
  constexpr int kPadH = SIDE_IN + 2;
  constexpr int kPadW = SIDE_IN + 3;
  constexpr int kLoadVec = 16 / sizeof(T);
  constexpr int kLoadVecsPerRow = SIDE_IN / kLoadVec;
  constexpr int kLoadVecsPerImg = kHWIn / kLoadVec;
  constexpr int kLoadIters = (kImgsPerBlk * kLoadVecsPerImg) / 256;
  using VecLoad = AlignedConvVec<T, kLoadVec>;
  using VecOut = AlignedConvVec<T, 4>;

  __shared__ float smem[kImgsPerBlk][kPadH][kPadW];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t n_base = static_cast<int32_t>(blockIdx.y) * kImgsPerBlk;
  if (c >= C || n_base >= N) {
    return;
  }

  const T *w_c = w_ptr + static_cast<int64_t>(c) * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);
  const float bias_val = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  constexpr int kBorderTB = kImgsPerBlk * kPadH;
  for (int32_t i = tid; i < kBorderTB; i += 256) {
    const int32_t im = i / kPadH;
    const int32_t col = i - im * kPadH;
    smem[im][0][col] = 0.0f;
    smem[im][kPadH - 1][col] = 0.0f;
  }
  constexpr int kBorderLR = kImgsPerBlk * SIDE_IN;
  for (int32_t i = tid; i < kBorderLR; i += 256) {
    const int32_t im = i / SIDE_IN;
    const int32_t row = (i - im * SIDE_IN) + 1;
    smem[im][row][0] = 0.0f;
    smem[im][row][SIDE_IN + 1] = 0.0f;
  }

#pragma unroll
  for (int r = 0; r < kLoadIters; ++r) {
    const int32_t vec_id = tid + r * 256;
    const int32_t im = vec_id / kLoadVecsPerImg;
    const int32_t rem = vec_id & (kLoadVecsPerImg - 1);
    const int32_t y = rem / kLoadVecsPerRow;
    const int32_t x0 = (rem & (kLoadVecsPerRow - 1)) * kLoadVec;
    const int32_t n = n_base + im;
    if (n < N) {
      const T *src =
          x_ptr + (static_cast<int64_t>(n) * C + c) * kHWIn + y * SIDE_IN + x0;
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(src);
        const __nv_bfloat162 *p =
            reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(p[k]);
          smem[im][y + 1][x0 + 1 + k * 2] = f.x;
          smem[im][y + 1][x0 + 2 + k * 2] = f.y;
        }
      } else {
        const VecLoad vx = LoadConvVec<UseLdcs, T, kLoadVec>(src);
#pragma unroll
        for (int k = 0; k < kLoadVec; ++k) {
          smem[im][y + 1][x0 + 1 + k] = common::cuda::Cast<float>(vx.val[k]);
        }
      }
    }
  }
  __syncthreads();

  const int32_t out_im = tid / kSegsPerImg;
  const int32_t n = n_base + out_im;
  if (n >= N) {
    return;
  }
  const int32_t out_rem = tid & (kSegsPerImg - 1);
  const int32_t oh = out_rem / kSegsPerRow;
  const int32_t seg = out_rem & (kSegsPerRow - 1);
  const int32_t ow0 = seg * 4;

  const float *r0 = &smem[out_im][oh * 2][ow0 * 2];
  const float *r1 = &smem[out_im][oh * 2 + 1][ow0 * 2];
  const float *r2 = &smem[out_im][oh * 2 + 2][ow0 * 2];
  float a0 = r0[0];
  float b0 = r1[0];
  float c0 = r2[0];
  float out_f[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a1 = r0[j * 2 + 1];
    const float a2 = r0[j * 2 + 2];
    const float b1 = r1[j * 2 + 1];
    const float b2 = r1[j * 2 + 2];
    const float c1 = r2[j * 2 + 1];
    const float c2 = r2[j * 2 + 2];
    float acc = bias_val;
    acc = fmaf(a0, w0, acc);
    acc = fmaf(a1, w1, acc);
    acc = fmaf(a2, w2, acc);
    acc = fmaf(b0, w3, acc);
    acc = fmaf(b1, w4, acc);
    acc = fmaf(b2, w5, acc);
    acc = fmaf(c0, w6, acc);
    acc = fmaf(c1, w7, acc);
    acc = fmaf(c2, w8, acc);
    out_f[j] = acc;
    a0 = a2;
    b0 = b2;
    c0 = c2;
  }

  T *dst =
      y_ptr + (static_cast<int64_t>(n) * C + c) * kHWOut + oh * kSideOut + ow0;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    __nv_bfloat162 vo[2];
    vo[0] = __float22bfloat162_rn(make_float2(out_f[0], out_f[1]));
    vo[1] = __float22bfloat162_rn(make_float2(out_f[2], out_f[3]));
    *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(vo);
  } else {
    VecOut vo;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      vo.val[j] = common::cuda::Cast<T>(out_f[j]);
    }
    *reinterpret_cast<VecOut *>(dst) = vo;
  }
}

template <int SIDE_IN, typename TIn, typename TOut, bool UseLdcs = false>
__global__ void DepthwiseConv2d3x3S2P1SharedBackwardWeightKernel(
    const TIn *__restrict__ x_ptr, const TIn *__restrict__ dy_ptr,
    float *__restrict__ partial_ptr, TOut *__restrict__ direct_dw_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c) {
  static_assert(SIDE_IN == 32 || SIDE_IN == 16 || SIDE_IN == 8,
                "Supported SIDE_IN values are 32, 16, 8");
  constexpr int kSideOut = SIDE_IN / 2;
  constexpr int kHWIn = SIDE_IN * SIDE_IN;
  constexpr int kHWOut = kSideOut * kSideOut;
  constexpr int kImgsPerIter = 256 / kHWOut;
  constexpr int kPadH = SIDE_IN + 2;
  // Odd padded width eliminates 2-way shared-memory bank conflicts on stride-2.
  constexpr int kPadW = SIDE_IN + 3;
  __shared__ float smem[kImgsPerIter][kPadH][kPadW];
  __shared__ float warp_sums[8][9];

  const int32_t bc = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  for (int32_t img = 0; img < kImgsPerIter; ++img) {
    if (tid < kPadH) {
      smem[img][0][tid] = 0.0f;
      smem[img][kPadH - 1][tid] = 0.0f;
    } else if (tid < kPadH + SIDE_IN) {
      const int32_t row = tid - kPadH + 1;
      smem[img][row][0] = 0.0f;
      smem[img][row][kPadH - 1] = 0.0f;
    }
  }
  __syncthreads();

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (SIDE_IN == 32) {
    const int32_t tx = tid & 31;
    const int32_t ty = tid >> 5;
    const int32_t oh = tid >> 4;
    const int32_t ow = tid & 15;
    for (int32_t n = n_start; n < n_end; ++n) {
      const TIn *x_nc = x_ptr + (static_cast<int64_t>(n) * C + c) * kHWIn;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int32_t y = ty + r * 8;
        smem[0][y + 1][tx + 1] = common::cuda::Cast<float>(
            LoadConvElem<UseLdcs>(x_nc + y * 32 + tx));
      }
      __syncthreads();
      const float dy = common::cuda::Cast<float>(LoadConvElem<UseLdcs>(
          dy_ptr + (static_cast<int64_t>(n) * C + c) * kHWOut + tid));
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
          acc[kh * 3 + kw] =
              fmaf(dy, smem[0][oh * 2 + kh][ow * 2 + kw], acc[kh * 3 + kw]);
        }
      }
      __syncthreads();
    }
  } else if constexpr (SIDE_IN == 16) {
    const int32_t img = tid >> 6;
    const int32_t rem = tid & 63;
    const int32_t tx = rem & 15;
    const int32_t ty = rem >> 4;
    const int32_t oh = rem >> 3;
    const int32_t ow = rem & 7;
    for (int32_t n0 = n_start; n0 < n_end; n0 += kImgsPerIter) {
      const int32_t n = n0 + img;
      const bool active = (n < n_end);
      if (active) {
        const TIn *x_nc = x_ptr + (static_cast<int64_t>(n) * C + c) * kHWIn;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int32_t y = ty + r * 4;
          smem[img][y + 1][tx + 1] =
              common::cuda::Cast<float>(x_nc[y * 16 + tx]);
        }
      }
      __syncthreads();
      if (active) {
        const float dy = common::cuda::Cast<float>(
            dy_ptr[(static_cast<int64_t>(n) * C + c) * kHWOut + rem]);
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            acc[kh * 3 + kw] =
                fmaf(dy, smem[img][oh * 2 + kh][ow * 2 + kw], acc[kh * 3 + kw]);
          }
        }
      }
      __syncthreads();
    }
  } else {
    const int32_t img = tid >> 4;
    const int32_t rem = tid & 15;
    const int32_t tx = rem & 7;
    const int32_t ty = rem >> 3;
    const int32_t oh = rem >> 2;
    const int32_t ow = rem & 3;
    for (int32_t n0 = n_start; n0 < n_end; n0 += kImgsPerIter) {
      const int32_t n = n0 + img;
      const bool active = (n < n_end);
      if (active) {
        const TIn *x_nc = x_ptr + (static_cast<int64_t>(n) * C + c) * kHWIn;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int32_t y = ty + r * 2;
          smem[img][y + 1][tx + 1] =
              common::cuda::Cast<float>(x_nc[y * 8 + tx]);
        }
      }
      __syncthreads();
      if (active) {
        const float dy = common::cuda::Cast<float>(
            dy_ptr[(static_cast<int64_t>(n) * C + c) * kHWOut + rem]);
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            acc[kh * 3 + kw] =
                fmaf(dy, smem[img][oh * 2 + kh][ow * 2 + kw], acc[kh * 3 + kw]);
          }
        }
      }
      __syncthreads();
    }
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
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

  if (tid < 9) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sum += warp_sums[w][tid];
    }
    if (blocks_per_c == 1) {
      direct_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TOut>(sum);
    } else {
      partial_ptr[(static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid] =
          sum;
    }
  }
}

template <int SIDE_IN, typename TIn, typename TOut, bool UseLdcs = false>
__global__
__launch_bounds__(256) void DepthwiseConv2d3x3S2P1SharedBackwardWeightVecKernel(
    const TIn *__restrict__ x_ptr, const TIn *__restrict__ dy_ptr,
    float *__restrict__ partial_ptr, TOut *__restrict__ direct_dw_ptr,
    int32_t N, int32_t C, int32_t blocks_per_c) {
  static_assert(SIDE_IN == 32 || SIDE_IN == 16 || SIDE_IN == 8,
                "Supported SIDE_IN values are 32, 16, 8");
  constexpr int kSideOut = SIDE_IN / 2;
  constexpr int kHWIn = SIDE_IN * SIDE_IN;
  constexpr int kHWOut = kSideOut * kSideOut;
  constexpr int kSegsPerRow = kSideOut / 4;
  constexpr int kSegsPerImg = kSideOut * kSegsPerRow;
  constexpr int kImgsPerIter = 256 / kSegsPerImg;
  constexpr int kPadH = SIDE_IN + 2;
  // Odd padded width eliminates shared-memory bank conflicts on stride-2 reads.
  constexpr int kPadW = SIDE_IN + 3;
  constexpr int kLoadVec = 16 / sizeof(TIn);
  constexpr int kLoadVecsPerRow = SIDE_IN / kLoadVec;
  constexpr int kLoadVecsPerImg = kHWIn / kLoadVec;
  constexpr int kLoadIters = (kImgsPerIter * kLoadVecsPerImg) / 256;
  using VecLoad = AlignedConvVec<TIn, kLoadVec>;
  using VecDy = AlignedConvVec<TIn, 4>;

  __shared__ float smem[kImgsPerIter][kPadH][kPadW];
  __shared__ float warp_sums[8][9];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t bc = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const int32_t n_start = (N * bc) / blocks_per_c;
  const int32_t n_end = (N * (bc + 1)) / blocks_per_c;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  constexpr int kBorderTB = kImgsPerIter * kPadH;
  for (int32_t i = tid; i < kBorderTB; i += 256) {
    const int32_t im = i / kPadH;
    const int32_t col = i - im * kPadH;
    smem[im][0][col] = 0.0f;
    smem[im][kPadH - 1][col] = 0.0f;
  }
  constexpr int kBorderLR = kImgsPerIter * SIDE_IN;
  for (int32_t i = tid; i < kBorderLR; i += 256) {
    const int32_t im = i / SIDE_IN;
    const int32_t row = (i - im * SIDE_IN) + 1;
    smem[im][row][0] = 0.0f;
    smem[im][row][SIDE_IN + 1] = 0.0f;
  }
  __syncthreads();

  const int32_t out_im = tid / kSegsPerImg;
  const int32_t out_rem = tid & (kSegsPerImg - 1);
  const int32_t oh = out_rem / kSegsPerRow;
  const int32_t seg = out_rem & (kSegsPerRow - 1);
  const int32_t ow0 = seg * 4;

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t n0 = n_start; n0 < n_end; n0 += kImgsPerIter) {
#pragma unroll
    for (int r = 0; r < kLoadIters; ++r) {
      const int32_t vec_id = tid + r * 256;
      const int32_t im = vec_id / kLoadVecsPerImg;
      const int32_t rem = vec_id & (kLoadVecsPerImg - 1);
      const int32_t y = rem / kLoadVecsPerRow;
      const int32_t x0 = (rem & (kLoadVecsPerRow - 1)) * kLoadVec;
      const int32_t n = n0 + im;
      if (n < n_end) {
        const TIn *src = x_ptr + (static_cast<int64_t>(n) * C + c) * kHWIn +
                         y * SIDE_IN + x0;
        if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
          const uint4 raw = *reinterpret_cast<const uint4 *>(src);
          const __nv_bfloat162 *p =
              reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(p[k]);
            smem[im][y + 1][x0 + 1 + k * 2] = f.x;
            smem[im][y + 1][x0 + 2 + k * 2] = f.y;
          }
        } else {
          const VecLoad vx = LoadConvVec<UseLdcs, TIn, kLoadVec>(src);
#pragma unroll
          for (int k = 0; k < kLoadVec; ++k) {
            smem[im][y + 1][x0 + 1 + k] = common::cuda::Cast<float>(vx.val[k]);
          }
        }
      }
    }
    const int32_t n = n0 + out_im;
    VecDy vdy{};
    if (n < n_end) {
      vdy = LoadConvVec<UseLdcs, TIn, 4>(
          dy_ptr + (static_cast<int64_t>(n) * C + c) * kHWOut + oh * kSideOut +
          ow0);
    }
    __syncthreads();

    if (n < n_end) {
      float dyf[4];
      if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
        const __nv_bfloat162 *pd =
            reinterpret_cast<const __nv_bfloat162 *>(&vdy);
        const float2 f0 = __bfloat1622float2(pd[0]);
        const float2 f1 = __bfloat1622float2(pd[1]);
        dyf[0] = f0.x;
        dyf[1] = f0.y;
        dyf[2] = f1.x;
        dyf[3] = f1.y;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dyf[j] = common::cuda::Cast<float>(vdy.val[j]);
        }
      }
      const float *r0 = &smem[out_im][oh * 2][ow0 * 2];
      const float *r1 = &smem[out_im][oh * 2 + 1][ow0 * 2];
      const float *r2 = &smem[out_im][oh * 2 + 2][ow0 * 2];
      float a0 = r0[0];
      float b0 = r1[0];
      float c0 = r2[0];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float dy = dyf[j];
        const float a1 = r0[j * 2 + 1];
        const float a2 = r0[j * 2 + 2];
        const float b1 = r1[j * 2 + 1];
        const float b2 = r1[j * 2 + 2];
        const float c1 = r2[j * 2 + 1];
        const float c2 = r2[j * 2 + 2];
        acc[0] = fmaf(dy, a0, acc[0]);
        acc[1] = fmaf(dy, a1, acc[1]);
        acc[2] = fmaf(dy, a2, acc[2]);
        acc[3] = fmaf(dy, b0, acc[3]);
        acc[4] = fmaf(dy, b1, acc[4]);
        acc[5] = fmaf(dy, b2, acc[5]);
        acc[6] = fmaf(dy, c0, acc[6]);
        acc[7] = fmaf(dy, c1, acc[7]);
        acc[8] = fmaf(dy, c2, acc[8]);
        a0 = a2;
        b0 = b2;
        c0 = c2;
      }
    }
    if (n0 + kImgsPerIter < n_end) {
      __syncthreads();
    }
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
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

  if (tid < 9) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sum += warp_sums[w][tid];
    }
    if (blocks_per_c == 1) {
      direct_dw_ptr[static_cast<int64_t>(c) * 9 + tid] =
          common::cuda::Cast<TOut>(sum);
    } else {
      partial_ptr[(static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + tid] =
          sum;
    }
  }
}

template <int SIDE_IN, typename TIn, typename TOut>
__global__ void DepthwiseConv2d3x3S2P1BackwardInputSharedKernel(
    const TIn *__restrict__ w_ptr, const TIn *__restrict__ dy_ptr,
    TOut *__restrict__ dx_ptr, int32_t N, int32_t C) {
  static_assert(SIDE_IN == 32 || SIDE_IN == 16 || SIDE_IN == 8,
                "Supported SIDE_IN values are 32, 16, 8");
  constexpr int kSideOut = SIDE_IN / 2;
  constexpr int kHWIn = SIDE_IN * SIDE_IN;
  constexpr int kHWOut = kSideOut * kSideOut;
  constexpr int kOutStep = (sizeof(TOut) == 2 && SIDE_IN >= 16) ? 4 : 2;
  constexpr int kStoreVec = kOutStep * 2;
  constexpr int kRowSteps = kSideOut / kOutStep;
  constexpr int kStepsPerImg = kSideOut * kRowSteps;
  constexpr int kImgsPerBlk = 256 / kStepsPerImg;
  constexpr int kPadH = kSideOut + 1;
  constexpr int kPadW = kSideOut + 1;
  constexpr int kLoadVec = (SIDE_IN == 8 && sizeof(TIn) == 2)
                               ? 4
                               : static_cast<int>(16 / sizeof(TIn));
  constexpr int kLoadVecsPerRow = kSideOut / kLoadVec;
  constexpr int kLoadVecsPerImg = kHWOut / kLoadVec;
  constexpr int kTotalLoadVecs = kImgsPerBlk * kLoadVecsPerImg;
  using VecLoad = AlignedConvVec<TIn, kLoadVec>;
  using VecStore = AlignedConvVec<TOut, kStoreVec>;

  __shared__ float smem[kImgsPerBlk][kPadH][kPadW];
  __shared__ float sw[9];

  const int32_t c = static_cast<int32_t>(blockIdx.x);
  const int32_t n_base = static_cast<int32_t>(blockIdx.y) * kImgsPerBlk;
  if (c >= C || n_base >= N) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 9) {
    sw[tid] =
        common::cuda::Cast<float>(w_ptr[static_cast<int64_t>(c) * 9 + tid]);
  }
  constexpr int kBorderB = kImgsPerBlk * kPadW;
  for (int32_t i = tid; i < kBorderB; i += 256) {
    const int32_t im = i / kPadW;
    const int32_t col = i - im * kPadW;
    smem[im][kSideOut][col] = 0.0f;
  }
  constexpr int kBorderR = kImgsPerBlk * kSideOut;
  for (int32_t i = tid; i < kBorderR; i += 256) {
    const int32_t im = i / kSideOut;
    const int32_t row = i - im * kSideOut;
    smem[im][row][kSideOut] = 0.0f;
  }

  for (int32_t vec_id = tid; vec_id < kTotalLoadVecs; vec_id += 256) {
    const int32_t im = vec_id / kLoadVecsPerImg;
    const int32_t rem = vec_id & (kLoadVecsPerImg - 1);
    const int32_t y = rem / kLoadVecsPerRow;
    const int32_t x0 = (rem & (kLoadVecsPerRow - 1)) * kLoadVec;
    const int32_t n = n_base + im;
    if (n < N) {
      const TIn *src = dy_ptr + (static_cast<int64_t>(n) * C + c) * kHWOut +
                       y * kSideOut + x0;
      const VecLoad v = *reinterpret_cast<const VecLoad *>(src);
#pragma unroll
      for (int k = 0; k < kLoadVec; ++k) {
        smem[im][y][x0 + k] = common::cuda::Cast<float>(v.val[k]);
      }
    }
  }
  __syncthreads();

  const int32_t im = tid / kStepsPerImg;
  const int32_t n = n_base + im;
  if (n >= N) {
    return;
  }
  const int32_t rem = tid & (kStepsPerImg - 1);
  const int32_t oh = rem / kRowSteps;
  const int32_t ow0 = (rem & (kRowSteps - 1)) * kOutStep;

  const float w0 = sw[0];
  const float w1 = sw[1];
  const float w2 = sw[2];
  const float w3 = sw[3];
  const float w4 = sw[4];
  const float w5 = sw[5];
  const float w6 = sw[6];
  const float w7 = sw[7];
  const float w8 = sw[8];

  const float *row0_dy = &smem[im][oh][ow0];
  const float *row1_dy = &smem[im][oh + 1][ow0];
  float dy00 = row0_dy[0];
  float dy10 = row1_dy[0];
  VecStore out0;
  VecStore out1;
#pragma unroll
  for (int j = 0; j < kOutStep; ++j) {
    const float dy01 = row0_dy[j + 1];
    const float dy11 = row1_dy[j + 1];
    out0.val[j * 2] = common::cuda::Cast<TOut>(dy00 * w4);
    out0.val[j * 2 + 1] = common::cuda::Cast<TOut>(fmaf(dy00, w5, dy01 * w3));
    out1.val[j * 2] = common::cuda::Cast<TOut>(fmaf(dy00, w7, dy10 * w1));
    out1.val[j * 2 + 1] = common::cuda::Cast<TOut>(
        fmaf(dy00, w8, fmaf(dy01, w6, fmaf(dy10, w2, dy11 * w0))));
    dy00 = dy01;
    dy10 = dy11;
  }

  TOut *dx_nc = dx_ptr + (static_cast<int64_t>(n) * C + c) * kHWIn;
  TOut *dst0 = dx_nc + (oh * 2) * SIDE_IN + (ow0 * 2);
  *reinterpret_cast<VecStore *>(dst0) = out0;
  *reinterpret_cast<VecStore *>(dst0 + SIDE_IN) = out1;
}

template <typename TIn, typename TOut>
__global__ void DepthwiseConv2d3x3S2P1BackwardInputFastKernel(
    const TIn *__restrict__ w_ptr, const TIn *__restrict__ dy_ptr,
    TOut *__restrict__ dx_ptr, int32_t N, int32_t C, int32_t H_out,
    FastDivMod w_out_div, FastDivMod hw_out_div) {
  using Vec2 = AlignedConvVec<TOut, 2>;
  const int32_t W_out = w_out_div.d;
  const int32_t HW_out = hw_out_div.d;
  const int32_t W_in = W_out * 2;
  const int32_t HW_in = H_out * 2 * W_in;
  const int32_t M_out = N * HW_out;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  const bool vec_ok =
      (reinterpret_cast<uintptr_t>(dx_ptr) & (sizeof(Vec2) - 1)) == 0ULL;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const TIn *w_c = w_ptr + static_cast<int64_t>(c) * 9;
    const float w0 = common::cuda::Cast<float>(w_c[0]);
    const float w1 = common::cuda::Cast<float>(w_c[1]);
    const float w2 = common::cuda::Cast<float>(w_c[2]);
    const float w3 = common::cuda::Cast<float>(w_c[3]);
    const float w4 = common::cuda::Cast<float>(w_c[4]);
    const float w5 = common::cuda::Cast<float>(w_c[5]);
    const float w6 = common::cuda::Cast<float>(w_c[6]);
    const float w7 = common::cuda::Cast<float>(w_c[7]);
    const float w8 = common::cuda::Cast<float>(w_c[8]);

    for (int32_t col = col0; col < M_out; col += col_stride) {
      int32_t n, hw, oh, ow;
      hw_out_div.DivMod(col, n, hw);
      w_out_div.DivMod(hw, oh, ow);

      const TIn *dy_nc = dy_ptr + (static_cast<int64_t>(n) * C + c) * HW_out;
      const bool has_r = (ow + 1 < W_out);
      const bool has_d = (oh + 1 < H_out);
      const float dy00 = common::cuda::Cast<float>(dy_nc[hw]);
      const float dy01 =
          has_r ? common::cuda::Cast<float>(dy_nc[hw + 1]) : 0.0f;
      const float dy10 =
          has_d ? common::cuda::Cast<float>(dy_nc[hw + W_out]) : 0.0f;
      const float dy11 = (has_d && has_r)
                             ? common::cuda::Cast<float>(dy_nc[hw + W_out + 1])
                             : 0.0f;

      const TOut dx00 = common::cuda::Cast<TOut>(dy00 * w4);
      const TOut dx01 = common::cuda::Cast<TOut>(fmaf(dy00, w5, dy01 * w3));
      const TOut dx10 = common::cuda::Cast<TOut>(fmaf(dy00, w7, dy10 * w1));
      const TOut dx11 = common::cuda::Cast<TOut>(
          fmaf(dy00, w8, fmaf(dy01, w6, fmaf(dy10, w2, dy11 * w0))));

      TOut *dx_nc = dx_ptr + (static_cast<int64_t>(n) * C + c) * HW_in;
      TOut *row0 = dx_nc + (oh * 2) * W_in + (ow * 2);
      TOut *row1 = row0 + W_in;
      if (vec_ok) {
        *reinterpret_cast<Vec2 *>(row0) = Vec2{{dx00, dx01}};
        *reinterpret_cast<Vec2 *>(row1) = Vec2{{dx10, dx11}};
      } else {
        row0[0] = dx00;
        row0[1] = dx01;
        row1[0] = dx10;
        row1[1] = dx11;
      }
    }
  }
}

template <typename T>
__global__ void DepthwiseConv2d3x3ForwardKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ w_ptr,
    const T *__restrict__ b_ptr, T *__restrict__ y_ptr, int32_t N, int32_t C,
    int32_t H_in, int32_t W_in, int32_t H_out, FastDivMod w_out_div,
    FastDivMod hw_out_div, int32_t sH, int32_t sW, int32_t pH, int32_t pW) {
  const int32_t HW_in = H_in * W_in;
  const int32_t HW_out = hw_out_div.d;
  const int32_t M = N * HW_out;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const T *w_c = w_ptr + static_cast<int64_t>(c) * 9;
    float w0[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      w0[i] = common::cuda::Cast<float>(w_c[i]);
    }
    const float bias_val = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;

    for (int32_t col = col0; col < M; col += col_stride) {
      int32_t n, hw, oh, ow;
      hw_out_div.DivMod(col, n, hw);
      w_out_div.DivMod(hw, oh, ow);

      const T *x_nc = x_ptr + (static_cast<int64_t>(n) * C + c) * HW_in;
      const int32_t ih0 = oh * sH - pH;
      const int32_t iw0 = ow * sW - pW;
      float acc = bias_val;
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
        const int32_t ih = ih0 + kh;
        if (static_cast<uint32_t>(ih) < static_cast<uint32_t>(H_in)) {
          const T *x_row = x_nc + ih * W_in;
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            const int32_t iw = iw0 + kw;
            if (static_cast<uint32_t>(iw) < static_cast<uint32_t>(W_in)) {
              acc = fmaf(common::cuda::Cast<float>(x_row[iw]), w0[kh * 3 + kw],
                         acc);
            }
          }
        }
      }
      y_ptr[(static_cast<int64_t>(n) * C + c) * HW_out + hw] =
          common::cuda::Cast<T>(acc);
    }
  }
}

template <int BLOCK_SIZE, typename TIn, typename TOut>
__global__ void DepthwiseConv2d3x3BackwardWeightPartialKernel(
    const TIn *__restrict__ x_ptr, const TIn *__restrict__ dy_ptr,
    float *__restrict__ partial_ptr, TOut *__restrict__ direct_dw_ptr,
    int32_t N, int32_t C, int32_t H_in, int32_t W_in, FastDivMod w_out_div,
    FastDivMod hw_out_div, int32_t sH, int32_t sW, int32_t pH, int32_t pW,
    int32_t blocks_per_c) {
  constexpr int kNumWarps = BLOCK_SIZE / 32;
  __shared__ float warp_sums[kNumWarps][9];

  const int32_t bc = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C || bc >= blocks_per_c) {
    return;
  }

  const int32_t HW_in = H_in * W_in;
  const int32_t HW_out = hw_out_div.d;
  const int32_t M = N * HW_out;
  const int32_t chunk_start =
      static_cast<int32_t>((static_cast<int64_t>(M) * bc) / blocks_per_c);
  const int32_t chunk_end =
      static_cast<int32_t>((static_cast<int64_t>(M) * (bc + 1)) / blocks_per_c);

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t m = chunk_start + threadIdx.x; m < chunk_end; m += BLOCK_SIZE) {
    int32_t n, hw, oh, ow;
    hw_out_div.DivMod(m, n, hw);
    w_out_div.DivMod(hw, oh, ow);
    const float dy = common::cuda::Cast<float>(
        dy_ptr[(static_cast<int64_t>(n) * C + c) * HW_out + hw]);
    const TIn *x_nc = x_ptr + (static_cast<int64_t>(n) * C + c) * HW_in;
    const int32_t ih0 = oh * sH - pH;
    const int32_t iw0 = ow * sW - pW;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      const int32_t ih = ih0 + kh;
      if (static_cast<uint32_t>(ih) < static_cast<uint32_t>(H_in)) {
        const TIn *x_row = x_nc + ih * W_in;
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
          const int32_t iw = iw0 + kw;
          if (static_cast<uint32_t>(iw) < static_cast<uint32_t>(W_in)) {
            acc[kh * 3 + kw] = fmaf(dy, common::cuda::Cast<float>(x_row[iw]),
                                    acc[kh * 3 + kw]);
          }
        }
      }
    }
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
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

  if (threadIdx.x < 9) {
    const int k = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      sum += warp_sums[w][k];
    }
    if (blocks_per_c == 1) {
      direct_dw_ptr[static_cast<int64_t>(c) * 9 + k] =
          common::cuda::Cast<TOut>(sum);
    } else {
      partial_ptr[(static_cast<int64_t>(c) * blocks_per_c + bc) * 9 + k] = sum;
    }
  }
}

template <typename TOut>
__global__ void DepthwiseConv2d3x3BackwardWeightFinalizeKernel(
    const float *__restrict__ partial_ptr, TOut *__restrict__ dw_ptr, int32_t C,
    int32_t blocks_per_c) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                      static_cast<int32_t>(threadIdx.x);
  if (idx >= C * 9) {
    return;
  }
  const int32_t c = idx / 9;
  const int32_t k = idx - c * 9;
  const float *base =
      partial_ptr + static_cast<int64_t>(c) * blocks_per_c * 9 + k;
  float sum = 0.0f;
  for (int32_t bc = 0; bc < blocks_per_c; ++bc) {
    sum += base[static_cast<int64_t>(bc) * 9];
  }
  dw_ptr[idx] = common::cuda::Cast<TOut>(sum);
}

int64_t ComputeConvOutputDim(int64_t in_size, int64_t kernel_size,
                             int64_t stride, int64_t padding,
                             int64_t dilation) {
  const int64_t out_size =
      (in_size + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
  CHECK_GT(out_size, 0) << "Conv2d output spatial dimension must be positive";
  return out_size;
}

template <typename T>
__global__ void AddBiasNCHWKernel(T *__restrict__ out_ptr,
                                  const T *__restrict__ bias_ptr, int64_t N,
                                  int64_t C_out, int64_t HW_out) {
  const int64_t total = N * C_out * HW_out;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t c = (idx / HW_out) % C_out;
    const float sum = common::cuda::Cast<float>(out_ptr[idx]) +
                      common::cuda::Cast<float>(bias_ptr[c]);
    out_ptr[idx] = common::cuda::Cast<T>(sum);
  }
}

template <typename T>
__global__ void PermuteBCHWtoCBHWKernel(const T *__restrict__ src,
                                        T *__restrict__ dst, int32_t B,
                                        int32_t C, FastDivMod hw_div) {
  const int32_t HW = hw_div.d;
  const int32_t M = B * HW;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    T *dst_c = dst + static_cast<int64_t>(c) * M;
    for (int32_t col = col0; col < M; col += col_stride) {
      int32_t b, hw;
      hw_div.DivMod(col, b, hw);
      dst_c[col] = src[(static_cast<int64_t>(b) * C + c) * HW + hw];
    }
  }
}

inline bool UsePermuteTiled() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINITRAIN_PERMUTE_TILED");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

template <typename T, int VecSize, int HW_V, int TILE, bool ToCBHW,
          bool Accum = false>
__global__ __launch_bounds__(256) void PermuteTiledVecKernel(
    const T *__restrict__ src, const T *__restrict__ bias_ptr,
    T *__restrict__ dst, int32_t B, int32_t C) {
  static_assert((HW_V & (HW_V - 1)) == 0 && (TILE & (TILE - 1)) == 0,
                "HW_V and TILE must be powers of 2");
  using VecT = AlignedConvVec<T, VecSize>;
  constexpr int kTotal = TILE * TILE * HW_V;
  constexpr int kIters = kTotal / 256;
  constexpr int kHwShift = (HW_V == 2) ? 1 : (HW_V == 4 ? 2 : 3);
  constexpr int kTileShift = (TILE == 16) ? 4 : 3;
  __shared__ VecT smem[TILE][TILE + 1][HW_V];

  const int32_t b0 = static_cast<int32_t>(blockIdx.x) * TILE;
  const int32_t c0 = static_cast<int32_t>(blockIdx.y) * TILE;
  if (b0 >= B || c0 >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const VecT *src_v = reinterpret_cast<const VecT *>(src);
  VecT *dst_v = reinterpret_cast<VecT *>(dst);

  if constexpr (ToCBHW) {
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int32_t idx = tid + it * 256;
      const int32_t lhw = idx & (HW_V - 1);
      const int32_t t_idx = idx >> kHwShift;
      const int32_t lc = t_idx & (TILE - 1);
      const int32_t lb = t_idx >> kTileShift;
      const int32_t b = b0 + lb;
      const int32_t c = c0 + lc;
      if (b < B && c < C) {
        smem[lb][lc][lhw] =
            src_v[(static_cast<int64_t>(b) * C + c) * HW_V + lhw];
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int32_t idx = tid + it * 256;
      const int32_t lhw = idx & (HW_V - 1);
      const int32_t t_idx = idx >> kHwShift;
      const int32_t lb = t_idx & (TILE - 1);
      const int32_t lc = t_idx >> kTileShift;
      const int32_t b = b0 + lb;
      const int32_t c = c0 + lc;
      if (b < B && c < C) {
        dst_v[(static_cast<int64_t>(c) * B + b) * HW_V + lhw] =
            smem[lb][lc][lhw];
      }
    }
  } else {
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int32_t idx = tid + it * 256;
      const int32_t lhw = idx & (HW_V - 1);
      const int32_t t_idx = idx >> kHwShift;
      const int32_t lb = t_idx & (TILE - 1);
      const int32_t lc = t_idx >> kTileShift;
      const int32_t b = b0 + lb;
      const int32_t c = c0 + lc;
      if (b < B && c < C) {
        smem[lc][lb][lhw] =
            src_v[(static_cast<int64_t>(c) * B + b) * HW_V + lhw];
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int32_t idx = tid + it * 256;
      const int32_t lhw = idx & (HW_V - 1);
      const int32_t t_idx = idx >> kHwShift;
      const int32_t lc = t_idx & (TILE - 1);
      const int32_t lb = t_idx >> kTileShift;
      const int32_t b = b0 + lb;
      const int32_t c = c0 + lc;
      if (b < B && c < C) {
        VecT v = smem[lc][lb][lhw];
        if (bias_ptr != nullptr) {
          const float b_val = common::cuda::Cast<float>(bias_ptr[c]);
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            v.val[i] = common::cuda::Cast<T>(
                common::cuda::Cast<float>(v.val[i]) + b_val);
          }
        }
        const int64_t dst_off = (static_cast<int64_t>(b) * C + c) * HW_V + lhw;
        if constexpr (Accum) {
          v = AddConvVec<T, VecSize>(dst_v[dst_off], v);
        }
        dst_v[dst_off] = v;
      }
    }
  }
}

template <typename T, int VecSize>
__global__ __launch_bounds__(256) void PermuteBCHWtoCBHWVecKernel(
    const T *__restrict__ src, T *__restrict__ dst, int32_t B, int32_t C,
    FastDivMod hw_v_div, int32_t hw_v_shift) {
  using VecT = AlignedConvVec<T, VecSize>;
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = B * HW_v;
  const VecT *src_v = reinterpret_cast<const VecT *>(src);
  VecT *dst_v = reinterpret_cast<VecT *>(dst);
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    VecT *dst_c = dst_v + static_cast<int64_t>(c) * M_v;
    for (int32_t col = col0; col < M_v; col += col_stride) {
      int32_t b, hw_v;
      if (hw_v_shift >= 0) {
        b = col >> hw_v_shift;
        hw_v = col & ((1 << hw_v_shift) - 1);
      } else {
        hw_v_div.DivMod(col, b, hw_v);
      }
      dst_c[col] = src_v[(static_cast<int64_t>(b) * C + c) * HW_v + hw_v];
    }
  }
}

template <typename T, bool Accum = false>
__global__ void PermuteCBHWtoBCHWKernel(const T *__restrict__ src,
                                        const T *__restrict__ bias_ptr,
                                        T *__restrict__ dst, int32_t B,
                                        int32_t C, FastDivMod hw_div) {
  const int32_t HW = hw_div.d;
  const int32_t M = B * HW;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const T *src_c = src + static_cast<int64_t>(c) * M;
    const float b_val =
        bias_ptr ? common::cuda::Cast<float>(bias_ptr[c]) : 0.0f;
    for (int32_t col = col0; col < M; col += col_stride) {
      int32_t b, hw;
      hw_div.DivMod(col, b, hw);
      const int64_t dst_idx = (static_cast<int64_t>(b) * C + c) * HW + hw;
      T val = bias_ptr ? common::cuda::Cast<T>(
                             common::cuda::Cast<float>(src_c[col]) + b_val)
                       : src_c[col];
      if constexpr (Accum) {
        val = AddConvElem(dst[dst_idx], val);
      }
      dst[dst_idx] = val;
    }
  }
}

template <typename T, int VecSize, bool Accum = false>
__global__ __launch_bounds__(256) void PermuteCBHWtoBCHWVecKernel(
    const T *__restrict__ src, const T *__restrict__ bias_ptr,
    T *__restrict__ dst, int32_t B, int32_t C, FastDivMod hw_v_div,
    int32_t hw_v_shift) {
  using VecT = AlignedConvVec<T, VecSize>;
  const int32_t HW_v = hw_v_div.d;
  const int32_t M_v = B * HW_v;
  const VecT *src_v = reinterpret_cast<const VecT *>(src);
  VecT *dst_v = reinterpret_cast<VecT *>(dst);
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const VecT *src_c = src_v + static_cast<int64_t>(c) * M_v;
    const float b_val =
        bias_ptr ? common::cuda::Cast<float>(bias_ptr[c]) : 0.0f;
    for (int32_t col = col0; col < M_v; col += col_stride) {
      int32_t b, hw_v;
      if (hw_v_shift >= 0) {
        b = col >> hw_v_shift;
        hw_v = col & ((1 << hw_v_shift) - 1);
      } else {
        hw_v_div.DivMod(col, b, hw_v);
      }
      VecT v = src_c[col];
      if (bias_ptr) {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          v.val[i] = common::cuda::Cast<T>(common::cuda::Cast<float>(v.val[i]) +
                                           b_val);
        }
      }
      const int64_t dst_off = (static_cast<int64_t>(b) * C + c) * HW_v + hw_v;
      if constexpr (Accum) {
        v = AddConvVec<T, VecSize>(dst_v[dst_off], v);
      }
      dst_v[dst_off] = v;
    }
  }
}

template <typename T>
inline void LaunchPermuteBCHWtoCBHW(const T *src, T *dst, int64_t B, int64_t C,
                                    int64_t HW, cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  constexpr int kVec = kConvVecSize<T>;
  if ((HW % kVec) == 0 && Is16ByteAligned(src) && Is16ByteAligned(dst)) {
    const int64_t HW_v = HW / kVec;
    if constexpr (!std::is_same_v<T, double>) {
      if (UsePermuteTiled() && B >= 16 && C >= 16) {
        if (HW_v == 2 && CEIL_DIV(B, 16) <= 65535 && CEIL_DIV(C, 16) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(B, 16)),
                          static_cast<unsigned int>(CEIL_DIV(C, 16)));
          PermuteTiledVecKernel<T, kVec, 2, 16, true>
              <<<grid, kBlock, 0, stream>>>(
                  src, static_cast<const T *>(nullptr), dst,
                  static_cast<int32_t>(B), static_cast<int32_t>(C));
          return;
        }
        if (HW_v == 4 && CEIL_DIV(B, 8) <= 65535 && CEIL_DIV(C, 8) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(B, 8)),
                          static_cast<unsigned int>(CEIL_DIV(C, 8)));
          PermuteTiledVecKernel<T, kVec, 4, 8, true>
              <<<grid, kBlock, 0, stream>>>(
                  src, static_cast<const T *>(nullptr), dst,
                  static_cast<int32_t>(B), static_cast<int32_t>(C));
          return;
        }
        if (HW_v == 8 && CEIL_DIV(B, 8) <= 65535 && CEIL_DIV(C, 8) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(B, 8)),
                          static_cast<unsigned int>(CEIL_DIV(C, 8)));
          PermuteTiledVecKernel<T, kVec, 8, 8, true>
              <<<grid, kBlock, 0, stream>>>(
                  src, static_cast<const T *>(nullptr), dst,
                  static_cast<int32_t>(B), static_cast<int32_t>(C));
          return;
        }
      }
    }
    const FastDivMod hw_v_div(HW_v);
    PermuteBCHWtoCBHWVecKernel<T, kVec>
        <<<Make2DGrid(B * HW_v, C, kBlock), kBlock, 0, stream>>>(
            src, dst, static_cast<int32_t>(B), static_cast<int32_t>(C),
            hw_v_div, ExactLog2OrNeg1(HW_v));
  } else {
    const FastDivMod hw_div(HW);
    PermuteBCHWtoCBHWKernel<T>
        <<<Make2DGrid(B * HW, C, kBlock), kBlock, 0, stream>>>(
            src, dst, static_cast<int32_t>(B), static_cast<int32_t>(C), hw_div);
  }
}

template <typename T, bool Accum = false>
inline void LaunchPermuteCBHWtoBCHW(const T *src, const T *bias, T *dst,
                                    int64_t B, int64_t C, int64_t HW,
                                    cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  constexpr int kVec = kConvVecSize<T>;
  if ((HW % kVec) == 0 && Is16ByteAligned(src) && Is16ByteAligned(dst)) {
    const int64_t HW_v = HW / kVec;
    if constexpr (!std::is_same_v<T, double>) {
      if (UsePermuteTiled() && B >= 16 && C >= 16) {
        if (HW_v == 2 && CEIL_DIV(B, 16) <= 65535 && CEIL_DIV(C, 16) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(B, 16)),
                          static_cast<unsigned int>(CEIL_DIV(C, 16)));
          PermuteTiledVecKernel<T, kVec, 2, 16, false, Accum>
              <<<grid, kBlock, 0, stream>>>(src, bias, dst,
                                            static_cast<int32_t>(B),
                                            static_cast<int32_t>(C));
          return;
        }
        if (HW_v == 4 && CEIL_DIV(B, 8) <= 65535 && CEIL_DIV(C, 8) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(B, 8)),
                          static_cast<unsigned int>(CEIL_DIV(C, 8)));
          PermuteTiledVecKernel<T, kVec, 4, 8, false, Accum>
              <<<grid, kBlock, 0, stream>>>(src, bias, dst,
                                            static_cast<int32_t>(B),
                                            static_cast<int32_t>(C));
          return;
        }
        if (HW_v == 8 && CEIL_DIV(B, 8) <= 65535 && CEIL_DIV(C, 8) <= 65535) {
          const dim3 grid(static_cast<unsigned int>(CEIL_DIV(B, 8)),
                          static_cast<unsigned int>(CEIL_DIV(C, 8)));
          PermuteTiledVecKernel<T, kVec, 8, 8, false, Accum>
              <<<grid, kBlock, 0, stream>>>(src, bias, dst,
                                            static_cast<int32_t>(B),
                                            static_cast<int32_t>(C));
          return;
        }
      }
    }
    const FastDivMod hw_v_div(HW_v);
    PermuteCBHWtoBCHWVecKernel<T, kVec, Accum>
        <<<Make2DGrid(B * HW_v, C, kBlock), kBlock, 0, stream>>>(
            src, bias, dst, static_cast<int32_t>(B), static_cast<int32_t>(C),
            hw_v_div, ExactLog2OrNeg1(HW_v));
  } else {
    const FastDivMod hw_div(HW);
    PermuteCBHWtoBCHWKernel<T, Accum>
        <<<Make2DGrid(B * HW, C, kBlock), kBlock, 0, stream>>>(
            src, bias, dst, static_cast<int32_t>(B), static_cast<int32_t>(C),
            hw_div);
  }
}

template <typename T>
__global__ void Im2ColFlat1x1S2Kernel(const T *__restrict__ x_ptr,
                                      T *__restrict__ col_ptr, int32_t B_c,
                                      int32_t C_in, int32_t H_in, int32_t W_in,
                                      FastDivMod w_out_div,
                                      FastDivMod hw_out_div) {
  const int32_t HW_in = H_in * W_in;
  const int32_t HW_out = hw_out_div.d;
  const int32_t M = B_c * HW_out;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    T *dst_row = col_ptr + static_cast<int64_t>(c_in) * M;
    for (int32_t col = col0; col < M; col += col_stride) {
      int32_t b, hw, oh, ow;
      hw_out_div.DivMod(col, b, hw);
      w_out_div.DivMod(hw, oh, ow);
      dst_row[col] = x_ptr[(static_cast<int64_t>(b) * C_in + c_in) * HW_in +
                           (oh << 1) * W_in + (ow << 1)];
    }
  }
}

template <typename T, int VecSize>
__global__ __launch_bounds__(256) void Im2ColFlat1x1S2VecKernel(
    const T *__restrict__ x_ptr, T *__restrict__ col_ptr, int32_t B_c,
    int32_t C_in, int32_t H_in, int32_t W_in, FastDivMod w_out_v_div,
    int32_t w_out_v_shift, FastDivMod hw_out_v_div, int32_t hw_out_v_shift) {
  using VecT = AlignedConvVec<T, VecSize>;
  const int32_t HW_in = H_in * W_in;
  const int32_t HW_out_v = hw_out_v_div.d;
  const int32_t M_v = B_c * HW_out_v;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    VecT *dst_row =
        reinterpret_cast<VecT *>(col_ptr) + static_cast<int64_t>(c_in) * M_v;
    for (int32_t col_v = col0; col_v < M_v; col_v += col_stride) {
      int32_t b, hw_v, oh, ow_v;
      if (hw_out_v_shift >= 0) {
        b = col_v >> hw_out_v_shift;
        hw_v = col_v & ((1 << hw_out_v_shift) - 1);
      } else {
        hw_out_v_div.DivMod(col_v, b, hw_v);
      }
      if (w_out_v_shift >= 0) {
        oh = hw_v >> w_out_v_shift;
        ow_v = hw_v & ((1 << w_out_v_shift) - 1);
      } else {
        w_out_v_div.DivMod(hw_v, oh, ow_v);
      }
      const T *x_row = x_ptr + (static_cast<int64_t>(b) * C_in + c_in) * HW_in +
                       (oh << 1) * W_in;
      const VecT *x_row_v = reinterpret_cast<const VecT *>(x_row) + (ow_v << 1);
      const VecT v0 = x_row_v[0];
      const VecT v1 = x_row_v[1];
      VecT out;
#pragma unroll
      for (int i = 0; i < VecSize / 2; ++i) {
        out.val[i] = v0.val[i * 2];
        out.val[i + VecSize / 2] = v1.val[i * 2];
      }
      dst_row[col_v] = out;
    }
  }
}

template <typename T>
inline void LaunchIm2ColFlat1x1S2(const T *x_ptr, T *col_ptr, int64_t cur_b,
                                  int64_t C_in, int64_t H_in, int64_t W_in,
                                  int64_t H_out, int64_t W_out,
                                  const FastDivMod &w_out_div,
                                  const FastDivMod &hw_out_div,
                                  cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  const int64_t M_flat = cur_b * H_out * W_out;
  if constexpr (sizeof(T) == 2) {
    if (H_in == H_out * 2 && W_in == W_out * 2 && Is16ByteAligned(x_ptr) &&
        Is16ByteAligned(col_ptr)) {
      if ((W_out & 7) == 0) {
        const int64_t W_v = W_out / 8;
        const int64_t HW_v = H_out * W_v;
        Im2ColFlat1x1S2VecKernel<T, 8>
            <<<Make2DGrid(cur_b * HW_v, C_in, kBlock), kBlock, 0, stream>>>(
                x_ptr, col_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C_in), static_cast<int32_t>(H_in),
                static_cast<int32_t>(W_in), FastDivMod(W_v),
                ExactLog2OrNeg1(W_v), FastDivMod(HW_v), ExactLog2OrNeg1(HW_v));
        return;
      }
      if ((W_out & 3) == 0) {
        const int64_t W_v = W_out / 4;
        const int64_t HW_v = H_out * W_v;
        Im2ColFlat1x1S2VecKernel<T, 4>
            <<<Make2DGrid(cur_b * HW_v, C_in, kBlock), kBlock, 0, stream>>>(
                x_ptr, col_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C_in), static_cast<int32_t>(H_in),
                static_cast<int32_t>(W_in), FastDivMod(W_v),
                ExactLog2OrNeg1(W_v), FastDivMod(HW_v), ExactLog2OrNeg1(HW_v));
        return;
      }
    }
  }
  Im2ColFlat1x1S2Kernel<T>
      <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0, stream>>>(
          x_ptr, col_ptr, static_cast<int32_t>(cur_b),
          static_cast<int32_t>(C_in), static_cast<int32_t>(H_in),
          static_cast<int32_t>(W_in), w_out_div, hw_out_div);
}

template <typename TOut, bool Accum = false>
__global__ __launch_bounds__(256) void Col2ImFlat1x1S2Vec4Kernel(
    const TOut *__restrict__ dcol_ptr, TOut *__restrict__ dx_ptr, int32_t B_c,
    int32_t C_in, int32_t H_out, FastDivMod w_out_v_div, int32_t w_out_v_shift,
    FastDivMod hw_out_v_div, int32_t hw_out_v_shift) {
  using Vec4 = AlignedConvVec<TOut, 4>;
  using Vec8 = AlignedConvVec<TOut, 8>;
  const int32_t W_out_v = w_out_v_div.d;
  const int32_t HW_out_v = hw_out_v_div.d;
  const int32_t W_in = W_out_v * 8;
  const int32_t HW_in = H_out * 2 * W_in;
  const int32_t M_v = B_c * HW_out_v;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    const Vec4 *dcol_c = reinterpret_cast<const Vec4 *>(dcol_ptr) +
                         static_cast<int64_t>(c_in) * M_v;
    for (int32_t col_v = col0; col_v < M_v; col_v += col_stride) {
      int32_t b, hw_v, oh, ow_v;
      if (hw_out_v_shift >= 0) {
        b = col_v >> hw_out_v_shift;
        hw_v = col_v & ((1 << hw_out_v_shift) - 1);
      } else {
        hw_out_v_div.DivMod(col_v, b, hw_v);
      }
      if (w_out_v_shift >= 0) {
        oh = hw_v >> w_out_v_shift;
        ow_v = hw_v & ((1 << w_out_v_shift) - 1);
      } else {
        w_out_v_div.DivMod(hw_v, oh, ow_v);
      }
      const Vec4 v = dcol_c[col_v];
      TOut *dx_bc = dx_ptr + (static_cast<int64_t>(b) * C_in + c_in) * HW_in;
      TOut *row0 = dx_bc + (oh * 2) * W_in + (ow_v * 8);
      if constexpr (Accum) {
        Vec8 o0 = *reinterpret_cast<const Vec8 *>(row0);
        o0.val[0] = AddConvElem(o0.val[0], v.val[0]);
        o0.val[2] = AddConvElem(o0.val[2], v.val[1]);
        o0.val[4] = AddConvElem(o0.val[4], v.val[2]);
        o0.val[6] = AddConvElem(o0.val[6], v.val[3]);
        *reinterpret_cast<Vec8 *>(row0) = o0;
      } else {
        const TOut zero_val = common::cuda::Cast<TOut>(0.0f);
        TOut *row1 = row0 + W_in;
        Vec8 o0{{v.val[0], zero_val, v.val[1], zero_val, v.val[2], zero_val,
                 v.val[3], zero_val}};
        Vec8 o1{{zero_val, zero_val, zero_val, zero_val, zero_val, zero_val,
                 zero_val, zero_val}};
        *reinterpret_cast<Vec8 *>(row0) = o0;
        *reinterpret_cast<Vec8 *>(row1) = o1;
      }
    }
  }
}

template <typename TOut, bool Accum = false>
__global__ void Col2ImFlat1x1S2FastKernel(const TOut *__restrict__ dcol_ptr,
                                          TOut *__restrict__ dx_ptr,
                                          int32_t B_c, int32_t C_in,
                                          int32_t H_out, FastDivMod w_out_div,
                                          FastDivMod hw_out_div) {
  using Vec2 = AlignedConvVec<TOut, 2>;
  const int32_t W_out = w_out_div.d;
  const int32_t HW_out = hw_out_div.d;
  const int32_t W_in = W_out * 2;
  const int32_t HW_in = H_out * 2 * W_in;
  const int32_t M_out = B_c * HW_out;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  const bool vec_ok =
      (reinterpret_cast<uintptr_t>(dx_ptr) & (sizeof(Vec2) - 1)) == 0ULL;

  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    const TOut *dcol_c = dcol_ptr + static_cast<int64_t>(c_in) * M_out;
    for (int32_t col = col0; col < M_out; col += col_stride) {
      int32_t b, hw, oh, ow;
      hw_out_div.DivMod(col, b, hw);
      w_out_div.DivMod(hw, oh, ow);
      const TOut v = dcol_c[col];
      TOut *dx_bc = dx_ptr + (static_cast<int64_t>(b) * C_in + c_in) * HW_in;
      TOut *row0 = dx_bc + (oh * 2) * W_in + (ow * 2);
      if constexpr (Accum) {
        row0[0] = AddConvElem(row0[0], v);
      } else {
        const TOut zero_val = common::cuda::Cast<TOut>(0.0f);
        TOut *row1 = row0 + W_in;
        if (vec_ok) {
          *reinterpret_cast<Vec2 *>(row0) = Vec2{{v, zero_val}};
          *reinterpret_cast<Vec2 *>(row1) = Vec2{{zero_val, zero_val}};
        } else {
          row0[0] = v;
          row0[1] = zero_val;
          row1[0] = zero_val;
          row1[1] = zero_val;
        }
      }
    }
  }
}

template <typename TOut, bool Accum = false>
__global__ void Col2ImFlat3x3S2P1FastKernel(const TOut *__restrict__ dcol_ptr,
                                            TOut *__restrict__ dx_ptr,
                                            int32_t B_c, int32_t C_in,
                                            int32_t H_out, FastDivMod w_out_div,
                                            FastDivMod hw_out_div) {
  using Vec2 = AlignedConvVec<TOut, 2>;
  const int32_t W_out = w_out_div.d;
  const int32_t HW_out = hw_out_div.d;
  const int32_t W_in = W_out * 2;
  const int32_t HW_in = H_out * 2 * W_in;
  const int32_t M_out = B_c * HW_out;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  const bool vec_ok =
      (reinterpret_cast<uintptr_t>(dx_ptr) & (sizeof(Vec2) - 1)) == 0ULL;

  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    const TOut *dcol_c = dcol_ptr + static_cast<int64_t>(c_in * 9) * M_out;
    for (int32_t col = col0; col < M_out; col += col_stride) {
      int32_t b, hw, oh, ow;
      hw_out_div.DivMod(col, b, hw);
      w_out_div.DivMod(hw, oh, ow);

      const bool has_r = (ow + 1 < W_out);
      const bool has_d = (oh + 1 < H_out);

      const TOut dx00 = dcol_c[static_cast<int64_t>(4) * M_out + col];

      float v01 = common::cuda::Cast<float>(
          dcol_c[static_cast<int64_t>(5) * M_out + col]);
      if (has_r) {
        v01 += common::cuda::Cast<float>(
            dcol_c[static_cast<int64_t>(3) * M_out + col + 1]);
      }

      float v10 = common::cuda::Cast<float>(
          dcol_c[static_cast<int64_t>(7) * M_out + col]);
      if (has_d) {
        v10 += common::cuda::Cast<float>(
            dcol_c[static_cast<int64_t>(1) * M_out + col + W_out]);
      }

      float v11 = common::cuda::Cast<float>(
          dcol_c[static_cast<int64_t>(8) * M_out + col]);
      if (has_r) {
        v11 += common::cuda::Cast<float>(
            dcol_c[static_cast<int64_t>(6) * M_out + col + 1]);
      }
      if (has_d) {
        v11 += common::cuda::Cast<float>(
            dcol_c[static_cast<int64_t>(2) * M_out + col + W_out]);
      }
      if (has_d && has_r) {
        v11 += common::cuda::Cast<float>(
            dcol_c[static_cast<int64_t>(0) * M_out + col + W_out + 1]);
      }

      const TOut dx01 = common::cuda::Cast<TOut>(v01);
      const TOut dx10 = common::cuda::Cast<TOut>(v10);
      const TOut dx11 = common::cuda::Cast<TOut>(v11);

      TOut *dx_bc = dx_ptr + (static_cast<int64_t>(b) * C_in + c_in) * HW_in;
      TOut *row0 = dx_bc + (oh * 2) * W_in + (ow * 2);
      TOut *row1 = row0 + W_in;
      if (vec_ok) {
        Vec2 o0{{dx00, dx01}};
        Vec2 o1{{dx10, dx11}};
        if constexpr (Accum) {
          o0 = AddConvVec<TOut, 2>(*reinterpret_cast<const Vec2 *>(row0), o0);
          o1 = AddConvVec<TOut, 2>(*reinterpret_cast<const Vec2 *>(row1), o1);
        }
        *reinterpret_cast<Vec2 *>(row0) = o0;
        *reinterpret_cast<Vec2 *>(row1) = o1;
      } else {
        if constexpr (Accum) {
          row0[0] = AddConvElem(row0[0], dx00);
          row0[1] = AddConvElem(row0[1], dx01);
          row1[0] = AddConvElem(row1[0], dx10);
          row1[1] = AddConvElem(row1[1], dx11);
        } else {
          row0[0] = dx00;
          row0[1] = dx01;
          row1[0] = dx10;
          row1[1] = dx11;
        }
      }
    }
  }
}

template <typename TOut>
__global__ void Col2ImFlat1x1S2Kernel(const TOut *__restrict__ dcol_ptr,
                                      TOut *__restrict__ dx_ptr, int32_t B_c,
                                      int32_t C_in, FastDivMod w_in_div,
                                      FastDivMod hw_in_div, int32_t H_out,
                                      int32_t W_out) {
  const int32_t HW_in = hw_in_div.d;
  const int32_t HW_out = H_out * W_out;
  const int32_t M_in = B_c * HW_in;
  const int32_t M_out = B_c * HW_out;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  const TOut zero_val = common::cuda::Cast<TOut>(0.0f);
  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    const TOut *dcol_c = dcol_ptr + static_cast<int64_t>(c_in) * M_out;
    for (int32_t col = col0; col < M_in; col += col_stride) {
      int32_t b, hw, ih, iw;
      hw_in_div.DivMod(col, b, hw);
      w_in_div.DivMod(hw, ih, iw);
      TOut val = zero_val;
      if (((ih | iw) & 1) == 0) {
        const int32_t oh = ih >> 1;
        const int32_t ow = iw >> 1;
        if (oh < H_out && ow < W_out) {
          val = dcol_c[static_cast<int64_t>(b) * HW_out + oh * W_out + ow];
        }
      }
      dx_ptr[(static_cast<int64_t>(b) * C_in + c_in) * HW_in + hw] = val;
    }
  }
}

template <typename T>
__global__ void Im2ColFlat3x3S1P1Kernel(const T *__restrict__ x_ptr,
                                        T *__restrict__ col_ptr, int32_t B_c,
                                        int32_t C_in, int32_t H,
                                        FastDivMod w_div, FastDivMod hw_div) {
  const int32_t W = w_div.d;
  const int32_t HW = hw_div.d;
  const int32_t M = B_c * HW;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  const T zero_val = common::cuda::Cast<T>(0.0f);

  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    T *col_c = col_ptr + static_cast<int64_t>(c_in * 9) * M;
    for (int32_t col = col0; col < M; col += col_stride) {
      int32_t b, hw, oh, ow;
      hw_div.DivMod(col, b, hw);
      w_div.DivMod(hw, oh, ow);
      const T *x_bc = x_ptr + (static_cast<int64_t>(b) * C_in + c_in) * HW;

#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
        const int32_t ih = oh + kh - 1;
        const bool h_valid =
            static_cast<uint32_t>(ih) < static_cast<uint32_t>(H);
        const T *x_row = h_valid ? (x_bc + ih * W) : nullptr;
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
          const int32_t iw = ow + kw - 1;
          const bool valid =
              h_valid && (static_cast<uint32_t>(iw) < static_cast<uint32_t>(W));
          col_c[static_cast<int64_t>(kh * 3 + kw) * M + col] =
              valid ? x_row[iw] : zero_val;
        }
      }
    }
  }
}

template <typename T>
__global__ void Im2ColFlat3x3S2P1Kernel(const T *__restrict__ x_ptr,
                                        T *__restrict__ col_ptr, int32_t B_c,
                                        int32_t C_in, int32_t H_in,
                                        int32_t W_in, FastDivMod w_out_div,
                                        FastDivMod hw_out_div) {
  const int32_t HW_in = H_in * W_in;
  const int32_t HW_out = hw_out_div.d;
  const int32_t M = B_c * HW_out;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  const T zero_val = common::cuda::Cast<T>(0.0f);

  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    T *col_c = col_ptr + static_cast<int64_t>(c_in * 9) * M;
    for (int32_t col = col0; col < M; col += col_stride) {
      int32_t b, hw, oh, ow;
      hw_out_div.DivMod(col, b, hw);
      w_out_div.DivMod(hw, oh, ow);
      const T *x_bc = x_ptr + (static_cast<int64_t>(b) * C_in + c_in) * HW_in;
      const int32_t ih0 = oh * 2 - 1;
      const int32_t iw0 = ow * 2 - 1;
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
        const int32_t ih = ih0 + kh;
        const bool h_valid =
            static_cast<uint32_t>(ih) < static_cast<uint32_t>(H_in);
        const T *x_row = h_valid ? (x_bc + ih * W_in) : nullptr;
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
          const int32_t iw = iw0 + kw;
          const bool valid = h_valid && (static_cast<uint32_t>(iw) <
                                         static_cast<uint32_t>(W_in));
          col_c[static_cast<int64_t>(kh * 3 + kw) * M + col] =
              valid ? x_row[iw] : zero_val;
        }
      }
    }
  }
}

template <typename T>
__global__ void Im2ColGroupedFlatKernel(
    const T *__restrict__ x_ptr, T *__restrict__ col_ptr, int32_t B_c,
    int32_t C_in, int32_t H_in, int32_t W_in, int32_t kH, int32_t kW,
    int32_t sH, int32_t sW, int32_t pH, int32_t pW, int32_t dH, int32_t dW,
    FastDivMod w_out_div, FastDivMod hw_out_div) {
  const int32_t HW_out = hw_out_div.d;
  const int32_t M = B_c * HW_out;
  const int32_t K_total = C_in * kH * kW;
  const int32_t kHW = kH * kW;
  const int32_t HW_in = H_in * W_in;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;
  const T zero_val = common::cuda::Cast<T>(0.0f);

  for (int32_t k_row = static_cast<int32_t>(blockIdx.y); k_row < K_total;
       k_row += static_cast<int32_t>(gridDim.y)) {
    const int32_t c_in = k_row / kHW;
    const int32_t rem = k_row - c_in * kHW;
    const int32_t kh = rem / kW;
    const int32_t kw = rem - kh * kW;
    const int32_t ih_off = kh * dH - pH;
    const int32_t iw_off = kw * dW - pW;
    T *dst_row = col_ptr + static_cast<int64_t>(k_row) * M;

    for (int32_t col = col0; col < M; col += col_stride) {
      int32_t b, hw, oh, ow;
      hw_out_div.DivMod(col, b, hw);
      w_out_div.DivMod(hw, oh, ow);
      const int32_t ih = oh * sH + ih_off;
      const int32_t iw = ow * sW + iw_off;
      if (static_cast<uint32_t>(ih) < static_cast<uint32_t>(H_in) &&
          static_cast<uint32_t>(iw) < static_cast<uint32_t>(W_in)) {
        dst_row[col] = x_ptr[(static_cast<int64_t>(b) * C_in + c_in) * HW_in +
                             ih * W_in + iw];
      } else {
        dst_row[col] = zero_val;
      }
    }
  }
}

template <typename TOut>
__global__ void Col2ImFlat3x3S1P1Kernel(const TOut *__restrict__ dcol_ptr,
                                        TOut *__restrict__ dx_ptr, int32_t B_c,
                                        int32_t C_in, int32_t H,
                                        FastDivMod w_div, FastDivMod hw_div) {
  const int32_t W = w_div.d;
  const int32_t HW = hw_div.d;
  const int32_t M = B_c * HW;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    const TOut *dcol_c = dcol_ptr + static_cast<int64_t>(c_in * 9) * M;
    for (int32_t col = col0; col < M; col += col_stride) {
      int32_t b, hw, ih, iw;
      hw_div.DivMod(col, b, hw);
      w_div.DivMod(hw, ih, iw);
      const int64_t base_b = static_cast<int64_t>(b) * HW;

      float acc = 0.0f;
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
        const int32_t oh = ih + 1 - kh;
        if (static_cast<uint32_t>(oh) < static_cast<uint32_t>(H)) {
          const int64_t row_off = base_b + oh * W;
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            const int32_t ow = iw + 1 - kw;
            if (static_cast<uint32_t>(ow) < static_cast<uint32_t>(W)) {
              acc += common::cuda::Cast<float>(
                  dcol_c[static_cast<int64_t>(kh * 3 + kw) * M + row_off + ow]);
            }
          }
        }
      }
      dx_ptr[(static_cast<int64_t>(b) * C_in + c_in) * HW + hw] =
          common::cuda::Cast<TOut>(acc);
    }
  }
}

template <typename TOut>
__global__ void Col2ImFlat3x3S2P1Kernel(const TOut *__restrict__ dcol_ptr,
                                        TOut *__restrict__ dx_ptr, int32_t B_c,
                                        int32_t C_in, int32_t H_in,
                                        FastDivMod w_in_div,
                                        FastDivMod hw_in_div, int32_t H_out,
                                        int32_t W_out) {
  const int32_t HW_in = hw_in_div.d;
  const int32_t HW_out = H_out * W_out;
  const int32_t M_in = B_c * HW_in;
  const int32_t M_out = B_c * HW_out;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    const TOut *dcol_c = dcol_ptr + static_cast<int64_t>(c_in * 9) * M_out;
    for (int32_t col = col0; col < M_in; col += col_stride) {
      int32_t b, hw, ih, iw;
      hw_in_div.DivMod(col, b, hw);
      w_in_div.DivMod(hw, ih, iw);
      const int64_t base_b = static_cast<int64_t>(b) * HW_out;

      float acc = 0.0f;
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
        const int32_t h_off = ih + 1 - kh;
        if (h_off >= 0 && ((h_off & 1) == 0)) {
          const int32_t oh = h_off >> 1;
          if (oh < H_out) {
            const int64_t row_off = base_b + oh * W_out;
#pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
              const int32_t w_off = iw + 1 - kw;
              if (w_off >= 0 && ((w_off & 1) == 0)) {
                const int32_t ow = w_off >> 1;
                if (ow < W_out) {
                  acc += common::cuda::Cast<float>(
                      dcol_c[static_cast<int64_t>(kh * 3 + kw) * M_out +
                             row_off + ow]);
                }
              }
            }
          }
        }
      }
      dx_ptr[(static_cast<int64_t>(b) * C_in + c_in) * HW_in + hw] =
          common::cuda::Cast<TOut>(acc);
    }
  }
}

template <typename TOut>
__global__ void Col2ImFlatKernel(const TOut *__restrict__ dcol_ptr,
                                 TOut *__restrict__ dx_ptr, int32_t B_c,
                                 int32_t C_in, int32_t H_in,
                                 FastDivMod w_in_div, FastDivMod hw_in_div,
                                 int32_t kH, int32_t kW, int32_t sH, int32_t sW,
                                 int32_t pH, int32_t pW, int32_t dH, int32_t dW,
                                 int32_t H_out, int32_t W_out) {
  const int32_t HW_in = hw_in_div.d;
  const int32_t HW_out = H_out * W_out;
  const int32_t M_in = B_c * HW_in;
  const int32_t M_out = B_c * HW_out;
  const int32_t kHW = kH * kW;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c_in = static_cast<int32_t>(blockIdx.y); c_in < C_in;
       c_in += static_cast<int32_t>(gridDim.y)) {
    const TOut *dcol_c = dcol_ptr + static_cast<int64_t>(c_in * kHW) * M_out;
    for (int32_t col = col0; col < M_in; col += col_stride) {
      int32_t b, hw, ih, iw;
      hw_in_div.DivMod(col, b, hw);
      w_in_div.DivMod(hw, ih, iw);
      const int64_t base_b = static_cast<int64_t>(b) * HW_out;

      float acc = 0.0f;
      for (int32_t kh = 0; kh < kH; ++kh) {
        const int32_t h_off = ih + pH - kh * dH;
        if (h_off >= 0 && (h_off % sH) == 0) {
          const int32_t oh = h_off / sH;
          if (oh < H_out) {
            const int64_t row_off = base_b + oh * W_out;
            for (int32_t kw = 0; kw < kW; ++kw) {
              const int32_t w_off = iw + pW - kw * dW;
              if (w_off >= 0 && (w_off % sW) == 0) {
                const int32_t ow = w_off / sW;
                if (ow < W_out) {
                  acc += common::cuda::Cast<float>(
                      dcol_c[static_cast<int64_t>(kh * kW + kw) * M_out +
                             row_off + ow]);
                }
              }
            }
          }
        }
      }
      dx_ptr[(static_cast<int64_t>(b) * C_in + c_in) * HW_in + hw] =
          common::cuda::Cast<TOut>(acc);
    }
  }
}

template <typename T>
__global__ void DepthwiseConv2dForwardKernel(
    const T *__restrict__ x_ptr, const T *__restrict__ w_ptr,
    const T *__restrict__ b_ptr, T *__restrict__ y_ptr, int64_t N, int64_t C,
    int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out, int64_t kH,
    int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t dH,
    int64_t dW) {
  const int64_t HW_out = H_out * W_out;
  const int64_t total = N * C * HW_out;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t ow = idx % W_out;
    const int64_t oh = (idx / W_out) % H_out;
    const int64_t nc = idx / HW_out;
    const int64_t c = nc % C;

    const T *x_nc = x_ptr + nc * H_in * W_in;
    const T *w_c = w_ptr + c * kH * kW;
    float acc = b_ptr ? common::cuda::Cast<float>(b_ptr[c]) : 0.0f;

    for (int64_t kh = 0; kh < kH; ++kh) {
      const int64_t ih = oh * sH - pH + kh * dH;
      if (ih < 0 || ih >= H_in) {
        continue;
      }
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t iw = ow * sW - pW + kw * dW;
        if (iw >= 0 && iw < W_in) {
          acc += common::cuda::Cast<float>(x_nc[ih * W_in + iw]) *
                 common::cuda::Cast<float>(w_c[kh * kW + kw]);
        }
      }
    }
    y_ptr[idx] = common::cuda::Cast<T>(acc);
  }
}

template <typename TIn, typename TOut>
__global__ void DepthwiseConv2d3x3BackwardInputKernel(
    const TIn *__restrict__ w_ptr, const TIn *__restrict__ dy_ptr,
    TOut *__restrict__ dx_ptr, int32_t N, int32_t C, int32_t H_in,
    FastDivMod w_in_div, FastDivMod hw_in_div, int32_t H_out, int32_t W_out,
    int32_t sH, int32_t sW, int32_t pH, int32_t pW) {
  const int32_t HW_in = hw_in_div.d;
  const int32_t HW_out = H_out * W_out;
  const int32_t M = N * HW_in;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                       static_cast<int32_t>(threadIdx.x);
  const int32_t col_stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const TIn *w_c = w_ptr + static_cast<int64_t>(c) * 9;
    float w0[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      w0[i] = common::cuda::Cast<float>(w_c[i]);
    }
    for (int32_t col = col0; col < M; col += col_stride) {
      int32_t n, hw, ih, iw;
      hw_in_div.DivMod(col, n, hw);
      w_in_div.DivMod(hw, ih, iw);
      const TIn *dy_nc = dy_ptr + (static_cast<int64_t>(n) * C + c) * HW_out;
      float acc = 0.0f;
      if (sH == 1 && sW == 1) {
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
          const int32_t oh = ih + pH - kh;
          if (static_cast<uint32_t>(oh) < static_cast<uint32_t>(H_out)) {
            const TIn *dy_row = dy_nc + oh * W_out;
#pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
              const int32_t ow = iw + pW - kw;
              if (static_cast<uint32_t>(ow) < static_cast<uint32_t>(W_out)) {
                acc = fmaf(common::cuda::Cast<float>(dy_row[ow]),
                           w0[kh * 3 + kw], acc);
              }
            }
          }
        }
      } else if (sH == 2 && sW == 2) {
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
          const int32_t h_off = ih + pH - kh;
          if (h_off >= 0 && ((h_off & 1) == 0)) {
            const int32_t oh = h_off >> 1;
            if (oh < H_out) {
              const TIn *dy_row = dy_nc + oh * W_out;
#pragma unroll
              for (int kw = 0; kw < 3; ++kw) {
                const int32_t w_off = iw + pW - kw;
                if (w_off >= 0 && ((w_off & 1) == 0)) {
                  const int32_t ow = w_off >> 1;
                  if (ow < W_out) {
                    acc = fmaf(common::cuda::Cast<float>(dy_row[ow]),
                               w0[kh * 3 + kw], acc);
                  }
                }
              }
            }
          }
        }
      } else {
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
          const int32_t h_off = ih + pH - kh;
          if (h_off >= 0 && (h_off % sH) == 0) {
            const int32_t oh = h_off / sH;
            if (oh < H_out) {
              const TIn *dy_row = dy_nc + oh * W_out;
#pragma unroll
              for (int kw = 0; kw < 3; ++kw) {
                const int32_t w_off = iw + pW - kw;
                if (w_off >= 0 && (w_off % sW) == 0) {
                  const int32_t ow = w_off / sW;
                  if (ow < W_out) {
                    acc = fmaf(common::cuda::Cast<float>(dy_row[ow]),
                               w0[kh * 3 + kw], acc);
                  }
                }
              }
            }
          }
        }
      }
      dx_ptr[(static_cast<int64_t>(n) * C + c) * HW_in + hw] =
          common::cuda::Cast<TOut>(acc);
    }
  }
}

template <typename TIn, typename TOut>
__global__ void DepthwiseConv2dBackwardInputKernel(
    const TIn *__restrict__ w_ptr, const TIn *__restrict__ dy_ptr,
    TOut *__restrict__ dx_ptr, int64_t N, int64_t C, int64_t H_in, int64_t W_in,
    int64_t H_out, int64_t W_out, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW) {
  const int64_t HW_in = H_in * W_in;
  const int64_t HW_out = H_out * W_out;
  const int64_t total = N * C * HW_in;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t iw = idx % W_in;
    const int64_t ih = (idx / W_in) % H_in;
    const int64_t nc = idx / HW_in;
    const int64_t c = nc % C;

    const TIn *dy_nc = dy_ptr + nc * HW_out;
    const TIn *w_c = w_ptr + c * kH * kW;
    float acc = 0.0f;

    for (int64_t kh = 0; kh < kH; ++kh) {
      const int64_t h_off = ih + pH - kh * dH;
      if (h_off >= 0 && (h_off % sH) == 0) {
        const int64_t oh = h_off / sH;
        if (oh < H_out) {
          for (int64_t kw = 0; kw < kW; ++kw) {
            const int64_t w_off = iw + pW - kw * dW;
            if (w_off >= 0 && (w_off % sW) == 0) {
              const int64_t ow = w_off / sW;
              if (ow < W_out) {
                acc += common::cuda::Cast<float>(dy_nc[oh * W_out + ow]) *
                       common::cuda::Cast<float>(w_c[kh * kW + kw]);
              }
            }
          }
        }
      }
    }
    dx_ptr[idx] = common::cuda::Cast<TOut>(acc);
  }
}

template <int BLOCK_SIZE, typename TIn, typename TOut>
__global__ void DepthwiseConv2dBackwardWeightKernel(
    const TIn *__restrict__ x_ptr, const TIn *__restrict__ dy_ptr,
    TOut *__restrict__ dw_ptr, int32_t N, int32_t C, int32_t H_in, int32_t W_in,
    FastDivMod w_out_div, FastDivMod hw_out_div, int32_t kH, int32_t kW,
    int32_t sH, int32_t sW, int32_t pH, int32_t pW, int32_t dH, int32_t dW) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int32_t w_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t kHW = kH * kW;
  if (w_idx >= C * kHW) {
    return;
  }
  const int32_t c = w_idx / kHW;
  const int32_t k_rem = w_idx - c * kHW;
  const int32_t kh = k_rem / kW;
  const int32_t kw = k_rem - kh * kW;

  const int32_t HW_in = H_in * W_in;
  const int32_t HW_out = hw_out_div.d;
  const int32_t M = N * HW_out;
  const int32_t ih_off = kh * dH - pH;
  const int32_t iw_off = kw * dW - pW;

  float acc = 0.0f;
  for (int32_t m = threadIdx.x; m < M; m += BLOCK_SIZE) {
    int32_t n, hw, oh, ow;
    hw_out_div.DivMod(m, n, hw);
    w_out_div.DivMod(hw, oh, ow);
    const int32_t ih = oh * sH + ih_off;
    const int32_t iw = ow * sW + iw_off;
    if (static_cast<uint32_t>(ih) < static_cast<uint32_t>(H_in) &&
        static_cast<uint32_t>(iw) < static_cast<uint32_t>(W_in)) {
      const float dy = common::cuda::Cast<float>(
          dy_ptr[(static_cast<int64_t>(n) * C + c) * HW_out + hw]);
      const float x = common::cuda::Cast<float>(
          x_ptr[(static_cast<int64_t>(n) * C + c) * HW_in + ih * W_in + iw]);
      acc = fmaf(dy, x, acc);
    }
  }

  const float sum = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    dw_ptr[w_idx] = common::cuda::Cast<TOut>(sum);
  }
}

template <int BLOCK_SIZE, typename TIn>
__global__ void Conv2dBackwardBiasPartialKernel(
    const TIn *__restrict__ dy_ptr, int64_t N, int64_t C_out, int64_t HW_out,
    int64_t blocks_per_c, double *__restrict__ partial_sums) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t bc = static_cast<int64_t>(blockIdx.x);
  const int64_t c = static_cast<int64_t>(blockIdx.y);
  if (c >= C_out || bc >= blocks_per_c) {
    return;
  }

  const int64_t M = N * HW_out;
  const int64_t chunk_start = (M * bc) / blocks_per_c;
  const int64_t chunk_end = (M * (bc + 1)) / blocks_per_c;

  double acc = 0.0;
  for (int64_t m = chunk_start + threadIdx.x; m < chunk_end; m += BLOCK_SIZE) {
    const int64_t n = m / HW_out;
    const int64_t hw = m - n * HW_out;
    acc += static_cast<double>(
        common::cuda::Cast<float>(dy_ptr[(n * C_out + c) * HW_out + hw]));
  }

  const double sum = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    partial_sums[c * blocks_per_c + bc] = sum;
  }
}

template <int BLOCK_SIZE, typename TOut>
__global__ void Conv2dBackwardBiasFinalizeKernel(
    const double *__restrict__ partial_sums, int64_t C_out,
    int64_t blocks_per_c, TOut *__restrict__ db_ptr) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = static_cast<int64_t>(blockIdx.x);
  if (c >= C_out) {
    return;
  }

  double acc = 0.0;
  for (int64_t bc = threadIdx.x; bc < blocks_per_c; bc += BLOCK_SIZE) {
    acc += partial_sums[c * blocks_per_c + bc];
  }
  const double total = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    db_ptr[c] = common::cuda::Cast<TOut>(static_cast<float>(total));
  }
}

template <int BLOCK_SIZE, typename TIn, typename TOut>
__global__ void Conv2dBackwardBiasSinglePassKernel(
    const TIn *__restrict__ dy_ptr, TOut *__restrict__ db_ptr, int64_t N,
    int64_t C_out, int64_t HW_out) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = static_cast<int64_t>(blockIdx.x);
  if (c >= C_out) {
    return;
  }

  const int64_t M = N * HW_out;
  double acc = 0.0;
  for (int64_t m = threadIdx.x; m < M; m += BLOCK_SIZE) {
    const int64_t n = m / HW_out;
    const int64_t hw = m - n * HW_out;
    acc += static_cast<double>(
        common::cuda::Cast<float>(dy_ptr[(n * C_out + c) * HW_out + hw]));
  }

  const double sum = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    db_ptr[c] = common::cuda::Cast<TOut>(static_cast<float>(sum));
  }
}
}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t sH, int64_t sW, int64_t pH,
                                      int64_t pW, int64_t dH, int64_t dW,
                                      int64_t groups) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  CHECK_EQ(in_dims.size(), 4);
  CHECK_EQ(w_dims.size(), 4);

  const int64_t N = in_dims[0];
  const int64_t C_in = in_dims[1];
  const int64_t H_in = in_dims[2];
  const int64_t W_in = in_dims[3];
  const int64_t C_out = w_dims[0];
  const int64_t C_in_g = w_dims[1];
  const int64_t kH = w_dims[2];
  const int64_t kW = w_dims[3];

  CHECK_GT(groups, 0);
  CHECK_EQ(C_in % groups, 0);
  CHECK_EQ(C_out % groups, 0);
  CHECK_EQ(C_in_g, C_in / groups);
  const int64_t C_out_g = C_out / groups;

  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], C_out);
  }

  const int64_t H_out = ComputeConvOutputDim(H_in, kH, sH, pH, dH);
  const int64_t W_out = ComputeConvOutputDim(W_in, kW, sW, pW, dW);
  const int64_t HW_out = H_out * W_out;
  const int64_t K = C_in_g * kH * kW;

  const auto dtype = input->Dtype();
  auto device = input->GetDevice();
  auto weight_casted = weight->Dtype() == dtype
                           ? weight
                           : std::make_shared<Tensor>(weight->To(dtype));
  std::shared_ptr<Tensor> bias_casted = nullptr;
  if (bias) {
    bias_casted = bias->Dtype() == dtype
                      ? bias
                      : std::make_shared<Tensor>(bias->To(dtype));
  }

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_out, H_out, W_out}, dtype, device);
  if (output->NumElements() == 0) {
    return output;
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *x_ptr = static_cast<const T *>(input->DataPtr());
        const T *w_ptr = static_cast<const T *>(weight_casted->DataPtr());
        const T *b_ptr = bias_casted
                             ? static_cast<const T *>(bias_casted->DataPtr())
                             : nullptr;
        T *y_ptr = static_cast<T *>(output->DataPtr());

        if (GetConv2dAlgoMode() == Conv2dAlgoMode::kNaive) {
          const size_t total = output->NumElements();
          const size_t block_size = common::cuda::ChooseBlockSize(total);
          const dim3 block(static_cast<unsigned int>(block_size));
          const dim3 grid(static_cast<unsigned int>(
              std::min<size_t>(CEIL_DIV(total, block_size), 65535)));
          NaiveConv2dForwardKernel<<<grid, block, 0, cuda_stream>>>(
              x_ptr, w_ptr, b_ptr, y_ptr, N, C_in, C_out, H_in, W_in, H_out,
              W_out, kH, kW, sH, sW, pH, pW, dH, dW, groups);
          return;
        }

        if (groups == C_in && C_in == C_out) {
          if (kH == 3 && kW == 3 && dH == 1 && dW == 1) {
            const bool dw_vec_ok =
                UseDepthwiseVec() && !std::is_same_v<T, double> &&
                Is16ByteAligned(x_ptr) && Is16ByteAligned(y_ptr);
            if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in == 32 &&
                W_in == 32 && N <= 65535 && C_out <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && CEIL_DIV(N, 2) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(C_out),
                                  static_cast<unsigned int>(CEIL_DIV(N, 2)));
                  DispatchFloatLdcs<T>(UseDwFwdLdcs(), [&]<bool UseLdcs>() {
                    DepthwiseConv2d3x3S1P1Vec8Kernel<32, T, T, false, UseLdcs>
                        <<<grid, 256, 0, cuda_stream>>>(
                            x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out));
                  });
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(N),
                              static_cast<unsigned int>(C_out));
              DepthwiseConv2d3x3S1P1Full32x32Kernel<T, T, false>
                  <<<grid, dim3(32, 8), 0, cuda_stream>>>(
                      x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                      static_cast<int32_t>(C_out));
            } else if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in == 16 &&
                       W_in == 16 && N <= 65535 && C_out <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && CEIL_DIV(N, 8) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(C_out),
                                  static_cast<unsigned int>(CEIL_DIV(N, 8)));
                  DispatchFloatLdcs<T>(UseDwFwdLdcs(), [&]<bool UseLdcs>() {
                    DepthwiseConv2d3x3S1P1Vec8Kernel<16, T, T, false, UseLdcs>
                        <<<grid, 256, 0, cuda_stream>>>(
                            x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out));
                  });
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(N),
                              static_cast<unsigned int>(C_out));
              DepthwiseConv2d3x3S1P1Full16x16Kernel<T, T, false>
                  <<<grid, 256, 0, cuda_stream>>>(x_ptr, w_ptr, b_ptr, y_ptr,
                                                  static_cast<int32_t>(N),
                                                  static_cast<int32_t>(C_out));
            } else if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in == 8 &&
                       W_in == 8 && CEIL_DIV(N, 4) <= 65535 && C_out <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && CEIL_DIV(N, 32) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(C_out),
                                  static_cast<unsigned int>(CEIL_DIV(N, 32)));
                  DispatchFloatLdcs<T>(UseDwFwdLdcs(), [&]<bool UseLdcs>() {
                    DepthwiseConv2d3x3S1P1Vec8Kernel<8, T, T, false, UseLdcs>
                        <<<grid, 256, 0, cuda_stream>>>(
                            x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out));
                  });
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(CEIL_DIV(N, 4)),
                              static_cast<unsigned int>(C_out));
              DepthwiseConv2d3x3S1P1SmallSharedKernel<8, 4, T, T, false>
                  <<<grid, 256, 0, cuda_stream>>>(x_ptr, w_ptr, b_ptr, y_ptr,
                                                  static_cast<int32_t>(N),
                                                  static_cast<int32_t>(C_out));
            } else if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in == 4 &&
                       W_in == 4 && CEIL_DIV(N, 16) <= 65535 &&
                       C_out <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && UseDepthwiseV13() &&
                    CEIL_DIV(C_out, 32) <= 65535 && CEIL_DIV(N, 8) <= 65535) {
                  const dim3 grid(
                      static_cast<unsigned int>(CEIL_DIV(C_out, 32)),
                      static_cast<unsigned int>(CEIL_DIV(N, 8)));
                  DepthwiseConv2d3x3S1P1Reg4x4Kernel<T, T, false>
                      <<<grid, 256, 0, cuda_stream>>>(
                          x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                          static_cast<int32_t>(C_out));
                  return;
                }
                if (dw_vec_ok && CEIL_DIV(N, 64) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(CEIL_DIV(N, 64)),
                                  static_cast<unsigned int>(C_out));
                  DepthwiseConv2d3x3S1P1Vec4Kernel4x4<T, T, false>
                      <<<grid, 256, 0, cuda_stream>>>(
                          x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                          static_cast<int32_t>(C_out));
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(CEIL_DIV(N, 16)),
                              static_cast<unsigned int>(C_out));
              DepthwiseConv2d3x3S1P1SmallSharedKernel<4, 16, T, T, false>
                  <<<grid, 256, 0, cuda_stream>>>(x_ptr, w_ptr, b_ptr, y_ptr,
                                                  static_cast<int32_t>(N),
                                                  static_cast<int32_t>(C_out));
            } else if (sH == 2 && sW == 2 && pH == 1 && pW == 1 && H_in == 32 &&
                       W_in == 32 && H_out == 16 && W_out == 16 && N <= 65535 &&
                       C_out <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && UseDepthwiseV13() && CEIL_DIV(N, 4) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(C_out),
                                  static_cast<unsigned int>(CEIL_DIV(N, 4)));
                  DispatchFloatLdcs<T>(UseDwFwdLdcs(), [&]<bool UseLdcs>() {
                    DepthwiseConv2d3x3S2P1SharedForwardVecKernel<32, T, UseLdcs>
                        <<<grid, 256, 0, cuda_stream>>>(
                            x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out));
                  });
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(N),
                              static_cast<unsigned int>(C_out));
              DepthwiseConv2d3x3S2P1SharedForwardKernel<32, T>
                  <<<grid, 256, 0, cuda_stream>>>(x_ptr, w_ptr, b_ptr, y_ptr,
                                                  static_cast<int32_t>(N),
                                                  static_cast<int32_t>(C_out));
            } else if (sH == 2 && sW == 2 && pH == 1 && pW == 1 && H_in == 16 &&
                       W_in == 16 && H_out == 8 && W_out == 8 &&
                       CEIL_DIV(N, 4) <= 65535 && C_out <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && UseDepthwiseV13() &&
                    CEIL_DIV(N, 16) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(C_out),
                                  static_cast<unsigned int>(CEIL_DIV(N, 16)));
                  DispatchFloatLdcs<T>(UseDwFwdLdcs(), [&]<bool UseLdcs>() {
                    DepthwiseConv2d3x3S2P1SharedForwardVecKernel<16, T, UseLdcs>
                        <<<grid, 256, 0, cuda_stream>>>(
                            x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out));
                  });
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(CEIL_DIV(N, 4)),
                              static_cast<unsigned int>(C_out));
              DepthwiseConv2d3x3S2P1SharedForwardKernel<16, T>
                  <<<grid, 256, 0, cuda_stream>>>(x_ptr, w_ptr, b_ptr, y_ptr,
                                                  static_cast<int32_t>(N),
                                                  static_cast<int32_t>(C_out));
            } else if (sH == 2 && sW == 2 && pH == 1 && pW == 1 && H_in == 8 &&
                       W_in == 8 && H_out == 4 && W_out == 4 &&
                       CEIL_DIV(N, 16) <= 65535 && C_out <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && UseDepthwiseV13() &&
                    CEIL_DIV(N, 64) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(C_out),
                                  static_cast<unsigned int>(CEIL_DIV(N, 64)));
                  DispatchFloatLdcs<T>(UseDwFwdLdcs(), [&]<bool UseLdcs>() {
                    DepthwiseConv2d3x3S2P1SharedForwardVecKernel<8, T, UseLdcs>
                        <<<grid, 256, 0, cuda_stream>>>(
                            x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out));
                  });
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(CEIL_DIV(N, 16)),
                              static_cast<unsigned int>(C_out));
              DepthwiseConv2d3x3S2P1SharedForwardKernel<8, T>
                  <<<grid, 256, 0, cuda_stream>>>(x_ptr, w_ptr, b_ptr, y_ptr,
                                                  static_cast<int32_t>(N),
                                                  static_cast<int32_t>(C_out));
            } else if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in >= 16 &&
                       W_in >= 16 &&
                       N * CEIL_DIV(H_in, 16) * CEIL_DIV(W_in, 16) <= 65535) {
              const int32_t tiles_h = static_cast<int32_t>(CEIL_DIV(H_in, 16));
              const int32_t tiles_w = static_cast<int32_t>(CEIL_DIV(W_in, 16));
              const int32_t tiles_per_img = tiles_h * tiles_w;
              const dim3 block(16, 16);
              const dim3 grid(static_cast<unsigned int>(N * tiles_per_img),
                              static_cast<unsigned int>(C_out));
              DepthwiseConv2d3x3S1P1SharedForwardKernel<<<grid, block, 0,
                                                          cuda_stream>>>(
                  x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                  static_cast<int32_t>(C_out), static_cast<int32_t>(H_in),
                  static_cast<int32_t>(W_in), tiles_w, tiles_per_img);
            } else {
              constexpr unsigned int kBlock = 256;
              const FastDivMod w_out_div(W_out);
              const FastDivMod hw_out_div(HW_out);
              DepthwiseConv2d3x3ForwardKernel<<<Make2DGrid(N * HW_out, C_out,
                                                           kBlock),
                                                kBlock, 0, cuda_stream>>>(
                  x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(N),
                  static_cast<int32_t>(C_out), static_cast<int32_t>(H_in),
                  static_cast<int32_t>(W_in), static_cast<int32_t>(H_out),
                  w_out_div, hw_out_div, static_cast<int32_t>(sH),
                  static_cast<int32_t>(sW), static_cast<int32_t>(pH),
                  static_cast<int32_t>(pW));
            }
          } else {
            const size_t total = output->NumElements();
            const size_t block_size = common::cuda::ChooseBlockSize(total);
            const dim3 block(static_cast<unsigned int>(block_size));
            const dim3 grid(static_cast<unsigned int>(
                std::min<size_t>(CEIL_DIV(total, block_size), 65535)));
            DepthwiseConv2dForwardKernel<<<grid, block, 0, cuda_stream>>>(
                x_ptr, w_ptr, b_ptr, y_ptr, N, C_out, H_in, W_in, H_out, W_out,
                kH, kW, sH, sW, pH, pW, dH, dW);
          }
          return;
        }

        const bool is_1x1_pointwise =
            (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0 &&
             groups == 1);
        bool bias_applied = false;
        if (is_1x1_pointwise) {
          if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            if (b_ptr == nullptr &&
                LaunchDirect1x1PointwiseMultiImgFwdDxBf16<false, false>(
                    device, w_ptr, x_ptr, y_ptr, N, C_out, C_in, HW_out,
                    cuda_stream)) {
              bias_applied = true;
              return;
            }
          }
          if constexpr (std::is_same_v<T, float>) {
            if (b_ptr == nullptr &&
                LaunchDirect1x1PointwiseMultiImgFwdDxTf32<false, false>(
                    device, w_ptr, x_ptr, y_ptr, N, C_out, C_in, HW_out,
                    cuda_stream)) {
              bias_applied = true;
              return;
            }
          }
          if (N == 1 || HW_out >= GetPointwiseBatchedMinHW()) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(HW_out),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(C_in),
                    .A = x_ptr,
                    .lda = static_cast<int>(HW_out),
                    .B = w_ptr,
                    .ldb = static_cast<int>(C_in),
                    .C = y_ptr,
                    .ldc = static_cast<int>(HW_out),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = static_cast<int>(N),
                    .stride_a = (N > 1) ? C_in * HW_out : 0,
                    .stride_b = 0,
                    .stride_c = (N > 1) ? C_out * HW_out : 0,
                    .input_dtype = dtype,
                    .output_dtype = dtype,
                });
          } else {
            const int64_t M_flat = N * HW_out;
            T *x_flat = static_cast<T *>(GetConvWorkspace(
                device, 0, static_cast<size_t>(C_in * M_flat) * sizeof(T)));
            T *y_flat = static_cast<T *>(GetConvWorkspace(
                device, 1, static_cast<size_t>(C_out * M_flat) * sizeof(T)));

            LaunchPermuteBCHWtoCBHW(x_ptr, x_flat, N, C_in, HW_out,
                                    cuda_stream);

            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(M_flat),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(C_in),
                    .A = x_flat,
                    .lda = static_cast<int>(M_flat),
                    .B = w_ptr,
                    .ldb = static_cast<int>(C_in),
                    .C = y_flat,
                    .ldc = static_cast<int>(M_flat),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 1,
                    .input_dtype = dtype,
                    .output_dtype = dtype,
                });

            LaunchPermuteCBHWtoBCHW(y_flat, b_ptr, y_ptr, N, C_out, HW_out,
                                    cuda_stream);
            bias_applied = true;
          }
        } else if (ShouldUseWinograd4x3(dtype == DataType::kFLOAT32, C_in,
                                        C_out, H_in, W_in, H_out, W_out, kH, kW,
                                        sH, sW, pH, pW, dH, dW, groups)) {
          const int64_t tile_h = (H_in + 3) / 4;
          const int64_t tile_w = (W_in + 3) / 4;
          const int64_t tiles_per_img = tile_h * tile_w;
          const int64_t bytes_per_img = 36 * (C_in + C_out) * tiles_per_img *
                                        static_cast<int64_t>(sizeof(T));
          const int64_t chunk_n = ComputeWinogradChunkN(
              N, bytes_per_img, dtype == DataType::kFLOAT32);
          const int64_t v_plane_max =
              PadWinogradPlaneStride(C_in * chunk_n * tiles_per_img);
          const int64_t m_plane_max =
              PadWinogradPlaneStride(C_out * chunk_n * tiles_per_img);
          const int64_t u_plane = PadWinogradPlaneStride(C_out * C_in);
          T *v_ptr = static_cast<T *>(GetConvWorkspace(
              device, 0, static_cast<size_t>(36 * v_plane_max) * sizeof(T)));
          T *m_ptr = static_cast<T *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(36 * m_plane_max) * sizeof(T)));
          T *u_ptr = static_cast<T *>(GetConvWorkspace(
              device, 2, static_cast<size_t>(36 * u_plane) * sizeof(T)));

          LaunchWinogradF4x3FilterTransform<T, false>(w_ptr, u_ptr, C_out, C_in,
                                                      u_plane, cuda_stream);

          const FastDivMod tw_div(tile_w);
          const FastDivMod tiles_div(tiles_per_img);
          for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
            const int64_t cur_b = std::min(chunk_n, N - b0);
            const int64_t P = cur_b * tiles_per_img;
            const int64_t v_plane = PadWinogradPlaneStride(C_in * P);
            const int64_t m_plane = PadWinogradPlaneStride(C_out * P);
            const FastDivMod p_sub_div(P);
            LaunchWinogradF4x3InputTransform<T>(
                x_ptr + b0 * C_in * H_in * W_in, v_ptr, cur_b, C_in, H_in, W_in,
                tw_div, tiles_div, p_sub_div, v_plane, cuda_stream);

            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(P),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(C_in),
                    .A = v_ptr,
                    .lda = static_cast<int>(P),
                    .B = u_ptr,
                    .ldb = static_cast<int>(C_in),
                    .C = m_ptr,
                    .ldc = static_cast<int>(P),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 36,
                    .stride_a = v_plane,
                    .stride_b = u_plane,
                    .stride_c = m_plane,
                    .input_dtype = dtype,
                    .output_dtype = dtype,
                });

            LaunchWinogradF4x3OutputTransform<T>(
                m_ptr, b_ptr, y_ptr + b0 * C_out * HW_out, cur_b, C_out, H_out,
                W_out, tw_div, tiles_div, m_plane, cuda_stream);
          }
          bias_applied = true;
        } else if (ShouldUseWinograd3x3(C_in, C_out, H_in, W_in, H_out, W_out,
                                        kH, kW, sH, sW, pH, pW, dH, dW,
                                        groups)) {
          const int64_t tile_h = (H_in + 1) / 2;
          const int64_t tile_w = (W_in + 1) / 2;
          const int64_t tiles_per_img = tile_h * tile_w;
          const int64_t bytes_per_img = 16 * (C_in + C_out) * tiles_per_img *
                                        static_cast<int64_t>(sizeof(T));
          const int64_t chunk_n = ComputeWinogradChunkN(
              N, bytes_per_img, dtype == DataType::kFLOAT32);
          const int64_t v_plane_max =
              PadWinogradPlaneStride(C_in * chunk_n * tiles_per_img);
          const int64_t m_plane_max =
              PadWinogradPlaneStride(C_out * chunk_n * tiles_per_img);
          const int64_t u_plane = PadWinogradPlaneStride(C_out * C_in);
          T *v_ptr = static_cast<T *>(GetConvWorkspace(
              device, 0, static_cast<size_t>(16 * v_plane_max) * sizeof(T)));
          T *m_ptr = static_cast<T *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(16 * m_plane_max) * sizeof(T)));
          T *u_ptr = static_cast<T *>(GetConvWorkspace(
              device, 2, static_cast<size_t>(16 * u_plane) * sizeof(T)));

          constexpr unsigned int kBlock = 256;
          const int64_t w_pairs = C_out * C_in;
          WinogradF2x3FilterTransformKernel<T, false>
              <<<static_cast<unsigned int>(
                     std::min<int64_t>(CEIL_DIV(w_pairs, kBlock), 65535)),
                 kBlock, 0, cuda_stream>>>(w_ptr, u_ptr,
                                           static_cast<int32_t>(C_out),
                                           static_cast<int32_t>(C_in), u_plane);

          for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
            const int64_t cur_b = std::min(chunk_n, N - b0);
            const int64_t P = cur_b * tiles_per_img;
            const int64_t v_plane = PadWinogradPlaneStride(C_in * P);
            const int64_t m_plane = PadWinogradPlaneStride(C_out * P);
            LaunchWinogradF2x3InputTransform<T>(
                x_ptr + b0 * C_in * H_in * W_in, v_ptr, cur_b, C_in, H_in, W_in,
                tile_w, tiles_per_img, v_plane, cuda_stream);

            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(P),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(C_in),
                    .A = v_ptr,
                    .lda = static_cast<int>(P),
                    .B = u_ptr,
                    .ldb = static_cast<int>(C_in),
                    .C = m_ptr,
                    .ldc = static_cast<int>(P),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 16,
                    .stride_a = v_plane,
                    .stride_b = u_plane,
                    .stride_c = m_plane,
                    .input_dtype = dtype,
                    .output_dtype = dtype,
                });

            LaunchWinogradF2x3OutputTransform<T>(
                m_ptr, b_ptr, y_ptr + b0 * C_out * HW_out, cur_b, C_out, H_out,
                W_out, tile_w, tiles_per_img, m_plane, cuda_stream);
          }
          bias_applied = true;
        } else {
          if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            if (b_ptr == nullptr &&
                (LaunchDirectConv3x3S1P1CIn3FwdBf16(
                     device, x_ptr, w_ptr, y_ptr, N, C_out, C_in, H_in, W_in,
                     kH, kW, sH, sW, pH, pW, dH, dW, groups, cuda_stream) ||
                 LaunchDirect1x1S2FwdBf16(device, x_ptr, w_ptr, y_ptr, N, C_out,
                                          C_in, H_in, W_in, H_out, W_out, kH,
                                          kW, sH, sW, pH, pW, dH, dW, groups,
                                          cuda_stream) ||
                 LaunchDirectConv3x3S2P1FwdBf16(device, x_ptr, w_ptr, y_ptr, N,
                                                C_out, C_in, H_in, W_in, H_out,
                                                W_out, kH, kW, sH, sW, pH, pW,
                                                dH, dW, groups, cuda_stream))) {
              return;
            }
          }
          const int64_t col_elems_per_img = C_in * kH * kW * HW_out;
          const int64_t y_elems_per_img = (N > 1) ? (C_out * HW_out) : 0;
          const int64_t bytes_per_img = (col_elems_per_img + y_elems_per_img) *
                                        static_cast<int64_t>(sizeof(T));
          const int64_t chunk_n = std::max<int64_t>(
              1, std::min<int64_t>(N, kConvWorkspaceBytes /
                                          std::max<int64_t>(bytes_per_img, 1)));
          T *col_ptr = static_cast<T *>(GetConvWorkspace(
              device, 0,
              static_cast<size_t>(chunk_n * col_elems_per_img) * sizeof(T)));

          T *y_flat_ptr = nullptr;
          if (N > 1) {
            y_flat_ptr = static_cast<T *>(GetConvWorkspace(
                device, 1,
                static_cast<size_t>(chunk_n * C_out * HW_out) * sizeof(T)));
          }

          constexpr unsigned int kBlock = 256;
          const FastDivMod w_out_div(W_out);
          const FastDivMod hw_out_div(HW_out);
          const bool is_3x3_s1_p1 =
              (kH == 3 && kW == 3 && sH == 1 && sW == 1 && pH == 1 && pW == 1 &&
               dH == 1 && dW == 1 && H_in == H_out && W_in == W_out);
          const bool is_3x3_s2_p1 = (kH == 3 && kW == 3 && sH == 2 && sW == 2 &&
                                     pH == 1 && pW == 1 && dH == 1 && dW == 1);
          const bool is_1x1_s2_p0 = (kH == 1 && kW == 1 && sH == 2 && sW == 2 &&
                                     pH == 0 && pW == 0 && dH == 1 && dW == 1);
          for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
            const int64_t cur_b = std::min(chunk_n, N - b0);
            const int64_t M_flat = cur_b * HW_out;
            const int64_t K_total = C_in * kH * kW;

            if (is_3x3_s1_p1) {
              Im2ColFlat3x3S1P1Kernel<<<Make2DGrid(M_flat, C_in, kBlock),
                                        kBlock, 0, cuda_stream>>>(
                  x_ptr + b0 * C_in * H_in * W_in, col_ptr,
                  static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                  static_cast<int32_t>(H_in), w_out_div, hw_out_div);
            } else if (is_3x3_s2_p1) {
              Im2ColFlat3x3S2P1Kernel<<<Make2DGrid(M_flat, C_in, kBlock),
                                        kBlock, 0, cuda_stream>>>(
                  x_ptr + b0 * C_in * H_in * W_in, col_ptr,
                  static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                  static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
                  w_out_div, hw_out_div);
            } else if (is_1x1_s2_p0) {
              LaunchIm2ColFlat1x1S2<T>(x_ptr + b0 * C_in * H_in * W_in, col_ptr,
                                       cur_b, C_in, H_in, W_in, H_out, W_out,
                                       w_out_div, hw_out_div, cuda_stream);
            } else {
              Im2ColGroupedFlatKernel<<<Make2DGrid(M_flat, K_total, kBlock),
                                        kBlock, 0, cuda_stream>>>(
                  x_ptr + b0 * C_in * H_in * W_in, col_ptr,
                  static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                  static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
                  static_cast<int32_t>(kH), static_cast<int32_t>(kW),
                  static_cast<int32_t>(sH), static_cast<int32_t>(sW),
                  static_cast<int32_t>(pH), static_cast<int32_t>(pW),
                  static_cast<int32_t>(dH), static_cast<int32_t>(dW), w_out_div,
                  hw_out_div);
            }

            T *gemm_out_ptr =
                (cur_b == 1) ? (y_ptr + b0 * C_out * HW_out) : y_flat_ptr;
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(M_flat),
                    .n = static_cast<int>(C_out_g),
                    .k = static_cast<int>(K),
                    .A = col_ptr,
                    .lda = static_cast<int>(M_flat),
                    .B = w_ptr,
                    .ldb = static_cast<int>(K),
                    .C = gemm_out_ptr,
                    .ldc = static_cast<int>(M_flat),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = static_cast<int>(groups),
                    .stride_a = (groups > 1) ? K * M_flat : 0,
                    .stride_b = (groups > 1) ? C_out_g * K : 0,
                    .stride_c = (groups > 1) ? C_out_g * M_flat : 0,
                    .input_dtype = dtype,
                    .output_dtype = dtype,
                });

            if (cur_b > 1) {
              LaunchPermuteCBHWtoBCHW(y_flat_ptr, b_ptr,
                                      y_ptr + b0 * C_out * HW_out, cur_b, C_out,
                                      HW_out, cuda_stream);
            } else if (b_ptr != nullptr) {
              const size_t total = static_cast<size_t>(C_out * HW_out);
              const size_t bs = common::cuda::ChooseBlockSize(total);
              AddBiasNCHWKernel<<<std::min<size_t>(CEIL_DIV(total, bs), 65535),
                                  bs, 0, cuda_stream>>>(
                  y_ptr + b0 * C_out * HW_out, b_ptr, 1, C_out, HW_out);
            }
          }
          bias_applied = true;
        }

        if (b_ptr != nullptr && !bias_applied) {
          const size_t total = output->NumElements();
          const size_t block_size = common::cuda::ChooseBlockSize(total);
          const dim3 block(block_size);
          const dim3 grid(std::min<size_t>(CEIL_DIV(total, block_size), 65535));
          AddBiasNCHWKernel<<<grid, block, 0, cuda_stream>>>(y_ptr, b_ptr, N,
                                                             C_out, HW_out);
        }
      },
      "CUDA Conv2dForward");

  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInputImpl(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &accum_grad_input,
    const std::vector<int64_t> &input_dims, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups) {
  CHECK_EQ(input_dims.size(), 4);
  const auto &w_dims = weight->Dims();
  const auto &dy_dims = grad_output->Dims();
  const int64_t N = input_dims[0];
  const int64_t C_in = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t C_out = w_dims[0];
  const int64_t C_in_g = w_dims[1];
  const int64_t kH = w_dims[2];
  const int64_t kW = w_dims[3];
  const int64_t H_out = dy_dims[2];
  const int64_t W_out = dy_dims[3];
  const int64_t HW_out = H_out * W_out;
  const int64_t C_out_g = C_out / groups;
  const int64_t K = C_in_g * kH * kW;

  const auto compute_dtype = weight->Dtype();
  auto device = grad_output->GetDevice();
  auto grad_out_casted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  // Preserve compute_dtype (BF16 in autocast) for activation gradients to match
  // PyTorch AMP and eliminate redundant FP32<->BF16 casts and 2x DRAM traffic.
  const auto output_dtype = compute_dtype;

  const bool is_dw = (groups == C_in && C_in == C_out);
  const bool is_1x1_pw = (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 &&
                          pW == 0 && groups == 1);
  const bool use_wino4 = ShouldUseWinograd4x3(
      compute_dtype == DataType::kFLOAT32, C_in, C_out, H_in, W_in, H_out,
      W_out, kH, kW, sH, sW, pH, pW, dH, dW, groups);
  const bool is_s2_fast =
      !is_dw && !is_1x1_pw && !use_wino4 &&
      !ShouldUseWinograd3x3(C_in, C_out, H_in, W_in, H_out, W_out, kH, kW, sH,
                            sW, pH, pW, dH, dW, groups) &&
      H_in == 2 * H_out && W_in == 2 * W_out && dH == 1 && dW == 1 &&
      ((kH == 3 && kW == 3 && sH == 2 && sW == 2 && pH == 1 && pW == 1) ||
       (kH == 1 && kW == 1 && sH == 2 && sW == 2 && pH == 0 && pW == 0));
  const bool use_accum = accum_grad_input != nullptr &&
                         accum_grad_input->Dtype() == output_dtype &&
                         accum_grad_input->Dims() == input_dims && !is_dw &&
                         (is_1x1_pw || use_wino4 || is_s2_fast);

  auto grad_input =
      use_accum ? accum_grad_input
                : std::make_shared<Tensor>(input_dims, output_dtype, device);
  if (grad_input->NumElements() == 0) {
    return grad_input;
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      compute_dtype,
      [=]<typename T>() {
        const T *w_ptr = static_cast<const T *>(weight->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_out_casted->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());

        if (groups == C_in && C_in == C_out) {
          if (kH == 3 && kW == 3 && dH == 1 && dW == 1) {
            const bool dw_vec_ok =
                UseDepthwiseVec() && !std::is_same_v<T, double> &&
                Is16ByteAligned(dy_ptr) && Is16ByteAligned(dx_ptr);
            if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in == 32 &&
                W_in == 32 && N <= 65535 && C_in <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && CEIL_DIV(N, 2) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(C_in),
                                  static_cast<unsigned int>(CEIL_DIV(N, 2)));
                  DepthwiseConv2d3x3S1P1Vec8Kernel<32, T, T, true>
                      <<<grid, 256, 0, cuda_stream>>>(
                          dy_ptr, w_ptr, static_cast<const T *>(nullptr),
                          dx_ptr, static_cast<int32_t>(N),
                          static_cast<int32_t>(C_in));
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(N),
                              static_cast<unsigned int>(C_in));
              DepthwiseConv2d3x3S1P1Full32x32Kernel<T, T, true>
                  <<<grid, dim3(32, 8), 0, cuda_stream>>>(
                      dy_ptr, w_ptr, static_cast<const T *>(nullptr), dx_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C_in));
            } else if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in == 16 &&
                       W_in == 16 && N <= 65535 && C_in <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && CEIL_DIV(N, 8) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(C_in),
                                  static_cast<unsigned int>(CEIL_DIV(N, 8)));
                  DepthwiseConv2d3x3S1P1Vec8Kernel<16, T, T, true>
                      <<<grid, 256, 0, cuda_stream>>>(
                          dy_ptr, w_ptr, static_cast<const T *>(nullptr),
                          dx_ptr, static_cast<int32_t>(N),
                          static_cast<int32_t>(C_in));
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(N),
                              static_cast<unsigned int>(C_in));
              DepthwiseConv2d3x3S1P1Full16x16Kernel<T, T, true>
                  <<<grid, 256, 0, cuda_stream>>>(
                      dy_ptr, w_ptr, static_cast<const T *>(nullptr), dx_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C_in));
            } else if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in == 8 &&
                       W_in == 8 && CEIL_DIV(N, 4) <= 65535 && C_in <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && CEIL_DIV(N, 32) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(C_in),
                                  static_cast<unsigned int>(CEIL_DIV(N, 32)));
                  DepthwiseConv2d3x3S1P1Vec8Kernel<8, T, T, true>
                      <<<grid, 256, 0, cuda_stream>>>(
                          dy_ptr, w_ptr, static_cast<const T *>(nullptr),
                          dx_ptr, static_cast<int32_t>(N),
                          static_cast<int32_t>(C_in));
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(CEIL_DIV(N, 4)),
                              static_cast<unsigned int>(C_in));
              DepthwiseConv2d3x3S1P1SmallSharedKernel<8, 4, T, T, true>
                  <<<grid, 256, 0, cuda_stream>>>(
                      dy_ptr, w_ptr, static_cast<const T *>(nullptr), dx_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C_in));
            } else if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in == 4 &&
                       W_in == 4 && CEIL_DIV(N, 16) <= 65535 && C_in <= 65535) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && UseDepthwiseV13() &&
                    CEIL_DIV(C_in, 32) <= 65535 && CEIL_DIV(N, 8) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(CEIL_DIV(C_in, 32)),
                                  static_cast<unsigned int>(CEIL_DIV(N, 8)));
                  DepthwiseConv2d3x3S1P1Reg4x4Kernel<T, T, true>
                      <<<grid, 256, 0, cuda_stream>>>(
                          dy_ptr, w_ptr, static_cast<const T *>(nullptr),
                          dx_ptr, static_cast<int32_t>(N),
                          static_cast<int32_t>(C_in));
                  return;
                }
                if (dw_vec_ok && CEIL_DIV(N, 64) <= 65535) {
                  const dim3 grid(static_cast<unsigned int>(CEIL_DIV(N, 64)),
                                  static_cast<unsigned int>(C_in));
                  DepthwiseConv2d3x3S1P1Vec4Kernel4x4<T, T, true>
                      <<<grid, 256, 0, cuda_stream>>>(
                          dy_ptr, w_ptr, static_cast<const T *>(nullptr),
                          dx_ptr, static_cast<int32_t>(N),
                          static_cast<int32_t>(C_in));
                  return;
                }
              }
              const dim3 grid(static_cast<unsigned int>(CEIL_DIV(N, 16)),
                              static_cast<unsigned int>(C_in));
              DepthwiseConv2d3x3S1P1SmallSharedKernel<4, 16, T, T, true>
                  <<<grid, 256, 0, cuda_stream>>>(
                      dy_ptr, w_ptr, static_cast<const T *>(nullptr), dx_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C_in));
            } else if (sH == 1 && sW == 1 && pH == 1 && pW == 1 && H_in >= 16 &&
                       W_in >= 16 &&
                       N * CEIL_DIV(H_in, 16) * CEIL_DIV(W_in, 16) <= 65535) {
              const int32_t tiles_h = static_cast<int32_t>(CEIL_DIV(H_in, 16));
              const int32_t tiles_w = static_cast<int32_t>(CEIL_DIV(W_in, 16));
              const int32_t tiles_per_img = tiles_h * tiles_w;
              const dim3 block(16, 16);
              const dim3 grid(static_cast<unsigned int>(N * tiles_per_img),
                              static_cast<unsigned int>(C_in));
              DepthwiseConv2d3x3S1P1SharedBackwardInputKernel<T, T>
                  <<<grid, block, 0, cuda_stream>>>(
                      w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
                      static_cast<int32_t>(C_in), static_cast<int32_t>(H_in),
                      static_cast<int32_t>(W_in), tiles_w, tiles_per_img);
            } else if (sH == 2 && sW == 2 && pH == 1 && pW == 1 &&
                       H_in == 2 * H_out && W_in == 2 * W_out) {
              if constexpr (!std::is_same_v<T, double>) {
                if (dw_vec_ok && C_in <= 65535) {
                  if (H_in == 32 && W_in == 32) {
                    constexpr int kImgsPerBlk = (sizeof(T) == 2) ? 4 : 2;
                    if (CEIL_DIV(N, kImgsPerBlk) <= 65535) {
                      const dim3 grid(
                          static_cast<unsigned int>(C_in),
                          static_cast<unsigned int>(CEIL_DIV(N, kImgsPerBlk)));
                      DepthwiseConv2d3x3S2P1BackwardInputSharedKernel<32, T, T>
                          <<<grid, 256, 0, cuda_stream>>>(
                              w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
                              static_cast<int32_t>(C_in));
                      return;
                    }
                  } else if (H_in == 16 && W_in == 16) {
                    constexpr int kImgsPerBlk = (sizeof(T) == 2) ? 16 : 8;
                    if (CEIL_DIV(N, kImgsPerBlk) <= 65535) {
                      const dim3 grid(
                          static_cast<unsigned int>(C_in),
                          static_cast<unsigned int>(CEIL_DIV(N, kImgsPerBlk)));
                      DepthwiseConv2d3x3S2P1BackwardInputSharedKernel<16, T, T>
                          <<<grid, 256, 0, cuda_stream>>>(
                              w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
                              static_cast<int32_t>(C_in));
                      return;
                    }
                  } else if (H_in == 8 && W_in == 8) {
                    constexpr int kImgsPerBlk = 32;
                    if (CEIL_DIV(N, kImgsPerBlk) <= 65535) {
                      const dim3 grid(
                          static_cast<unsigned int>(C_in),
                          static_cast<unsigned int>(CEIL_DIV(N, kImgsPerBlk)));
                      DepthwiseConv2d3x3S2P1BackwardInputSharedKernel<8, T, T>
                          <<<grid, 256, 0, cuda_stream>>>(
                              w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
                              static_cast<int32_t>(C_in));
                      return;
                    }
                  }
                }
              }
              constexpr unsigned int kBlock = 256;
              const FastDivMod w_out_div(W_out);
              const FastDivMod hw_out_div(HW_out);
              DepthwiseConv2d3x3S2P1BackwardInputFastKernel<T, T>
                  <<<Make2DGrid(N * HW_out, C_in, kBlock), kBlock, 0,
                     cuda_stream>>>(
                      w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
                      static_cast<int32_t>(C_in), static_cast<int32_t>(H_out),
                      w_out_div, hw_out_div);
            } else {
              constexpr unsigned int kBlock = 256;
              const FastDivMod w_in_div(W_in);
              const FastDivMod hw_in_div(H_in * W_in);
              DepthwiseConv2d3x3BackwardInputKernel<T, T>
                  <<<Make2DGrid(N * H_in * W_in, C_in, kBlock), kBlock, 0,
                     cuda_stream>>>(
                      w_ptr, dy_ptr, dx_ptr, static_cast<int32_t>(N),
                      static_cast<int32_t>(C_in), static_cast<int32_t>(H_in),
                      w_in_div, hw_in_div, static_cast<int32_t>(H_out),
                      static_cast<int32_t>(W_out), static_cast<int32_t>(sH),
                      static_cast<int32_t>(sW), static_cast<int32_t>(pH),
                      static_cast<int32_t>(pW));
            }
          } else {
            const size_t total = grad_input->NumElements();
            const size_t block_size = common::cuda::ChooseBlockSize(total);
            const dim3 block(block_size);
            const dim3 grid(
                std::min<size_t>(CEIL_DIV(total, block_size), 65535));
            DepthwiseConv2dBackwardInputKernel<T, T>
                <<<grid, block, 0, cuda_stream>>>(
                    w_ptr, dy_ptr, dx_ptr, N, C_in, H_in, W_in, H_out, W_out,
                    kH, kW, sH, sW, pH, pW, dH, dW);
          }
          return;
        }

        const bool is_1x1_pointwise =
            (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0 &&
             groups == 1);
        if (is_1x1_pointwise) {
          if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            const bool handled =
                use_accum
                    ? LaunchDirect1x1PointwiseMultiImgFwdDxBf16<true, true>(
                          device, w_ptr, dy_ptr, dx_ptr, N, C_in, C_out, HW_out,
                          cuda_stream)
                    : LaunchDirect1x1PointwiseMultiImgFwdDxBf16<true, false>(
                          device, w_ptr, dy_ptr, dx_ptr, N, C_in, C_out, HW_out,
                          cuda_stream);
            if (handled) {
              return;
            }
          }
          if constexpr (std::is_same_v<T, float>) {
            const bool handled =
                use_accum
                    ? LaunchDirect1x1PointwiseMultiImgFwdDxTf32<true, true>(
                          device, w_ptr, dy_ptr, dx_ptr, N, C_in, C_out, HW_out,
                          cuda_stream)
                    : LaunchDirect1x1PointwiseMultiImgFwdDxTf32<true, false>(
                          device, w_ptr, dy_ptr, dx_ptr, N, C_in, C_out, HW_out,
                          cuda_stream);
            if (handled) {
              return;
            }
          }
          if (N == 1 || HW_out >= GetPointwiseBatchedMinHW()) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kTranspose,
                    .m = static_cast<int>(HW_out),
                    .n = static_cast<int>(C_in),
                    .k = static_cast<int>(C_out),
                    .A = dy_ptr,
                    .lda = static_cast<int>(HW_out),
                    .B = w_ptr,
                    .ldb = static_cast<int>(C_in),
                    .C = dx_ptr,
                    .ldc = static_cast<int>(HW_out),
                    .alpha = 1.0f,
                    .beta = use_accum ? 1.0f : 0.0f,
                    .batch_count = static_cast<int>(N),
                    .stride_a = (N > 1) ? C_out * HW_out : 0,
                    .stride_b = 0,
                    .stride_c = (N > 1) ? C_in * HW_out : 0,
                    .input_dtype = compute_dtype,
                    .output_dtype = output_dtype,
                });
          } else {
            const int64_t M_flat = N * HW_out;
            T *dy_flat = static_cast<T *>(GetConvWorkspace(
                device, 0, static_cast<size_t>(C_out * M_flat) * sizeof(T)));
            T *dx_flat = static_cast<T *>(GetConvWorkspace(
                device, 1, static_cast<size_t>(C_in * M_flat) * sizeof(T)));

            LaunchPermuteBCHWtoCBHW(dy_ptr, dy_flat, N, C_out, HW_out,
                                    cuda_stream);

            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kTranspose,
                    .m = static_cast<int>(M_flat),
                    .n = static_cast<int>(C_in),
                    .k = static_cast<int>(C_out),
                    .A = dy_flat,
                    .lda = static_cast<int>(M_flat),
                    .B = w_ptr,
                    .ldb = static_cast<int>(C_in),
                    .C = dx_flat,
                    .ldc = static_cast<int>(M_flat),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 1,
                    .input_dtype = compute_dtype,
                    .output_dtype = output_dtype,
                });

            if (use_accum) {
              LaunchPermuteCBHWtoBCHW<T, true>(
                  dx_flat, static_cast<const T *>(nullptr), dx_ptr, N, C_in,
                  HW_out, cuda_stream);
            } else {
              LaunchPermuteCBHWtoBCHW<T, false>(
                  dx_flat, static_cast<const T *>(nullptr), dx_ptr, N, C_in,
                  HW_out, cuda_stream);
            }
          }
          return;
        }

        if (ShouldUseWinograd4x3(compute_dtype == DataType::kFLOAT32, C_in,
                                 C_out, H_in, W_in, H_out, W_out, kH, kW, sH,
                                 sW, pH, pW, dH, dW, groups)) {
          const int64_t tile_h = (H_in + 3) / 4;
          const int64_t tile_w = (W_in + 3) / 4;
          const int64_t tiles_per_img = tile_h * tile_w;
          const int64_t bytes_per_img = 36 * (C_out + C_in) * tiles_per_img *
                                        static_cast<int64_t>(sizeof(T));
          const int64_t chunk_n = ComputeWinogradChunkN(
              N, bytes_per_img, compute_dtype == DataType::kFLOAT32);
          const int64_t v_dy_plane_max =
              PadWinogradPlaneStride(C_out * chunk_n * tiles_per_img);
          const int64_t m_dx_plane_max =
              PadWinogradPlaneStride(C_in * chunk_n * tiles_per_img);
          const int64_t u_flip_plane = PadWinogradPlaneStride(C_in * C_out);
          T *v_dy_ptr = static_cast<T *>(GetConvWorkspace(
              device, 0, static_cast<size_t>(36 * v_dy_plane_max) * sizeof(T)));
          T *m_dx_ptr = static_cast<T *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(36 * m_dx_plane_max) * sizeof(T)));
          T *u_flip_ptr = static_cast<T *>(GetConvWorkspace(
              device, 2, static_cast<size_t>(36 * u_flip_plane) * sizeof(T)));

          LaunchWinogradF4x3FilterTransform<T, true>(
              w_ptr, u_flip_ptr, C_out, C_in, u_flip_plane, cuda_stream);

          const FastDivMod tw_div(tile_w);
          const FastDivMod tiles_div(tiles_per_img);
          for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
            const int64_t cur_b = std::min(chunk_n, N - b0);
            const int64_t P = cur_b * tiles_per_img;
            const int64_t v_dy_plane = PadWinogradPlaneStride(C_out * P);
            const int64_t m_dx_plane = PadWinogradPlaneStride(C_in * P);
            const FastDivMod p_sub_div(P);
            LaunchWinogradF4x3InputTransform<T>(
                dy_ptr + b0 * C_out * HW_out, v_dy_ptr, cur_b, C_out, H_out,
                W_out, tw_div, tiles_div, p_sub_div, v_dy_plane, cuda_stream);

            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(P),
                    .n = static_cast<int>(C_in),
                    .k = static_cast<int>(C_out),
                    .A = v_dy_ptr,
                    .lda = static_cast<int>(P),
                    .B = u_flip_ptr,
                    .ldb = static_cast<int>(C_out),
                    .C = m_dx_ptr,
                    .ldc = static_cast<int>(P),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 36,
                    .stride_a = v_dy_plane,
                    .stride_b = u_flip_plane,
                    .stride_c = m_dx_plane,
                    .input_dtype = compute_dtype,
                    .output_dtype = output_dtype,
                });

            if (use_accum) {
              LaunchWinogradF4x3OutputTransform<T, true>(
                  m_dx_ptr, static_cast<const T *>(nullptr),
                  dx_ptr + b0 * C_in * H_in * W_in, cur_b, C_in, H_in, W_in,
                  tw_div, tiles_div, m_dx_plane, cuda_stream);
            } else {
              LaunchWinogradF4x3OutputTransform<T, false>(
                  m_dx_ptr, static_cast<const T *>(nullptr),
                  dx_ptr + b0 * C_in * H_in * W_in, cur_b, C_in, H_in, W_in,
                  tw_div, tiles_div, m_dx_plane, cuda_stream);
            }
          }
          return;
        }

        if (ShouldUseWinograd3x3(C_in, C_out, H_in, W_in, H_out, W_out, kH, kW,
                                 sH, sW, pH, pW, dH, dW, groups)) {
          const int64_t tile_h = (H_in + 1) / 2;
          const int64_t tile_w = (W_in + 1) / 2;
          const int64_t tiles_per_img = tile_h * tile_w;
          const int64_t bytes_per_img = 16 * (C_out + C_in) * tiles_per_img *
                                        static_cast<int64_t>(sizeof(T));
          const int64_t chunk_n = ComputeWinogradChunkN(
              N, bytes_per_img, compute_dtype == DataType::kFLOAT32);
          const int64_t v_dy_plane_max =
              PadWinogradPlaneStride(C_out * chunk_n * tiles_per_img);
          const int64_t m_dx_plane_max =
              PadWinogradPlaneStride(C_in * chunk_n * tiles_per_img);
          const int64_t u_flip_plane = PadWinogradPlaneStride(C_in * C_out);
          T *v_dy_ptr = static_cast<T *>(GetConvWorkspace(
              device, 0, static_cast<size_t>(16 * v_dy_plane_max) * sizeof(T)));
          T *m_dx_ptr = static_cast<T *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(16 * m_dx_plane_max) * sizeof(T)));
          T *u_flip_ptr = static_cast<T *>(GetConvWorkspace(
              device, 2, static_cast<size_t>(16 * u_flip_plane) * sizeof(T)));

          constexpr unsigned int kBlock = 256;
          const int64_t w_pairs = C_out * C_in;
          WinogradF2x3FilterTransformKernel<T, true>
              <<<static_cast<unsigned int>(
                     std::min<int64_t>(CEIL_DIV(w_pairs, kBlock), 65535)),
                 kBlock, 0, cuda_stream>>>(
                  w_ptr, u_flip_ptr, static_cast<int32_t>(C_out),
                  static_cast<int32_t>(C_in), u_flip_plane);

          for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
            const int64_t cur_b = std::min(chunk_n, N - b0);
            const int64_t P = cur_b * tiles_per_img;
            const int64_t v_dy_plane = PadWinogradPlaneStride(C_out * P);
            const int64_t m_dx_plane = PadWinogradPlaneStride(C_in * P);
            LaunchWinogradF2x3InputTransform<T>(
                dy_ptr + b0 * C_out * HW_out, v_dy_ptr, cur_b, C_out, H_out,
                W_out, tile_w, tiles_per_img, v_dy_plane, cuda_stream);

            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(P),
                    .n = static_cast<int>(C_in),
                    .k = static_cast<int>(C_out),
                    .A = v_dy_ptr,
                    .lda = static_cast<int>(P),
                    .B = u_flip_ptr,
                    .ldb = static_cast<int>(C_out),
                    .C = m_dx_ptr,
                    .ldc = static_cast<int>(P),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 16,
                    .stride_a = v_dy_plane,
                    .stride_b = u_flip_plane,
                    .stride_c = m_dx_plane,
                    .input_dtype = compute_dtype,
                    .output_dtype = output_dtype,
                });

            LaunchWinogradF2x3OutputTransform<T>(
                m_dx_ptr, static_cast<const T *>(nullptr),
                dx_ptr + b0 * C_in * H_in * W_in, cur_b, C_in, H_in, W_in,
                tile_w, tiles_per_img, m_dx_plane, cuda_stream);
          }
          return;
        }

        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          if (LaunchDirect1x1S2BwdInputBf16(
                  device, w_ptr, dy_ptr, dx_ptr, use_accum, N, C_out, C_in,
                  H_in, W_in, H_out, W_out, kH, kW, sH, sW, pH, pW, dH, dW,
                  groups, cuda_stream) ||
              LaunchDirectConv3x3S2P1BwdInputBf16(
                  device, w_ptr, dy_ptr, dx_ptr, use_accum, N, C_out, C_in,
                  H_in, W_in, H_out, W_out, kH, kW, sH, sW, pH, pW, dH, dW,
                  groups, cuda_stream)) {
            return;
          }
        }

        const int64_t dcol_elems_per_img = C_in * kH * kW * HW_out;
        const int64_t dy_elems_per_img = (N > 1) ? (C_out * HW_out) : 0;
        const int64_t bytes_per_img = (dcol_elems_per_img + dy_elems_per_img) *
                                      static_cast<int64_t>(sizeof(T));
        const int64_t chunk_n = std::max<int64_t>(
            1, std::min<int64_t>(N, kConvWorkspaceBytes /
                                        std::max<int64_t>(bytes_per_img, 1)));
        T *dcol_ptr = static_cast<T *>(GetConvWorkspace(
            device, 0,
            static_cast<size_t>(chunk_n * dcol_elems_per_img) * sizeof(T)));

        T *dy_flat_ptr = nullptr;
        if (N > 1) {
          dy_flat_ptr = static_cast<T *>(GetConvWorkspace(
              device, 1,
              static_cast<size_t>(chunk_n * C_out * HW_out) * sizeof(T)));
        }

        constexpr unsigned int kBlock = 256;
        const FastDivMod w_in_div(W_in);
        const FastDivMod hw_in_div(H_in * W_in);
        const bool is_3x3_s1_p1 =
            (kH == 3 && kW == 3 && sH == 1 && sW == 1 && pH == 1 && pW == 1 &&
             dH == 1 && dW == 1 && H_in == H_out && W_in == W_out);

        for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
          const int64_t cur_b = std::min(chunk_n, N - b0);
          const int64_t M_flat = cur_b * HW_out;
          const T *a_gemm_ptr = nullptr;
          if (cur_b == 1) {
            a_gemm_ptr = dy_ptr + b0 * C_out * HW_out;
          } else {
            LaunchPermuteBCHWtoCBHW(dy_ptr + b0 * C_out * HW_out, dy_flat_ptr,
                                    cur_b, C_out, HW_out, cuda_stream);
            a_gemm_ptr = dy_flat_ptr;
          }

          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kNoTranspose,
                  .trans_b = GemmTranspose::kTranspose,
                  .m = static_cast<int>(M_flat),
                  .n = static_cast<int>(K),
                  .k = static_cast<int>(C_out_g),
                  .A = a_gemm_ptr,
                  .lda = static_cast<int>(M_flat),
                  .B = w_ptr,
                  .ldb = static_cast<int>(K),
                  .C = dcol_ptr,
                  .ldc = static_cast<int>(M_flat),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = static_cast<int>(groups),
                  .stride_a = (groups > 1) ? C_out_g * M_flat : 0,
                  .stride_b = (groups > 1) ? C_out_g * K : 0,
                  .stride_c = (groups > 1) ? K * M_flat : 0,
                  .input_dtype = compute_dtype,
                  .output_dtype = output_dtype,
              });

          const int64_t M_in = cur_b * H_in * W_in;
          const bool is_3x3_s2_p1 = (kH == 3 && kW == 3 && sH == 2 && sW == 2 &&
                                     pH == 1 && pW == 1 && dH == 1 && dW == 1);
          const bool is_1x1_s2_p0 = (kH == 1 && kW == 1 && sH == 2 && sW == 2 &&
                                     pH == 0 && pW == 0 && dH == 1 && dW == 1);
          if (is_3x3_s1_p1) {
            Col2ImFlat3x3S1P1Kernel<<<Make2DGrid(M_in, C_in, kBlock), kBlock, 0,
                                      cuda_stream>>>(
                dcol_ptr, dx_ptr + b0 * C_in * H_in * W_in,
                static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                static_cast<int32_t>(H_in), w_in_div, hw_in_div);
          } else if (is_3x3_s2_p1) {
            if (H_in == 2 * H_out && W_in == 2 * W_out) {
              const FastDivMod w_out_div(W_out);
              const FastDivMod hw_out_div(HW_out);
              if (use_accum) {
                Col2ImFlat3x3S2P1FastKernel<T, true>
                    <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                       cuda_stream>>>(
                        dcol_ptr, dx_ptr + b0 * C_in * H_in * W_in,
                        static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                        static_cast<int32_t>(H_out), w_out_div, hw_out_div);
              } else {
                Col2ImFlat3x3S2P1FastKernel<T, false>
                    <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                       cuda_stream>>>(
                        dcol_ptr, dx_ptr + b0 * C_in * H_in * W_in,
                        static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                        static_cast<int32_t>(H_out), w_out_div, hw_out_div);
              }
            } else {
              Col2ImFlat3x3S2P1Kernel<<<Make2DGrid(M_in, C_in, kBlock), kBlock,
                                        0, cuda_stream>>>(
                  dcol_ptr, dx_ptr + b0 * C_in * H_in * W_in,
                  static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                  static_cast<int32_t>(H_in), w_in_div, hw_in_div,
                  static_cast<int32_t>(H_out), static_cast<int32_t>(W_out));
            }
          } else if (is_1x1_s2_p0) {
            if (H_in == 2 * H_out && W_in == 2 * W_out) {
              T *dx_chunk = dx_ptr + b0 * C_in * H_in * W_in;
              if constexpr (sizeof(T) == 2) {
                if ((W_out & 3) == 0 && Is16ByteAligned(dcol_ptr) &&
                    Is16ByteAligned(dx_chunk)) {
                  const int64_t W_v = W_out / 4;
                  const int64_t HW_v = H_out * W_v;
                  if (use_accum) {
                    Col2ImFlat1x1S2Vec4Kernel<T, true>
                        <<<Make2DGrid(cur_b * HW_v, C_in, kBlock), kBlock, 0,
                           cuda_stream>>>(
                            dcol_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                            static_cast<int32_t>(C_in),
                            static_cast<int32_t>(H_out), FastDivMod(W_v),
                            ExactLog2OrNeg1(W_v), FastDivMod(HW_v),
                            ExactLog2OrNeg1(HW_v));
                  } else {
                    Col2ImFlat1x1S2Vec4Kernel<T, false>
                        <<<Make2DGrid(cur_b * HW_v, C_in, kBlock), kBlock, 0,
                           cuda_stream>>>(
                            dcol_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                            static_cast<int32_t>(C_in),
                            static_cast<int32_t>(H_out), FastDivMod(W_v),
                            ExactLog2OrNeg1(W_v), FastDivMod(HW_v),
                            ExactLog2OrNeg1(HW_v));
                  }
                  continue;
                }
              }
              const FastDivMod w_out_div(W_out);
              const FastDivMod hw_out_div(HW_out);
              if (use_accum) {
                Col2ImFlat1x1S2FastKernel<T, true>
                    <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                       cuda_stream>>>(
                        dcol_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                        static_cast<int32_t>(C_in), static_cast<int32_t>(H_out),
                        w_out_div, hw_out_div);
              } else {
                Col2ImFlat1x1S2FastKernel<T, false>
                    <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                       cuda_stream>>>(
                        dcol_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                        static_cast<int32_t>(C_in), static_cast<int32_t>(H_out),
                        w_out_div, hw_out_div);
              }
            } else {
              Col2ImFlat1x1S2Kernel<<<Make2DGrid(M_in, C_in, kBlock), kBlock, 0,
                                      cuda_stream>>>(
                  dcol_ptr, dx_ptr + b0 * C_in * H_in * W_in,
                  static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                  w_in_div, hw_in_div, static_cast<int32_t>(H_out),
                  static_cast<int32_t>(W_out));
            }
          } else {
            Col2ImFlatKernel<<<Make2DGrid(M_in, C_in, kBlock), kBlock, 0,
                               cuda_stream>>>(
                dcol_ptr, dx_ptr + b0 * C_in * H_in * W_in,
                static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                static_cast<int32_t>(H_in), w_in_div, hw_in_div,
                static_cast<int32_t>(kH), static_cast<int32_t>(kW),
                static_cast<int32_t>(sH), static_cast<int32_t>(sW),
                static_cast<int32_t>(pH), static_cast<int32_t>(pW),
                static_cast<int32_t>(dH), static_cast<int32_t>(dW),
                static_cast<int32_t>(H_out), static_cast<int32_t>(W_out));
          }
        }
      },
      "CUDA Conv2dBackwardInput");

  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups) {
  return Conv2dBackwardInputImpl(weight, grad_output, nullptr, input_dims, sH,
                                 sW, pH, pW, dH, dW, groups);
}

std::shared_ptr<Tensor> Conv2dBackwardInputAccum(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &accum_grad_input,
    const std::vector<int64_t> &input_dims, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups) {
  return Conv2dBackwardInputImpl(weight, grad_output, accum_grad_input,
                                 input_dims, sH, sW, pH, pW, dH, dW, groups);
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups) {
  const auto &in_dims = input->Dims();
  const auto &dy_dims = grad_output->Dims();
  const int64_t N = in_dims[0];
  const int64_t C_in = in_dims[1];
  const int64_t H_in = in_dims[2];
  const int64_t W_in = in_dims[3];
  const int64_t C_out = weight_dims[0];
  const int64_t C_in_g = weight_dims[1];
  const int64_t kH = weight_dims[2];
  const int64_t kW = weight_dims[3];
  const int64_t H_out = dy_dims[2];
  const int64_t W_out = dy_dims[3];
  const int64_t HW_out = H_out * W_out;
  const int64_t C_out_g = C_out / groups;
  const int64_t K = C_in_g * kH * kW;

  const auto compute_dtype = input->Dtype();
  auto device = grad_output->GetDevice();
  auto grad_out_casted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, output_dtype, device);
  if (grad_weight->NumElements() == 0) {
    return grad_weight;
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {compute_dtype, output_dtype},
      [=]<typename TIn, typename TOut>() {
        const TIn *x_ptr = static_cast<const TIn *>(input->DataPtr());
        const TIn *dy_ptr =
            static_cast<const TIn *>(grad_out_casted->DataPtr());
        TOut *dw_ptr = static_cast<TOut *>(grad_weight->DataPtr());

        if (groups == C_in && C_in == C_out) {
          constexpr int kBlockSize = 256;
          const FastDivMod w_out_div(W_out);
          const FastDivMod hw_out_div(HW_out);
          if (kH == 3 && kW == 3 && dH == 1 && dW == 1) {
            const int64_t M = N * HW_out;
            const bool is_s1_p1 = (sH == 1 && sW == 1 && pH == 1 && pW == 1 &&
                                   H_in == H_out && W_in == W_out);
            const bool use_shared_dw =
                is_s1_p1 &&
                ((H_in == 32 && W_in == 32) || (H_in == 16 && W_in == 16) ||
                 (H_in == 8 && W_in == 8) || (H_in == 4 && W_in == 4));
            const bool dw_bw_vec_ok = UseDepthwiseVec() &&
                                      Is16ByteAligned(x_ptr) &&
                                      Is16ByteAligned(dy_ptr);
            const bool is_s2_p1 = (sH == 2 && sW == 2 && pH == 1 && pW == 1 &&
                                   H_in == 2 * H_out && W_in == 2 * W_out);
            const bool use_shared_s2_dw =
                is_s2_p1 &&
                ((H_in == 32 && W_in == 32) || (H_in == 16 && W_in == 16) ||
                 (H_in == 8 && W_in == 8));
            int64_t blocks_per_c = 1;
            int64_t wave_b = 0;
            if (use_shared_dw || use_shared_s2_dw) {
              int64_t imgs_per_iter = 1;
              if (use_shared_dw) {
                if (H_in == 32) {
                  imgs_per_iter = (dw_bw_vec_ok && sizeof(TIn) == 2) ? 2 : 1;
                } else if (H_in == 16) {
                  imgs_per_iter = (dw_bw_vec_ok && sizeof(TIn) == 2)
                                      ? 8
                                      : (dw_bw_vec_ok ? 4 : 1);
                } else if (H_in == 8) {
                  imgs_per_iter = (dw_bw_vec_ok && sizeof(TIn) == 2)
                                      ? 32
                                      : (dw_bw_vec_ok ? 16 : 4);
                } else {
                  imgs_per_iter = 64;
                }
              } else {
                const int64_t side_out = H_in / 2;
                imgs_per_iter = std::max<int64_t>(
                    1, 256 / std::max<int64_t>(side_out * side_out, 1));
              }
              wave_b =
                  ChooseDwWaveSplitBlocks(N, C_out, M, imgs_per_iter,
                                          GetConvDeviceSmCount(device.index()));
            }
            if (wave_b > 0) {
              blocks_per_c = wave_b;
            } else if (M > 4096 && C_out < 512) {
              const int64_t target =
                  std::max<int64_t>(1, 1024 / std::max<int64_t>(C_out, 1));
              blocks_per_c = std::min<int64_t>(
                  std::min<int64_t>(CEIL_DIV(M, 4096), target), 32);
            }
            if (use_shared_dw || use_shared_s2_dw) {
              blocks_per_c = std::min<int64_t>(blocks_per_c, N);
            }
            float *partial_ptr = nullptr;
            if (blocks_per_c > 1) {
              partial_ptr = static_cast<float *>(GetConvWorkspace(
                  device, 2,
                  static_cast<size_t>(C_out * blocks_per_c * 9) *
                      sizeof(float)));
            }
            const dim3 grid(static_cast<unsigned int>(blocks_per_c),
                            static_cast<unsigned int>(C_out));
            const dim3 grid_c_inner(static_cast<unsigned int>(C_out),
                                    static_cast<unsigned int>(blocks_per_c));
            if (use_shared_dw && H_in == 32) {
              if constexpr (!std::is_same_v<TIn, double> &&
                            (std::is_same_v<TOut, float> ||
                             std::is_same_v<TOut, TIn>)) {
                if (dw_bw_vec_ok) {
                  if constexpr (sizeof(TIn) == 2) {
                    DepthwiseConv2d3x3S1P1SharedBackwardWeightVec8Kernel<
                        32, TIn, TOut>
                        <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                            x_ptr, dy_ptr, partial_ptr, dw_ptr,
                            static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  } else {
                    DispatchFloatLdcs<TIn>(
                        UseDwBwdwLdcs(), [&]<bool UseLdcs>() {
                          DepthwiseConv2d3x3S1P1SharedBackwardWeightVec4Kernel<
                              32, TIn, TOut, UseLdcs>
                              <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                                  x_ptr, dy_ptr, partial_ptr, dw_ptr,
                                  static_cast<int32_t>(N),
                                  static_cast<int32_t>(C_out),
                                  static_cast<int32_t>(blocks_per_c));
                        });
                  }
                  if (blocks_per_c > 1) {
                    const int64_t total_w = C_out * 9;
                    DepthwiseConv2d3x3BackwardWeightFinalizeKernel<TOut>
                        <<<static_cast<unsigned int>(CEIL_DIV(total_w, 128)),
                           128, 0, cuda_stream>>>(
                            partial_ptr, dw_ptr, static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  }
                  return;
                }
              }
              DepthwiseConv2d3x3S1P1SharedBackwardWeightKernel<32, TIn, TOut>
                  <<<grid, kBlockSize, 0, cuda_stream>>>(
                      x_ptr, dy_ptr, partial_ptr, dw_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C_out),
                      static_cast<int32_t>(blocks_per_c));
            } else if (use_shared_dw && H_in == 16) {
              if constexpr (!std::is_same_v<TIn, double> &&
                            (std::is_same_v<TOut, float> ||
                             std::is_same_v<TOut, TIn>)) {
                if (dw_bw_vec_ok) {
                  if constexpr (sizeof(TIn) == 2) {
                    DepthwiseConv2d3x3S1P1SharedBackwardWeightVec8Kernel<
                        16, TIn, TOut>
                        <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                            x_ptr, dy_ptr, partial_ptr, dw_ptr,
                            static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  } else {
                    DispatchFloatLdcs<TIn>(
                        UseDwBwdwLdcs(), [&]<bool UseLdcs>() {
                          DepthwiseConv2d3x3S1P1SharedBackwardWeightVec4Kernel<
                              16, TIn, TOut, UseLdcs>
                              <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                                  x_ptr, dy_ptr, partial_ptr, dw_ptr,
                                  static_cast<int32_t>(N),
                                  static_cast<int32_t>(C_out),
                                  static_cast<int32_t>(blocks_per_c));
                        });
                  }
                  if (blocks_per_c > 1) {
                    const int64_t total_w = C_out * 9;
                    DepthwiseConv2d3x3BackwardWeightFinalizeKernel<TOut>
                        <<<static_cast<unsigned int>(CEIL_DIV(total_w, 128)),
                           128, 0, cuda_stream>>>(
                            partial_ptr, dw_ptr, static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  }
                  return;
                }
              }
              DepthwiseConv2d3x3S1P1SharedBackwardWeightKernel<16, TIn, TOut>
                  <<<grid, kBlockSize, 0, cuda_stream>>>(
                      x_ptr, dy_ptr, partial_ptr, dw_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C_out),
                      static_cast<int32_t>(blocks_per_c));
            } else if (use_shared_dw && H_in == 8) {
              if constexpr (!std::is_same_v<TIn, double> &&
                            (std::is_same_v<TOut, float> ||
                             std::is_same_v<TOut, TIn>)) {
                if (dw_bw_vec_ok) {
                  if constexpr (sizeof(TIn) == 2) {
                    DepthwiseConv2d3x3S1P1SharedBackwardWeightVec8Kernel<8, TIn,
                                                                         TOut>
                        <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                            x_ptr, dy_ptr, partial_ptr, dw_ptr,
                            static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  } else {
                    DispatchFloatLdcs<TIn>(
                        UseDwBwdwLdcs(), [&]<bool UseLdcs>() {
                          DepthwiseConv2d3x3S1P1SharedBackwardWeightVec4Kernel<
                              8, TIn, TOut, UseLdcs>
                              <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                                  x_ptr, dy_ptr, partial_ptr, dw_ptr,
                                  static_cast<int32_t>(N),
                                  static_cast<int32_t>(C_out),
                                  static_cast<int32_t>(blocks_per_c));
                        });
                  }
                  if (blocks_per_c > 1) {
                    const int64_t total_w = C_out * 9;
                    DepthwiseConv2d3x3BackwardWeightFinalizeKernel<TOut>
                        <<<static_cast<unsigned int>(CEIL_DIV(total_w, 128)),
                           128, 0, cuda_stream>>>(
                            partial_ptr, dw_ptr, static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  }
                  return;
                }
              }
              DepthwiseConv2d3x3S1P1SharedBackwardWeightKernel<8, TIn, TOut>
                  <<<grid, kBlockSize, 0, cuda_stream>>>(
                      x_ptr, dy_ptr, partial_ptr, dw_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C_out),
                      static_cast<int32_t>(blocks_per_c));
            } else if (use_shared_dw && H_in == 4 && dw_bw_vec_ok &&
                       !std::is_same_v<TIn, double> &&
                       (std::is_same_v<TOut, float> ||
                        std::is_same_v<TOut, TIn>)) {
              if constexpr (!std::is_same_v<TIn, double> &&
                            (std::is_same_v<TOut, float> ||
                             std::is_same_v<TOut, TIn>)) {
                if (UseDepthwiseV13()) {
                  DepthwiseConv2d3x3S1P1RegBackwardWeight4x4Kernel<TIn, TOut>
                      <<<grid_c_inner, 128, 0, cuda_stream>>>(
                          x_ptr, dy_ptr, partial_ptr, dw_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C_out),
                          static_cast<int32_t>(blocks_per_c));
                } else {
                  DepthwiseConv2d3x3S1P1SharedBackwardWeightVec4Kernel<4, TIn,
                                                                       TOut>
                      <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                          x_ptr, dy_ptr, partial_ptr, dw_ptr,
                          static_cast<int32_t>(N), static_cast<int32_t>(C_out),
                          static_cast<int32_t>(blocks_per_c));
                }
              }
            } else if (use_shared_s2_dw && H_in == 32) {
              if constexpr (!std::is_same_v<TIn, double> &&
                            (std::is_same_v<TOut, float> ||
                             std::is_same_v<TOut, TIn>)) {
                if (dw_bw_vec_ok && UseDepthwiseV13() && sizeof(TIn) == 4 &&
                    (N / blocks_per_c) >= 4) {
                  DispatchFloatLdcs<TIn>(UseDwBwdwLdcs(), [&]<bool UseLdcs>() {
                    DepthwiseConv2d3x3S2P1SharedBackwardWeightVecKernel<
                        32, TIn, TOut, UseLdcs>
                        <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                            x_ptr, dy_ptr, partial_ptr, dw_ptr,
                            static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  });
                  if (blocks_per_c > 1) {
                    const int64_t total_w = C_out * 9;
                    DepthwiseConv2d3x3BackwardWeightFinalizeKernel<TOut>
                        <<<static_cast<unsigned int>(CEIL_DIV(total_w, 128)),
                           128, 0, cuda_stream>>>(
                            partial_ptr, dw_ptr, static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  }
                  return;
                }
              }
              DispatchFloatLdcs<TIn>(UseDwBwdwLdcs(), [&]<bool UseLdcs>() {
                DepthwiseConv2d3x3S2P1SharedBackwardWeightKernel<32, TIn, TOut,
                                                                 UseLdcs>
                    <<<grid, kBlockSize, 0, cuda_stream>>>(
                        x_ptr, dy_ptr, partial_ptr, dw_ptr,
                        static_cast<int32_t>(N), static_cast<int32_t>(C_out),
                        static_cast<int32_t>(blocks_per_c));
              });
            } else if (use_shared_s2_dw && H_in == 16) {
              if constexpr (!std::is_same_v<TIn, double> &&
                            (std::is_same_v<TOut, float> ||
                             std::is_same_v<TOut, TIn>)) {
                if (dw_bw_vec_ok && (N / blocks_per_c) >= 16) {
                  DispatchFloatLdcs<TIn>(UseDwBwdwLdcs(), [&]<bool UseLdcs>() {
                    DepthwiseConv2d3x3S2P1SharedBackwardWeightVecKernel<
                        16, TIn, TOut, UseLdcs>
                        <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                            x_ptr, dy_ptr, partial_ptr, dw_ptr,
                            static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  });
                  if (blocks_per_c > 1) {
                    const int64_t total_w = C_out * 9;
                    DepthwiseConv2d3x3BackwardWeightFinalizeKernel<TOut>
                        <<<static_cast<unsigned int>(CEIL_DIV(total_w, 128)),
                           128, 0, cuda_stream>>>(
                            partial_ptr, dw_ptr, static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  }
                  return;
                }
              }
              DispatchFloatLdcs<TIn>(UseDwBwdwLdcs(), [&]<bool UseLdcs>() {
                DepthwiseConv2d3x3S2P1SharedBackwardWeightKernel<16, TIn, TOut,
                                                                 UseLdcs>
                    <<<grid, kBlockSize, 0, cuda_stream>>>(
                        x_ptr, dy_ptr, partial_ptr, dw_ptr,
                        static_cast<int32_t>(N), static_cast<int32_t>(C_out),
                        static_cast<int32_t>(blocks_per_c));
              });
            } else if (use_shared_s2_dw && H_in == 8) {
              if constexpr (!std::is_same_v<TIn, double> &&
                            (std::is_same_v<TOut, float> ||
                             std::is_same_v<TOut, TIn>)) {
                if (dw_bw_vec_ok && UseDepthwiseV13() &&
                    (N / blocks_per_c) >= 32) {
                  DispatchFloatLdcs<TIn>(UseDwBwdwLdcs(), [&]<bool UseLdcs>() {
                    DepthwiseConv2d3x3S2P1SharedBackwardWeightVecKernel<
                        8, TIn, TOut, UseLdcs>
                        <<<grid_c_inner, kBlockSize, 0, cuda_stream>>>(
                            x_ptr, dy_ptr, partial_ptr, dw_ptr,
                            static_cast<int32_t>(N),
                            static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  });
                  if (blocks_per_c > 1) {
                    const int64_t total_w = C_out * 9;
                    DepthwiseConv2d3x3BackwardWeightFinalizeKernel<TOut>
                        <<<static_cast<unsigned int>(CEIL_DIV(total_w, 128)),
                           128, 0, cuda_stream>>>(
                            partial_ptr, dw_ptr, static_cast<int32_t>(C_out),
                            static_cast<int32_t>(blocks_per_c));
                  }
                  return;
                }
              }
              DispatchFloatLdcs<TIn>(UseDwBwdwLdcs(), [&]<bool UseLdcs>() {
                DepthwiseConv2d3x3S2P1SharedBackwardWeightKernel<8, TIn, TOut,
                                                                 UseLdcs>
                    <<<grid, kBlockSize, 0, cuda_stream>>>(
                        x_ptr, dy_ptr, partial_ptr, dw_ptr,
                        static_cast<int32_t>(N), static_cast<int32_t>(C_out),
                        static_cast<int32_t>(blocks_per_c));
              });
            } else {
              DepthwiseConv2d3x3BackwardWeightPartialKernel<kBlockSize, TIn,
                                                            TOut>
                  <<<grid, kBlockSize, 0, cuda_stream>>>(
                      x_ptr, dy_ptr, partial_ptr, dw_ptr,
                      static_cast<int32_t>(N), static_cast<int32_t>(C_out),
                      static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
                      w_out_div, hw_out_div, static_cast<int32_t>(sH),
                      static_cast<int32_t>(sW), static_cast<int32_t>(pH),
                      static_cast<int32_t>(pW),
                      static_cast<int32_t>(blocks_per_c));
            }
            if (blocks_per_c > 1) {
              const int64_t total_w = C_out * 9;
              DepthwiseConv2d3x3BackwardWeightFinalizeKernel<TOut>
                  <<<static_cast<unsigned int>(CEIL_DIV(total_w, 128)), 128, 0,
                     cuda_stream>>>(partial_ptr, dw_ptr,
                                    static_cast<int32_t>(C_out),
                                    static_cast<int32_t>(blocks_per_c));
            }
          } else {
            const int64_t total_weights = C_out * kH * kW;
            DepthwiseConv2dBackwardWeightKernel<kBlockSize, TIn, TOut>
                <<<static_cast<unsigned int>(total_weights), kBlockSize, 0,
                   cuda_stream>>>(
                    x_ptr, dy_ptr, dw_ptr, static_cast<int32_t>(N),
                    static_cast<int32_t>(C_out), static_cast<int32_t>(H_in),
                    static_cast<int32_t>(W_in), w_out_div, hw_out_div,
                    static_cast<int32_t>(kH), static_cast<int32_t>(kW),
                    static_cast<int32_t>(sH), static_cast<int32_t>(sW),
                    static_cast<int32_t>(pH), static_cast<int32_t>(pW),
                    static_cast<int32_t>(dH), static_cast<int32_t>(dW));
          }
          return;
        }

        const bool is_1x1_pointwise =
            (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0 &&
             groups == 1);
        if (is_1x1_pointwise) {
          if (N == 1) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(C_in),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(HW_out),
                    .A = x_ptr,
                    .lda = static_cast<int>(HW_out),
                    .B = dy_ptr,
                    .ldb = static_cast<int>(HW_out),
                    .C = dw_ptr,
                    .ldc = static_cast<int>(C_in),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 1,
                    .input_dtype = compute_dtype,
                    .output_dtype = output_dtype,
                });
            return;
          }

          if constexpr (std::is_same_v<TIn, __nv_bfloat16> &&
                        std::is_same_v<TOut, float>) {
            if (LaunchDirect1x1PointwiseStridedNDwBf16(device, x_ptr, dy_ptr,
                                                       dw_ptr, N, C_out, C_in,
                                                       HW_out, cuda_stream)) {
              return;
            }
          }
          if constexpr (std::is_same_v<TIn, float> &&
                        std::is_same_v<TOut, float>) {
            if (LaunchDirect1x1PointwiseStridedNDwTf32(device, x_ptr, dy_ptr,
                                                       dw_ptr, N, C_out, C_in,
                                                       HW_out, cuda_stream)) {
              return;
            }
          }

          const int64_t w_elems = C_out * C_in;
          const int64_t batched_dw_bytes =
              N * w_elems * static_cast<int64_t>(sizeof(float));
          constexpr int64_t kMaxBatchedDwBytes = 32LL << 20;
          if (AllowPointwiseBatchedBackwardWeight() &&
              HW_out >= GetPointwiseBatchedMinHW() &&
              w_elems <= 2 * (C_in + C_out) * HW_out &&
              batched_dw_bytes <=
                  std::min<int64_t>(kConvWorkspaceBytes, kMaxBatchedDwBytes)) {
            float *dw_batch = static_cast<float *>(GetConvWorkspace(
                device, 0, static_cast<size_t>(batched_dw_bytes)));
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(C_in),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(HW_out),
                    .A = x_ptr,
                    .lda = static_cast<int>(HW_out),
                    .B = dy_ptr,
                    .ldb = static_cast<int>(HW_out),
                    .C = dw_batch,
                    .ldc = static_cast<int>(C_in),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = static_cast<int>(N),
                    .stride_a = C_in * HW_out,
                    .stride_b = C_out * HW_out,
                    .stride_c = w_elems,
                    .input_dtype = compute_dtype,
                    .output_dtype = DataType::kFLOAT32,
                });
            LaunchReduceBatchSum<TOut>(dw_batch, dw_ptr, N, w_elems,
                                       cuda_stream);
            return;
          }

          const int64_t elems_per_img = (C_in + C_out) * HW_out;
          const int64_t bytes_per_img =
              elems_per_img * static_cast<int64_t>(sizeof(TIn));
          const int64_t chunk_n = std::max<int64_t>(
              1, std::min<int64_t>(N, kConvWorkspaceBytes /
                                          std::max<int64_t>(bytes_per_img, 1)));
          TIn *x_perm = static_cast<TIn *>(GetConvWorkspace(
              device, 0,
              static_cast<size_t>(C_in * chunk_n * HW_out) * sizeof(TIn)));
          TIn *dy_perm = static_cast<TIn *>(GetConvWorkspace(
              device, 1,
              static_cast<size_t>(C_out * chunk_n * HW_out) * sizeof(TIn)));

          for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
            const int64_t cur_b = std::min(chunk_n, N - b0);
            const int64_t M_flat = cur_b * HW_out;

            LaunchPermuteBCHWtoCBHW(x_ptr + b0 * C_in * HW_out, x_perm, cur_b,
                                    C_in, HW_out, cuda_stream);
            LaunchPermuteBCHWtoCBHW(dy_ptr + b0 * C_out * HW_out, dy_perm,
                                    cur_b, C_out, HW_out, cuda_stream);

            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(C_in),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(M_flat),
                    .A = x_perm,
                    .lda = static_cast<int>(M_flat),
                    .B = dy_perm,
                    .ldb = static_cast<int>(M_flat),
                    .C = dw_ptr,
                    .ldc = static_cast<int>(C_in),
                    .alpha = 1.0f,
                    .beta = (b0 == 0) ? 0.0f : 1.0f,
                    .batch_count = 1,
                    .input_dtype = compute_dtype,
                    .output_dtype = output_dtype,
                });
          }
          return;
        }

        if (ShouldUseWinograd4x3(compute_dtype == DataType::kFLOAT32, C_in,
                                 C_out, H_in, W_in, H_out, W_out, kH, kW, sH,
                                 sW, pH, pW, dH, dW, groups)) {
          const int64_t tile_h = (H_in + 3) / 4;
          const int64_t tile_w = (W_in + 3) / 4;
          const int64_t tiles_per_img = tile_h * tile_w;
          const int64_t bytes_per_img = 36 * (C_in + C_out) * tiles_per_img *
                                        static_cast<int64_t>(sizeof(TIn));
          int64_t chunk_n = ComputeWinogradChunkN(
              N, bytes_per_img, compute_dtype == DataType::kFLOAT32);
          const int64_t m_dw_plane = PadWinogradPlaneStride(C_out * C_in);

          // Parallel Split-K to saturate 170+ SMs when C_in/C_out are small
          // (e.g., ResNet-18 layer1 64x64 otherwise launches only 36 CTAs!).
          int64_t split_k = 1;
          const int64_t est_ctas =
              36 * CEIL_DIV(C_in, 64) * CEIL_DIV(C_out, 64);
          if (est_ctas < 256 && std::min(chunk_n, N) * tiles_per_img >= 1024) {
            int64_t desired = (est_ctas <= 36) ? 8 : (est_ctas <= 72 ? 4 : 2);
            while (desired > 1 &&
                   ((std::min(chunk_n, N) * tiles_per_img) / desired < 256 ||
                    desired * 36 * m_dw_plane *
                            static_cast<int64_t>(sizeof(float)) >
                        (32LL << 20))) {
              desired /= 2;
            }
            if (chunk_n < N && desired > 1) {
              const int64_t aligned_chunk = (chunk_n / desired) * desired;
              if (aligned_chunk >= desired) {
                chunk_n = aligned_chunk;
              }
            }
            const int64_t first_b = std::min(chunk_n, N);
            while (desired > 1 && (first_b % desired) != 0) {
              desired /= 2;
            }
            split_k = desired;
          }

          const int64_t v_elems_max = std::max<int64_t>(
              36 * PadWinogradPlaneStride(C_in * chunk_n * tiles_per_img),
              split_k * 36 *
                  PadWinogradPlaneStride(C_in * (chunk_n / split_k) *
                                         tiles_per_img));
          const int64_t d_elems_max = std::max<int64_t>(
              36 * PadWinogradPlaneStride(C_out * chunk_n * tiles_per_img),
              split_k * 36 *
                  PadWinogradPlaneStride(C_out * (chunk_n / split_k) *
                                         tiles_per_img));
          TIn *v_ptr = static_cast<TIn *>(GetConvWorkspace(
              device, 0, static_cast<size_t>(v_elems_max) * sizeof(TIn)));
          TIn *d_ptr = static_cast<TIn *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(d_elems_max) * sizeof(TIn)));
          float *m_dw_ptr = static_cast<float *>(GetConvWorkspace(
              device, 2,
              static_cast<size_t>(split_k * 36 * m_dw_plane) * sizeof(float)));

          const FastDivMod tw_div(tile_w);
          const FastDivMod tiles_div(tiles_per_img);
          for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
            const int64_t cur_b = std::min(chunk_n, N - b0);
            const int64_t cur_split =
                (split_k > 1 && (cur_b % split_k) == 0) ? split_k : 1;
            const int64_t P = cur_b * tiles_per_img;
            const int64_t P_sub = P / cur_split;
            const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
            const int64_t d_plane = PadWinogradPlaneStride(C_out * P_sub);
            const FastDivMod p_sub_div(P_sub);

            LaunchWinogradF4x3InputTransform<TIn>(
                x_ptr + b0 * C_in * H_in * W_in, v_ptr, cur_b, C_in, H_in, W_in,
                tw_div, tiles_div, p_sub_div, v_plane, cuda_stream);

            LaunchWinogradF4x3GradOutputTransform<TIn>(
                dy_ptr + b0 * C_out * HW_out, d_ptr, cur_b, C_out, H_out, W_out,
                tw_div, tiles_div, p_sub_div, d_plane, cuda_stream);

            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(C_in),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(P_sub),
                    .A = v_ptr,
                    .lda = static_cast<int>(P_sub),
                    .B = d_ptr,
                    .ldb = static_cast<int>(P_sub),
                    .C = m_dw_ptr,
                    .ldc = static_cast<int>(C_in),
                    .alpha = 1.0f,
                    .beta = (b0 == 0) ? 0.0f : 1.0f,
                    .batch_count = static_cast<int>(36 * cur_split),
                    .stride_a = v_plane,
                    .stride_b = d_plane,
                    .stride_c = m_dw_plane,
                    .input_dtype = compute_dtype,
                    .output_dtype = DataType::kFLOAT32,
                });
          }

          LaunchWinogradF4x3GradWeightTransform<TOut>(
              m_dw_ptr, dw_ptr, C_out, C_in, m_dw_plane, split_k, cuda_stream);
          return;
        }

        if (ShouldUseWinograd3x3(C_in, C_out, H_in, W_in, H_out, W_out, kH, kW,
                                 sH, sW, pH, pW, dH, dW, groups)) {
          const int64_t tile_h = (H_in + 1) / 2;
          const int64_t tile_w = (W_in + 1) / 2;
          const int64_t tiles_per_img = tile_h * tile_w;
          const int64_t bytes_per_img = 16 * (C_in + C_out) * tiles_per_img *
                                        static_cast<int64_t>(sizeof(TIn));
          int64_t chunk_n = ComputeWinogradChunkN(
              N, bytes_per_img, compute_dtype == DataType::kFLOAT32);
          const int64_t m_dw_plane = PadWinogradPlaneStride(C_out * C_in);

          int64_t split_k = 1;
          const int64_t est_ctas =
              16 * CEIL_DIV(C_in, 64) * CEIL_DIV(C_out, 64);
          if (est_ctas < 256 && std::min(chunk_n, N) * tiles_per_img >= 2048) {
            int64_t desired = (est_ctas <= 16) ? 16 : (est_ctas <= 64 ? 4 : 2);
            while (desired > 1 &&
                   ((std::min(chunk_n, N) * tiles_per_img) / desired < 512 ||
                    desired * 16 * m_dw_plane *
                            static_cast<int64_t>(sizeof(float)) >
                        (32LL << 20))) {
              desired /= 2;
            }
            if (chunk_n < N && desired > 1) {
              const int64_t aligned_chunk = (chunk_n / desired) * desired;
              if (aligned_chunk >= desired) {
                chunk_n = aligned_chunk;
              }
            }
            const int64_t first_b = std::min(chunk_n, N);
            while (desired > 1 && (first_b % desired) != 0) {
              desired /= 2;
            }
            split_k = desired;
          }

          const int64_t v_elems_max = std::max<int64_t>(
              16 * PadWinogradPlaneStride(C_in * chunk_n * tiles_per_img),
              split_k * 16 *
                  PadWinogradPlaneStride(C_in * (chunk_n / split_k) *
                                         tiles_per_img));
          const int64_t d_elems_max = std::max<int64_t>(
              16 * PadWinogradPlaneStride(C_out * chunk_n * tiles_per_img),
              split_k * 16 *
                  PadWinogradPlaneStride(C_out * (chunk_n / split_k) *
                                         tiles_per_img));
          TIn *v_ptr = static_cast<TIn *>(GetConvWorkspace(
              device, 0, static_cast<size_t>(v_elems_max) * sizeof(TIn)));
          TIn *d_ptr = static_cast<TIn *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(d_elems_max) * sizeof(TIn)));
          float *m_dw_ptr = static_cast<float *>(GetConvWorkspace(
              device, 2,
              static_cast<size_t>(split_k * 16 * m_dw_plane) * sizeof(float)));

          constexpr unsigned int kBlock = 256;
          for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
            const int64_t cur_b = std::min(chunk_n, N - b0);
            const int64_t cur_split =
                (split_k > 1 && (cur_b % split_k) == 0) ? split_k : 1;
            const int64_t P = cur_b * tiles_per_img;
            const int64_t P_sub = P / cur_split;
            const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
            const int64_t d_plane = PadWinogradPlaneStride(C_out * P_sub);

            LaunchWinogradF2x3InputTransform<TIn>(
                x_ptr + b0 * C_in * H_in * W_in, v_ptr, cur_b, C_in, H_in, W_in,
                tile_w, tiles_per_img, v_plane, cuda_stream, cur_split);

            LaunchWinogradF2x3GradOutputTransform<TIn>(
                dy_ptr + b0 * C_out * HW_out, d_ptr, cur_b, C_out, H_out, W_out,
                tile_w, tiles_per_img, d_plane, cuda_stream, cur_split);

            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(C_in),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(P_sub),
                    .A = v_ptr,
                    .lda = static_cast<int>(P_sub),
                    .B = d_ptr,
                    .ldb = static_cast<int>(P_sub),
                    .C = m_dw_ptr,
                    .ldc = static_cast<int>(C_in),
                    .alpha = 1.0f,
                    .beta = (b0 == 0) ? 0.0f : 1.0f,
                    .batch_count = static_cast<int>(16 * cur_split),
                    .stride_a = v_plane,
                    .stride_b = d_plane,
                    .stride_c = m_dw_plane,
                    .input_dtype = compute_dtype,
                    .output_dtype = DataType::kFLOAT32,
                });
          }

          const int64_t w_pairs = C_out * C_in;
          WinogradF2x3GradWeightTransformKernel<TOut>
              <<<static_cast<unsigned int>(
                     std::min<int64_t>(CEIL_DIV(w_pairs, kBlock), 65535)),
                 kBlock, 0, cuda_stream>>>(
                  m_dw_ptr, dw_ptr, static_cast<int32_t>(C_out),
                  static_cast<int32_t>(C_in), m_dw_plane,
                  static_cast<int32_t>(split_k));
          return;
        }

        if constexpr (std::is_same_v<TIn, __nv_bfloat16> &&
                      std::is_same_v<TOut, float>) {
          if (LaunchDirectConv3x3S1P1CIn3DwBf16(
                  device, x_ptr, dy_ptr, dw_ptr, N, C_out, C_in, H_in, W_in, kH,
                  kW, sH, sW, pH, pW, dH, dW, groups, cuda_stream) ||
              LaunchDirect1x1S2DwBf16(device, x_ptr, dy_ptr, dw_ptr, N, C_out,
                                      C_in, H_in, W_in, H_out, W_out, kH, kW,
                                      sH, sW, pH, pW, dH, dW, groups,
                                      cuda_stream) ||
              LaunchDirectConv3x3S2P1DwBf16(device, x_ptr, dy_ptr, dw_ptr, N,
                                            C_out, C_in, H_in, W_in, H_out,
                                            W_out, kH, kW, sH, sW, pH, pW, dH,
                                            dW, groups, cuda_stream)) {
            return;
          }
        }

        const int64_t col_elems_per_img = C_in * kH * kW * HW_out;
        const int64_t dy_elems_per_img = (N > 1) ? (C_out * HW_out) : 0;
        const int64_t bytes_per_img = (col_elems_per_img + dy_elems_per_img) *
                                      static_cast<int64_t>(sizeof(TIn));
        const int64_t chunk_n = std::max<int64_t>(
            1, std::min<int64_t>(N, kConvWorkspaceBytes /
                                        std::max<int64_t>(bytes_per_img, 1)));
        TIn *col_ptr = static_cast<TIn *>(GetConvWorkspace(
            device, 0,
            static_cast<size_t>(chunk_n * col_elems_per_img) * sizeof(TIn)));

        TIn *dy_perm_ptr = nullptr;
        if (N > 1) {
          dy_perm_ptr = static_cast<TIn *>(GetConvWorkspace(
              device, 1,
              static_cast<size_t>(chunk_n * C_out * HW_out) * sizeof(TIn)));
        }

        constexpr unsigned int kBlock = 256;
        const FastDivMod w_out_div(W_out);
        const FastDivMod hw_out_div(HW_out);
        const bool is_3x3_s1_p1 =
            (kH == 3 && kW == 3 && sH == 1 && sW == 1 && pH == 1 && pW == 1 &&
             dH == 1 && dW == 1 && H_in == H_out && W_in == W_out);
        const bool is_3x3_s2_p1 = (kH == 3 && kW == 3 && sH == 2 && sW == 2 &&
                                   pH == 1 && pW == 1 && dH == 1 && dW == 1);
        const bool is_1x1_s2_p0 = (kH == 1 && kW == 1 && sH == 2 && sW == 2 &&
                                   pH == 0 && pW == 0 && dH == 1 && dW == 1);
        for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
          const int64_t cur_b = std::min(chunk_n, N - b0);
          const int64_t M_flat = cur_b * HW_out;
          const int64_t K_total = C_in * kH * kW;

          if (is_3x3_s1_p1) {
            Im2ColFlat3x3S1P1Kernel<<<Make2DGrid(M_flat, C_in, kBlock), kBlock,
                                      0, cuda_stream>>>(
                x_ptr + b0 * C_in * H_in * W_in, col_ptr,
                static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                static_cast<int32_t>(H_in), w_out_div, hw_out_div);
          } else if (is_3x3_s2_p1) {
            Im2ColFlat3x3S2P1Kernel<<<Make2DGrid(M_flat, C_in, kBlock), kBlock,
                                      0, cuda_stream>>>(
                x_ptr + b0 * C_in * H_in * W_in, col_ptr,
                static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
                w_out_div, hw_out_div);
          } else if (is_1x1_s2_p0) {
            LaunchIm2ColFlat1x1S2<TIn>(x_ptr + b0 * C_in * H_in * W_in, col_ptr,
                                       cur_b, C_in, H_in, W_in, H_out, W_out,
                                       w_out_div, hw_out_div, cuda_stream);
          } else {
            Im2ColGroupedFlatKernel<<<Make2DGrid(M_flat, K_total, kBlock),
                                      kBlock, 0, cuda_stream>>>(
                x_ptr + b0 * C_in * H_in * W_in, col_ptr,
                static_cast<int32_t>(cur_b), static_cast<int32_t>(C_in),
                static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
                static_cast<int32_t>(kH), static_cast<int32_t>(kW),
                static_cast<int32_t>(sH), static_cast<int32_t>(sW),
                static_cast<int32_t>(pH), static_cast<int32_t>(pW),
                static_cast<int32_t>(dH), static_cast<int32_t>(dW), w_out_div,
                hw_out_div);
          }

          const TIn *b_gemm_ptr = nullptr;
          if (cur_b == 1) {
            b_gemm_ptr = dy_ptr + b0 * C_out * HW_out;
          } else {
            LaunchPermuteBCHWtoCBHW(dy_ptr + b0 * C_out * HW_out, dy_perm_ptr,
                                    cur_b, C_out, HW_out, cuda_stream);
            b_gemm_ptr = dy_perm_ptr;
          }

          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kTranspose,
                  .trans_b = GemmTranspose::kNoTranspose,
                  .m = static_cast<int>(K),
                  .n = static_cast<int>(C_out_g),
                  .k = static_cast<int>(M_flat),
                  .A = col_ptr,
                  .lda = static_cast<int>(M_flat),
                  .B = b_gemm_ptr,
                  .ldb = static_cast<int>(M_flat),
                  .C = dw_ptr,
                  .ldc = static_cast<int>(K),
                  .alpha = 1.0f,
                  .beta = (b0 == 0) ? 0.0f : 1.0f,
                  .batch_count = static_cast<int>(groups),
                  .stride_a = (groups > 1) ? K * M_flat : 0,
                  .stride_b = (groups > 1) ? C_out_g * M_flat : 0,
                  .stride_c = (groups > 1) ? C_out_g * K : 0,
                  .input_dtype = compute_dtype,
                  .output_dtype = output_dtype,
              });
        }
      },
      "CUDA Conv2dBackwardWeight");

  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &dims = grad_output->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C_out = dims[1];
  const int64_t HW_out = dims[2] * dims[3];
  const int64_t M = N * HW_out;

  const auto compute_dtype = grad_output->Dtype();
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  auto device = grad_output->GetDevice();
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                            output_dtype, device);
  if (grad_bias->NumElements() == 0) {
    return grad_bias;
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {compute_dtype, output_dtype},
      [=]<typename TIn, typename TOut>() {
        const TIn *dy_ptr = static_cast<const TIn *>(grad_output->DataPtr());
        TOut *db_ptr = static_cast<TOut *>(grad_bias->DataPtr());
        constexpr int kReduceBlock = 256;
        const int64_t blocks_per_c =
            (C_out < 128 && M > 4096) ? std::min<int64_t>(CEIL_DIV(M, 4096), 64)
                                      : 1;
        if (blocks_per_c == 1) {
          Conv2dBackwardBiasSinglePassKernel<kReduceBlock, TIn, TOut>
              <<<static_cast<unsigned int>(C_out), kReduceBlock, 0,
                 cuda_stream>>>(dy_ptr, db_ptr, N, C_out, HW_out);
        } else {
          double *partial_ptr = static_cast<double *>(GetConvWorkspace(
              device, 2,
              static_cast<size_t>(C_out * blocks_per_c) * sizeof(double)));
          const dim3 grid1(static_cast<unsigned int>(blocks_per_c),
                           static_cast<unsigned int>(C_out));
          Conv2dBackwardBiasPartialKernel<kReduceBlock, TIn>
              <<<grid1, kReduceBlock, 0, cuda_stream>>>(
                  dy_ptr, N, C_out, HW_out, blocks_per_c, partial_ptr);
          Conv2dBackwardBiasFinalizeKernel<64, TOut>
              <<<static_cast<unsigned int>(C_out), 64, 0, cuda_stream>>>(
                  partial_ptr, C_out, blocks_per_c, db_ptr);
        }
      },
      "CUDA Conv2dBackwardBias");

  return grad_bias;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Conv2dForwardWithCache(const std::shared_ptr<Tensor> &input,
                       const std::shared_ptr<Tensor> &weight,
                       const std::shared_ptr<Tensor> &bias, int64_t sH,
                       int64_t sW, int64_t pH, int64_t pW, int64_t dH,
                       int64_t dW, int64_t groups) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  const int64_t N = in_dims[0];
  const int64_t C_in = in_dims[1];
  const int64_t H_in = in_dims[2];
  const int64_t W_in = in_dims[3];
  const int64_t C_out = w_dims[0];
  const int64_t kH = w_dims[2];
  const int64_t kW = w_dims[3];
  const int64_t H_out = ComputeConvOutputDim(H_in, kH, sH, pH, dH);
  const int64_t W_out = ComputeConvOutputDim(W_in, kW, sW, pW, dW);
  const auto dtype = input->Dtype();
  const int64_t elem_size =
      (dtype == DataType::kFLOAT32)
          ? 4
          : ((dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16) ? 2
                                                                           : 8);
  const int64_t HW_out = H_out * W_out;
  const int64_t K = C_in * kH * kW;

  // V18-9B: Cache stride-2 Im2Col (3x3 s=2 p=1 or 1x1 s=2 p=0) or 1x1 flat
  // x_perm (HW < GetPointwiseBatchedMinHW()) in Forward so BackwardWeight
  // reuses the exact 2D [K, N*HW_out] buffer without recomputing Im2Col/Perm.
  const bool is_s2_3x3 = (groups == 1 && N > 1 && kH == 3 && kW == 3 &&
                          sH == 2 && sW == 2 && pH == 1 && pW == 1 && dH == 1 &&
                          dW == 1 && H_in == 2 * H_out && W_in == 2 * W_out);
  const bool is_s2_1x1 = (groups == 1 && N > 1 && kH == 1 && kW == 1 &&
                          sH == 2 && sW == 2 && pH == 0 && pW == 0 && dH == 1 &&
                          dW == 1 && H_in == 2 * H_out && W_in == 2 * W_out);
  const bool is_pw1x1_flat =
      (groups == 1 && N > 1 && kH == 1 && kW == 1 && sH == 1 && sW == 1 &&
       pH == 0 && pW == 0 && dH == 1 && dW == 1 &&
       HW_out < GetPointwiseBatchedMinHW());
  const int64_t M_flat = N * HW_out;
  const int64_t col_bytes = K * M_flat * elem_size;
  const int64_t y_flat_bytes = C_out * M_flat * elem_size;
  const bool bypass_s2_1x1_bf16 = CanBypassS2_1x1Bf16Cache(
      dtype, N, C_out, C_in, H_in, W_in, H_out, W_out, kH, kW, sH, sW, pH, pW,
      dH, dW, groups, bias != nullptr, input->GetDevice().index());
  const bool bypass_s2_3x3_bf16 = CanBypassS2_3x3Bf16Cache(
      dtype, N, C_out, C_in, H_in, W_in, H_out, W_out, kH, kW, sH, sW, pH, pW,
      dH, dW, groups, bias != nullptr, input->GetDevice().index());
  const bool cache_s2 =
      ((is_s2_3x3 && !bypass_s2_3x3_bf16) ||
       (is_s2_1x1 && !bypass_s2_1x1_bf16)) &&
      UseS2ColCache() && GetConv2dAlgoMode() != Conv2dAlgoMode::kNaive &&
      col_bytes <= (96LL << 20) && y_flat_bytes <= kConvWorkspaceBytes;
  const bool bypass_pw4x4_bf16 =
      (dtype == DataType::kBFLOAT16 && HW_out == 16 && bias == nullptr &&
       GetDirect1x1FwdDxTcMode() == 5 && GetDirect1x1DwTcMode() > 0 &&
       (N % 2) == 0 && N >= 16 && (C_in % 8) == 0 && (C_out % 8) == 0 &&
       C_out >= 48 && C_in >= 48);
  const bool bypass_pw4x4_tf32 =
      (dtype == DataType::kFLOAT32 && AllowConvTf32Env() && HW_out == 16 &&
       bias == nullptr && GetDirect1x1FwdDxTf32Mode() >= 3 &&
       GetDirect1x1DwTf32Mode() >= 2 && N >= 2 && (C_in % 4) == 0 &&
       (C_out % 4) == 0 && C_out >= 16 && C_in >= 16);
  const bool cache_pw1x1 =
      is_pw1x1_flat && !bypass_pw4x4_bf16 && !bypass_pw4x4_tf32 &&
      UsePw1x1XPermCache() && GetConv2dAlgoMode() != Conv2dAlgoMode::kNaive &&
      col_bytes <= (64LL << 20) && y_flat_bytes <= kConvWorkspaceBytes;
  if (cache_s2 || cache_pw1x1) {
    auto device = input->GetDevice();
    auto weight_casted = weight->Dtype() == dtype
                             ? weight
                             : std::make_shared<Tensor>(weight->To(dtype));
    std::shared_ptr<Tensor> bias_casted = nullptr;
    if (bias) {
      bias_casted = bias->Dtype() == dtype
                        ? bias
                        : std::make_shared<Tensor>(bias->To(dtype));
    }
    auto output = std::make_shared<Tensor>(
        std::vector<int64_t>{N, C_out, H_out, W_out}, dtype, device);
    auto cached_col = std::make_shared<Tensor>(std::vector<int64_t>{K, M_flat},
                                               dtype, device);
    if (output->NumElements() == 0) {
      return {output, nullptr};
    }
    const auto &cuda_stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          const T *x_ptr = static_cast<const T *>(input->DataPtr());
          const T *w_ptr = static_cast<const T *>(weight_casted->DataPtr());
          const T *b_ptr = bias_casted
                               ? static_cast<const T *>(bias_casted->DataPtr())
                               : nullptr;
          T *y_ptr = static_cast<T *>(output->DataPtr());
          T *col_ptr = static_cast<T *>(cached_col->DataPtr());
          T *y_flat_ptr = static_cast<T *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(C_out * M_flat) * sizeof(T)));
          if (cache_pw1x1) {
            LaunchPermuteBCHWtoCBHW(x_ptr, col_ptr, N, C_in, HW_out,
                                    cuda_stream);
          } else {
            constexpr unsigned int kBlock = 256;
            const FastDivMod w_out_div(W_out);
            const FastDivMod hw_out_div(HW_out);
            if (is_s2_3x3) {
              Im2ColFlat3x3S2P1Kernel<<<Make2DGrid(M_flat, C_in, kBlock),
                                        kBlock, 0, cuda_stream>>>(
                  x_ptr, col_ptr, static_cast<int32_t>(N),
                  static_cast<int32_t>(C_in), static_cast<int32_t>(H_in),
                  static_cast<int32_t>(W_in), w_out_div, hw_out_div);
            } else {
              LaunchIm2ColFlat1x1S2<T>(x_ptr, col_ptr, N, C_in, H_in, W_in,
                                       H_out, W_out, w_out_div, hw_out_div,
                                       cuda_stream);
            }
          }
          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kNoTranspose,
                  .trans_b = GemmTranspose::kNoTranspose,
                  .m = static_cast<int>(M_flat),
                  .n = static_cast<int>(C_out),
                  .k = static_cast<int>(K),
                  .A = col_ptr,
                  .lda = static_cast<int>(M_flat),
                  .B = w_ptr,
                  .ldb = static_cast<int>(K),
                  .C = y_flat_ptr,
                  .ldc = static_cast<int>(M_flat),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = 1,
                  .input_dtype = dtype,
                  .output_dtype = dtype,
              });
          LaunchPermuteCBHWtoBCHW(y_flat_ptr, b_ptr, y_ptr, N, C_out, HW_out,
                                  cuda_stream);
        },
        "CUDA Conv2dForwardWithCacheCol");
    return {output, cached_col};
  }

  const int64_t tile_h = (H_in + 3) / 4;
  const int64_t tile_w = (W_in + 3) / 4;
  const int64_t tiles_per_img = tile_h * tile_w;
  const int64_t max_cache = GetWinogradCacheMaxBytes();
  const WinogradCachePlan plan = ComputeWinogradCachePlan(
      N, C_in, C_out, tiles_per_img, elem_size, dtype == DataType::kFLOAT32);

  if (!UseWinogradCacheV() || GetConv2dAlgoMode() == Conv2dAlgoMode::kNaive ||
      N == 0 || C_in < GetWinogradCacheMinC() ||
      !ShouldUseWinograd4x3(dtype == DataType::kFLOAT32, C_in, C_out, H_in,
                            W_in, H_out, W_out, kH, kW, sH, sW, pH, pW, dH, dW,
                            groups) ||
      plan.total_v_bytes > max_cache ||
      (!UseWinogradCacheChunked() && plan.chunk_vm_bytes > 2 * max_cache)) {
    return {Conv2dForward(input, weight, bias, sH, sW, pH, pW, dH, dW, groups),
            nullptr};
  }

  auto device = input->GetDevice();
  auto weight_casted = weight->Dtype() == dtype
                           ? weight
                           : std::make_shared<Tensor>(weight->To(dtype));
  std::shared_ptr<Tensor> bias_casted = nullptr;
  if (bias) {
    bias_casted = bias->Dtype() == dtype
                      ? bias
                      : std::make_shared<Tensor>(bias->To(dtype));
  }
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_out, H_out, W_out}, dtype, device);
  auto cached_v = std::make_shared<Tensor>(
      std::vector<int64_t>{plan.num_chunks, plan.split_k * 36,
                           plan.v_plane_max},
      dtype, device);
  if (output->NumElements() == 0) {
    return {output, nullptr};
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *x_ptr = static_cast<const T *>(input->DataPtr());
        const T *w_ptr = static_cast<const T *>(weight_casted->DataPtr());
        const T *b_ptr = bias_casted
                             ? static_cast<const T *>(bias_casted->DataPtr())
                             : nullptr;
        T *y_ptr = static_cast<T *>(output->DataPtr());
        T *v_ptr = static_cast<T *>(cached_v->DataPtr());
        const int64_t u_plane = PadWinogradPlaneStride(C_out * C_in);
        T *m_ptr = static_cast<T *>(GetConvWorkspace(
            device, 1,
            static_cast<size_t>(plan.split_k * 36 * plan.m_plane_max) *
                sizeof(T)));
        T *u_ptr = static_cast<T *>(GetConvWorkspace(
            device, 2,
            static_cast<size_t>(plan.split_k * 36 * u_plane) * sizeof(T)));

        LaunchWinogradF4x3FilterTransform<T, false>(
            w_ptr, u_ptr, C_out, C_in, u_plane, cuda_stream,
            static_cast<int32_t>(plan.split_k));

        const FastDivMod tw_div(tile_w);
        const FastDivMod tiles_div(tiles_per_img);
        const int64_t v_chunk_stride = plan.split_k * 36 * plan.v_plane_max;
        for (int64_t ch = 0; ch < plan.num_chunks; ++ch) {
          const int64_t b0 = ch * plan.chunk_n;
          const int64_t cur_b = std::min(plan.chunk_n, N - b0);
          const int64_t cur_split =
              (plan.split_k > 1 && (cur_b % plan.split_k) == 0) ? plan.split_k
                                                                : 1;
          const int64_t sub_b = cur_b / cur_split;
          const int64_t P_sub = sub_b * tiles_per_img;
          const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
          const int64_t m_plane = PadWinogradPlaneStride(C_out * P_sub);
          const FastDivMod p_sub_div(P_sub);
          T *v_ch = v_ptr + ch * v_chunk_stride;

          LaunchWinogradF4x3InputTransform<T>(
              x_ptr + b0 * C_in * H_in * W_in, v_ch, cur_b, C_in, H_in, W_in,
              tw_div, tiles_div, p_sub_div, v_plane, cuda_stream);

          if (!LaunchWinogradBatchedFwdDxBf16<T>(
                  device, u_ptr, v_ch, m_ptr, C_out, P_sub, C_in,
                  36 * cur_split, u_plane, v_plane, m_plane, cuda_stream)) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(P_sub),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(C_in),
                    .A = v_ch,
                    .lda = static_cast<int>(P_sub),
                    .B = u_ptr,
                    .ldb = static_cast<int>(C_in),
                    .C = m_ptr,
                    .ldc = static_cast<int>(P_sub),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = static_cast<int>(36 * cur_split),
                    .stride_a = v_plane,
                    .stride_b = u_plane,
                    .stride_c = m_plane,
                    .input_dtype = dtype,
                    .output_dtype = dtype,
                });
          }

          LaunchWinogradF4x3OutputTransformSplit<T>(
              m_ptr, b_ptr, y_ptr + b0 * C_out * H_out * W_out, cur_b, C_out,
              H_out, W_out, tw_div, tiles_div, p_sub_div, m_plane, cuda_stream);
        }
      },
      "CUDA Conv2dForwardWithCache");

  return {output, cached_v};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Conv2dForwardWithBnStats(const std::shared_ptr<Tensor> &input,
                         const std::shared_ptr<Tensor> &weight,
                         const std::shared_ptr<Tensor> &bias, int64_t sH,
                         int64_t sW, int64_t pH, int64_t pW, int64_t dH,
                         int64_t dW, int64_t groups,
                         const std::shared_ptr<Tensor> &bn_running_mean,
                         const std::shared_ptr<Tensor> &bn_running_var,
                         const std::shared_ptr<Tensor> &bn_num_batches_tracked,
                         float bn_momentum, float bn_eps, bool want_cache) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  const int64_t N = in_dims[0];
  const int64_t C_in = in_dims[1];
  const int64_t H_in = in_dims[2];
  const int64_t W_in = in_dims[3];
  const int64_t C_out = w_dims[0];
  const int64_t kH = w_dims[2];
  const int64_t kW = w_dims[3];
  const int64_t H_out = ComputeConvOutputDim(H_in, kH, sH, pH, dH);
  const int64_t W_out = ComputeConvOutputDim(W_in, kW, sW, pW, dW);
  const int64_t HW_out = H_out * W_out;
  const auto dtype = input->Dtype();

  // Stride-1 Winograd 3x3 (BF16/FP32) fused with BN stats epilogue
  // (eliminates BnStatsOnlySinglePassVec / BnStatsOnlySplitVec on ResNet-18!).
  const int64_t elem_size = (dtype == DataType::kFLOAT32) ? 4 : 2;
  const int64_t tile_h = (H_in + 3) / 4;
  const int64_t tile_w = (W_in + 3) / 4;
  const int64_t tiles_per_img = tile_h * tile_w;
  const int64_t max_cache = GetWinogradCacheMaxBytes();
  const WinogradCachePlan plan = ComputeWinogradCachePlan(
      N, C_in, C_out, tiles_per_img, elem_size, dtype == DataType::kFLOAT32);
  const bool wino_bn_eligible =
      want_cache &&
      (dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16) &&
      H_in == W_in && H_out == H_in && W_out == W_in &&
      (H_out == 4 || H_out == 8 || H_out == 16 || H_out == 32) && N > 0 &&
      C_out <= 65535 && UseWinogradCacheV() &&
      GetConv2dAlgoMode() != Conv2dAlgoMode::kNaive &&
      C_in >= GetWinogradCacheMinC() &&
      ShouldUseWinograd4x3(dtype == DataType::kFLOAT32, C_in, C_out, H_in, W_in,
                           H_out, W_out, kH, kW, sH, sW, pH, pW, dH, dW,
                           groups) &&
      plan.total_v_bytes <= max_cache &&
      (UseWinogradCacheChunked() || plan.chunk_vm_bytes <= 2 * max_cache);

  if (wino_bn_eligible) {
    auto device = input->GetDevice();
    auto weight_casted = weight->Dtype() == dtype
                             ? weight
                             : std::make_shared<Tensor>(weight->To(dtype));
    std::shared_ptr<Tensor> bias_casted = nullptr;
    if (bias) {
      bias_casted = bias->Dtype() == dtype
                        ? bias
                        : std::make_shared<Tensor>(bias->To(dtype));
    }
    auto output = std::make_shared<Tensor>(
        std::vector<int64_t>{N, C_out, H_out, W_out}, dtype, device);
    auto cached_v = std::make_shared<Tensor>(
        std::vector<int64_t>{plan.num_chunks, plan.split_k * 36,
                             plan.v_plane_max},
        dtype, device);
    auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                              DataType::kFLOAT32, device);
    auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                                DataType::kFLOAT32, device);
    const auto &cuda_stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();

    int32_t total_blocks_per_c = 0;
    for (int64_t ch = 0; ch < plan.num_chunks; ++ch) {
      const int64_t b0 = ch * plan.chunk_n;
      const int64_t cur_b = std::min(plan.chunk_n, N - b0);
      total_blocks_per_c += ComputeWinoOutBlocksPerC(cur_b, C_out, H_out);
    }
    const size_t partials_bytes = static_cast<size_t>(C_out) *
                                  static_cast<size_t>(total_blocks_per_c) *
                                  sizeof(float2);
    auto scratch =
        GetConvBnStatsScratch(device, C_out, partials_bytes, cuda_stream);
    const int64_t M_stat = N * HW_out;
    ConvBnStatsParams bp{};
    bp.partials = scratch.partials;
    bp.done_cnt = scratch.done_cnt;
    bp.save_mean = static_cast<float *>(save_mean->DataPtr());
    bp.save_invstd = static_cast<float *>(save_invstd->DataPtr());
    bp.running_mean = bn_running_mean
                          ? static_cast<float *>(bn_running_mean->DataPtr())
                          : nullptr;
    bp.running_var = bn_running_var
                         ? static_cast<float *>(bn_running_var->DataPtr())
                         : nullptr;
    bp.num_batches_tracked =
        bn_num_batches_tracked
            ? static_cast<int64_t *>(bn_num_batches_tracked->DataPtr())
            : nullptr;
    bp.inv_M = 1.0 / static_cast<double>(M_stat);
    bp.inv_M_unbiased =
        (M_stat > 1) ? (1.0 / static_cast<double>(M_stat - 1)) : 0.0;
    bp.momentum = bn_momentum;
    bp.eps = bn_eps;
    bp.total_blocks_per_c = total_blocks_per_c;
    bp.chunk_block_offset = 0;

    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          const T *x_ptr = static_cast<const T *>(input->DataPtr());
          const T *w_ptr = static_cast<const T *>(weight_casted->DataPtr());
          const T *b_ptr = bias_casted
                               ? static_cast<const T *>(bias_casted->DataPtr())
                               : nullptr;
          T *y_ptr = static_cast<T *>(output->DataPtr());
          T *v_ptr = static_cast<T *>(cached_v->DataPtr());
          const int64_t u_plane = PadWinogradPlaneStride(C_out * C_in);
          T *m_ptr = static_cast<T *>(GetConvWorkspace(
              device, 1,
              static_cast<size_t>(plan.split_k * 36 * plan.m_plane_max) *
                  sizeof(T)));
          T *u_ptr = static_cast<T *>(GetConvWorkspace(
              device, 2,
              static_cast<size_t>(plan.split_k * 36 * u_plane) * sizeof(T)));

          LaunchWinogradF4x3FilterTransform<T, false>(
              w_ptr, u_ptr, C_out, C_in, u_plane, cuda_stream,
              static_cast<int32_t>(plan.split_k));

          const FastDivMod tw_div(tile_w);
          const FastDivMod tiles_div(tiles_per_img);
          const int64_t v_chunk_stride = plan.split_k * 36 * plan.v_plane_max;
          int32_t chunk_blk_off = 0;
          for (int64_t ch = 0; ch < plan.num_chunks; ++ch) {
            const int64_t b0 = ch * plan.chunk_n;
            const int64_t cur_b = std::min(plan.chunk_n, N - b0);
            const int64_t cur_split =
                (plan.split_k > 1 && (cur_b % plan.split_k) == 0) ? plan.split_k
                                                                  : 1;
            const int64_t sub_b = cur_b / cur_split;
            const int64_t P_sub = sub_b * tiles_per_img;
            const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
            const int64_t m_plane = PadWinogradPlaneStride(C_out * P_sub);
            const FastDivMod p_sub_div(P_sub);
            T *v_ch = v_ptr + ch * v_chunk_stride;

            LaunchWinogradF4x3InputTransform<T>(
                x_ptr + b0 * C_in * H_in * W_in, v_ch, cur_b, C_in, H_in, W_in,
                tw_div, tiles_div, p_sub_div, v_plane, cuda_stream);

            if (!LaunchWinogradBatchedFwdDxBf16<T>(
                    device, u_ptr, v_ch, m_ptr, C_out, P_sub, C_in,
                    36 * cur_split, u_plane, v_plane, m_plane, cuda_stream)) {
              Dispatcher::Instance().Call<void>(
                  {device.type(), "Gemm"}, device,
                  GemmParams{
                      .trans_a = GemmTranspose::kNoTranspose,
                      .trans_b = GemmTranspose::kNoTranspose,
                      .m = static_cast<int>(P_sub),
                      .n = static_cast<int>(C_out),
                      .k = static_cast<int>(C_in),
                      .A = v_ch,
                      .lda = static_cast<int>(P_sub),
                      .B = u_ptr,
                      .ldb = static_cast<int>(C_in),
                      .C = m_ptr,
                      .ldc = static_cast<int>(P_sub),
                      .alpha = 1.0f,
                      .beta = 0.0f,
                      .batch_count = static_cast<int>(36 * cur_split),
                      .stride_a = v_plane,
                      .stride_b = u_plane,
                      .stride_c = m_plane,
                      .input_dtype = dtype,
                      .output_dtype = dtype,
                  });
            }

            ConvBnStatsParams ch_bp = bp;
            ch_bp.chunk_block_offset = chunk_blk_off;
            LaunchWinogradF4x3OutputTransformSplitBnStats<T>(
                m_ptr, b_ptr, y_ptr + b0 * C_out * HW_out, cur_b, C_out, H_out,
                W_out, tiles_div, p_sub_div, m_plane, ch_bp, cuda_stream);
            chunk_blk_off += ComputeWinoOutBlocksPerC(cur_b, C_out, H_out);
          }
        },
        "CUDA Conv2dForwardWithBnStatsWino");
    return {output, cached_v, save_mean, save_invstd};
  }

  // V25-W2-3: Deterministic atomic-free ConvBnStats fusion for Direct S2 3x3
  // (BF16). mode=1: all S2; mode=2: H_out >= 16 (layer2.0) only.
  const int v25_bn_mode = GetV25S2BnStatsMode();
  if (v25_bn_mode > 0 && dtype == DataType::kBFLOAT16 && bias == nullptr &&
      groups == 1 && N > 0 && HW_out > 0 && (v25_bn_mode == 1 || H_out >= 16)) {
    auto device = input->GetDevice();
    auto weight_casted = weight->Dtype() == dtype
                             ? weight
                             : std::make_shared<Tensor>(weight->To(dtype));
    const bool s2_ok =
        CanBypassS2_3x3Bf16Cache(DataType::kBFLOAT16, N, C_out, C_in, H_in,
                                 W_in, H_out, W_out, kH, kW, sH, sW, pH, pW, dH,
                                 dW, groups, false, device.index()) &&
        Is16ByteAligned(input->DataPtr()) &&
        Is16ByteAligned(weight_casted->DataPtr());
    if (s2_ok) {
      auto output = std::make_shared<Tensor>(
          std::vector<int64_t>{N, C_out, H_out, W_out}, dtype, device);
      auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                                DataType::kFLOAT32, device);
      auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                                  DataType::kFLOAT32, device);
      const auto &cuda_stream =
          dynamic_cast<infini_train::core::cuda::CudaStream *>(
              infini_train::core::GetDeviceGuardImpl(device.type())
                  ->GetStream(device))
              ->cuda_stream();
      const int32_t total_blocks_per_c =
          static_cast<int32_t>(CEIL_DIV(N * HW_out, 64));
      const size_t partials_bytes = static_cast<size_t>(C_out) *
                                    static_cast<size_t>(total_blocks_per_c) *
                                    sizeof(float2);
      auto scratch =
          GetConvBnStatsScratch(device, C_out, partials_bytes, cuda_stream);
      const int64_t M_stat = N * HW_out;
      ConvBnStatsParams bp{};
      bp.partials = scratch.partials;
      bp.done_cnt = scratch.done_cnt;
      bp.save_mean = static_cast<float *>(save_mean->DataPtr());
      bp.save_invstd = static_cast<float *>(save_invstd->DataPtr());
      bp.running_mean = bn_running_mean
                            ? static_cast<float *>(bn_running_mean->DataPtr())
                            : nullptr;
      bp.running_var = bn_running_var
                           ? static_cast<float *>(bn_running_var->DataPtr())
                           : nullptr;
      bp.num_batches_tracked =
          bn_num_batches_tracked
              ? static_cast<int64_t *>(bn_num_batches_tracked->DataPtr())
              : nullptr;
      bp.inv_M = 1.0 / static_cast<double>(M_stat);
      bp.inv_M_unbiased =
          (M_stat > 1) ? (1.0 / static_cast<double>(M_stat - 1)) : 0.0;
      bp.momentum = bn_momentum;
      bp.eps = bn_eps;
      bp.total_blocks_per_c = total_blocks_per_c;
      bp.chunk_block_offset = 0;

      const auto *x_ptr = static_cast<const __nv_bfloat16 *>(input->DataPtr());
      const auto *w_ptr =
          static_cast<const __nv_bfloat16 *>(weight_casted->DataPtr());
      auto *y_ptr = static_cast<__nv_bfloat16 *>(output->DataPtr());
      auto *part_f2 = static_cast<float2 *>(scratch.partials);
      __nv_bfloat16 *w_taps =
          LaunchPackW3x3ToTapsBf16(device, w_ptr, C_out, C_in, cuda_stream);
      const int64_t HW_in = H_in * W_in;
      const int64_t M_flat = N * HW_out;
      const int32_t w_out_shift = ExactLog2OrNeg1(W_out);
      const int32_t hw_out_shift = ExactLog2OrNeg1(HW_out);
      const dim3 grid(static_cast<unsigned int>(CEIL_DIV(M_flat, 64)),
                      static_cast<unsigned int>(CEIL_DIV(C_out, 64)), 1);
      DirectConv3x3S2P1FwdBf16Kernel<64, true><<<grid, 256, 0, cuda_stream>>>(
          w_taps, x_ptr, y_ptr, static_cast<int32_t>(N),
          static_cast<int32_t>(C_out), static_cast<int32_t>(C_in),
          static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
          static_cast<int32_t>(HW_in), static_cast<int32_t>(W_out), w_out_shift,
          static_cast<int32_t>(HW_out), hw_out_shift, part_f2,
          total_blocks_per_c);
      FinalizeConvBnStatsFromPartialsKernel<<<static_cast<unsigned int>(C_out),
                                              256, 0, cuda_stream>>>(
          bp, static_cast<int32_t>(C_out));
      return {output, nullptr, save_mean, save_invstd};
    }
  }

  // Fallback: run standard Conv2d without touching BN running stats; downstream
  // BN will observe nullptr pre-stats and compute stats normally.
  if (want_cache) {
    auto [output, cached_v] = Conv2dForwardWithCache(
        input, weight, bias, sH, sW, pH, pW, dH, dW, groups);
    return {output, cached_v, nullptr, nullptr};
  }
  return {Conv2dForward(input, weight, bias, sH, sW, pH, pW, dH, dW, groups),
          nullptr, nullptr, nullptr};
}

std::shared_ptr<Tensor> Conv2dBackwardWeightCachedV(
    const std::shared_ptr<Tensor> &cached_v,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims,
    const std::vector<int64_t> &weight_dims, int64_t /*sH*/, int64_t /*sW*/,
    int64_t /*pH*/, int64_t /*pW*/, int64_t /*dH*/, int64_t /*dW*/,
    int64_t /*groups*/) {
  const int64_t N = input_dims[0];
  const int64_t C_in = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t C_out = weight_dims[0];
  const auto &dy_dims = grad_output->Dims();
  const int64_t H_out = dy_dims[2];
  const int64_t W_out = dy_dims[3];

  const auto compute_dtype = cached_v->Dtype();
  auto device = grad_output->GetDevice();
  auto grad_out_casted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, output_dtype, device);
  if (grad_weight->NumElements() == 0) {
    return grad_weight;
  }

  const auto &v_dims = cached_v->Dims();
  if (v_dims.size() == 2) {
    const int64_t HW_out = H_out * W_out;
    const int64_t M_flat = N * HW_out;
    const int64_t K = C_in * weight_dims[2] * weight_dims[3];
    CHECK_EQ(v_dims[0], K);
    CHECK_EQ(v_dims[1], M_flat);
    const auto &cuda_stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();
    core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                                 DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
        {compute_dtype, output_dtype},
        [=]<typename TIn, typename TOut>() {
          const TIn *col_ptr = static_cast<const TIn *>(cached_v->DataPtr());
          const TIn *dy_ptr =
              static_cast<const TIn *>(grad_out_casted->DataPtr());
          TOut *dw_ptr = static_cast<TOut *>(grad_weight->DataPtr());
          TIn *dy_flat = static_cast<TIn *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(C_out * M_flat) * sizeof(TIn)));
          LaunchPermuteBCHWtoCBHW(dy_ptr, dy_flat, N, C_out, HW_out,
                                  cuda_stream);
          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kTranspose,
                  .trans_b = GemmTranspose::kNoTranspose,
                  .m = static_cast<int>(K),
                  .n = static_cast<int>(C_out),
                  .k = static_cast<int>(M_flat),
                  .A = col_ptr,
                  .lda = static_cast<int>(M_flat),
                  .B = dy_flat,
                  .ldb = static_cast<int>(M_flat),
                  .C = dw_ptr,
                  .ldc = static_cast<int>(K),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = 1,
                  .input_dtype = compute_dtype,
                  .output_dtype = output_dtype,
              });
        },
        "CUDA Conv2dBackwardWeightCachedCol");
    return grad_weight;
  }

  const int64_t tile_h = (H_in + 3) / 4;
  const int64_t tile_w = (W_in + 3) / 4;
  const int64_t tiles_per_img = tile_h * tile_w;
  const int64_t elem_size = (compute_dtype == DataType::kFLOAT32)
                                ? 4
                                : ((compute_dtype == DataType::kBFLOAT16 ||
                                    compute_dtype == DataType::kFLOAT16)
                                       ? 2
                                       : 8);
  const WinogradCachePlan plan =
      ComputeWinogradCachePlan(N, C_in, C_out, tiles_per_img, elem_size,
                               compute_dtype == DataType::kFLOAT32);
  CHECK_EQ(v_dims.size(), 3);
  CHECK_EQ(v_dims[0], plan.num_chunks);
  CHECK_EQ(v_dims[1], plan.split_k * 36);
  CHECK_EQ(v_dims[2], plan.v_plane_max);
  const int64_t m_dw_plane = PadWinogradPlaneStride(C_out * C_in);

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {compute_dtype, output_dtype},
      [=]<typename TIn, typename TOut>() {
        const TIn *v_ptr = static_cast<const TIn *>(cached_v->DataPtr());
        const TIn *dy_ptr =
            static_cast<const TIn *>(grad_out_casted->DataPtr());
        TOut *dw_ptr = static_cast<TOut *>(grad_weight->DataPtr());
        TIn *d_ptr = static_cast<TIn *>(GetConvWorkspace(
            device, 1,
            static_cast<size_t>(plan.split_k * 36 * plan.m_plane_max) *
                sizeof(TIn)));
        float *m_dw_ptr = static_cast<float *>(GetConvWorkspace(
            device, 2,
            static_cast<size_t>(plan.split_k * 36 * m_dw_plane) *
                sizeof(float)));

        const FastDivMod tw_div(tile_w);
        const FastDivMod tiles_div(tiles_per_img);
        const int64_t v_chunk_stride = plan.split_k * 36 * plan.v_plane_max;
        for (int64_t ch = 0; ch < plan.num_chunks; ++ch) {
          const int64_t b0 = ch * plan.chunk_n;
          const int64_t cur_b = std::min(plan.chunk_n, N - b0);
          const int64_t cur_split =
              (plan.split_k > 1 && (cur_b % plan.split_k) == 0) ? plan.split_k
                                                                : 1;
          const int64_t P_sub = (cur_b / cur_split) * tiles_per_img;
          const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
          const int64_t d_plane = PadWinogradPlaneStride(C_out * P_sub);
          const FastDivMod p_sub_div(P_sub);
          const TIn *v_ch = v_ptr + ch * v_chunk_stride;

          LaunchWinogradF4x3GradOutputTransform<TIn>(
              dy_ptr + b0 * C_out * H_out * W_out, d_ptr, cur_b, C_out, H_out,
              W_out, tw_div, tiles_div, p_sub_div, d_plane, cuda_stream);

          if (!LaunchWinogradBatchedDwBf16<TIn>(
                  device, d_ptr, v_ch, m_dw_ptr, C_out, C_in, P_sub,
                  36 * cur_split, d_plane, v_plane, m_dw_plane, ch != 0,
                  cuda_stream)) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(C_in),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(P_sub),
                    .A = v_ch,
                    .lda = static_cast<int>(P_sub),
                    .B = d_ptr,
                    .ldb = static_cast<int>(P_sub),
                    .C = m_dw_ptr,
                    .ldc = static_cast<int>(C_in),
                    .alpha = 1.0f,
                    .beta = (ch == 0) ? 0.0f : 1.0f,
                    .batch_count = static_cast<int>(36 * cur_split),
                    .stride_a = v_plane,
                    .stride_b = d_plane,
                    .stride_c = m_dw_plane,
                    .input_dtype = compute_dtype,
                    .output_dtype = DataType::kFLOAT32,
                });
          }
        }

        LaunchWinogradF4x3GradWeightTransform<TOut>(m_dw_ptr, dw_ptr, C_out,
                                                    C_in, m_dw_plane,
                                                    plan.split_k, cuda_stream);
      },
      "CUDA Conv2dBackwardWeightCachedV");

  return grad_weight;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Conv2dBackwardInputAndWeightCachedV(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &cached_v,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &accum_grad_input,
    const std::vector<int64_t> &input_dims,
    const std::vector<int64_t> &weight_dims, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups) {
  const auto compute_dtype = cached_v->Dtype();
  const auto &v_dims = cached_v->Dims();
  if (v_dims.size() == 2) {
    const int64_t N = input_dims[0];
    const int64_t C_in = input_dims[1];
    const int64_t C_out = weight_dims[0];
    const int64_t kH = weight_dims[2];
    const int64_t kW = weight_dims[3];
    const auto &dy_dims = grad_output->Dims();
    const int64_t H_out = dy_dims[2];
    const int64_t W_out = dy_dims[3];
    const int64_t HW_out = H_out * W_out;
    const int64_t M_flat = N * HW_out;
    const int64_t K = C_in * kH * kW;
    CHECK_EQ(v_dims[0], K);
    CHECK_EQ(v_dims[1], M_flat);

    auto device = grad_output->GetDevice();
    auto weight_casted =
        weight->Dtype() == compute_dtype
            ? weight
            : std::make_shared<Tensor>(weight->To(compute_dtype));
    auto grad_out_casted =
        grad_output->Dtype() == compute_dtype
            ? grad_output
            : std::make_shared<Tensor>(grad_output->To(compute_dtype));
    const auto weight_out_dtype = (compute_dtype == DataType::kBFLOAT16)
                                      ? DataType::kFLOAT32
                                      : compute_dtype;
    const bool use_accum = accum_grad_input != nullptr &&
                           accum_grad_input->Dtype() == compute_dtype &&
                           accum_grad_input->Dims() == input_dims;
    auto grad_input =
        use_accum ? accum_grad_input
                  : std::make_shared<Tensor>(input_dims, compute_dtype, device);
    auto grad_weight =
        std::make_shared<Tensor>(weight_dims, weight_out_dtype, device);
    if (grad_input->NumElements() == 0 || grad_weight->NumElements() == 0) {
      return {grad_input, grad_weight};
    }

    const auto &cuda_stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();

    core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                                 DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
        {compute_dtype, weight_out_dtype},
        [=]<typename TIn, typename TOut>() {
          const TIn *cached_col = static_cast<const TIn *>(cached_v->DataPtr());
          const TIn *w_ptr = static_cast<const TIn *>(weight_casted->DataPtr());
          const TIn *dy_ptr =
              static_cast<const TIn *>(grad_out_casted->DataPtr());
          TIn *dx_ptr = static_cast<TIn *>(grad_input->DataPtr());
          TOut *dw_ptr = static_cast<TOut *>(grad_weight->DataPtr());
          TIn *dy_flat = static_cast<TIn *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(C_out * M_flat) * sizeof(TIn)));

          // 1. dX: try direct 4-phase row-parity 3x3 s=2 BF16 (skips dcol
          // workspace, cuBLAS dX, and Col2ImFlat3x3S2P1).
          bool direct_dx_done = false;
          if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
            direct_dx_done = LaunchDirectConv3x3S2P1BwdInputBf16(
                device, w_ptr, dy_ptr, dx_ptr, use_accum, N, C_out, C_in,
                input_dims[2], input_dims[3], H_out, W_out, kH, kW, sH, sW, pH,
                pW, dH, dW, groups, cuda_stream);
          }

          LaunchPermuteBCHWtoCBHW(dy_ptr, dy_flat, N, C_out, HW_out,
                                  cuda_stream);

          if (!direct_dx_done) {
            TIn *dcol_ptr = static_cast<TIn *>(GetConvWorkspace(
                device, 0, static_cast<size_t>(K * M_flat) * sizeof(TIn)));
            // 1. dX GEMM + scatter/unpermute
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kTranspose,
                    .m = static_cast<int>(M_flat),
                    .n = static_cast<int>(K),
                    .k = static_cast<int>(C_out),
                    .A = dy_flat,
                    .lda = static_cast<int>(M_flat),
                    .B = w_ptr,
                    .ldb = static_cast<int>(K),
                    .C = dcol_ptr,
                    .ldc = static_cast<int>(M_flat),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 1,
                    .input_dtype = compute_dtype,
                    .output_dtype = compute_dtype,
                });

            if (sH == 1 && sW == 1) {
              if (use_accum) {
                LaunchPermuteCBHWtoBCHW<TIn, true>(
                    dcol_ptr, static_cast<const TIn *>(nullptr), dx_ptr, N,
                    C_in, HW_out, cuda_stream);
              } else {
                LaunchPermuteCBHWtoBCHW<TIn, false>(
                    dcol_ptr, static_cast<const TIn *>(nullptr), dx_ptr, N,
                    C_in, HW_out, cuda_stream);
              }
            } else {
              constexpr unsigned int kBlock = 256;
              const FastDivMod w_out_div(W_out);
              const FastDivMod hw_out_div(HW_out);
              if (kH == 3 && kW == 3) {
                if (use_accum) {
                  Col2ImFlat3x3S2P1FastKernel<TIn, true>
                      <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                         cuda_stream>>>(
                          dcol_ptr, dx_ptr, static_cast<int32_t>(N),
                          static_cast<int32_t>(C_in),
                          static_cast<int32_t>(H_out), w_out_div, hw_out_div);
                } else {
                  Col2ImFlat3x3S2P1FastKernel<TIn, false>
                      <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                         cuda_stream>>>(
                          dcol_ptr, dx_ptr, static_cast<int32_t>(N),
                          static_cast<int32_t>(C_in),
                          static_cast<int32_t>(H_out), w_out_div, hw_out_div);
                }
              } else {
                bool dispatched_vec4 = false;
                if constexpr (sizeof(TIn) == 2) {
                  if ((W_out & 3) == 0 && Is16ByteAligned(dcol_ptr) &&
                      Is16ByteAligned(dx_ptr)) {
                    const int64_t W_v = W_out / 4;
                    const int64_t HW_v = H_out * W_v;
                    if (use_accum) {
                      Col2ImFlat1x1S2Vec4Kernel<TIn, true>
                          <<<Make2DGrid(N * HW_v, C_in, kBlock), kBlock, 0,
                             cuda_stream>>>(
                              dcol_ptr, dx_ptr, static_cast<int32_t>(N),
                              static_cast<int32_t>(C_in),
                              static_cast<int32_t>(H_out), FastDivMod(W_v),
                              ExactLog2OrNeg1(W_v), FastDivMod(HW_v),
                              ExactLog2OrNeg1(HW_v));
                    } else {
                      Col2ImFlat1x1S2Vec4Kernel<TIn, false>
                          <<<Make2DGrid(N * HW_v, C_in, kBlock), kBlock, 0,
                             cuda_stream>>>(
                              dcol_ptr, dx_ptr, static_cast<int32_t>(N),
                              static_cast<int32_t>(C_in),
                              static_cast<int32_t>(H_out), FastDivMod(W_v),
                              ExactLog2OrNeg1(W_v), FastDivMod(HW_v),
                              ExactLog2OrNeg1(HW_v));
                    }
                    dispatched_vec4 = true;
                  }
                }
                if (!dispatched_vec4) {
                  if (use_accum) {
                    Col2ImFlat1x1S2FastKernel<TIn, true>
                        <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                           cuda_stream>>>(
                            dcol_ptr, dx_ptr, static_cast<int32_t>(N),
                            static_cast<int32_t>(C_in),
                            static_cast<int32_t>(H_out), w_out_div, hw_out_div);
                  } else {
                    Col2ImFlat1x1S2FastKernel<TIn, false>
                        <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                           cuda_stream>>>(
                            dcol_ptr, dx_ptr, static_cast<int32_t>(N),
                            static_cast<int32_t>(C_in),
                            static_cast<int32_t>(H_out), w_out_div, hw_out_div);
                  }
                }
              }
            }
          }

          // 2. dW GEMM directly from cached_col (ZERO Im2Col / Permute!)
          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kTranspose,
                  .trans_b = GemmTranspose::kNoTranspose,
                  .m = static_cast<int>(K),
                  .n = static_cast<int>(C_out),
                  .k = static_cast<int>(M_flat),
                  .A = cached_col,
                  .lda = static_cast<int>(M_flat),
                  .B = dy_flat,
                  .ldb = static_cast<int>(M_flat),
                  .C = dw_ptr,
                  .ldc = static_cast<int>(K),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = 1,
                  .input_dtype = compute_dtype,
                  .output_dtype = weight_out_dtype,
              });
        },
        "CUDA Conv2dBackwardInputAndWeightCachedCol");
    return {grad_input, grad_weight};
  }
  if (!UseWinogradDualDy() || weight->Dtype() != compute_dtype) {
    auto gi =
        Conv2dBackwardInputImpl(weight, grad_output, accum_grad_input,
                                input_dims, sH, sW, pH, pW, dH, dW, groups);
    auto gw = Conv2dBackwardWeightCachedV(cached_v, grad_output, input_dims,
                                          weight_dims, sH, sW, pH, pW, dH, dW,
                                          groups);
    return {std::move(gi), std::move(gw)};
  }

  const int64_t N = input_dims[0];
  const int64_t C_in = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t C_out = weight_dims[0];
  const auto &dy_dims = grad_output->Dims();
  const int64_t H_out = dy_dims[2];
  const int64_t W_out = dy_dims[3];
  const int64_t HW_out = H_out * W_out;
  const int64_t HW_in = H_in * W_in;

  auto device = grad_output->GetDevice();
  auto grad_out_casted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  const auto weight_out_dtype = (compute_dtype == DataType::kBFLOAT16)
                                    ? DataType::kFLOAT32
                                    : compute_dtype;
  const bool use_accum = accum_grad_input != nullptr &&
                         accum_grad_input->Dtype() == compute_dtype &&
                         accum_grad_input->Dims() == input_dims;
  auto grad_input =
      use_accum ? accum_grad_input
                : std::make_shared<Tensor>(input_dims, compute_dtype, device);
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, weight_out_dtype, device);
  if (grad_input->NumElements() == 0 || grad_weight->NumElements() == 0) {
    return {grad_input, grad_weight};
  }

  const int64_t tile_h = (H_in + 3) / 4;
  const int64_t tile_w = (W_in + 3) / 4;
  const int64_t tiles_per_img = tile_h * tile_w;
  const int64_t elem_size = (compute_dtype == DataType::kFLOAT32)
                                ? 4
                                : ((compute_dtype == DataType::kBFLOAT16 ||
                                    compute_dtype == DataType::kFLOAT16)
                                       ? 2
                                       : 8);
  const WinogradCachePlan plan =
      ComputeWinogradCachePlan(N, C_in, C_out, tiles_per_img, elem_size,
                               compute_dtype == DataType::kFLOAT32);
  CHECK_EQ(v_dims.size(), 3);
  CHECK_EQ(v_dims[0], plan.num_chunks);
  CHECK_EQ(v_dims[1], plan.split_k * 36);
  CHECK_EQ(v_dims[2], plan.v_plane_max);

  const int64_t P_chunk_max = plan.chunk_n * tiles_per_img;
  const int64_t v_dy_plane_max = PadWinogradPlaneStride(C_out * P_chunk_max);
  const int64_t m_dx_plane_max = PadWinogradPlaneStride(C_in * P_chunk_max);
  const int64_t u_flip_plane = PadWinogradPlaneStride(C_in * C_out);
  const int64_t m_dw_plane = PadWinogradPlaneStride(C_out * C_in);

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {compute_dtype, weight_out_dtype},
      [=]<typename TIn, typename TOut>() {
        const TIn *w_ptr = static_cast<const TIn *>(weight->DataPtr());
        const TIn *v_ptr = static_cast<const TIn *>(cached_v->DataPtr());
        const TIn *dy_ptr =
            static_cast<const TIn *>(grad_out_casted->DataPtr());
        TIn *dx_ptr = static_cast<TIn *>(grad_input->DataPtr());
        TOut *dw_ptr = static_cast<TOut *>(grad_weight->DataPtr());

        // Slot 0: v_dy [36, v_dy_plane_max]
        TIn *v_dy_ptr = static_cast<TIn *>(GetConvWorkspace(
            device, 0, static_cast<size_t>(36 * v_dy_plane_max) * sizeof(TIn)));
        // Slot 1: reused for d_ptr (dW GEMM) then m_dx_ptr (dX GEMM)
        const size_t slot1_bytes =
            std::max(static_cast<size_t>(plan.split_k * 36 * plan.m_plane_max) *
                         sizeof(TIn),
                     static_cast<size_t>(36 * m_dx_plane_max) * sizeof(TIn));
        TIn *slot1_ptr =
            static_cast<TIn *>(GetConvWorkspace(device, 1, slot1_bytes));

        const FastDivMod tw_div(tile_w);
        const FastDivMod tiles_div(tiles_per_img);
        const int64_t v_chunk_stride = plan.split_k * 36 * plan.v_plane_max;

        if (plan.num_chunks == 1) {
          // Single-chunk fast path: zero extra Slot-2 memory (m_dw -> dW frees
          // Slot 2 before u_flip uses Slot 2).
          const int64_t cur_b = N;
          const int64_t cur_split =
              (plan.split_k > 1 && (cur_b % plan.split_k) == 0) ? plan.split_k
                                                                : 1;
          const int64_t P = cur_b * tiles_per_img;
          const int64_t P_sub = (cur_b / cur_split) * tiles_per_img;
          const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
          const int64_t d_plane = PadWinogradPlaneStride(C_out * P_sub);
          const int64_t v_dy_plane = PadWinogradPlaneStride(C_out * P);
          const int64_t m_dx_plane = PadWinogradPlaneStride(C_in * P);
          const FastDivMod p_sub_div(P_sub);

          LaunchWinogradF4x3DualGradOutputTransform<TIn>(
              dy_ptr, v_dy_ptr, slot1_ptr, cur_b, C_out, H_out, W_out, tw_div,
              tiles_div, p_sub_div, v_dy_plane, d_plane, cuda_stream);

          const size_t m_dw_bytes =
              static_cast<size_t>(plan.split_k * 36 * m_dw_plane) *
              sizeof(float);
          const size_t u_flip_bytes =
              static_cast<size_t>(36 * u_flip_plane) * sizeof(TIn);
          void *slot2_raw =
              GetConvWorkspace(device, 2, std::max(m_dw_bytes, u_flip_bytes));
          float *m_dw_ptr = static_cast<float *>(slot2_raw);

          if (!LaunchWinogradBatchedDwBf16<TIn>(
                  device, slot1_ptr, v_ptr, m_dw_ptr, C_out, C_in, P_sub,
                  36 * cur_split, d_plane, v_plane, m_dw_plane, false,
                  cuda_stream)) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(C_in),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(P_sub),
                    .A = v_ptr,
                    .lda = static_cast<int>(P_sub),
                    .B = slot1_ptr,
                    .ldb = static_cast<int>(P_sub),
                    .C = m_dw_ptr,
                    .ldc = static_cast<int>(C_in),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = static_cast<int>(36 * cur_split),
                    .stride_a = v_plane,
                    .stride_b = d_plane,
                    .stride_c = m_dw_plane,
                    .input_dtype = compute_dtype,
                    .output_dtype = DataType::kFLOAT32,
                });
          }

          LaunchWinogradF4x3GradWeightTransform<TOut>(
              m_dw_ptr, dw_ptr, C_out, C_in, m_dw_plane, plan.split_k,
              cuda_stream);

          TIn *u_flip_ptr = static_cast<TIn *>(slot2_raw);
          LaunchWinogradF4x3FilterTransform<TIn, true>(
              w_ptr, u_flip_ptr, C_out, C_in, u_flip_plane, cuda_stream);

          if (!LaunchWinogradBatchedFwdDxBf16<TIn>(
                  device, u_flip_ptr, v_dy_ptr, slot1_ptr, C_in, P, C_out, 36,
                  u_flip_plane, v_dy_plane, m_dx_plane, cuda_stream)) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(P),
                    .n = static_cast<int>(C_in),
                    .k = static_cast<int>(C_out),
                    .A = v_dy_ptr,
                    .lda = static_cast<int>(P),
                    .B = u_flip_ptr,
                    .ldb = static_cast<int>(C_out),
                    .C = slot1_ptr,
                    .ldc = static_cast<int>(P),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 36,
                    .stride_a = v_dy_plane,
                    .stride_b = u_flip_plane,
                    .stride_c = m_dx_plane,
                    .input_dtype = compute_dtype,
                    .output_dtype = compute_dtype,
                });
          }

          if (use_accum) {
            LaunchWinogradF4x3OutputTransform<TIn, true>(
                slot1_ptr, static_cast<const TIn *>(nullptr), dx_ptr, cur_b,
                C_in, H_in, W_in, tw_div, tiles_div, m_dx_plane, cuda_stream);
          } else {
            LaunchWinogradF4x3OutputTransform<TIn, false>(
                slot1_ptr, static_cast<const TIn *>(nullptr), dx_ptr, cur_b,
                C_in, H_in, W_in, tw_div, tiles_div, m_dx_plane, cuda_stream);
          }
          return;
        }

        // Multi-chunk path (e.g., 32x32 C=64): pack tiny u_flip + m_dw in Slot
        // 2
        const size_t u_flip_bytes =
            ((static_cast<size_t>(36 * u_flip_plane) * sizeof(TIn) + 255) /
             256) *
            256;
        const size_t m_dw_bytes =
            static_cast<size_t>(plan.split_k * 36 * m_dw_plane) * sizeof(float);
        uint8_t *slot2_raw = static_cast<uint8_t *>(
            GetConvWorkspace(device, 2, u_flip_bytes + m_dw_bytes));
        TIn *u_flip_ptr = reinterpret_cast<TIn *>(slot2_raw);
        float *m_dw_ptr = reinterpret_cast<float *>(slot2_raw + u_flip_bytes);

        LaunchWinogradF4x3FilterTransform<TIn, true>(
            w_ptr, u_flip_ptr, C_out, C_in, u_flip_plane, cuda_stream);

        for (int64_t ch = 0; ch < plan.num_chunks; ++ch) {
          const int64_t b0 = ch * plan.chunk_n;
          const int64_t cur_b = std::min(plan.chunk_n, N - b0);
          const int64_t cur_split =
              (plan.split_k > 1 && (cur_b % plan.split_k) == 0) ? plan.split_k
                                                                : 1;
          const int64_t P = cur_b * tiles_per_img;
          const int64_t P_sub = (cur_b / cur_split) * tiles_per_img;
          const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
          const int64_t d_plane = PadWinogradPlaneStride(C_out * P_sub);
          const int64_t v_dy_plane = PadWinogradPlaneStride(C_out * P);
          const int64_t m_dx_plane = PadWinogradPlaneStride(C_in * P);
          const FastDivMod p_sub_div(P_sub);
          const TIn *v_ch = v_ptr + ch * v_chunk_stride;

          LaunchWinogradF4x3DualGradOutputTransform<TIn>(
              dy_ptr + b0 * C_out * HW_out, v_dy_ptr, slot1_ptr, cur_b, C_out,
              H_out, W_out, tw_div, tiles_div, p_sub_div, v_dy_plane, d_plane,
              cuda_stream);

          if (!LaunchWinogradBatchedDwBf16<TIn>(
                  device, slot1_ptr, v_ch, m_dw_ptr, C_out, C_in, P_sub,
                  36 * cur_split, d_plane, v_plane, m_dw_plane, ch != 0,
                  cuda_stream)) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(C_in),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(P_sub),
                    .A = v_ch,
                    .lda = static_cast<int>(P_sub),
                    .B = slot1_ptr,
                    .ldb = static_cast<int>(P_sub),
                    .C = m_dw_ptr,
                    .ldc = static_cast<int>(C_in),
                    .alpha = 1.0f,
                    .beta = (ch == 0) ? 0.0f : 1.0f,
                    .batch_count = static_cast<int>(36 * cur_split),
                    .stride_a = v_plane,
                    .stride_b = d_plane,
                    .stride_c = m_dw_plane,
                    .input_dtype = compute_dtype,
                    .output_dtype = DataType::kFLOAT32,
                });
          }

          if (!LaunchWinogradBatchedFwdDxBf16<TIn>(
                  device, u_flip_ptr, v_dy_ptr, slot1_ptr, C_in, P, C_out, 36,
                  u_flip_plane, v_dy_plane, m_dx_plane, cuda_stream)) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(P),
                    .n = static_cast<int>(C_in),
                    .k = static_cast<int>(C_out),
                    .A = v_dy_ptr,
                    .lda = static_cast<int>(P),
                    .B = u_flip_ptr,
                    .ldb = static_cast<int>(C_out),
                    .C = slot1_ptr,
                    .ldc = static_cast<int>(P),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = 36,
                    .stride_a = v_dy_plane,
                    .stride_b = u_flip_plane,
                    .stride_c = m_dx_plane,
                    .input_dtype = compute_dtype,
                    .output_dtype = compute_dtype,
                });
          }

          if (use_accum) {
            LaunchWinogradF4x3OutputTransform<TIn, true>(
                slot1_ptr, static_cast<const TIn *>(nullptr),
                dx_ptr + b0 * C_in * HW_in, cur_b, C_in, H_in, W_in, tw_div,
                tiles_div, m_dx_plane, cuda_stream);
          } else {
            LaunchWinogradF4x3OutputTransform<TIn, false>(
                slot1_ptr, static_cast<const TIn *>(nullptr),
                dx_ptr + b0 * C_in * HW_in, cur_b, C_in, H_in, W_in, tw_div,
                tiles_div, m_dx_plane, cuda_stream);
          }
        }

        LaunchWinogradF4x3GradWeightTransform<TOut>(m_dw_ptr, dw_ptr, C_out,
                                                    C_in, m_dw_plane,
                                                    plan.split_k, cuda_stream);
      },
      "CUDA Conv2dBackwardInputAndWeightCachedV");

  return {grad_input, grad_weight};
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Conv2dBackwardInputAndWeightFlat(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &accum_grad_input,
    const std::vector<int64_t> &input_dims,
    const std::vector<int64_t> &weight_dims, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups) {
  const int64_t N = input_dims[0];
  const int64_t C_in = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t C_out = weight_dims[0];
  const int64_t kH = weight_dims[2];
  const int64_t kW = weight_dims[3];
  const auto &dy_dims = grad_output->Dims();
  const int64_t H_out = dy_dims[2];
  const int64_t W_out = dy_dims[3];
  const int64_t HW_out = H_out * W_out;
  const int64_t HW_in = H_in * W_in;
  const auto compute_dtype = input->Dtype();
  const int64_t elem_size = (compute_dtype == DataType::kFLOAT32)
                                ? 4
                                : ((compute_dtype == DataType::kBFLOAT16 ||
                                    compute_dtype == DataType::kFLOAT16)
                                       ? 2
                                       : 8);

  const bool bypass_pw4x4_bf16 =
      (compute_dtype == DataType::kBFLOAT16 && HW_out == 16 &&
       GetDirect1x1FwdDxTcMode() == 5 && GetDirect1x1DwTcMode() > 0 &&
       (N % 2) == 0 && N >= 16 && (C_in % 8) == 0 && (C_out % 8) == 0 &&
       C_out >= 48 && C_in >= 48);
  const bool bypass_pw4x4_tf32 =
      (compute_dtype == DataType::kFLOAT32 && AllowConvTf32Env() &&
       HW_out == 16 && GetDirect1x1FwdDxTf32Mode() >= 3 &&
       GetDirect1x1DwTf32Mode() >= 2 && N >= 2 && (C_in % 4) == 0 &&
       (C_out % 4) == 0 && C_out >= 16 && C_in >= 16);
  const bool is_1x1_pw_flat =
      (groups == 1 && N > 1 && kH == 1 && kW == 1 && sH == 1 && sW == 1 &&
       pH == 0 && pW == 0 && HW_out < GetPointwiseBatchedMinHW() &&
       !bypass_pw4x4_bf16 && !bypass_pw4x4_tf32 &&
       (C_in + C_out) * N * HW_out * elem_size <= kConvWorkspaceBytes);
  const bool bypass_s2_3x3_bf16 = CanBypassS2_3x3Bf16Cache(
      compute_dtype, N, C_out, C_in, H_in, W_in, H_out, W_out, kH, kW, sH, sW,
      pH, pW, dH, dW, groups, false, grad_output->GetDevice().index());
  const bool is_3x3_s2_p1 =
      (groups == 1 && N > 1 && kH == 3 && kW == 3 && sH == 2 && sW == 2 &&
       pH == 1 && pW == 1 && dH == 1 && dW == 1 && H_in == 2 * H_out &&
       W_in == 2 * W_out && !bypass_s2_3x3_bf16);
  const bool bypass_s2_1x1_bf16 = CanBypassS2_1x1Bf16Cache(
      compute_dtype, N, C_out, C_in, H_in, W_in, H_out, W_out, kH, kW, sH, sW,
      pH, pW, dH, dW, groups, false, grad_output->GetDevice().index());
  const bool is_1x1_s2_p0 =
      (groups == 1 && N > 1 && kH == 1 && kW == 1 && sH == 2 && sW == 2 &&
       pH == 0 && pW == 0 && dH == 1 && dW == 1 && H_in == 2 * H_out &&
       W_in == 2 * W_out && !bypass_s2_1x1_bf16);
  const bool can_fuse = UseConvFusedFlatDy() &&
                        weight->Dtype() == compute_dtype &&
                        (is_1x1_pw_flat || is_3x3_s2_p1 || is_1x1_s2_p0);
  if (!can_fuse) {
    auto gi =
        Conv2dBackwardInputImpl(weight, grad_output, accum_grad_input,
                                input_dims, sH, sW, pH, pW, dH, dW, groups);
    auto gw = Conv2dBackwardWeight(input, grad_output, weight_dims, sH, sW, pH,
                                   pW, dH, dW, groups);
    return {std::move(gi), std::move(gw)};
  }

  auto device = grad_output->GetDevice();
  auto grad_out_casted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  const auto weight_out_dtype = (compute_dtype == DataType::kBFLOAT16)
                                    ? DataType::kFLOAT32
                                    : compute_dtype;
  const bool use_accum = accum_grad_input != nullptr &&
                         accum_grad_input->Dtype() == compute_dtype &&
                         accum_grad_input->Dims() == input_dims;
  auto grad_input =
      use_accum ? accum_grad_input
                : std::make_shared<Tensor>(input_dims, compute_dtype, device);
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, weight_out_dtype, device);
  if (grad_input->NumElements() == 0 || grad_weight->NumElements() == 0) {
    return {grad_input, grad_weight};
  }

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {compute_dtype, weight_out_dtype},
      [=]<typename TIn, typename TOut>() {
        const TIn *x_ptr = static_cast<const TIn *>(input->DataPtr());
        const TIn *w_ptr = static_cast<const TIn *>(weight->DataPtr());
        const TIn *dy_ptr =
            static_cast<const TIn *>(grad_out_casted->DataPtr());
        TIn *dx_ptr = static_cast<TIn *>(grad_input->DataPtr());
        TOut *dw_ptr = static_cast<TOut *>(grad_weight->DataPtr());

        if (is_1x1_pw_flat) {
          const int64_t M_flat = N * HW_out;
          // Slot 0: dy_flat (computed ONCE, reused for both dX and dW GEMMs).
          TIn *dy_flat = static_cast<TIn *>(GetConvWorkspace(
              device, 0, static_cast<size_t>(C_out * M_flat) * sizeof(TIn)));
          // Slot 1: dx_flat (dX), then immediately reused for x_perm (dW),
          // keeping peak VRAM at +0 MB (no Slot 2 allocation).
          TIn *slot1_buf = static_cast<TIn *>(GetConvWorkspace(
              device, 1, static_cast<size_t>(C_in * M_flat) * sizeof(TIn)));

          LaunchPermuteBCHWtoCBHW(dy_ptr, dy_flat, N, C_out, HW_out,
                                  cuda_stream);

          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kNoTranspose,
                  .trans_b = GemmTranspose::kTranspose,
                  .m = static_cast<int>(M_flat),
                  .n = static_cast<int>(C_in),
                  .k = static_cast<int>(C_out),
                  .A = dy_flat,
                  .lda = static_cast<int>(M_flat),
                  .B = w_ptr,
                  .ldb = static_cast<int>(C_in),
                  .C = slot1_buf,
                  .ldc = static_cast<int>(M_flat),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = 1,
                  .input_dtype = compute_dtype,
                  .output_dtype = compute_dtype,
              });

          if (use_accum) {
            LaunchPermuteCBHWtoBCHW<TIn, true>(
                slot1_buf, static_cast<const TIn *>(nullptr), dx_ptr, N, C_in,
                HW_out, cuda_stream);
          } else {
            LaunchPermuteCBHWtoBCHW<TIn, false>(
                slot1_buf, static_cast<const TIn *>(nullptr), dx_ptr, N, C_in,
                HW_out, cuda_stream);
          }

          // Reuse Slot 1 for x_perm while dy_flat stays L2-hot in Slot 0!
          LaunchPermuteBCHWtoCBHW(x_ptr, slot1_buf, N, C_in, HW_out,
                                  cuda_stream);

          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kTranspose,
                  .trans_b = GemmTranspose::kNoTranspose,
                  .m = static_cast<int>(C_in),
                  .n = static_cast<int>(C_out),
                  .k = static_cast<int>(M_flat),
                  .A = slot1_buf,
                  .lda = static_cast<int>(M_flat),
                  .B = dy_flat,
                  .ldb = static_cast<int>(M_flat),
                  .C = dw_ptr,
                  .ldc = static_cast<int>(C_in),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = 1,
                  .input_dtype = compute_dtype,
                  .output_dtype = weight_out_dtype,
              });
          return;
        }

        // Stride-2 fast path (3x3 s=2 p=1 or 1x1 s=2 p=0): share dy_flat_pt
        // in Slot 1 across dX and dW inside the same chunk loop (+0 MB VRAM).
        const int64_t K = C_in * kH * kW;
        const int64_t col_elems_per_img = K * HW_out;
        const int64_t dy_elems_per_img = C_out * HW_out;
        const int64_t bytes_per_img = (col_elems_per_img + dy_elems_per_img) *
                                      static_cast<int64_t>(sizeof(TIn));
        const int64_t chunk_n = std::max<int64_t>(
            1, std::min<int64_t>(N, kConvWorkspaceBytes /
                                        std::max<int64_t>(bytes_per_img, 1)));
        TIn *col_ptr = static_cast<TIn *>(GetConvWorkspace(
            device, 0,
            static_cast<size_t>(chunk_n * col_elems_per_img) * sizeof(TIn)));
        TIn *dy_flat_ptr = static_cast<TIn *>(GetConvWorkspace(
            device, 1,
            static_cast<size_t>(chunk_n * dy_elems_per_img) * sizeof(TIn)));

        constexpr unsigned int kBlock = 256;
        const FastDivMod w_out_div(W_out);
        const FastDivMod hw_out_div(HW_out);
        for (int64_t b0 = 0; b0 < N; b0 += chunk_n) {
          const int64_t cur_b = std::min(chunk_n, N - b0);
          const int64_t M_flat = cur_b * HW_out;
          const TIn *dy_gemm_ptr = nullptr;
          if (cur_b == 1) {
            dy_gemm_ptr = dy_ptr + b0 * C_out * HW_out;
          } else {
            LaunchPermuteBCHWtoCBHW(dy_ptr + b0 * C_out * HW_out, dy_flat_ptr,
                                    cur_b, C_out, HW_out, cuda_stream);
            dy_gemm_ptr = dy_flat_ptr;
          }

          // 1. dX GEMM + Col2Im
          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kNoTranspose,
                  .trans_b = GemmTranspose::kTranspose,
                  .m = static_cast<int>(M_flat),
                  .n = static_cast<int>(K),
                  .k = static_cast<int>(C_out),
                  .A = dy_gemm_ptr,
                  .lda = static_cast<int>(M_flat),
                  .B = w_ptr,
                  .ldb = static_cast<int>(K),
                  .C = col_ptr,
                  .ldc = static_cast<int>(M_flat),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = 1,
                  .input_dtype = compute_dtype,
                  .output_dtype = compute_dtype,
              });

          TIn *dx_chunk = dx_ptr + b0 * C_in * HW_in;
          if (is_3x3_s2_p1) {
            if (use_accum) {
              Col2ImFlat3x3S2P1FastKernel<TIn, true>
                  <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                     cuda_stream>>>(
                      col_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                      static_cast<int32_t>(C_in), static_cast<int32_t>(H_out),
                      w_out_div, hw_out_div);
            } else {
              Col2ImFlat3x3S2P1FastKernel<TIn, false>
                  <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                     cuda_stream>>>(
                      col_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                      static_cast<int32_t>(C_in), static_cast<int32_t>(H_out),
                      w_out_div, hw_out_div);
            }
          } else {
            bool dispatched_vec4 = false;
            if constexpr (sizeof(TIn) == 2) {
              if ((W_out & 3) == 0 && Is16ByteAligned(col_ptr) &&
                  Is16ByteAligned(dx_chunk)) {
                const int64_t W_v = W_out / 4;
                const int64_t HW_v = H_out * W_v;
                if (use_accum) {
                  Col2ImFlat1x1S2Vec4Kernel<TIn, true>
                      <<<Make2DGrid(cur_b * HW_v, C_in, kBlock), kBlock, 0,
                         cuda_stream>>>(
                          col_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                          static_cast<int32_t>(C_in),
                          static_cast<int32_t>(H_out), FastDivMod(W_v),
                          ExactLog2OrNeg1(W_v), FastDivMod(HW_v),
                          ExactLog2OrNeg1(HW_v));
                } else {
                  Col2ImFlat1x1S2Vec4Kernel<TIn, false>
                      <<<Make2DGrid(cur_b * HW_v, C_in, kBlock), kBlock, 0,
                         cuda_stream>>>(
                          col_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                          static_cast<int32_t>(C_in),
                          static_cast<int32_t>(H_out), FastDivMod(W_v),
                          ExactLog2OrNeg1(W_v), FastDivMod(HW_v),
                          ExactLog2OrNeg1(HW_v));
                }
                dispatched_vec4 = true;
              }
            }
            if (!dispatched_vec4) {
              if (use_accum) {
                Col2ImFlat1x1S2FastKernel<TIn, true>
                    <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                       cuda_stream>>>(
                        col_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                        static_cast<int32_t>(C_in), static_cast<int32_t>(H_out),
                        w_out_div, hw_out_div);
              } else {
                Col2ImFlat1x1S2FastKernel<TIn, false>
                    <<<Make2DGrid(M_flat, C_in, kBlock), kBlock, 0,
                       cuda_stream>>>(
                        col_ptr, dx_chunk, static_cast<int32_t>(cur_b),
                        static_cast<int32_t>(C_in), static_cast<int32_t>(H_out),
                        w_out_div, hw_out_div);
              }
            }
          }

          // 2. dW Im2Col + GEMM (reusing Slot 0 col_ptr and Slot 1 dy_gemm_ptr)
          if (is_3x3_s2_p1) {
            Im2ColFlat3x3S2P1Kernel<<<Make2DGrid(M_flat, C_in, kBlock), kBlock,
                                      0, cuda_stream>>>(
                x_ptr + b0 * C_in * HW_in, col_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C_in), static_cast<int32_t>(H_in),
                static_cast<int32_t>(W_in), w_out_div, hw_out_div);
          } else {
            LaunchIm2ColFlat1x1S2<TIn>(x_ptr + b0 * C_in * HW_in, col_ptr,
                                       cur_b, C_in, H_in, W_in, H_out, W_out,
                                       w_out_div, hw_out_div, cuda_stream);
          }

          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kTranspose,
                  .trans_b = GemmTranspose::kNoTranspose,
                  .m = static_cast<int>(K),
                  .n = static_cast<int>(C_out),
                  .k = static_cast<int>(M_flat),
                  .A = col_ptr,
                  .lda = static_cast<int>(M_flat),
                  .B = dy_gemm_ptr,
                  .ldb = static_cast<int>(M_flat),
                  .C = dw_ptr,
                  .ldc = static_cast<int>(K),
                  .alpha = 1.0f,
                  .beta = (b0 == 0) ? 0.0f : 1.0f,
                  .batch_count = 1,
                  .input_dtype = compute_dtype,
                  .output_dtype = weight_out_dtype,
              });
        }
      },
      "CUDA Conv2dBackwardInputAndWeightFlat");

  return {grad_input, grad_weight};
}

namespace {
template <int BLOCK_SIZE>
__device__ __forceinline__ void BnWinoBlockReduceSum2(float &v1, float &v2) {
  static_assert(BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024);
  constexpr int kWarps = BLOCK_SIZE / 32;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v1 += __shfl_down_sync(0xffffffffu, v1, offset);
    v2 += __shfl_down_sync(0xffffffffu, v2, offset);
  }
  __shared__ float smem_s1[kWarps];
  __shared__ float smem_s2[kWarps];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    smem_s1[warp] = v1;
    smem_s2[warp] = v2;
  }
  __syncthreads();
  if (warp == 0) {
    float r1 = (lane < kWarps) ? smem_s1[lane] : 0.0f;
    float r2 = (lane < kWarps) ? smem_s2[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      r1 += __shfl_down_sync(0xffffffffu, r1, offset);
      r2 += __shfl_down_sync(0xffffffffu, r2, offset);
    }
    v1 = r1;
    v2 = r2;
  }
}

__global__ void BnEvalStatsKernel(const float *__restrict__ running_mean,
                                  const float *__restrict__ running_var,
                                  float *__restrict__ save_mean,
                                  float *__restrict__ save_invstd, int32_t C,
                                  float eps) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                    static_cast<int32_t>(threadIdx.x);
  if (c < C) {
    save_mean[c] = running_mean[c];
    save_invstd[c] = rsqrtf(running_var[c] + eps);
  }
}

template <int BLOCK_SIZE, typename T, int VecSize>
__global__ __launch_bounds__(BLOCK_SIZE) void BnStatsOnlySinglePassVecKernel(
    const T *__restrict__ x_ptr, int32_t N, int32_t C, int32_t HW,
    FastDivMod hw_v_div, int32_t hw_v_shift, double inv_M,
    double inv_M_unbiased, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int64_t *__restrict__ num_batches_tracked,
    float momentum, float eps) {
  using VecT = AlignedConvVec<T, VecSize>;
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t hw_v_len = hw_v_div.d;
  const int32_t total_v = N * hw_v_len;
  const float shift_val =
      common::cuda::Cast<float>(x_ptr[static_cast<int64_t>(c) * HW]);
  float sum_d = 0.0f;
  float sum_d2 = 0.0f;
  for (int32_t v = static_cast<int32_t>(threadIdx.x); v < total_v;
       v += BLOCK_SIZE) {
    int32_t n, hv;
    if (hw_v_shift >= 0) {
      n = v >> hw_v_shift;
      hv = v & ((1 << hw_v_shift) - 1);
    } else {
      hw_v_div.DivMod(v, n, hv);
    }
    const T *src =
        x_ptr + (static_cast<int64_t>(n) * C + c) * HW + hv * VecSize;
    if constexpr (std::is_same_v<T, __nv_bfloat16> && VecSize == 8) {
      const uint4 raw = *reinterpret_cast<const uint4 *>(src);
      const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(p2[k]);
        const float d0 = f2.x - shift_val;
        const float d1 = f2.y - shift_val;
        sum_d += d0 + d1;
        sum_d2 = fmaf(d0, d0, sum_d2);
        sum_d2 = fmaf(d1, d1, sum_d2);
      }
    } else {
      const VecT vec = *reinterpret_cast<const VecT *>(src);
#pragma unroll
      for (int k = 0; k < VecSize; ++k) {
        const float d = common::cuda::Cast<float>(vec.val[k]) - shift_val;
        sum_d += d;
        sum_d2 = fmaf(d, d, sum_d2);
      }
    }
  }
  BnWinoBlockReduceSum2<BLOCK_SIZE>(sum_d, sum_d2);
  if (threadIdx.x == 0) {
    const double d_sum = static_cast<double>(sum_d);
    const double d_sq = static_cast<double>(sum_d2);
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

template <int BLOCK_SIZE, typename T, int VecSize>
__global__ __launch_bounds__(BLOCK_SIZE) void BnStatsOnlySplitVecKernel(
    const T *__restrict__ x_ptr, int32_t N, int32_t C, int32_t HW,
    FastDivMod hw_v_div, int32_t hw_v_shift, int32_t blocks_per_c, double inv_M,
    double inv_M_unbiased, float2 *__restrict__ partials,
    int32_t *__restrict__ counter, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int64_t *__restrict__ num_batches_tracked,
    float momentum, float eps) {
  using VecT = AlignedConvVec<T, VecSize>;
  const int32_t blk_id = static_cast<int32_t>(blockIdx.x);
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C || blk_id >= blocks_per_c) {
    return;
  }
  const int32_t hw_v_len = hw_v_div.d;
  const int32_t total_v = N * hw_v_len;
  const int32_t chunk_v = (total_v + blocks_per_c - 1) / blocks_per_c;
  const int32_t v_start = blk_id * chunk_v;
  const int32_t v_end =
      (v_start + chunk_v < total_v) ? (v_start + chunk_v) : total_v;
  const float shift_val =
      common::cuda::Cast<float>(x_ptr[static_cast<int64_t>(c) * HW]);
  float sum_d = 0.0f;
  float sum_d2 = 0.0f;
  for (int32_t v = v_start + static_cast<int32_t>(threadIdx.x); v < v_end;
       v += BLOCK_SIZE) {
    int32_t n, hv;
    if (hw_v_shift >= 0) {
      n = v >> hw_v_shift;
      hv = v & ((1 << hw_v_shift) - 1);
    } else {
      hw_v_div.DivMod(v, n, hv);
    }
    const T *src =
        x_ptr + (static_cast<int64_t>(n) * C + c) * HW + hv * VecSize;
    if constexpr (std::is_same_v<T, __nv_bfloat16> && VecSize == 8) {
      const uint4 raw = *reinterpret_cast<const uint4 *>(src);
      const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(p2[k]);
        const float d0 = f2.x - shift_val;
        const float d1 = f2.y - shift_val;
        sum_d += d0 + d1;
        sum_d2 = fmaf(d0, d0, sum_d2);
        sum_d2 = fmaf(d1, d1, sum_d2);
      }
    } else {
      const VecT vec = *reinterpret_cast<const VecT *>(src);
#pragma unroll
      for (int k = 0; k < VecSize; ++k) {
        const float d = common::cuda::Cast<float>(vec.val[k]) - shift_val;
        sum_d += d;
        sum_d2 = fmaf(d, d, sum_d2);
      }
    }
  }
  BnWinoBlockReduceSum2<BLOCK_SIZE>(sum_d, sum_d2);
  if (threadIdx.x == 0) {
    partials[static_cast<int64_t>(c) * blocks_per_c + blk_id] =
        make_float2(sum_d, sum_d2);
    __threadfence();
    const int32_t done = atomicAdd(&counter[c], 1) + 1;
    if (done == blocks_per_c) {
      atomicExch(&counter[c], 0);
      const float2 *cp = partials + static_cast<int64_t>(c) * blocks_per_c;
      double d_sum = 0.0;
      double d_sq = 0.0;
      for (int32_t b = 0; b < blocks_per_c; ++b) {
        const float2 p = __ldcg(cp + b);
        d_sum += static_cast<double>(p.x);
        d_sq += static_cast<double>(p.y);
      }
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
}

template <typename T>
inline void LaunchWinogradF4x3InputTransformBnRelu(
    const T *x_ptr, T *v_ptr, int64_t cur_b, int64_t C, int64_t H, int64_t W,
    const FastDivMod &p_sub_div, int64_t plane_stride, const float *bn_mean,
    const float *bn_invstd, const float *bn_gamma, const float *bn_beta,
    cudaStream_t stream) {
  constexpr unsigned int kBlock = 256;
  const int32_t p_sub_shift = ExactLog2OrNeg1(p_sub_div.d);
  const bool use_ldcs = UseWinoLdcs();
  const bool use_bf16_smem = UseWinoBf16Smem();
  if (H == 32 && W == 32) {
    const dim3 grid(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(cur_b, 4)));
    DispatchBf16Smem<T>(use_bf16_smem, [&]<bool Bf16Smem>() {
      DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
        WinogradF4x3InputTransformSharedKernel<32, T, UseLdcs, Bf16Smem, true>
            <<<grid, kBlock, 0, stream>>>(
                x_ptr, v_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride,
                bn_mean, bn_invstd, bn_gamma, bn_beta);
      });
    });
    return;
  }
  if (H == 16 && W == 16) {
    const dim3 grid(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(cur_b, 16)));
    DispatchBf16Smem<T>(use_bf16_smem, [&]<bool Bf16Smem>() {
      DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
        WinogradF4x3InputTransformSharedKernel<16, T, UseLdcs, Bf16Smem, true>
            <<<grid, kBlock, 0, stream>>>(
                x_ptr, v_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride,
                bn_mean, bn_invstd, bn_gamma, bn_beta);
      });
    });
    return;
  }
  if (H == 8 && W == 8) {
    const dim3 grid(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(CEIL_DIV(cur_b, 64)));
    DispatchBf16Smem<T>(use_bf16_smem, [&]<bool Bf16Smem>() {
      DispatchFloatLdcs<T>(use_ldcs, [&]<bool UseLdcs>() {
        WinogradF4x3InputTransformSharedKernel<8, T, UseLdcs, Bf16Smem, true>
            <<<grid, kBlock, 0, stream>>>(
                x_ptr, v_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride,
                bn_mean, bn_invstd, bn_gamma, bn_beta);
      });
    });
    return;
  }
  // H == 4 && W == 4
  if constexpr (!std::is_same_v<T, double>) {
    if (cur_b >= 128) {
      const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 128)),
                      static_cast<unsigned int>(CEIL_DIV(C, 2)));
      WinogradF4x3InputTransform4x4Kernel<T, 128, true>
          <<<grid, kBlock, 0, stream>>>(
              x_ptr, v_ptr, static_cast<int32_t>(cur_b),
              static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride,
              bn_mean, bn_invstd, bn_gamma, bn_beta);
      return;
    }
    if (cur_b >= 64) {
      const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 64)),
                      static_cast<unsigned int>(CEIL_DIV(C, 4)));
      WinogradF4x3InputTransform4x4Kernel<T, 64, true>
          <<<grid, kBlock, 0, stream>>>(
              x_ptr, v_ptr, static_cast<int32_t>(cur_b),
              static_cast<int32_t>(C), p_sub_div, p_sub_shift, plane_stride,
              bn_mean, bn_invstd, bn_gamma, bn_beta);
      return;
    }
    const dim3 grid(static_cast<unsigned int>(CEIL_DIV(cur_b, 32)),
                    static_cast<unsigned int>(CEIL_DIV(C, 8)));
    WinogradF4x3InputTransform4x4Kernel<T, 32, true>
        <<<grid, kBlock, 0, stream>>>(x_ptr, v_ptr, static_cast<int32_t>(cur_b),
                                      static_cast<int32_t>(C), p_sub_div,
                                      p_sub_shift, plane_stride, bn_mean,
                                      bn_invstd, bn_gamma, bn_beta);
  }
}

template <typename T, int BLOCK_SIZE>
__global__
__launch_bounds__(BLOCK_SIZE) void WinogradF4x3OutputTransform4x4BnReluBwdKernel(
    const T *__restrict__ m_ptr, const T *__restrict__ z_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ gamma_ptr, const float *__restrict__ beta_ptr,
    int32_t N, int32_t C, int64_t plane_stride, float inv_M,
    T *__restrict__ dz_ptr, float *__restrict__ dgamma_ptr,
    float *__restrict__ dbeta_ptr) {
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t b = static_cast<int32_t>(threadIdx.x);
  const float mean_c = save_mean[c];
  const float invstd_c = save_invstd[c];
  const float gamma_c = gamma_ptr ? gamma_ptr[c] : 1.0f;
  const float beta_c = beta_ptr ? beta_ptr[c] : 0.0f;

  float z_val[16];
  float dy_val[16];
  float sum_dy = 0.0f;
  float sum_dy_xhat = 0.0f;

  if (b < N) {
    const T *src_base = m_ptr + static_cast<int64_t>(c) * N + b;
    float t[4][6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const float m0 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride]);
      const float m1 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride]);
      const float m2 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride]);
      const float m3 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride]);
      const float m4 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride]);
      const float m5 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride]);
      const float s12 = m1 + m2;
      const float d12 = m1 - m2;
      const float s34 = m3 + m4;
      const float d34 = m3 - m4;
      t[0][j] = m0 + s12 + s34;
      t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
      t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
      t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
    }

    const T *z_bc = z_ptr + (static_cast<int64_t>(b) * C + c) * 16;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const uint4 raw0 = *reinterpret_cast<const uint4 *>(z_bc);
      const uint4 raw1 = *reinterpret_cast<const uint4 *>(z_bc + 8);
      const __nv_bfloat162 *p0 =
          reinterpret_cast<const __nv_bfloat162 *>(&raw0);
      const __nv_bfloat162 *p1 =
          reinterpret_cast<const __nv_bfloat162 *>(&raw1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f0 = __bfloat1622float2(p0[k]);
        const float2 f1 = __bfloat1622float2(p1[k]);
        z_val[k * 2 + 0] = f0.x;
        z_val[k * 2 + 1] = f0.y;
        z_val[8 + k * 2 + 0] = f1.x;
        z_val[8 + k * 2 + 1] = f1.y;
      }
    } else {
      using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const Vec4 zv = *reinterpret_cast<const Vec4 *>(z_bc + i * 4);
        z_val[i * 4 + 0] = common::cuda::Cast<float>(zv.val[0]);
        z_val[i * 4 + 1] = common::cuda::Cast<float>(zv.val[1]);
        z_val[i * 4 + 2] = common::cuda::Cast<float>(zv.val[2]);
        z_val[i * 4 + 3] = common::cuda::Cast<float>(zv.val[3]);
      }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float s12 = t[i][1] + t[i][2];
      const float d12 = t[i][1] - t[i][2];
      const float s34 = t[i][3] + t[i][4];
      const float d34 = t[i][3] - t[i][4];
      const float fy[4] = {
          t[i][0] + s12 + s34,
          fmaf(0.75f, d12, 1.5f * d34),
          fmaf(0.5625f, s12, 2.25f * s34),
          fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])),
      };
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = i * 4 + j;
        const float x_hat = (z_val[idx] - mean_c) * invstd_c;
        const float bn_out = fmaf(x_hat, gamma_c, beta_c);
        const float dy = (bn_out > 0.0f) ? fy[j] : 0.0f;
        dy_val[idx] = dy;
        sum_dy += dy;
        sum_dy_xhat = fmaf(dy, x_hat, sum_dy_xhat);
      }
    }
  }

  BnWinoBlockReduceSum2<BLOCK_SIZE>(sum_dy, sum_dy_xhat);
  __shared__ float s_sum_dy;
  __shared__ float s_sum_dy_xhat;
  if (threadIdx.x == 0) {
    s_sum_dy = sum_dy;
    s_sum_dy_xhat = sum_dy_xhat;
    if (dgamma_ptr != nullptr) {
      dgamma_ptr[c] = sum_dy_xhat;
    }
    if (dbeta_ptr != nullptr) {
      dbeta_ptr[c] = sum_dy;
    }
  }
  __syncthreads();

  if (b < N) {
    const float scale = gamma_c * invstd_c;
    const float mean_dy = s_sum_dy * inv_M;
    const float mean_dy_xhat = s_sum_dy_xhat * inv_M;
    const float k1 = scale;
    const float k2 = -scale * invstd_c * mean_dy_xhat;
    const float k3 = scale * (mean_c * invstd_c * mean_dy_xhat - mean_dy);
    T *dz_bc = dz_ptr + (static_cast<int64_t>(b) * C + c) * 16;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      __nv_bfloat162 out2[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float o0 =
            fmaf(k1, dy_val[k * 2 + 0], fmaf(k2, z_val[k * 2 + 0], k3));
        const float o1 =
            fmaf(k1, dy_val[k * 2 + 1], fmaf(k2, z_val[k * 2 + 1], k3));
        out2[k] = __float22bfloat162_rn(make_float2(o0, o1));
      }
      *reinterpret_cast<uint4 *>(dz_bc) =
          *reinterpret_cast<const uint4 *>(out2);
      *reinterpret_cast<uint4 *>(dz_bc + 8) =
          *reinterpret_cast<const uint4 *>(out2 + 4);
    } else {
      using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        Vec4 out{{
            common::cuda::Cast<T>(
                fmaf(k1, dy_val[i * 4 + 0], fmaf(k2, z_val[i * 4 + 0], k3))),
            common::cuda::Cast<T>(
                fmaf(k1, dy_val[i * 4 + 1], fmaf(k2, z_val[i * 4 + 1], k3))),
            common::cuda::Cast<T>(
                fmaf(k1, dy_val[i * 4 + 2], fmaf(k2, z_val[i * 4 + 2], k3))),
            common::cuda::Cast<T>(
                fmaf(k1, dy_val[i * 4 + 3], fmaf(k2, z_val[i * 4 + 3], k3))),
        }};
        *reinterpret_cast<Vec4 *>(dz_bc + i * 4) = out;
      }
    }
  }
}

// V19-7B: Single-pass zero-dx2 Winograd F(4x4,3x3) OutputTransform + BN/ReLU
// backward for 8x8 feature maps (ResNet-18 layer3.0/3.1). Each thread owns one
// 4x4 spatial tile (4 tiles per image, BLOCK_SIZE = 512 for N <= 128 or 1024
// for N <= 256), eliminating grad_bn_out write+read and BN backward launch.
template <typename T, int BLOCK_SIZE>
__global__
__launch_bounds__(BLOCK_SIZE) void WinogradF4x3OutputTransform8x8BnReluBwdKernel(
    const T *__restrict__ m_ptr, const T *__restrict__ z_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ gamma_ptr, const float *__restrict__ beta_ptr,
    int32_t N, int32_t C, int32_t chunk_p, int64_t plane_stride,
    int64_t chunk_stride, float inv_M, T *__restrict__ dz_ptr,
    float *__restrict__ dgamma_ptr, float *__restrict__ dbeta_ptr) {
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t p = static_cast<int32_t>(threadIdx.x);
  const int32_t P_total = N * 4;
  const float mean_c = save_mean[c];
  const float invstd_c = save_invstd[c];
  const float gamma_c = gamma_ptr ? gamma_ptr[c] : 1.0f;
  const float beta_c = beta_ptr ? beta_ptr[c] : 0.0f;

  float z_val[16];
  float dy_val[16];
  float sum_dy = 0.0f;
  float sum_dy_xhat = 0.0f;

  if (p < P_total) {
    const int32_t b = p >> 2;
    const int32_t tidx = p & 3;
    const int32_t ty = tidx >> 1;
    const int32_t tx = tidx & 1;
    const int32_t ch = (p >= chunk_p) ? 1 : 0;
    const int32_t p_loc = p - ch * chunk_p;
    const T *src_base = m_ptr + static_cast<int64_t>(ch) * chunk_stride +
                        static_cast<int64_t>(c) * chunk_p + p_loc;
    float t[4][6];
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const float m0 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride]);
      const float m1 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride]);
      const float m2 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride]);
      const float m3 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride]);
      const float m4 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride]);
      const float m5 = common::cuda::Cast<float>(
          src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride]);
      const float s12 = m1 + m2;
      const float d12 = m1 - m2;
      const float s34 = m3 + m4;
      const float d34 = m3 - m4;
      t[0][j] = m0 + s12 + s34;
      t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
      t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
      t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
    }

    const T *z_bc =
        z_ptr + (static_cast<int64_t>(b) * C + c) * 64 + (ty * 4) * 8 + tx * 4;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(z_bc + i * 8);
        const __nv_bfloat162 *p2 =
            reinterpret_cast<const __nv_bfloat162 *>(&raw);
        const float2 f0 = __bfloat1622float2(p2[0]);
        const float2 f1 = __bfloat1622float2(p2[1]);
        z_val[i * 4 + 0] = f0.x;
        z_val[i * 4 + 1] = f0.y;
        z_val[i * 4 + 2] = f1.x;
        z_val[i * 4 + 3] = f1.y;
      }
    } else {
      using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const Vec4 zv = *reinterpret_cast<const Vec4 *>(z_bc + i * 8);
        z_val[i * 4 + 0] = common::cuda::Cast<float>(zv.val[0]);
        z_val[i * 4 + 1] = common::cuda::Cast<float>(zv.val[1]);
        z_val[i * 4 + 2] = common::cuda::Cast<float>(zv.val[2]);
        z_val[i * 4 + 3] = common::cuda::Cast<float>(zv.val[3]);
      }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float s12 = t[i][1] + t[i][2];
      const float d12 = t[i][1] - t[i][2];
      const float s34 = t[i][3] + t[i][4];
      const float d34 = t[i][3] - t[i][4];
      const float fy[4] = {
          t[i][0] + s12 + s34,
          fmaf(0.75f, d12, 1.5f * d34),
          fmaf(0.5625f, s12, 2.25f * s34),
          fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5])),
      };
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = i * 4 + j;
        const float x_hat = (z_val[idx] - mean_c) * invstd_c;
        const float bn_out = fmaf(x_hat, gamma_c, beta_c);
        const float dy = (bn_out > 0.0f) ? fy[j] : 0.0f;
        dy_val[idx] = dy;
        sum_dy += dy;
        sum_dy_xhat = fmaf(dy, x_hat, sum_dy_xhat);
      }
    }
  }

  BnWinoBlockReduceSum2<BLOCK_SIZE>(sum_dy, sum_dy_xhat);
  __shared__ float s_sum_dy;
  __shared__ float s_sum_dy_xhat;
  if (threadIdx.x == 0) {
    s_sum_dy = sum_dy;
    s_sum_dy_xhat = sum_dy_xhat;
    if (dgamma_ptr != nullptr) {
      dgamma_ptr[c] = sum_dy_xhat;
    }
    if (dbeta_ptr != nullptr) {
      dbeta_ptr[c] = sum_dy;
    }
  }
  __syncthreads();

  if (p < P_total) {
    const int32_t b = p >> 2;
    const int32_t tidx = p & 3;
    const int32_t ty = tidx >> 1;
    const int32_t tx = tidx & 1;
    const float scale = gamma_c * invstd_c;
    const float mean_dy = s_sum_dy * inv_M;
    const float mean_dy_xhat = s_sum_dy_xhat * inv_M;
    const float k1 = scale;
    const float k2 = -scale * invstd_c * mean_dy_xhat;
    const float k3 = scale * (mean_c * invstd_c * mean_dy_xhat - mean_dy);
    T *dz_bc =
        dz_ptr + (static_cast<int64_t>(b) * C + c) * 64 + (ty * 4) * 8 + tx * 4;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 out2[2];
        out2[0] = __float22bfloat162_rn(make_float2(
            fmaf(k1, dy_val[i * 4 + 0], fmaf(k2, z_val[i * 4 + 0], k3)),
            fmaf(k1, dy_val[i * 4 + 1], fmaf(k2, z_val[i * 4 + 1], k3))));
        out2[1] = __float22bfloat162_rn(make_float2(
            fmaf(k1, dy_val[i * 4 + 2], fmaf(k2, z_val[i * 4 + 2], k3)),
            fmaf(k1, dy_val[i * 4 + 3], fmaf(k2, z_val[i * 4 + 3], k3))));
        *reinterpret_cast<uint2 *>(dz_bc + i * 8) =
            *reinterpret_cast<const uint2 *>(out2);
      }
    } else {
      using Vec4 = AlignedConvVec<T, 4>;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        Vec4 out{{
            common::cuda::Cast<T>(
                fmaf(k1, dy_val[i * 4 + 0], fmaf(k2, z_val[i * 4 + 0], k3))),
            common::cuda::Cast<T>(
                fmaf(k1, dy_val[i * 4 + 1], fmaf(k2, z_val[i * 4 + 1], k3))),
            common::cuda::Cast<T>(
                fmaf(k1, dy_val[i * 4 + 2], fmaf(k2, z_val[i * 4 + 2], k3))),
            common::cuda::Cast<T>(
                fmaf(k1, dy_val[i * 4 + 3], fmaf(k2, z_val[i * 4 + 3], k3))),
        }};
        *reinterpret_cast<Vec4 *>(dz_bc + i * 8) = out;
      }
    }
  }
}

// V23-3C: Pure-register zero-SMEM zero-dx2 Winograd 16x16 BF16 OutputTransform
// + BN/ReLU backward (ResNet-18 layer2.0/2.1, N <= 128, BLOCK_SIZE=512, 4
// tiles/thread, z_raw[4][4] + dy_raw[4][4], 128 regs/thread, 0 spills).
__global__
__launch_bounds__(512, 1) void WinogradF4x3OutputTransform16x16BnReluBwdRegBf16Kernel(
    const __nv_bfloat16 *__restrict__ m_ptr,
    const __nv_bfloat16 *__restrict__ z_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ gamma_ptr, const float *__restrict__ beta_ptr,
    int32_t N, int32_t C, int32_t chunk_p, int64_t plane_stride, float inv_M,
    __nv_bfloat16 *__restrict__ dz_ptr, float *__restrict__ dgamma_ptr,
    float *__restrict__ dbeta_ptr) {
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t P_total = N * 16;
  const float mean_c = save_mean[c];
  const float invstd_c = save_invstd[c];
  const float gamma_c = gamma_ptr ? gamma_ptr[c] : 1.0f;
  const float beta_c = beta_ptr ? beta_ptr[c] : 0.0f;

  uint2 z_raw[4][4];
  uint2 dy_raw[4][4];
  float sum_dy = 0.0f;
  float sum_dy_xhat = 0.0f;

#pragma unroll
  for (int t_it = 0; t_it < 4; ++t_it) {
    const int32_t p = tid + t_it * 512;
    if (p < P_total) {
      const int32_t b = p >> 4;
      const int32_t tidx = p & 15;
      const int32_t ty = tidx >> 2;
      const int32_t tx = tidx & 3;
      const __nv_bfloat16 *src_base =
          m_ptr + static_cast<int64_t>(c) * chunk_p + p;
      float t[4][6];
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const float m0 = __bfloat162float(
            src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride]);
        const float m1 = __bfloat162float(
            src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride]);
        const float m2 = __bfloat162float(
            src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride]);
        const float m3 = __bfloat162float(
            src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride]);
        const float m4 = __bfloat162float(
            src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride]);
        const float m5 = __bfloat162float(
            src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride]);
        const float s12 = m1 + m2;
        const float d12 = m1 - m2;
        const float s34 = m3 + m4;
        const float d34 = m3 - m4;
        t[0][j] = m0 + s12 + s34;
        t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
        t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
        t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
      }

      const __nv_bfloat16 *z_bc = z_ptr +
                                  (static_cast<int64_t>(b) * C + c) * 256 +
                                  (ty * 4) * 16 + tx * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint2 zr = *reinterpret_cast<const uint2 *>(z_bc + i * 16);
        z_raw[t_it][i] = zr;
        const __nv_bfloat162 *pz =
            reinterpret_cast<const __nv_bfloat162 *>(&zr);
        const float2 fz0 = __bfloat1622float2(pz[0]);
        const float2 fz1 = __bfloat1622float2(pz[1]);
        const float zv[4] = {fz0.x, fz0.y, fz1.x, fz1.y};

        const float s12 = t[i][1] + t[i][2];
        const float d12 = t[i][1] - t[i][2];
        const float s34 = t[i][3] + t[i][4];
        const float d34 = t[i][3] - t[i][4];
        const __nv_bfloat162 fy0 = __float22bfloat162_rn(
            make_float2(t[i][0] + s12 + s34, fmaf(0.75f, d12, 1.5f * d34)));
        const __nv_bfloat162 fy1 = __float22bfloat162_rn(
            make_float2(fmaf(0.5625f, s12, 2.25f * s34),
                        fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5]))));
        const float2 ffy0 = __bfloat1622float2(fy0);
        const float2 ffy1 = __bfloat1622float2(fy1);
        const float fy[4] = {ffy0.x, ffy0.y, ffy1.x, ffy1.y};
        float dy[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float x_hat = (zv[j] - mean_c) * invstd_c;
          const float bn_out = fmaf(x_hat, gamma_c, beta_c);
          dy[j] = (bn_out > 0.0f) ? fy[j] : 0.0f;
          sum_dy += dy[j];
          sum_dy_xhat = fmaf(dy[j], x_hat, sum_dy_xhat);
        }
        __nv_bfloat162 dy2[2];
        dy2[0] = __float22bfloat162_rn(make_float2(dy[0], dy[1]));
        dy2[1] = __float22bfloat162_rn(make_float2(dy[2], dy[3]));
        dy_raw[t_it][i] = *reinterpret_cast<const uint2 *>(dy2);
      }
    }
  }

  BnWinoBlockReduceSum2<512>(sum_dy, sum_dy_xhat);
  __shared__ float s_sum_dy;
  __shared__ float s_sum_dy_xhat;
  if (tid == 0) {
    s_sum_dy = sum_dy;
    s_sum_dy_xhat = sum_dy_xhat;
    if (dgamma_ptr != nullptr) {
      dgamma_ptr[c] = sum_dy_xhat;
    }
    if (dbeta_ptr != nullptr) {
      dbeta_ptr[c] = sum_dy;
    }
  }
  __syncthreads();

  const float scale = gamma_c * invstd_c;
  const float mean_dy = s_sum_dy * inv_M;
  const float mean_dy_xhat = s_sum_dy_xhat * inv_M;
  const float k1 = scale;
  const float k2 = -scale * invstd_c * mean_dy_xhat;
  const float k3 = scale * (mean_c * invstd_c * mean_dy_xhat - mean_dy);

#pragma unroll
  for (int t_it = 0; t_it < 4; ++t_it) {
    const int32_t p = tid + t_it * 512;
    if (p < P_total) {
      const int32_t b = p >> 4;
      const int32_t tidx = p & 15;
      const int32_t ty = tidx >> 2;
      const int32_t tx = tidx & 3;
      __nv_bfloat16 *dz_bc = dz_ptr + (static_cast<int64_t>(b) * C + c) * 256 +
                             (ty * 4) * 16 + tx * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint2 zr = z_raw[t_it][i];
        const uint2 dr = dy_raw[t_it][i];
        const __nv_bfloat162 *pz =
            reinterpret_cast<const __nv_bfloat162 *>(&zr);
        const __nv_bfloat162 *pd =
            reinterpret_cast<const __nv_bfloat162 *>(&dr);
        const float2 fz0 = __bfloat1622float2(pz[0]);
        const float2 fz1 = __bfloat1622float2(pz[1]);
        const float2 fd0 = __bfloat1622float2(pd[0]);
        const float2 fd1 = __bfloat1622float2(pd[1]);
        __nv_bfloat162 out2[2];
        out2[0] = __float22bfloat162_rn(
            make_float2(fmaf(k1, fd0.x, fmaf(k2, fz0.x, k3)),
                        fmaf(k1, fd0.y, fmaf(k2, fz0.y, k3))));
        out2[1] = __float22bfloat162_rn(
            make_float2(fmaf(k1, fd1.x, fmaf(k2, fz1.x, k3)),
                        fmaf(k1, fd1.y, fmaf(k2, fz1.y, k3))));
        *reinterpret_cast<uint2 *>(dz_bc + i * 16) =
            *reinterpret_cast<const uint2 *>(out2);
      }
    }
  }
}

// V25-W2-1: Pure-register zero-SMEM zero-dx2 Winograd 8x8 BF16 OutputTransform
// + BN/ReLU backward for 128 < N <= 256 (ResNet-18 layer3.0/3.1 bs=256,
// BLOCK_SIZE=512, 2 tiles/thread, z_raw[2][4] + dy_raw[2][4], 0 spills).
__global__
__launch_bounds__(512, 1) void WinogradF4x3OutputTransform8x8BnReluBwdRegBf16Kernel(
    const __nv_bfloat16 *__restrict__ m_ptr,
    const __nv_bfloat16 *__restrict__ z_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ gamma_ptr, const float *__restrict__ beta_ptr,
    int32_t N, int32_t C, int32_t chunk_p, int64_t plane_stride, float inv_M,
    __nv_bfloat16 *__restrict__ dz_ptr, float *__restrict__ dgamma_ptr,
    float *__restrict__ dbeta_ptr) {
  const int32_t c = static_cast<int32_t>(blockIdx.x);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t P_total = N * 4;
  const float mean_c = save_mean[c];
  const float invstd_c = save_invstd[c];
  const float gamma_c = gamma_ptr ? gamma_ptr[c] : 1.0f;
  const float beta_c = beta_ptr ? beta_ptr[c] : 0.0f;

  uint2 z_raw[2][4];
  uint2 dy_raw[2][4];
  float sum_dy = 0.0f;
  float sum_dy_xhat = 0.0f;

#pragma unroll
  for (int t_it = 0; t_it < 2; ++t_it) {
    const int32_t p = tid + t_it * 512;
    if (p < P_total) {
      const int32_t b = p >> 2;
      const int32_t tidx = p & 3;
      const int32_t ty = tidx >> 1;
      const int32_t tx = tidx & 1;
      const __nv_bfloat16 *src_base =
          m_ptr + static_cast<int64_t>(c) * chunk_p + p;
      float t[4][6];
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const float m0 = __bfloat162float(
            src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride]);
        const float m1 = __bfloat162float(
            src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride]);
        const float m2 = __bfloat162float(
            src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride]);
        const float m3 = __bfloat162float(
            src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride]);
        const float m4 = __bfloat162float(
            src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride]);
        const float m5 = __bfloat162float(
            src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride]);
        const float s12 = m1 + m2;
        const float d12 = m1 - m2;
        const float s34 = m3 + m4;
        const float d34 = m3 - m4;
        t[0][j] = m0 + s12 + s34;
        t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
        t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
        t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
      }

      const __nv_bfloat16 *z_bc = z_ptr +
                                  (static_cast<int64_t>(b) * C + c) * 64 +
                                  (ty * 4) * 8 + tx * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint2 zr = *reinterpret_cast<const uint2 *>(z_bc + i * 8);
        z_raw[t_it][i] = zr;
        const __nv_bfloat162 *pz =
            reinterpret_cast<const __nv_bfloat162 *>(&zr);
        const float2 fz0 = __bfloat1622float2(pz[0]);
        const float2 fz1 = __bfloat1622float2(pz[1]);
        const float zv[4] = {fz0.x, fz0.y, fz1.x, fz1.y};

        const float s12 = t[i][1] + t[i][2];
        const float d12 = t[i][1] - t[i][2];
        const float s34 = t[i][3] + t[i][4];
        const float d34 = t[i][3] - t[i][4];
        const __nv_bfloat162 fy0 = __float22bfloat162_rn(
            make_float2(t[i][0] + s12 + s34, fmaf(0.75f, d12, 1.5f * d34)));
        const __nv_bfloat162 fy1 = __float22bfloat162_rn(
            make_float2(fmaf(0.5625f, s12, 2.25f * s34),
                        fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5]))));
        const float2 ffy0 = __bfloat1622float2(fy0);
        const float2 ffy1 = __bfloat1622float2(fy1);
        const float fy[4] = {ffy0.x, ffy0.y, ffy1.x, ffy1.y};
        float dy[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float x_hat = (zv[j] - mean_c) * invstd_c;
          const float bn_out = fmaf(x_hat, gamma_c, beta_c);
          dy[j] = (bn_out > 0.0f) ? fy[j] : 0.0f;
          sum_dy += dy[j];
          sum_dy_xhat = fmaf(dy[j], x_hat, sum_dy_xhat);
        }
        __nv_bfloat162 dy2[2];
        dy2[0] = __float22bfloat162_rn(make_float2(dy[0], dy[1]));
        dy2[1] = __float22bfloat162_rn(make_float2(dy[2], dy[3]));
        dy_raw[t_it][i] = *reinterpret_cast<const uint2 *>(dy2);
      }
    }
  }

  BnWinoBlockReduceSum2<512>(sum_dy, sum_dy_xhat);
  __shared__ float s_sum_dy;
  __shared__ float s_sum_dy_xhat;
  if (tid == 0) {
    s_sum_dy = sum_dy;
    s_sum_dy_xhat = sum_dy_xhat;
    if (dgamma_ptr != nullptr) {
      dgamma_ptr[c] = sum_dy_xhat;
    }
    if (dbeta_ptr != nullptr) {
      dbeta_ptr[c] = sum_dy;
    }
  }
  __syncthreads();

  const float scale = gamma_c * invstd_c;
  const float mean_dy = s_sum_dy * inv_M;
  const float mean_dy_xhat = s_sum_dy_xhat * inv_M;
  const float k1 = scale;
  const float k2 = -scale * invstd_c * mean_dy_xhat;
  const float k3 = scale * (mean_c * invstd_c * mean_dy_xhat - mean_dy);

#pragma unroll
  for (int t_it = 0; t_it < 2; ++t_it) {
    const int32_t p = tid + t_it * 512;
    if (p < P_total) {
      const int32_t b = p >> 2;
      const int32_t tidx = p & 3;
      const int32_t ty = tidx >> 1;
      const int32_t tx = tidx & 1;
      __nv_bfloat16 *dz_bc = dz_ptr + (static_cast<int64_t>(b) * C + c) * 64 +
                             (ty * 4) * 8 + tx * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint2 zr = z_raw[t_it][i];
        const uint2 dr = dy_raw[t_it][i];
        const __nv_bfloat162 *pz =
            reinterpret_cast<const __nv_bfloat162 *>(&zr);
        const __nv_bfloat162 *pd =
            reinterpret_cast<const __nv_bfloat162 *>(&dr);
        const float2 fz0 = __bfloat1622float2(pz[0]);
        const float2 fz1 = __bfloat1622float2(pz[1]);
        const float2 fd0 = __bfloat1622float2(pd[0]);
        const float2 fd1 = __bfloat1622float2(pd[1]);
        __nv_bfloat162 out2[2];
        out2[0] = __float22bfloat162_rn(
            make_float2(fmaf(k1, fd0.x, fmaf(k2, fz0.x, k3)),
                        fmaf(k1, fd0.y, fmaf(k2, fz0.y, k3))));
        out2[1] = __float22bfloat162_rn(
            make_float2(fmaf(k1, fd1.x, fmaf(k2, fz1.x, k3)),
                        fmaf(k1, fd1.y, fmaf(k2, fz1.y, k3))));
        *reinterpret_cast<uint2 *>(dz_bc + i * 8) =
            *reinterpret_cast<const uint2 *>(out2);
      }
    }
  }
}

struct WinoBnBwdStatsParams {
  float2 *partials;
  int32_t *done_cnt;
  float *dgamma;
  float *dbeta;
  float *mean_dy;
  float *mean_dy_xhat;
  float inv_M;
  int32_t total_blocks_per_c;
  int32_t chunk_block_offset;
};

template <int SIDE>
__global__
__launch_bounds__(256) void WinogradF4x3OutputTransformFastBnReluBwdStatsBf16Kernel(
    const __nv_bfloat16 *__restrict__ m_ptr,
    const __nv_bfloat16 *__restrict__ z_chunk,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ gamma_ptr, const float *__restrict__ beta_ptr,
    int32_t B_c, int32_t C, int32_t chunk_p, int64_t plane_stride,
    __nv_bfloat16 *__restrict__ dz_chunk, WinoBnBwdStatsParams bp) {
  static_assert(SIDE == 32 || SIDE == 16, "Supported SIDE values are 32, 16");
  constexpr int kTileW = SIDE / 4;
  constexpr int kTilesPerImg = kTileW * kTileW;
  constexpr int kTileShift = (SIDE == 32) ? 6 : 4;
  constexpr int kTwShift = (SIDE == 32) ? 3 : 2;
  constexpr int kHW = SIDE * SIDE;

  __shared__ float s_red[16];
  __shared__ int32_t s_is_last;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp_id = tid >> 5;
  const int32_t P = B_c * kTilesPerImg;
  const int32_t p0 = static_cast<int32_t>(blockIdx.x) * 256 + tid;
  const int32_t p_stride = static_cast<int32_t>(gridDim.x) * 256;

  for (int32_t c = static_cast<int32_t>(blockIdx.y); c < C;
       c += static_cast<int32_t>(gridDim.y)) {
    const float mean_c = save_mean[c];
    const float invstd_c = save_invstd[c];
    const float gamma_c = gamma_ptr ? gamma_ptr[c] : 1.0f;
    const float beta_c = beta_ptr ? beta_ptr[c] : 0.0f;
    const float scale_c = gamma_c * invstd_c;
    const float shift_c = fmaf(-mean_c, scale_c, beta_c);
    const int64_t c_in_off = static_cast<int64_t>(c) * chunk_p;

    float t_sum_dy = 0.0f;
    float t_sum_dy_x = 0.0f;
    for (int32_t p = p0; p < P; p += p_stride) {
      const int32_t b = p >> kTileShift;
      const int32_t tile_idx = p & (kTilesPerImg - 1);
      const int32_t th = tile_idx >> kTwShift;
      const int32_t tw = tile_idx & (kTileW - 1);
      const __nv_bfloat16 *src_base = m_ptr + c_in_off + p;
      float t[4][6];
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const float m0 = __bfloat162float(
            src_base[static_cast<int64_t>(0 * 6 + j) * plane_stride]);
        const float m1 = __bfloat162float(
            src_base[static_cast<int64_t>(1 * 6 + j) * plane_stride]);
        const float m2 = __bfloat162float(
            src_base[static_cast<int64_t>(2 * 6 + j) * plane_stride]);
        const float m3 = __bfloat162float(
            src_base[static_cast<int64_t>(3 * 6 + j) * plane_stride]);
        const float m4 = __bfloat162float(
            src_base[static_cast<int64_t>(4 * 6 + j) * plane_stride]);
        const float m5 = __bfloat162float(
            src_base[static_cast<int64_t>(5 * 6 + j) * plane_stride]);
        const float s12 = m1 + m2;
        const float d12 = m1 - m2;
        const float s34 = m3 + m4;
        const float d34 = m3 - m4;
        t[0][j] = m0 + s12 + s34;
        t[1][j] = fmaf(0.75f, d12, 1.5f * d34);
        t[2][j] = fmaf(0.5625f, s12, 2.25f * s34);
        t[3][j] = fmaf(0.421875f, d12, fmaf(3.375f, d34, m5));
      }

      const int64_t bc_off = (static_cast<int64_t>(b) * C + c) * kHW;
      const __nv_bfloat16 *z_bc = z_chunk + bc_off + (th * 4) * SIDE + tw * 4;
      __nv_bfloat16 *dz_bc = dz_chunk + bc_off + (th * 4) * SIDE + tw * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint2 zr = *reinterpret_cast<const uint2 *>(z_bc + i * SIDE);
        const __nv_bfloat162 *pz =
            reinterpret_cast<const __nv_bfloat162 *>(&zr);
        const float2 fz0 = __bfloat1622float2(pz[0]);
        const float2 fz1 = __bfloat1622float2(pz[1]);

        const float s12 = t[i][1] + t[i][2];
        const float d12 = t[i][1] - t[i][2];
        const float s34 = t[i][3] + t[i][4];
        const float d34 = t[i][3] - t[i][4];
        const __nv_bfloat162 fy0_bf = __float22bfloat162_rn(
            make_float2(t[i][0] + s12 + s34, fmaf(0.75f, d12, 1.5f * d34)));
        const __nv_bfloat162 fy1_bf = __float22bfloat162_rn(
            make_float2(fmaf(0.5625f, s12, 2.25f * s34),
                        fmaf(0.421875f, d12, fmaf(3.375f, d34, t[i][5]))));
        const float2 fy0 = __bfloat1622float2(fy0_bf);
        const float2 fy1 = __bfloat1622float2(fy1_bf);

        const float d0 = (fmaf(fz0.x, scale_c, shift_c) > 0.0f) ? fy0.x : 0.0f;
        const float d1 = (fmaf(fz0.y, scale_c, shift_c) > 0.0f) ? fy0.y : 0.0f;
        const float d2 = (fmaf(fz1.x, scale_c, shift_c) > 0.0f) ? fy1.x : 0.0f;
        const float d3 = (fmaf(fz1.y, scale_c, shift_c) > 0.0f) ? fy1.y : 0.0f;

        t_sum_dy += (d0 + d1) + (d2 + d3);
        t_sum_dy_x = fmaf(d0, fz0.x - mean_c,
                          fmaf(d1, fz0.y - mean_c,
                               fmaf(d2, fz1.x - mean_c,
                                    fmaf(d3, fz1.y - mean_c, t_sum_dy_x))));

        __nv_bfloat162 out2[2];
        out2[0] = __float22bfloat162_rn(make_float2(d0, d1));
        out2[1] = __float22bfloat162_rn(make_float2(d2, d3));
        *reinterpret_cast<uint2 *>(dz_bc + i * SIDE) =
            *reinterpret_cast<const uint2 *>(out2);
      }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      t_sum_dy += __shfl_down_sync(0xffffffffU, t_sum_dy, off);
      t_sum_dy_x += __shfl_down_sync(0xffffffffU, t_sum_dy_x, off);
    }
    if (lane == 0) {
      s_red[warp_id] = t_sum_dy;
      s_red[8 + warp_id] = t_sum_dy_x;
    }
    __syncthreads();
    if (tid == 0) {
      float b_dy = 0.0f;
      float b_dy_x = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        b_dy += s_red[w];
        b_dy_x += s_red[8 + w];
      }
      if (bp.total_blocks_per_c == 1) {
        const float s_dy_xhat = b_dy_x * invstd_c;
        if (bp.dgamma != nullptr) {
          bp.dgamma[c] = s_dy_xhat;
        }
        if (bp.dbeta != nullptr) {
          bp.dbeta[c] = b_dy;
        }
        bp.mean_dy[c] = b_dy * bp.inv_M;
        bp.mean_dy_xhat[c] = s_dy_xhat * bp.inv_M;
        s_is_last = 0;
      } else {
        bp.partials[static_cast<int64_t>(c) * bp.total_blocks_per_c +
                    bp.chunk_block_offset + static_cast<int32_t>(blockIdx.x)] =
            make_float2(b_dy, b_dy_x);
        __threadfence();
        const int32_t prev = atomicAdd(bp.done_cnt + c, 1);
        s_is_last = (prev == bp.total_blocks_per_c - 1) ? 1 : 0;
        if (s_is_last) {
          atomicExch(bp.done_cnt + c, 0);
        }
      }
    }
    __syncthreads();
    if (s_is_last && tid < 32) {
      const float2 *p_row =
          bp.partials + static_cast<int64_t>(c) * bp.total_blocks_per_c;
      float s_dy = 0.0f;
      float s_dy_x = 0.0f;
      for (int32_t i = tid; i < bp.total_blocks_per_c; i += 32) {
        const float2 v = __ldcg(p_row + i);
        s_dy += v.x;
        s_dy_x += v.y;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s_dy += __shfl_down_sync(0xffffffffU, s_dy, off);
        s_dy_x += __shfl_down_sync(0xffffffffU, s_dy_x, off);
      }
      if (tid == 0) {
        const float s_dy_xhat = s_dy_x * invstd_c;
        if (bp.dgamma != nullptr) {
          bp.dgamma[c] = s_dy_xhat;
        }
        if (bp.dbeta != nullptr) {
          bp.dbeta[c] = s_dy;
        }
        bp.mean_dy[c] = s_dy * bp.inv_M;
        bp.mean_dy_xhat[c] = s_dy_xhat * bp.inv_M;
      }
    }
    if (c + static_cast<int32_t>(gridDim.y) < C) {
      __syncthreads();
    }
  }
}

template <int SIDE>
__global__ __launch_bounds__(128) void FusedBnReluBwdInPlacePlaneVecBf16Kernel(
    const __nv_bfloat16 *__restrict__ z_ptr, __nv_bfloat16 *__restrict__ dz_ptr,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ gamma_ptr, const float *__restrict__ mean_dy_ptr,
    const float *__restrict__ mean_dy_xhat_ptr, int32_t N, int32_t C) {
  static_assert(SIDE == 32 || SIDE == 16, "Supported SIDE values are 32, 16");
  const int32_t c = static_cast<int32_t>(blockIdx.y);
  if (c >= C) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  int32_t n = 0;
  int32_t vec_idx = 0;
  if constexpr (SIDE == 32) {
    n = static_cast<int32_t>(blockIdx.x);
    vec_idx = tid;  // 128 * 8 = 1024
  } else {
    n = static_cast<int32_t>(blockIdx.x) * 4 + (tid >> 5);
    vec_idx = tid & 31;  // 32 * 8 = 256
  }
  if (n >= N) {
    return;
  }
  const float mean_c = save_mean[c];
  const float invstd_c = save_invstd[c];
  const float gamma_c = gamma_ptr ? gamma_ptr[c] : 1.0f;
  const float scale = gamma_c * invstd_c;
  const float mean_dy = mean_dy_ptr[c];
  const float mean_dy_xhat = mean_dy_xhat_ptr[c];
  const float k1 = scale;
  const float k2 = -scale * invstd_c * mean_dy_xhat;
  const float k3 = scale * (mean_c * invstd_c * mean_dy_xhat - mean_dy);

  constexpr int kVecsPerPlane = (SIDE * SIDE) / 8;
  const int64_t off =
      (static_cast<int64_t>(n) * C + c) * kVecsPerPlane + vec_idx;
  const uint4 vz = reinterpret_cast<const uint4 *>(z_ptr)[off];
  const uint4 vd = reinterpret_cast<const uint4 *>(dz_ptr)[off];
  auto eval_word = [&](uint32_t wz, uint32_t wd) -> uint32_t {
    const float2 fz =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wz));
    const float2 fd =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wd));
    const __nv_bfloat162 o =
        __float22bfloat162_rn(make_float2(fmaf(k1, fd.x, fmaf(k2, fz.x, k3)),
                                          fmaf(k1, fd.y, fmaf(k2, fz.y, k3))));
    return *reinterpret_cast<const uint32_t *>(&o);
  };
  reinterpret_cast<uint4 *>(dz_ptr)[off] =
      make_uint4(eval_word(vz.x, vd.x), eval_word(vz.y, vd.y),
                 eval_word(vz.z, vd.z), eval_word(vz.w, vd.w));
}

template <typename T>
__global__ void RecomputeBnReluYKernel(const T *__restrict__ x_ptr,
                                       const float *__restrict__ mean_ptr,
                                       const float *__restrict__ invstd_ptr,
                                       const float *__restrict__ gamma_ptr,
                                       const float *__restrict__ beta_ptr,
                                       int64_t total, int32_t C, int32_t HW,
                                       T *__restrict__ y_ptr) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                      static_cast<int64_t>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int32_t c = static_cast<int32_t>((idx / HW) % C);
  const float x = common::cuda::Cast<float>(x_ptr[idx]);
  const float g = gamma_ptr ? gamma_ptr[c] : 1.0f;
  const float b = beta_ptr ? beta_ptr[c] : 0.0f;
  const float scale = g * invstd_ptr[c];
  const float shift = fmaf(-mean_ptr[c], scale, b);
  y_ptr[idx] = common::cuda::Cast<T>(ApplyBnReluAffineF32(x, scale, shift));
}
}  // namespace

namespace {
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedBNReLUConv3x3ForwardImpl(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &conv_weight,
    const std::shared_ptr<Tensor> &bn_weight,
    const std::shared_ptr<Tensor> &bn_bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked,
    const std::shared_ptr<Tensor> &pre_mean,
    const std::shared_ptr<Tensor> &pre_invstd, bool training, float momentum,
    float eps, const std::shared_ptr<Tensor> &post_running_mean,
    const std::shared_ptr<Tensor> &post_running_var,
    const std::shared_ptr<Tensor> &post_num_batches_tracked,
    float post_momentum, float post_eps, bool fuse_post_bn_stats) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = conv_weight->Dims();
  const int64_t N = in_dims[0];
  const int64_t C_in = in_dims[1];
  const int64_t H_in = in_dims[2];
  const int64_t W_in = in_dims[3];
  const int64_t C_out = w_dims[0];
  const int64_t kH = w_dims[2];
  const int64_t kW = w_dims[3];
  const auto dtype = input->Dtype();
  const int64_t elem_size = (dtype == DataType::kFLOAT32) ? 4 : 2;
  const int64_t tile_h = (H_in + 3) / 4;
  const int64_t tile_w = (W_in + 3) / 4;
  const int64_t tiles_per_img = tile_h * tile_w;
  const WinogradCachePlan plan = ComputeWinogradCachePlan(
      N, C_in, C_out, tiles_per_img, elem_size, dtype == DataType::kFLOAT32);

  const bool has_pre_stats =
      training && pre_mean != nullptr && pre_invstd != nullptr;
  const bool fast_eligible =
      (dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16) &&
      H_in == W_in && (H_in == 4 || H_in == 8 || H_in == 16 || H_in == 32) &&
      kH == 3 && kW == 3 && N > 0 && C_in <= 65535 && UseWinogradCacheV() &&
      UseWinogradSharedIn() && GetConv2dAlgoMode() != Conv2dAlgoMode::kNaive &&
      C_in >= GetWinogradCacheMinC() &&
      ShouldUseWinograd4x3(dtype == DataType::kFLOAT32, C_in, C_out, H_in, W_in,
                           H_in, W_in, 3, 3, 1, 1, 1, 1, 1, 1, 1) &&
      plan.total_v_bytes <= GetWinogradCacheMaxBytes() &&
      Is16ByteAligned(input->DataPtr());

  if (!fast_eligible) {
    auto device_type = input->GetDevice().type();
    std::shared_ptr<Tensor> bn_out;
    std::shared_ptr<Tensor> save_mean;
    std::shared_ptr<Tensor> save_invstd;
    if (has_pre_stats && Dispatcher::Instance().HasKernel(
                             {device_type, "BatchNorm2dForwardWithPreStats"})) {
      auto res =
          Dispatcher::Instance()
              .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>>>(
                  {device_type, "BatchNorm2dForwardWithPreStats"}, input,
                  bn_weight, bn_bias, running_mean, running_var,
                  num_batches_tracked, pre_mean, pre_invstd, training, momentum,
                  eps, static_cast<int32_t>(1));
      bn_out = std::move(std::get<0>(res));
      save_mean = std::move(std::get<1>(res));
      save_invstd = std::move(std::get<2>(res));
    } else {
      auto res =
          Dispatcher::Instance()
              .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                               std::shared_ptr<Tensor>>>(
                  {device_type, "BatchNorm2dForward"}, input, bn_weight,
                  bn_bias, running_mean, running_var, num_batches_tracked,
                  training, momentum, eps, static_cast<int32_t>(1));
      bn_out = std::move(std::get<0>(res));
      save_mean = std::move(std::get<1>(res));
      save_invstd = std::move(std::get<2>(res));
    }
    const std::shared_ptr<Tensor> no_bias = nullptr;
    auto conv_out =
        Conv2dForward(bn_out, conv_weight, no_bias, 1, 1, 1, 1, 1, 1, 1);
    return {conv_out, save_mean, save_invstd, nullptr, nullptr, nullptr};
  }

  auto device = input->GetDevice();
  auto weight_casted = conv_weight->Dtype() == dtype
                           ? conv_weight
                           : std::make_shared<Tensor>(conv_weight->To(dtype));
  std::shared_ptr<Tensor> bn_w_f32 = nullptr;
  if (bn_weight) {
    bn_w_f32 =
        bn_weight->Dtype() == DataType::kFLOAT32
            ? bn_weight
            : std::make_shared<Tensor>(bn_weight->To(DataType::kFLOAT32));
  }
  std::shared_ptr<Tensor> bn_b_f32 = nullptr;
  if (bn_bias) {
    bn_b_f32 = bn_bias->Dtype() == DataType::kFLOAT32
                   ? bn_bias
                   : std::make_shared<Tensor>(bn_bias->To(DataType::kFLOAT32));
  }

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_out, H_in, W_in}, dtype, device);
  auto save_mean = has_pre_stats
                       ? pre_mean
                       : std::make_shared<Tensor>(std::vector<int64_t>{C_in},
                                                  DataType::kFLOAT32, device);
  auto save_invstd = has_pre_stats
                         ? pre_invstd
                         : std::make_shared<Tensor>(std::vector<int64_t>{C_in},
                                                    DataType::kFLOAT32, device);
  auto cached_v = std::make_shared<Tensor>(
      std::vector<int64_t>{plan.num_chunks, plan.split_k * 36,
                           plan.v_plane_max},
      dtype, device);

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int64_t HW = H_in * W_in;
  const int64_t M = N * HW;
  const double inv_M = 1.0 / static_cast<double>(M);
  const double inv_M_unbiased =
      (M > 1) ? (1.0 / static_cast<double>(M - 1)) : 0.0;
  const bool use_batch_stats =
      training || running_mean == nullptr || running_var == nullptr;

  const bool do_post_stats =
      fuse_post_bn_stats && training && C_out <= 65535 && M > 0;
  std::shared_ptr<Tensor> post_save_mean = nullptr;
  std::shared_ptr<Tensor> post_save_invstd = nullptr;
  ConvBnStatsParams post_bp{};
  if (do_post_stats) {
    post_save_mean = std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                              DataType::kFLOAT32, device);
    post_save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                                DataType::kFLOAT32, device);
    int32_t total_blocks_per_c = 0;
    for (int64_t ch = 0; ch < plan.num_chunks; ++ch) {
      const int64_t b0 = ch * plan.chunk_n;
      const int64_t cur_b = std::min(plan.chunk_n, N - b0);
      total_blocks_per_c += ComputeWinoOutBlocksPerC(cur_b, C_out, H_in);
    }
    const size_t partials_bytes = static_cast<size_t>(C_out) *
                                  static_cast<size_t>(total_blocks_per_c) *
                                  sizeof(float2);
    auto scratch =
        GetConvBnStatsScratch(device, C_out, partials_bytes, cuda_stream);
    post_bp.partials = scratch.partials;
    post_bp.done_cnt = scratch.done_cnt;
    post_bp.save_mean = static_cast<float *>(post_save_mean->DataPtr());
    post_bp.save_invstd = static_cast<float *>(post_save_invstd->DataPtr());
    post_bp.running_mean =
        post_running_mean ? static_cast<float *>(post_running_mean->DataPtr())
                          : nullptr;
    post_bp.running_var =
        post_running_var ? static_cast<float *>(post_running_var->DataPtr())
                         : nullptr;
    post_bp.num_batches_tracked =
        post_num_batches_tracked
            ? static_cast<int64_t *>(post_num_batches_tracked->DataPtr())
            : nullptr;
    post_bp.inv_M = inv_M;
    post_bp.inv_M_unbiased = inv_M_unbiased;
    post_bp.momentum = post_momentum;
    post_bp.eps = post_eps;
    post_bp.total_blocks_per_c = total_blocks_per_c;
    post_bp.chunk_block_offset = 0;
  }

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        const T *x_ptr = static_cast<const T *>(input->DataPtr());
        const T *w_ptr = static_cast<const T *>(weight_casted->DataPtr());
        T *y_ptr = static_cast<T *>(output->DataPtr());
        T *v_ptr = static_cast<T *>(cached_v->DataPtr());
        float *mean_ptr = static_cast<float *>(save_mean->DataPtr());
        float *invstd_ptr = static_cast<float *>(save_invstd->DataPtr());
        const float *gamma_ptr =
            bn_w_f32 ? static_cast<const float *>(bn_w_f32->DataPtr())
                     : nullptr;
        const float *beta_ptr =
            bn_b_f32 ? static_cast<const float *>(bn_b_f32->DataPtr())
                     : nullptr;
        float *rm_ptr = (training && running_mean)
                            ? static_cast<float *>(running_mean->DataPtr())
                            : nullptr;
        float *rv_ptr = (training && running_var)
                            ? static_cast<float *>(running_var->DataPtr())
                            : nullptr;
        int64_t *nbt_ptr =
            (training && num_batches_tracked)
                ? static_cast<int64_t *>(num_batches_tracked->DataPtr())
                : nullptr;

        // 1. Stats-only pass (skipped completely when pre_mean/pre_invstd were
        //    already produced by the preceding Conv2d epilogue!).
        if (!has_pre_stats) {
          if (use_batch_stats) {
            constexpr int kVec = std::is_same_v<T, __nv_bfloat16> ? 8 : 4;
            const int64_t hw_v = HW / kVec;
            const FastDivMod hw_v_div(hw_v);
            const int32_t hw_v_shift = ExactLog2OrNeg1(hw_v);
            if (C_in >= 170) {
              BnStatsOnlySinglePassVecKernel<256, T, kVec>
                  <<<static_cast<unsigned int>(C_in), 256, 0, cuda_stream>>>(
                      x_ptr, static_cast<int32_t>(N),
                      static_cast<int32_t>(C_in), static_cast<int32_t>(HW),
                      hw_v_div, hw_v_shift, inv_M, inv_M_unbiased, mean_ptr,
                      invstd_ptr, rm_ptr, rv_ptr, nbt_ptr, momentum, eps);
            } else {
              const int64_t max_b =
                  std::max<int64_t>(1, CEIL_DIV(N * hw_v, 256));
              const int32_t blocks_per_c = static_cast<int32_t>(
                  std::min<int64_t>(max_b, std::max<int64_t>(1, 680 / C_in)));
              auto ws = GetBnWinoAtomicWorkspace(device, C_in, blocks_per_c,
                                                 cuda_stream);
              const dim3 grid(static_cast<unsigned int>(blocks_per_c),
                              static_cast<unsigned int>(C_in));
              BnStatsOnlySplitVecKernel<256, T, kVec>
                  <<<grid, 256, 0, cuda_stream>>>(
                      x_ptr, static_cast<int32_t>(N),
                      static_cast<int32_t>(C_in), static_cast<int32_t>(HW),
                      hw_v_div, hw_v_shift, blocks_per_c, inv_M, inv_M_unbiased,
                      ws.partials, ws.counter, mean_ptr, invstd_ptr, rm_ptr,
                      rv_ptr, nbt_ptr, momentum, eps);
            }
          } else {
            BnEvalStatsKernel<<<static_cast<unsigned int>(CEIL_DIV(C_in, 256)),
                                256, 0, cuda_stream>>>(
                static_cast<const float *>(running_mean->DataPtr()),
                static_cast<const float *>(running_var->DataPtr()), mean_ptr,
                invstd_ptr, static_cast<int32_t>(C_in), eps);
          }
        }

        // 2. Winograd FilterTransform + Fused BN(ReLU) InputTransform + GEMM +
        //    OutputTransform (optionally fused with downstream BN2 stats).
        const int64_t u_plane = PadWinogradPlaneStride(C_out * C_in);
        T *m_ptr = static_cast<T *>(GetConvWorkspace(
            device, 1,
            static_cast<size_t>(plan.split_k * 36 * plan.m_plane_max) *
                sizeof(T)));
        T *u_ptr = static_cast<T *>(GetConvWorkspace(
            device, 2,
            static_cast<size_t>(plan.split_k * 36 * u_plane) * sizeof(T)));

        LaunchWinogradF4x3FilterTransform<T, false>(
            w_ptr, u_ptr, C_out, C_in, u_plane, cuda_stream,
            static_cast<int32_t>(plan.split_k));

        const FastDivMod tw_div(tile_w);
        const FastDivMod tiles_div(tiles_per_img);
        const int64_t v_chunk_stride = plan.split_k * 36 * plan.v_plane_max;
        int32_t post_blk_off = 0;
        for (int64_t ch = 0; ch < plan.num_chunks; ++ch) {
          const int64_t b0 = ch * plan.chunk_n;
          const int64_t cur_b = std::min(plan.chunk_n, N - b0);
          const int64_t cur_split =
              (plan.split_k > 1 && (cur_b % plan.split_k) == 0) ? plan.split_k
                                                                : 1;
          const int64_t sub_b = cur_b / cur_split;
          const int64_t P_sub = sub_b * tiles_per_img;
          const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
          const int64_t m_plane = PadWinogradPlaneStride(C_out * P_sub);
          const FastDivMod p_sub_div(P_sub);
          T *v_ch = v_ptr + ch * v_chunk_stride;

          LaunchWinogradF4x3InputTransformBnRelu<T>(
              x_ptr + b0 * C_in * HW, v_ch, cur_b, C_in, H_in, W_in, p_sub_div,
              v_plane, mean_ptr, invstd_ptr, gamma_ptr, beta_ptr, cuda_stream);

          if (!LaunchWinogradBatchedFwdDxBf16<T>(
                  device, u_ptr, v_ch, m_ptr, C_out, P_sub, C_in,
                  36 * cur_split, u_plane, v_plane, m_plane, cuda_stream)) {
            Dispatcher::Instance().Call<void>(
                {device.type(), "Gemm"}, device,
                GemmParams{
                    .trans_a = GemmTranspose::kNoTranspose,
                    .trans_b = GemmTranspose::kNoTranspose,
                    .m = static_cast<int>(P_sub),
                    .n = static_cast<int>(C_out),
                    .k = static_cast<int>(C_in),
                    .A = v_ch,
                    .lda = static_cast<int>(P_sub),
                    .B = u_ptr,
                    .ldb = static_cast<int>(C_in),
                    .C = m_ptr,
                    .ldc = static_cast<int>(P_sub),
                    .alpha = 1.0f,
                    .beta = 0.0f,
                    .batch_count = static_cast<int>(36 * cur_split),
                    .stride_a = v_plane,
                    .stride_b = u_plane,
                    .stride_c = m_plane,
                    .input_dtype = dtype,
                    .output_dtype = dtype,
                });
          }

          if (do_post_stats) {
            ConvBnStatsParams ch_bp = post_bp;
            ch_bp.chunk_block_offset = post_blk_off;
            LaunchWinogradF4x3OutputTransformSplitBnStats<T>(
                m_ptr, static_cast<const T *>(nullptr), y_ptr + b0 * C_out * HW,
                cur_b, C_out, H_in, W_in, tiles_div, p_sub_div, m_plane, ch_bp,
                cuda_stream);
            post_blk_off += ComputeWinoOutBlocksPerC(cur_b, C_out, H_in);
          } else {
            LaunchWinogradF4x3OutputTransformSplit<T>(
                m_ptr, static_cast<const T *>(nullptr), y_ptr + b0 * C_out * HW,
                cur_b, C_out, H_in, W_in, tw_div, tiles_div, p_sub_div, m_plane,
                cuda_stream);
          }
        }
      },
      "CUDA FusedBNReLUConv3x3Forward");

  return {output,   save_mean,      save_invstd,
          cached_v, post_save_mean, post_save_invstd};
}
}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedBNReLUConv3x3Forward(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &conv_weight,
                          const std::shared_ptr<Tensor> &bn_weight,
                          const std::shared_ptr<Tensor> &bn_bias,
                          const std::shared_ptr<Tensor> &running_mean,
                          const std::shared_ptr<Tensor> &running_var,
                          const std::shared_ptr<Tensor> &num_batches_tracked,
                          bool training, float momentum, float eps) {
  auto [output, save_mean, save_invstd, cached_v, post_sm, post_si] =
      FusedBNReLUConv3x3ForwardImpl(
          input, conv_weight, bn_weight, bn_bias, running_mean, running_var,
          num_batches_tracked, nullptr, nullptr, training, momentum, eps,
          nullptr, nullptr, nullptr, 0.0f, 0.0f, false);
  (void)post_sm;
  (void)post_si;
  return {std::move(output), std::move(save_mean), std::move(save_invstd),
          std::move(cached_v)};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedBNReLUConv3x3ForwardWithPreStats(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &conv_weight,
    const std::shared_ptr<Tensor> &bn_weight,
    const std::shared_ptr<Tensor> &bn_bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked,
    const std::shared_ptr<Tensor> &pre_mean,
    const std::shared_ptr<Tensor> &pre_invstd, bool training, float momentum,
    float eps, const std::shared_ptr<Tensor> &post_running_mean,
    const std::shared_ptr<Tensor> &post_running_var,
    const std::shared_ptr<Tensor> &post_num_batches_tracked,
    float post_momentum, float post_eps, bool fuse_post_bn_stats) {
  return FusedBNReLUConv3x3ForwardImpl(
      input, conv_weight, bn_weight, bn_bias, running_mean, running_var,
      num_batches_tracked, pre_mean, pre_invstd, training, momentum, eps,
      post_running_mean, post_running_var, post_num_batches_tracked,
      post_momentum, post_eps, fuse_post_bn_stats);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
FusedBNReLUConv3x3Backward(const std::shared_ptr<Tensor> &input,
                           const std::shared_ptr<Tensor> &conv_weight,
                           const std::shared_ptr<Tensor> &bn_weight,
                           const std::shared_ptr<Tensor> &bn_bias,
                           const std::shared_ptr<Tensor> &save_mean,
                           const std::shared_ptr<Tensor> &save_invstd,
                           const std::shared_ptr<Tensor> &cached_v,
                           const std::shared_ptr<Tensor> &grad_output,
                           bool training, float eps, bool need_grad_input,
                           bool need_grad_conv_weight) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = conv_weight->Dims();
  const int64_t N = in_dims[0];
  const int64_t C_in = in_dims[1];
  const int64_t H_in = in_dims[2];
  const int64_t W_in = in_dims[3];
  const int64_t C_out = w_dims[0];
  const auto dtype = input->Dtype();
  auto device = input->GetDevice();

  // Single-pass zero-dx2 fused Backward for 4x4 (N <= 256): eliminates dx2
  // write/read and z1 re-read cleanly in 1 kernel. For 8x8/16x16/32x32,
  // Conv2dBackwardInputAndWeightCachedV + L2-hot BatchNorm2dBackward avoids
  // multi-chunk L2 thrashing while retaining 100% of V18-10 Forward fusion wins
  // and zero extra persistent workspace!
  const bool fast_bwd_4x4 =
      training && need_grad_input && need_grad_conv_weight &&
      cached_v != nullptr && cached_v->Dims().size() == 3 &&
      UseWinogradDualDy() &&
      (dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16) &&
      H_in == 4 && W_in == 4 && N <= 256 && Is16ByteAligned(input->DataPtr());

  const int64_t elem_size_bwd = (dtype == DataType::kFLOAT32) ? 4 : 2;
  const WinogradCachePlan plan8 =
      (H_in == 8 && W_in == 8)
          ? ComputeWinogradCachePlan(N, C_in, C_out, 4, elem_size_bwd,
                                     dtype == DataType::kFLOAT32)
          : WinogradCachePlan{};
  const bool fast_bwd_8x8 =
      training && need_grad_input && need_grad_conv_weight &&
      cached_v != nullptr && cached_v->Dims().size() == 3 &&
      UseWinogradDualDy() && UseFusedBnWinoBwd8x8() &&
      (dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16) &&
      H_in == 8 && W_in == 8 && Is16ByteAligned(input->DataPtr()) &&
      plan8.num_chunks == 1 &&
      (N <= 128 || (GetV25Wino8x8_256Mode() > 0 &&
                    dtype == DataType::kBFLOAT16 && N <= 256));

  const WinogradCachePlan plan16 =
      (H_in == 16 && W_in == 16)
          ? ComputeWinogradCachePlan(N, C_in, C_out, 16, elem_size_bwd,
                                     dtype == DataType::kFLOAT32)
          : WinogradCachePlan{};
  const bool fast_bwd_16x16 =
      training && need_grad_input && need_grad_conv_weight &&
      cached_v != nullptr && cached_v->Dims().size() == 3 &&
      UseWinogradDualDy() && UseFusedBnWinoBwd16x16() &&
      dtype == DataType::kBFLOAT16 && H_in == 16 && W_in == 16 && N <= 128 &&
      Is16ByteAligned(input->DataPtr()) && plan16.num_chunks == 1;

  const int v25_chunk_mode = GetV25WinoChunkBnBwdMode();
  const WinogradCachePlan plan32 =
      (H_in == 32 && W_in == 32)
          ? ComputeWinogradCachePlan(N, C_in, C_out, 64, elem_size_bwd,
                                     dtype == DataType::kFLOAT32)
          : WinogradCachePlan{};
  const int64_t z_bytes_bwd = N * C_in * H_in * W_in * elem_size_bwd;
  const bool fast_bwd_chunked_bf16 =
      training && need_grad_input && need_grad_conv_weight &&
      cached_v != nullptr && cached_v->Dims().size() == 3 &&
      UseWinogradDualDy() && dtype == DataType::kBFLOAT16 &&
      Is16ByteAligned(input->DataPtr()) && C_in <= 65535 &&
      (((v25_chunk_mode == 1 || v25_chunk_mode == 2 ||
         (v25_chunk_mode == 3 && z_bytes_bwd <= (16LL << 20))) &&
        H_in == 32 && W_in == 32 && (N % plan32.split_k) == 0) ||
       ((v25_chunk_mode == 2 ||
         (v25_chunk_mode == 3 && z_bytes_bwd <= (16LL << 20))) &&
        H_in == 16 && W_in == 16 && !fast_bwd_16x16 &&
        (N % plan16.split_k) == 0));

  if (fast_bwd_chunked_bf16) {
    auto weight_casted = conv_weight->Dtype() == dtype
                             ? conv_weight
                             : std::make_shared<Tensor>(conv_weight->To(dtype));
    auto grad_out_casted =
        grad_output->Dtype() == dtype
            ? grad_output
            : std::make_shared<Tensor>(grad_output->To(dtype));
    std::shared_ptr<Tensor> bn_w_f32 = nullptr;
    if (bn_weight) {
      bn_w_f32 =
          bn_weight->Dtype() == DataType::kFLOAT32
              ? bn_weight
              : std::make_shared<Tensor>(bn_weight->To(DataType::kFLOAT32));
    }
    std::shared_ptr<Tensor> bn_b_f32 = nullptr;
    if (bn_bias) {
      bn_b_f32 =
          bn_bias->Dtype() == DataType::kFLOAT32
              ? bn_bias
              : std::make_shared<Tensor>(bn_bias->To(DataType::kFLOAT32));
    }
    auto grad_input = std::make_shared<Tensor>(in_dims, dtype, device);
    auto grad_conv_weight =
        std::make_shared<Tensor>(w_dims, DataType::kFLOAT32, device);
    std::shared_ptr<Tensor> grad_bn_w_f32 =
        bn_weight ? std::make_shared<Tensor>(std::vector<int64_t>{C_in},
                                             DataType::kFLOAT32, device)
                  : nullptr;
    std::shared_ptr<Tensor> grad_bn_b_f32 =
        bn_bias ? std::make_shared<Tensor>(std::vector<int64_t>{C_in},
                                           DataType::kFLOAT32, device)
                : nullptr;

    const bool is_32 = (H_in == 32);
    const int64_t tiles_per_img = is_32 ? 64 : 16;
    const int64_t tile_w = is_32 ? 8 : 4;
    const int64_t HW = is_32 ? 1024 : 256;
    const WinogradCachePlan plan = is_32 ? plan32 : plan16;
    const auto &v_dims = cached_v->Dims();
    CHECK_EQ(v_dims[0], plan.num_chunks);
    CHECK_EQ(v_dims[1], plan.split_k * 36);
    CHECK_EQ(v_dims[2], plan.v_plane_max);

    const auto &cuda_stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();

    const int64_t chunk_P_max = plan.chunk_n * tiles_per_img;
    const int64_t v_dy_plane_max = PadWinogradPlaneStride(C_out * chunk_P_max);
    const int64_t m_dx_plane_max = PadWinogradPlaneStride(C_in * chunk_P_max);
    const int64_t u_flip_plane = PadWinogradPlaneStride(C_in * C_out);
    const int64_t m_dw_plane = PadWinogradPlaneStride(C_out * C_in);

    auto *v_dy_ptr = static_cast<__nv_bfloat16 *>(GetConvWorkspace(
        device, 0,
        static_cast<size_t>(36 * v_dy_plane_max) * sizeof(__nv_bfloat16)));
    const size_t slot1_bytes = std::max(
        static_cast<size_t>(plan.split_k * 36 * plan.m_plane_max) *
            sizeof(__nv_bfloat16),
        static_cast<size_t>(36 * m_dx_plane_max) * sizeof(__nv_bfloat16));
    auto *slot1_ptr =
        static_cast<__nv_bfloat16 *>(GetConvWorkspace(device, 1, slot1_bytes));
    const size_t u_flip_bytes =
        ((static_cast<size_t>(36 * u_flip_plane) * sizeof(__nv_bfloat16) +
          255) /
         256) *
        256;
    const size_t m_dw_bytes =
        static_cast<size_t>(plan.split_k * 36 * m_dw_plane) * sizeof(float);
    uint8_t *slot2_raw = static_cast<uint8_t *>(
        GetConvWorkspace(device, 2, u_flip_bytes + m_dw_bytes));
    auto *u_flip_ptr = reinterpret_cast<__nv_bfloat16 *>(slot2_raw);
    auto *m_dw_ptr = reinterpret_cast<float *>(slot2_raw + u_flip_bytes);

    int32_t total_blocks_per_c = 0;
    for (int64_t ch = 0; ch < plan.num_chunks; ++ch) {
      const int64_t b0 = ch * plan.chunk_n;
      const int64_t cur_b = std::min(plan.chunk_n, N - b0);
      total_blocks_per_c += ComputeWinoOutBlocksPerC(cur_b, C_in, H_in);
    }
    const size_t partials_bytes =
        ((static_cast<size_t>(C_in) * static_cast<size_t>(total_blocks_per_c) *
              sizeof(float2) +
          255) /
         256) *
        256;
    const size_t stats_vec_bytes =
        ((static_cast<size_t>(C_in) * sizeof(float) + 255) / 256) * 256;
    auto scratch = GetConvBnStatsScratch(
        device, C_in, partials_bytes + 2 * stats_vec_bytes, cuda_stream);
    auto *scratch_bytes = static_cast<uint8_t *>(scratch.partials);
    float *mean_dy_buf =
        reinterpret_cast<float *>(scratch_bytes + partials_bytes);
    float *mean_dy_xhat_buf = reinterpret_cast<float *>(
        scratch_bytes + partials_bytes + stats_vec_bytes);

    WinoBnBwdStatsParams bp{};
    bp.partials = static_cast<float2 *>(scratch.partials);
    bp.done_cnt = scratch.done_cnt;
    bp.dgamma = grad_bn_w_f32 ? static_cast<float *>(grad_bn_w_f32->DataPtr())
                              : nullptr;
    bp.dbeta = grad_bn_b_f32 ? static_cast<float *>(grad_bn_b_f32->DataPtr())
                             : nullptr;
    bp.mean_dy = mean_dy_buf;
    bp.mean_dy_xhat = mean_dy_xhat_buf;
    bp.inv_M = 1.0f / static_cast<float>(N * HW);
    bp.total_blocks_per_c = total_blocks_per_c;
    bp.chunk_block_offset = 0;

    const auto *z_ptr = static_cast<const __nv_bfloat16 *>(input->DataPtr());
    const auto *w_ptr =
        static_cast<const __nv_bfloat16 *>(weight_casted->DataPtr());
    const auto *v_ptr = static_cast<const __nv_bfloat16 *>(cached_v->DataPtr());
    const auto *dy_ptr =
        static_cast<const __nv_bfloat16 *>(grad_out_casted->DataPtr());
    auto *dz_ptr = static_cast<__nv_bfloat16 *>(grad_input->DataPtr());
    auto *dw_ptr = static_cast<float *>(grad_conv_weight->DataPtr());
    const float *mean_ptr = static_cast<const float *>(save_mean->DataPtr());
    const float *invstd_ptr =
        static_cast<const float *>(save_invstd->DataPtr());
    const float *gamma_ptr =
        bn_w_f32 ? static_cast<const float *>(bn_w_f32->DataPtr()) : nullptr;
    const float *beta_ptr =
        bn_b_f32 ? static_cast<const float *>(bn_b_f32->DataPtr()) : nullptr;

    LaunchWinogradF4x3FilterTransform<__nv_bfloat16, true>(
        w_ptr, u_flip_ptr, C_out, C_in, u_flip_plane, cuda_stream);

    const FastDivMod tw_div(tile_w);
    const FastDivMod tiles_div(tiles_per_img);
    const int64_t v_chunk_stride = plan.split_k * 36 * plan.v_plane_max;
    int32_t blk_off = 0;
    for (int64_t ch = 0; ch < plan.num_chunks; ++ch) {
      const int64_t b0 = ch * plan.chunk_n;
      const int64_t cur_b = std::min(plan.chunk_n, N - b0);
      const int64_t cur_split =
          (plan.split_k > 1 && (cur_b % plan.split_k) == 0) ? plan.split_k : 1;
      const int64_t P = cur_b * tiles_per_img;
      const int64_t P_sub = (cur_b / cur_split) * tiles_per_img;
      const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
      const int64_t d_plane = PadWinogradPlaneStride(C_out * P_sub);
      const int64_t v_dy_plane = PadWinogradPlaneStride(C_out * P);
      const int64_t m_dx_plane = PadWinogradPlaneStride(C_in * P);
      const FastDivMod p_sub_div(P_sub);
      const __nv_bfloat16 *v_ch = v_ptr + ch * v_chunk_stride;

      LaunchWinogradF4x3DualGradOutputTransform<__nv_bfloat16>(
          dy_ptr + b0 * C_out * HW, v_dy_ptr, slot1_ptr, cur_b, C_out, H_in,
          W_in, tw_div, tiles_div, p_sub_div, v_dy_plane, d_plane, cuda_stream);

      if (!LaunchWinogradBatchedDwBf16<__nv_bfloat16>(
              device, slot1_ptr, v_ch, m_dw_ptr, C_out, C_in, P_sub,
              36 * cur_split, d_plane, v_plane, m_dw_plane, ch != 0,
              cuda_stream)) {
        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(C_in),
                .n = static_cast<int>(C_out),
                .k = static_cast<int>(P_sub),
                .A = v_ch,
                .lda = static_cast<int>(P_sub),
                .B = slot1_ptr,
                .ldb = static_cast<int>(P_sub),
                .C = m_dw_ptr,
                .ldc = static_cast<int>(C_in),
                .alpha = 1.0f,
                .beta = (ch == 0) ? 0.0f : 1.0f,
                .batch_count = static_cast<int>(36 * cur_split),
                .stride_a = v_plane,
                .stride_b = d_plane,
                .stride_c = m_dw_plane,
                .input_dtype = dtype,
                .output_dtype = DataType::kFLOAT32,
            });
      }

      if (!LaunchWinogradBatchedFwdDxBf16<__nv_bfloat16>(
              device, u_flip_ptr, v_dy_ptr, slot1_ptr, C_in, P, C_out, 36,
              u_flip_plane, v_dy_plane, m_dx_plane, cuda_stream)) {
        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(P),
                .n = static_cast<int>(C_in),
                .k = static_cast<int>(C_out),
                .A = v_dy_ptr,
                .lda = static_cast<int>(P),
                .B = u_flip_ptr,
                .ldb = static_cast<int>(C_out),
                .C = slot1_ptr,
                .ldc = static_cast<int>(P),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = 36,
                .stride_a = v_dy_plane,
                .stride_b = u_flip_plane,
                .stride_c = m_dx_plane,
                .input_dtype = dtype,
                .output_dtype = dtype,
            });
      }

      WinoBnBwdStatsParams ch_bp = bp;
      ch_bp.chunk_block_offset = blk_off;
      if (is_32) {
        WinogradF4x3OutputTransformFastBnReluBwdStatsBf16Kernel<32>
            <<<Make2DGrid(P, C_in, 256), 256, 0, cuda_stream>>>(
                slot1_ptr, z_ptr + b0 * C_in * HW, mean_ptr, invstd_ptr,
                gamma_ptr, beta_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C_in), static_cast<int32_t>(P), m_dx_plane,
                dz_ptr + b0 * C_in * HW, ch_bp);
      } else {
        WinogradF4x3OutputTransformFastBnReluBwdStatsBf16Kernel<16>
            <<<Make2DGrid(P, C_in, 256), 256, 0, cuda_stream>>>(
                slot1_ptr, z_ptr + b0 * C_in * HW, mean_ptr, invstd_ptr,
                gamma_ptr, beta_ptr, static_cast<int32_t>(cur_b),
                static_cast<int32_t>(C_in), static_cast<int32_t>(P), m_dx_plane,
                dz_ptr + b0 * C_in * HW, ch_bp);
      }
      blk_off += ComputeWinoOutBlocksPerC(cur_b, C_in, H_in);
    }

    LaunchWinogradF4x3GradWeightTransform<float>(
        m_dw_ptr, dw_ptr, C_out, C_in, m_dw_plane, plan.split_k, cuda_stream);

    if (is_32) {
      const dim3 plane_grid(static_cast<unsigned int>(N),
                            static_cast<unsigned int>(C_in));
      FusedBnReluBwdInPlacePlaneVecBf16Kernel<32>
          <<<plane_grid, 128, 0, cuda_stream>>>(
              z_ptr, dz_ptr, mean_ptr, invstd_ptr, gamma_ptr, mean_dy_buf,
              mean_dy_xhat_buf, static_cast<int32_t>(N),
              static_cast<int32_t>(C_in));
    } else {
      const dim3 plane_grid(static_cast<unsigned int>(CEIL_DIV(N, 4)),
                            static_cast<unsigned int>(C_in));
      FusedBnReluBwdInPlacePlaneVecBf16Kernel<16>
          <<<plane_grid, 128, 0, cuda_stream>>>(
              z_ptr, dz_ptr, mean_ptr, invstd_ptr, gamma_ptr, mean_dy_buf,
              mean_dy_xhat_buf, static_cast<int32_t>(N),
              static_cast<int32_t>(C_in));
    }

    std::shared_ptr<Tensor> grad_bn_weight = grad_bn_w_f32;
    if (bn_weight && bn_weight->Dtype() != DataType::kFLOAT32) {
      grad_bn_weight =
          std::make_shared<Tensor>(grad_bn_w_f32->To(bn_weight->Dtype()));
    }
    std::shared_ptr<Tensor> grad_bn_bias = grad_bn_b_f32;
    if (bn_bias && bn_bias->Dtype() != DataType::kFLOAT32) {
      grad_bn_bias =
          std::make_shared<Tensor>(grad_bn_b_f32->To(bn_bias->Dtype()));
    }
    return {grad_input, grad_conv_weight, grad_bn_weight, grad_bn_bias};
  }

  if (!fast_bwd_4x4 && !fast_bwd_8x8 && !fast_bwd_16x16) {
    auto device_type = device.type();
    std::shared_ptr<Tensor> grad_bn_out = nullptr;
    std::shared_ptr<Tensor> grad_conv_weight = nullptr;
    if (need_grad_input && need_grad_conv_weight && cached_v != nullptr) {
      auto [gi, gw] = Conv2dBackwardInputAndWeightCachedV(
          conv_weight, cached_v, grad_output, nullptr, in_dims, w_dims, 1, 1, 1,
          1, 1, 1, 1);
      grad_bn_out = std::move(gi);
      grad_conv_weight = std::move(gw);
    } else {
      if (need_grad_conv_weight) {
        if (cached_v != nullptr) {
          grad_conv_weight = Conv2dBackwardWeightCachedV(
              cached_v, grad_output, in_dims, w_dims, 1, 1, 1, 1, 1, 1, 1);
        } else {
          auto bn_out = std::make_shared<Tensor>(in_dims, dtype, device);
          std::shared_ptr<Tensor> bn_w_f32 =
              (bn_weight && bn_weight->Dtype() != DataType::kFLOAT32)
                  ? std::make_shared<Tensor>(bn_weight->To(DataType::kFLOAT32))
                  : bn_weight;
          std::shared_ptr<Tensor> bn_b_f32 =
              (bn_bias && bn_bias->Dtype() != DataType::kFLOAT32)
                  ? std::make_shared<Tensor>(bn_bias->To(DataType::kFLOAT32))
                  : bn_bias;
          const auto &cuda_stream =
              dynamic_cast<infini_train::core::cuda::CudaStream *>(
                  infini_train::core::GetDeviceGuardImpl(device.type())
                      ->GetStream(device))
                  ->cuda_stream();
          const int64_t total = static_cast<int64_t>(bn_out->NumElements());
          core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
              dtype,
              [=]<typename T>() {
                RecomputeBnReluYKernel<T>
                    <<<static_cast<unsigned int>(CEIL_DIV(total, 256)), 256, 0,
                       cuda_stream>>>(
                        static_cast<const T *>(input->DataPtr()),
                        static_cast<const float *>(save_mean->DataPtr()),
                        static_cast<const float *>(save_invstd->DataPtr()),
                        bn_w_f32
                            ? static_cast<const float *>(bn_w_f32->DataPtr())
                            : nullptr,
                        bn_b_f32
                            ? static_cast<const float *>(bn_b_f32->DataPtr())
                            : nullptr,
                        total, static_cast<int32_t>(C_in),
                        static_cast<int32_t>(H_in * W_in),
                        static_cast<T *>(bn_out->DataPtr()));
              },
              "CUDA RecomputeBnReluY");
          grad_conv_weight = Conv2dBackwardWeight(bn_out, grad_output, w_dims,
                                                  1, 1, 1, 1, 1, 1, 1);
        }
      }
      grad_bn_out = Conv2dBackwardInput(conv_weight, grad_output, in_dims, 1, 1,
                                        1, 1, 1, 1, 1);
    }
    auto [grad_input, grad_bn_weight, grad_bn_bias] =
        Dispatcher::Instance()
            .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                             std::shared_ptr<Tensor>>>(
                {device_type, "BatchNorm2dBackward"}, input, bn_weight, bn_bias,
                save_mean, save_invstd, grad_bn_out, training, eps,
                static_cast<int32_t>(1));
    return {need_grad_input ? grad_input : nullptr, grad_conv_weight,
            grad_bn_weight, grad_bn_bias};
  }

  auto weight_casted = conv_weight->Dtype() == dtype
                           ? conv_weight
                           : std::make_shared<Tensor>(conv_weight->To(dtype));
  auto grad_out_casted = grad_output->Dtype() == dtype
                             ? grad_output
                             : std::make_shared<Tensor>(grad_output->To(dtype));
  std::shared_ptr<Tensor> bn_w_f32 = nullptr;
  if (bn_weight) {
    bn_w_f32 =
        bn_weight->Dtype() == DataType::kFLOAT32
            ? bn_weight
            : std::make_shared<Tensor>(bn_weight->To(DataType::kFLOAT32));
  }
  std::shared_ptr<Tensor> bn_b_f32 = nullptr;
  if (bn_bias) {
    bn_b_f32 = bn_bias->Dtype() == DataType::kFLOAT32
                   ? bn_bias
                   : std::make_shared<Tensor>(bn_bias->To(DataType::kFLOAT32));
  }

  const auto weight_out_dtype =
      (dtype == DataType::kBFLOAT16) ? DataType::kFLOAT32 : dtype;
  auto grad_input = std::make_shared<Tensor>(in_dims, dtype, device);
  auto grad_conv_weight =
      std::make_shared<Tensor>(w_dims, weight_out_dtype, device);
  std::shared_ptr<Tensor> grad_bn_w_f32 =
      bn_weight ? std::make_shared<Tensor>(std::vector<int64_t>{C_in},
                                           DataType::kFLOAT32, device)
                : nullptr;
  std::shared_ptr<Tensor> grad_bn_b_f32 =
      bn_bias ? std::make_shared<Tensor>(std::vector<int64_t>{C_in},
                                         DataType::kFLOAT32, device)
              : nullptr;

  const int64_t tiles_per_img = fast_bwd_16x16 ? 16 : (fast_bwd_8x8 ? 4 : 1);
  const int64_t HW = fast_bwd_16x16 ? 256 : (fast_bwd_8x8 ? 64 : 16);
  const int64_t elem_size = (dtype == DataType::kFLOAT32) ? 4 : 2;
  const WinogradCachePlan plan =
      fast_bwd_16x16
          ? plan16
          : (fast_bwd_8x8
                 ? plan8
                 : ComputeWinogradCachePlan(N, C_in, C_out, 1, elem_size,
                                            dtype == DataType::kFLOAT32));
  const auto &v_dims = cached_v->Dims();
  CHECK_EQ(v_dims[0], plan.num_chunks);
  CHECK_EQ(v_dims[1], plan.split_k * 36);
  CHECK_EQ(v_dims[2], plan.v_plane_max);

  const int64_t chunk_b = plan.chunk_n;
  const int64_t chunk_P = chunk_b * tiles_per_img;
  const int64_t v_dy_plane = PadWinogradPlaneStride(C_out * chunk_P);
  const int64_t m_dx_plane = PadWinogradPlaneStride(C_in * chunk_P);
  const int64_t u_flip_plane = PadWinogradPlaneStride(C_in * C_out);
  const int64_t m_dw_plane = PadWinogradPlaneStride(C_out * C_in);
  const float inv_M = 1.0f / static_cast<float>(N * HW);

  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>,
      DataTypeList<DataType::kFLOAT32>>(
      {dtype, weight_out_dtype},
      [=]<typename TIn, typename TOut>() {
        const TIn *z_ptr = static_cast<const TIn *>(input->DataPtr());
        const TIn *w_ptr = static_cast<const TIn *>(weight_casted->DataPtr());
        const TIn *v_ptr = static_cast<const TIn *>(cached_v->DataPtr());
        const TIn *dy_ptr =
            static_cast<const TIn *>(grad_out_casted->DataPtr());
        TIn *dz_ptr = static_cast<TIn *>(grad_input->DataPtr());
        TOut *dw_ptr = static_cast<TOut *>(grad_conv_weight->DataPtr());
        const float *mean_ptr =
            static_cast<const float *>(save_mean->DataPtr());
        const float *invstd_ptr =
            static_cast<const float *>(save_invstd->DataPtr());
        const float *gamma_ptr =
            bn_w_f32 ? static_cast<const float *>(bn_w_f32->DataPtr())
                     : nullptr;
        const float *beta_ptr =
            bn_b_f32 ? static_cast<const float *>(bn_b_f32->DataPtr())
                     : nullptr;
        float *dgamma_ptr = grad_bn_w_f32
                                ? static_cast<float *>(grad_bn_w_f32->DataPtr())
                                : nullptr;
        float *dbeta_ptr = grad_bn_b_f32
                               ? static_cast<float *>(grad_bn_b_f32->DataPtr())
                               : nullptr;

        CHECK_EQ(plan.num_chunks, 1);
        const int64_t cur_split =
            (plan.split_k > 1 && (chunk_b % plan.split_k) == 0) ? plan.split_k
                                                                : 1;
        const int64_t P_sub = chunk_P / cur_split;
        const int64_t v_plane = PadWinogradPlaneStride(C_in * P_sub);
        const int64_t d_plane = PadWinogradPlaneStride(C_out * P_sub);
        const FastDivMod tw_div(fast_bwd_16x16 ? 4 : (fast_bwd_8x8 ? 2 : 1));
        const FastDivMod tiles_div(tiles_per_img);
        const FastDivMod p_sub_div(P_sub);
        const int64_t m_dx_chunk_stride = 36 * m_dx_plane;

        TIn *v_dy_ptr = static_cast<TIn *>(GetConvWorkspace(
            device, 0, static_cast<size_t>(36 * v_dy_plane) * sizeof(TIn)));
        const size_t slot1_bytes = std::max(
            static_cast<size_t>(cur_split * 36 * d_plane) * sizeof(TIn),
            static_cast<size_t>(36 * m_dx_plane) * sizeof(TIn));
        TIn *slot1_ptr =
            static_cast<TIn *>(GetConvWorkspace(device, 1, slot1_bytes));

        LaunchWinogradF4x3DualGradOutputTransform<TIn>(
            dy_ptr, v_dy_ptr, slot1_ptr, chunk_b, C_out, H_in, W_in, tw_div,
            tiles_div, p_sub_div, v_dy_plane, d_plane, cuda_stream);

        float *m_dw_ptr = static_cast<float *>(GetConvWorkspace(
            device, 2,
            static_cast<size_t>(cur_split * 36 * m_dw_plane) * sizeof(float)));

        if (!LaunchWinogradBatchedDwBf16<TIn>(device, slot1_ptr, v_ptr,
                                              m_dw_ptr, C_out, C_in, P_sub,
                                              36 * cur_split, d_plane, v_plane,
                                              m_dw_plane, false, cuda_stream)) {
          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kTranspose,
                  .trans_b = GemmTranspose::kNoTranspose,
                  .m = static_cast<int>(C_in),
                  .n = static_cast<int>(C_out),
                  .k = static_cast<int>(P_sub),
                  .A = v_ptr,
                  .lda = static_cast<int>(P_sub),
                  .B = slot1_ptr,
                  .ldb = static_cast<int>(P_sub),
                  .C = m_dw_ptr,
                  .ldc = static_cast<int>(C_in),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = static_cast<int>(36 * cur_split),
                  .stride_a = v_plane,
                  .stride_b = d_plane,
                  .stride_c = m_dw_plane,
                  .input_dtype = dtype,
                  .output_dtype = DataType::kFLOAT32,
              });
        }

        LaunchWinogradF4x3GradWeightTransform<TOut>(
            m_dw_ptr, dw_ptr, C_out, C_in, m_dw_plane, cur_split, cuda_stream);

        TIn *u_flip_ptr = static_cast<TIn *>(GetConvWorkspace(
            device, 2, static_cast<size_t>(36 * u_flip_plane) * sizeof(TIn)));
        LaunchWinogradF4x3FilterTransform<TIn, true>(
            w_ptr, u_flip_ptr, C_out, C_in, u_flip_plane, cuda_stream);

        if (!LaunchWinogradBatchedFwdDxBf16<TIn>(
                device, u_flip_ptr, v_dy_ptr, slot1_ptr, C_in, chunk_P, C_out,
                36, u_flip_plane, v_dy_plane, m_dx_plane, cuda_stream)) {
          Dispatcher::Instance().Call<void>(
              {device.type(), "Gemm"}, device,
              GemmParams{
                  .trans_a = GemmTranspose::kNoTranspose,
                  .trans_b = GemmTranspose::kNoTranspose,
                  .m = static_cast<int>(chunk_P),
                  .n = static_cast<int>(C_in),
                  .k = static_cast<int>(C_out),
                  .A = v_dy_ptr,
                  .lda = static_cast<int>(chunk_P),
                  .B = u_flip_ptr,
                  .ldb = static_cast<int>(C_out),
                  .C = slot1_ptr,
                  .ldc = static_cast<int>(chunk_P),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = 36,
                  .stride_a = v_dy_plane,
                  .stride_b = u_flip_plane,
                  .stride_c = m_dx_plane,
                  .input_dtype = dtype,
                  .output_dtype = dtype,
              });
        }

        if (fast_bwd_16x16) {
          if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
            WinogradF4x3OutputTransform16x16BnReluBwdRegBf16Kernel<<<
                static_cast<unsigned int>(C_in), 512, 0, cuda_stream>>>(
                slot1_ptr, z_ptr, mean_ptr, invstd_ptr, gamma_ptr, beta_ptr,
                static_cast<int32_t>(N), static_cast<int32_t>(C_in),
                static_cast<int32_t>(chunk_P), m_dx_plane, inv_M, dz_ptr,
                dgamma_ptr, dbeta_ptr);
          }
        } else if (fast_bwd_8x8) {
          if (N > 128) {
            if constexpr (std::is_same_v<TIn, __nv_bfloat16>) {
              WinogradF4x3OutputTransform8x8BnReluBwdRegBf16Kernel<<<
                  static_cast<unsigned int>(C_in), 512, 0, cuda_stream>>>(
                  slot1_ptr, z_ptr, mean_ptr, invstd_ptr, gamma_ptr, beta_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C_in),
                  static_cast<int32_t>(chunk_P), m_dx_plane, inv_M, dz_ptr,
                  dgamma_ptr, dbeta_ptr);
            }
          } else {
            WinogradF4x3OutputTransform8x8BnReluBwdKernel<TIn, 512>
                <<<static_cast<unsigned int>(C_in), 512, 0, cuda_stream>>>(
                    slot1_ptr, z_ptr, mean_ptr, invstd_ptr, gamma_ptr, beta_ptr,
                    static_cast<int32_t>(N), static_cast<int32_t>(C_in),
                    static_cast<int32_t>(chunk_P), m_dx_plane,
                    m_dx_chunk_stride, inv_M, dz_ptr, dgamma_ptr, dbeta_ptr);
          }
        } else if (N <= 128) {
          WinogradF4x3OutputTransform4x4BnReluBwdKernel<TIn, 128>
              <<<static_cast<unsigned int>(C_in), 128, 0, cuda_stream>>>(
                  slot1_ptr, z_ptr, mean_ptr, invstd_ptr, gamma_ptr, beta_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C_in),
                  m_dx_plane, inv_M, dz_ptr, dgamma_ptr, dbeta_ptr);
        } else {
          WinogradF4x3OutputTransform4x4BnReluBwdKernel<TIn, 256>
              <<<static_cast<unsigned int>(C_in), 256, 0, cuda_stream>>>(
                  slot1_ptr, z_ptr, mean_ptr, invstd_ptr, gamma_ptr, beta_ptr,
                  static_cast<int32_t>(N), static_cast<int32_t>(C_in),
                  m_dx_plane, inv_M, dz_ptr, dgamma_ptr, dbeta_ptr);
        }
      },
      "CUDA FusedBNReLUConv3x3BackwardFast");

  std::shared_ptr<Tensor> grad_bn_weight = grad_bn_w_f32;
  if (bn_weight && bn_weight->Dtype() != DataType::kFLOAT32) {
    grad_bn_weight =
        std::make_shared<Tensor>(grad_bn_w_f32->To(bn_weight->Dtype()));
  }
  std::shared_ptr<Tensor> grad_bn_bias = grad_bn_b_f32;
  if (bn_bias && bn_bias->Dtype() != DataType::kFLOAT32) {
    grad_bn_bias =
        std::make_shared<Tensor>(grad_bn_b_f32->To(bn_bias->Dtype()));
  }
  return {grad_input, grad_conv_weight, grad_bn_weight, grad_bn_bias};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV2D_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dForwardWithCache)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dForwardWithBnStats)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInputAccum)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardWeightCachedV)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInputAndWeightCachedV)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInputAndWeightFlat)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardBias)
REGISTER_CUDA_CONV2D_KERNEL(FusedBNReLUConv3x3Forward)
REGISTER_CUDA_CONV2D_KERNEL(FusedBNReLUConv3x3ForwardWithPreStats)
REGISTER_CUDA_CONV2D_KERNEL(FusedBNReLUConv3x3Backward)

#undef REGISTER_CUDA_CONV2D_KERNEL
