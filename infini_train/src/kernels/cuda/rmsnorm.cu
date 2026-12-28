#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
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

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using common::cuda::Cast;
using common::cuda::DivMod;
using common::cuda::FastDivMod;
using common::cuda::MakeFastDivMod;

constexpr int kMaxRMSNormOuterDims = 8;
constexpr int kRMSNormBlockSize = 256;
constexpr int64_t kMaxRMSNormGridBlocks = 65535;
constexpr int kMaxRMSNormBwdBlocks = 256;

int GetMaxRMSNormBwdBlocks(int device_idx, int64_t embed_dim) {
  constexpr int kMaxCachedDevices = 64;
  static std::atomic<int> cached_sm_count[kMaxCachedDevices] = {};
  int sm_count = 0;
  if (device_idx >= 0 && device_idx < kMaxCachedDevices) {
    sm_count = cached_sm_count[device_idx].load(std::memory_order_relaxed);
  }
  if (sm_count <= 0) {
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                               device_idx) != cudaSuccess ||
        sm_count <= 0) {
      return kMaxRMSNormBwdBlocks;
    }
    if (device_idx >= 0 && device_idx < kMaxCachedDevices) {
      cached_sm_count[device_idx].store(sm_count, std::memory_order_relaxed);
    }
  }
#if defined(__HPCC__)
  return (embed_dim > 1024) ? std::clamp(sm_count * 2, 128, 1024)
                            : std::clamp(sm_count * 4, 256, 1024);
#else
  (void)embed_dim;
  return std::clamp(sm_count * 4, kMaxRMSNormBwdBlocks, 1024);
#endif
}

struct RMSNormScratchKey {
  int device_idx = -1;
  cudaStream_t stream = nullptr;
  bool operator==(const RMSNormScratchKey &o) const {
    return device_idx == o.device_idx && stream == o.stream;
  }
};

struct RMSNormScratch {
  float *partial = nullptr;
  size_t elems = 0;
};

struct RMSNormScratchCache {
  std::mutex mu;
  std::vector<std::pair<RMSNormScratchKey, RMSNormScratch>> entries;
};

RMSNormScratchCache &GetRMSNormScratchCache() {
  static auto *cache = new RMSNormScratchCache();
  return *cache;
}

class ScopedRMSNormPartialScratch {
 public:
  ScopedRMSNormPartialScratch(Device device, cudaStream_t stream,
                              size_t need_elems) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone) {
      const int dev_idx = device.index();
      auto &cache = GetRMSNormScratchCache();
      const RMSNormScratchKey key{dev_idx, stream};
      std::lock_guard<std::mutex> lock(cache.mu);
      for (auto &entry : cache.entries) {
        if (entry.first == key) {
          auto &sc = entry.second;
          if (sc.elems < need_elems) {
            if (sc.partial != nullptr) {
              CUDA_CHECK(cudaStreamSynchronize(stream));
              CUDA_CHECK(cudaFree(sc.partial));
            }
            const size_t alloc_elems = std::max(need_elems, sc.elems * 2);
            CUDA_CHECK(cudaMalloc(&sc.partial, alloc_elems * sizeof(float)));
            sc.elems = alloc_elems;
          }
          ptr_ = sc.partial;
          return;
        }
      }
      RMSNormScratch sc;
      CUDA_CHECK(cudaMalloc(&sc.partial, need_elems * sizeof(float)));
      sc.elems = need_elems;
      cache.entries.emplace_back(key, sc);
      ptr_ = sc.partial;
      return;
    }
    guard_impl_ = infini_train::core::GetDeviceGuardImpl(device.type());
    device_stream_ = guard_impl_->GetStream(device);
    void *raw = nullptr;
    guard_impl_->MallocAsync(&raw, need_elems * sizeof(float), device_stream_);
    ptr_ = static_cast<float *>(raw);
  }

  ~ScopedRMSNormPartialScratch() {
    if (guard_impl_ != nullptr && ptr_ != nullptr) {
      guard_impl_->FreeAsync(ptr_, device_stream_);
    }
  }

  float *data() const { return ptr_; }

 private:
  float *ptr_ = nullptr;
  infini_train::core::DeviceGuardImpl *guard_impl_ = nullptr;
  infini_train::core::Stream *device_stream_ = nullptr;
};

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

template <typename T, int kVec>
__device__ __forceinline__ void LoadFloatVec(const T *ptr, float (&out)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      const auto v = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v.val[i];
      }
    } else {
      const auto v0 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr);
      const auto v1 = *reinterpret_cast<const AlignedVec<float, 4> *>(ptr + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v0.val[i];
        out[i + 4] = v1.val[i];
      }
    }
  } else {
    const auto v = *reinterpret_cast<const AlignedVec<T, kVec> *>(ptr);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out[i] = Cast<float>(v.val[i]);
    }
  }
}

template <typename T, int kVec>
__device__ __forceinline__ void StoreFloatVec(T *ptr, const float (&in)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      AlignedVec<float, 4> v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v.val[i] = in[i];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v;
    } else {
      AlignedVec<float, 4> v0;
      AlignedVec<float, 4> v1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v0.val[i] = in[i];
        v1.val[i] = in[i + 4];
      }
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr) = v0;
      *reinterpret_cast<AlignedVec<float, 4> *>(ptr + 4) = v1;
    }
  } else {
    AlignedVec<T, kVec> v;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      v.val[i] = Cast<T>(in[i]);
    }
    *reinterpret_cast<AlignedVec<T, kVec> *>(ptr) = v;
  }
}

// Portable sub-warp all-reduction (works on 32-wide CUDA and 64-wide MACA).
// Every lane in the physical warp must execute this without returning early.
template <int kWidth>
__device__ __forceinline__ float SubWarpAllReduceSum(float val) {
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

template <int kBlockSize>
__device__ __forceinline__ float BlockReduceSum(float val, float *smem,
                                                int tid) {
  constexpr int kNumSubWarps = kBlockSize / 32;
  static_assert(kBlockSize % 32 == 0 && kNumSubWarps > 0 &&
                    kNumSubWarps <= 32 &&
                    (kNumSubWarps & (kNumSubWarps - 1)) == 0,
                "kBlockSize must be a power-of-two multiple of 32 (<= 1024)");
  val = SubWarpAllReduceSum<32>(val);
  if ((tid & 31) == 0) {
    smem[tid >> 5] = val;
  }
  __syncthreads();
  const float partial = (tid < kNumSubWarps) ? smem[tid] : 0.0f;
  return SubWarpAllReduceSum<kNumSubWarps>(partial);
}

struct OuterStrideMeta {
  int ndim = 0;
  int64_t dims[kMaxRMSNormOuterDims] = {};
  int64_t strides[kMaxRMSNormOuterDims] = {};
};

struct OuterFastMeta {
  int ndim = 0;
  FastDivMod div[kMaxRMSNormOuterDims] = {};
  int64_t strides[kMaxRMSNormOuterDims] = {};
};

__device__ __forceinline__ int64_t
ComputeOuterOffset(int64_t row, const OuterStrideMeta &meta) {
  int64_t offset = 0;
  int64_t rem = row;
  for (int d = meta.ndim - 1; d >= 0; --d) {
    const int64_t coord = rem % meta.dims[d];
    rem /= meta.dims[d];
    offset += coord * meta.strides[d];
  }
  return offset;
}

__device__ __forceinline__ int64_t
ComputeOuterOffsetFast(int64_t row, const OuterFastMeta &meta) {
  int64_t offset = 0;
  uint32_t rem = static_cast<uint32_t>(row);
  for (int d = meta.ndim - 1; d >= 0; --d) {
    uint32_t q = 0;
    uint32_t r = 0;
    DivMod(meta.div[d], rem, q, r);
    rem = q;
    offset += static_cast<int64_t>(r) * meta.strides[d];
  }
  return offset;
}

OuterStrideMeta BuildOuterMeta(const std::vector<int64_t> &dims,
                               const std::vector<int64_t> &strides) {
  OuterStrideMeta meta;
  meta.ndim = static_cast<int>(dims.size());
  for (int i = 0; i < meta.ndim; ++i) {
    meta.dims[i] = dims[i];
    meta.strides[i] = strides[i];
  }
  return meta;
}

OuterFastMeta BuildOuterFastMeta(const std::vector<int64_t> &dims,
                                 const std::vector<int64_t> &strides) {
  OuterFastMeta meta;
  meta.ndim = static_cast<int>(dims.size());
  for (int i = 0; i < meta.ndim; ++i) {
    meta.div[i] = MakeFastDivMod(static_cast<uint32_t>(dims[i]));
    meta.strides[i] = strides[i];
  }
  return meta;
}

bool CanUseFastDivMod(const std::vector<int64_t> &dims, int64_t num_tokens) {
  if (num_tokens > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  for (int64_t d : dims) {
    if (d > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      return false;
    }
  }
  return true;
}

bool StridesAlignedTo(const std::vector<int64_t> &strides, size_t elem_bytes,
                      size_t align) {
  for (int64_t s : strides) {
    if ((static_cast<uint64_t>(s) * elem_bytes) % align != 0ULL) {
      return false;
    }
  }
  return true;
}

bool PtrAlignedTo(const void *ptr, size_t align) {
  return (reinterpret_cast<uintptr_t>(ptr) % align) == 0ULL;
}

// =============================================================================
// Forward Kernels
// =============================================================================

template <int kWidth, int kVec, bool kContig, typename Tx, typename Tw,
          typename Ty>
__global__ void RMSNormFwdSubWarpVecKernel(
    const Tx *__restrict__ input, const Tw *__restrict__ weight,
    float *__restrict__ rstd_out, Ty *__restrict__ output, int64_t num_tokens,
    int embed_dim, float eps, float inv_d, OuterFastMeta in_outer) {
  constexpr int kRowsPerBlock = kRMSNormBlockSize / kWidth;
  const int tid = threadIdx.x;
  const int sub_id = tid / kWidth;
  const int lane = tid % kWidth;
  const int col = lane * kVec;
  const bool valid_col = col < embed_dim;

  float w_reg[kVec];
  if (valid_col) {
    LoadFloatVec<Tw, kVec>(weight + col, w_reg);
  }

  for (int64_t base_row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       base_row < num_tokens;
       base_row += static_cast<int64_t>(gridDim.x) * kRowsPerBlock) {
    const int64_t row = base_row + sub_id;
    const bool valid_row = row < num_tokens;
    float x_reg[kVec];
    float sqsum = 0.0f;
    if (valid_row && valid_col) {
      const int64_t row_off = kContig ? row * static_cast<int64_t>(embed_dim)
                                      : ComputeOuterOffsetFast(row, in_outer);
      LoadFloatVec<Tx, kVec>(input + row_off + col, x_reg);
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        sqsum += x_reg[j] * x_reg[j];
      }
    }

    const float total_sqsum = SubWarpAllReduceSum<kWidth>(sqsum);
    if (valid_row) {
      const float rstd = rsqrtf(total_sqsum * inv_d + eps);
      if (lane == 0) {
        rstd_out[row] = rstd;
      }
      if (valid_col) {
        float y_reg[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          y_reg[j] = x_reg[j] * rstd * w_reg[j];
        }
        StoreFloatVec<Ty, kVec>(
            output + row * static_cast<int64_t>(embed_dim) + col, y_reg);
      }
    }
  }
}

template <int kVec, int kMaxIters, bool kContig, typename Tx, typename Tw,
          typename Ty>
__global__ void RMSNormFwdBlockVecKernel(
    const Tx *__restrict__ input, const Tw *__restrict__ weight,
    float *__restrict__ rstd_out, Ty *__restrict__ output, int64_t num_tokens,
    int embed_dim, float eps, float inv_d, OuterFastMeta in_outer) {
  __shared__ float reduce_smem[kRMSNormBlockSize / 32];
  __shared__ float shared_rstd;

  const int tid = threadIdx.x;
  float w_reg[kMaxIters][kVec];
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int col = (it * kRMSNormBlockSize + tid) * kVec;
    if (col < embed_dim) {
      LoadFloatVec<Tw, kVec>(weight + col, w_reg[it]);
    }
  }

  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t row_off = kContig ? row * static_cast<int64_t>(embed_dim)
                                    : ComputeOuterOffsetFast(row, in_outer);
    float x_reg[kMaxIters][kVec];
    float sqsum = 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kRMSNormBlockSize + tid) * kVec;
      if (col < embed_dim) {
        LoadFloatVec<Tx, kVec>(input + row_off + col, x_reg[it]);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          sqsum += x_reg[it][j] * x_reg[it][j];
        }
      }
    }

    const float total_sqsum =
        BlockReduceSum<kRMSNormBlockSize>(sqsum, reduce_smem, tid);
    if (tid == 0) {
      const float rstd = rsqrtf(total_sqsum * inv_d + eps);
      shared_rstd = rstd;
      rstd_out[row] = rstd;
    }
    __syncthreads();

    const float rstd = shared_rstd;
    Ty *y_row = output + row * static_cast<int64_t>(embed_dim);
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kRMSNormBlockSize + tid) * kVec;
      if (col < embed_dim) {
        float y_reg[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          y_reg[j] = x_reg[it][j] * rstd * w_reg[it][j];
        }
        StoreFloatVec<Ty, kVec>(y_row + col, y_reg);
      }
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }
}

template <typename Tx, typename Tw, typename Ty>
__global__ void RMSNormFwdGeneralKernel(
    const Tx *__restrict__ input, const Tw *__restrict__ weight,
    float *__restrict__ rstd_out, Ty *__restrict__ output, int64_t num_tokens,
    int64_t embed_dim, float eps, float inv_d, OuterStrideMeta in_outer) {
  __shared__ float reduce_smem[kRMSNormBlockSize / 32];
  __shared__ float shared_rstd;

  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const Tx *x_row = input + ComputeOuterOffset(row, in_outer);
    Ty *y_row = output + row * embed_dim;

    float sqsum = 0.0f;
    for (int64_t col = tid; col < embed_dim; col += kRMSNormBlockSize) {
      const float v = Cast<float>(x_row[col]);
      sqsum += v * v;
    }

    const float total_sqsum =
        BlockReduceSum<kRMSNormBlockSize>(sqsum, reduce_smem, tid);
    if (tid == 0) {
      const float rstd = rsqrtf(total_sqsum * inv_d + eps);
      shared_rstd = rstd;
      rstd_out[row] = rstd;
    }
    __syncthreads();

    const float rstd = shared_rstd;
    for (int64_t col = tid; col < embed_dim; col += kRMSNormBlockSize) {
      const float v = Cast<float>(x_row[col]);
      y_row[col] = Cast<Ty>(v * rstd * Cast<float>(weight[col]));
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }
}

template <typename Tx, typename Tw, typename Ty>
void LaunchRMSNormForward(const Tx *input, const Tw *weight, float *rstd,
                          Ty *output, int64_t num_tokens, int64_t embed_dim,
                          float eps, bool is_contig,
                          const std::vector<int64_t> &outer_dims,
                          const std::vector<int64_t> &outer_strides,
                          cudaStream_t stream) {
  const float inv_d = 1.0f / static_cast<float>(embed_dim);
  // Mixed bf16/fp16 -> fp32 forward benefits from kVec=4 (128-bit fp32 store
  // and wider sub-warp) without extra outer-loop overhead.
  constexpr int kVec =
      (sizeof(Tx) == 2 && sizeof(Tw) == 2 && sizeof(Ty) == 2) ? 8 : 4;
  constexpr size_t kXAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Tx));
  constexpr size_t kWAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Tw));
  constexpr size_t kYAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Ty));
  const bool vec_ok =
      (embed_dim % kVec == 0) && embed_dim <= kRMSNormBlockSize * 4 * kVec &&
      PtrAlignedTo(input, kXAlign) && PtrAlignedTo(weight, kWAlign) &&
      PtrAlignedTo(output, kYAlign) &&
      (is_contig || (CanUseFastDivMod(outer_dims, num_tokens) &&
                     StridesAlignedTo(outer_strides, sizeof(Tx), kXAlign)));

  if (vec_ok) {
    const OuterFastMeta fast_meta =
        is_contig ? OuterFastMeta{}
                  : BuildOuterFastMeta(outer_dims, outer_strides);
    const int d = static_cast<int>(embed_dim);
    const int num_vecs = d / kVec;

    auto launch_subwarp = [&]<int kWidth>() {
      constexpr int kRowsPerBlock = kRMSNormBlockSize / kWidth;
      const int grid = static_cast<int>(
          std::min(CEIL_DIV(num_tokens, static_cast<int64_t>(kRowsPerBlock)),
                   kMaxRMSNormGridBlocks));
      if (is_contig) {
        RMSNormFwdSubWarpVecKernel<kWidth, kVec, true>
            <<<grid, kRMSNormBlockSize, 0, stream>>>(input, weight, rstd,
                                                     output, num_tokens, d, eps,
                                                     inv_d, fast_meta);
      } else {
        RMSNormFwdSubWarpVecKernel<kWidth, kVec, false>
            <<<grid, kRMSNormBlockSize, 0, stream>>>(input, weight, rstd,
                                                     output, num_tokens, d, eps,
                                                     inv_d, fast_meta);
      }
    };

    if (num_vecs <= 8) {
      launch_subwarp.template operator()<8>();
      return;
    }
    if (num_vecs <= 16) {
      launch_subwarp.template operator()<16>();
      return;
    }
    if (num_vecs <= 32) {
      launch_subwarp.template operator()<32>();
      return;
    }

    auto launch_block = [&]<int kMaxIters>() {
      const int grid =
          static_cast<int>(std::min(num_tokens, kMaxRMSNormGridBlocks));
      if (is_contig) {
        RMSNormFwdBlockVecKernel<kVec, kMaxIters, true>
            <<<grid, kRMSNormBlockSize, 0, stream>>>(input, weight, rstd,
                                                     output, num_tokens, d, eps,
                                                     inv_d, fast_meta);
      } else {
        RMSNormFwdBlockVecKernel<kVec, kMaxIters, false>
            <<<grid, kRMSNormBlockSize, 0, stream>>>(input, weight, rstd,
                                                     output, num_tokens, d, eps,
                                                     inv_d, fast_meta);
      }
    };

    if (num_vecs <= kRMSNormBlockSize) {
      launch_block.template operator()<1>();
      return;
    }
    if (num_vecs <= kRMSNormBlockSize * 2) {
      launch_block.template operator()<2>();
      return;
    }
    launch_block.template operator()<4>();
    return;
  }

  const OuterStrideMeta meta = BuildOuterMeta(outer_dims, outer_strides);
  const int grid =
      static_cast<int>(std::min(num_tokens, kMaxRMSNormGridBlocks));
  RMSNormFwdGeneralKernel<<<grid, kRMSNormBlockSize, 0, stream>>>(
      input, weight, rstd, output, num_tokens, embed_dim, eps, inv_d, meta);
}

// =============================================================================
// Backward Kernels
// =============================================================================

template <int kWidth, int kVec, bool kInContig, bool kGoContig, typename Tx,
          typename Ty>
__global__ void RMSNormBwdSubWarpPersistentKernel(
    const Tx *__restrict__ input, const Ty *__restrict__ weight,
    const float *__restrict__ rstd_in, const Ty *__restrict__ grad_output,
    Ty *__restrict__ grad_input, float *__restrict__ partial_gw,
    int64_t num_tokens, int embed_dim, float inv_d, OuterFastMeta in_outer,
    OuterFastMeta go_outer) {
  constexpr int kRowsPerBlock = kRMSNormBlockSize / kWidth;
  constexpr int kMaxCols = kWidth * kVec;
  __shared__ float smem_gw[kRowsPerBlock][kMaxCols];

  const int tid = threadIdx.x;
  const int sub_id = tid / kWidth;
  const int lane = tid % kWidth;
  const int col = lane * kVec;
  const bool valid_col = col < embed_dim;

  float w_reg[kVec];
  float gw_acc[kVec];
  if (valid_col) {
    LoadFloatVec<Ty, kVec>(weight + col, w_reg);
  }
#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    gw_acc[j] = 0.0f;
  }

  for (int64_t base_row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       base_row < num_tokens;
       base_row += static_cast<int64_t>(gridDim.x) * kRowsPerBlock) {
    const int64_t row = base_row + sub_id;
    const bool valid_row = row < num_tokens;
    float x_reg[kVec];
    float g_reg[kVec];
    float dot = 0.0f;
    float rs = 0.0f;
    if (valid_row) {
      rs = rstd_in[row];
      if (valid_col) {
        const int64_t in_off = kInContig
                                   ? row * static_cast<int64_t>(embed_dim)
                                   : ComputeOuterOffsetFast(row, in_outer);
        const int64_t go_off = kGoContig
                                   ? row * static_cast<int64_t>(embed_dim)
                                   : ComputeOuterOffsetFast(row, go_outer);
        LoadFloatVec<Tx, kVec>(input + in_off + col, x_reg);
        LoadFloatVec<Ty, kVec>(grad_output + go_off + col, g_reg);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          dot += g_reg[j] * w_reg[j] * x_reg[j];
        }
      }
    }

    const float total_dot = SubWarpAllReduceSum<kWidth>(dot);
    if (valid_row && valid_col) {
      const float coeff = total_dot * rs * rs * rs * inv_d;
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const float g = g_reg[j];
        gw_acc[j] += g * x_reg[j] * rs;
        g_reg[j] = rs * g * w_reg[j] - coeff * x_reg[j];
      }
      StoreFloatVec<Ty, kVec>(
          grad_input + row * static_cast<int64_t>(embed_dim) + col, g_reg);
    }
  }

  if (valid_col) {
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      smem_gw[sub_id][col + j] = gw_acc[j];
    }
  }
  __syncthreads();

  for (int c = tid; c < embed_dim; c += kRMSNormBlockSize) {
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
      sum += smem_gw[r][c];
    }
    partial_gw[static_cast<size_t>(blockIdx.x) * embed_dim + c] = sum;
  }
}

template <int kVec, int kMaxIters, bool kInContig, bool kGoContig, typename Tx,
          typename Ty>
__global__ void RMSNormBwdBlockPersistentKernel(
    const Tx *__restrict__ input, const Ty *__restrict__ weight,
    const float *__restrict__ rstd_in, const Ty *__restrict__ grad_output,
    Ty *__restrict__ grad_input, float *__restrict__ partial_gw,
    int64_t num_tokens, int embed_dim, float inv_d, OuterFastMeta in_outer,
    OuterFastMeta go_outer) {
  __shared__ float reduce_smem[kRMSNormBlockSize / 32];
  __shared__ float shared_dot;

  const int tid = threadIdx.x;
  float w_reg[kMaxIters][kVec];
  float gw_acc[kMaxIters][kVec];
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int col = (it * kRMSNormBlockSize + tid) * kVec;
    if (col < embed_dim) {
      LoadFloatVec<Ty, kVec>(weight + col, w_reg[it]);
    }
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      gw_acc[it][j] = 0.0f;
    }
  }

  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t in_off = kInContig ? row * static_cast<int64_t>(embed_dim)
                                     : ComputeOuterOffsetFast(row, in_outer);
    const int64_t go_off = kGoContig ? row * static_cast<int64_t>(embed_dim)
                                     : ComputeOuterOffsetFast(row, go_outer);
    const float rs = rstd_in[row];
    float x_reg[kMaxIters][kVec];
    float g_reg[kMaxIters][kVec];
    float dot = 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kRMSNormBlockSize + tid) * kVec;
      if (col < embed_dim) {
        LoadFloatVec<Tx, kVec>(input + in_off + col, x_reg[it]);
        LoadFloatVec<Ty, kVec>(grad_output + go_off + col, g_reg[it]);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          dot += g_reg[it][j] * w_reg[it][j] * x_reg[it][j];
        }
      }
    }

    const float total_dot =
        BlockReduceSum<kRMSNormBlockSize>(dot, reduce_smem, tid);
    if (tid == 0) {
      shared_dot = total_dot;
    }
    __syncthreads();

    const float coeff = shared_dot * rs * rs * rs * inv_d;
    Ty *gx_row = grad_input + row * static_cast<int64_t>(embed_dim);
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kRMSNormBlockSize + tid) * kVec;
      if (col < embed_dim) {
        float gx_reg[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          gx_reg[j] = rs * g_reg[it][j] * w_reg[it][j] - coeff * x_reg[it][j];
          gw_acc[it][j] += g_reg[it][j] * x_reg[it][j] * rs;
        }
        StoreFloatVec<Ty, kVec>(gx_row + col, gx_reg);
      }
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }

  float *pgw_row = partial_gw + static_cast<size_t>(blockIdx.x) * embed_dim;
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int col = (it * kRMSNormBlockSize + tid) * kVec;
    if (col < embed_dim) {
      StoreFloatVec<float, kVec>(pgw_row + col, gw_acc[it]);
    }
  }
}

template <typename Ty>
__global__ void RMSNormReducePartialGradWeightKernel(
    const float *__restrict__ partial_gw, Ty *__restrict__ grad_weight,
    int num_parts, int embed_dim) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= embed_dim) {
    return;
  }
  float sum = 0.0f;
  for (int p = 0; p < num_parts; ++p) {
    sum += partial_gw[static_cast<size_t>(p) * embed_dim + col];
  }
  grad_weight[col] = Cast<Ty>(sum);
}

template <int kTileX, int kTileY, typename Ty>
__global__ void RMSNormReducePartialGradWeight2DKernel(
    const float *__restrict__ partial_gw, Ty *__restrict__ grad_weight,
    int num_parts, int embed_dim) {
  __shared__ float smem[kTileY][kTileX];
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int col = static_cast<int>(blockIdx.x) * kTileX + tx;
  float sum = 0.0f;
  if (col < embed_dim) {
    for (int p = ty; p < num_parts; p += kTileY) {
      sum += partial_gw[static_cast<size_t>(p) * embed_dim + col];
    }
  }
  smem[ty][tx] = sum;
  __syncthreads();
  if (ty == 0 && col < embed_dim) {
    float total = 0.0f;
#pragma unroll
    for (int y = 0; y < kTileY; ++y) {
      total += smem[y][tx];
    }
    grad_weight[col] = Cast<Ty>(total);
  }
}

template <typename Ty>
void LaunchRMSNormReducePartialGradWeight(const float *partial_gw,
                                          Ty *grad_weight, int num_parts,
                                          int embed_dim, cudaStream_t stream) {
  constexpr int kTileX = 32;
  constexpr int kTileY = 16;
  constexpr int kMinPartsFor2D = 32;
  if (num_parts >= kMinPartsFor2D) {
    const int red_grid = static_cast<int>(CEIL_DIV(embed_dim, kTileX));
    const dim3 block(kTileX, kTileY);
    RMSNormReducePartialGradWeight2DKernel<kTileX, kTileY>
        <<<red_grid, block, 0, stream>>>(partial_gw, grad_weight, num_parts,
                                         embed_dim);
    return;
  }
  const int red_grid = static_cast<int>(CEIL_DIV(embed_dim, kRMSNormBlockSize));
  RMSNormReducePartialGradWeightKernel<<<red_grid, kRMSNormBlockSize, 0,
                                         stream>>>(partial_gw, grad_weight,
                                                   num_parts, embed_dim);
}

template <typename Tx, typename Ty>
__global__ void RMSNormBwdInputGeneralKernel(
    const Tx *__restrict__ input, const Ty *__restrict__ weight,
    const float *__restrict__ rstd_in, const Ty *__restrict__ grad_output,
    Ty *__restrict__ grad_input, int64_t num_tokens, int64_t embed_dim,
    float inv_d, OuterStrideMeta in_outer, OuterStrideMeta go_outer) {
  __shared__ float reduce_smem[kRMSNormBlockSize / 32];
  __shared__ float shared_dot;

  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const Tx *x_row = input + ComputeOuterOffset(row, in_outer);
    const Ty *g_row = grad_output + ComputeOuterOffset(row, go_outer);
    Ty *gx_row = grad_input + row * embed_dim;
    const float rs = rstd_in[row];

    float dot = 0.0f;
    for (int64_t col = tid; col < embed_dim; col += kRMSNormBlockSize) {
      dot += Cast<float>(g_row[col]) * Cast<float>(weight[col]) *
             Cast<float>(x_row[col]);
    }
    const float total_dot =
        BlockReduceSum<kRMSNormBlockSize>(dot, reduce_smem, tid);
    if (tid == 0) {
      shared_dot = total_dot;
    }
    __syncthreads();

    const float coeff = shared_dot * rs * rs * rs * inv_d;
    for (int64_t col = tid; col < embed_dim; col += kRMSNormBlockSize) {
      const float g = Cast<float>(g_row[col]);
      const float w = Cast<float>(weight[col]);
      const float x = Cast<float>(x_row[col]);
      gx_row[col] = Cast<Ty>(rs * g * w - coeff * x);
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }
}

template <typename Tx, typename Ty, typename TGo = Ty>
__global__ void RMSNormBwdWeightGeneralKernel(
    const Tx *__restrict__ input, const float *__restrict__ rstd_in,
    const TGo *__restrict__ grad_output, Ty *__restrict__ grad_weight,
    int64_t num_tokens, int64_t embed_dim, OuterStrideMeta in_outer,
    OuterStrideMeta go_outer) {
  __shared__ float reduce_smem[kRMSNormBlockSize / 32];

  const int tid = threadIdx.x;
  for (int64_t col = blockIdx.x; col < embed_dim; col += gridDim.x) {
    float sum = 0.0f;
    for (int64_t row = tid; row < num_tokens; row += kRMSNormBlockSize) {
      const float g =
          Cast<float>(grad_output[ComputeOuterOffset(row, go_outer) + col]);
      const float x =
          Cast<float>(input[ComputeOuterOffset(row, in_outer) + col]);
      sum += g * x * rstd_in[row];
    }
    const float total =
        BlockReduceSum<kRMSNormBlockSize>(sum, reduce_smem, tid);
    if (tid == 0) {
      grad_weight[col] = Cast<Ty>(total);
    }
    __syncthreads();
  }
}

template <typename Tx, typename Ty>
void LaunchRMSNormBackward(const Tx *input, const Ty *weight, const float *rstd,
                           const Ty *grad_output, Ty *grad_input,
                           Ty *grad_weight, int64_t num_tokens,
                           int64_t embed_dim, bool in_contig, bool go_contig,
                           const std::vector<int64_t> &outer_dims,
                           const std::vector<int64_t> &in_outer_strides,
                           const std::vector<int64_t> &go_outer_strides,
                           Device device, cudaStream_t stream) {
  const float inv_d = 1.0f / static_cast<float>(embed_dim);
  // Keep kVec=8 for mixed 16-bit/fp32 persistent backward: shrinking to kVec=4
  // doubles kWidth and halves kRowsPerBlock, adding shuffle stages and outer
  // persistent-loop iterations (measured +0.31 ms regression on Qwen3 QK-Norm).
  constexpr int kVec =
      (std::is_same_v<Tx, float> && std::is_same_v<Ty, float>) ? 4 : 8;
  constexpr size_t kXAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Tx));
  constexpr size_t kYAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Ty));
  const bool vec_ok =
      (embed_dim % kVec == 0) && embed_dim <= kRMSNormBlockSize * 4 * kVec &&
      PtrAlignedTo(input, kXAlign) && PtrAlignedTo(weight, kYAlign) &&
      PtrAlignedTo(grad_output, kYAlign) && PtrAlignedTo(grad_input, kYAlign) &&
      ((in_contig && go_contig) ||
       (CanUseFastDivMod(outer_dims, num_tokens) &&
        (in_contig ||
         StridesAlignedTo(in_outer_strides, sizeof(Tx), kXAlign)) &&
        (go_contig ||
         StridesAlignedTo(go_outer_strides, sizeof(Ty), kYAlign))));

  if (vec_ok) {
    const OuterFastMeta in_fast =
        in_contig ? OuterFastMeta{}
                  : BuildOuterFastMeta(outer_dims, in_outer_strides);
    const OuterFastMeta go_fast =
        go_contig ? OuterFastMeta{}
                  : BuildOuterFastMeta(outer_dims, go_outer_strides);
    const int d = static_cast<int>(embed_dim);
    const int num_vecs = d / kVec;

    auto dispatch_contig_pair = [&](auto &&fn) {
      if (in_contig && go_contig) {
        fn.template operator()<true, true>();
      } else if (in_contig && !go_contig) {
        fn.template operator()<true, false>();
      } else if (!in_contig && go_contig) {
        fn.template operator()<false, true>();
      } else {
        fn.template operator()<false, false>();
      }
    };

    auto launch_subwarp = [&]<int kWidth>() {
      constexpr int kRowsPerBlock = kRMSNormBlockSize / kWidth;
      const int num_parts = static_cast<int>(std::max<int64_t>(
          1, std::min(CEIL_DIV(num_tokens, static_cast<int64_t>(kRowsPerBlock)),
                      static_cast<int64_t>(
                          GetMaxRMSNormBwdBlocks(device.index(), embed_dim)))));
      ScopedRMSNormPartialScratch partial(
          device, stream,
          static_cast<size_t>(num_parts) * static_cast<size_t>(embed_dim));
      float *partial_ptr = partial.data();
      dispatch_contig_pair([&]<bool kIC, bool kGC>() {
        RMSNormBwdSubWarpPersistentKernel<kWidth, kVec, kIC, kGC>
            <<<num_parts, kRMSNormBlockSize, 0, stream>>>(
                input, weight, rstd, grad_output, grad_input, partial_ptr,
                num_tokens, d, inv_d, in_fast, go_fast);
      });
      LaunchRMSNormReducePartialGradWeight(partial_ptr, grad_weight, num_parts,
                                           d, stream);
    };

    if (num_vecs <= 8) {
      launch_subwarp.template operator()<8>();
      return;
    }
    if (num_vecs <= 16) {
      launch_subwarp.template operator()<16>();
      return;
    }
    if (num_vecs <= 32) {
      launch_subwarp.template operator()<32>();
      return;
    }

    auto launch_block = [&]<int kMaxIters>() {
      const int num_parts = static_cast<int>(std::max<int64_t>(
          1, std::min(num_tokens, static_cast<int64_t>(GetMaxRMSNormBwdBlocks(
                                      device.index(), embed_dim)))));
      ScopedRMSNormPartialScratch partial(
          device, stream,
          static_cast<size_t>(num_parts) * static_cast<size_t>(embed_dim));
      float *partial_ptr = partial.data();
      dispatch_contig_pair([&]<bool kIC, bool kGC>() {
        RMSNormBwdBlockPersistentKernel<kVec, kMaxIters, kIC, kGC>
            <<<num_parts, kRMSNormBlockSize, 0, stream>>>(
                input, weight, rstd, grad_output, grad_input, partial_ptr,
                num_tokens, d, inv_d, in_fast, go_fast);
      });
      LaunchRMSNormReducePartialGradWeight(partial_ptr, grad_weight, num_parts,
                                           d, stream);
    };

    if (num_vecs <= kRMSNormBlockSize) {
      launch_block.template operator()<1>();
      return;
    }
    if (num_vecs <= kRMSNormBlockSize * 2) {
      launch_block.template operator()<2>();
      return;
    }
    launch_block.template operator()<4>();
    return;
  }

  const OuterStrideMeta in_meta = BuildOuterMeta(outer_dims, in_outer_strides);
  const OuterStrideMeta go_meta = BuildOuterMeta(outer_dims, go_outer_strides);
  const int in_grid =
      static_cast<int>(std::min(num_tokens, kMaxRMSNormGridBlocks));
  RMSNormBwdInputGeneralKernel<<<in_grid, kRMSNormBlockSize, 0, stream>>>(
      input, weight, rstd, grad_output, grad_input, num_tokens, embed_dim,
      inv_d, in_meta, go_meta);
  const int w_grid =
      static_cast<int>(std::min(embed_dim, kMaxRMSNormGridBlocks));
  RMSNormBwdWeightGeneralKernel<<<w_grid, kRMSNormBlockSize, 0, stream>>>(
      input, rstd, grad_output, grad_weight, num_tokens, embed_dim, in_meta,
      go_meta);
}

template <typename Fn>
void DispatchRMSNormDtypes(DataType in_dtype, DataType out_dtype, Fn &&fn,
                           const char *ctx) {
  if (in_dtype == DataType::kFLOAT32 && out_dtype == DataType::kFLOAT32) {
    fn.template operator()<float, float>();
  } else if (in_dtype == DataType::kBFLOAT16 &&
             out_dtype == DataType::kFLOAT32) {
    fn.template operator()<nv_bfloat16, float>();
  } else if (in_dtype == DataType::kFLOAT16 &&
             out_dtype == DataType::kFLOAT32) {
    fn.template operator()<half, float>();
  } else if (in_dtype == DataType::kBFLOAT16 &&
             out_dtype == DataType::kBFLOAT16) {
    fn.template operator()<nv_bfloat16, nv_bfloat16>();
  } else if (in_dtype == DataType::kFLOAT16 &&
             out_dtype == DataType::kFLOAT16) {
    fn.template operator()<half, half>();
  } else {
    LOG_LOC(FATAL, std::string(ctx) + ": unsupported dtype combination");
  }
}

// =============================================================================
// Fused ResidualAdd + RMSNorm Kernels
// =============================================================================

template <int kWidth, int kVec, typename TRes, typename THid, typename TResOut,
          typename Tw, typename Ty>
__global__ void ResAddRMSNormFwdSubWarpVecKernel(
    const TRes *__restrict__ residual, const THid *__restrict__ hidden,
    const Tw *__restrict__ weight, TResOut *__restrict__ out_res,
    Ty *__restrict__ out_norm, float *__restrict__ rstd_out, int64_t num_tokens,
    int embed_dim, float eps, float inv_d) {
  constexpr int kRowsPerBlock = kRMSNormBlockSize / kWidth;
  const int tid = threadIdx.x;
  const int sub_id = tid / kWidth;
  const int lane = tid % kWidth;
  const int col = lane * kVec;
  const bool valid_col = col < embed_dim;

  float w_reg[kVec];
  if (valid_col) {
    LoadFloatVec<Tw, kVec>(weight + col, w_reg);
  }

  for (int64_t base_row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       base_row < num_tokens;
       base_row += static_cast<int64_t>(gridDim.x) * kRowsPerBlock) {
    const int64_t row = base_row + sub_id;
    const bool valid_row = row < num_tokens;
    float s_reg[kVec];
    float sqsum = 0.0f;
    if (valid_row && valid_col) {
      const int64_t off = row * static_cast<int64_t>(embed_dim) + col;
      float r_reg[kVec];
      float h_reg[kVec];
      LoadFloatVec<TRes, kVec>(residual + off, r_reg);
      LoadFloatVec<THid, kVec>(hidden + off, h_reg);
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const float sf = Cast<float>(Cast<TResOut>(r_reg[j] + h_reg[j]));
        s_reg[j] = sf;
        sqsum += sf * sf;
      }
      StoreFloatVec<TResOut, kVec>(out_res + off, s_reg);
    }

    const float total_sqsum = SubWarpAllReduceSum<kWidth>(sqsum);
    if (valid_row) {
      const float rstd = rsqrtf(total_sqsum * inv_d + eps);
      if (lane == 0) {
        rstd_out[row] = rstd;
      }
      if (valid_col) {
        float y_reg[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          y_reg[j] = s_reg[j] * rstd * w_reg[j];
        }
        StoreFloatVec<Ty, kVec>(
            out_norm + row * static_cast<int64_t>(embed_dim) + col, y_reg);
      }
    }
  }
}

template <int kVec, int kMaxIters, typename TRes, typename THid,
          typename TResOut, typename Tw, typename Ty>
__global__ void ResAddRMSNormFwdBlockVecKernel(
    const TRes *__restrict__ residual, const THid *__restrict__ hidden,
    const Tw *__restrict__ weight, TResOut *__restrict__ out_res,
    Ty *__restrict__ out_norm, float *__restrict__ rstd_out, int64_t num_tokens,
    int embed_dim, float eps, float inv_d) {
  __shared__ float reduce_smem[kRMSNormBlockSize / 32];
  __shared__ float shared_rstd;

  const int tid = threadIdx.x;
  float w_reg[kMaxIters][kVec];
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int col = (it * kRMSNormBlockSize + tid) * kVec;
    if (col < embed_dim) {
      LoadFloatVec<Tw, kVec>(weight + col, w_reg[it]);
    }
  }

  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t row_off = row * static_cast<int64_t>(embed_dim);
    float s_reg[kMaxIters][kVec];
    float sqsum = 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kRMSNormBlockSize + tid) * kVec;
      if (col < embed_dim) {
        float r_reg[kVec];
        float h_reg[kVec];
        LoadFloatVec<TRes, kVec>(residual + row_off + col, r_reg);
        LoadFloatVec<THid, kVec>(hidden + row_off + col, h_reg);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          const float sf = Cast<float>(Cast<TResOut>(r_reg[j] + h_reg[j]));
          s_reg[it][j] = sf;
          sqsum += sf * sf;
        }
        StoreFloatVec<TResOut, kVec>(out_res + row_off + col, s_reg[it]);
      }
    }

    const float total_sqsum =
        BlockReduceSum<kRMSNormBlockSize>(sqsum, reduce_smem, tid);
    if (tid == 0) {
      const float rstd = rsqrtf(total_sqsum * inv_d + eps);
      shared_rstd = rstd;
      rstd_out[row] = rstd;
    }
    __syncthreads();

    const float rstd = shared_rstd;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kRMSNormBlockSize + tid) * kVec;
      if (col < embed_dim) {
        float y_reg[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          y_reg[j] = s_reg[it][j] * rstd * w_reg[it][j];
        }
        StoreFloatVec<Ty, kVec>(out_norm + row_off + col, y_reg);
      }
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }
}

template <typename TRes, typename THid, typename TResOut, typename Tw,
          typename Ty>
__global__ void ResAddRMSNormFwdGeneralKernel(
    const TRes *__restrict__ residual, const THid *__restrict__ hidden,
    const Tw *__restrict__ weight, TResOut *__restrict__ out_res,
    Ty *__restrict__ out_norm, float *__restrict__ rstd_out, int64_t num_tokens,
    int64_t embed_dim, float eps, float inv_d) {
  __shared__ float reduce_smem[kRMSNormBlockSize / 32];
  __shared__ float shared_rstd;

  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t row_off = row * embed_dim;
    float sqsum = 0.0f;
    for (int64_t col = tid; col < embed_dim; col += kRMSNormBlockSize) {
      const TResOut so = Cast<TResOut>(Cast<float>(residual[row_off + col]) +
                                       Cast<float>(hidden[row_off + col]));
      out_res[row_off + col] = so;
      const float sf = Cast<float>(so);
      sqsum += sf * sf;
    }

    const float total_sqsum =
        BlockReduceSum<kRMSNormBlockSize>(sqsum, reduce_smem, tid);
    if (tid == 0) {
      const float rstd = rsqrtf(total_sqsum * inv_d + eps);
      shared_rstd = rstd;
      rstd_out[row] = rstd;
    }
    __syncthreads();

    const float rstd = shared_rstd;
    for (int64_t col = tid; col < embed_dim; col += kRMSNormBlockSize) {
      const float sf = Cast<float>(out_res[row_off + col]);
      out_norm[row_off + col] = Cast<Ty>(sf * rstd * Cast<float>(weight[col]));
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }
}

template <typename TRes, typename THid, typename TResOut, typename Tw,
          typename Ty>
void LaunchResAddRMSNormForward(const TRes *residual, const THid *hidden,
                                const Tw *weight, TResOut *out_res,
                                Ty *out_norm, float *rstd, int64_t num_tokens,
                                int64_t embed_dim, float eps,
                                cudaStream_t stream) {
  const float inv_d = 1.0f / static_cast<float>(embed_dim);
  constexpr int kVec = (sizeof(TRes) == 2 && sizeof(THid) == 2 &&
                        sizeof(Tw) == 2 && sizeof(Ty) == 2)
                           ? 8
                           : 4;
  constexpr size_t kRAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(TRes));
  constexpr size_t kHAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(THid));
  constexpr size_t kROAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(TResOut));
  constexpr size_t kWAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Tw));
  constexpr size_t kYAlign =
      std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Ty));
  const bool vec_ok =
      (embed_dim % kVec == 0) && embed_dim <= kRMSNormBlockSize * 4 * kVec &&
      PtrAlignedTo(residual, kRAlign) && PtrAlignedTo(hidden, kHAlign) &&
      PtrAlignedTo(out_res, kROAlign) && PtrAlignedTo(weight, kWAlign) &&
      PtrAlignedTo(out_norm, kYAlign);

  if (vec_ok) {
    const int d = static_cast<int>(embed_dim);
    const int num_vecs = d / kVec;
    auto launch_sw = [&]<int kWidth>() {
      constexpr int kRowsPerBlock = kRMSNormBlockSize / kWidth;
      const int grid = static_cast<int>(
          std::min(CEIL_DIV(num_tokens, static_cast<int64_t>(kRowsPerBlock)),
                   kMaxRMSNormGridBlocks));
      ResAddRMSNormFwdSubWarpVecKernel<kWidth, kVec>
          <<<grid, kRMSNormBlockSize, 0, stream>>>(residual, hidden, weight,
                                                   out_res, out_norm, rstd,
                                                   num_tokens, d, eps, inv_d);
    };
    if (num_vecs <= 8) {
      launch_sw.template operator()<8>();
      return;
    }
    if (num_vecs <= 16) {
      launch_sw.template operator()<16>();
      return;
    }
    if (num_vecs <= 32) {
      launch_sw.template operator()<32>();
      return;
    }
    auto launch_blk = [&]<int kMaxIters>() {
      const int grid =
          static_cast<int>(std::min(num_tokens, kMaxRMSNormGridBlocks));
      ResAddRMSNormFwdBlockVecKernel<kVec, kMaxIters>
          <<<grid, kRMSNormBlockSize, 0, stream>>>(residual, hidden, weight,
                                                   out_res, out_norm, rstd,
                                                   num_tokens, d, eps, inv_d);
    };
    if (num_vecs <= kRMSNormBlockSize) {
      launch_blk.template operator()<1>();
      return;
    }
    if (num_vecs <= kRMSNormBlockSize * 2) {
      launch_blk.template operator()<2>();
      return;
    }
    launch_blk.template operator()<4>();
    return;
  }

  const int grid =
      static_cast<int>(std::min(num_tokens, kMaxRMSNormGridBlocks));
  ResAddRMSNormFwdGeneralKernel<<<grid, kRMSNormBlockSize, 0, stream>>>(
      residual, hidden, weight, out_res, out_norm, rstd, num_tokens, embed_dim,
      eps, inv_d);
}

template <int kWidth, int kVec, bool kHasAux, typename Tx, typename Ty,
          typename TAux, typename TGo = Ty>
__global__ void ResAddRMSNormBwdSubWarpPersistentKernel(
    const Tx *__restrict__ out_res, const Ty *__restrict__ weight,
    const float *__restrict__ rstd_in, const TGo *__restrict__ grad_norm,
    const Ty *grad_res, Ty *grad_res_total, TAux *__restrict__ grad_aux,
    float *__restrict__ partial_gw, int64_t num_tokens, int embed_dim,
    float inv_d) {
  constexpr int kRowsPerBlock = kRMSNormBlockSize / kWidth;
  constexpr int kMaxCols = kWidth * kVec;
  __shared__ float smem_gw[kRowsPerBlock][kMaxCols];

  const int tid = threadIdx.x;
  const int sub_id = tid / kWidth;
  const int lane = tid % kWidth;
  const int col = lane * kVec;
  const bool valid_col = col < embed_dim;

  float w_reg[kVec];
  float gw_acc[kVec];
  if (valid_col) {
    LoadFloatVec<Ty, kVec>(weight + col, w_reg);
  }
#pragma unroll
  for (int j = 0; j < kVec; ++j) {
    gw_acc[j] = 0.0f;
  }

  for (int64_t base_row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       base_row < num_tokens;
       base_row += static_cast<int64_t>(gridDim.x) * kRowsPerBlock) {
    const int64_t row = base_row + sub_id;
    const bool valid_row = row < num_tokens;
    float x_reg[kVec];
    float g_reg[kVec];
    float dot = 0.0f;
    float rs = 0.0f;
    if (valid_row) {
      rs = rstd_in[row];
      if (valid_col) {
        const int64_t off = row * static_cast<int64_t>(embed_dim) + col;
        LoadFloatVec<Tx, kVec>(out_res + off, x_reg);
        LoadFloatVec<TGo, kVec>(grad_norm + off, g_reg);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          dot += g_reg[j] * w_reg[j] * x_reg[j];
        }
      }
    }

    const float total_dot = SubWarpAllReduceSum<kWidth>(dot);
    if (valid_row && valid_col) {
      const int64_t off = row * static_cast<int64_t>(embed_dim) + col;
      const float coeff = total_dot * rs * rs * rs * inv_d;
      float gr_reg[kVec];
      if (grad_res != nullptr) {
        LoadFloatVec<Ty, kVec>(grad_res + off, gr_reg);
      }
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const float g = g_reg[j];
        gw_acc[j] += g * x_reg[j] * rs;
        float dx = rs * g * w_reg[j] - coeff * x_reg[j];
        if (grad_res != nullptr) {
          dx += gr_reg[j];
        }
        g_reg[j] = dx;
      }
      StoreFloatVec<Ty, kVec>(grad_res_total + off, g_reg);
      if constexpr (kHasAux) {
        StoreFloatVec<TAux, kVec>(grad_aux + off, g_reg);
      }
    }
  }

  if (valid_col) {
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      smem_gw[sub_id][col + j] = gw_acc[j];
    }
  }
  __syncthreads();

  for (int c = tid; c < embed_dim; c += kRMSNormBlockSize) {
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
      sum += smem_gw[r][c];
    }
    partial_gw[static_cast<size_t>(blockIdx.x) * embed_dim + c] = sum;
  }
}

template <int kVec, int kMaxIters, bool kHasAux, typename Tx, typename Ty,
          typename TAux, typename TGo = Ty>
__global__ void ResAddRMSNormBwdBlockPersistentKernel(
    const Tx *__restrict__ out_res, const Ty *__restrict__ weight,
    const float *__restrict__ rstd_in, const TGo *__restrict__ grad_norm,
    const Ty *grad_res, Ty *grad_res_total, TAux *__restrict__ grad_aux,
    float *__restrict__ partial_gw, int64_t num_tokens, int embed_dim,
    float inv_d) {
  __shared__ float reduce_smem[kRMSNormBlockSize / 32];
  __shared__ float shared_dot;

  const int tid = threadIdx.x;
  float w_reg[kMaxIters][kVec];
  float gw_acc[kMaxIters][kVec];
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int col = (it * kRMSNormBlockSize + tid) * kVec;
    if (col < embed_dim) {
      LoadFloatVec<Ty, kVec>(weight + col, w_reg[it]);
    }
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      gw_acc[it][j] = 0.0f;
    }
  }

  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t row_off = row * static_cast<int64_t>(embed_dim);
    const float rs = rstd_in[row];
    float x_reg[kMaxIters][kVec];
    float g_reg[kMaxIters][kVec];
    float dot = 0.0f;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kRMSNormBlockSize + tid) * kVec;
      if (col < embed_dim) {
        LoadFloatVec<Tx, kVec>(out_res + row_off + col, x_reg[it]);
        LoadFloatVec<TGo, kVec>(grad_norm + row_off + col, g_reg[it]);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          dot += g_reg[it][j] * w_reg[it][j] * x_reg[it][j];
        }
      }
    }

    const float total_dot =
        BlockReduceSum<kRMSNormBlockSize>(dot, reduce_smem, tid);
    if (tid == 0) {
      shared_dot = total_dot;
    }
    __syncthreads();

    const float coeff = shared_dot * rs * rs * rs * inv_d;
#pragma unroll
    for (int it = 0; it < kMaxIters; ++it) {
      const int col = (it * kRMSNormBlockSize + tid) * kVec;
      if (col < embed_dim) {
        float gr_reg[kVec];
        if (grad_res != nullptr) {
          LoadFloatVec<Ty, kVec>(grad_res + row_off + col, gr_reg);
        }
        float gx_reg[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          float dx = rs * g_reg[it][j] * w_reg[it][j] - coeff * x_reg[it][j];
          if (grad_res != nullptr) {
            dx += gr_reg[j];
          }
          gx_reg[j] = dx;
          gw_acc[it][j] += g_reg[it][j] * x_reg[it][j] * rs;
        }
        StoreFloatVec<Ty, kVec>(grad_res_total + row_off + col, gx_reg);
        if constexpr (kHasAux) {
          StoreFloatVec<TAux, kVec>(grad_aux + row_off + col, gx_reg);
        }
      }
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }

  float *pgw_row = partial_gw + static_cast<size_t>(blockIdx.x) * embed_dim;
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int col = (it * kRMSNormBlockSize + tid) * kVec;
    if (col < embed_dim) {
      StoreFloatVec<float, kVec>(pgw_row + col, gw_acc[it]);
    }
  }
}

template <bool kHasAux, typename Tx, typename Ty, typename TAux,
          typename TGo = Ty>
__global__ void ResAddRMSNormBwdInputGeneralKernel(
    const Tx *__restrict__ out_res, const Ty *__restrict__ weight,
    const float *__restrict__ rstd_in, const TGo *__restrict__ grad_norm,
    const Ty *grad_res, Ty *grad_res_total, TAux *__restrict__ grad_aux,
    int64_t num_tokens, int64_t embed_dim, float inv_d) {
  __shared__ float reduce_smem[kRMSNormBlockSize / 32];
  __shared__ float shared_dot;

  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < num_tokens; row += gridDim.x) {
    const int64_t row_off = row * embed_dim;
    const float rs = rstd_in[row];
    float dot = 0.0f;
    for (int64_t col = tid; col < embed_dim; col += kRMSNormBlockSize) {
      dot += Cast<float>(grad_norm[row_off + col]) * Cast<float>(weight[col]) *
             Cast<float>(out_res[row_off + col]);
    }
    const float total_dot =
        BlockReduceSum<kRMSNormBlockSize>(dot, reduce_smem, tid);
    if (tid == 0) {
      shared_dot = total_dot;
    }
    __syncthreads();

    const float coeff = shared_dot * rs * rs * rs * inv_d;
    for (int64_t col = tid; col < embed_dim; col += kRMSNormBlockSize) {
      float dx = rs * Cast<float>(grad_norm[row_off + col]) *
                     Cast<float>(weight[col]) -
                 coeff * Cast<float>(out_res[row_off + col]);
      if (grad_res != nullptr) {
        dx += Cast<float>(grad_res[row_off + col]);
      }
      grad_res_total[row_off + col] = Cast<Ty>(dx);
      if constexpr (kHasAux) {
        grad_aux[row_off + col] = Cast<TAux>(dx);
      }
    }
    if (row + static_cast<int64_t>(gridDim.x) < num_tokens) {
      __syncthreads();
    }
  }
}

template <bool kHasAux, typename Tx, typename Ty, typename TAux,
          typename TGo = Ty>
void LaunchResAddRMSNormBackward(const Tx *out_res, const Ty *weight,
                                 const float *rstd, const TGo *grad_norm,
                                 const Ty *grad_res, Ty *grad_res_total,
                                 Ty *grad_weight, TAux *grad_aux,
                                 int64_t num_tokens, int64_t embed_dim,
                                 Device device, cudaStream_t stream) {
  const float inv_d = 1.0f / static_cast<float>(embed_dim);
  auto try_vec = [&]<int kVec>() -> bool {
    constexpr size_t kXAlign =
        std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Tx));
    constexpr size_t kYAlign =
        std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(Ty));
    constexpr size_t kGoAlign =
        std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(TGo));
    constexpr size_t kAAlign =
        std::min<size_t>(16, static_cast<size_t>(kVec) * sizeof(TAux));
    const bool vec_ok =
        (embed_dim % kVec == 0) && embed_dim <= kRMSNormBlockSize * 4 * kVec &&
        PtrAlignedTo(out_res, kXAlign) && PtrAlignedTo(weight, kYAlign) &&
        PtrAlignedTo(grad_norm, kGoAlign) &&
        PtrAlignedTo(grad_res_total, kYAlign) &&
        (grad_res == nullptr || PtrAlignedTo(grad_res, kYAlign)) &&
        (!kHasAux || PtrAlignedTo(grad_aux, kAAlign));
    if (!vec_ok) {
      return false;
    }
    const int d = static_cast<int>(embed_dim);
    const int num_vecs = d / kVec;
    auto launch_sw = [&]<int kWidth>() {
      constexpr int kRowsPerBlock = kRMSNormBlockSize / kWidth;
      const int num_parts = static_cast<int>(std::max<int64_t>(
          1, std::min(CEIL_DIV(num_tokens, static_cast<int64_t>(kRowsPerBlock)),
                      static_cast<int64_t>(
                          GetMaxRMSNormBwdBlocks(device.index(), embed_dim)))));
      ScopedRMSNormPartialScratch partial(
          device, stream,
          static_cast<size_t>(num_parts) * static_cast<size_t>(embed_dim));
      float *partial_ptr = partial.data();
      ResAddRMSNormBwdSubWarpPersistentKernel<kWidth, kVec, kHasAux, Tx, Ty,
                                              TAux, TGo>
          <<<num_parts, kRMSNormBlockSize, 0, stream>>>(
              out_res, weight, rstd, grad_norm, grad_res, grad_res_total,
              grad_aux, partial_ptr, num_tokens, d, inv_d);
      LaunchRMSNormReducePartialGradWeight(partial_ptr, grad_weight, num_parts,
                                           d, stream);
    };
    if (num_vecs <= 8) {
      launch_sw.template operator()<8>();
      return true;
    }
    if (num_vecs <= 16) {
      launch_sw.template operator()<16>();
      return true;
    }
    if (num_vecs <= 32) {
      launch_sw.template operator()<32>();
      return true;
    }
    auto launch_blk = [&]<int kMaxIters>() {
      const int num_parts = static_cast<int>(std::max<int64_t>(
          1, std::min(num_tokens, static_cast<int64_t>(GetMaxRMSNormBwdBlocks(
                                      device.index(), embed_dim)))));
      ScopedRMSNormPartialScratch partial(
          device, stream,
          static_cast<size_t>(num_parts) * static_cast<size_t>(embed_dim));
      float *partial_ptr = partial.data();
      ResAddRMSNormBwdBlockPersistentKernel<kVec, kMaxIters, kHasAux, Tx, Ty,
                                            TAux, TGo>
          <<<num_parts, kRMSNormBlockSize, 0, stream>>>(
              out_res, weight, rstd, grad_norm, grad_res, grad_res_total,
              grad_aux, partial_ptr, num_tokens, d, inv_d);
      LaunchRMSNormReducePartialGradWeight(partial_ptr, grad_weight, num_parts,
                                           d, stream);
    };
    if (num_vecs <= kRMSNormBlockSize) {
      launch_blk.template operator()<1>();
      return true;
    }
    if (num_vecs <= kRMSNormBlockSize * 2) {
      launch_blk.template operator()<2>();
      return true;
    }
    launch_blk.template operator()<4>();
    return true;
  };

  if constexpr (!std::is_same_v<TGo, Ty>) {
    if (embed_dim >= kRMSNormBlockSize * 8 &&
        try_vec.template operator()<8>()) {
      return;
    }
    if (try_vec.template operator()<4>()) {
      return;
    }
  } else if constexpr (std::is_same_v<Tx, float> && std::is_same_v<Ty, float>) {
    if (try_vec.template operator()<4>()) {
      return;
    }
  } else {
    if (try_vec.template operator()<8>()) {
      return;
    }
  }

  const int in_grid =
      static_cast<int>(std::min(num_tokens, kMaxRMSNormGridBlocks));
  ResAddRMSNormBwdInputGeneralKernel<kHasAux, Tx, Ty, TAux, TGo>
      <<<in_grid, kRMSNormBlockSize, 0, stream>>>(
          out_res, weight, rstd, grad_norm, grad_res, grad_res_total, grad_aux,
          num_tokens, embed_dim, inv_d);
  const OuterStrideMeta contig_meta = BuildOuterMeta({num_tokens}, {embed_dim});
  const int w_grid =
      static_cast<int>(std::min(embed_dim, kMaxRMSNormGridBlocks));
  RMSNormBwdWeightGeneralKernel<Tx, Ty, TGo>
      <<<w_grid, kRMSNormBlockSize, 0, stream>>>(
          out_res, rstd, grad_norm, grad_weight, num_tokens, embed_dim,
          contig_meta, contig_meta);
}

template <typename Fn>
bool TryDispatchResAddNormFwd(DataType r_dt, DataType h_dt, DataType w_dt,
                              DataType y_dt, Fn &&fn) {
  constexpr auto kF32 = DataType::kFLOAT32;
  constexpr auto kBF16 = DataType::kBFLOAT16;
  constexpr auto kFP16 = DataType::kFLOAT16;
  if (r_dt == kF32 && h_dt == kF32 && w_dt == kF32 && y_dt == kF32) {
    fn.template operator()<float, float, float, float, float>();
    return true;
  }
  if (r_dt == kBF16 && h_dt == kBF16 && w_dt == kBF16 && y_dt == kBF16) {
    fn.template operator()<nv_bfloat16, nv_bfloat16, nv_bfloat16, nv_bfloat16,
                           nv_bfloat16>();
    return true;
  }
  if (r_dt == kFP16 && h_dt == kFP16 && w_dt == kFP16 && y_dt == kFP16) {
    fn.template operator()<half, half, half, half, half>();
    return true;
  }
  if (w_dt == kF32) {
    if (r_dt == kF32 && h_dt == kF32 && y_dt == kBF16) {
      fn.template operator()<float, float, float, float, nv_bfloat16>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kF32 && y_dt == kFP16) {
      fn.template operator()<float, float, float, float, half>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kBF16 && y_dt == kF32) {
      fn.template operator()<float, nv_bfloat16, float, float, float>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kBF16 && y_dt == kBF16) {
      fn.template operator()<float, nv_bfloat16, float, float, nv_bfloat16>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kFP16 && y_dt == kF32) {
      fn.template operator()<float, half, float, float, float>();
      return true;
    }
    if (r_dt == kF32 && h_dt == kFP16 && y_dt == kFP16) {
      fn.template operator()<float, half, float, float, half>();
      return true;
    }
    if (r_dt == kBF16 && h_dt == kBF16 && y_dt == kF32) {
      fn.template
      operator()<nv_bfloat16, nv_bfloat16, nv_bfloat16, float, float>();
      return true;
    }
    if (r_dt == kBF16 && h_dt == kBF16 && y_dt == kBF16) {
      fn.template
      operator()<nv_bfloat16, nv_bfloat16, nv_bfloat16, float, nv_bfloat16>();
      return true;
    }
    if (r_dt == kFP16 && h_dt == kFP16 && y_dt == kF32) {
      fn.template operator()<half, half, half, float, float>();
      return true;
    }
    if (r_dt == kFP16 && h_dt == kFP16 && y_dt == kFP16) {
      fn.template operator()<half, half, half, float, half>();
      return true;
    }
  }
  return false;
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> RMSNormForwardImpl(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const float eps, std::optional<DataType> requested_out_dtype) {
  const auto &dims = input->Dims();
  CHECK_GE(dims.size(), 1U);
  const int64_t embed_dim = dims.back();
  CHECK_EQ(weight->Dims().size(), 1U);
  CHECK_EQ(embed_dim, weight->Dims()[0]);

  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());

  const DataType promoted = PromoteDataTypes(input->Dtype(), weight->Dtype());
  const DataType out_dtype = promoted;
  const DataType target_dtype = requested_out_dtype.value_or(promoted);
  const Device device = input->GetDevice();

  const bool direct_narrow = target_dtype != promoted &&
                             promoted == DataType::kFLOAT32 &&
                             (target_dtype == DataType::kBFLOAT16 ||
                              target_dtype == DataType::kFLOAT16);
  const DataType kernel_out_dtype = direct_narrow ? target_dtype : promoted;
  auto output = std::make_shared<Tensor>(dims, kernel_out_dtype, device);
  auto rstd = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device);
  if (num_tokens == 0 || embed_dim == 0) {
    if (output->Dtype() != target_dtype) {
      output = std::make_shared<Tensor>(dims, target_dtype, device);
    }
    return {output, rstd};
  }

  auto in_ref = input;
  if (in_ref->Dtype() == DataType::kFLOAT16 &&
      weight->Dtype() == DataType::kBFLOAT16) {
    in_ref = std::make_shared<Tensor>(in_ref->To(out_dtype));
  } else if (in_ref->Dtype() == DataType::kBFLOAT16 &&
             weight->Dtype() == DataType::kFLOAT16) {
    in_ref = std::make_shared<Tensor>(in_ref->To(out_dtype));
  }
  if (embed_dim > 1 && in_ref->Strides().back() != 1) {
    in_ref = in_ref->EnsureContiguous("RMSNormForward",
                                      FallbackReason::kInnerDimNonContiguous);
  }
  auto w_ref = weight;
  if (w_ref->Dtype() != out_dtype) {
    w_ref = std::make_shared<Tensor>(w_ref->To(out_dtype));
  }
  if (embed_dim > 1 && w_ref->Strides()[0] != 1) {
    w_ref = w_ref->EnsureContiguous("RMSNormForward",
                                    FallbackReason::kInnerDimNonContiguous);
  }

  const bool is_contig = in_ref->IsContiguous();
  std::vector<int64_t> coalesced_dims;
  std::vector<int64_t> coalesced_strides;
  if (!is_contig) {
    std::vector<int64_t> in_outer_strides(in_ref->Strides().begin(),
                                          in_ref->Strides().end() - 1);
    auto coalesced = CoalesceDimensions(outer_dims, {in_outer_strides});
    if (coalesced.dims.size() > static_cast<size_t>(kMaxRMSNormOuterDims)) {
      in_ref = in_ref->EnsureContiguous("RMSNormForward",
                                        FallbackReason::kUnsupportedRank);
    } else {
      coalesced_dims = std::move(coalesced.dims);
      coalesced_strides = std::move(coalesced.strides_list[0]);
    }
  }
  const bool final_contig = in_ref->IsContiguous();
  if (final_contig && !outer_dims.empty()) {
    coalesced_dims = {num_tokens};
    coalesced_strides = {embed_dim};
  }

  const cudaStream_t stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (direct_narrow) {
    auto launch_narrow = [&]<typename Ty>() {
      DispatchRMSNormDtypes(
          in_ref->Dtype(), DataType::kFLOAT32,
          [&]<typename Tx, typename Tw>() {
            LaunchRMSNormForward<Tx, Tw, Ty>(
                static_cast<const Tx *>(in_ref->DataPtr()),
                static_cast<const Tw *>(w_ref->DataPtr()),
                static_cast<float *>(rstd->DataPtr()),
                static_cast<Ty *>(output->DataPtr()), num_tokens, embed_dim,
                eps, final_contig, coalesced_dims, coalesced_strides, stream);
          },
          "CUDA RMSNormForwardWithDtype");
    };
    if (target_dtype == DataType::kBFLOAT16) {
      launch_narrow.template operator()<nv_bfloat16>();
    } else {
      launch_narrow.template operator()<half>();
    }
  } else {
    DispatchRMSNormDtypes(
        in_ref->Dtype(), promoted,
        [&]<typename Tx, typename Ty>() {
          LaunchRMSNormForward<Tx, Ty, Ty>(
              static_cast<const Tx *>(in_ref->DataPtr()),
              static_cast<const Ty *>(w_ref->DataPtr()),
              static_cast<float *>(rstd->DataPtr()),
              static_cast<Ty *>(output->DataPtr()), num_tokens, embed_dim, eps,
              final_contig, coalesced_dims, coalesced_strides, stream);
        },
        "CUDA RMSNormForward");
    if (output->Dtype() != target_dtype) {
      output = std::make_shared<Tensor>(output->To(target_dtype));
    }
  }
  return {output, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> RMSNormForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const float eps) {
  return RMSNormForwardImpl(input, weight, eps, std::nullopt);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
RMSNormForwardWithDtype(const std::shared_ptr<Tensor> &input,
                        const std::shared_ptr<Tensor> &weight, const float eps,
                        const DataType out_dtype) {
  return RMSNormForwardImpl(input, weight, eps, out_dtype);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> RMSNormBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &rstd,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &dims = input->Dims();
  CHECK_GE(dims.size(), 1U);
  const int64_t embed_dim = dims.back();
  CHECK_EQ(weight->Dims().size(), 1U);
  CHECK_EQ(embed_dim, weight->Dims()[0]);
  CHECK(rstd->Dtype() == DataType::kFLOAT32);

  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());

  const DataType out_dtype = PromoteDataTypes(
      input->Dtype(), PromoteDataTypes(weight->Dtype(), grad_output->Dtype()));
  const Device device = grad_output->GetDevice();

  auto grad_input = std::make_shared<Tensor>(dims, out_dtype, device);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), out_dtype, device);
  if (num_tokens == 0 || embed_dim == 0) {
    grad_weight->Fill(0);
    return {grad_input, grad_weight};
  }

  auto in_ref = input;
  if (in_ref->Dtype() != out_dtype && out_dtype != DataType::kFLOAT32) {
    in_ref = std::make_shared<Tensor>(in_ref->To(out_dtype));
  }
  if (embed_dim > 1 && in_ref->Strides().back() != 1) {
    in_ref = in_ref->EnsureContiguous("RMSNormBackward",
                                      FallbackReason::kInnerDimNonContiguous);
  }
  auto go_ref = grad_output;
  if (go_ref->Dtype() != out_dtype) {
    go_ref = std::make_shared<Tensor>(go_ref->To(out_dtype));
  }
  if (embed_dim > 1 && go_ref->Strides().back() != 1) {
    go_ref = go_ref->EnsureContiguous("RMSNormBackward",
                                      FallbackReason::kInnerDimNonContiguous);
  }
  auto w_ref = weight;
  if (w_ref->Dtype() != out_dtype) {
    w_ref = std::make_shared<Tensor>(w_ref->To(out_dtype));
  }
  if (embed_dim > 1 && w_ref->Strides()[0] != 1) {
    w_ref = w_ref->EnsureContiguous("RMSNormBackward",
                                    FallbackReason::kInnerDimNonContiguous);
  }
  auto rstd_ref =
      rstd->EnsureContiguous("RMSNormBackward", FallbackReason::kUnadaptedOp);

  std::vector<int64_t> coalesced_dims;
  std::vector<int64_t> in_coalesced_strides;
  std::vector<int64_t> go_coalesced_strides;
  if (!in_ref->IsContiguous() || !go_ref->IsContiguous()) {
    std::vector<int64_t> in_outer_strides(in_ref->Strides().begin(),
                                          in_ref->Strides().end() - 1);
    std::vector<int64_t> go_outer_strides(go_ref->Strides().begin(),
                                          go_ref->Strides().end() - 1);
    auto coalesced =
        CoalesceDimensions(outer_dims, {in_outer_strides, go_outer_strides});
    if (coalesced.dims.size() > static_cast<size_t>(kMaxRMSNormOuterDims)) {
      in_ref = in_ref->EnsureContiguous("RMSNormBackward",
                                        FallbackReason::kUnsupportedRank);
      go_ref = go_ref->EnsureContiguous("RMSNormBackward",
                                        FallbackReason::kUnsupportedRank);
    } else {
      coalesced_dims = std::move(coalesced.dims);
      in_coalesced_strides = std::move(coalesced.strides_list[0]);
      go_coalesced_strides = std::move(coalesced.strides_list[1]);
    }
  }
  const bool in_contig = in_ref->IsContiguous();
  const bool go_contig = go_ref->IsContiguous();
  if (in_contig && go_contig && !outer_dims.empty()) {
    coalesced_dims = {num_tokens};
    in_coalesced_strides = {embed_dim};
    go_coalesced_strides = {embed_dim};
  }

  const cudaStream_t stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  DispatchRMSNormDtypes(
      in_ref->Dtype(), out_dtype,
      [&]<typename Tx, typename Ty>() {
        LaunchRMSNormBackward<Tx, Ty>(
            static_cast<const Tx *>(in_ref->DataPtr()),
            static_cast<const Ty *>(w_ref->DataPtr()),
            static_cast<const float *>(rstd_ref->DataPtr()),
            static_cast<const Ty *>(go_ref->DataPtr()),
            static_cast<Ty *>(grad_input->DataPtr()),
            static_cast<Ty *>(grad_weight->DataPtr()), num_tokens, embed_dim,
            in_contig, go_contig, coalesced_dims, in_coalesced_strides,
            go_coalesced_strides, device, stream);
      },
      "CUDA RMSNormBackward");
  return {grad_input, grad_weight};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
ResidualAddRMSNormForward(const std::shared_ptr<Tensor> &residual,
                          const std::shared_ptr<Tensor> &hidden,
                          const std::shared_ptr<Tensor> &weight,
                          const float eps, const DataType out_dtype) {
  const auto &dims = residual->Dims();
  CHECK_GE(dims.size(), 1U);
  CHECK(dims == hidden->Dims());
  const int64_t embed_dim = dims.back();
  CHECK_EQ(weight->Dims().size(), 1U);
  CHECK_EQ(embed_dim, weight->Dims()[0]);

  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());

  const DataType res_dtype =
      PromoteDataTypes(residual->Dtype(), hidden->Dtype());
  const Device device = residual->GetDevice();
  auto out_res = std::make_shared<Tensor>(dims, res_dtype, device);
  auto out_norm = std::make_shared<Tensor>(dims, out_dtype, device);
  auto rstd = std::make_shared<Tensor>(outer_dims, DataType::kFLOAT32, device);
  if (num_tokens == 0 || embed_dim == 0) {
    return {out_res, out_norm, rstd};
  }

  auto r_ref = residual->EnsureContiguous("ResidualAddRMSNormForward",
                                          FallbackReason::kUnadaptedOp);
  auto h_ref = hidden->EnsureContiguous("ResidualAddRMSNormForward",
                                        FallbackReason::kUnadaptedOp);
  auto w_ref = weight->EnsureContiguous("ResidualAddRMSNormForward",
                                        FallbackReason::kUnadaptedOp);
  if ((r_ref->Dtype() == DataType::kFLOAT16 &&
       h_ref->Dtype() == DataType::kBFLOAT16) ||
      (r_ref->Dtype() == DataType::kBFLOAT16 &&
       h_ref->Dtype() == DataType::kFLOAT16)) {
    r_ref = std::make_shared<Tensor>(r_ref->To(DataType::kFLOAT32));
    h_ref = std::make_shared<Tensor>(h_ref->To(DataType::kFLOAT32));
  } else if (r_ref->Dtype() != DataType::kFLOAT32 &&
             h_ref->Dtype() == DataType::kFLOAT32) {
    std::swap(r_ref, h_ref);
  }
  const DataType promoted = PromoteDataTypes(res_dtype, w_ref->Dtype());
  if (w_ref->Dtype() != promoted) {
    w_ref = std::make_shared<Tensor>(w_ref->To(promoted));
  }

  const cudaStream_t stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto launch = [&](const std::shared_ptr<Tensor> &rr,
                    const std::shared_ptr<Tensor> &hh,
                    const std::shared_ptr<Tensor> &ww,
                    const std::shared_ptr<Tensor> &yy) {
    return TryDispatchResAddNormFwd(
        rr->Dtype(), hh->Dtype(), ww->Dtype(), yy->Dtype(),
        [&]<typename TRes, typename THid, typename TResOut, typename Tw,
            typename Ty>() {
          LaunchResAddRMSNormForward<TRes, THid, TResOut, Tw, Ty>(
              static_cast<const TRes *>(rr->DataPtr()),
              static_cast<const THid *>(hh->DataPtr()),
              static_cast<const Tw *>(ww->DataPtr()),
              static_cast<TResOut *>(out_res->DataPtr()),
              static_cast<Ty *>(yy->DataPtr()),
              static_cast<float *>(rstd->DataPtr()), num_tokens, embed_dim, eps,
              stream);
        });
  };

  if (!launch(r_ref, h_ref, w_ref, out_norm)) {
    auto w_f32 = w_ref->Dtype() == DataType::kFLOAT32
                     ? w_ref
                     : std::make_shared<Tensor>(w_ref->To(DataType::kFLOAT32));
    auto y_f32 = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
    CHECK(launch(r_ref, h_ref, w_f32, y_f32))
        << "CUDA ResidualAddRMSNormForward: unsupported dtype combination";
    out_norm = std::make_shared<Tensor>(y_f32->To(out_dtype));
  }
  return {out_res, out_norm, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
ResidualAddRMSNormBackward(const std::shared_ptr<Tensor> &out_res,
                           const std::shared_ptr<Tensor> &weight,
                           const std::shared_ptr<Tensor> &rstd,
                           const std::shared_ptr<Tensor> &grad_norm,
                           const std::shared_ptr<Tensor> &grad_res,
                           const bool emit_aux_cast,
                           const DataType aux_cast_dtype,
                           const bool allow_inplace) {
  const auto &dims = out_res->Dims();
  CHECK_GE(dims.size(), 1U);
  const int64_t embed_dim = dims.back();
  CHECK_EQ(weight->Dims().size(), 1U);
  CHECK_EQ(embed_dim, weight->Dims()[0]);
  CHECK(rstd->Dtype() == DataType::kFLOAT32);

  std::vector<int64_t> outer_dims(dims.begin(), dims.end() - 1);
  const int64_t num_tokens = std::accumulate(
      outer_dims.begin(), outer_dims.end(), int64_t{1}, std::multiplies<>());

  DataType res_grad_dtype = PromoteDataTypes(
      out_res->Dtype(), PromoteDataTypes(weight->Dtype(), grad_norm->Dtype()));
  if (grad_res) {
    res_grad_dtype = PromoteDataTypes(res_grad_dtype, grad_res->Dtype());
  }
  const Device device = grad_norm->GetDevice();

  std::shared_ptr<Tensor> gr_ref;
  if (grad_res) {
    gr_ref = grad_res->EnsureContiguous("ResidualAddRMSNormBackward",
                                        FallbackReason::kUnadaptedOp);
    if (gr_ref->Dtype() != res_grad_dtype) {
      gr_ref = std::make_shared<Tensor>(gr_ref->To(res_grad_dtype));
    }
  }
  const bool can_inplace =
      allow_inplace && grad_res && gr_ref.get() == grad_res.get() &&
      gr_ref->Dtype() == res_grad_dtype && gr_ref->IsContiguous();
  auto grad_res_total =
      can_inplace ? gr_ref
                  : std::make_shared<Tensor>(dims, res_grad_dtype, device);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), res_grad_dtype, device);
  const bool want_aux = emit_aux_cast &&
                        (aux_cast_dtype == DataType::kBFLOAT16 ||
                         aux_cast_dtype == DataType::kFLOAT16) &&
                        aux_cast_dtype != res_grad_dtype;
  const bool fuse_aux = want_aux && res_grad_dtype == DataType::kFLOAT32;
  std::shared_ptr<Tensor> grad_aux =
      fuse_aux ? std::make_shared<Tensor>(dims, aux_cast_dtype, device)
               : nullptr;

  if (num_tokens == 0 || embed_dim == 0) {
    grad_weight->Fill(0);
    if (want_aux && !grad_aux) {
      grad_aux = std::make_shared<Tensor>(dims, aux_cast_dtype, device);
    }
    return {grad_res_total, grad_weight, grad_aux};
  }

  auto in_ref = out_res->EnsureContiguous("ResidualAddRMSNormBackward",
                                          FallbackReason::kUnadaptedOp);
  if (in_ref->Dtype() != res_grad_dtype &&
      res_grad_dtype != DataType::kFLOAT32) {
    in_ref = std::make_shared<Tensor>(in_ref->To(res_grad_dtype));
  }
  auto go_ref = grad_norm->EnsureContiguous("ResidualAddRMSNormBackward",
                                            FallbackReason::kUnadaptedOp);
  const bool direct_go = (go_ref->Dtype() != res_grad_dtype) &&
                         res_grad_dtype == DataType::kFLOAT32 &&
                         (go_ref->Dtype() == DataType::kBFLOAT16 ||
                          go_ref->Dtype() == DataType::kFLOAT16);
  if (go_ref->Dtype() != res_grad_dtype && !direct_go) {
    go_ref = std::make_shared<Tensor>(go_ref->To(res_grad_dtype));
  }
  auto w_ref = weight->EnsureContiguous("ResidualAddRMSNormBackward",
                                        FallbackReason::kUnadaptedOp);
  if (w_ref->Dtype() != res_grad_dtype) {
    w_ref = std::make_shared<Tensor>(w_ref->To(res_grad_dtype));
  }
  auto rstd_ref = rstd->EnsureContiguous("ResidualAddRMSNormBackward",
                                         FallbackReason::kUnadaptedOp);

  const cudaStream_t stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  DispatchRMSNormDtypes(
      in_ref->Dtype(), res_grad_dtype,
      [&]<typename Tx, typename Ty>() {
        const auto *in_ptr = static_cast<const Tx *>(in_ref->DataPtr());
        const auto *w_ptr = static_cast<const Ty *>(w_ref->DataPtr());
        const auto *rs_ptr = static_cast<const float *>(rstd_ref->DataPtr());
        const auto *gr_ptr =
            gr_ref ? static_cast<const Ty *>(gr_ref->DataPtr()) : nullptr;
        auto *gt_ptr = static_cast<Ty *>(grad_res_total->DataPtr());
        auto *gw_ptr = static_cast<Ty *>(grad_weight->DataPtr());
        auto dispatch_go = [&]<typename TGo>() {
          const auto *go_ptr = static_cast<const TGo *>(go_ref->DataPtr());
          if (fuse_aux) {
            if (aux_cast_dtype == DataType::kBFLOAT16) {
              LaunchResAddRMSNormBackward<true, Tx, Ty, nv_bfloat16, TGo>(
                  in_ptr, w_ptr, rs_ptr, go_ptr, gr_ptr, gt_ptr, gw_ptr,
                  static_cast<nv_bfloat16 *>(grad_aux->DataPtr()), num_tokens,
                  embed_dim, device, stream);
            } else {
              LaunchResAddRMSNormBackward<true, Tx, Ty, half, TGo>(
                  in_ptr, w_ptr, rs_ptr, go_ptr, gr_ptr, gt_ptr, gw_ptr,
                  static_cast<half *>(grad_aux->DataPtr()), num_tokens,
                  embed_dim, device, stream);
            }
          } else {
            LaunchResAddRMSNormBackward<false, Tx, Ty, float, TGo>(
                in_ptr, w_ptr, rs_ptr, go_ptr, gr_ptr, gt_ptr, gw_ptr, nullptr,
                num_tokens, embed_dim, device, stream);
          }
        };
        if (direct_go && go_ref->Dtype() == DataType::kBFLOAT16) {
          dispatch_go.template operator()<nv_bfloat16>();
        } else if (direct_go && go_ref->Dtype() == DataType::kFLOAT16) {
          dispatch_go.template operator()<half>();
        } else {
          dispatch_go.template operator()<Ty>();
        }
      },
      "CUDA ResidualAddRMSNormBackward");

  if (want_aux && !grad_aux) {
    grad_aux = std::make_shared<Tensor>(grad_res_total->To(aux_cast_dtype));
  }
  return {grad_res_total, grad_weight, grad_aux};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_RMSNORM_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_RMSNORM_KERNEL(RMSNormForward)
REGISTER_CUDA_RMSNORM_KERNEL(RMSNormForwardWithDtype)
REGISTER_CUDA_RMSNORM_KERNEL(RMSNormBackward)
REGISTER_CUDA_RMSNORM_KERNEL(ResidualAddRMSNormForward)
REGISTER_CUDA_RMSNORM_KERNEL(ResidualAddRMSNormBackward)

#undef REGISTER_CUDA_RMSNORM_KERNEL
