#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <cub/warp/warp_reduce.cuh>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/fast_divmod.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using namespace infini_train::common::cuda;
constexpr int kLogicalWarpSize = 32;
static_assert(kLogicalWarpSize == 32,
              "BinaryBackwardKernel assumes a 32-lane logical warp");

// Aligned vector type for vectorized loads/stores (128-bit).
template <typename T, int N>
struct __align__(sizeof(T) * N) aligned_vector {
  T val[N];
};

// Elements per vectorized load/store: 128-bit / sizeof(T).
// float → 4, bf16/half → 8, double → 2.
template <typename T>
constexpr int kVecSize = 16 / sizeof(T);

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) % 16U) == 0U;
}

// Portable sub-warp sum reduction (works on 32-wide CUDA and 64-wide MACA).
// Every lane in the physical warp must execute this without returning early.
template <int kWidth>
__device__ __forceinline__ float SubWarpReduceSum(float val) {
  static_assert(kWidth > 0 && kWidth <= 32 && (kWidth & (kWidth - 1)) == 0,
                "kWidth must be a power of two <= 32");
  using WarpMask = decltype(__ballot_sync(~uint64_t{0}, true));
  const WarpMask full_mask = ~WarpMask{0};
#pragma unroll
  for (int offset = kWidth / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(full_mask, val, offset, kWidth);
  }
  return val;
}

// Maximum number of dimensions supported by the strided/broadcast metadata.
// Real-world tensors in this codebase top out at 4-5 dims, so 8 leaves
// comfortable headroom while keeping the struct under the 4 KB CUDA kernel
// parameter limit.
constexpr int kMaxBroadcastDims = 8;

struct UnaryStridedMeta {
  int ndim;
  int64_t dims[kMaxBroadcastDims];
  int64_t in_strides[kMaxBroadcastDims];
};

struct UnaryBackwardStridedMeta {
  int ndim;
  int64_t dims[kMaxBroadcastDims];
  int64_t g_strides[kMaxBroadcastDims];
  int64_t in_strides[kMaxBroadcastDims];
};

struct BinaryStridedMeta {
  int ndim;
  int64_t dims[kMaxBroadcastDims];
  int64_t a_strides[kMaxBroadcastDims];
  int64_t b_strides[kMaxBroadcastDims];
};

struct BinaryBackwardNoBcastStridedMeta {
  int ndim;
  int64_t dims[kMaxBroadcastDims];
  int64_t g_strides[kMaxBroadcastDims];
  int64_t in_a_strides[kMaxBroadcastDims];
  int64_t in_b_strides[kMaxBroadcastDims];
};

struct BinaryStridedFastMeta {
  int ndim;
  FastDivMod div[kMaxBroadcastDims];
  int64_t a_strides[kMaxBroadcastDims];
  int64_t b_strides[kMaxBroadcastDims];
};

struct StridedOuter1Meta {
  int ndim;
  FastDivMod div[kMaxBroadcastDims];
  int64_t strides[kMaxBroadcastDims];
};

struct BinaryBackwardNoBcastFastMeta {
  int ndim;
  FastDivMod div[kMaxBroadcastDims];
  int64_t g_strides[kMaxBroadcastDims];
  int64_t in_a_strides[kMaxBroadcastDims];
  int64_t in_b_strides[kMaxBroadcastDims];
};

inline dim3 Pick2DBlock(int64_t vec_cols) {
  int tx = 4;
  while (tx < 256 && tx < vec_cols) {
    tx <<= 1;
  }
  return dim3(tx, 256 / tx);
}

inline BinaryStridedFastMeta MakeBinaryFastMeta(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &a_strides,
    const std::vector<int64_t> &b_strides, int ndim) {
  BinaryStridedFastMeta meta{};
  meta.ndim = ndim;
  for (int d = 0; d < ndim; ++d) {
    meta.div[d] = MakeFastDivMod(static_cast<uint32_t>(dims[d]));
    meta.a_strides[d] = a_strides[d];
    meta.b_strides[d] = b_strides[d];
  }
  return meta;
}

inline BinaryBackwardNoBcastFastMeta MakeBinaryBwdNoBcastFastMeta(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &g_strides,
    const std::vector<int64_t> &a_strides,
    const std::vector<int64_t> &b_strides, int ndim) {
  BinaryBackwardNoBcastFastMeta meta{};
  meta.ndim = ndim;
  for (int d = 0; d < ndim; ++d) {
    meta.div[d] = MakeFastDivMod(static_cast<uint32_t>(dims[d]));
    meta.g_strides[d] = g_strides[d];
    meta.in_a_strides[d] = a_strides[d];
    meta.in_b_strides[d] = b_strides[d];
  }
  return meta;
}

inline StridedOuter1Meta MakeOuter1FastMeta(const std::vector<int64_t> &dims,
                                            const std::vector<int64_t> &strides,
                                            int ndim) {
  StridedOuter1Meta meta{};
  meta.ndim = ndim;
  for (int d = 0; d < ndim; ++d) {
    meta.div[d] = MakeFastDivMod(static_cast<uint32_t>(dims[d]));
    meta.strides[d] = strides[d];
  }
  return meta;
}

inline bool OuterStridesAligned(const std::vector<int64_t> &strides,
                                int outer_ndim, int align_elems) {
  for (int d = 0; d < outer_ndim; ++d) {
    if ((strides[d] % align_elems) != 0) {
      return false;
    }
  }
  return true;
}

inline bool TryGetStride2AlignedPhase(const std::shared_ptr<Tensor> &input,
                                      size_t elem_size,
                                      const std::vector<int64_t> &dims,
                                      const std::vector<int64_t> &strides,
                                      int outer_ndim, int64_t cols,
                                      int &phase) {
  const auto &storage = input->GetStorage();
  if (!storage || storage->DataPtr() == nullptr) {
    return false;
  }
  const int64_t align_elems = static_cast<int64_t>(16 / elem_size);
  int64_t max_outer_off = 0;
  for (int d = 0; d < outer_ndim; ++d) {
    if (strides[d] < 0 || (strides[d] % align_elems) != 0) {
      return false;
    }
    if (dims[d] > 1) {
      const int64_t span = (dims[d] - 1) * strides[d];
      if (span > std::numeric_limits<int64_t>::max() - max_outer_off) {
        return false;
      }
      max_outer_off += span;
    }
  }
  const uintptr_t src_addr = reinterpret_cast<uintptr_t>(input->DataPtr());
  const uintptr_t rem = src_addr % 16U;
  if (rem == 0U) {
    phase = 0;
  } else if (rem == elem_size) {
    phase = 1;
  } else {
    return false;
  }
  const uintptr_t buf_start = reinterpret_cast<uintptr_t>(storage->DataPtr());
  const uintptr_t buf_end = buf_start + storage->Size();
  const uintptr_t back_bytes = static_cast<uintptr_t>(phase) * elem_size;
  if (src_addr < buf_start || src_addr - buf_start < back_bytes) {
    return false;
  }
  const int64_t tail_elems = 2 * cols - phase;
  if (tail_elems < 0 ||
      max_outer_off > std::numeric_limits<int64_t>::max() - tail_elems) {
    return false;
  }
  const size_t fwd_bytes =
      static_cast<size_t>(max_outer_off + tail_elems) * elem_size;
  return src_addr <= buf_end && fwd_bytes <= buf_end - src_addr;
}

__device__ __forceinline__ void ComputeBinaryOffsets(
    uint32_t rem, const BinaryStridedFastMeta &meta, int64_t &a_off,
    int64_t &b_off) {
  a_off = 0;
  b_off = 0;
  if (meta.ndim == 0) {
    return;
  }
  for (int d = meta.ndim - 1; d > 0; --d) {
    uint32_t q = 0U;
    uint32_t coord = 0U;
    DivMod(meta.div[d], rem, q, coord);
    a_off += static_cast<int64_t>(coord) * meta.a_strides[d];
    b_off += static_cast<int64_t>(coord) * meta.b_strides[d];
    rem = q;
  }
  a_off += static_cast<int64_t>(rem) * meta.a_strides[0];
  b_off += static_cast<int64_t>(rem) * meta.b_strides[0];
}

__device__ __forceinline__ void ComputeBwdNoBcastOffsets(
    uint32_t rem, const BinaryBackwardNoBcastFastMeta &meta, int64_t &g_off,
    int64_t &a_off, int64_t &b_off) {
  g_off = 0;
  a_off = 0;
  b_off = 0;
  if (meta.ndim == 0) {
    return;
  }
  for (int d = meta.ndim - 1; d > 0; --d) {
    uint32_t q = 0U;
    uint32_t coord = 0U;
    DivMod(meta.div[d], rem, q, coord);
    g_off += static_cast<int64_t>(coord) * meta.g_strides[d];
    a_off += static_cast<int64_t>(coord) * meta.in_a_strides[d];
    b_off += static_cast<int64_t>(coord) * meta.in_b_strides[d];
    rem = q;
  }
  g_off += static_cast<int64_t>(rem) * meta.g_strides[0];
  a_off += static_cast<int64_t>(rem) * meta.in_a_strides[0];
  b_off += static_cast<int64_t>(rem) * meta.in_b_strides[0];
}

inline int GetCachedSmCount(int device_index) {
  constexpr int kMaxCachedDevices = 128;
  static std::atomic<int> sm_counts[kMaxCachedDevices];
  if (device_index >= 0 && device_index < kMaxCachedDevices) {
    const int cached = sm_counts[device_index].load(std::memory_order_relaxed);
    if (cached > 0) {
      return cached;
    }
    int sm_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                      device_index));
    sm_counts[device_index].store(sm_count, std::memory_order_relaxed);
    return sm_count;
  }
  int sm_count = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                    device_index));
  return sm_count;
}

// POD metadata for broadcast backward kernels. Passed by value into __global__
// kernels so the data lives in CUDA kernel parameter memory (constant cache).
struct BroadcastMeta {
  int ndim;
  int64_t dims[kMaxBroadcastDims];
  int64_t g_strides[kMaxBroadcastDims];
  int64_t in_a_strides[kMaxBroadcastDims];
  int64_t in_b_strides[kMaxBroadcastDims];
  int64_t out_a_strides[kMaxBroadcastDims];
  int64_t out_b_strides[kMaxBroadcastDims];
};

__device__ inline void CalcBackwardOffsets(
    int64_t idx, const BroadcastMeta &meta, int64_t &g_off, int64_t &in_a_off,
    int64_t &in_b_off, int64_t &out_a_off, int64_t &out_b_off) {
  int64_t rem = idx;
  g_off = 0;
  in_a_off = 0;
  in_b_off = 0;
  out_a_off = 0;
  out_b_off = 0;
  for (int d = meta.ndim - 1; d >= 0; --d) {
    const int64_t coord = rem % meta.dims[d];
    rem /= meta.dims[d];
    g_off += coord * meta.g_strides[d];
    in_a_off += coord * meta.in_a_strides[d];
    in_b_off += coord * meta.in_b_strides[d];
    out_a_off += coord * meta.out_a_strides[d];
    out_b_off += coord * meta.out_b_strides[d];
  }
}

template <typename T, typename Func>
__global__ void UnaryForwardKernel(T *output, Func fn, size_t num_elements,
                                   size_t offset, const T *input) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    output[idx] = fn(input[idx]);
  }
}

template <typename T, int VecSize, typename Func>
__global__ void UnaryForwardKernelVectorized(T *__restrict__ output, Func fn,
                                             size_t num_elements,
                                             const T *__restrict__ input) {
  using VecT = aligned_vector<T, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;
    const VecT in_vec = *reinterpret_cast<const VecT *>(input + base);
    VecT out_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out_vec.val[i] = fn(in_vec.val[i]);
    }
    *reinterpret_cast<VecT *>(output + base) = out_vec;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = fn(input[idx]);
  }
}

template <typename T, typename Func>
__global__ void UnaryForwardStridedKernel(T *__restrict__ output, Func fn,
                                          UnaryStridedMeta meta,
                                          size_t num_elements,
                                          const T *__restrict__ input) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t in_off = 0;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % meta.dims[d];
      rem /= meta.dims[d];
      in_off += coord * meta.in_strides[d];
    }
    output[idx] = fn(input[in_off]);
  }
}

inline bool ShapesEqual(const std::vector<int64_t> &a,
                        const std::vector<int64_t> &b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}

template <typename T, typename Func>
__global__ void BinaryForwardKernel(T *__restrict__ output, Func fn,
                                    BinaryStridedMeta meta,
                                    const T *__restrict__ a,
                                    const T *__restrict__ b,
                                    size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t a_offset = 0;
    int64_t b_offset = 0;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % meta.dims[d];
      rem /= meta.dims[d];
      a_offset += coord * meta.a_strides[d];
      b_offset += coord * meta.b_strides[d];
    }
    output[idx] = fn(a[a_offset], b[b_offset]);
  }
}

// Fast path: no broadcast, contiguous tensors — skip stride indexing entirely
template <typename T, typename Func>
__global__ void BinaryForwardKernelNoBroadcast(T *__restrict__ output, Func fn,
                                               const T *__restrict__ a,
                                               const T *__restrict__ b,
                                               size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = fn(a[idx], b[idx]);
  }
}

// Vectorized fast path forward: no broadcast, contiguous (128-bit load/store).
template <typename T, int VecSize, typename Func>
__global__ void BinaryForwardKernelNoBroadcastVectorized(
    T *__restrict__ output, Func fn, const T *__restrict__ a,
    const T *__restrict__ b, size_t num_elements) {
  using VecT = aligned_vector<T, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;
    const VecT a_vec = *reinterpret_cast<const VecT *>(a + base);
    const VecT b_vec = *reinterpret_cast<const VecT *>(b + base);
    VecT out_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out_vec.val[i] = fn(a_vec.val[i], b_vec.val[i]);
    }
    *reinterpret_cast<VecT *>(output + base) = out_vec;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = fn(a[idx], b[idx]);
  }
}

// 128-bit vectorized broadcast/strided binary forward when a_stride[-1] == 1.
// BMode: 0 = b scalar broadcast (b_stride[-1] == 0),
//        1 = b 128-bit vectorized (b_stride[-1] == 1, aligned),
//        2 = b strided gather (e.g., RoPE cos/sin with b_stride[-1] == 2).
template <typename T, int VecSize, int BMode, typename Func>
__global__ void BinaryForwardNDContigLastVecKernel(
    T *__restrict__ output, Func fn, int64_t outer_rows, int64_t cols,
    BinaryStridedFastMeta outer_meta, int64_t b_col_stride,
    const T *__restrict__ a, const T *__restrict__ b) {
  using VecT = aligned_vector<T, VecSize>;
  const int64_t vec_cols = cols / VecSize;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       r < outer_rows; r += row_step) {
    int64_t a_off = 0;
    int64_t b_off = 0;
    ComputeBinaryOffsets(static_cast<uint32_t>(r), outer_meta, a_off, b_off);
    const T *a_row = a + a_off;
    const T *b_row = b + b_off;
    T *out_row = output + r * cols;
    T b_scalar = T(0);
    if constexpr (BMode == 0) {
      b_scalar = b_row[0];
    } else {
      (void)b_scalar;
    }
    if constexpr (BMode != 2) {
      (void)b_col_stride;
    }
    for (int64_t vc =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vc < vec_cols; vc += col_step) {
      const int64_t c = vc * VecSize;
      const VecT a_vec = *reinterpret_cast<const VecT *>(a_row + c);
      VecT out_vec;
      if constexpr (BMode == 0) {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          out_vec.val[i] = fn(a_vec.val[i], b_scalar);
        }
      } else if constexpr (BMode == 1) {
        const VecT b_vec = *reinterpret_cast<const VecT *>(b_row + c);
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          out_vec.val[i] = fn(a_vec.val[i], b_vec.val[i]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          out_vec.val[i] = fn(a_vec.val[i], b_row[(c + i) * b_col_stride]);
        }
      }
      *reinterpret_cast<VecT *>(out_row + c) = out_vec;
    }
  }
}

template <typename T, typename Func>
__global__ void BinaryForwardFastKernel(T *__restrict__ output, Func fn,
                                        BinaryStridedFastMeta meta,
                                        const T *__restrict__ a,
                                        const T *__restrict__ b,
                                        size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    int64_t a_off = 0;
    int64_t b_off = 0;
    ComputeBinaryOffsets(static_cast<uint32_t>(idx), meta, a_off, b_off);
    output[idx] = fn(a[a_off], b[b_off]);
  }
}

// Mixed-precision FP32 binary forward (one FP32 operand, one BF16/FP16 operand)
// promoting the narrow operand in registers to avoid a standalone To(kFLOAT32)
// materialization pass.
template <typename TA, typename TB, typename Func>
__global__ void BinaryForwardMixedNoBroadcastVec4Kernel(
    float *__restrict__ output, Func fn, const TA *__restrict__ a,
    const TB *__restrict__ b, size_t num_elements) {
  constexpr int kVec = 4;
  using OutVec = aligned_vector<float, kVec>;
  using AVec = aligned_vector<TA, kVec>;
  using BVec = aligned_vector<TB, kVec>;
  const size_t num_vecs = num_elements / kVec;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * kVec;
    const AVec av = *reinterpret_cast<const AVec *>(a + base);
    const BVec bv = *reinterpret_cast<const BVec *>(b + base);
    OutVec ov;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      ov.val[i] = fn(common::cuda::Cast<float>(av.val[i]),
                     common::cuda::Cast<float>(bv.val[i]));
    }
    *reinterpret_cast<OutVec *>(output + base) = ov;
  }
  const size_t tail_start = num_vecs * kVec;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = fn(common::cuda::Cast<float>(a[idx]),
                     common::cuda::Cast<float>(b[idx]));
  }
}

template <typename TA, typename TB, typename Func>
__global__ void BinaryForwardMixedNDContigLastVec1Kernel(
    float *__restrict__ output, Func fn, int64_t outer_rows, int64_t cols,
    BinaryStridedFastMeta outer_meta, const TA *__restrict__ a,
    const TB *__restrict__ b) {
  constexpr int kVec = 4;
  using OutVec = aligned_vector<float, kVec>;
  using AVec = aligned_vector<TA, kVec>;
  using BVec = aligned_vector<TB, kVec>;
  const int64_t vec_cols = cols / kVec;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       r < outer_rows; r += row_step) {
    int64_t a_off = 0;
    int64_t b_off = 0;
    ComputeBinaryOffsets(static_cast<uint32_t>(r), outer_meta, a_off, b_off);
    const TA *a_row = a + a_off;
    const TB *b_row = b + b_off;
    float *out_row = output + r * cols;
    for (int64_t vc =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vc < vec_cols; vc += col_step) {
      const int64_t c = vc * kVec;
      const AVec av = *reinterpret_cast<const AVec *>(a_row + c);
      const BVec bv = *reinterpret_cast<const BVec *>(b_row + c);
      OutVec ov;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        ov.val[i] = fn(common::cuda::Cast<float>(av.val[i]),
                       common::cuda::Cast<float>(bv.val[i]));
      }
      *reinterpret_cast<OutVec *>(out_row + c) = ov;
    }
  }
}

template <typename Tdst>
__global__ void MulScalarBackwardCastVec8Kernel(Tdst *__restrict__ output,
                                                const float *__restrict__ input,
                                                float scalar,
                                                size_t num_elements) {
  using InVec = aligned_vector<float, 4>;
  using OutVec = aligned_vector<Tdst, 8>;
  const size_t num_vecs = num_elements / 8;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * 8;
    const InVec i0 = *reinterpret_cast<const InVec *>(input + base);
    const InVec i1 = *reinterpret_cast<const InVec *>(input + base + 4);
    OutVec ov;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ov.val[i] = common::cuda::Cast<Tdst>(Mul(i0.val[i], scalar));
      ov.val[i + 4] = common::cuda::Cast<Tdst>(Mul(i1.val[i], scalar));
    }
    *reinterpret_cast<OutVec *>(output + base) = ov;
  }
  const size_t tail_start = num_vecs * 8;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = common::cuda::Cast<Tdst>(Mul(input[idx], scalar));
  }
}

template <typename Tdst>
__global__ void MulScalarBackwardCastScalarKernel(
    Tdst *__restrict__ output, const float *__restrict__ input, float scalar,
    size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = common::cuda::Cast<Tdst>(Mul(input[idx], scalar));
  }
}

// Fast path backward: no broadcast, contiguous — skip stride indexing entirely
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcastFast(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    size_t numel, const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    const T a = inA ? inA[idx] : T(0);
    const T b = inB ? inB[idx] : T(0);
    outA[idx] = Mul<T>(grad_out[idx], fn_a(a, b));
    outB[idx] = Mul<T>(grad_out[idx], fn_b(a, b));
  }
}

// Strided fast path backward: no broadcast, strided inputs, contiguous outputs.
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardStridedNoBroadcastKernel(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    BinaryBackwardNoBcastStridedMeta meta, size_t numel,
    const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t g_off = 0;
    int64_t a_off = 0;
    int64_t b_off = 0;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % meta.dims[d];
      rem /= meta.dims[d];
      g_off += coord * meta.g_strides[d];
      a_off += coord * meta.in_a_strides[d];
      b_off += coord * meta.in_b_strides[d];
    }
    const T g = grad_out[g_off];
    const T a = inA ? inA[a_off] : T(0);
    const T b = inB ? inB[b_off] : T(0);
    outA[idx] = Mul<T>(g, fn_a(a, b));
    outB[idx] = Mul<T>(g, fn_b(a, b));
  }
}

template <typename T, int VecSize, typename FuncA, typename FuncB>
__global__ void BinaryBackwardStridedContigLastVecKernel(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    int64_t outer_rows, int64_t cols, BinaryBackwardNoBcastFastMeta outer_meta,
    const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  using VecT = aligned_vector<T, VecSize>;
  const int64_t vec_cols = cols / VecSize;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       r < outer_rows; r += row_step) {
    int64_t g_off = 0;
    int64_t a_off = 0;
    int64_t b_off = 0;
    ComputeBwdNoBcastOffsets(static_cast<uint32_t>(r), outer_meta, g_off, a_off,
                             b_off);
    const T *g_row = grad_out + g_off;
    const T *a_row = inA ? (inA + a_off) : nullptr;
    const T *b_row = inB ? (inB + b_off) : nullptr;
    T *out_a_row = outA + r * cols;
    T *out_b_row = outB + r * cols;
    for (int64_t vc =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vc < vec_cols; vc += col_step) {
      const int64_t c = vc * VecSize;
      const VecT g_vec = *reinterpret_cast<const VecT *>(g_row + c);
      VecT a_vec;
      VecT b_vec;
      if (a_row) {
        a_vec = *reinterpret_cast<const VecT *>(a_row + c);
      } else {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          a_vec.val[i] = T(0);
        }
      }
      if (b_row) {
        b_vec = *reinterpret_cast<const VecT *>(b_row + c);
      } else {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          b_vec.val[i] = T(0);
        }
      }
      VecT oa;
      VecT ob;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        oa.val[i] = Mul<T>(g_vec.val[i], fn_a(a_vec.val[i], b_vec.val[i]));
        ob.val[i] = Mul<T>(g_vec.val[i], fn_b(a_vec.val[i], b_vec.val[i]));
      }
      *reinterpret_cast<VecT *>(out_a_row + c) = oa;
      *reinterpret_cast<VecT *>(out_b_row + c) = ob;
    }
  }
}

// 128-bit vectorized strided backward for g_stride[-1] == 2 with no saved
// inputs (e.g., interleaved RoPE StackBackward -> Add/SubBackward).
template <typename T, int VecSize, typename FuncA, typename FuncB>
__global__ void BinaryBackwardStridedNoInStride2VecKernel(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    int64_t outer_rows, int64_t cols, StridedOuter1Meta outer_meta,
    const T *__restrict__ g_aligned_base, int phase) {
  using VecT = aligned_vector<T, VecSize>;
  const int64_t vec_cols = cols / VecSize;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       r < outer_rows; r += row_step) {
    int64_t g_off = 0;
    if (outer_meta.ndim > 0) {
      uint32_t rem = static_cast<uint32_t>(r);
      for (int d = outer_meta.ndim - 1; d > 0; --d) {
        uint32_t q = 0U;
        uint32_t coord = 0U;
        DivMod(outer_meta.div[d], rem, q, coord);
        g_off += static_cast<int64_t>(coord) * outer_meta.strides[d];
        rem = q;
      }
      g_off += static_cast<int64_t>(rem) * outer_meta.strides[0];
    }
    const T *g_row = g_aligned_base + g_off;
    T *out_a_row = outA + r * cols;
    T *out_b_row = outB + r * cols;
    for (int64_t vc =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vc < vec_cols; vc += col_step) {
      const VecT v0 = *reinterpret_cast<const VecT *>(g_row + vc * 2 * VecSize);
      const VecT v1 =
          *reinterpret_cast<const VecT *>(g_row + (vc * 2 + 1) * VecSize);
      VecT oa;
      VecT ob;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        const int src_i = 2 * i + phase;
        const T g = (src_i < VecSize) ? v0.val[src_i] : v1.val[src_i - VecSize];
        oa.val[i] = Mul<T>(g, fn_a(T(0), T(0)));
        ob.val[i] = Mul<T>(g, fn_b(T(0), T(0)));
      }
      *reinterpret_cast<VecT *>(out_a_row + vc * VecSize) = oa;
      *reinterpret_cast<VecT *>(out_b_row + vc * VecSize) = ob;
    }
  }
}

template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardStridedNoBroadcastFastKernel(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    BinaryBackwardNoBcastFastMeta meta, size_t numel,
    const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    int64_t g_off = 0;
    int64_t a_off = 0;
    int64_t b_off = 0;
    ComputeBwdNoBcastOffsets(static_cast<uint32_t>(idx), meta, g_off, a_off,
                             b_off);
    const T g = grad_out[g_off];
    const T a = inA ? inA[a_off] : T(0);
    const T b = inB ? inB[b_off] : T(0);
    outA[idx] = Mul<T>(g, fn_a(a, b));
    outB[idx] = Mul<T>(g, fn_b(a, b));
  }
}

// Vectorized fast path backward: no broadcast, contiguous.
// Each thread processes VecSize elements using 128-bit loads/stores.
template <typename T, int VecSize, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcastVectorized(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    size_t numel, const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  using VecT = aligned_vector<T, VecSize>;
  const size_t num_vecs = numel / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;

    // 128-bit vectorized loads
    VecT g_vec = *reinterpret_cast<const VecT *>(&grad_out[base]);
    VecT a_vec, b_vec;
    if (inA) {
      a_vec = *reinterpret_cast<const VecT *>(&inA[base]);
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        a_vec.val[i] = T(0);
      }
    }
    if (inB) {
      b_vec = *reinterpret_cast<const VecT *>(&inB[base]);
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        b_vec.val[i] = T(0);
      }
    }

    // Element-wise computation
    VecT outA_vec, outB_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      outA_vec.val[i] = Mul<T>(g_vec.val[i], fn_a(a_vec.val[i], b_vec.val[i]));
      outB_vec.val[i] = Mul<T>(g_vec.val[i], fn_b(a_vec.val[i], b_vec.val[i]));
    }

    // 128-bit vectorized stores
    *reinterpret_cast<VecT *>(&outA[base]) = outA_vec;
    *reinterpret_cast<VecT *>(&outB[base]) = outB_vec;
  }

  // Handle tail elements (numel % VecSize != 0)
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < numel; idx += grid_stride) {
    const T a = inA ? inA[idx] : T(0);
    const T b = inB ? inB[idx] : T(0);
    outA[idx] = Mul<T>(grad_out[idx], fn_a(a, b));
    outB[idx] = Mul<T>(grad_out[idx], fn_b(a, b));
  }
}

inline dim3 ChooseBlockDims(size_t num_elements) {
  return dim3(ChooseBlockSize(num_elements));
}

// launch the given kernel function with the given output and inputs
template <typename T, typename Kernel, typename... Inputs>
void LaunchKernel(Kernel &&kernel, const std::shared_ptr<Tensor> &output,
                  const Inputs &...inputs) {
  auto extract_ptrs = [](const auto &...ts) {
    return std::make_tuple(static_cast<T *>(ts ? ts->DataPtr() : nullptr)...);
  };
  auto input_ptrs = extract_ptrs(inputs...);

  const size_t num_elements = output->NumElements();
  dim3 block_dims = ChooseBlockDims(num_elements);
  dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
  const size_t step = grid_dims.x * block_dims.x;

  for (size_t offset = 0; offset < num_elements; offset += step) {
    std::apply(
        [&](auto... ptrs) { kernel(grid_dims, block_dims, offset, ptrs...); },
        input_ptrs);
  }
}

// launch a forward elementwise operation given the calculation function,
// output, and the inputs Note: currently only support unary and binary
// operations
template <typename T, typename Func, typename... Inputs>
void LaunchForward(Func func, const std::shared_ptr<Tensor> &output,
                   const Inputs &...inputs) {
  const size_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return;
  }
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  T *output_ptr = static_cast<T *>(output->DataPtr());

  if constexpr (sizeof...(inputs) == 1) {
    // Unary case
    auto input_tuple = std::make_tuple(inputs...);
    std::shared_ptr<Tensor> input = std::get<0>(input_tuple);

    auto launch_unary_contig = [&](const std::shared_ptr<Tensor> &in_tensor) {
      constexpr int VecSize = kVecSize<T>;
      const T *in_ptr = static_cast<const T *>(in_tensor->DataPtr());
      if (num_elements >= static_cast<size_t>(VecSize) &&
          IsAligned16(output_ptr) && IsAligned16(in_ptr)) {
        const size_t num_vecs = num_elements / VecSize;
        dim3 block_dims = ChooseBlockDims(num_vecs);
        dim3 grid_dims(std::min(CEIL_DIV(num_vecs, block_dims.x),
                                static_cast<size_t>(65535)));
        UnaryForwardKernelVectorized<T, VecSize>
            <<<grid_dims, block_dims, 0, cuda_stream>>>(output_ptr, func,
                                                        num_elements, in_ptr);
        return;
      }
      LaunchKernel<T>(
          [&](dim3 grid, dim3 block, size_t offset, const T *ptr) {
            UnaryForwardKernel<<<grid, block, 0, cuda_stream>>>(
                output_ptr, func, num_elements, offset, ptr);
          },
          output, in_tensor);
    };

    if (input->IsContiguous()) {
      launch_unary_contig(input);
      return;
    }

    auto coalesced = CoalesceDimensions(input->Dims(), {input->Strides()});
    if (static_cast<int>(coalesced.dims.size()) > kMaxBroadcastDims) {
      input = input->EnsureContiguous("UnaryForward",
                                      FallbackReason::kUnsupportedRank);
      launch_unary_contig(input);
      return;
    }

    UnaryStridedMeta meta{};
    meta.ndim = static_cast<int>(coalesced.dims.size());
    for (int i = 0; i < meta.ndim; ++i) {
      meta.dims[i] = coalesced.dims[i];
      meta.in_strides[i] = coalesced.strides_list[0][i];
    }
    const T *in_ptr = static_cast<const T *>(input->DataPtr());
    dim3 block_dims = ChooseBlockDims(num_elements);
    dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                            static_cast<size_t>(65535)));
    UnaryForwardStridedKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
        output_ptr, func, meta, num_elements, in_ptr);
  } else if constexpr (sizeof...(inputs) == 2) {
    // Binary case
    auto input_tuple = std::make_tuple(inputs...);
    std::shared_ptr<Tensor> input_a = std::get<0>(input_tuple);
    std::shared_ptr<Tensor> input_b = std::get<1>(input_tuple);

    const auto &a_dims = input_a->Dims();
    const auto &b_dims = input_b->Dims();
    const auto &out_dims = output->Dims();

    // Fast path: no broadcast, contiguous — 128-bit vectorized when aligned.
    constexpr int VecSize = kVecSize<T>;
    if (ShapesEqual(a_dims, out_dims) && ShapesEqual(b_dims, out_dims) &&
        input_a->IsContiguous() && input_b->IsContiguous()) {
      const T *a_ptr = static_cast<const T *>(input_a->DataPtr());
      const T *b_ptr = static_cast<const T *>(input_b->DataPtr());
      const bool can_vec =
          (num_elements >= static_cast<size_t>(VecSize)) &&
          (reinterpret_cast<uintptr_t>(output_ptr) % 16U == 0U) &&
          (reinterpret_cast<uintptr_t>(a_ptr) % 16U == 0U) &&
          (reinterpret_cast<uintptr_t>(b_ptr) % 16U == 0U);
      if (can_vec) {
        const size_t num_vecs = num_elements / VecSize;
        dim3 block_dims = ChooseBlockDims(num_vecs);
        dim3 grid_dims(std::min(CEIL_DIV(num_vecs, block_dims.x),
                                static_cast<size_t>(65535)));
        BinaryForwardKernelNoBroadcastVectorized<T, VecSize>
            <<<grid_dims, block_dims, 0, cuda_stream>>>(output_ptr, func, a_ptr,
                                                        b_ptr, num_elements);
      } else {
        dim3 block_dims = ChooseBlockDims(num_elements);
        dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                                static_cast<size_t>(65535)));
        BinaryForwardKernelNoBroadcast<<<grid_dims, block_dims, 0,
                                         cuda_stream>>>(output_ptr, func, a_ptr,
                                                        b_ptr, num_elements);
      }
    } else {
      auto a_bcast =
          ComputeBroadcastStrides(a_dims, input_a->Strides(), out_dims);
      auto b_bcast =
          ComputeBroadcastStrides(b_dims, input_b->Strides(), out_dims);
      auto coalesced = CoalesceDimensions(out_dims, {a_bcast, b_bcast});

      if (static_cast<int>(coalesced.dims.size()) > kMaxBroadcastDims) {
        if (!input_a->IsContiguous()) {
          input_a = input_a->EnsureContiguous("BinaryForward",
                                              FallbackReason::kUnsupportedRank);
        }
        if (!input_b->IsContiguous()) {
          input_b = input_b->EnsureContiguous("BinaryForward",
                                              FallbackReason::kUnsupportedRank);
        }
        a_bcast = ComputeBroadcastStrides(a_dims, input_a->Strides(), out_dims);
        b_bcast = ComputeBroadcastStrides(b_dims, input_b->Strides(), out_dims);
        coalesced = CoalesceDimensions(out_dims, {a_bcast, b_bcast});
        CHECK_LE(static_cast<int>(coalesced.dims.size()), kMaxBroadcastDims)
            << "BinaryForward ndim exceeds kMaxBroadcastDims ("
            << kMaxBroadcastDims << ")";
      }

      const T *a_ptr = static_cast<const T *>(input_a->DataPtr());
      const T *b_ptr = static_cast<const T *>(input_b->DataPtr());
      const int ndim = static_cast<int>(coalesced.dims.size());
      const auto &dims = coalesced.dims;
      const auto &as = coalesced.strides_list[0];
      const auto &bs = coalesced.strides_list[1];
      const bool fits_u32 =
          num_elements <=
          static_cast<size_t>(std::numeric_limits<uint32_t>::max());

      if (fits_u32 && ndim >= 1 && as[ndim - 1] == 1) {
        const int outer_ndim = ndim - 1;
        const int64_t cols = dims[outer_ndim];
        const int64_t outer_rows = static_cast<int64_t>(num_elements) / cols;
        const bool oa_vec_ok =
            cols >= VecSize && (cols % VecSize) == 0 &&
            (reinterpret_cast<uintptr_t>(output_ptr) % 16U == 0U) &&
            (reinterpret_cast<uintptr_t>(a_ptr) % 16U == 0U) &&
            OuterStridesAligned(as, outer_ndim, VecSize);
        if (oa_vec_ok) {
          const BinaryStridedFastMeta outer_meta =
              MakeBinaryFastMeta(dims, as, bs, outer_ndim);
          const int64_t vec_cols = cols / VecSize;
          const dim3 b = Pick2DBlock(vec_cols);
          const int gx = static_cast<int>(
              std::min<int64_t>(CEIL_DIV(vec_cols, b.x), 65535));
          const int gy = static_cast<int>(
              std::min<int64_t>(CEIL_DIV(outer_rows, b.y), 65535));
          const int64_t b_col_stride = bs[outer_ndim];
          if (b_col_stride == 0) {
            BinaryForwardNDContigLastVecKernel<T, VecSize, 0>
                <<<dim3(gx, gy), b, 0, cuda_stream>>>(
                    output_ptr, func, outer_rows, cols, outer_meta, 0, a_ptr,
                    b_ptr);
            return;
          }
          if (b_col_stride == 1 &&
              (reinterpret_cast<uintptr_t>(b_ptr) % 16U == 0U) &&
              OuterStridesAligned(bs, outer_ndim, VecSize)) {
            BinaryForwardNDContigLastVecKernel<T, VecSize, 1>
                <<<dim3(gx, gy), b, 0, cuda_stream>>>(
                    output_ptr, func, outer_rows, cols, outer_meta, 1, a_ptr,
                    b_ptr);
            return;
          }
          BinaryForwardNDContigLastVecKernel<T, VecSize, 2>
              <<<dim3(gx, gy), b, 0, cuda_stream>>>(
                  output_ptr, func, outer_rows, cols, outer_meta, b_col_stride,
                  a_ptr, b_ptr);
          return;
        }
      }

      dim3 block_dims = ChooseBlockDims(num_elements);
      dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                              static_cast<size_t>(65535)));
      if (fits_u32) {
        const BinaryStridedFastMeta meta =
            MakeBinaryFastMeta(dims, as, bs, ndim);
        BinaryForwardFastKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
            output_ptr, func, meta, a_ptr, b_ptr, num_elements);
      } else {
        BinaryStridedMeta meta{};
        meta.ndim = ndim;
        for (int i = 0; i < ndim; ++i) {
          meta.dims[i] = dims[i];
          meta.a_strides[i] = as[i];
          meta.b_strides[i] = bs[i];
        }
        BinaryForwardKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
            output_ptr, func, meta, a_ptr, b_ptr, num_elements);
      }
    }
  } else {
    static_assert(
        sizeof...(inputs) == 1 || sizeof...(inputs) == 2,
        "LaunchForward currently only supports unary and binary operations.");
  }
}

// Backward kernel for unary operators
template <typename T, typename Func>
__global__ void UnaryBackwardKernel(T *output, Func fn, size_t num_elements,
                                    size_t offset, const T *grad_output,
                                    const T *input) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    output[idx] = Mul<T>(grad_output[idx], fn(input ? input[idx] : T(0)));
  }
}

template <typename T, int VecSize, typename Func>
__global__ void UnaryBackwardKernelVectorized(T *__restrict__ output, Func fn,
                                              size_t num_elements,
                                              const T *__restrict__ grad_output,
                                              const T *__restrict__ input) {
  using VecT = aligned_vector<T, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;
    const VecT g_vec = *reinterpret_cast<const VecT *>(grad_output + base);
    VecT out_vec;
    if (input != nullptr) {
      const VecT in_vec = *reinterpret_cast<const VecT *>(input + base);
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        out_vec.val[i] = Mul<T>(g_vec.val[i], fn(in_vec.val[i]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        out_vec.val[i] = Mul<T>(g_vec.val[i], fn(T(0)));
      }
    }
    *reinterpret_cast<VecT *>(output + base) = out_vec;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = Mul<T>(grad_output[idx], fn(input ? input[idx] : T(0)));
  }
}

template <typename T, typename Func>
__global__ void UnaryBackwardStridedKernel(T *__restrict__ output, Func fn,
                                           UnaryBackwardStridedMeta meta,
                                           size_t num_elements,
                                           const T *__restrict__ grad_output,
                                           const T *__restrict__ input) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t g_off = 0;
    int64_t in_off = 0;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t coord = rem % meta.dims[d];
      rem /= meta.dims[d];
      g_off += coord * meta.g_strides[d];
      in_off += coord * meta.in_strides[d];
    }
    output[idx] = Mul<T>(grad_output[g_off], fn(input ? input[in_off] : T(0)));
  }
}

enum class BF16Path { NoBroadcast, TwoPassHist, BlockReduce };

// Lightweight and stable selector for bf16/half execution paths.
inline BF16Path DecideBF16Path(const std::vector<int64_t> &b_shape,
                               const std::vector<int64_t> &out_shape,
                               size_t b_num_elements) {
  if (ShapesEqual(b_shape, out_shape)) {
    return BF16Path::NoBroadcast;
  }
  const bool varies_last = (!b_shape.empty() && b_shape.back() > 1);
  if (varies_last) {
    if (b_num_elements <= 4096) {
      return BF16Path::TwoPassHist;  // shared histogram two-pass path
    }
  }
  return BF16Path::BlockReduce;  // fallback to block reduction kernel otherwise
}

// Each B element is used exactly once, so gradients can be written directly
// without reduction.
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcast(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    BroadcastMeta meta, size_t numel, const T *__restrict__ grad_out,
    const T *__restrict__ inA, const T *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    int64_t g_off = 0, in_a_off = 0, in_b_off = 0, out_a_off = 0, out_b_off = 0;
    CalcBackwardOffsets(idx, meta, g_off, in_a_off, in_b_off, out_a_off,
                        out_b_off);

    const T a = inA ? inA[in_a_off] : T(0);
    const T b = inB ? inB[in_b_off] : T(0);
    const T g = grad_out[g_off];

    outA[out_a_off] = Mul<T>(g, fn_a(a, b));
    outB[out_b_off] = common::cuda::Cast<T>(Mul<T>(g, fn_b(a, b)));
  }
}

// First pass of histogram two-pass strategy: per-block accumulation in shared
// memory.
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardBhistPass1Kernel(
    T *__restrict__ outA, float *__restrict__ work, FuncA fn_a, FuncB fn_b,
    BroadcastMeta meta, size_t numel, int K, const T *__restrict__ grad_out,
    const T *__restrict__ inA, const T *__restrict__ inB) {
  extern __shared__ float s_hist[];  // dynamic shared memory: K bins plus
                                     // padding for every 32 buckets
  const int pad = K >> 5;  // insert one padding slot for every 32 buckets
  const int hist_len = K + pad;

  // Zero the shared histogram buffer.
  for (int t = threadIdx.x; t < hist_len; t += blockDim.x) {
    s_hist[t] = 0.0f;
  }
  __syncthreads();

  const size_t total_threads = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += total_threads) {
    int64_t g_off = 0, in_a_off = 0, in_b_off = 0, out_a_off = 0, out_b_off = 0;
    CalcBackwardOffsets(idx, meta, g_off, in_a_off, in_b_off, out_a_off,
                        out_b_off);

    const int bin = static_cast<int>(out_b_off);  // assume K fits in 32-bit int
    const int pbin = bin + (bin >> 5);            // apply padding mapping

    const T a = inA ? inA[in_a_off] : T(0);
    const T b = inB ? inB[in_b_off] : T(0);
    const T g_val = grad_out[g_off];

    // A is not broadcast, so gradients can be written directly.
    outA[out_a_off] = Mul<T>(g_val, fn_a(a, b));

    // Accumulate B's contribution into the shared histogram using float
    // precision.
    const float g = common::cuda::Cast<float>(Mul<T>(g_val, fn_b(a, b)));
    atomicAdd(&s_hist[pbin], g);
  }
  __syncthreads();

  // Write this block's histogram back to the global workspace: work[block, :].
  float *dst = work + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(K);
  for (int bin = threadIdx.x; bin < K; bin += blockDim.x) {
    const int pbin = bin + (bin >> 5);
    dst[bin] = s_hist[pbin];
  }
}

// Second pass for histogram path: tile the workspace along CTA dimension and
// atomically add into float buffer.
template <typename T>
__global__ void BinaryBackwardBhistPass2Reduce2D(const float *__restrict__ work,
                                                 float *__restrict__ outB_accum,
                                                 size_t numBlocks, int K,
                                                 int tile_height) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= K) {
    return;
  }

  const size_t begin_row =
      static_cast<size_t>(blockIdx.y) * static_cast<size_t>(tile_height);
  const size_t end_row =
      min(begin_row + static_cast<size_t>(tile_height), numBlocks);

  float acc = 0.0f;
  for (size_t row = begin_row; row < end_row; ++row) {
    acc += work[row * static_cast<size_t>(K) + k];
  }

  atomicAdd(outB_accum + k, acc);
}

// Convert the accumulated float buffer back to the target type
// (bf16/half/float).
template <typename T>
__global__ void CastFloatToTBhist(const float *__restrict__ src,
                                  T *__restrict__ dst, int K) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < K) {
    dst[k] = common::cuda::Cast<T>(src[k]);
  }
}

// Legacy single-dimensional reduction fallback for small grids where atomic
// tiling is unnecessary.
template <typename T>
__global__ void BinaryBackwardBhistPass2Reduce1D(const float *__restrict__ work,
                                                 T *__restrict__ outB,
                                                 size_t numBlocks, int K) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= static_cast<size_t>(K)) {
    return;
  }

  float acc = 0.0f;
  for (size_t b = 0; b < numBlocks; ++b) {
    acc += work[b * static_cast<size_t>(K) + k];
  }
  outB[k] = common::cuda::Cast<T>(acc);
}

// Fast path for contiguous 2D row-broadcast backward: A is (R, C), B is (R, 1).
// One 256-thread block per row eliminates all global atomics, cudaMemsetAsync,
// and 64-bit div/mod (e.g., RMSNorm x * rsqrt_var).
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardRowReduceKernel(T *__restrict__ outA,
                                              T *__restrict__ outB, FuncA fn_a,
                                              FuncB fn_b, int64_t R, int64_t C,
                                              const T *__restrict__ grad_out,
                                              const T *__restrict__ inA,
                                              const T *__restrict__ inB) {
  __shared__ float smem[256];
  for (int64_t r = static_cast<int64_t>(blockIdx.x); r < R;
       r += static_cast<int64_t>(gridDim.x)) {
    const T b_val = inB ? inB[r] : T(0);
    const T *g_row = grad_out + r * C;
    const T *a_row = inA ? (inA + r * C) : nullptr;
    T *out_a_row = outA + r * C;
    float acc = 0.0f;
    for (int64_t c = static_cast<int64_t>(threadIdx.x); c < C;
         c += static_cast<int64_t>(blockDim.x)) {
      const T g = g_row[c];
      const T a = a_row ? a_row[c] : T(0);
      out_a_row[c] = Mul<T>(g, fn_a(a, b_val));
      acc += common::cuda::Cast<float>(Mul<T>(g, fn_b(a, b_val)));
    }
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (threadIdx.x < s) {
        smem[threadIdx.x] += smem[threadIdx.x + s];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      outB[r] = common::cuda::Cast<T>(smem[0]);
    }
    if (r + static_cast<int64_t>(gridDim.x) < R) {
      __syncthreads();
    }
  }
}

// Sub-warp 128-bit vectorized row-broadcast backward: A is (R, C), B is (R, 1).
// Packs multiple rows per 256-thread block with zero __syncthreads().
template <typename T, int VecSize, int kThreadsPerRow, typename FuncA,
          typename FuncB>
__global__ void BinaryBackwardRowReduceWarpVecKernel(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    int64_t R, int64_t vec_C, const T *__restrict__ grad_out,
    const T *__restrict__ inA, const T *__restrict__ inB) {
  using VecT = aligned_vector<T, VecSize>;
  constexpr int kBlockThreads = 256;
  constexpr int kRowsPerBlock = kBlockThreads / kThreadsPerRow;
  const int lane_id = threadIdx.x % kThreadsPerRow;
  const int row_in_block = threadIdx.x / kThreadsPerRow;
  const int64_t r_base_stride = static_cast<int64_t>(gridDim.x) * kRowsPerBlock;
  const VecT *g_vecs = reinterpret_cast<const VecT *>(grad_out);
  const VecT *a_vecs = inA ? reinterpret_cast<const VecT *>(inA) : nullptr;
  VecT *out_a_vecs = reinterpret_cast<VecT *>(outA);

  // Uniform loop across the block keeps all lanes converged for shuffle.
  for (int64_t r_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       r_base < R; r_base += r_base_stride) {
    const int64_t r = r_base + row_in_block;
    float acc = 0.0f;
    if (r < R) {
      const T b_val = inB ? inB[r] : T(0);
      const int64_t row_off = r * vec_C;
      for (int64_t v = lane_id; v < vec_C; v += kThreadsPerRow) {
        const int64_t vidx = row_off + v;
        const VecT g_vec = g_vecs[vidx];
        VecT out_a_vec;
        if (a_vecs != nullptr) {
          const VecT a_vec = a_vecs[vidx];
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            out_a_vec.val[i] = Mul<T>(g_vec.val[i], fn_a(a_vec.val[i], b_val));
            acc += common::cuda::Cast<float>(
                Mul<T>(g_vec.val[i], fn_b(a_vec.val[i], b_val)));
          }
        } else {
#pragma unroll
          for (int i = 0; i < VecSize; ++i) {
            out_a_vec.val[i] = Mul<T>(g_vec.val[i], fn_a(T(0), b_val));
            acc += common::cuda::Cast<float>(
                Mul<T>(g_vec.val[i], fn_b(T(0), b_val)));
          }
        }
        out_a_vecs[vidx] = out_a_vec;
      }
    }
    acc = SubWarpReduceSum<kThreadsPerRow>(acc);
    if (r < R && lane_id == 0) {
      outB[r] = common::cuda::Cast<T>(acc);
    }
  }
}

// 2D-block 128-bit vectorized col-broadcast backward: A is (R, C), B is (1, C).
// Splits rows across blockDim.y so narrow C (e.g. C=128) keeps all 256 threads
// active, then reduces along y in shared memory with a single barrier.
template <typename T, int VecSize, int kBlockX, int kBlockY, typename FuncA,
          typename FuncB>
__global__ void BinaryBackwardColReduceVecKernel(
    T *__restrict__ outA, T *__restrict__ outB, float *__restrict__ partial,
    FuncA fn_a, FuncB fn_b, int64_t R, int64_t C, int64_t vec_C,
    const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  using VecT = aligned_vector<T, VecSize>;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t vx = static_cast<int64_t>(blockIdx.x) * kBlockX + tx;
  const bool active_col = vx < vec_C;

  float acc[VecSize];
#pragma unroll
  for (int i = 0; i < VecSize; ++i) {
    acc[i] = 0.0f;
  }

  if (active_col) {
    VecT b_vec;
    if (inB != nullptr) {
      b_vec = *reinterpret_cast<const VecT *>(inB + vx * VecSize);
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        b_vec.val[i] = T(0);
      }
    }
    const int64_t rows_per_tile = (R + gridDim.y - 1) / gridDim.y;
    const int64_t r_start = static_cast<int64_t>(blockIdx.y) * rows_per_tile;
    const int64_t r_end = min(r_start + rows_per_tile, R);
    const VecT *g_vecs = reinterpret_cast<const VecT *>(grad_out);
    const VecT *a_vecs = inA ? reinterpret_cast<const VecT *>(inA) : nullptr;
    VecT *out_a_vecs = reinterpret_cast<VecT *>(outA);

    for (int64_t r = r_start + ty; r < r_end; r += kBlockY) {
      const int64_t vidx = r * vec_C + vx;
      const VecT g_vec = g_vecs[vidx];
      VecT out_a_vec;
      if (a_vecs != nullptr) {
        const VecT a_vec = a_vecs[vidx];
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          out_a_vec.val[i] =
              Mul<T>(g_vec.val[i], fn_a(a_vec.val[i], b_vec.val[i]));
          acc[i] += common::cuda::Cast<float>(
              Mul<T>(g_vec.val[i], fn_b(a_vec.val[i], b_vec.val[i])));
        }
      } else {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          out_a_vec.val[i] = Mul<T>(g_vec.val[i], fn_a(T(0), b_vec.val[i]));
          acc[i] += common::cuda::Cast<float>(
              Mul<T>(g_vec.val[i], fn_b(T(0), b_vec.val[i])));
        }
      }
      out_a_vecs[vidx] = out_a_vec;
    }
  }

  if constexpr (kBlockY > 1) {
    __shared__ float smem[kBlockY][kBlockX][VecSize];
    if (active_col) {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        smem[ty][tx][i] = acc[i];
      }
    }
    __syncthreads();
    if (active_col && ty == 0) {
#pragma unroll
      for (int y = 1; y < kBlockY; ++y) {
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
          acc[i] += smem[y][tx][i];
        }
      }
    }
  }

  if (active_col && ty == 0) {
    const int64_t col_base = vx * VecSize;
    if (partial != nullptr) {
      float *dst = partial + static_cast<int64_t>(blockIdx.y) * C + col_base;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        dst[i] = acc[i];
      }
    } else {
      T *dst = outB + col_base;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        dst[i] = common::cuda::Cast<T>(acc[i]);
      }
    }
  }
}

// Fast path for contiguous 2D col-broadcast backward: A is (R, C), B is (1, C).
// Each thread owns one column across a tile of rows, accumulating in a float
// register with 100% coalesced loads/stores and zero atomics (replaces the
// 268 MB TwoPassHist workspace on RMSNorm norm_x * weight).
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardColReduceKernel(
    T *__restrict__ outA, T *__restrict__ outB, float *__restrict__ partial,
    FuncA fn_a, FuncB fn_b, int64_t R, int64_t C,
    const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) {
    return;
  }
  const T b_val = inB ? inB[c] : T(0);
  const int64_t rows_per_tile = (R + gridDim.y - 1) / gridDim.y;
  const int64_t r_start = static_cast<int64_t>(blockIdx.y) * rows_per_tile;
  const int64_t r_end = min(r_start + rows_per_tile, R);
  float acc = 0.0f;
  for (int64_t r = r_start; r < r_end; ++r) {
    const int64_t idx = r * C + c;
    const T g = grad_out[idx];
    const T a = inA ? inA[idx] : T(0);
    outA[idx] = Mul<T>(g, fn_a(a, b_val));
    acc += common::cuda::Cast<float>(Mul<T>(g, fn_b(a, b_val)));
  }
  if (partial != nullptr) {
    partial[static_cast<int64_t>(blockIdx.y) * C + c] = acc;
  } else {
    outB[c] = common::cuda::Cast<T>(acc);
  }
}

// Helper that materializes the two-pass histogram path for bf16/half B
// gradients.
template <typename T, typename FuncA, typename FuncB>
void BinaryBackwardBhistLaunch(FuncA fn_a, FuncB fn_b, T *outA, T *outB,
                               const T *grad_out, const BroadcastMeta &meta,
                               size_t numel, int K, const T *inA, const T *inB,
                               int device_index, cudaStream_t stream) {
  const int kBlockSize = 256;
  int grid = static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
  if (grid < 1) {
    grid = 1;
  }

  // Workspace layout: [grid, K] floats.
  float *work = nullptr;
  CUDA_CHECK(cudaMallocAsync(
      &work, static_cast<size_t>(grid) * static_cast<size_t>(K) * sizeof(float),
      stream));

  // Pass 1: per-block histogram accumulation.
  const size_t smem_bytes = static_cast<size_t>(K + (K >> 5)) * sizeof(float);
  BinaryBackwardBhistPass1Kernel<T, FuncA, FuncB>
      <<<grid, kBlockSize, smem_bytes, stream>>>(outA, work, fn_a, fn_b, meta,
                                                 numel, K, grad_out, inA, inB);
  CUDA_CHECK(cudaGetLastError());

  // Pass 2: choose between 1D and 2D reductions depending on workload shape.
  const int sm_count = GetCachedSmCount(device_index);

  const int RED_THREADS = 256;
  const int oneD_blocks = (K + RED_THREADS - 1) / RED_THREADS;

  // Use the 2D path when the 1D kernel underutilizes the SMs and there are many
  // partial histograms to merge.
  const bool use2D = (oneD_blocks < sm_count) && (grid > 4 * sm_count);

  if (!use2D) {
    // Fallback: reuse the legacy 1D kernel without atomics.
    const dim3 rgrid(oneD_blocks);
    const dim3 rblock(RED_THREADS);
    BinaryBackwardBhistPass2Reduce1D<T><<<rgrid, rblock, 0, stream>>>(
        work, outB, static_cast<size_t>(grid), K);
    CUDA_CHECK(cudaGetLastError());
  } else {
    // 2D tiling path: slice the workspace and accumulate using float atomics.
    constexpr int kTileHeight =
        128;  // rows per CTA; tune between 128 and 256 if needed
    float *outB_accum = nullptr;
    CUDA_CHECK(cudaMallocAsync(&outB_accum,
                               static_cast<size_t>(K) * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(outB_accum, 0,
                               static_cast<size_t>(K) * sizeof(float), stream));

    const dim3 rblock(RED_THREADS, 1, 1);
    const dim3 rgrid2((K + RED_THREADS - 1) / RED_THREADS,
                      (grid + kTileHeight - 1) / kTileHeight, 1);

    BinaryBackwardBhistPass2Reduce2D<T><<<rgrid2, rblock, 0, stream>>>(
        work, outB_accum, static_cast<size_t>(grid), K, kTileHeight);
    CUDA_CHECK(cudaGetLastError());

    // Convert accumulated floats back to the target dtype.
    const dim3 cgrid((K + RED_THREADS - 1) / RED_THREADS);
    CastFloatToTBhist<T>
        <<<cgrid, RED_THREADS, 0, stream>>>(outB_accum, outB, K);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFreeAsync(outB_accum, stream));
  }

  CUDA_CHECK(cudaFreeAsync(work, stream));
}

// Backward kernel for binary operators
// TODO(lzm): determining and passing b_is_broadcasted from the caller; optimize
// further
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernel(T *output_a, T *output_b, FuncA fn_a,
                                     FuncB fn_b, BroadcastMeta meta,
                                     size_t num_elements, const T *grad_output,
                                     const T *input_a, const T *input_b) {
  extern __shared__ char shared_memory[];
  const int tid = threadIdx.x;
  const int lane_id = tid % kLogicalWarpSize;
  const int logical_warp_id = tid / kLogicalWarpSize;

  using WarpReduce = cub::WarpReduce<float, kLogicalWarpSize>;
  auto *temp_storage =
      reinterpret_cast<typename WarpReduce::TempStorage *>(shared_memory);

  size_t idx = blockIdx.x * blockDim.x + tid;
  bool in_bounds = (idx < num_elements);

  int64_t g_off = 0, in_a_off = 0, in_b_off = 0, out_a_off = 0, out_b_off = 0;
  T a_val = T(0), b_val = T(0);
  float grad_val = 0.0f;

  if (in_bounds) {
    CalcBackwardOffsets(idx, meta, g_off, in_a_off, in_b_off, out_a_off,
                        out_b_off);
    a_val = input_a ? input_a[in_a_off] : T(0);
    b_val = input_b ? input_b[in_b_off] : T(0);
    const T g = grad_output[g_off];
    output_a[out_a_off] = Mul<T>(g, fn_a(a_val, b_val));
    grad_val = common::cuda::Cast<float>(Mul<T>(g, fn_b(a_val, b_val)));
  }

  using WarpMask = decltype(__ballot_sync(~uint64_t{0}, true));
  const WarpMask full_mask = ~WarpMask{0};
  const WarpMask physical_active_mask = __ballot_sync(full_mask, in_bounds);
  const int physical_lane = tid % warpSize;
  const int logical_base =
      (physical_lane / kLogicalWarpSize) * kLogicalWarpSize;
  const WarpMask logical_lane_mask =
      static_cast<WarpMask>(uint64_t{0xffffffff} << logical_base);
  const WarpMask active_mask = physical_active_mask & logical_lane_mask;
  if (active_mask == 0) {
    return;
  }

  const unsigned logical_active_mask =
      static_cast<unsigned>(static_cast<uint64_t>(active_mask) >> logical_base);
  const int leader = __ffs(logical_active_mask) - 1;
  // All lanes in a nonempty logical warp participate, including out-of-bounds
  // lanes with zero gradients. Use the active mask only to select valid offsets
  // so warp_uniform agrees across all lanes before Sum.
  const int64_t common_offset =
      __shfl_sync(logical_lane_mask, out_b_off, leader, kLogicalWarpSize);

  bool warp_uniform = true;
  for (int i = 0; i < kLogicalWarpSize; ++i) {
    if (!(logical_active_mask & (unsigned{1} << i))) {
      continue;
    }
    const int64_t offset_i =
        __shfl_sync(logical_lane_mask, out_b_off, i, kLogicalWarpSize);
    if (offset_i != common_offset) {
      warp_uniform = false;
      break;
    }
  }

  if (warp_uniform) {
    const float reduced =
        WarpReduce(temp_storage[logical_warp_id]).Sum(grad_val);
    if (lane_id == leader) {
      // FIXME(lzm): atomicAdd is much slower for bf16 and half compared to
      // float, needs further optimization
      atomicAdd(&output_b[common_offset], common::cuda::Cast<T>(reduced));
    }
  } else if (in_bounds) {
    // FIXME(lzm): atomicAdd is much slower for bf16 and half compared to float,
    // needs further optimization
    atomicAdd(&output_b[out_b_off], common::cuda::Cast<T>(grad_val));
  }
}

// NOTE(dcj): Specialized BinaryBackwardKernel for low-precision types (__half /
// bfloat16)
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernel(T *output_a, T *output_b, FuncA fn_a,
                                     FuncB fn_b, BroadcastMeta meta,
                                     size_t num_elements, size_t b_num_elements,
                                     const T *grad_output, const T *input_a,
                                     const T *input_b, bool fast_atomics) {
  const int tid = threadIdx.x;
  const int block_threads = blockDim.x;
  const int global_idx = blockIdx.x * blockDim.x + tid;
  bool in_bounds = (global_idx < num_elements);

  // Dynamic shared memory layout: split offsets and gradients into parallel
  // arrays.
  extern __shared__ char shared_memory[];
  int64_t *s_offset = reinterpret_cast<int64_t *>(shared_memory);
  float *s_grad = reinterpret_cast<float *>(s_offset + block_threads +
                                            block_threads / kLogicalWarpSize);

  // Padding: insert one slot per 32 threads to avoid bank conflicts.
  const int padded_tid = tid + (tid >> 5);

  int64_t g_off = 0, in_a_off = 0, in_b_off = 0, out_a_off = 0, out_b_off = 0;
  float grad_val = 0.0f;
  T a_val = T(0), b_val = T(0);

  if (in_bounds) {
    CalcBackwardOffsets(global_idx, meta, g_off, in_a_off, in_b_off, out_a_off,
                        out_b_off);

    a_val = input_a ? input_a[in_a_off] : T(0);
    b_val = input_b ? input_b[in_b_off] : T(0);
    const T g = grad_output[g_off];

    // Compute gradient contribution for output_a
    output_a[out_a_off] = Mul<T>(g, fn_a(a_val, b_val));
    // Store gradient contribution for output_b in float for accumulation
    grad_val = common::cuda::Cast<float>(Mul<T>(g, fn_b(a_val, b_val)));
  }

  // Store partial results in shared memory.
  s_offset[padded_tid] = in_bounds ? out_b_off : -1;
  s_grad[padded_tid] = grad_val;

  __syncthreads();

  // Perform block-wide reduction with padded indices.
  for (int stride = 1; stride < block_threads; stride *= 2) {
    __syncthreads();
    if ((tid % (2 * stride)) == 0 && (tid + stride) < block_threads) {
      const int p1 = tid + (tid >> 5);
      const int p2 = (tid + stride) + ((tid + stride) >> 5);

      if (s_offset[p1] == s_offset[p2] && s_offset[p1] != -1) {
        s_grad[p1] += s_grad[p2];
        s_offset[p2] = -1;
      }
    }
  }
  __syncthreads();

  // Write final result back to global memory
  if (in_bounds) {
    const int shared_idx = tid + (tid >> 5);
    if (s_offset[shared_idx] != -1) {
      fastAtomicAdd<T, size_t>(output_b, s_offset[shared_idx], b_num_elements,
                               common::cuda::Cast<T>(s_grad[shared_idx]),
                               fast_atomics);
    }
  }
}

// launch unary operator's backward kernel
template <typename T, typename Func, typename... Inputs>
void LaunchBackward(Func func, const std::shared_ptr<Tensor> &output,
                    const std::shared_ptr<Tensor> &grad_output,
                    const Inputs &...inputs) {
  const size_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return;
  }
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  T *output_ptr = static_cast<T *>(output->DataPtr());

  auto input_tuple = std::make_tuple(inputs...);
  std::shared_ptr<Tensor> grad_in = grad_output;
  std::shared_ptr<Tensor> input_a = std::get<0>(input_tuple);

  auto launch_unary_bwd_contig = [&](const std::shared_ptr<Tensor> &g_tensor,
                                     const std::shared_ptr<Tensor> &a_tensor) {
    constexpr int VecSize = kVecSize<T>;
    const T *grad_ptr = static_cast<const T *>(g_tensor->DataPtr());
    const T *a_ptr =
        a_tensor ? static_cast<const T *>(a_tensor->DataPtr()) : nullptr;
    if (num_elements >= static_cast<size_t>(VecSize) &&
        IsAligned16(output_ptr) && IsAligned16(grad_ptr) &&
        (!a_ptr || IsAligned16(a_ptr))) {
      const size_t num_vecs = num_elements / VecSize;
      dim3 block_dims = ChooseBlockDims(num_vecs);
      dim3 grid_dims(std::min(CEIL_DIV(num_vecs, block_dims.x),
                              static_cast<size_t>(65535)));
      UnaryBackwardKernelVectorized<T, VecSize>
          <<<grid_dims, block_dims, 0, cuda_stream>>>(
              output_ptr, func, num_elements, grad_ptr, a_ptr);
      return;
    }
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t offset, const T *ptr) {
          UnaryBackwardKernel<<<grid, block, 0, cuda_stream>>>(
              output_ptr, func, num_elements, offset, grad_ptr, ptr);
        },
        output, a_tensor);
  };

  if (grad_in->IsContiguous() && (!input_a || input_a->IsContiguous())) {
    launch_unary_bwd_contig(grad_in, input_a);
    return;
  }

  const std::vector<int64_t> zero_strides(grad_in->Dims().size(), 0);
  auto coalesced = CoalesceDimensions(
      grad_in->Dims(),
      {grad_in->Strides(), input_a ? input_a->Strides() : zero_strides});

  if (static_cast<int>(coalesced.dims.size()) > kMaxBroadcastDims) {
    if (!grad_in->IsContiguous()) {
      grad_in = grad_in->EnsureContiguous("UnaryBackward",
                                          FallbackReason::kUnsupportedRank);
    }
    if (input_a && !input_a->IsContiguous()) {
      input_a = input_a->EnsureContiguous("UnaryBackward",
                                          FallbackReason::kUnsupportedRank);
    }
    launch_unary_bwd_contig(grad_in, input_a);
    return;
  }

  UnaryBackwardStridedMeta meta{};
  meta.ndim = static_cast<int>(coalesced.dims.size());
  for (int i = 0; i < meta.ndim; ++i) {
    meta.dims[i] = coalesced.dims[i];
    meta.g_strides[i] = coalesced.strides_list[0][i];
    meta.in_strides[i] = coalesced.strides_list[1][i];
  }
  const T *grad_ptr = static_cast<const T *>(grad_in->DataPtr());
  const T *a_ptr =
      input_a ? static_cast<const T *>(input_a->DataPtr()) : nullptr;
  dim3 block_dims = ChooseBlockDims(num_elements);
  dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                          static_cast<size_t>(65535)));
  UnaryBackwardStridedKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
      output_ptr, func, meta, num_elements, grad_ptr, a_ptr);
}

// launch binary operator's backward kernel
template <typename T, typename FuncA, typename FuncB, typename... Inputs>
void LaunchBackward(FuncA fun_a, FuncB fun_b,
                    const std::shared_ptr<Tensor> &output_a,
                    const std::shared_ptr<Tensor> &output_b,
                    const std::vector<int64_t> &a_dims,
                    const std::vector<int64_t> &b_dims,
                    const std::shared_ptr<Tensor> &grad_output,
                    const Inputs &...inputs) {
  const auto &out_dims = grad_output->Dims();
  const size_t num_elements = grad_output->NumElements();
  if (num_elements == 0) {
    return;
  }

  auto device = output_a->GetDevice();
  auto *guard_impl = infini_train::core::GetDeviceGuardImpl(device.type());
  auto *device_stream = guard_impl->GetStream(device);
  const auto &stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(device_stream)
          ->cuda_stream();

  T *output_a_ptr = static_cast<T *>(output_a->DataPtr());
  T *output_b_ptr = static_cast<T *>(output_b->DataPtr());

  auto input_tuple = std::make_tuple(inputs...);
  std::shared_ptr<Tensor> grad_in = grad_output;
  std::shared_ptr<Tensor> input_a = std::get<0>(input_tuple);
  std::shared_ptr<Tensor> input_b = std::get<1>(input_tuple);

  const bool no_broadcast =
      ShapesEqual(a_dims, b_dims) && ShapesEqual(a_dims, out_dims);
  const bool all_contiguous = grad_in->IsContiguous() &&
                              (!input_a || input_a->IsContiguous()) &&
                              (!input_b || input_b->IsContiguous());

  auto launch_contiguous_no_broadcast = [&](const T *g_ptr, const T *a_ptr,
                                            const T *b_ptr) {
    constexpr int VecSize = kVecSize<T>;
    const bool can_vectorize =
        (num_elements >= static_cast<size_t>(VecSize)) &&
        (reinterpret_cast<uintptr_t>(output_a_ptr) % (sizeof(T) * VecSize) ==
         0) &&
        (reinterpret_cast<uintptr_t>(output_b_ptr) % (sizeof(T) * VecSize) ==
         0) &&
        (reinterpret_cast<uintptr_t>(g_ptr) % (sizeof(T) * VecSize) == 0) &&
        (!a_ptr ||
         reinterpret_cast<uintptr_t>(a_ptr) % (sizeof(T) * VecSize) == 0) &&
        (!b_ptr ||
         reinterpret_cast<uintptr_t>(b_ptr) % (sizeof(T) * VecSize) == 0);

    if (can_vectorize) {
      const size_t num_vecs = num_elements / VecSize;
      dim3 block_dims(std::min(static_cast<size_t>(256),
                               std::min(num_vecs, static_cast<size_t>(1024))));
      dim3 grid_dims(std::min(CEIL_DIV(num_vecs, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryBackwardKernelNoBroadcastVectorized<T, VecSize>
          <<<grid_dims, block_dims, 0, stream>>>(output_a_ptr, output_b_ptr,
                                                 fun_a, fun_b, num_elements,
                                                 g_ptr, a_ptr, b_ptr);
    } else {
      dim3 block_dims = ChooseBlockDims(num_elements);
      dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryBackwardKernelNoBroadcastFast<<<grid_dims, block_dims, 0, stream>>>(
          output_a_ptr, output_b_ptr, fun_a, fun_b, num_elements, g_ptr, a_ptr,
          b_ptr);
    }
  };

  // Path 1: no broadcast, contiguous inputs — vectorized / fast direct writes.
  if (no_broadcast && all_contiguous) {
    launch_contiguous_no_broadcast(
        static_cast<const T *>(grad_in->DataPtr()),
        input_a ? static_cast<const T *>(input_a->DataPtr()) : nullptr,
        input_b ? static_cast<const T *>(input_b->DataPtr()) : nullptr);
    return;
  }

  // Path 2: no broadcast, strided inputs — direct writes without atomics.
  if (no_broadcast) {
    const std::vector<int64_t> zero_strides(out_dims.size(), 0);
    auto coalesced = CoalesceDimensions(
        out_dims,
        {grad_in->Strides(), input_a ? input_a->Strides() : zero_strides,
         input_b ? input_b->Strides() : zero_strides});
    if (static_cast<int>(coalesced.dims.size()) > kMaxBroadcastDims) {
      if (!grad_in->IsContiguous()) {
        grad_in = grad_in->EnsureContiguous("BinaryBackward",
                                            FallbackReason::kUnsupportedRank);
      }
      if (input_a && !input_a->IsContiguous()) {
        input_a = input_a->EnsureContiguous("BinaryBackward",
                                            FallbackReason::kUnsupportedRank);
      }
      if (input_b && !input_b->IsContiguous()) {
        input_b = input_b->EnsureContiguous("BinaryBackward",
                                            FallbackReason::kUnsupportedRank);
      }
      launch_contiguous_no_broadcast(
          static_cast<const T *>(grad_in->DataPtr()),
          input_a ? static_cast<const T *>(input_a->DataPtr()) : nullptr,
          input_b ? static_cast<const T *>(input_b->DataPtr()) : nullptr);
      return;
    }

    const T *g_ptr = static_cast<const T *>(grad_in->DataPtr());
    const T *a_ptr =
        input_a ? static_cast<const T *>(input_a->DataPtr()) : nullptr;
    const T *b_ptr =
        input_b ? static_cast<const T *>(input_b->DataPtr()) : nullptr;
    const int ndim = static_cast<int>(coalesced.dims.size());
    const auto &dims = coalesced.dims;
    const auto &gs = coalesced.strides_list[0];
    const auto &as = coalesced.strides_list[1];
    const auto &bs = coalesced.strides_list[2];
    const bool fits_u32 =
        num_elements <=
        static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    constexpr int VecSize = kVecSize<T>;
    const bool outs_aligned16 =
        (reinterpret_cast<uintptr_t>(output_a_ptr) % 16U == 0U) &&
        (reinterpret_cast<uintptr_t>(output_b_ptr) % 16U == 0U);

    if (fits_u32 && ndim >= 1 && outs_aligned16) {
      const int outer_ndim = ndim - 1;
      const int64_t cols = dims[outer_ndim];
      const int64_t outer_rows = static_cast<int64_t>(num_elements) / cols;
      if (cols >= VecSize && (cols % VecSize) == 0 && gs[outer_ndim] == 1 &&
          (!a_ptr || as[outer_ndim] == 1) && (!b_ptr || bs[outer_ndim] == 1) &&
          (reinterpret_cast<uintptr_t>(g_ptr) % 16U == 0U) &&
          (!a_ptr || (reinterpret_cast<uintptr_t>(a_ptr) % 16U == 0U)) &&
          (!b_ptr || (reinterpret_cast<uintptr_t>(b_ptr) % 16U == 0U)) &&
          OuterStridesAligned(gs, outer_ndim, VecSize) &&
          (!a_ptr || OuterStridesAligned(as, outer_ndim, VecSize)) &&
          (!b_ptr || OuterStridesAligned(bs, outer_ndim, VecSize))) {
        const BinaryBackwardNoBcastFastMeta outer_meta =
            MakeBinaryBwdNoBcastFastMeta(dims, gs, as, bs, outer_ndim);
        const int64_t vec_cols = cols / VecSize;
        const dim3 b = Pick2DBlock(vec_cols);
        const int gx =
            static_cast<int>(std::min<int64_t>(CEIL_DIV(vec_cols, b.x), 65535));
        const int gy = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(outer_rows, b.y), 65535));
        BinaryBackwardStridedContigLastVecKernel<T, VecSize>
            <<<dim3(gx, gy), b, 0, stream>>>(output_a_ptr, output_b_ptr, fun_a,
                                             fun_b, outer_rows, cols,
                                             outer_meta, g_ptr, a_ptr, b_ptr);
        return;
      }
      int phase = 0;
      if (!a_ptr && !b_ptr && cols >= VecSize && (cols % VecSize) == 0 &&
          gs[outer_ndim] == 2 &&
          TryGetStride2AlignedPhase(grad_in, sizeof(T), dims, gs, outer_ndim,
                                    cols, phase)) {
        const StridedOuter1Meta outer_meta =
            MakeOuter1FastMeta(dims, gs, outer_ndim);
        const int64_t vec_cols = cols / VecSize;
        const dim3 b = Pick2DBlock(vec_cols);
        const int gx =
            static_cast<int>(std::min<int64_t>(CEIL_DIV(vec_cols, b.x), 65535));
        const int gy = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(outer_rows, b.y), 65535));
        BinaryBackwardStridedNoInStride2VecKernel<T, VecSize>
            <<<dim3(gx, gy), b, 0, stream>>>(output_a_ptr, output_b_ptr, fun_a,
                                             fun_b, outer_rows, cols,
                                             outer_meta, g_ptr - phase, phase);
        return;
      }
    }

    dim3 block_dims = ChooseBlockDims(num_elements);
    dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                            static_cast<size_t>(65535)));
    if (fits_u32) {
      const BinaryBackwardNoBcastFastMeta meta =
          MakeBinaryBwdNoBcastFastMeta(dims, gs, as, bs, ndim);
      BinaryBackwardStridedNoBroadcastFastKernel<<<grid_dims, block_dims, 0,
                                                   stream>>>(
          output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements, g_ptr,
          a_ptr, b_ptr);
      return;
    }

    BinaryBackwardNoBcastStridedMeta meta{};
    meta.ndim = ndim;
    for (int i = 0; i < ndim; ++i) {
      meta.dims[i] = dims[i];
      meta.g_strides[i] = gs[i];
      meta.in_a_strides[i] = as[i];
      meta.in_b_strides[i] = bs[i];
    }
    BinaryBackwardStridedNoBroadcastKernel<<<grid_dims, block_dims, 0,
                                             stream>>>(
        output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements, g_ptr,
        a_ptr, b_ptr);
    return;
  }

  // Path 3: broadcast path with full strided input support.
  const std::vector<int64_t> zero_strides(out_dims.size(), 0);
  auto build_bcast_coalesced = [&]() {
    return CoalesceDimensions(
        out_dims,
        {grad_in->Strides(),
         input_a ? ComputeBroadcastStrides(input_a->Dims(), input_a->Strides(),
                                           out_dims)
                 : zero_strides,
         input_b ? ComputeBroadcastStrides(input_b->Dims(), input_b->Strides(),
                                           out_dims)
                 : zero_strides,
         ComputeBroadcastStrides(a_dims, output_a->Strides(), out_dims),
         ComputeBroadcastStrides(b_dims, output_b->Strides(), out_dims)});
  };

  auto coalesced = build_bcast_coalesced();
  if (static_cast<int>(coalesced.dims.size()) > kMaxBroadcastDims) {
    if (!grad_in->IsContiguous()) {
      grad_in = grad_in->EnsureContiguous("BinaryBackward",
                                          FallbackReason::kUnsupportedRank);
    }
    if (input_a && !input_a->IsContiguous()) {
      input_a = input_a->EnsureContiguous("BinaryBackward",
                                          FallbackReason::kUnsupportedRank);
    }
    if (input_b && !input_b->IsContiguous()) {
      input_b = input_b->EnsureContiguous("BinaryBackward",
                                          FallbackReason::kUnsupportedRank);
    }
    coalesced = build_bcast_coalesced();
    CHECK_LE(static_cast<int>(coalesced.dims.size()), kMaxBroadcastDims)
        << "BinaryBackward ndim exceeds kMaxBroadcastDims ("
        << kMaxBroadcastDims << ")";
  }

  const T *grad_output_ptr = static_cast<const T *>(grad_in->DataPtr());
  const T *in_a_ptr =
      input_a ? static_cast<const T *>(input_a->DataPtr()) : nullptr;
  const T *in_b_ptr =
      input_b ? static_cast<const T *>(input_b->DataPtr()) : nullptr;

  // Fast path 3a/3b: contiguous 2D collapsed row-broadcast (R, C) x (R, 1) or
  // col-broadcast (R, C) x (1, C) — covers 100% of RMSNorm MulBackward calls
  // with zero atomics and O(512 KB) vs O(268 MB) workspace.
  if (all_contiguous && ShapesEqual(a_dims, out_dims) &&
      coalesced.dims.size() == 2) {
    const int64_t R = coalesced.dims[0];
    const int64_t C = coalesced.dims[1];
    const bool a_contig_2d = coalesced.strides_list[0][0] == C &&
                             coalesced.strides_list[0][1] == 1 &&
                             coalesced.strides_list[3][0] == C &&
                             coalesced.strides_list[3][1] == 1 &&
                             (!input_a || (coalesced.strides_list[1][0] == C &&
                                           coalesced.strides_list[1][1] == 1));
    if (a_contig_2d) {
      const bool is_row_bcast =
          coalesced.strides_list[4][0] == 1 &&
          coalesced.strides_list[4][1] == 0 &&
          (!input_b || (coalesced.strides_list[2][0] == 1 &&
                        coalesced.strides_list[2][1] == 0)) &&
          output_b->NumElements() == static_cast<size_t>(R);
      constexpr int VecSize = kVecSize<T>;
      if (is_row_bcast && C >= 32) {
        if (C % VecSize == 0 && IsAligned16(output_a_ptr) &&
            IsAligned16(grad_output_ptr) &&
            (!in_a_ptr || IsAligned16(in_a_ptr))) {
          const int64_t vec_C = C / VecSize;
          if (R >= 256 && vec_C <= 64) {
            constexpr int kThreadsPerRow = 16;
            constexpr int kRowsPerBlock = 256 / kThreadsPerRow;
            const int grid_x = static_cast<int>(
                std::min<int64_t>(CEIL_DIV(R, kRowsPerBlock), 65535));
            BinaryBackwardRowReduceWarpVecKernel<T, VecSize, kThreadsPerRow,
                                                 FuncA, FuncB>
                <<<grid_x, 256, 0, stream>>>(output_a_ptr, output_b_ptr, fun_a,
                                             fun_b, R, vec_C, grad_output_ptr,
                                             in_a_ptr, in_b_ptr);
            return;
          }
          if (vec_C <= 1024 && (R >= 64 || vec_C <= 128)) {
            constexpr int kThreadsPerRow = 32;
            constexpr int kRowsPerBlock = 256 / kThreadsPerRow;
            const int grid_x = static_cast<int>(
                std::min<int64_t>(CEIL_DIV(R, kRowsPerBlock), 65535));
            BinaryBackwardRowReduceWarpVecKernel<T, VecSize, kThreadsPerRow,
                                                 FuncA, FuncB>
                <<<grid_x, 256, 0, stream>>>(output_a_ptr, output_b_ptr, fun_a,
                                             fun_b, R, vec_C, grad_output_ptr,
                                             in_a_ptr, in_b_ptr);
            return;
          }
        }
        const int grid_x = static_cast<int>(std::min<int64_t>(R, 65535));
        BinaryBackwardRowReduceKernel<T, FuncA, FuncB>
            <<<grid_x, 256, 0, stream>>>(output_a_ptr, output_b_ptr, fun_a,
                                         fun_b, R, C, grad_output_ptr, in_a_ptr,
                                         in_b_ptr);
        return;
      }
      const bool is_col_bcast =
          coalesced.strides_list[4][0] == 0 &&
          coalesced.strides_list[4][1] == 1 &&
          (!input_b || (coalesced.strides_list[2][0] == 0 &&
                        coalesced.strides_list[2][1] == 1)) &&
          output_b->NumElements() == static_cast<size_t>(C);
      const int64_t grid_x = CEIL_DIV(C, 256);
      if (is_col_bcast && grid_x <= 65535 && C <= INT32_MAX) {
        const bool can_col_vec = C % VecSize == 0 &&
                                 IsAligned16(output_a_ptr) &&
                                 IsAligned16(grad_output_ptr) &&
                                 (!in_a_ptr || IsAligned16(in_a_ptr)) &&
                                 (!in_b_ptr || IsAligned16(in_b_ptr));
        if (can_col_vec) {
          const int64_t vec_C = C / VecSize;
          auto launch_col_vec = [&]<int kBX, int kBY>() {
            const int64_t gx = CEIL_DIV(vec_C, kBX);
            if (gx > 65535) {
              return false;
            }
            const int64_t target_tiles = std::max<int64_t>(1, 512 / gx);
            const int64_t max_tiles = std::max<int64_t>(
                1, CEIL_DIV(R, static_cast<int64_t>(kBY) * 8));
            const int64_t tile_cap = (gx == 1 && R >= 8192) ? 256 : 128;
            const int64_t gy = std::min<int64_t>(
                std::min<int64_t>(target_tiles, max_tiles), tile_cap);
            const dim3 block(kBX, kBY);
            if (gy == 1) {
              BinaryBackwardColReduceVecKernel<T, VecSize, kBX, kBY, FuncA,
                                               FuncB>
                  <<<dim3(static_cast<int>(gx), 1), block, 0, stream>>>(
                      output_a_ptr, output_b_ptr, nullptr, fun_a, fun_b, R, C,
                      vec_C, grad_output_ptr, in_a_ptr, in_b_ptr);
              return true;
            }
            void *partial_raw = nullptr;
            guard_impl->MallocAsync(&partial_raw,
                                    static_cast<size_t>(gy) *
                                        static_cast<size_t>(C) * sizeof(float),
                                    device_stream);
            auto *partial = static_cast<float *>(partial_raw);
            BinaryBackwardColReduceVecKernel<T, VecSize, kBX, kBY, FuncA, FuncB>
                <<<dim3(static_cast<int>(gx), static_cast<int>(gy)), block, 0,
                   stream>>>(output_a_ptr, output_b_ptr, partial, fun_a, fun_b,
                             R, C, vec_C, grad_output_ptr, in_a_ptr, in_b_ptr);
            BinaryBackwardBhistPass2Reduce1D<T>
                <<<static_cast<int>(grid_x), 256, 0, stream>>>(
                    partial, output_b_ptr, static_cast<size_t>(gy),
                    static_cast<int>(C));
            guard_impl->FreeAsync(partial_raw, device_stream);
            return true;
          };
          if (vec_C <= 32) {
            if (launch_col_vec.template operator()<32, 8>()) {
              return;
            }
          } else {
            if (launch_col_vec.template operator()<64, 4>()) {
              return;
            }
          }
        }
        const int64_t target_tiles = std::max<int64_t>(1, 512 / grid_x);
        const int64_t max_tiles = std::max<int64_t>(1, CEIL_DIV(R, 32));
        const int64_t grid_y =
            std::min<int64_t>(std::min<int64_t>(target_tiles, max_tiles), 64);
        if (grid_y == 1) {
          BinaryBackwardColReduceKernel<T, FuncA, FuncB>
              <<<dim3(static_cast<int>(grid_x), 1), 256, 0, stream>>>(
                  output_a_ptr, output_b_ptr, nullptr, fun_a, fun_b, R, C,
                  grad_output_ptr, in_a_ptr, in_b_ptr);
          return;
        }
        void *partial_raw = nullptr;
        guard_impl->MallocAsync(&partial_raw,
                                static_cast<size_t>(grid_y) *
                                    static_cast<size_t>(C) * sizeof(float),
                                device_stream);
        auto *partial = static_cast<float *>(partial_raw);
        BinaryBackwardColReduceKernel<T, FuncA, FuncB>
            <<<dim3(static_cast<int>(grid_x), static_cast<int>(grid_y)), 256, 0,
               stream>>>(output_a_ptr, output_b_ptr, partial, fun_a, fun_b, R,
                         C, grad_output_ptr, in_a_ptr, in_b_ptr);
        BinaryBackwardBhistPass2Reduce1D<T>
            <<<static_cast<int>(grid_x), 256, 0, stream>>>(
                partial, output_b_ptr, static_cast<size_t>(grid_y),
                static_cast<int>(C));
        guard_impl->FreeAsync(partial_raw, device_stream);
        return;
      }
    }
  }

  BroadcastMeta meta{};
  meta.ndim = static_cast<int>(coalesced.dims.size());
  for (int i = 0; i < meta.ndim; ++i) {
    meta.dims[i] = coalesced.dims[i];
    meta.g_strides[i] = coalesced.strides_list[0][i];
    meta.in_a_strides[i] = coalesced.strides_list[1][i];
    meta.in_b_strides[i] = coalesced.strides_list[2][i];
    meta.out_a_strides[i] = coalesced.strides_list[3][i];
    meta.out_b_strides[i] = coalesced.strides_list[4][i];
  }

  if constexpr (std::is_same_v<T, float>) {
    CUDA_CHECK(
        cudaMemsetAsync(output_b_ptr, 0, output_b->SizeInBytes(), stream));
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t /*offset*/, const T *a_ptr,
            const T *b_ptr) {
          const int block_threads = static_cast<int>(block.x);
          const int num_warps = CEIL_DIV(block_threads, kLogicalWarpSize);
          const size_t smem_size =
              num_warps *
              sizeof(cub::WarpReduce<float, kLogicalWarpSize>::TempStorage);
          BinaryBackwardKernel<<<grid, block, smem_size, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements,
              grad_output_ptr, a_ptr, b_ptr);
        },
        output_a, input_a, input_b);
  } else if constexpr (std::is_same_v<T, __half> ||
                       std::is_same_v<T, __nv_bfloat16>) {
    // Dynamically choose the most efficient bf16/half strategy based on
    // broadcast pattern.
    std::vector<int64_t> b_shape(out_dims.size(), 1);
    std::copy_backward(b_dims.begin(), b_dims.end(), b_shape.end());

    const size_t b_num_elements = output_b->NumElements();
    const int K_linear = static_cast<int>(b_num_elements);

    // Select the execution path.
    const BF16Path path = DecideBF16Path(b_shape, out_dims, b_num_elements);

    if (path == BF16Path::NoBroadcast) {
      // No broadcast: write gradients directly without shared memory or
      // atomics.
      LaunchKernel<T>(
          [=](dim3 grid, dim3 block, size_t /*offset*/, const T *a_ptr,
              const T *b_ptr) {
            BinaryBackwardKernelNoBroadcast<T, FuncA, FuncB>
                <<<grid, block, 0, stream>>>(output_a_ptr, output_b_ptr, fun_a,
                                             fun_b, meta, num_elements,
                                             grad_output_ptr, a_ptr, b_ptr);
          },
          output_a, input_a, input_b);
      return;
    }

    if (path == BF16Path::TwoPassHist) {
      // Small K with variation in the innermost dimension: use two-pass
      // histogram strategy (overwrites outA and outB directly; no zero-fill).
      LaunchKernel<T>(
          [=](dim3 /*grid*/, dim3 /*block*/, size_t /*offset*/,
              const T *input_a_ptr, const T *input_b_ptr) {
            BinaryBackwardBhistLaunch<T, FuncA, FuncB>(
                fun_a, fun_b, output_a_ptr, output_b_ptr, grad_output_ptr, meta,
                num_elements, K_linear, input_a_ptr, input_b_ptr,
                static_cast<int>(device.index()), stream);
          },
          output_a, input_a, input_b);

      return;
    }

    // Otherwise fall back to the block-reduction kernel with SoA layout and
    // fast atomics (requires zero-initialized output_b).
    CUDA_CHECK(
        cudaMemsetAsync(output_b_ptr, 0, output_b->SizeInBytes(), stream));
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t /*offset*/, const T *a_ptr,
            const T *b_ptr) {
          const int block_threads = static_cast<int>(block.x);
          const int padded_block =
              block_threads + block_threads / kLogicalWarpSize;
          const size_t smem_size = static_cast<size_t>(padded_block) *
                                   (sizeof(int64_t) + sizeof(float));
          BinaryBackwardKernel<<<grid, block, smem_size, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements,
              output_b->NumElements(), grad_output_ptr, a_ptr, b_ptr,
              /*fast_atomics=*/true);
        },
        output_a, input_a, input_b);
  }
}

template <typename Func>
std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     Func unary_fn) {
  auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());

  switch (dtype) {
    DISPATCH_CASE(WRAP(LaunchForward<float>(unary_fn, output, input);),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP(LaunchForward<nv_bfloat16>(unary_fn, output, input);),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP(LaunchForward<int64_t>(unary_fn, output, input);),
                  DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA unary forward: 'Unsupported data type'");
  }

  return output;
}

template <typename Func>
std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, Func unary_fn) {
  auto dtype = grad_output->Dtype();
  auto a_dtype = a ? a->Dtype() : dtype;
  DataType promoted_type = PromoteDataTypes(dtype, a_dtype);

  auto grad_output_promoted =
      dtype == promoted_type
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(promoted_type));
  auto a_promoted = a_dtype == promoted_type
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto output = std::make_shared<Tensor>(grad_output->Dims(), promoted_type,
                                         grad_output->GetDevice());

  switch (promoted_type) {
    DISPATCH_CASE(WRAP({
                    LaunchBackward<float>(unary_fn, output,
                                          grad_output_promoted, a_promoted);
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP({
                    LaunchBackward<nv_bfloat16>(
                        unary_fn, output, grad_output_promoted, a_promoted);
                  }),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP({
                    LaunchBackward<int64_t>(unary_fn, output,
                                            grad_output_promoted, a_promoted);
                  }),
                  DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA unary backward: 'Unsupported data type'");
  }

  return output;
}

template <typename Func>
std::shared_ptr<Tensor> BinaryForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b,
                                      Func binary_fn) {
  auto a_dtype = a->Dtype();
  auto b_dtype = b->Dtype();

  DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);

  auto a_promoted = a_dtype == promoted_type
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto b_promoted = b_dtype == promoted_type
                        ? b
                        : std::make_shared<Tensor>(b->To(promoted_type));
  const auto out_dims = ComputeBroadcastShape(a->Dims(), b->Dims());

  auto output =
      std::make_shared<Tensor>(out_dims, promoted_type, a->GetDevice());

  switch (promoted_type) {
    DISPATCH_CASE(
        WRAP(LaunchForward<float>(binary_fn, output, a_promoted, b_promoted);),
        DataType::kFLOAT32)
    DISPATCH_CASE(WRAP(LaunchForward<nv_bfloat16>(binary_fn, output, a_promoted,
                                                  b_promoted);),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP(LaunchForward<int64_t>(binary_fn, output, a_promoted,
                                              b_promoted);),
                  DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA binary forward: 'Unsupported data type'");
  }

  return output;
}

template <typename FuncA, typename FuncB>
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    FuncA fn_a, FuncB fn_b) {
  const auto a_num_elements = ComputeNumElements(a_dims);
  const auto b_num_elements = ComputeNumElements(b_dims);

  std::shared_ptr<Tensor> a_promoted = a;
  std::shared_ptr<Tensor> b_promoted = b;
  std::shared_ptr<Tensor> grad_output_promoted = grad_output;

  auto dtype = grad_output_promoted->Dtype();
  auto device = grad_output->GetDevice();

  auto a_dtype = a_promoted ? a_promoted->Dtype() : dtype;
  auto b_dtype = b_promoted ? b_promoted->Dtype() : dtype;
  // Compute dtype determined by saved tensors (forward compute dtype), not
  // grad_output
  DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);

  CHECK(a_num_elements >= b_num_elements &&
        a_num_elements % b_num_elements == 0);

  auto promote_if_needed = [&](std::shared_ptr<Tensor> &t,
                               int64_t expected_numel, DataType promoted_type) {
    if (t) {
      CHECK_EQ(expected_numel, t->NumElements());
      if (t->Dtype() != promoted_type) {
        t = std::make_shared<Tensor>(t->To(promoted_type));
      }
    }
  };
  promote_if_needed(a_promoted, a_num_elements, promoted_type);
  promote_if_needed(b_promoted, b_num_elements, promoted_type);
  if (dtype != promoted_type) {
    grad_output_promoted =
        std::make_shared<Tensor>(grad_output_promoted->To(promoted_type));
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, promoted_type, device);
  auto grad_b = std::make_shared<Tensor>(b_dims, promoted_type, device);

  // Only zero-init grad_a when a_dims is broadcast; grad_b is zero-initialized
  // inside LaunchBackward only for atomicAdd paths (not TwoPassHist/direct).
  const bool a_needs_zero = !ShapesEqual(a_dims, grad_output->Dims());

  switch (promoted_type) {
    DISPATCH_CASE(WRAP({
                    if (a_needs_zero) {
                      grad_a->Fill(0.0f);
                    }
                    LaunchBackward<float>(fn_a, fn_b, grad_a, grad_b, a_dims,
                                          b_dims, grad_output_promoted,
                                          a_promoted, b_promoted);
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP({
                    if (a_needs_zero) {
                      grad_a->Fill(0.0f);
                    }
                    LaunchBackward<nv_bfloat16>(
                        fn_a, fn_b, grad_a, grad_b, a_dims, b_dims,
                        grad_output_promoted, a_promoted, b_promoted);
                  }),
                  DataType::kBFLOAT16)
      // FIXME(zbl): AtomicAdd does not support int64_t
      // DISPATCH_CASE(WRAP({
      //                   grad_a->Fill(0.0);
      //                   grad_b->Fill(0.0);
      //                   LaunchBackward<int64_t>(fn_a, fn_b, grad_a, grad_b,
      //                   a_dims, b_dims, grad_output, a, b);
      //               }),
      //               DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA binary backward: 'Unsupported data type'");
  }

  return {grad_a, grad_b};
}
}  // namespace

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Neg(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> NegBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  DISPATCH(grad_output->Dtype(), return UnaryBackward(grad_output, nullptr,
                                                      [] __device__(auto x) {
                                                        return decltype(x){-1};
                                                      });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ReciprocalForward(
    const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input,
                               [] __device__(auto x) { return Reciprocal(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ReciprocalBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) {
                                  return Div(decltype(x){-1}, Mul(x, x));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Sin(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) { return Cos(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Cos(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) { return Neg(Sin(x)); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Tanh(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(
               grad_output, output,
               [] __device__(auto x) { return decltype(x){1} - Mul(x, x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor> &input,
                                   float scalar, bool scalar_is_base) {
  DISPATCH(input->Dtype(), WRAP({
             if (scalar_is_base) {
               return UnaryForward(input, [scalar] __device__(auto x) {
                 return Pow(static_cast<decltype(x)>(scalar), x);
               });
             }
             if (scalar == 2.0f) {
               return UnaryForward(input,
                                   [] __device__(auto x) { return Mul(x, x); });
             }
             return UnaryForward(input, [scalar] __device__(auto x) {
               return Pow(x, static_cast<decltype(x)>(scalar));
             });
           }),
           INFINI_ALL_FLOATING_TYPES);
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    float scalar, bool scalar_is_base) {
  DISPATCH(
      grad_output->Dtype(), WRAP({
        if (!scalar_is_base && scalar == 2.0f) {
          return UnaryBackward(grad_output, input, [] __device__(auto x) {
            return Mul(common::cuda::Cast<decltype(x)>(2.0f), x);
          });
        }
        return UnaryBackward(
            grad_output, input, [scalar, scalar_is_base] __device__(auto x) {
              auto casted_scalar = common::cuda::Cast<decltype(x)>(scalar);
              if (scalar_is_base) {
                return Mul(Log(casted_scalar), Pow(casted_scalar, x));
              }
              return Mul(casted_scalar, Pow(x, casted_scalar - decltype(x){1}));
            });
      }),
      INFINI_ALL_FLOATING_TYPES);
}

std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Rsqrt(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> RsqrtBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) {
                                  return Mul(static_cast<decltype(x)>(-0.5),
                                             Mul(Reciprocal(x), Rsqrt(x)));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Exp(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, output,
                                [] __device__(auto y) { return y; });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Log(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(), return UnaryBackward(grad_output, input,
                                                      [] __device__(auto x) {
                                                        return Reciprocal(x);
                                                      });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x == y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &a,
                                            float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return x == static_cast<decltype(x)>(scalar)
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return x < y ? decltype(x){1}
                                                           : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x < static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x <= y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x <= static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return x > y ? decltype(x){1}
                                                           : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x > static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x >= y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x >= static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x != decltype(x){0} ||
                                                      y != decltype(y){0})
                                                         ? decltype(x){1}
                                                         : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x != decltype(x){0} &&
                                                      y != decltype(y){0})
                                                         ? decltype(x){1}
                                                         : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

struct FloatAddFn {
  __device__ __forceinline__ float operator()(float x, float y) const {
    return Add(x, y);
  }
};

struct FloatSubFn {
  __device__ __forceinline__ float operator()(float x, float y) const {
    return Sub(x, y);
  }
};

struct FloatMulFn {
  __device__ __forceinline__ float operator()(float x, float y) const {
    return Mul(x, y);
  }
};

struct FloatDivFn {
  __device__ __forceinline__ float operator()(float x, float y) const {
    return Div(x, y);
  }
};

template <typename TA, typename TB, typename Func>
std::shared_ptr<Tensor> TryLaunchBinaryForwardMixedFP32(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    Func fn) {
  constexpr int kVec = 4;
  constexpr size_t kAlignA = sizeof(TA) * kVec;
  constexpr size_t kAlignB = sizeof(TB) * kVec;
  const auto &a_dims = a->Dims();
  const auto &b_dims = b->Dims();
  const auto out_dims = ComputeBroadcastShape(a_dims, b_dims);
  const size_t num_elements = ComputeNumElements(out_dims);
  if (num_elements == 0) {
    return std::make_shared<Tensor>(out_dims, DataType::kFLOAT32,
                                    a->GetDevice());
  }

  auto get_stream = [&]() {
    auto device = a->GetDevice();
    return dynamic_cast<infini_train::core::cuda::CudaStream *>(
               infini_train::core::GetDeviceGuardImpl(device.type())
                   ->GetStream(device))
        ->cuda_stream();
  };

  const TA *a_ptr = static_cast<const TA *>(a->DataPtr());
  const TB *b_ptr = static_cast<const TB *>(b->DataPtr());
  if (ShapesEqual(a_dims, out_dims) && ShapesEqual(b_dims, out_dims) &&
      a->IsContiguous() && b->IsContiguous() &&
      num_elements >= static_cast<size_t>(kVec) &&
      (reinterpret_cast<uintptr_t>(a_ptr) % kAlignA == 0U) &&
      (reinterpret_cast<uintptr_t>(b_ptr) % kAlignB == 0U)) {
    auto output =
        std::make_shared<Tensor>(out_dims, DataType::kFLOAT32, a->GetDevice());
    float *out_ptr = static_cast<float *>(output->DataPtr());
    if (IsAligned16(out_ptr)) {
      const size_t num_vecs = num_elements / kVec;
      dim3 block_dims = ChooseBlockDims(num_vecs);
      dim3 grid_dims(std::min(CEIL_DIV(num_vecs, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryForwardMixedNoBroadcastVec4Kernel<TA, TB, Func>
          <<<grid_dims, block_dims, 0, get_stream()>>>(out_ptr, fn, a_ptr,
                                                       b_ptr, num_elements);
      return output;
    }
  }

  auto a_bcast = ComputeBroadcastStrides(a_dims, a->Strides(), out_dims);
  auto b_bcast = ComputeBroadcastStrides(b_dims, b->Strides(), out_dims);
  auto coalesced = CoalesceDimensions(out_dims, {a_bcast, b_bcast});
  const int ndim = static_cast<int>(coalesced.dims.size());
  const bool fits_u32 =
      num_elements <= static_cast<size_t>(std::numeric_limits<uint32_t>::max());
  if (fits_u32 && ndim >= 1 && ndim <= kMaxBroadcastDims) {
    const auto &dims = coalesced.dims;
    const auto &as = coalesced.strides_list[0];
    const auto &bs = coalesced.strides_list[1];
    const int outer_ndim = ndim - 1;
    const int64_t cols = dims[outer_ndim];
    if (as[outer_ndim] == 1 && bs[outer_ndim] == 1 && cols >= kVec &&
        (cols % kVec) == 0 &&
        (reinterpret_cast<uintptr_t>(a_ptr) % kAlignA == 0U) &&
        (reinterpret_cast<uintptr_t>(b_ptr) % kAlignB == 0U) &&
        OuterStridesAligned(as, outer_ndim, kVec) &&
        OuterStridesAligned(bs, outer_ndim, kVec)) {
      auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32,
                                             a->GetDevice());
      float *out_ptr = static_cast<float *>(output->DataPtr());
      if (IsAligned16(out_ptr)) {
        const int64_t outer_rows = static_cast<int64_t>(num_elements) / cols;
        const BinaryStridedFastMeta outer_meta =
            MakeBinaryFastMeta(dims, as, bs, outer_ndim);
        const int64_t vec_cols = cols / kVec;
        const dim3 bdim = Pick2DBlock(vec_cols);
        const int gx = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(vec_cols, bdim.x), 65535));
        const int gy = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(outer_rows, bdim.y), 65535));
        BinaryForwardMixedNDContigLastVec1Kernel<TA, TB, Func>
            <<<dim3(gx, gy), bdim, 0, get_stream()>>>(
                out_ptr, fn, outer_rows, cols, outer_meta, a_ptr, b_ptr);
        return output;
      }
    }
  }
  return nullptr;
}

template <typename Func>
std::shared_ptr<Tensor> TryBinaryForwardMixedFP32(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    Func fn) {
  const DataType a_dtype = a->Dtype();
  const DataType b_dtype = b->Dtype();
  if (a_dtype == b_dtype) {
    return nullptr;
  }
  if (a_dtype == DataType::kFLOAT32 && b_dtype == DataType::kBFLOAT16) {
    return TryLaunchBinaryForwardMixedFP32<float, nv_bfloat16>(a, b, fn);
  }
  if (a_dtype == DataType::kBFLOAT16 && b_dtype == DataType::kFLOAT32) {
    return TryLaunchBinaryForwardMixedFP32<nv_bfloat16, float>(a, b, fn);
  }
  if (a_dtype == DataType::kFLOAT32 && b_dtype == DataType::kFLOAT16) {
    return TryLaunchBinaryForwardMixedFP32<float, half>(a, b, fn);
  }
  if (a_dtype == DataType::kFLOAT16 && b_dtype == DataType::kFLOAT32) {
    return TryLaunchBinaryForwardMixedFP32<half, float>(a, b, fn);
  }
  return nullptr;
}

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  if (auto out = TryBinaryForwardMixedFP32(a, b, FloatAddFn{})) {
    return out;
  }
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Add(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  auto fn = [] __device__(auto x, auto y) { return decltype(x){1}; };
  return BinaryBackward(grad_output, nullptr, nullptr, a_dims, b_dims, fn, fn);
}

std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  DISPATCH(a->Dtype(), return UnaryForward(
                           a,
                           [scalar] __device__(auto x) {
                             return Add(x, static_cast<decltype(x)>(scalar));
                           });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AddScalarBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, nullptr,
                                [] __device__(auto x) {
                                  return common::cuda::Cast<decltype(x)>(1);
                                });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  if (auto out = TryBinaryForwardMixedFP32(a, b, FloatSubFn{})) {
    return out;
  }
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Sub(x, y); });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  auto fn_a = [] __device__(auto x, auto y) { return decltype(x){1}; };
  auto fn_b = [] __device__(auto x, auto y) { return decltype(x){-1}; };
  return BinaryBackward(grad_output, nullptr, nullptr, a_dims, b_dims, fn_a,
                        fn_b);
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  if (auto out = TryBinaryForwardMixedFP32(a, b, FloatMulFn{})) {
    return out;
  }
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Mul(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  DISPATCH_WITH_DEFAULT(
      grad_output->Dtype(), return BinaryBackward(
                                grad_output, a, b, a->Dims(), b->Dims(),
                                [] __device__(auto, auto y) { return y; },
                                [] __device__(auto x, auto) { return x; });
      , WRAP({
        LOG_LOC(FATAL, "CUDA MulBackward: 'Unsupported data type'");
        return {nullptr, nullptr};
      }),
      INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  DISPATCH(a->Dtype(), return UnaryForward(
                           a,
                           [scalar] __device__(auto x) {
                             return Mul(x, static_cast<decltype(x)>(scalar));
                           });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> MulScalarBackward(
    const std::shared_ptr<Tensor> &grad_output, float scalar) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, nullptr,
                                [scalar] __device__(auto x) {
                                  return static_cast<decltype(x)>(scalar);
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> MulScalarBackwardWithDtype(
    const std::shared_ptr<Tensor> &grad_output, float scalar,
    DataType out_dtype) {
  if (grad_output->Dtype() == DataType::kFLOAT32 &&
      grad_output->IsContiguous() &&
      (out_dtype == DataType::kBFLOAT16 || out_dtype == DataType::kFLOAT16)) {
    auto output = std::make_shared<Tensor>(grad_output->Dims(), out_dtype,
                                           grad_output->GetDevice());
    const size_t num_elements = output->NumElements();
    if (num_elements == 0) {
      return output;
    }
    auto device = output->GetDevice();
    const auto &cuda_stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();
    const float *in_ptr = static_cast<const float *>(grad_output->DataPtr());
    auto launch = [&]<typename Tdst>() {
      Tdst *out_ptr = static_cast<Tdst *>(output->DataPtr());
      if (num_elements >= 8 && IsAligned16(in_ptr) && IsAligned16(out_ptr)) {
        const size_t num_vecs = num_elements / 8;
        dim3 block_dims = ChooseBlockDims(num_vecs);
        dim3 grid_dims(std::min(CEIL_DIV(num_vecs, block_dims.x),
                                static_cast<size_t>(65535)));
        MulScalarBackwardCastVec8Kernel<Tdst>
            <<<grid_dims, block_dims, 0, cuda_stream>>>(out_ptr, in_ptr, scalar,
                                                        num_elements);
        return;
      }
      dim3 block_dims = ChooseBlockDims(num_elements);
      dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                              static_cast<size_t>(65535)));
      MulScalarBackwardCastScalarKernel<Tdst>
          <<<grid_dims, block_dims, 0, cuda_stream>>>(out_ptr, in_ptr, scalar,
                                                      num_elements);
    };
    if (out_dtype == DataType::kBFLOAT16) {
      launch.template operator()<nv_bfloat16>();
    } else {
      launch.template operator()<half>();
    }
    return output;
  }
  auto out = MulScalarBackward(grad_output, scalar);
  return out->Dtype() == out_dtype
             ? out
             : std::make_shared<Tensor>(out->To(out_dtype));
}

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  if (auto out = TryBinaryForwardMixedFP32(a, b, FloatDivFn{})) {
    return out;
  }
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Div(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  DISPATCH_WITH_DEFAULT(
      grad_output->Dtype(),
      return BinaryBackward(
          grad_output, a, b, a->Dims(), b->Dims(),
          [] __device__(auto, auto y) { return Reciprocal(y); },
          [] __device__(auto x, auto y) { return Div(Neg(x), Mul(y, y)); });
      , WRAP({
        LOG_LOC(FATAL, "CUDA DivBackward: 'Unsupported data type'");
        return {nullptr, nullptr};
      }),
      INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SigmoidForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Sigmoid(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SigmoidBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, output,
                                [] __device__(auto x) {
                                  return Mul(x, Sub(decltype(x){1}, x));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ELEMENTWISE_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ELEMENTWISE_KERNEL(NegForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(NegBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ReciprocalForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ReciprocalBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SinForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SinBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(CosForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(CosBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(TanhForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(TanhBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(PowForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(PowBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(RsqrtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(RsqrtBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ExpForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ExpBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LogForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LogBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(EqualsForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(EqualsScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LtScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LeForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LeScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GtScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GeForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GeScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(OrForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AndForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddScalarBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SubForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SubBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulScalarBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulScalarBackwardWithDtype)
REGISTER_CUDA_ELEMENTWISE_KERNEL(DivForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(DivBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SigmoidForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SigmoidBackward)

#undef REGISTER_CUDA_ELEMENTWISE_KERNEL
