#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "infini_train/include/common/common.h"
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

using common::cuda::DivMod;
using common::cuda::FastDivMod;
using common::cuda::MakeFastDivMod;

constexpr int kMaxCastStridedDims = 8;

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

template <typename T>
constexpr bool kIsF16OrBf16 =
    std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, half>;

template <typename Tdst, typename Tsrc>
constexpr bool kIsVec8CastPair =
    (kIsF16OrBf16<Tsrc> && std::is_same_v<Tdst, float>) ||
    (std::is_same_v<Tsrc, float> && kIsF16OrBf16<Tdst>);

struct CastStridedMeta {
  int ndim;
  int64_t out_strides[kMaxCastStridedDims];
  int64_t src_strides[kMaxCastStridedDims];
};

struct CastStridedFastMeta {
  int ndim;
  FastDivMod div[kMaxCastStridedDims];
  int64_t src_strides[kMaxCastStridedDims];
};

inline dim3 Pick2DBlock(int64_t vec_cols) {
  int tx = 4;
  while (tx < 256 && tx < vec_cols) {
    tx <<= 1;
  }
  return dim3(tx, 256 / tx);
}

inline CastStridedFastMeta MakeCastFastMeta(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &src_strides,
    int ndim) {
  CastStridedFastMeta meta{};
  meta.ndim = ndim;
  for (int d = 0; d < ndim; ++d) {
    meta.div[d] = MakeFastDivMod(static_cast<uint32_t>(dims[d]));
    meta.src_strides[d] = src_strides[d];
  }
  return meta;
}

__device__ __forceinline__ int64_t
ComputeStridedOffset(uint32_t rem, const CastStridedFastMeta &meta) {
  if (meta.ndim == 0) {
    return 0;
  }
  int64_t off = 0;
  for (int d = meta.ndim - 1; d > 0; --d) {
    uint32_t q = 0U;
    uint32_t coord = 0U;
    DivMod(meta.div[d], rem, q, coord);
    off += static_cast<int64_t>(coord) * meta.src_strides[d];
    rem = q;
  }
  off += static_cast<int64_t>(rem) * meta.src_strides[0];
  return off;
}

template <typename Tdst, typename Tsrc>
__device__ __forceinline__ void Cast8Aligned(Tdst *__restrict__ dst,
                                             const Tsrc *__restrict__ src) {
  if constexpr (kIsF16OrBf16<Tsrc> && std::is_same_v<Tdst, float>) {
    using InVec = AlignedVec<Tsrc, 8>;
    using OutVec = AlignedVec<float, 4>;
    const InVec in_v = *reinterpret_cast<const InVec *>(src);
    OutVec o0;
    OutVec o1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o0.val[i] = common::cuda::Cast<float>(in_v.val[i]);
      o1.val[i] = common::cuda::Cast<float>(in_v.val[i + 4]);
    }
    *reinterpret_cast<OutVec *>(dst) = o0;
    *reinterpret_cast<OutVec *>(dst + 4) = o1;
  } else {
    using InVec = AlignedVec<float, 4>;
    using OutVec = AlignedVec<Tdst, 8>;
    const InVec i0 = *reinterpret_cast<const InVec *>(src);
    const InVec i1 = *reinterpret_cast<const InVec *>(src + 4);
    OutVec out_v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out_v.val[i] = common::cuda::Cast<Tdst>(i0.val[i]);
      out_v.val[i + 4] = common::cuda::Cast<Tdst>(i1.val[i]);
    }
    *reinterpret_cast<OutVec *>(dst) = out_v;
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *__restrict__ dst, const Tsrc *__restrict__ src,
                           size_t num_elements, size_t offset) {
  const size_t idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x + offset;
  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

// 128-bit vectorized contiguous cast for BF16/FP16 <-> FP32 (8 elems/thread).
template <typename Tdst, typename Tsrc>
__global__ void CastContigVec8Kernel(Tdst *__restrict__ dst,
                                     const Tsrc *__restrict__ src,
                                     size_t num_elements) {
  const size_t num_vecs = num_elements / 8;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * 8;
    Cast8Aligned(dst + base, src + base);
  }
  const size_t tail_start = num_vecs * 8;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

// 128-bit vectorized strided cast when innermost dim is contiguous
// (src_stride[-1] == 1), e.g., transposed/expanded Q/K/V and dQ/dK before GEMM.
template <typename Tdst, typename Tsrc>
__global__ void CastStridedContigLastVec8Kernel(Tdst *__restrict__ dst,
                                                const Tsrc *__restrict__ src,
                                                int64_t outer_rows,
                                                int64_t cols,
                                                CastStridedFastMeta meta) {
  const int64_t vec_cols = cols / 8;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       r < outer_rows; r += row_step) {
    const Tsrc *src_row =
        src + ComputeStridedOffset(static_cast<uint32_t>(r), meta);
    Tdst *dst_row = dst + r * cols;
    for (int64_t vc =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vc < vec_cols; vc += col_step) {
      Cast8Aligned(dst_row + vc * 8, src_row + vc * 8);
    }
  }
}

// 128-bit vectorized strided cast for stride[-1] == 2 (BF16/FP16 -> FP32),
// e.g., interleaved RoPE even/odd slices (phase in {0, 1}). Each thread loads
// 8 contiguous elements (16 B) and writes 4 FP32 outputs (16 B).
template <typename Tsrc>
__global__ void CastStridedStride2Vec4Kernel(
    float *__restrict__ dst, const Tsrc *__restrict__ src_aligned_base,
    int phase, int64_t outer_rows, int64_t cols, CastStridedFastMeta meta) {
  using InVec = AlignedVec<Tsrc, 8>;
  using OutVec = AlignedVec<float, 4>;
  const int64_t vec_cols = cols / 4;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       r < outer_rows; r += row_step) {
    const Tsrc *src_row =
        src_aligned_base + ComputeStridedOffset(static_cast<uint32_t>(r), meta);
    float *dst_row = dst + r * cols;
    for (int64_t vc =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         vc < vec_cols; vc += col_step) {
      const InVec in_v = *reinterpret_cast<const InVec *>(src_row + vc * 8);
      OutVec out_v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out_v.val[i] = common::cuda::Cast<float>(in_v.val[2 * i + phase]);
      }
      *reinterpret_cast<OutVec *>(dst_row + vc * 4) = out_v;
    }
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastStridedFastKernel(Tdst *__restrict__ dst,
                                      const Tsrc *__restrict__ src,
                                      CastStridedFastMeta meta,
                                      size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const int64_t src_off =
        ComputeStridedOffset(static_cast<uint32_t>(idx), meta);
    dst[idx] = common::cuda::Cast<Tdst>(src[src_off]);
  }
}

template <typename T>
using RawTileStorage =
    std::conditional_t<sizeof(T) == 1, uint8_t,
                       std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>>;

// General 32x32 (+1 padded) shared-memory tiled transpose-cast for strided
// tensors where the penultimate dimension is contiguous (src_stride[-2] == 1).
template <typename Tdst, typename Tsrc>
__global__ void CastStridedTransposeKernel(Tdst *__restrict__ dst,
                                           const Tsrc *__restrict__ src,
                                           int64_t batches, int64_t rows,
                                           int64_t cols, int64_t col_stride,
                                           CastStridedFastMeta batch_meta) {
  static_assert(sizeof(Tsrc) == 1 || sizeof(Tsrc) == 2 || sizeof(Tsrc) == 4);
  constexpr bool kStoreDstInTile =
      (sizeof(Tdst) == 1 || sizeof(Tdst) == 2 || sizeof(Tdst) == 4) &&
      (sizeof(Tdst) < sizeof(Tsrc));
  using TileValT = std::conditional_t<kStoreDstInTile, Tdst, Tsrc>;
  using RawT = RawTileStorage<TileValT>;
  constexpr int kTile = 32;
  constexpr int kBlockRows = 8;
  __shared__ RawT tile[kTile][kTile + 1];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int64_t mat_elems = rows * cols;
  const int64_t r_step = static_cast<int64_t>(gridDim.y) * kTile;
  const int64_t c_step = static_cast<int64_t>(gridDim.x) * kTile;
  const int64_t b_step = static_cast<int64_t>(gridDim.z);

  for (int64_t b = static_cast<int64_t>(blockIdx.z); b < batches; b += b_step) {
    const int64_t src_b_off =
        batch_meta.ndim > 0
            ? ComputeStridedOffset(static_cast<uint32_t>(b), batch_meta)
            : 0;
    const Tsrc *src_b = src + src_b_off;
    Tdst *dst_b = dst + b * mat_elems;

    for (int64_t r0 = static_cast<int64_t>(blockIdx.y) * kTile; r0 < rows;
         r0 += r_step) {
      const int64_t r_load = r0 + tx;
      for (int64_t c0 = static_cast<int64_t>(blockIdx.x) * kTile; c0 < cols;
           c0 += c_step) {
        if (r_load < rows) {
#pragma unroll
          for (int i = 0; i < kTile; i += kBlockRows) {
            const int64_t c_load = c0 + ty + i;
            if (c_load < cols) {
              RawT bits{};
              if constexpr (kStoreDstInTile) {
                const Tdst conv = common::cuda::Cast<Tdst>(
                    src_b[c_load * col_stride + r_load]);
                std::memcpy(&bits, &conv, sizeof(Tdst));
              } else {
                std::memcpy(&bits, src_b + c_load * col_stride + r_load,
                            sizeof(Tsrc));
              }
              tile[tx][ty + i] = bits;
            }
          }
        }
        __syncthreads();

        const int64_t c_store = c0 + tx;
        if (c_store < cols) {
#pragma unroll
          for (int i = 0; i < kTile; i += kBlockRows) {
            const int64_t r_store = r0 + ty + i;
            if (r_store < rows) {
              const RawT bits = tile[ty + i][tx];
              TileValT val{};
              std::memcpy(&val, &bits, sizeof(TileValT));
              if constexpr (kStoreDstInTile) {
                dst_b[r_store * cols + c_store] = val;
              } else {
                dst_b[r_store * cols + c_store] = common::cuda::Cast<Tdst>(val);
              }
            }
          }
        }
        if (c0 + c_step < cols || r0 + r_step < rows || b + b_step < batches) {
          __syncthreads();
        }
      }
    }
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastStridedKernel(Tdst *__restrict__ dst,
                                  const Tsrc *__restrict__ src,
                                  CastStridedMeta meta, size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t src_off = 0;
#pragma unroll
    for (int d = 0; d < kMaxCastStridedDims; ++d) {
      if (d >= meta.ndim) {
        break;
      }
      const int64_t coord = rem / meta.out_strides[d];
      rem %= meta.out_strides[d];
      src_off += coord * meta.src_strides[d];
    }
    dst[idx] = common::cuda::Cast<Tdst>(src[src_off]);
  }
}

bool TryGetStride2AlignedPhase(const std::shared_ptr<Tensor> &input,
                               size_t elem_size,
                               const std::vector<int64_t> &dims,
                               const std::vector<int64_t> &strides,
                               int outer_ndim, int64_t cols, int &phase) {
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
  const size_t total_elems = static_cast<size_t>(max_outer_off + tail_elems);
  const size_t fwd_bytes = total_elems * elem_size;
  return src_addr <= buf_end && fwd_bytes <= buf_end - src_addr;
}

}  // namespace

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto dst_tensor =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return dst_tensor;
  }

  dim3 block_dims(256);
  if (!input->IsContiguous()) {
    const auto coalesced =
        CoalesceDimensions(input->Dims(), {input->Strides()});
    const int ndim = static_cast<int>(coalesced.dims.size());
    if (ndim <= kMaxCastStridedDims) {
      const auto &dims = coalesced.dims;
      const auto &src_strides = coalesced.strides_list[0];
      const bool fits_u32 =
          num_elements <=
          static_cast<size_t>(std::numeric_limits<uint32_t>::max());
      const int outer_ndim = ndim - 1;
      const int64_t cols = (ndim > 0) ? dims[outer_ndim] : 1;
      const int64_t outer_rows =
          (cols > 0) ? static_cast<int64_t>(num_elements) / cols : 0;
      const int64_t inner_stride = (ndim > 0) ? src_strides[outer_ndim] : 0;

      bool outer_strides_aligned8 = true;
      for (int d = 0; d < outer_ndim; ++d) {
        if ((src_strides[d] % 8) != 0) {
          outer_strides_aligned8 = false;
          break;
        }
      }

      core::cuda::DispatchCudaFunc<
          DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
          DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
          {dtype, input->Dtype()},
          [=, &input, &dims, &src_strides]<typename Tdst, typename Tsrc>() {
            auto *dst = static_cast<Tdst *>(dst_tensor->DataPtr());
            const auto *src = static_cast<const Tsrc *>(input->DataPtr());
            const bool ptrs_aligned16 =
                (reinterpret_cast<uintptr_t>(dst) % 16U == 0U) &&
                (reinterpret_cast<uintptr_t>(src) % 16U == 0U);

            if constexpr (kIsVec8CastPair<Tdst, Tsrc>) {
              if (fits_u32 && ndim >= 2 && inner_stride == 1 && cols >= 8 &&
                  (cols % 8) == 0 && ptrs_aligned16 && outer_strides_aligned8) {
                const CastStridedFastMeta outer_meta =
                    MakeCastFastMeta(dims, src_strides, outer_ndim);
                const int64_t vec_cols = cols / 8;
                const dim3 b = Pick2DBlock(vec_cols);
                const int gx = static_cast<int>(
                    std::min<int64_t>(CEIL_DIV(vec_cols, b.x), 65535));
                const int gy = static_cast<int>(
                    std::min<int64_t>(CEIL_DIV(outer_rows, b.y), 65535));
                CastStridedContigLastVec8Kernel<Tdst, Tsrc>
                    <<<dim3(gx, gy), b, 0, cuda_stream>>>(dst, src, outer_rows,
                                                          cols, outer_meta);
                return;
              }
            }

            if constexpr (kIsF16OrBf16<Tsrc> && std::is_same_v<Tdst, float>) {
              int phase = 0;
              if (fits_u32 && ndim >= 1 && inner_stride == 2 && cols >= 4 &&
                  (cols % 4) == 0 &&
                  (reinterpret_cast<uintptr_t>(dst) % 16U == 0U) &&
                  TryGetStride2AlignedPhase(input, sizeof(Tsrc), dims,
                                            src_strides, outer_ndim, cols,
                                            phase)) {
                const CastStridedFastMeta outer_meta =
                    MakeCastFastMeta(dims, src_strides, outer_ndim);
                const int64_t vec_cols = cols / 4;
                const dim3 b = Pick2DBlock(vec_cols);
                const int gx = static_cast<int>(
                    std::min<int64_t>(CEIL_DIV(vec_cols, b.x), 65535));
                const int gy = static_cast<int>(
                    std::min<int64_t>(CEIL_DIV(outer_rows, b.y), 65535));
                CastStridedStride2Vec4Kernel<Tsrc>
                    <<<dim3(gx, gy), b, 0, cuda_stream>>>(
                        dst, src - phase, phase, outer_rows, cols, outer_meta);
                return;
              }
            }

            if constexpr (sizeof(Tsrc) == 1 || sizeof(Tsrc) == 2 ||
                          sizeof(Tsrc) == 4) {
              if (fits_u32 && ndim >= 2 && src_strides[ndim - 2] == 1 &&
                  inner_stride != 1) {
                const int batch_ndim = ndim - 2;
                const int64_t rows = dims[ndim - 2];
                const int64_t batches =
                    static_cast<int64_t>(num_elements) / (rows * cols);
                const CastStridedFastMeta batch_meta =
                    MakeCastFastMeta(dims, src_strides, batch_ndim);
                constexpr int64_t kTile = 32;
                const int gx = static_cast<int>(
                    std::min<int64_t>(CEIL_DIV(cols, kTile), 65535));
                const int gy = static_cast<int>(
                    std::min<int64_t>(CEIL_DIV(rows, kTile), 65535));
                const int gz =
                    static_cast<int>(std::min<int64_t>(batches, 65535));
                CastStridedTransposeKernel<Tdst, Tsrc>
                    <<<dim3(gx, gy, gz), dim3(32, 8), 0, cuda_stream>>>(
                        dst, src, batches, rows, cols, inner_stride,
                        batch_meta);
                return;
              }
            }

            dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                                    static_cast<size_t>(65535)));
            if (fits_u32) {
              const CastStridedFastMeta meta =
                  MakeCastFastMeta(dims, src_strides, ndim);
              CastStridedFastKernel<Tdst, Tsrc>
                  <<<grid_dims, block_dims, 0, cuda_stream>>>(dst, src, meta,
                                                              num_elements);
              return;
            }

            CastStridedMeta meta{};
            meta.ndim = ndim;
            const auto out_strides = ComputeContiguousStrides(dims);
            for (int d = 0; d < ndim; ++d) {
              meta.out_strides[d] = out_strides[d];
              meta.src_strides[d] = src_strides[d];
            }
            CastStridedKernel<Tdst, Tsrc>
                <<<grid_dims, block_dims, 0, cuda_stream>>>(dst, src, meta,
                                                            num_elements);
          },
          "CUDA Cast (strided)");
      return dst_tensor;
    }
    input = input->EnsureContiguous("Cast", FallbackReason::kUnsupportedRank,
                                    "Cast ndim > 8");
  }

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto *dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        const auto *src = static_cast<const Tsrc *>(input->DataPtr());
        if constexpr (kIsVec8CastPair<Tdst, Tsrc>) {
          if (num_elements >= 8 &&
              (reinterpret_cast<uintptr_t>(dst) % 16U == 0U) &&
              (reinterpret_cast<uintptr_t>(src) % 16U == 0U)) {
            const size_t num_vecs = num_elements / 8;
            dim3 vec_grid(std::min(CEIL_DIV(num_vecs, block_dims.x),
                                   static_cast<size_t>(65535)));
            CastContigVec8Kernel<Tdst, Tsrc>
                <<<vec_grid, block_dims, 0, cuda_stream>>>(dst, src,
                                                           num_elements);
            return;
          }
        }

        dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
        const size_t step = static_cast<size_t>(grid_dims.x) * block_dims.x;
        for (size_t offset = 0; offset < num_elements; offset += step) {
          CastKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
              dst, src, num_elements, offset);
        }
      },
      "CUDA Cast");

  return dst_tensor;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)

#undef REGISTER_CUDA_CAST_KERNEL
