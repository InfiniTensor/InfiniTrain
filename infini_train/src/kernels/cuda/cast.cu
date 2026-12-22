#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {

template <typename T, int N>
struct __align__(sizeof(T) * N) CastAlignedVec {
  T val[N];
};

__global__ void CastFloatToBF16Vec8Kernel(nv_bfloat16 *__restrict__ dst,
                                          const float *__restrict__ src,
                                          size_t num_elements) {
  const size_t num_vecs = num_elements / 8;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  const auto *src4 = reinterpret_cast<const float4 *>(src);
  auto *dst4 = reinterpret_cast<uint4 *>(dst);
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const float4 a = src4[vid * 2];
    const float4 b = src4[vid * 2 + 1];
    nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(a.x, a.y));
    nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(a.z, a.w));
    nv_bfloat162 p2 = __float22bfloat162_rn(make_float2(b.x, b.y));
    nv_bfloat162 p3 = __float22bfloat162_rn(make_float2(b.z, b.w));
    uint4 packed;
    packed.x = *reinterpret_cast<const uint32_t *>(&p0);
    packed.y = *reinterpret_cast<const uint32_t *>(&p1);
    packed.z = *reinterpret_cast<const uint32_t *>(&p2);
    packed.w = *reinterpret_cast<const uint32_t *>(&p3);
    dst4[vid] = packed;
  }

  const size_t tail_start = num_vecs * 8;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    dst[idx] = __float2bfloat16_rn(src[idx]);
  }
}

__global__ void CastBF16ToFloatVec8Kernel(float *__restrict__ dst,
                                          const nv_bfloat16 *__restrict__ src,
                                          size_t num_elements) {
  const size_t num_vecs = num_elements / 8;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  const auto *src4 = reinterpret_cast<const uint4 *>(src);
  auto *dst4 = reinterpret_cast<float4 *>(dst);
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const uint4 packed = src4[vid];
    const float2 f0 =
        __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&packed.x));
    const float2 f1 =
        __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&packed.y));
    const float2 f2 =
        __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&packed.z));
    const float2 f3 =
        __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&packed.w));
    dst4[vid * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
    dst4[vid * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
  }

  const size_t tail_start = num_vecs * 8;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    dst[idx] = __bfloat162float(src[idx]);
  }
}

// Vectorized strided bf16->float kernel for innermost stride == 2 (RoPE
// even/odd slices). Loads 8 aligned bf16 elements via 128-bit uint4 and
// extracts either the 4 even (parity == 0) or 4 odd (parity == 1) elements into
// a 128-bit float4 store. For parity == 0, the final vector group is handled
// elementwise so we never read 1 element past the last valid element.
__global__ void CastStridedStep2BF16ToFloatKernel(
    float *__restrict__ dst, const nv_bfloat16 *__restrict__ aligned_src,
    const nv_bfloat16 *__restrict__ orig_src, size_t safe_vecs,
    size_t total_vecs, int parity, StridedIndex vec_layout,
    StridedIndex elem_layout) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const auto *src_u4 = reinterpret_cast<const uint4 *>(aligned_src);
  auto *dst_f4 = reinterpret_cast<float4 *>(dst);

  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < safe_vecs; vid += grid_stride) {
    const int64_t src_u4_idx = vec_layout.Offset(static_cast<int64_t>(vid));
    const uint4 packed = src_u4[src_u4_idx];
    const float2 f0 =
        __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&packed.x));
    const float2 f1 =
        __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&packed.y));
    const float2 f2 =
        __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&packed.z));
    const float2 f3 =
        __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&packed.w));
    if (parity == 0) {
      dst_f4[vid] = make_float4(f0.x, f1.x, f2.x, f3.x);
    } else {
      dst_f4[vid] = make_float4(f0.y, f1.y, f2.y, f3.y);
    }
  }

  const size_t tail_start = safe_vecs * 4;
  const size_t total_elems = total_vecs * 4;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < total_elems; idx += grid_stride) {
    dst[idx] = __bfloat162float(orig_src[elem_layout.Offset(idx)]);
  }
}

template <typename Tdst, typename Tsrc, int VecSize>
__global__ void CastContiguousVecKernel(Tdst *__restrict__ dst,
                                        const Tsrc *__restrict__ src,
                                        size_t num_elements) {
  using SrcVec = CastAlignedVec<Tsrc, VecSize>;
  using DstVec = CastAlignedVec<Tdst, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;
    const SrcVec s = *reinterpret_cast<const SrcVec *>(src + base);
    DstVec d;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      d.val[i] = common::cuda::Cast<Tdst>(s.val[i]);
    }
    *reinterpret_cast<DstVec *>(dst + base) = d;
  }

  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastContiguousScalarKernel(Tdst *__restrict__ dst,
                                           const Tsrc *__restrict__ src,
                                           size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

template <typename Tdst, typename Tsrc, int VecSize>
__global__ void CastStridedVecKernel(Tdst *__restrict__ dst,
                                     const Tsrc *__restrict__ src,
                                     size_t num_vecs, StridedIndex vec_layout) {
  using SrcVec = CastAlignedVec<Tsrc, VecSize>;
  using DstVec = CastAlignedVec<Tdst, VecSize>;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const int64_t src_vid = vec_layout.Offset(static_cast<int64_t>(vid));
    const SrcVec s = *reinterpret_cast<const SrcVec *>(src + src_vid * VecSize);
    DstVec d;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      d.val[i] = common::cuda::Cast<Tdst>(s.val[i]);
    }
    *reinterpret_cast<DstVec *>(dst + vid * VecSize) = d;
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastTransposeLast2DTiledKernel(
    Tdst *__restrict__ dst, const Tsrc *__restrict__ src, int64_t batch_count,
    int64_t batch_stride, int64_t M, int64_t N, int64_t src_n_stride) {
  constexpr int kTile = 16;
  __shared__ Tsrc tile[kTile][kTile + 1];

  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kTile;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kTile;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  for (int64_t batch = blockIdx.z; batch < batch_count; batch += gridDim.z) {
    const int64_t m_in = m0 + tx;
    const int64_t n_in = n0 + ty;
    if (m_in < M && n_in < N) {
      tile[tx][ty] = src[batch * batch_stride + n_in * src_n_stride + m_in];
    }
    __syncthreads();

    const int64_t n_out = n0 + tx;
    const int64_t m_out = m0 + ty;
    if (m_out < M && n_out < N) {
      dst[(batch * M + m_out) * N + n_out] =
          common::cuda::Cast<Tdst>(tile[ty][tx]);
    }
    __syncthreads();
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastStridedKernel(Tdst *__restrict__ dst,
                                  const Tsrc *__restrict__ src,
                                  size_t num_elements, StridedIndex layout) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    dst[idx] =
        common::cuda::Cast<Tdst>(src[layout.Offset(static_cast<int64_t>(idx))]);
  }
}

bool TryScaleStridedLayoutForVec(const StridedIndex &layout, int vec_size,
                                 StridedIndex *vec_layout) {
  if (layout.rank <= 0) {
    return false;
  }
  const int last = layout.rank - 1;
  if (layout.strides[last] != 1 || (layout.sizes[last] % vec_size) != 0) {
    return false;
  }
  for (int d = 0; d < last; ++d) {
    if ((layout.strides[d] % vec_size) != 0) {
      return false;
    }
  }
  *vec_layout = layout;
  vec_layout->sizes[last] /= vec_size;
  if (vec_layout->use_fast_divmod) {
    vec_layout->divmod[last].Init(
        static_cast<uint32_t>(vec_layout->sizes[last]));
  }
  for (int d = 0; d < last; ++d) {
    vec_layout->strides[d] /= vec_size;
  }
  return true;
}

bool TryScaleStridedLayoutForStep2Vec4(const StridedIndex &layout,
                                       StridedIndex *vec_layout) {
  if (layout.rank <= 0) {
    return false;
  }
  const int last = layout.rank - 1;
  if (layout.strides[last] != 2 || (layout.sizes[last] % 4) != 0) {
    return false;
  }
  for (int d = 0; d < last; ++d) {
    if ((layout.strides[d] % 8) != 0) {
      return false;
    }
  }
  *vec_layout = layout;
  vec_layout->sizes[last] /= 4;
  vec_layout->strides[last] = 1;
  if (vec_layout->use_fast_divmod) {
    vec_layout->divmod[last].Init(
        static_cast<uint32_t>(vec_layout->sizes[last]));
  }
  for (int d = 0; d < last; ++d) {
    vec_layout->strides[d] /= 8;
  }
  return true;
}

template <typename T>
inline constexpr bool kIsFastCastVecType =
    std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16> ||
    std::is_same_v<T, half>;

}  // namespace

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto dst_tensor =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return dst_tensor;
  }

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr size_t kBlockSize = 256;
  constexpr size_t kMaxGrid = 65535;

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() mutable {
        auto *dst = static_cast<Tdst *>(dst_tensor->DataPtr());

        if constexpr (kIsFastCastVecType<Tdst> && kIsFastCastVecType<Tsrc>) {
          const auto layout = PrepareStridedIndex(input, "Cast");
          const auto *src = static_cast<const Tsrc *>(input->DataPtr());

          if (layout.rank == 0) {
            if constexpr (std::is_same_v<Tdst, nv_bfloat16> &&
                          std::is_same_v<Tsrc, float>) {
              if (num_elements >= 8 &&
                  reinterpret_cast<uintptr_t>(dst) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(src) % 16 == 0) {
                const size_t num_vecs = num_elements / 8;
                const size_t grid =
                    std::min(CEIL_DIV(num_vecs, kBlockSize), kMaxGrid);
                CastFloatToBF16Vec8Kernel<<<grid, kBlockSize, 0, cuda_stream>>>(
                    dst, src, num_elements);
                return;
              }
            }
            if constexpr (std::is_same_v<Tdst, float> &&
                          std::is_same_v<Tsrc, nv_bfloat16>) {
              if (num_elements >= 8 &&
                  reinterpret_cast<uintptr_t>(dst) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(src) % 16 == 0) {
                const size_t num_vecs = num_elements / 8;
                const size_t grid =
                    std::min(CEIL_DIV(num_vecs, kBlockSize), kMaxGrid);
                CastBF16ToFloatVec8Kernel<<<grid, kBlockSize, 0, cuda_stream>>>(
                    dst, src, num_elements);
                return;
              }
            }
          } else if constexpr (std::is_same_v<Tdst, float> &&
                               std::is_same_v<Tsrc, nv_bfloat16>) {
            const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
            const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
            const bool even_aligned = (src_addr % 16 == 0);
            const bool odd_aligned =
                (src_addr % 16 == 2) && (input->StorageOffset() >= 1);
            StridedIndex vec_layout;
            if ((even_aligned || odd_aligned) && (dst_addr % 16 == 0) &&
                (num_elements % 4) == 0 &&
                TryScaleStridedLayoutForStep2Vec4(layout, &vec_layout)) {
              const size_t total_vecs = num_elements / 4;
              const int parity = even_aligned ? 0 : 1;
              const size_t safe_vecs = (parity == 0 && total_vecs > 0)
                                           ? (total_vecs - 1)
                                           : total_vecs;
              const nv_bfloat16 *aligned_src = even_aligned ? src : (src - 1);
              const size_t grid =
                  std::min(CEIL_DIV(total_vecs, kBlockSize), kMaxGrid);
              CastStridedStep2BF16ToFloatKernel<<<grid, kBlockSize, 0,
                                                  cuda_stream>>>(
                  dst, aligned_src, src, safe_vecs, total_vecs, parity,
                  vec_layout, layout);
              return;
            }
          }

          constexpr int kVec = 4;
          const bool aligned =
              (num_elements >= static_cast<size_t>(kVec)) &&
              (reinterpret_cast<uintptr_t>(dst) % (sizeof(Tdst) * kVec) == 0) &&
              (reinterpret_cast<uintptr_t>(src) % (sizeof(Tsrc) * kVec) == 0);

          if (layout.rank == 0) {
            if (aligned) {
              const size_t num_vecs = num_elements / kVec;
              const size_t grid =
                  std::min(CEIL_DIV(num_vecs, kBlockSize), kMaxGrid);
              CastContiguousVecKernel<Tdst, Tsrc, kVec>
                  <<<grid, kBlockSize, 0, cuda_stream>>>(dst, src,
                                                         num_elements);
              return;
            }
            const size_t grid =
                std::min(CEIL_DIV(num_elements, kBlockSize), kMaxGrid);
            CastContiguousScalarKernel<Tdst, Tsrc>
                <<<grid, kBlockSize, 0, cuda_stream>>>(dst, src, num_elements);
            return;
          }

          StridedIndex vec_layout;
          if (aligned && (num_elements % kVec) == 0 &&
              TryScaleStridedLayoutForVec(layout, kVec, &vec_layout)) {
            const size_t num_vecs = num_elements / kVec;
            const size_t grid =
                std::min(CEIL_DIV(num_vecs, kBlockSize), kMaxGrid);
            CastStridedVecKernel<Tdst, Tsrc, kVec>
                <<<grid, kBlockSize, 0, cuda_stream>>>(dst, src, num_vecs,
                                                       vec_layout);
            return;
          }

          if constexpr ((std::is_same_v<Tdst, nv_bfloat16> &&
                         std::is_same_v<Tsrc, float>) ||
                        (std::is_same_v<Tdst, float> &&
                         std::is_same_v<Tsrc, nv_bfloat16>) ||
                        (std::is_same_v<Tdst, half> &&
                         std::is_same_v<Tsrc, float>) ||
                        (std::is_same_v<Tdst, float> &&
                         std::is_same_v<Tsrc, half>)) {
            if ((layout.rank == 2 || layout.rank == 3) &&
                layout.strides[layout.rank - 2] == 1 &&
                layout.strides[layout.rank - 1] > 1) {
              const int64_t batch_count =
                  layout.rank == 3 ? layout.sizes[0] : 1;
              const int64_t batch_stride =
                  layout.rank == 3 ? layout.strides[0] : 0;
              const int64_t M = layout.sizes[layout.rank - 2];
              const int64_t N = layout.sizes[layout.rank - 1];
              const int64_t src_n_stride = layout.strides[layout.rank - 1];
              constexpr int kTile = 16;
              if (M >= 8 && N >= 8 && M <= 65535LL * kTile &&
                  N <= 65535LL * kTile) {
                const dim3 block(kTile, kTile);
                const dim3 grid(
                    static_cast<unsigned int>((N + kTile - 1) / kTile),
                    static_cast<unsigned int>((M + kTile - 1) / kTile),
                    static_cast<unsigned int>(
                        std::min<int64_t>(batch_count, 65535)));
                CastTransposeLast2DTiledKernel<Tdst, Tsrc>
                    <<<grid, block, 0, cuda_stream>>>(dst, src, batch_count,
                                                      batch_stride, M, N,
                                                      src_n_stride);
                return;
              }
            }
          }

          const size_t grid =
              std::min(CEIL_DIV(num_elements, kBlockSize), kMaxGrid);
          CastStridedKernel<Tdst, Tsrc><<<grid, kBlockSize, 0, cuda_stream>>>(
              dst, src, num_elements, layout);
          return;
        }

        if (!input->IsContiguous()) {
          input = input->Detach()->Contiguous();
        }
        const auto *src = static_cast<const Tsrc *>(input->DataPtr());
        const size_t grid =
            std::min(CEIL_DIV(num_elements, kBlockSize), kMaxGrid);
        CastContiguousScalarKernel<Tdst, Tsrc>
            <<<grid, kBlockSize, 0, cuda_stream>>>(dst, src, num_elements);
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
