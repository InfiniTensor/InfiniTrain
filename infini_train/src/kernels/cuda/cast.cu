#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kThreads = 256;

unsigned int CastBlocks(size_t count) {
  return static_cast<unsigned int>(
      std::min<size_t>(CEIL_DIV(count, kThreads), 65535));
}

template <typename T>
constexpr bool kReduced =
    std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, half>;

template <typename T>
using ReducedPair =
    std::conditional_t<std::is_same_v<T, half>, half2, nv_bfloat162>;

template <typename T, int Width>
struct alignas(sizeof(T) * Width) ReducedPack {
  ReducedPair<T> pairs[Width / 2];
};

template <typename T>
__device__ ReducedPair<T> PackPair(float x, float y) {
  if constexpr (std::is_same_v<T, half>) {
    return __float22half2_rn(make_float2(x, y));
  } else {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800) || defined(__HPCC__) || \
    defined(__MACA__)
    return __halves2bfloat162(__float2bfloat16(x), __float2bfloat16(y));
#else
    return __float22bfloat162_rn(make_float2(x, y));
#endif
  }
}

template <typename T>
__device__ float2 UnpackPair(ReducedPair<T> xy) {
  if constexpr (std::is_same_v<T, half>) {
    return __half22float2(xy);
  } else {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800) || defined(__HPCC__) || \
    defined(__MACA__)
    return make_float2(__bfloat162float(__low2bfloat16(xy)),
                       __bfloat162float(__high2bfloat16(xy)));
#else
    return __bfloat1622float2(xy);
#endif
  }
}

template <int Width, typename Dst, typename Src>
__device__ void CastPack(Dst *dst, const Src *src) {
  if constexpr (Width == 1) {
    *dst = common::cuda::Cast<Dst>(*src);
  } else if constexpr (std::is_same_v<Src, float>) {
    ReducedPack<Dst, Width> result;
#pragma unroll
    for (int i = 0; i < Width / 4; ++i) {
      const float4 v = reinterpret_cast<const float4 *>(src)[i];
      result.pairs[2 * i] = PackPair<Dst>(v.x, v.y);
      result.pairs[2 * i + 1] = PackPair<Dst>(v.z, v.w);
    }
    *reinterpret_cast<ReducedPack<Dst, Width> *>(dst) = result;
  } else {
    const auto pack = *reinterpret_cast<const ReducedPack<Src, Width> *>(src);
#pragma unroll
    for (int i = 0; i < Width / 4; ++i) {
      const float2 xy = UnpackPair<Src>(pack.pairs[2 * i]);
      const float2 zw = UnpackPair<Src>(pack.pairs[2 * i + 1]);
      reinterpret_cast<float4 *>(dst)[i] = make_float4(xy.x, xy.y, zw.x, zw.y);
    }
  }
}

template <typename Dst, typename Src>
__global__ void CastContiguousDirectKernel(Dst *dst, const Src *src,
                                           uint32_t count) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = common::cuda::Cast<Dst>(src[i]);
}

template <typename Dst, typename Src>
__global__ void CastContiguousVec4Kernel(Dst *dst, const Src *src,
                                         uint32_t count) {
  const uint32_t vec_count = count / 4;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < vec_count) {
    CastPack<4>(dst + static_cast<size_t>(i) * 4,
                src + static_cast<size_t>(i) * 4);
  } else if (i == vec_count) {
    for (uint32_t tail = vec_count * 4; tail < count; ++tail) {
      dst[tail] = common::cuda::Cast<Dst>(src[tail]);
    }
  }
}

template <int Width, typename Dst, typename Src>
__global__ void CastKernel(Dst *dst, const Src *src, size_t count) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < count / Width; i += step) {
    CastPack<Width>(dst + i * Width, src + i * Width);
  }
  if constexpr (Width > 1) {
    if (tid < count % Width) {
      const size_t tail = count - count % Width + tid;
      dst[tail] = common::cuda::Cast<Dst>(src[tail]);
    }
  }
}

template <typename Dst, typename Src>
__global__ void CastStridedKernel(
    Dst *dst, const Src *src, size_t count,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout layout) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    dst[i] = common::cuda::Cast<Dst>(
        src[CudaOffset(i, layout.ndim, layout.out_strides, layout.in_strides)]);
  }
}

// Short rows share a block. Wide rows use the whole block and amortize the
// outer address calculation across multiple vector loads per thread.
template <int Width, typename Dst, typename Src>
__global__ void CastStridedInnerContigKernel(
    Dst *dst, const Src *src, size_t rows, size_t inner,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout outer) {
  const size_t rows_per_block = blockDim.y;
  for (size_t row =
           static_cast<size_t>(blockIdx.x) * rows_per_block + threadIdx.y;
       row < rows; row += static_cast<size_t>(gridDim.x) * rows_per_block) {
    const auto offset =
        CudaOffset(row, outer.ndim, outer.out_strides, outer.in_strides);
    for (size_t col = threadIdx.x; col < inner / Width; col += blockDim.x) {
      CastPack<Width>(dst + row * inner + col * Width,
                      src + offset + col * Width);
    }
  }
}

template <typename T>
bool CastAligned(const T *ptr, size_t width) {
  return reinterpret_cast<uintptr_t>(ptr) %
             std::min<size_t>(16, sizeof(T) * width) ==
         0;
}

template <int Width, typename Dst, typename Src>
void LaunchInnerCast(Dst *dst, const Src *src, size_t rows, size_t inner,
                     const CudaUnaryLayout &outer, cudaStream_t stream) {
  const unsigned int lanes = inner / Width < 64 ? 8 : kThreads;
  const dim3 block(lanes, kThreads / lanes);
  const unsigned int grid = static_cast<unsigned int>(
      std::min<size_t>(CEIL_DIV(rows, block.y), 65535));
  CastStridedInnerContigKernel<Width>
      <<<grid, block, 0, stream>>>(dst, src, rows, inner, outer);
  CUDA_CHECK(cudaGetLastError());
}

template <typename Dst, typename Src>
void LaunchCast(const Tensor &input, Tensor &output, cudaStream_t stream) {
  const auto count = input.NumElements();
  auto *dst = static_cast<Dst *>(output.DataPtr());
  const auto *src = static_cast<const Src *>(input.DataPtr());
  constexpr bool paired = (std::is_same_v<Src, float> && kReduced<Dst>) ||
                          (std::is_same_v<Dst, float> && kReduced<Src>);
  // Vectorized widening casts write one contiguous float4 per thread.
  constexpr int kMaxWidth = sizeof(Dst) > sizeof(Src) ? 4 : 8;
  int width = 1;
  if constexpr (paired) {
    for (int candidate = kMaxWidth; candidate >= 4; candidate /= 2) {
      if (count >= static_cast<size_t>(candidate) &&
          CastAligned(src, candidate) && CastAligned(dst, candidate)) {
        width = candidate;
        break;
      }
    }
  }
  if (input.IsContiguous()) {
    if constexpr (sizeof(Dst) >= sizeof(Src)) {
      if (count <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        if constexpr (paired && sizeof(Dst) > sizeof(Src)) {
          if (width >= 4) {
            const auto grid = static_cast<unsigned int>(
                CEIL_DIV(count / 4 + (count % 4 != 0 ? 1 : 0), kThreads));
            CastContiguousVec4Kernel<Dst, Src><<<grid, kThreads, 0, stream>>>(
                dst, src, static_cast<uint32_t>(count));
            CUDA_CHECK(cudaGetLastError());
            return;
          }
        }
        const auto grid = static_cast<unsigned int>(CEIL_DIV(count, kThreads));
        CastContiguousDirectKernel<Dst, Src><<<grid, kThreads, 0, stream>>>(
            dst, src, static_cast<uint32_t>(count));
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    } else if constexpr (paired) {
      if constexpr (kMaxWidth == 8) {
        if (width == 8 && count >= 262144) {
          const auto grid = CastBlocks(count / 8);
          CastKernel<8><<<grid, kThreads, 0, stream>>>(dst, src, count);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
      }
      if (width >= 4) {
        constexpr unsigned int kSmallThreads = 128;
        const unsigned int block =
            count / 4 <= 32768 ? kSmallThreads : kThreads;
        const auto grid = static_cast<unsigned int>(
            std::min<size_t>(CEIL_DIV(count / 4, block), 65535));
        CastKernel<4><<<grid, block, 0, stream>>>(dst, src, count);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
    const auto grid = CastBlocks(count);
    CastKernel<1><<<grid, kThreads, 0, stream>>>(dst, src, count);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  auto layout = MakeCudaUnaryLayout(input.Dims(), input.Strides());
  if (layout.ndim >= 2 && layout.in_strides[layout.ndim - 1] == 1 &&
      layout.dims[layout.ndim - 1] >= 4) {
    const size_t inner = layout.dims[--layout.ndim];
    const size_t rows = count / inner;
    for (int d = 0; d < layout.ndim; ++d)
      layout.out_strides[d] /= static_cast<int64_t>(inner);
    if constexpr (paired) {
      for (; width >= 4; width /= 2) {
        if (inner % width != 0 ||
            !std::all_of(
                layout.in_strides, layout.in_strides + layout.ndim,
                [width](int64_t stride) { return stride % width == 0; }))
          continue;
        if constexpr (kMaxWidth == 8) {
          if (width == 8) {
            LaunchInnerCast<8>(dst, src, rows, inner, layout, stream);
            return;
          }
        }
        LaunchInnerCast<4>(dst, src, rows, inner, layout, stream);
        return;
      }
    }
    LaunchInnerCast<1>(dst, src, rows, inner, layout, stream);
    return;
  }
  CastStridedKernel<<<CastBlocks(count), kThreads, 0, stream>>>(dst, src, count,
                                                                layout);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  const size_t count = input->NumElements();
  if (!count) return output;
  const auto device = input->GetDevice();
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  if (dtype == DataType::kBFLOAT16 && input->Dtype() == DataType::kFLOAT32) {
    LaunchCast<nv_bfloat16, float>(*input, *output, stream);
    return output;
  }
  if (dtype == DataType::kFLOAT32 && input->Dtype() == DataType::kBFLOAT16) {
    LaunchCast<float, nv_bfloat16>(*input, *output, stream);
    return output;
  }
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      dtype,
      [&]<typename Dst>() {
        core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES,
                                     INFINI_LOGICAL_TYPES>(
            input->Dtype(),
            [&]<typename Src>() {
              LaunchCast<Dst, Src>(*input, *output, stream);
            },
            "CUDA Cast source");
      },
      "CUDA Cast destination");

  return output;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA, Cast,
                                  infini_train::kernels::cuda::Cast, true,
                                  false)
