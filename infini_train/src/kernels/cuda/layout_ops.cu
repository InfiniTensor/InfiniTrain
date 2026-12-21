#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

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
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {
namespace {

constexpr unsigned kBlockSize = 256;

unsigned GridSize(size_t count) {
  return static_cast<unsigned>(
      std::min<size_t>(CEIL_DIV(count, kBlockSize), 65535));
}

template <typename Word>
__global__ void CopyInnerRowsKernel(
    Word *dst, const Word *src,
    const INFINITRAIN_GRID_CONSTANT CudaBinaryLayout outer, size_t rows,
    size_t width) {
  for (size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    int64_t dst_base, src_base;
    CudaOffsets2(row, outer.ndim, outer.out_strides, outer.a_strides,
                 outer.b_strides, dst_base, src_base);
    for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
      dst[dst_base + col] = src[src_base + col];
    }
  }
}

template <typename Word, typename Index>
__global__ void CopyShortRowsKernel(
    Word *dst, const Word *src,
    const INFINITRAIN_GRID_CONSTANT CudaBinaryLayout outer, size_t count,
    Index width) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const Index row = static_cast<Index>(i) / width;
    const Index col = static_cast<Index>(i) - row * width;
    int64_t dst_base, src_base;
    CudaOffsets2(row, outer.ndim, outer.out_strides, outer.a_strides,
                 outer.b_strides, dst_base, src_base);
    dst[dst_base + col] = src[src_base + col];
  }
}

template <typename Word>
bool TryCopyInner(void *dst, const void *src, size_t item_bytes,
                  CudaBinaryLayout outer, size_t count, cudaStream_t stream) {
  if (sizeof(Word) < item_bytes ||
      reinterpret_cast<uintptr_t>(dst) % sizeof(Word) ||
      reinterpret_cast<uintptr_t>(src) % sizeof(Word))
    return false;
  const int64_t lanes = static_cast<int64_t>(sizeof(Word) / item_bytes);
  const int64_t inner = outer.dims[--outer.ndim];
  if (inner % lanes) return false;
  for (int d = 0; d < outer.ndim; ++d) {
    if (outer.a_strides[d] % lanes || outer.b_strides[d] % lanes) return false;
    outer.out_strides[d] /= inner;
    outer.a_strides[d] /= lanes;
    outer.b_strides[d] /= lanes;
  }
  const size_t width = inner / lanes;
  const size_t rows = count / inner;
  auto *out = static_cast<Word *>(dst);
  auto *in = static_cast<const Word *>(src);
  if (width >= 64) {
    const auto blocks = static_cast<unsigned>(std::min<size_t>(rows, 65535));
    CopyInnerRowsKernel<<<blocks, kBlockSize, 0, stream>>>(out, in, outer, rows,
                                                           width);
    CUDA_CHECK(cudaGetLastError());
  } else if (rows * width <= UINT32_MAX) {
    CopyShortRowsKernel<<<GridSize(rows * width), kBlockSize, 0, stream>>>(
        out, in, outer, rows * width, static_cast<uint32_t>(width));
    CUDA_CHECK(cudaGetLastError());
  } else {
    CopyShortRowsKernel<<<GridSize(rows * width), kBlockSize, 0, stream>>>(
        out, in, outer, rows * width, width);
    CUDA_CHECK(cudaGetLastError());
  }
  return true;
}

template <typename Word>
__global__ void CopyTransposeKernel(Word *dst, const Word *src, int64_t rows,
                                    int64_t cols) {
  __shared__ Word tile[32][33];
  for (int64_t y = static_cast<int64_t>(blockIdx.y) * 32; y < rows;
       y += static_cast<int64_t>(gridDim.y) * 32) {
    for (int64_t x = static_cast<int64_t>(blockIdx.x) * 32; x < cols;
         x += static_cast<int64_t>(gridDim.x) * 32) {
      for (int j = threadIdx.y; j < 32; j += 8) {
        if (y + j < rows && x + threadIdx.x < cols)
          tile[j][threadIdx.x] = src[(y + j) * cols + x + threadIdx.x];
      }
      __syncthreads();
      for (int j = threadIdx.y; j < 32; j += 8) {
        if (x + j < cols && y + threadIdx.x < rows)
          dst[(x + j) * rows + y + threadIdx.x] = tile[threadIdx.x][j];
      }
      __syncthreads();
    }
  }
}

template <typename T>
__global__ void StridedCopyKernel(
    T *__restrict__ dst, const T *__restrict__ src,
    const INFINITRAIN_GRID_CONSTANT CudaBinaryLayout layout,
    size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    int64_t dst_off = 0;
    int64_t src_off = 0;
    CudaOffsets2(idx, layout.ndim, layout.out_strides, layout.a_strides,
                 layout.b_strides, dst_off, src_off);
    dst[dst_off] = src[src_off];
  }
}

// The reduction axis separates contiguous inner slices. Preserve the scalar
// kernel's summation order independently for each lane.
template <typename T, typename AccumT, typename Word>
__global__ void ExpandInnerKernel(
    Word *output, const Word *grad,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout outer, size_t rows,
    size_t width, int64_t red_stride, unsigned repeats) {
  for (size_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t base =
        CudaOffset(row, outer.ndim, outer.out_strides, outer.in_strides);
    for (size_t col =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < width; col += static_cast<size_t>(gridDim.x) * blockDim.x) {
      if constexpr (std::is_same_v<Word, float4>) {
        float4 sum{};
        for (unsigned r = 0; r < repeats; ++r) {
          const float4 value = grad[base + r * red_stride + col];
          sum.x += value.x;
          sum.y += value.y;
          sum.z += value.z;
          sum.w += value.w;
        }
        output[row * width + col] = sum;
      } else {
        AccumT sum = 0;
        for (unsigned r = 0; r < repeats; ++r) {
          sum += common::cuda::Cast<AccumT>(grad[base + r * red_stride + col]);
        }
        output[row * width + col] = common::cuda::Cast<T>(sum);
      }
    }
  }
}

template <typename T, typename AccumT>
void LaunchExpandInner(T *out, const T *grad, CudaUnaryLayout outer,
                       size_t count, int64_t red_stride, size_t repeats,
                       cudaStream_t stream) {
  const int64_t inner = outer.dims[--outer.ndim];
  const size_t rows = count / inner;
  for (int d = 0; d < outer.ndim; ++d) outer.out_strides[d] /= inner;
  const auto grid_y = static_cast<unsigned>(std::min<size_t>(rows, 65535));
  if constexpr (std::is_same_v<T, float>) {
    if (inner % 4 == 0 && red_stride % 4 == 0 &&
        reinterpret_cast<uintptr_t>(grad) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(out) % 16 == 0 &&
        std::all_of(outer.in_strides, outer.in_strides + outer.ndim,
                    [](int64_t stride) { return stride % 4 == 0; })) {
      for (int d = 0; d < outer.ndim; ++d) outer.in_strides[d] /= 4;
      ExpandInnerKernel<T, AccumT>
          <<<dim3(GridSize(inner / 4), grid_y), kBlockSize, 0, stream>>>(
              reinterpret_cast<float4 *>(out),
              reinterpret_cast<const float4 *>(grad), outer, rows, inner / 4,
              red_stride / 4, static_cast<unsigned>(repeats));
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  ExpandInnerKernel<T, AccumT>
      <<<dim3(GridSize(inner), grid_y), kBlockSize, 0, stream>>>(
          out, grad, outer, rows, inner, red_stride,
          static_cast<unsigned>(repeats));
  CUDA_CHECK(cudaGetLastError());
}

template <typename T, typename AccumT>
__global__ void ExpandColumnsKernel(
    T *output, AccumT *partials, const T *grad, size_t cols, size_t repeats,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout red) {
  // Within a tile, neighboring lanes read contiguous columns on every row.
  const size_t rows_per_tile = CEIL_DIV(repeats, gridDim.y);
  const size_t begin = static_cast<size_t>(blockIdx.y) * rows_per_tile;
  const size_t end =
      begin + rows_per_tile < repeats ? begin + rows_per_tile : repeats;
  for (size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       col < cols; col += static_cast<size_t>(gridDim.x) * blockDim.x) {
    if (red.ndim == 1 && red.in_strides[0] == 0) {
      // All reduced rows alias one value. This case always uses one tile.
      const auto value = common::cuda::Cast<AccumT>(grad[col]);
      output[col] = common::cuda::Cast<T>(value * static_cast<AccumT>(repeats));
      continue;
    }
    AccumT sum = 0;
    for (size_t r = begin; r < end; ++r) {
      const int64_t base =
          red.ndim == 1
              ? static_cast<int64_t>(r) * red.in_strides[0]
              : CudaOffset(r, red.ndim, red.out_strides, red.in_strides);
      sum += common::cuda::Cast<AccumT>(grad[base + col]);
    }
    if (gridDim.y == 1) {
      output[col] = common::cuda::Cast<T>(sum);
    } else {
      partials[static_cast<size_t>(blockIdx.y) * cols + col] = sum;
    }
  }
}

template <typename T, typename AccumT>
__global__ void FinishExpandColumnsKernel(T *out, const AccumT *partials,
                                          size_t cols, unsigned tiles) {
  for (size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       col < cols; col += static_cast<size_t>(gridDim.x) * blockDim.x) {
    AccumT sum = 0;
    for (unsigned tile = 0; tile < tiles; ++tile)
      sum += partials[tile * cols + col];
    out[col] = common::cuda::Cast<T>(sum);
  }
}

template <typename T, typename AccumT>
__global__ void ExpandBackwardSmallKernel(
    T *__restrict__ output, const T *__restrict__ grad_output,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout kept_layout,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout red_layout,
    size_t out_numel, size_t red_numel) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t out_idx =
           static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       out_idx < out_numel; out_idx += grid_stride) {
    const int64_t base_off =
        CudaOffset(out_idx, kept_layout.ndim, kept_layout.out_strides,
                   kept_layout.in_strides);
    AccumT acc = AccumT(0);
    for (size_t r = 0; r < red_numel; ++r) {
      const int64_t red_off = CudaOffset(
          r, red_layout.ndim, red_layout.out_strides, red_layout.in_strides);
      acc += common::cuda::Cast<AccumT>(grad_output[base_off + red_off]);
    }
    output[out_idx] = common::cuda::Cast<T>(acc);
  }
}

template <int BLOCK_SIZE, typename T, typename AccumT>
__global__ void ExpandBackwardBlockKernel(
    T *__restrict__ output, const T *__restrict__ grad_output,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout kept_layout,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout red_layout,
    size_t out_numel, size_t red_numel) {
  using BlockReduce = cub::BlockReduce<AccumT, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  for (size_t out_idx = blockIdx.x; out_idx < out_numel; out_idx += gridDim.x) {
    const int64_t base_off =
        CudaOffset(out_idx, kept_layout.ndim, kept_layout.out_strides,
                   kept_layout.in_strides);
    AccumT thread_sum = AccumT(0);
    for (size_t r = threadIdx.x; r < red_numel; r += BLOCK_SIZE) {
      const int64_t red_off = CudaOffset(
          r, red_layout.ndim, red_layout.out_strides, red_layout.in_strides);
      thread_sum += common::cuda::Cast<AccumT>(grad_output[base_off + red_off]);
    }
    const AccumT total = BlockReduce(temp_storage).Sum(thread_sum);
    if (threadIdx.x == 0) {
      output[out_idx] = common::cuda::Cast<T>(total);
    }
    __syncthreads();
  }
}

}  // namespace

void StridedCopy(std::shared_ptr<Tensor> dst, std::shared_ptr<Tensor> src) {
  CHECK_NOTNULL(dst);
  CHECK_NOTNULL(src);
  CHECK(dst->GetDevice() == src->GetDevice());
  CHECK(dst->Dtype() == src->Dtype());
  CHECK(dst->Dims() == src->Dims());
  if (dst->HasInternalOverlap()) {
    throw std::runtime_error("StridedCopy: overlapping destination");
  }
  const size_t num_elements = dst->NumElements();
  if (num_elements == 0) {
    return;
  }

  auto device = dst->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (dst->IsContiguous() && src->IsContiguous()) {
    CUDA_CHECK(cudaMemcpyAsync(dst->DataPtr(), src->DataPtr(),
                               dst->SizeInBytes(), cudaMemcpyDeviceToDevice,
                               cuda_stream));
    return;
  }

  const CudaBinaryLayout layout =
      MakeCudaBinaryLayout(dst->Dims(), dst->Strides(), src->Strides());
  const dim3 block(common::cuda::ChooseBlockSize(num_elements));
  const dim3 grid(
      std::min(CEIL_DIV(num_elements, block.x), static_cast<size_t>(65535)));

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      dst->Dtype(),
      [=]<typename T>() {
        const int last = layout.ndim - 1;
        if (last >= 1 && layout.a_strides[last] == 1 &&
            layout.b_strides[last] == 1) {
          auto try_width = [&]<typename Word>() {
            return TryCopyInner<Word>(dst->DataPtr(), src->DataPtr(), sizeof(T),
                                      layout, num_elements, cuda_stream);
          };
          if (try_width.template operator()<uint4>() ||
              try_width.template operator()<uint2>() ||
              try_width.template operator()<uint32_t>() ||
              try_width.template operator()<T>())
            return;
        }
        if (layout.ndim == 2) {
          const int64_t m = layout.dims[0];
          const int64_t n = layout.dims[1];
          const bool read_transposed =
              layout.b_strides[0] == 1 && layout.b_strides[1] == m &&
              layout.a_strides[0] == n && layout.a_strides[1] == 1;
          const bool write_transposed =
              layout.a_strides[0] == 1 && layout.a_strides[1] == m &&
              layout.b_strides[0] == n && layout.b_strides[1] == 1;
          if (read_transposed || write_transposed) {
            const int64_t rows = read_transposed ? n : m;
            const int64_t cols = read_transposed ? m : n;
            const dim3 tiles(static_cast<unsigned>(
                                 std::min<int64_t>(CEIL_DIV(cols, 32), 65535)),
                             static_cast<unsigned>(
                                 std::min<int64_t>(CEIL_DIV(rows, 32), 65535)));
            // Move raw words; no constructors or arithmetic in shared memory.
            using Word = std::conditional_t<
                sizeof(T) == 8, uint64_t,
                std::conditional_t<
                    sizeof(T) == 4, uint32_t,
                    std::conditional_t<sizeof(T) == 2, uint16_t, uint8_t>>>;
            CopyTransposeKernel<<<tiles, dim3(32, 8), 0, cuda_stream>>>(
                static_cast<Word *>(dst->DataPtr()),
                static_cast<const Word *>(src->DataPtr()), rows, cols);
            CUDA_CHECK(cudaGetLastError());
            return;
          }
        }
        StridedCopyKernel<T><<<grid, block, 0, cuda_stream>>>(
            static_cast<T *>(dst->DataPtr()),
            static_cast<const T *>(src->DataPtr()), layout, num_elements);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA StridedCopy");
}

std::shared_ptr<Tensor> ExpandBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_NOTNULL(grad_output);
  const auto &exp_dims = grad_output->Dims();
  const auto &exp_strides = grad_output->Strides();
  CHECK_GE(exp_dims.size(), input_dims.size());

  auto device = grad_output->GetDevice();
  auto dtype = grad_output->Dtype();
  auto output = std::make_shared<Tensor>(input_dims, dtype, device);
  const size_t out_numel = output->NumElements();
  if (out_numel == 0) {
    return output;
  }
  if (grad_output->NumElements() == 0) {
    output->Fill(0.0f);
    return output;
  }

  const size_t pad = exp_dims.size() - input_dims.size();
  const auto kept = [&](size_t axis) {
    return axis >= pad && input_dims[axis - pad] == exp_dims[axis];
  };
  const auto reduced = [&](size_t axis) {
    if (kept(axis)) return false;
    CHECK(axis < pad || input_dims[axis - pad] == 1);
    return true;
  };
  const auto kept_layout = MakeCudaUnaryLayout(exp_dims, exp_strides, kept);
  const auto red_layout = MakeCudaUnaryLayout(exp_dims, exp_strides, reduced);
  const size_t red_numel = grad_output->NumElements() / out_numel;

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        using AccumT =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        auto *out_ptr = static_cast<T *>(output->DataPtr());
        const auto *grad_ptr = static_cast<const T *>(grad_output->DataPtr());
        if (red_numel <= 32 && red_layout.ndim == 1 && kept_layout.ndim > 0 &&
            kept_layout.in_strides[kept_layout.ndim - 1] == 1) {
          LaunchExpandInner<T, AccumT>(out_ptr, grad_ptr, kept_layout,
                                       out_numel, red_layout.in_strides[0],
                                       red_numel, cuda_stream);
          return;
        }
        if (red_numel > 32 && kept_layout.ndim == 1 &&
            kept_layout.in_strides[0] == 1) {
          // A single tile writes the final answer without any workspace.
          constexpr size_t kWorkspaceBytes = 4 * 1024 * 1024;
          size_t max_tiles = std::clamp<size_t>(
              kWorkspaceBytes / sizeof(AccumT) / out_numel, 1, 128);
          if (red_layout.ndim == 1 && red_layout.in_strides[0] == 0)
            max_tiles = 1;
          const auto tiles = static_cast<unsigned>(
              std::min<size_t>(CEIL_DIV(red_numel, 64), max_tiles));
          const auto blocks = GridSize(out_numel);
          std::shared_ptr<Tensor> workspace;
          AccumT *partials = nullptr;
          if (tiles > 1) {
            constexpr auto accum_dtype = std::is_same_v<AccumT, double>
                                             ? DataType::kFLOAT64
                                             : DataType::kFLOAT32;
            workspace = std::make_shared<Tensor>(
                std::vector<int64_t>{tiles, static_cast<int64_t>(out_numel)},
                accum_dtype, device);
            partials = static_cast<AccumT *>(workspace->DataPtr());
          }
          ExpandColumnsKernel<T, AccumT>
              <<<dim3(blocks, tiles), kBlockSize, 0, cuda_stream>>>(
                  out_ptr, partials, grad_ptr, out_numel, red_numel,
                  red_layout);
          CUDA_CHECK(cudaGetLastError());
          if (tiles > 1) {
            FinishExpandColumnsKernel<<<blocks, kBlockSize, 0, cuda_stream>>>(
                out_ptr, partials, out_numel, tiles);
            CUDA_CHECK(cudaGetLastError());
          }
          return;
        }
        if (red_numel <= 32) {
          const dim3 block(common::cuda::ChooseBlockSize(out_numel));
          const dim3 grid(std::min(CEIL_DIV(out_numel, block.x),
                                   static_cast<size_t>(65535)));
          ExpandBackwardSmallKernel<T, AccumT><<<grid, block, 0, cuda_stream>>>(
              out_ptr, grad_ptr, kept_layout, red_layout, out_numel, red_numel);
          CUDA_CHECK(cudaGetLastError());
        } else {
          const dim3 block(kBlockSize);
          const dim3 grid(
              static_cast<unsigned int>(std::min<size_t>(out_numel, 65535)));
          ExpandBackwardBlockKernel<kBlockSize, T, AccumT>
              <<<grid, block, 0, cuda_stream>>>(out_ptr, grad_ptr, kept_layout,
                                                red_layout, out_numel,
                                                red_numel);
          CUDA_CHECK(cudaGetLastError());
        }
      },
      "CUDA ExpandBackward");

  return output;
}

constexpr auto kExpandCapabilities =
    DtypeCapabilities(true, AllowedDtypes<INFINI_ALL_FLOATING_TYPES>());

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA,
                                  StridedCopy,
                                  infini_train::kernels::cuda::StridedCopy,
                                  infini_train::MaterializationCapabilities())
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCUDA, ExpandBackward,
    infini_train::kernels::cuda::ExpandBackward,
    infini_train::kernels::cuda::kExpandCapabilities)
