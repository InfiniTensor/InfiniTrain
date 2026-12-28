#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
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

constexpr int kMaxSoftmaxStridedDims = 8;

struct SoftmaxStrideMeta {
  int ndim = 0;
  int64_t dims[kMaxSoftmaxStridedDims] = {};
  int64_t strides[kMaxSoftmaxStridedDims] = {};
};

__device__ inline int64_t ComputeSoftmaxOffset(int64_t flat_idx,
                                               const SoftmaxStrideMeta &meta) {
  int64_t offset = 0;
  int64_t rem = flat_idx;
  for (int d = meta.ndim - 1; d >= 0; --d) {
    const int64_t coord = rem % meta.dims[d];
    rem /= meta.dims[d];
    offset += coord * meta.strides[d];
  }
  return offset;
}

SoftmaxStrideMeta BuildSoftmaxMeta(const std::vector<int64_t> &dims,
                                   const std::vector<int64_t> &strides) {
  SoftmaxStrideMeta meta;
  meta.ndim = static_cast<int>(dims.size());
  for (int i = 0; i < meta.ndim; ++i) {
    meta.dims[i] = dims[i];
    meta.strides[i] = strides[i];
  }
  return meta;
}

constexpr int kSoftmaxWarpBlockThreads = 256;
constexpr int64_t kMaxSoftmaxWarpBlocks = 65535;

// Portable sub-warp all-reductions (works on 32-wide CUDA and 64-wide MACA).
// Every lane in the physical warp must execute these without returning early.
template <int kWidth>
__device__ __forceinline__ float SubWarpAllReduceMax(float val) {
  static_assert(kWidth > 0 && kWidth <= 32 && (kWidth & (kWidth - 1)) == 0,
                "kWidth must be a power of two <= 32");
  using WarpMask = decltype(__ballot_sync(~uint64_t{0}, true));
  const WarpMask full_mask = ~WarpMask{0};
#pragma unroll
  for (int offset = kWidth / 2; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(full_mask, val, offset, kWidth));
  }
  return val;
}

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

}  // namespace

// Register-cached sub-warp softmax forward for contiguous innermost rows
// (inner_size == 1, axis_size <= kThreadsPerRow * kMaxElems). Avoids
// __syncthreads() and intermediate global memory round-trips.
template <typename T, int kThreadsPerRow, int kMaxElems>
__global__ void SoftmaxForwardWarpKernel(T *__restrict__ output,
                                         const T *__restrict__ input,
                                         int64_t outer_size,
                                         int64_t axis_size) {
  constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
  const int lane_id = threadIdx.x % kThreadsPerRow;
  const int row_in_block = threadIdx.x / kThreadsPerRow;
  const int64_t row_base_stride =
      static_cast<int64_t>(gridDim.x) * kRowsPerBlock;

  // Uniform loop keeps all lanes in the physical warp converged for shuffle.
  for (int64_t row_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < outer_size; row_base += row_base_stride) {
    const int64_t row = row_base + row_in_block;
    float vals[kMaxElems];
    float thread_max = -INFINITY;
    if (row < outer_size) {
      const T *row_in = input + row * axis_size;
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          const float v = common::cuda::Cast<float>(row_in[col]);
          vals[i] = v;
          thread_max = fmaxf(thread_max, v);
        }
      }
    }
    const float row_max = SubWarpAllReduceMax<kThreadsPerRow>(thread_max);

    float thread_sum = 0.0f;
    if (row < outer_size) {
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          const float e = __expf(vals[i] - row_max);
          vals[i] = e;
          thread_sum += e;
        }
      }
    }
    const float row_sum = SubWarpAllReduceSum<kThreadsPerRow>(thread_sum);
    const float inv_sum = __frcp_rn(row_sum);

    if (row < outer_size) {
      T *row_out = output + row * axis_size;
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          row_out[col] = common::cuda::Cast<T>(vals[i] * inv_sum);
        }
      }
    }
  }
}

template <size_t BLOCK_SIZE, typename T>
__global__ void SoftmaxForwardKernel(T *output, const T *input,
                                     int64_t outer_size, int64_t axis_size,
                                     int64_t inner_size) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;

  __shared__ typename BlockReduce::TempStorage temp_storage_max;
  __shared__ typename BlockReduce::TempStorage temp_storage_sum;
  __shared__ float row_max;
  __shared__ float row_sum;

  const int64_t group = blockIdx.x;      // row of the grid
  const int64_t inner_idx = blockIdx.y;  // column of the grid
  const int tid = threadIdx.x;

  // calculate the maximum for each group
  float thread_max = -INFINITY;
  for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
    int64_t idx = (group * axis_size + axis) * inner_size + inner_idx;
    thread_max = max(thread_max, common::cuda::Cast<float>(input[idx]));
  }
  float block_max =
      BlockReduce(temp_storage_max).Reduce(thread_max, CubMaxOp());

  if (tid == 0) {
    row_max = block_max;
  }
  __syncthreads();

  // calculate the sum of exponents
  float thread_sum = 0;
  for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
    int64_t idx = (group * axis_size + axis) * inner_size + inner_idx;
    float exp_val = exp(common::cuda::Cast<float>(input[idx]) - row_max);
    output[idx] = common::cuda::Cast<T>(exp_val);
    thread_sum += exp_val;
  }
  float block_sum = BlockReduce(temp_storage_sum).Sum(thread_sum);

  if (tid == 0) {
    row_sum = block_sum;
  }
  __syncthreads();

  // normalize
  for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
    int64_t idx = (group * axis_size + axis) * inner_size + inner_idx;
    output[idx] =
        common::cuda::Cast<T>(common::cuda::Cast<float>(output[idx]) / row_sum);
  }
}

template <size_t BLOCK_SIZE, typename T>
__global__ void SoftmaxStridedForwardKernel(
    T *output, const T *input, int64_t total_slices, int64_t axis_size,
    int64_t inner_size, SoftmaxStrideMeta in_meta, int64_t in_axis_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;

  __shared__ typename BlockReduce::TempStorage temp_storage_max;
  __shared__ typename BlockReduce::TempStorage temp_storage_sum;
  __shared__ float row_max;
  __shared__ float row_sum;

  const int tid = threadIdx.x;
  for (int64_t slice = blockIdx.x; slice < total_slices; slice += gridDim.x) {
    const int64_t group = slice / inner_size;
    const int64_t inner_idx = slice % inner_size;
    const int64_t out_base = group * axis_size * inner_size + inner_idx;
    const int64_t in_base = ComputeSoftmaxOffset(slice, in_meta);

    float thread_max = -INFINITY;
    for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
      const int64_t in_idx = in_base + axis * in_axis_stride;
      thread_max = max(thread_max, common::cuda::Cast<float>(input[in_idx]));
    }
    float block_max =
        BlockReduce(temp_storage_max).Reduce(thread_max, CubMaxOp());
    if (tid == 0) {
      row_max = block_max;
    }
    __syncthreads();

    float thread_sum = 0.0f;
    for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
      const int64_t in_idx = in_base + axis * in_axis_stride;
      const int64_t out_idx = out_base + axis * inner_size;
      const float exp_val =
          exp(common::cuda::Cast<float>(input[in_idx]) - row_max);
      output[out_idx] = common::cuda::Cast<T>(exp_val);
      thread_sum += exp_val;
    }
    float block_sum = BlockReduce(temp_storage_sum).Sum(thread_sum);
    if (tid == 0) {
      row_sum = block_sum;
    }
    __syncthreads();

    for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
      const int64_t out_idx = out_base + axis * inner_size;
      output[out_idx] = common::cuda::Cast<T>(
          common::cuda::Cast<float>(output[out_idx]) / row_sum);
    }
    __syncthreads();
  }
}

template <size_t BLOCK_SIZE, typename T>
void LaunchForward(const std::shared_ptr<Tensor> &output,
                   const std::shared_ptr<Tensor> &input, int64_t dim) {
  const auto &input_dims = input->Dims();
  int64_t outer_size = 1;
  int64_t axis_size = input_dims[dim];
  int64_t inner_size = 1;

  for (int64_t i = 0; i < dim; ++i) {
    outer_size *= input_dims[i];
  }
  for (size_t i = static_cast<size_t>(dim) + 1; i < input_dims.size(); ++i) {
    inner_size *= input_dims[i];
  }
  if (axis_size == 0) {
    LOG_LOC(INFO, "CUDA softmax forward: 'input_dims[dim] == 0'");
    return;
  }
  if (outer_size == 0 || inner_size == 0) {
    return;
  }

  if (BLOCK_SIZE > 1024) {
    LOG_LOC(FATAL,
            "CUDA softmax forward: 'BLOCK_SIZE used is larger than the max "
            "number of thread per block'");
  }

  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto in_ref = input;
  if (!in_ref->IsContiguous()) {
    std::vector<int64_t> non_axis_dims;
    std::vector<int64_t> non_axis_strides;
    non_axis_dims.reserve(input_dims.size() - 1);
    non_axis_strides.reserve(input_dims.size() - 1);
    const auto &in_strides = in_ref->Strides();
    for (size_t d = 0; d < input_dims.size(); ++d) {
      if (static_cast<int64_t>(d) != dim) {
        non_axis_dims.push_back(input_dims[d]);
        non_axis_strides.push_back(in_strides[d]);
      }
    }
    const auto coalesced =
        CoalesceDimensions(non_axis_dims, {non_axis_strides});
    if (coalesced.dims.size() <= static_cast<size_t>(kMaxSoftmaxStridedDims)) {
      const SoftmaxStrideMeta in_meta =
          BuildSoftmaxMeta(coalesced.dims, coalesced.strides_list[0]);
      const int64_t in_axis_stride = in_strides[dim];
      const int64_t total_slices = outer_size * inner_size;
      const int num_blocks =
          static_cast<int>(std::min<int64_t>(total_slices, 65535));
      SoftmaxStridedForwardKernel<BLOCK_SIZE, T>
          <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(in_ref->DataPtr()), total_slices,
              axis_size, inner_size, in_meta, in_axis_stride);
      return;
    }
    in_ref = in_ref->EnsureContiguous("SoftmaxForward",
                                      FallbackReason::kUnsupportedRank);
  }

  T *output_ptr = static_cast<T *>(output->DataPtr());
  const T *input_ptr = static_cast<const T *>(in_ref->DataPtr());
  if (inner_size == 1 && axis_size <= 256) {
    if (axis_size <= 64) {
      constexpr int kThreadsPerRow = 16;
      constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
      const int num_blocks = static_cast<int>(
          std::min<int64_t>((outer_size + kRowsPerBlock - 1) / kRowsPerBlock,
                            kMaxSoftmaxWarpBlocks));
      SoftmaxForwardWarpKernel<T, kThreadsPerRow, 4>
          <<<num_blocks, kSoftmaxWarpBlockThreads, 0, cuda_stream>>>(
              output_ptr, input_ptr, outer_size, axis_size);
      return;
    }
    constexpr int kThreadsPerRow = 32;
    constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
    const int num_blocks = static_cast<int>(
        std::min<int64_t>((outer_size + kRowsPerBlock - 1) / kRowsPerBlock,
                          kMaxSoftmaxWarpBlocks));
    SoftmaxForwardWarpKernel<T, kThreadsPerRow, 8>
        <<<num_blocks, kSoftmaxWarpBlockThreads, 0, cuda_stream>>>(
            output_ptr, input_ptr, outer_size, axis_size);
    return;
  }
  dim3 block_dims(BLOCK_SIZE);
  dim3 grid_dims(outer_size, inner_size);
  SoftmaxForwardKernel<BLOCK_SIZE, T>
      <<<grid_dims, block_dims, 0, cuda_stream>>>(
          output_ptr, input_ptr, outer_size, axis_size, inner_size);
}

std::shared_ptr<Tensor> SoftmaxForward(const std::shared_ptr<Tensor> &input,
                                       int64_t dim) {
  auto dtype = input->Dtype();
  const auto &input_dims = input->Dims();
  dim = dim < 0 ? dim + static_cast<int64_t>(input_dims.size()) : dim;
  CHECK(dim >= 0 && dim < static_cast<int64_t>(input_dims.size()));
  auto output = std::make_shared<Tensor>(input_dims, dtype, input->GetDevice());

  switch (dtype) {
    DISPATCH_CASE(WRAP(LaunchForward<256, float>(output, input, dim);),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP(LaunchForward<256, nv_bfloat16>(output, input, dim);),
                  DataType::kBFLOAT16)
    default:
      LOG_LOC(FATAL, "CUDA softmax forward: 'Unsupported data type'");
  }
  return output;
}

// Register-cached sub-warp softmax backward for contiguous innermost rows
// (inner_size == 1, axis_size <= kThreadsPerRow * kMaxElems). Reads each row
// once and avoids __syncthreads().
template <typename T, int kThreadsPerRow, int kMaxElems, typename TOut = T>
__global__ void SoftmaxBackwardWarpKernel(T *__restrict__ grad_input,
                                          const T *__restrict__ grad_output,
                                          const TOut *__restrict__ output,
                                          int64_t outer_size,
                                          int64_t axis_size) {
  constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
  const int lane_id = threadIdx.x % kThreadsPerRow;
  const int row_in_block = threadIdx.x / kThreadsPerRow;
  const int64_t row_base_stride =
      static_cast<int64_t>(gridDim.x) * kRowsPerBlock;

  for (int64_t row_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < outer_size; row_base += row_base_stride) {
    const int64_t row = row_base + row_in_block;
    T dy_vals[kMaxElems];
    T y_vals[kMaxElems];
    float thread_sum = 0.0f;
    if (row < outer_size) {
      const T *row_go = grad_output + row * axis_size;
      const TOut *row_out = output + row * axis_size;
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          const T dy = row_go[col];
          const T y = common::cuda::Cast<T>(row_out[col]);
          dy_vals[i] = dy;
          y_vals[i] = y;
          thread_sum += common::cuda::Cast<float>(dy * y);
        }
      }
    }
    const float row_sum = SubWarpAllReduceSum<kThreadsPerRow>(thread_sum);
    const T row_sum_t = common::cuda::Cast<T>(row_sum);

    if (row < outer_size) {
      T *row_gi = grad_input + row * axis_size;
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          row_gi[col] = y_vals[i] * (dy_vals[i] - row_sum_t);
        }
      }
    }
  }
}

template <size_t BLOCK_SIZE, typename T, typename TOut = T>
__global__ void SoftmaxBackwardKernel(T *grad_input, const T *grad_output,
                                      const TOut *output, int64_t outer_size,
                                      int64_t axis_size, int64_t inner_size) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;

  __shared__ typename BlockReduce::TempStorage temp_storage_sum;
  __shared__ float row_sum;

  const int64_t group = blockIdx.x;
  const int64_t inner_idx = blockIdx.y;
  const int tid = threadIdx.x;

  // calculate the sum of the dot product of gradients
  float thread_sum = 0;
  for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
    const int64_t idx = (group * axis_size + axis) * inner_size + inner_idx;
    thread_sum += common::cuda::Cast<float>(grad_output[idx] *
                                            common::cuda::Cast<T>(output[idx]));
  }
  float block_sum = BlockReduce(temp_storage_sum).Sum(thread_sum);

  if (tid == 0) {
    row_sum = block_sum;
  }
  __syncthreads();

  // update the input gradient
  for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
    const int64_t idx = (group * axis_size + axis) * inner_size + inner_idx;
    grad_input[idx] = common::cuda::Cast<T>(output[idx]) *
                      (grad_output[idx] - common::cuda::Cast<T>(row_sum));
  }
}

template <size_t BLOCK_SIZE, typename T>
__global__ void SoftmaxStridedBackwardKernel(
    T *grad_input, const T *grad_output, const T *output, int64_t total_slices,
    int64_t axis_size, int64_t inner_size, SoftmaxStrideMeta go_meta,
    int64_t go_axis_stride, SoftmaxStrideMeta out_meta,
    int64_t out_axis_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;

  __shared__ typename BlockReduce::TempStorage temp_storage_sum;
  __shared__ float row_sum;

  const int tid = threadIdx.x;
  for (int64_t slice = blockIdx.x; slice < total_slices; slice += gridDim.x) {
    const int64_t group = slice / inner_size;
    const int64_t inner_idx = slice % inner_size;
    const int64_t gi_base = group * axis_size * inner_size + inner_idx;
    const int64_t go_base = ComputeSoftmaxOffset(slice, go_meta);
    const int64_t out_base = ComputeSoftmaxOffset(slice, out_meta);

    float thread_sum = 0.0f;
    for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
      const T dy = grad_output[go_base + axis * go_axis_stride];
      const T y = output[out_base + axis * out_axis_stride];
      thread_sum += common::cuda::Cast<float>(dy * y);
    }
    float block_sum = BlockReduce(temp_storage_sum).Sum(thread_sum);
    if (tid == 0) {
      row_sum = block_sum;
    }
    __syncthreads();

    const T row_sum_t = common::cuda::Cast<T>(row_sum);
    for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
      const T dy = grad_output[go_base + axis * go_axis_stride];
      const T y = output[out_base + axis * out_axis_stride];
      grad_input[gi_base + axis * inner_size] = y * (dy - row_sum_t);
    }
    __syncthreads();
  }
}

template <size_t BLOCK_SIZE, typename T>
void LaunchBackward(const std::shared_ptr<Tensor> &grad_input,
                    const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &output, int64_t dim) {
  const auto &output_dims = output->Dims();
  int64_t outer_size = 1;
  int64_t axis_size = output_dims[dim];
  int64_t inner_size = 1;

  for (int64_t i = 0; i < dim; ++i) {
    outer_size *= output_dims[i];
  }
  for (size_t i = static_cast<size_t>(dim) + 1; i < output_dims.size(); ++i) {
    inner_size *= output_dims[i];
  }
  if (axis_size == 0) {
    LOG_LOC(INFO, "CUDA softmax backward: 'output_dims[dim] == 0'");
    return;
  }
  if (outer_size == 0 || inner_size == 0) {
    return;
  }

  if (BLOCK_SIZE > 1024) {
    LOG_LOC(FATAL,
            "CUDA softmax backward: 'BLOCK_SIZE used is larger than the max "
            "number of thread per block'");
  }

  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto go_ref = grad_output;
  auto out_ref = output;
  if (!go_ref->IsContiguous() || !out_ref->IsContiguous()) {
    std::vector<int64_t> non_axis_dims;
    std::vector<int64_t> go_non_axis_strides;
    std::vector<int64_t> out_non_axis_strides;
    non_axis_dims.reserve(output_dims.size() - 1);
    go_non_axis_strides.reserve(output_dims.size() - 1);
    out_non_axis_strides.reserve(output_dims.size() - 1);
    const auto &go_strides = go_ref->Strides();
    const auto &out_strides = out_ref->Strides();
    for (size_t d = 0; d < output_dims.size(); ++d) {
      if (static_cast<int64_t>(d) != dim) {
        non_axis_dims.push_back(output_dims[d]);
        go_non_axis_strides.push_back(go_strides[d]);
        out_non_axis_strides.push_back(out_strides[d]);
      }
    }
    const auto coalesced = CoalesceDimensions(
        non_axis_dims, {go_non_axis_strides, out_non_axis_strides});
    if (coalesced.dims.size() <= static_cast<size_t>(kMaxSoftmaxStridedDims)) {
      const SoftmaxStrideMeta go_meta =
          BuildSoftmaxMeta(coalesced.dims, coalesced.strides_list[0]);
      const SoftmaxStrideMeta out_meta =
          BuildSoftmaxMeta(coalesced.dims, coalesced.strides_list[1]);
      const int64_t total_slices = outer_size * inner_size;
      const int num_blocks =
          static_cast<int>(std::min<int64_t>(total_slices, 65535));
      SoftmaxStridedBackwardKernel<BLOCK_SIZE, T>
          <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
              static_cast<T *>(grad_input->DataPtr()),
              static_cast<const T *>(go_ref->DataPtr()),
              static_cast<const T *>(out_ref->DataPtr()), total_slices,
              axis_size, inner_size, go_meta, go_strides[dim], out_meta,
              out_strides[dim]);
      return;
    }
    go_ref = go_ref->EnsureContiguous("SoftmaxBackward",
                                      FallbackReason::kUnsupportedRank);
    out_ref = out_ref->EnsureContiguous("SoftmaxBackward",
                                        FallbackReason::kUnsupportedRank);
  }

  T *grad_input_ptr = static_cast<T *>(grad_input->DataPtr());
  const T *grad_output_ptr = static_cast<const T *>(go_ref->DataPtr());
  const T *output_ptr = static_cast<const T *>(out_ref->DataPtr());
  if (inner_size == 1 && axis_size <= 256) {
    if (axis_size <= 64) {
      constexpr int kThreadsPerRow = 16;
      constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
      const int num_blocks = static_cast<int>(
          std::min<int64_t>((outer_size + kRowsPerBlock - 1) / kRowsPerBlock,
                            kMaxSoftmaxWarpBlocks));
      SoftmaxBackwardWarpKernel<T, kThreadsPerRow, 4>
          <<<num_blocks, kSoftmaxWarpBlockThreads, 0, cuda_stream>>>(
              grad_input_ptr, grad_output_ptr, output_ptr, outer_size,
              axis_size);
      return;
    }
    constexpr int kThreadsPerRow = 32;
    constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
    const int num_blocks = static_cast<int>(
        std::min<int64_t>((outer_size + kRowsPerBlock - 1) / kRowsPerBlock,
                          kMaxSoftmaxWarpBlocks));
    SoftmaxBackwardWarpKernel<T, kThreadsPerRow, 8>
        <<<num_blocks, kSoftmaxWarpBlockThreads, 0, cuda_stream>>>(
            grad_input_ptr, grad_output_ptr, output_ptr, outer_size, axis_size);
    return;
  }

  dim3 block(BLOCK_SIZE);
  dim3 grid(outer_size, inner_size);
  SoftmaxBackwardKernel<BLOCK_SIZE, T><<<grid, block, 0, cuda_stream>>>(
      grad_input_ptr, grad_output_ptr, output_ptr, outer_size, axis_size,
      inner_size);
}

template <size_t BLOCK_SIZE, typename TOut>
void LaunchBackwardContigMixedFP32(const std::shared_ptr<Tensor> &grad_input,
                                   const std::shared_ptr<Tensor> &grad_output,
                                   const std::shared_ptr<Tensor> &output,
                                   int64_t dim) {
  const auto &output_dims = output->Dims();
  int64_t outer_size = 1;
  const int64_t axis_size = output_dims[dim];
  int64_t inner_size = 1;
  for (int64_t i = 0; i < dim; ++i) {
    outer_size *= output_dims[i];
  }
  for (size_t i = static_cast<size_t>(dim) + 1; i < output_dims.size(); ++i) {
    inner_size *= output_dims[i];
  }
  if (axis_size == 0 || outer_size == 0 || inner_size == 0) {
    return;
  }
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());
  const float *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  const TOut *output_ptr = static_cast<const TOut *>(output->DataPtr());
  if (inner_size == 1 && axis_size <= 256) {
    if (axis_size <= 64) {
      constexpr int kThreadsPerRow = 16;
      constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
      const int num_blocks = static_cast<int>(
          std::min<int64_t>((outer_size + kRowsPerBlock - 1) / kRowsPerBlock,
                            kMaxSoftmaxWarpBlocks));
      SoftmaxBackwardWarpKernel<float, kThreadsPerRow, 4, TOut>
          <<<num_blocks, kSoftmaxWarpBlockThreads, 0, cuda_stream>>>(
              grad_input_ptr, grad_output_ptr, output_ptr, outer_size,
              axis_size);
      return;
    }
    constexpr int kThreadsPerRow = 32;
    constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
    const int num_blocks = static_cast<int>(
        std::min<int64_t>((outer_size + kRowsPerBlock - 1) / kRowsPerBlock,
                          kMaxSoftmaxWarpBlocks));
    SoftmaxBackwardWarpKernel<float, kThreadsPerRow, 8, TOut>
        <<<num_blocks, kSoftmaxWarpBlockThreads, 0, cuda_stream>>>(
            grad_input_ptr, grad_output_ptr, output_ptr, outer_size, axis_size);
    return;
  }
  dim3 block(BLOCK_SIZE);
  dim3 grid(outer_size, inner_size);
  SoftmaxBackwardKernel<BLOCK_SIZE, float, TOut>
      <<<grid, block, 0, cuda_stream>>>(grad_input_ptr, grad_output_ptr,
                                        output_ptr, outer_size, axis_size,
                                        inner_size);
}

std::shared_ptr<Tensor> SoftmaxBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &output, int64_t dim) {
  auto grad_output_dtype = grad_output->Dtype();
  auto output_dtype = output->Dtype();
  DataType promoted_type = PromoteDataTypes(grad_output_dtype, output_dtype);

  const auto &output_dims = output->Dims();
  dim = dim < 0 ? dim + static_cast<int64_t>(output_dims.size()) : dim;
  CHECK(dim >= 0 && dim < static_cast<int64_t>(output_dims.size()));

  auto grad_input =
      std::make_shared<Tensor>(output_dims, promoted_type, output->GetDevice());
  if (promoted_type == DataType::kFLOAT32 &&
      grad_output_dtype == DataType::kFLOAT32 && grad_output->IsContiguous() &&
      output->IsContiguous()) {
    if (output_dtype == DataType::kBFLOAT16) {
      LaunchBackwardContigMixedFP32<256, nv_bfloat16>(grad_input, grad_output,
                                                      output, dim);
      return grad_input;
    }
    if (output_dtype == DataType::kFLOAT16) {
      LaunchBackwardContigMixedFP32<256, half>(grad_input, grad_output, output,
                                               dim);
      return grad_input;
    }
  }

  auto grad_output_promoted =
      grad_output_dtype == promoted_type
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(promoted_type));
  auto output_promoted =
      output_dtype == promoted_type
          ? output
          : std::make_shared<Tensor>(output->To(promoted_type));
  // For non-empty tensors, the grid covers every outer/axis/inner index exactly
  // once; no Fill is needed.

  switch (promoted_type) {
    DISPATCH_CASE(
        WRAP(LaunchBackward<256, float>(grad_input, grad_output_promoted,
                                        output_promoted, dim);),
        DataType::kFLOAT32)
    DISPATCH_CASE(
        WRAP(LaunchBackward<256, nv_bfloat16>(grad_input, grad_output_promoted,
                                              output_promoted, dim);),
        DataType::kBFLOAT16)
    default:
      LOG_LOC(FATAL, "CUDA softmax backward: 'Unsupported data type'");
  }

  return grad_input;
}

namespace {

template <typename T, int N>
struct __align__(sizeof(T) * N) SmsAlignedVec {
  T val[N];
};

template <typename T, int kVec>
constexpr size_t SmsVecAlignBytes() {
  return (static_cast<size_t>(kVec) * sizeof(T) > 16ULL)
             ? 16ULL
             : (static_cast<size_t>(kVec) * sizeof(T));
}

inline bool SmsPtrAlignedTo(const void *ptr, size_t align) {
  return (reinterpret_cast<uintptr_t>(ptr) % align) == 0ULL;
}

template <typename T, int kVec>
__device__ __forceinline__ void SmsLoadFloatVec(const T *ptr,
                                                float (&out)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      const auto v = *reinterpret_cast<const SmsAlignedVec<float, 4> *>(ptr);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v.val[i];
      }
    } else {
      const auto v0 = *reinterpret_cast<const SmsAlignedVec<float, 4> *>(ptr);
      const auto v1 =
          *reinterpret_cast<const SmsAlignedVec<float, 4> *>(ptr + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = v0.val[i];
        out[i + 4] = v1.val[i];
      }
    }
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    const auto v = *reinterpret_cast<const SmsAlignedVec<uint8_t, kVec> *>(ptr);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out[i] = static_cast<float>(v.val[i]);
    }
  } else {
    const auto v = *reinterpret_cast<const SmsAlignedVec<T, kVec> *>(ptr);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out[i] = common::cuda::Cast<float>(v.val[i]);
    }
  }
}

template <typename T, int kVec>
__device__ __forceinline__ void SmsStoreFloatVec(T *ptr,
                                                 const float (&in)[kVec]) {
  static_assert(kVec == 4 || kVec == 8, "kVec must be 4 or 8");
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (kVec == 4) {
      SmsAlignedVec<float, 4> v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v.val[i] = in[i];
      }
      *reinterpret_cast<SmsAlignedVec<float, 4> *>(ptr) = v;
    } else {
      SmsAlignedVec<float, 4> v0;
      SmsAlignedVec<float, 4> v1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v0.val[i] = in[i];
        v1.val[i] = in[i + 4];
      }
      *reinterpret_cast<SmsAlignedVec<float, 4> *>(ptr) = v0;
      *reinterpret_cast<SmsAlignedVec<float, 4> *>(ptr + 4) = v1;
    }
  } else {
    SmsAlignedVec<T, kVec> v;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      v.val[i] = common::cuda::Cast<T>(in[i]);
    }
    *reinterpret_cast<SmsAlignedVec<T, kVec> *>(ptr) = v;
  }
}

enum MaskMode : uint8_t {
  kMaskNone = 0,
  kMaskCausal = 1,
  kMaskExplicit = 2,
};

enum MaskDtypeKind : uint8_t {
  kMaskF32 = 0,
  kMaskBF16 = 1,
  kMaskF16 = 2,
  kMaskU8 = 3,
  kMaskI32 = 4,
  kMaskI64 = 5,
};

MaskDtypeKind ToMaskDtypeKind(DataType dtype) {
  switch (dtype) {
    case DataType::kFLOAT32:
      return kMaskF32;
    case DataType::kBFLOAT16:
      return kMaskBF16;
    case DataType::kFLOAT16:
      return kMaskF16;
    case DataType::kUINT8:
      return kMaskU8;
    case DataType::kINT32:
      return kMaskI32;
    case DataType::kINT64:
      return kMaskI64;
    default:
      LOG(FATAL) << "Unsupported mask dtype for ScaledMaskedSoftmax";
      return kMaskF32;
  }
}

struct MaskBroadcastMeta {
  int outer_ndim = 0;
  int64_t outer_dims[kMaxSoftmaxStridedDims] = {};
  int64_t outer_strides[kMaxSoftmaxStridedDims] = {};
  int64_t col_stride = 0;
  bool is_2d_fast = false;
  bool row_mod_is_pow2 = false;
  bool use_fast_row_mod = false;
  MaskDtypeKind mask_kind = kMaskF32;
  int64_t row_mod = 1;
  int64_t row_mod_mask = 0;
  int64_t row_stride = 0;
  common::cuda::FastDivMod row_divmod = {};
};

void InitFastRowMod(MaskBroadcastMeta *meta, int64_t outer_size,
                    int64_t row_mod) {
  const int64_t m = std::max<int64_t>(row_mod, 1);
  meta->row_mod = m;
  if ((m & (m - 1)) == 0) {
    meta->row_mod_is_pow2 = true;
    meta->row_mod_mask = m - 1;
    meta->use_fast_row_mod = false;
  } else if (outer_size <=
                 static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) &&
             m <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    meta->row_mod_is_pow2 = false;
    meta->use_fast_row_mod = true;
    meta->row_divmod = common::cuda::MakeFastDivMod(static_cast<uint32_t>(m));
  } else {
    meta->row_mod_is_pow2 = false;
    meta->use_fast_row_mod = false;
  }
}

bool BuildMaskBroadcastMeta(const std::vector<int64_t> &in_dims,
                            const std::vector<int64_t> &mask_dims,
                            const std::vector<int64_t> &mask_strides,
                            int64_t outer_size, MaskBroadcastMeta *meta) {
  const int in_ndim = static_cast<int>(in_dims.size());
  const int m_ndim = static_cast<int>(mask_dims.size());
  if (in_ndim < 1 || m_ndim > in_ndim || in_ndim > kMaxSoftmaxStridedDims) {
    return false;
  }
  int64_t aligned_strides[kMaxSoftmaxStridedDims] = {};
  const int offset = in_ndim - m_ndim;
  for (int i = 0; i < m_ndim; ++i) {
    const int64_t md = mask_dims[i];
    const int64_t id = in_dims[offset + i];
    if (md == id) {
      aligned_strides[offset + i] = (md == 1) ? 0 : mask_strides[i];
    } else if (md == 1) {
      aligned_strides[offset + i] = 0;
    } else {
      return false;
    }
  }
  meta->col_stride = aligned_strides[in_ndim - 1];
  meta->outer_ndim = in_ndim - 1;
  bool leading_zero = true;
  for (int i = 0; i < meta->outer_ndim; ++i) {
    meta->outer_dims[i] = in_dims[i];
    meta->outer_strides[i] = aligned_strides[i];
    if (i < meta->outer_ndim - 1 && aligned_strides[i] != 0) {
      leading_zero = false;
    }
  }
  meta->is_2d_fast = leading_zero;
  if (meta->outer_ndim >= 1) {
    InitFastRowMod(meta, outer_size, in_dims[meta->outer_ndim - 1]);
    meta->row_stride = aligned_strides[meta->outer_ndim - 1];
  } else {
    InitFastRowMod(meta, outer_size, 1);
    meta->row_stride = 0;
  }
  return true;
}

template <typename TMask, int kVec>
bool CanVectorizeMask(const void *mask, const MaskBroadcastMeta &meta) {
  if (meta.col_stride != 1 || mask == nullptr) {
    return false;
  }
  constexpr size_t kAlign = SmsVecAlignBytes<TMask, kVec>();
  if (!SmsPtrAlignedTo(mask, kAlign)) {
    return false;
  }
  if (meta.is_2d_fast) {
    return meta.row_stride >= 0 &&
           ((static_cast<uint64_t>(meta.row_stride) * sizeof(TMask)) %
            kAlign) == 0ULL;
  }
  for (int i = 0; i < meta.outer_ndim; ++i) {
    const int64_t s = meta.outer_strides[i];
    if (s < 0 ||
        ((static_cast<uint64_t>(s) * sizeof(TMask)) % kAlign) != 0ULL) {
      return false;
    }
  }
  return true;
}

__device__ __forceinline__ int64_t FastRowMod(int64_t row,
                                              const MaskBroadcastMeta &meta) {
  if (meta.row_mod_is_pow2) {
    return row & meta.row_mod_mask;
  }
  if (meta.use_fast_row_mod) {
    uint32_t q = 0;
    uint32_t r = 0;
    common::cuda::DivMod(meta.row_divmod, static_cast<uint32_t>(row), q, r);
    return static_cast<int64_t>(r);
  }
  return row % meta.row_mod;
}

__device__ __forceinline__ int64_t
ComputeMaskRowOffset(int64_t row, const MaskBroadcastMeta &meta) {
  if (meta.is_2d_fast) {
    return (meta.row_stride == 0) ? 0
                                  : (FastRowMod(row, meta) * meta.row_stride);
  }
  int64_t off = 0;
  int64_t rem = row;
  for (int d = meta.outer_ndim - 1; d >= 0; --d) {
    const int64_t coord = rem % meta.outer_dims[d];
    rem /= meta.outer_dims[d];
    off += coord * meta.outer_strides[d];
  }
  return off;
}

__device__ __forceinline__ bool EvalMask(const void *mask_ptr, int64_t idx,
                                         MaskDtypeKind kind, bool invert_mask) {
  float v = 0.0f;
  switch (kind) {
    case kMaskF32:
      v = static_cast<const float *>(mask_ptr)[idx];
      break;
    case kMaskBF16:
      v = common::cuda::Cast<float>(
          static_cast<const nv_bfloat16 *>(mask_ptr)[idx]);
      break;
    case kMaskF16:
      v = common::cuda::Cast<float>(static_cast<const half *>(mask_ptr)[idx]);
      break;
    case kMaskU8:
      v = static_cast<float>(static_cast<const uint8_t *>(mask_ptr)[idx]);
      break;
    case kMaskI32:
      v = static_cast<float>(static_cast<const int32_t *>(mask_ptr)[idx]);
      break;
    case kMaskI64:
      v = static_cast<float>(static_cast<const int64_t *>(mask_ptr)[idx]);
      break;
  }
  return invert_mask ? (v == 0.0f) : (v == 1.0f);
}

template <typename TIn, int kThreadsPerRow, int kVec, int kMaxVecs,
          MaskMode kMaskMode, typename TMask = float>
__global__ void ScaledMaskedSoftmaxForwardWarpVecKernel(
    TIn *__restrict__ output, const TIn *__restrict__ input,
    const void *__restrict__ mask, int64_t outer_size, int64_t axis_size,
    float scale, float fill_value, bool invert_mask, MaskBroadcastMeta m_meta) {
  constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
  const int lane_id = threadIdx.x % kThreadsPerRow;
  const int row_in_block = threadIdx.x / kThreadsPerRow;
  const int64_t row_base_stride =
      static_cast<int64_t>(gridDim.x) * kRowsPerBlock;
  const int64_t num_vecs = axis_size / kVec;

  for (int64_t row_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < outer_size; row_base += row_base_stride) {
    const int64_t row = row_base + row_in_block;
    float vals[kMaxVecs][kVec];
    float thread_max = -INFINITY;
    if (row < outer_size) {
      const TIn *row_in = input + row * axis_size;
      int64_t m_row_off = 0;
      int64_t row_in_seq = 0;
      if constexpr (kMaskMode == kMaskExplicit) {
        m_row_off = ComputeMaskRowOffset(row, m_meta);
      } else if constexpr (kMaskMode == kMaskCausal) {
        row_in_seq = FastRowMod(row, m_meta);
      }
#pragma unroll
      for (int i = 0; i < kMaxVecs; ++i) {
        const int64_t v_idx = lane_id + i * kThreadsPerRow;
        if (v_idx < num_vecs) {
          const int64_t col0 = v_idx * kVec;
          SmsLoadFloatVec<TIn, kVec>(row_in + col0, vals[i]);
          if constexpr (kMaskMode == kMaskExplicit) {
            float m_vals[kVec];
            SmsLoadFloatVec<TMask, kVec>(
                static_cast<const TMask *>(mask) + m_row_off + col0, m_vals);
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
              const bool masked =
                  invert_mask ? (m_vals[j] == 0.0f) : (m_vals[j] == 1.0f);
              const float v = masked ? fill_value : (vals[i][j] * scale);
              vals[i][j] = v;
              thread_max = fmaxf(thread_max, v);
            }
          } else if constexpr (kMaskMode == kMaskCausal) {
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
              const float v =
                  ((col0 + j) > row_in_seq) ? fill_value : (vals[i][j] * scale);
              vals[i][j] = v;
              thread_max = fmaxf(thread_max, v);
            }
          } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
              const float v = vals[i][j] * scale;
              vals[i][j] = v;
              thread_max = fmaxf(thread_max, v);
            }
          }
        }
      }
    }
    const float row_max = SubWarpAllReduceMax<kThreadsPerRow>(thread_max);

    float thread_sum = 0.0f;
    if (row < outer_size) {
#pragma unroll
      for (int i = 0; i < kMaxVecs; ++i) {
        const int64_t v_idx = lane_id + i * kThreadsPerRow;
        if (v_idx < num_vecs) {
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            const float e = __expf(vals[i][j] - row_max);
            vals[i][j] = e;
            thread_sum += e;
          }
        }
      }
    }
    const float row_sum = SubWarpAllReduceSum<kThreadsPerRow>(thread_sum);
    const float inv_sum = __frcp_rn(row_sum);

    if (row < outer_size) {
      TIn *row_out = output + row * axis_size;
#pragma unroll
      for (int i = 0; i < kMaxVecs; ++i) {
        const int64_t v_idx = lane_id + i * kThreadsPerRow;
        if (v_idx < num_vecs) {
          float out_v[kVec];
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            out_v[j] = vals[i][j] * inv_sum;
          }
          SmsStoreFloatVec<TIn, kVec>(row_out + v_idx * kVec, out_v);
        }
      }
    }
  }
}

template <typename TIn, int kThreadsPerRow, int kMaxElems, MaskMode kMaskMode>
__global__ void ScaledMaskedSoftmaxForwardWarpKernel(
    TIn *__restrict__ output, const TIn *__restrict__ input,
    const void *__restrict__ mask, int64_t outer_size, int64_t axis_size,
    float scale, float fill_value, bool invert_mask, MaskBroadcastMeta m_meta) {
  constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
  const int lane_id = threadIdx.x % kThreadsPerRow;
  const int row_in_block = threadIdx.x / kThreadsPerRow;
  const int64_t row_base_stride =
      static_cast<int64_t>(gridDim.x) * kRowsPerBlock;

  for (int64_t row_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < outer_size; row_base += row_base_stride) {
    const int64_t row = row_base + row_in_block;
    float vals[kMaxElems];
    float thread_max = -INFINITY;
    if (row < outer_size) {
      const TIn *row_in = input + row * axis_size;
      int64_t m_row_off = 0;
      int64_t row_in_seq = 0;
      if constexpr (kMaskMode == kMaskExplicit) {
        m_row_off = ComputeMaskRowOffset(row, m_meta);
      } else if constexpr (kMaskMode == kMaskCausal) {
        row_in_seq = FastRowMod(row, m_meta);
      }
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          float v = common::cuda::Cast<float>(row_in[col]) * scale;
          if constexpr (kMaskMode == kMaskExplicit) {
            if (EvalMask(mask, m_row_off + col * m_meta.col_stride,
                         m_meta.mask_kind, invert_mask)) {
              v = fill_value;
            }
          } else if constexpr (kMaskMode == kMaskCausal) {
            if (col > row_in_seq) {
              v = fill_value;
            }
          }
          vals[i] = v;
          thread_max = fmaxf(thread_max, v);
        }
      }
    }
    const float row_max = SubWarpAllReduceMax<kThreadsPerRow>(thread_max);

    float thread_sum = 0.0f;
    if (row < outer_size) {
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          const float e = __expf(vals[i] - row_max);
          vals[i] = e;
          thread_sum += e;
        }
      }
    }
    const float row_sum = SubWarpAllReduceSum<kThreadsPerRow>(thread_sum);
    const float inv_sum = __frcp_rn(row_sum);

    if (row < outer_size) {
      TIn *row_out = output + row * axis_size;
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          row_out[col] = common::cuda::Cast<TIn>(vals[i] * inv_sum);
        }
      }
    }
  }
}

template <int BLOCK_SIZE, typename TIn, MaskMode kMaskMode>
__global__ void ScaledMaskedSoftmaxForwardBlockKernel(
    TIn *__restrict__ output, const TIn *__restrict__ input,
    const void *__restrict__ mask, int64_t outer_size, int64_t axis_size,
    float scale, float fill_value, bool invert_mask, MaskBroadcastMeta m_meta) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_max;
  __shared__ typename BlockReduce::TempStorage temp_sum;
  __shared__ float s_max;
  __shared__ float s_sum;

  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < outer_size; row += gridDim.x) {
    const TIn *row_in = input + row * axis_size;
    TIn *row_out = output + row * axis_size;
    int64_t m_row_off = 0;
    int64_t row_in_seq = 0;
    if constexpr (kMaskMode == kMaskExplicit) {
      m_row_off = ComputeMaskRowOffset(row, m_meta);
    } else if constexpr (kMaskMode == kMaskCausal) {
      row_in_seq = FastRowMod(row, m_meta);
    }

    float thread_max = -INFINITY;
    for (int64_t col = tid; col < axis_size; col += BLOCK_SIZE) {
      float v = common::cuda::Cast<float>(row_in[col]) * scale;
      if constexpr (kMaskMode == kMaskExplicit) {
        if (EvalMask(mask, m_row_off + col * m_meta.col_stride,
                     m_meta.mask_kind, invert_mask)) {
          v = fill_value;
        }
      } else if constexpr (kMaskMode == kMaskCausal) {
        if (col > row_in_seq) {
          v = fill_value;
        }
      }
      thread_max = fmaxf(thread_max, v);
    }
    const float b_max = BlockReduce(temp_max).Reduce(thread_max, CubMaxOp());
    if (tid == 0) {
      s_max = b_max;
    }
    __syncthreads();
    const float r_max = s_max;

    float thread_sum = 0.0f;
    for (int64_t col = tid; col < axis_size; col += BLOCK_SIZE) {
      float v = common::cuda::Cast<float>(row_in[col]) * scale;
      if constexpr (kMaskMode == kMaskExplicit) {
        if (EvalMask(mask, m_row_off + col * m_meta.col_stride,
                     m_meta.mask_kind, invert_mask)) {
          v = fill_value;
        }
      } else if constexpr (kMaskMode == kMaskCausal) {
        if (col > row_in_seq) {
          v = fill_value;
        }
      }
      const float e = __expf(v - r_max);
      row_out[col] = common::cuda::Cast<TIn>(e);
      thread_sum += e;
    }
    const float b_sum = BlockReduce(temp_sum).Sum(thread_sum);
    if (tid == 0) {
      s_sum = b_sum;
    }
    __syncthreads();
    const float inv_sum = __frcp_rn(s_sum);

    for (int64_t col = tid; col < axis_size; col += BLOCK_SIZE) {
      row_out[col] = common::cuda::Cast<TIn>(
          common::cuda::Cast<float>(row_out[col]) * inv_sum);
    }
    __syncthreads();
  }
}

template <typename TOut, typename TGrad, typename TY, int kThreadsPerRow,
          int kVec, int kMaxVecs, MaskMode kMaskMode, typename TMask = float>
__global__ void ScaledMaskedSoftmaxBackwardWarpVecKernel(
    TOut *__restrict__ grad_input, const TGrad *__restrict__ grad_output,
    const TY *__restrict__ output, const void *__restrict__ mask,
    int64_t outer_size, int64_t axis_size, float scale, bool invert_mask,
    MaskBroadcastMeta m_meta) {
  constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
  const int lane_id = threadIdx.x % kThreadsPerRow;
  const int row_in_block = threadIdx.x / kThreadsPerRow;
  const int64_t row_base_stride =
      static_cast<int64_t>(gridDim.x) * kRowsPerBlock;
  const int64_t num_vecs = axis_size / kVec;

  for (int64_t row_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < outer_size; row_base += row_base_stride) {
    const int64_t row = row_base + row_in_block;
    float y_vals[kMaxVecs][kVec];
    float dy_vals[kMaxVecs][kVec];
    float thread_dot = 0.0f;
    if (row < outer_size) {
      const TY *row_y = output + row * axis_size;
      const TGrad *row_dy = grad_output + row * axis_size;
#pragma unroll
      for (int i = 0; i < kMaxVecs; ++i) {
        const int64_t v_idx = lane_id + i * kThreadsPerRow;
        if (v_idx < num_vecs) {
          const int64_t col0 = v_idx * kVec;
          SmsLoadFloatVec<TY, kVec>(row_y + col0, y_vals[i]);
          SmsLoadFloatVec<TGrad, kVec>(row_dy + col0, dy_vals[i]);
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            thread_dot += y_vals[i][j] * dy_vals[i][j];
          }
        }
      }
    }
    const float row_dot = SubWarpAllReduceSum<kThreadsPerRow>(thread_dot);

    if (row < outer_size) {
      TOut *row_dx = grad_input + row * axis_size;
      int64_t m_row_off = 0;
      int64_t row_in_seq = 0;
      if constexpr (kMaskMode == kMaskExplicit) {
        m_row_off = ComputeMaskRowOffset(row, m_meta);
      } else if constexpr (kMaskMode == kMaskCausal) {
        row_in_seq = FastRowMod(row, m_meta);
      }
#pragma unroll
      for (int i = 0; i < kMaxVecs; ++i) {
        const int64_t v_idx = lane_id + i * kThreadsPerRow;
        if (v_idx < num_vecs) {
          const int64_t col0 = v_idx * kVec;
          float dx_v[kVec];
          if constexpr (kMaskMode == kMaskExplicit) {
            float m_vals[kVec];
            SmsLoadFloatVec<TMask, kVec>(
                static_cast<const TMask *>(mask) + m_row_off + col0, m_vals);
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
              const bool masked =
                  invert_mask ? (m_vals[j] == 0.0f) : (m_vals[j] == 1.0f);
              dx_v[j] =
                  masked ? 0.0f
                         : (scale * y_vals[i][j] * (dy_vals[i][j] - row_dot));
            }
          } else if constexpr (kMaskMode == kMaskCausal) {
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
              dx_v[j] =
                  ((col0 + j) > row_in_seq)
                      ? 0.0f
                      : (scale * y_vals[i][j] * (dy_vals[i][j] - row_dot));
            }
          } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
              dx_v[j] = scale * y_vals[i][j] * (dy_vals[i][j] - row_dot);
            }
          }
          SmsStoreFloatVec<TOut, kVec>(row_dx + col0, dx_v);
        }
      }
    }
  }
}

template <typename TOut, typename TGrad, typename TY, int kThreadsPerRow,
          int kMaxElems, MaskMode kMaskMode>
__global__ void ScaledMaskedSoftmaxBackwardWarpKernel(
    TOut *__restrict__ grad_input, const TGrad *__restrict__ grad_output,
    const TY *__restrict__ output, const void *__restrict__ mask,
    int64_t outer_size, int64_t axis_size, float scale, bool invert_mask,
    MaskBroadcastMeta m_meta) {
  constexpr int kRowsPerBlock = kSoftmaxWarpBlockThreads / kThreadsPerRow;
  const int lane_id = threadIdx.x % kThreadsPerRow;
  const int row_in_block = threadIdx.x / kThreadsPerRow;
  const int64_t row_base_stride =
      static_cast<int64_t>(gridDim.x) * kRowsPerBlock;

  for (int64_t row_base = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock;
       row_base < outer_size; row_base += row_base_stride) {
    const int64_t row = row_base + row_in_block;
    float y_vals[kMaxElems];
    float dy_vals[kMaxElems];
    float thread_dot = 0.0f;
    if (row < outer_size) {
      const TY *row_y = output + row * axis_size;
      const TGrad *row_dy = grad_output + row * axis_size;
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          const float y = common::cuda::Cast<float>(row_y[col]);
          const float dy = common::cuda::Cast<float>(row_dy[col]);
          y_vals[i] = y;
          dy_vals[i] = dy;
          thread_dot += y * dy;
        }
      }
    }
    const float row_dot = SubWarpAllReduceSum<kThreadsPerRow>(thread_dot);

    if (row < outer_size) {
      TOut *row_dx = grad_input + row * axis_size;
      int64_t m_row_off = 0;
      int64_t row_in_seq = 0;
      if constexpr (kMaskMode == kMaskExplicit) {
        m_row_off = ComputeMaskRowOffset(row, m_meta);
      } else if constexpr (kMaskMode == kMaskCausal) {
        row_in_seq = FastRowMod(row, m_meta);
      }
#pragma unroll
      for (int i = 0; i < kMaxElems; ++i) {
        const int64_t col = lane_id + i * kThreadsPerRow;
        if (col < axis_size) {
          bool masked = false;
          if constexpr (kMaskMode == kMaskExplicit) {
            masked = EvalMask(mask, m_row_off + col * m_meta.col_stride,
                              m_meta.mask_kind, invert_mask);
          } else if constexpr (kMaskMode == kMaskCausal) {
            masked = (col > row_in_seq);
          }
          const float dx =
              masked ? 0.0f : (scale * y_vals[i] * (dy_vals[i] - row_dot));
          row_dx[col] = common::cuda::Cast<TOut>(dx);
        }
      }
    }
  }
}

template <int BLOCK_SIZE, typename TOut, typename TGrad, typename TY,
          MaskMode kMaskMode>
__global__ void ScaledMaskedSoftmaxBackwardBlockKernel(
    TOut *__restrict__ grad_input, const TGrad *__restrict__ grad_output,
    const TY *__restrict__ output, const void *__restrict__ mask,
    int64_t outer_size, int64_t axis_size, float scale, bool invert_mask,
    MaskBroadcastMeta m_meta) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_sum;
  __shared__ float s_dot;

  const int tid = threadIdx.x;
  for (int64_t row = blockIdx.x; row < outer_size; row += gridDim.x) {
    const TY *row_y = output + row * axis_size;
    const TGrad *row_dy = grad_output + row * axis_size;
    TOut *row_dx = grad_input + row * axis_size;
    int64_t m_row_off = 0;
    int64_t row_in_seq = 0;
    if constexpr (kMaskMode == kMaskExplicit) {
      m_row_off = ComputeMaskRowOffset(row, m_meta);
    } else if constexpr (kMaskMode == kMaskCausal) {
      row_in_seq = FastRowMod(row, m_meta);
    }

    float thread_dot = 0.0f;
    for (int64_t col = tid; col < axis_size; col += BLOCK_SIZE) {
      thread_dot += common::cuda::Cast<float>(row_y[col]) *
                    common::cuda::Cast<float>(row_dy[col]);
    }
    const float b_dot = BlockReduce(temp_sum).Sum(thread_dot);
    if (tid == 0) {
      s_dot = b_dot;
    }
    __syncthreads();
    const float r_dot = s_dot;

    for (int64_t col = tid; col < axis_size; col += BLOCK_SIZE) {
      bool masked = false;
      if constexpr (kMaskMode == kMaskExplicit) {
        masked = EvalMask(mask, m_row_off + col * m_meta.col_stride,
                          m_meta.mask_kind, invert_mask);
      } else if constexpr (kMaskMode == kMaskCausal) {
        masked = (col > row_in_seq);
      }
      const float dx = masked
                           ? 0.0f
                           : (scale * common::cuda::Cast<float>(row_y[col]) *
                              (common::cuda::Cast<float>(row_dy[col]) - r_dot));
      row_dx[col] = common::cuda::Cast<TOut>(dx);
    }
    __syncthreads();
  }
}

template <typename TIn, int kVec, MaskMode kMaskMode, typename TMask = float>
bool TryLaunchSmsFwdVec(TIn *out, const TIn *in, const void *mask,
                        int64_t outer_size, int64_t axis_size, float scale,
                        float fill_value, bool invert_mask,
                        const MaskBroadcastMeta &meta, cudaStream_t stream) {
  const int64_t num_vecs = axis_size / kVec;
  auto go = [&]<int kT, int kMaxVecs>() {
    constexpr int kR = kSoftmaxWarpBlockThreads / kT;
    const int blocks = static_cast<int>(
        std::min<int64_t>((outer_size + kR - 1) / kR, kMaxSoftmaxWarpBlocks));
    ScaledMaskedSoftmaxForwardWarpVecKernel<TIn, kT, kVec, kMaxVecs, kMaskMode,
                                            TMask>
        <<<blocks, kSoftmaxWarpBlockThreads, 0, stream>>>(
            out, in, mask, outer_size, axis_size, scale, fill_value,
            invert_mask, meta);
  };
  if (num_vecs <= 8) {
    go.template operator()<8, 1>();
    return true;
  }
  if (num_vecs <= 16) {
    go.template operator()<16, 1>();
    return true;
  }
  if (num_vecs <= 32) {
    go.template operator()<32, 1>();
    return true;
  }
  if (num_vecs <= 64) {
    go.template operator()<32, 2>();
    return true;
  }
  if constexpr (kVec == 4) {
    if (num_vecs <= 128) {
      go.template operator()<32, 4>();
      return true;
    }
  }
  return false;
}

template <typename TIn, MaskMode kMaskMode>
void LaunchScaledMaskedSoftmaxForward(TIn *out, const TIn *in, const void *mask,
                                      int64_t outer_size, int64_t axis_size,
                                      float scale, float fill_value,
                                      bool invert_mask,
                                      const MaskBroadcastMeta &meta,
                                      cudaStream_t stream) {
  constexpr int kVec = std::is_same_v<TIn, float> ? 4 : 8;
  if ((axis_size % kVec) == 0 && axis_size <= 512 &&
      SmsPtrAlignedTo(in, SmsVecAlignBytes<TIn, kVec>()) &&
      SmsPtrAlignedTo(out, SmsVecAlignBytes<TIn, kVec>())) {
    if constexpr (kMaskMode != kMaskExplicit) {
      if (TryLaunchSmsFwdVec<TIn, kVec, kMaskMode>(out, in, mask, outer_size,
                                                   axis_size, scale, fill_value,
                                                   invert_mask, meta, stream)) {
        return;
      }
    } else {
      auto try_mask = [&]<typename TMask>() {
        return CanVectorizeMask<TMask, kVec>(mask, meta) &&
               TryLaunchSmsFwdVec<TIn, kVec, kMaskExplicit, TMask>(
                   out, in, mask, outer_size, axis_size, scale, fill_value,
                   invert_mask, meta, stream);
      };
      if ((meta.mask_kind == kMaskF32 &&
           try_mask.template operator()<float>()) ||
          (meta.mask_kind == kMaskU8 &&
           try_mask.template operator()<uint8_t>()) ||
          (meta.mask_kind == kMaskBF16 &&
           try_mask.template operator()<nv_bfloat16>()) ||
          (meta.mask_kind == kMaskF16 &&
           try_mask.template operator()<half>())) {
        return;
      }
    }
  }
  if (axis_size <= 64) {
    constexpr int kT = 16;
    constexpr int kR = kSoftmaxWarpBlockThreads / kT;
    const int blocks = static_cast<int>(
        std::min<int64_t>((outer_size + kR - 1) / kR, kMaxSoftmaxWarpBlocks));
    ScaledMaskedSoftmaxForwardWarpKernel<TIn, kT, 4, kMaskMode>
        <<<blocks, kSoftmaxWarpBlockThreads, 0, stream>>>(
            out, in, mask, outer_size, axis_size, scale, fill_value,
            invert_mask, meta);
  } else if (axis_size <= 256) {
    constexpr int kT = 32;
    constexpr int kR = kSoftmaxWarpBlockThreads / kT;
    const int blocks = static_cast<int>(
        std::min<int64_t>((outer_size + kR - 1) / kR, kMaxSoftmaxWarpBlocks));
    ScaledMaskedSoftmaxForwardWarpKernel<TIn, kT, 8, kMaskMode>
        <<<blocks, kSoftmaxWarpBlockThreads, 0, stream>>>(
            out, in, mask, outer_size, axis_size, scale, fill_value,
            invert_mask, meta);
  } else {
    constexpr int kBlock = 256;
    const int blocks =
        static_cast<int>(std::min<int64_t>(outer_size, kMaxSoftmaxWarpBlocks));
    ScaledMaskedSoftmaxForwardBlockKernel<kBlock, TIn, kMaskMode>
        <<<blocks, kBlock, 0, stream>>>(out, in, mask, outer_size, axis_size,
                                        scale, fill_value, invert_mask, meta);
  }
}

template <typename TOut, typename TGrad, typename TY, int kVec,
          MaskMode kMaskMode, typename TMask = float>
bool TryLaunchSmsBwdVec(TOut *dx, const TGrad *dy, const TY *y,
                        const void *mask, int64_t outer_size, int64_t axis_size,
                        float scale, bool invert_mask,
                        const MaskBroadcastMeta &meta, cudaStream_t stream) {
  const int64_t num_vecs = axis_size / kVec;
  auto go = [&]<int kT, int kMaxVecs>() {
    constexpr int kR = kSoftmaxWarpBlockThreads / kT;
    const int blocks = static_cast<int>(
        std::min<int64_t>((outer_size + kR - 1) / kR, kMaxSoftmaxWarpBlocks));
    ScaledMaskedSoftmaxBackwardWarpVecKernel<TOut, TGrad, TY, kT, kVec,
                                             kMaxVecs, kMaskMode, TMask>
        <<<blocks, kSoftmaxWarpBlockThreads, 0, stream>>>(
            dx, dy, y, mask, outer_size, axis_size, scale, invert_mask, meta);
  };
  if (num_vecs <= 8) {
    go.template operator()<8, 1>();
    return true;
  }
  if (num_vecs <= 16) {
    go.template operator()<16, 1>();
    return true;
  }
  if (num_vecs <= 32) {
    go.template operator()<32, 1>();
    return true;
  }
  if (num_vecs <= 64) {
    go.template operator()<32, 2>();
    return true;
  }
  if constexpr (kVec == 4) {
    if (num_vecs <= 128) {
      go.template operator()<32, 4>();
      return true;
    }
  }
  return false;
}

template <typename TOut, typename TGrad, typename TY, MaskMode kMaskMode>
void LaunchScaledMaskedSoftmaxBackward(TOut *dx, const TGrad *dy, const TY *y,
                                       const void *mask, int64_t outer_size,
                                       int64_t axis_size, float scale,
                                       bool invert_mask,
                                       const MaskBroadcastMeta &meta,
                                       cudaStream_t stream) {
  constexpr bool kCommonBwdCombo =
      (std::is_same_v<TOut, TY> || std::is_same_v<TOut, float>)&&(
          std::is_same_v<TGrad, TY> || std::is_same_v<TGrad, float>);
  if constexpr (kCommonBwdCombo) {
    constexpr int kVec = std::is_same_v<TY, float> ? 4 : 8;
    if ((axis_size % kVec) == 0 && axis_size <= 512 &&
        SmsPtrAlignedTo(dx, SmsVecAlignBytes<TOut, kVec>()) &&
        SmsPtrAlignedTo(dy, SmsVecAlignBytes<TGrad, kVec>()) &&
        SmsPtrAlignedTo(y, SmsVecAlignBytes<TY, kVec>())) {
      if constexpr (kMaskMode != kMaskExplicit) {
        if (TryLaunchSmsBwdVec<TOut, TGrad, TY, kVec, kMaskMode>(
                dx, dy, y, mask, outer_size, axis_size, scale, invert_mask,
                meta, stream)) {
          return;
        }
      } else {
        auto try_mask = [&]<typename TMask>() {
          return CanVectorizeMask<TMask, kVec>(mask, meta) &&
                 TryLaunchSmsBwdVec<TOut, TGrad, TY, kVec, kMaskExplicit,
                                    TMask>(dx, dy, y, mask, outer_size,
                                           axis_size, scale, invert_mask, meta,
                                           stream);
        };
        if ((meta.mask_kind == kMaskF32 &&
             try_mask.template operator()<float>()) ||
            (meta.mask_kind == kMaskU8 &&
             try_mask.template operator()<uint8_t>())) {
          return;
        }
      }
    }
  }
  if (axis_size <= 64) {
    constexpr int kT = 16;
    constexpr int kR = kSoftmaxWarpBlockThreads / kT;
    const int blocks = static_cast<int>(
        std::min<int64_t>((outer_size + kR - 1) / kR, kMaxSoftmaxWarpBlocks));
    ScaledMaskedSoftmaxBackwardWarpKernel<TOut, TGrad, TY, kT, 4, kMaskMode>
        <<<blocks, kSoftmaxWarpBlockThreads, 0, stream>>>(
            dx, dy, y, mask, outer_size, axis_size, scale, invert_mask, meta);
  } else if (axis_size <= 256) {
    constexpr int kT = 32;
    constexpr int kR = kSoftmaxWarpBlockThreads / kT;
    const int blocks = static_cast<int>(
        std::min<int64_t>((outer_size + kR - 1) / kR, kMaxSoftmaxWarpBlocks));
    ScaledMaskedSoftmaxBackwardWarpKernel<TOut, TGrad, TY, kT, 8, kMaskMode>
        <<<blocks, kSoftmaxWarpBlockThreads, 0, stream>>>(
            dx, dy, y, mask, outer_size, axis_size, scale, invert_mask, meta);
  } else {
    constexpr int kBlock = 256;
    const int blocks =
        static_cast<int>(std::min<int64_t>(outer_size, kMaxSoftmaxWarpBlocks));
    ScaledMaskedSoftmaxBackwardBlockKernel<kBlock, TOut, TGrad, TY, kMaskMode>
        <<<blocks, kBlock, 0, stream>>>(dx, dy, y, mask, outer_size, axis_size,
                                        scale, invert_mask, meta);
  }
}

}  // namespace

std::shared_ptr<Tensor> ScaledMaskedSoftmaxForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &mask,
    float scale, float fill_value, bool invert_mask, bool is_causal) {
  CHECK(!is_causal || !mask)
      << "ScaledMaskedSoftmaxForward: is_causal cannot be combined with mask";
  auto in_ref = input->IsContiguous()
                    ? input
                    : input->EnsureContiguous("ScaledMaskedSoftmaxForward",
                                              FallbackReason::kUnadaptedOp);
  const auto &dims = in_ref->Dims();
  CHECK_GE(dims.size(), 1U);
  const int64_t axis_size = dims.back();
  int64_t outer_size = 1;
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    outer_size *= dims[i];
  }
  auto output =
      std::make_shared<Tensor>(dims, in_ref->Dtype(), in_ref->GetDevice());
  if (outer_size == 0 || axis_size == 0) {
    return output;
  }

  MaskBroadcastMeta m_meta;
  if (is_causal) {
    const int64_t t_q = (dims.size() >= 2U) ? dims[dims.size() - 2U] : 1;
    InitFastRowMod(&m_meta, outer_size, t_q);
  } else if (mask) {
    CHECK(BuildMaskBroadcastMeta(dims, mask->Dims(), mask->Strides(),
                                 outer_size, &m_meta))
        << "ScaledMaskedSoftmaxForward: incompatible mask shape";
    m_meta.mask_kind = ToMaskDtypeKind(mask->Dtype());
  }

  const auto device = in_ref->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16,
                               DataType::kFLOAT16>(
      in_ref->Dtype(),
      [&]<typename TIn>() {
        if (is_causal) {
          LaunchScaledMaskedSoftmaxForward<TIn, kMaskCausal>(
              static_cast<TIn *>(output->DataPtr()),
              static_cast<const TIn *>(in_ref->DataPtr()), nullptr, outer_size,
              axis_size, scale, fill_value, invert_mask, m_meta, cuda_stream);
        } else if (!mask) {
          LaunchScaledMaskedSoftmaxForward<TIn, kMaskNone>(
              static_cast<TIn *>(output->DataPtr()),
              static_cast<const TIn *>(in_ref->DataPtr()), nullptr, outer_size,
              axis_size, scale, fill_value, invert_mask, m_meta, cuda_stream);
        } else {
          LaunchScaledMaskedSoftmaxForward<TIn, kMaskExplicit>(
              static_cast<TIn *>(output->DataPtr()),
              static_cast<const TIn *>(in_ref->DataPtr()), mask->DataPtr(),
              outer_size, axis_size, scale, fill_value, invert_mask, m_meta,
              cuda_stream);
        }
      },
      "CUDA ScaledMaskedSoftmaxForward");
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::shared_ptr<Tensor> ScaledMaskedSoftmaxBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &mask,
    float scale, bool invert_mask, DataType out_dtype, bool is_causal) {
  CHECK(!is_causal || !mask)
      << "ScaledMaskedSoftmaxBackward: is_causal cannot be combined with mask";
  auto go_ref = grad_output->IsContiguous() ? grad_output
                                            : grad_output->EnsureContiguous(
                                                  "ScaledMaskedSoftmaxBackward",
                                                  FallbackReason::kUnadaptedOp);
  auto out_ref = output->IsContiguous()
                     ? output
                     : output->EnsureContiguous("ScaledMaskedSoftmaxBackward",
                                                FallbackReason::kUnadaptedOp);
  const auto &dims = out_ref->Dims();
  CHECK_GE(dims.size(), 1U);
  const int64_t axis_size = dims.back();
  int64_t outer_size = 1;
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    outer_size *= dims[i];
  }
  auto grad_input =
      std::make_shared<Tensor>(dims, out_dtype, out_ref->GetDevice());
  if (outer_size == 0 || axis_size == 0) {
    return grad_input;
  }

  MaskBroadcastMeta m_meta;
  if (is_causal) {
    const int64_t t_q = (dims.size() >= 2U) ? dims[dims.size() - 2U] : 1;
    InitFastRowMod(&m_meta, outer_size, t_q);
  } else if (mask) {
    CHECK(BuildMaskBroadcastMeta(dims, mask->Dims(), mask->Strides(),
                                 outer_size, &m_meta))
        << "ScaledMaskedSoftmaxBackward: incompatible mask shape";
    m_meta.mask_kind = ToMaskDtypeKind(mask->Dtype());
  }

  const auto device = out_ref->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  using FpTypes =
      DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16>;
  core::cuda::DispatchCudaFunc<FpTypes, FpTypes, FpTypes>(
      {out_dtype, go_ref->Dtype(), out_ref->Dtype()},
      [&]<typename TOut, typename TGrad, typename TY>() {
        if (is_causal) {
          LaunchScaledMaskedSoftmaxBackward<TOut, TGrad, TY, kMaskCausal>(
              static_cast<TOut *>(grad_input->DataPtr()),
              static_cast<const TGrad *>(go_ref->DataPtr()),
              static_cast<const TY *>(out_ref->DataPtr()), nullptr, outer_size,
              axis_size, scale, invert_mask, m_meta, cuda_stream);
        } else if (!mask) {
          LaunchScaledMaskedSoftmaxBackward<TOut, TGrad, TY, kMaskNone>(
              static_cast<TOut *>(grad_input->DataPtr()),
              static_cast<const TGrad *>(go_ref->DataPtr()),
              static_cast<const TY *>(out_ref->DataPtr()), nullptr, outer_size,
              axis_size, scale, invert_mask, m_meta, cuda_stream);
        } else {
          LaunchScaledMaskedSoftmaxBackward<TOut, TGrad, TY, kMaskExplicit>(
              static_cast<TOut *>(grad_input->DataPtr()),
              static_cast<const TGrad *>(go_ref->DataPtr()),
              static_cast<const TY *>(out_ref->DataPtr()), mask->DataPtr(),
              outer_size, axis_size, scale, invert_mask, m_meta, cuda_stream);
        }
      },
      "CUDA ScaledMaskedSoftmaxBackward");
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SOFTMAX_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SOFTMAX_KERNEL(SoftmaxForward)
REGISTER_CUDA_SOFTMAX_KERNEL(SoftmaxBackward)
REGISTER_CUDA_SOFTMAX_KERNEL(ScaledMaskedSoftmaxForward)
REGISTER_CUDA_SOFTMAX_KERNEL(ScaledMaskedSoftmaxBackward)

#undef REGISTER_CUDA_SOFTMAX_KERNEL
