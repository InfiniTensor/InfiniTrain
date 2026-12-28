#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/strided_layout.cuh"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kMaxTransposeDims = 8;
constexpr int kTransposeTileDim = 32;
constexpr int kTransposeBlockRows = 8;

struct TransposeMeta {
  int64_t in_strides[kMaxTransposeDims]{};
  int64_t out_strides[kMaxTransposeDims]{};
  int ndim = 0;
  int dim0 = 0;
  int dim1 = 0;
};

// Packed transpose kernel for non-unit inner spans (e.g. [B, T, H, D] ->
// [B, H, T, D]): assigns a power-of-2 thread group per inner row so short rows
// (head_dim 64 = 8..16 uint4s) share each 256-thread block with zero idle
// warps.
int ChooseThreadsPerRow(int64_t work, int min_threads) {
  int tpr = min_threads;
  while (tpr < 256 && static_cast<int64_t>(tpr) < work) {
    tpr <<= 1;
  }
  return tpr;
}

template <typename T>
__global__ void TransposeInnerBlockKernel(const T *__restrict__ input,
                                          T *__restrict__ output, int64_t outer,
                                          int64_t d0, int64_t mid, int64_t d1,
                                          int64_t inner, bool use_vec4,
                                          int threads_per_row) {
  const int64_t total_rows = outer * d1 * mid * d0;
  const int64_t inner_vec =
      use_vec4 ? (inner * static_cast<int64_t>(sizeof(T))) / 16 : 0;
  const int rows_per_block = blockDim.x / threads_per_row;
  const int row_in_block = threadIdx.x / threads_per_row;
  const int lane = threadIdx.x & (threads_per_row - 1);
  const int64_t row_stride = static_cast<int64_t>(gridDim.x) * rows_per_block;

  for (int64_t dst_row =
           static_cast<int64_t>(blockIdx.x) * rows_per_block + row_in_block;
       dst_row < total_rows; dst_row += row_stride) {
    int64_t rem = dst_row;
    const int64_t i0 = rem % d0;
    rem /= d0;
    const int64_t m = rem % mid;
    rem /= mid;
    const int64_t i1 = rem % d1;
    const int64_t o = rem / d1;
    const int64_t src_row = ((o * d0 + i0) * mid + m) * d1 + i1;

    const T *src_ptr = input + src_row * inner;
    T *dst_ptr = output + dst_row * inner;

    if (use_vec4) {
      const uint4 *src_v = reinterpret_cast<const uint4 *>(src_ptr);
      uint4 *dst_v = reinterpret_cast<uint4 *>(dst_ptr);
      for (int64_t k = lane; k < inner_vec; k += threads_per_row) {
        dst_v[k] = src_v[k];
      }
    } else {
      for (int64_t k = lane; k < inner; k += threads_per_row) {
        dst_ptr[k] = src_ptr[k];
      }
    }
  }
}

// Shared-memory 32x33 bank-conflict-free 2D tiled transpose for adjacent outer
// dimensions with unit inner stride (mid == 1, inner == 1).
template <typename T>
__global__ void Transpose2DTiledKernel(const T *__restrict__ input,
                                       T *__restrict__ output, int64_t batches,
                                       int64_t rows, int64_t cols) {
  __shared__ T tile[kTransposeTileDim][kTransposeTileDim + 1];

  const int64_t x_in =
      static_cast<int64_t>(blockIdx.x) * kTransposeTileDim + threadIdx.x;
  const int64_t y_in_base =
      static_cast<int64_t>(blockIdx.y) * kTransposeTileDim + threadIdx.y;
  const int64_t x_out =
      static_cast<int64_t>(blockIdx.y) * kTransposeTileDim + threadIdx.x;
  const int64_t y_out_base =
      static_cast<int64_t>(blockIdx.x) * kTransposeTileDim + threadIdx.y;
  const int64_t plane = rows * cols;

  for (int64_t b = blockIdx.z; b < batches; b += gridDim.z) {
    const T *src_plane = input + b * plane;
    T *dst_plane = output + b * plane;

#pragma unroll
    for (int j = 0; j < kTransposeTileDim; j += kTransposeBlockRows) {
      const int64_t y_in = y_in_base + j;
      if (y_in < rows && x_in < cols) {
        tile[threadIdx.y + j][threadIdx.x] = src_plane[y_in * cols + x_in];
      }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < kTransposeTileDim; j += kTransposeBlockRows) {
      const int64_t y_out = y_out_base + j;
      if (y_out < cols && x_out < rows) {
        dst_plane[y_out * rows + x_out] = tile[threadIdx.x][threadIdx.y + j];
      }
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void TransposeGenericKernel(const T *__restrict__ input,
                                       T *__restrict__ output,
                                       TransposeMeta meta,
                                       int64_t num_elements) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    int64_t remaining = idx;
    int64_t coords[kMaxTransposeDims];
    for (int i = 0; i < meta.ndim; ++i) {
      coords[i] = remaining / meta.out_strides[i];
      remaining %= meta.out_strides[i];
    }
    const int64_t tmp = coords[meta.dim0];
    coords[meta.dim0] = coords[meta.dim1];
    coords[meta.dim1] = tmp;

    int64_t in_flat_idx = 0;
    for (int i = 0; i < meta.ndim; ++i) {
      in_flat_idx += coords[i] * meta.in_strides[i];
    }
    output[idx] = input[in_flat_idx];
  }
}

template <typename T, bool kIsBackward>
__global__ void MaskTailVecKernel(const T *__restrict__ input,
                                  const T *__restrict__ mask,
                                  T *__restrict__ output, T value,
                                  int64_t batch_size, int64_t vec_cols) {
  constexpr int kElemsPerVec = static_cast<int>(sizeof(uint4) / sizeof(T));

  const int64_t x = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (x >= vec_cols) {
    return;
  }

  const uint4 *mask_v = reinterpret_cast<const uint4 *>(mask);
  const uint4 m_vec = mask_v[x];
  const T *m_e = reinterpret_cast<const T *>(&m_vec);

  const uint4 *in_v = reinterpret_cast<const uint4 *>(input);
  uint4 *out_v = reinterpret_cast<uint4 *>(output);
  const T fill_val = kIsBackward ? T(0) : value;

  for (int64_t b = blockIdx.y; b < batch_size; b += gridDim.y) {
    const int64_t idx = b * vec_cols + x;
    const uint4 in_vec = in_v[idx];
    const T *in_e = reinterpret_cast<const T *>(&in_vec);
    uint4 out_vec;
    T *out_e = reinterpret_cast<T *>(&out_vec);
#pragma unroll
    for (int k = 0; k < kElemsPerVec; ++k) {
      out_e[k] = (m_e[k] == T(1)) ? fill_val : in_e[k];
    }
    out_v[idx] = out_vec;
  }
}

template <typename T, bool kIsBackward>
__global__ void MaskTailScalarKernel(const T *__restrict__ input,
                                     const T *__restrict__ mask,
                                     T *__restrict__ output, T value,
                                     int64_t batch_size, int64_t mask_size) {
  const int64_t x = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (x >= mask_size) {
    return;
  }
  const bool masked = (mask[x] == T(1));
  const T fill_val = kIsBackward ? T(0) : value;
  for (int64_t b = blockIdx.y; b < batch_size; b += gridDim.y) {
    const int64_t idx = b * mask_size + x;
    output[idx] = masked ? fill_val : input[idx];
  }
}

template <typename T>
__global__ void RepeatInterleaveInnerVecKernel(
    const T *__restrict__ input, T *__restrict__ output, int64_t outer,
    int64_t dim_size, int64_t repeat, int64_t inner_vec, int threads_per_row,
    StridedLayout source) {
  const int64_t total_out_rows = outer * dim_size * repeat;
  const uint4 *src_v = reinterpret_cast<const uint4 *>(input);
  uint4 *dst_v = reinterpret_cast<uint4 *>(output);
  const int rows_per_block = blockDim.x / threads_per_row;
  const int row_in_block = threadIdx.x / threads_per_row;
  const int lane = threadIdx.x & (threads_per_row - 1);
  const int64_t row_stride = static_cast<int64_t>(gridDim.x) * rows_per_block;

  for (int64_t out_row =
           static_cast<int64_t>(blockIdx.x) * rows_per_block + row_in_block;
       out_row < total_out_rows; out_row += row_stride) {
    const int64_t in_row = out_row / repeat;
    uint4 *dst_row = dst_v + out_row * inner_vec;
    for (int64_t k = lane; k < inner_vec; k += threads_per_row) {
      dst_row[k] = src_v[source.Offset(in_row * inner_vec + k)];
    }
  }
}

template <typename ElemT>
__global__ void StridedCopyInnerRunKernel(layout::StridedCopyParams p,
                                          int64_t outer_rows, int64_t inner,
                                          int threads_per_row) {
  auto *dst = static_cast<ElemT *>(p.dst);
  const auto *src = static_cast<const ElemT *>(p.src);
  const int outer_dims = p.ndim - 1;
  const bool vec_len_ok =
      (inner * static_cast<int64_t>(sizeof(ElemT))) % 16 == 0;
  const int64_t inner_vec =
      vec_len_ok ? (inner * static_cast<int64_t>(sizeof(ElemT))) / 16 : 0;
  const int rows_per_block = blockDim.x / threads_per_row;
  const int row_in_block = threadIdx.x / threads_per_row;
  const int lane = threadIdx.x & (threads_per_row - 1);
  const int64_t row_stride = static_cast<int64_t>(gridDim.x) * rows_per_block;

  for (int64_t row =
           static_cast<int64_t>(blockIdx.x) * rows_per_block + row_in_block;
       row < outer_rows; row += row_stride) {
    int64_t rem = row;
    int64_t doff = 0;
    int64_t soff = 0;
    for (int d = outer_dims - 1; d >= 0; --d) {
      const int64_t c = rem % p.sizes[d];
      rem /= p.sizes[d];
      doff += c * p.dst_strides[d];
      soff += c * p.src_strides[d];
    }
    ElemT *dst_row = dst + doff;
    const ElemT *src_row = src + soff;
    const bool aligned = vec_len_ok && ((reinterpret_cast<uintptr_t>(dst_row) |
                                         reinterpret_cast<uintptr_t>(src_row)) %
                                            16 ==
                                        0);
    if (aligned) {
      uint4 *dst_v = reinterpret_cast<uint4 *>(dst_row);
      const uint4 *src_v = reinterpret_cast<const uint4 *>(src_row);
      for (int64_t k = lane; k < inner_vec; k += threads_per_row) {
        dst_v[k] = src_v[k];
      }
    } else {
      for (int64_t k = lane; k < inner; k += threads_per_row) {
        dst_row[k] = src_row[k];
      }
    }
  }
}

template <typename ElemT>
__global__ void StridedCopyGenericKernel(layout::StridedCopyParams p) {
  auto *dst = static_cast<ElemT *>(p.dst);
  const auto *src = static_cast<const ElemT *>(p.src);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < p.num_elements; idx += stride) {
    int64_t rem = idx;
    int64_t doff = 0;
    int64_t soff = 0;
    for (int d = p.ndim - 1; d >= 0; --d) {
      const int64_t c = rem % p.sizes[d];
      rem /= p.sizes[d];
      doff += c * p.dst_strides[d];
      soff += c * p.src_strides[d];
    }
    dst[doff] = src[soff];
  }
}

template <typename ElemT>
void LaunchStridedCopyTyped(const layout::StridedCopyParams &p,
                            cudaStream_t stream) {
  if (p.num_elements == 0) {
    return;
  }
  const bool inner_contiguous = p.ndim >= 1 && p.dst_strides[p.ndim - 1] == 1 &&
                                p.src_strides[p.ndim - 1] == 1 &&
                                p.sizes[p.ndim - 1] >= 16;
  if (inner_contiguous) {
    const int64_t inner = p.sizes[p.ndim - 1];
    const int64_t outer_rows = p.num_elements / inner;
    constexpr int kThreads = 256;
    const bool vec_len_ok =
        (inner * static_cast<int64_t>(sizeof(ElemT))) % 16 == 0;
    const int64_t work =
        vec_len_ok ? (inner * static_cast<int64_t>(sizeof(ElemT))) / 16 : inner;
    const int tpr = ChooseThreadsPerRow(work, vec_len_ok ? 8 : 1);
    const int rows_per_block = kThreads / tpr;
    const int blocks = static_cast<int>(std::min<int64_t>(
        (outer_rows + rows_per_block - 1) / rows_per_block, 65535));
    StridedCopyInnerRunKernel<ElemT>
        <<<blocks, kThreads, 0, stream>>>(p, outer_rows, inner, tpr);
  } else {
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>(
        std::min<int64_t>((p.num_elements + kThreads - 1) / kThreads, 65535));
    StridedCopyGenericKernel<ElemT><<<blocks, kThreads, 0, stream>>>(p);
  }
}

template <typename T>
__global__ void BatchedTRoPEForwardKernel(const T *__restrict__ input,
                                          const float *__restrict__ freqs_cis,
                                          T *__restrict__ output,
                                          int64_t rows_per_t, int64_t head_dim,
                                          int64_t total_pairs,
                                          bool interleaved) {
  const int64_t half_d = head_dim / 2;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pair_idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pair_idx < total_pairs; pair_idx += stride) {
    const int64_t j = pair_idx % half_d;
    const int64_t row_global = pair_idx / half_d;
    const int64_t t = row_global / rows_per_t;
    const int64_t base = row_global * head_dim;
    const int64_t i = interleaved ? 2 * j : j;
    const int64_t l = interleaved ? 2 * j + 1 : j + half_d;
    const int64_t f_base = (t * half_d + j) * 2;
    const float c = freqs_cis[f_base];
    const float s = freqs_cis[f_base + 1];
    const float xi = common::cuda::Cast<float>(input[base + i]);
    const float xl = common::cuda::Cast<float>(input[base + l]);
    // Explicit non-FMA FP32 arithmetic matches upstream's separate Mul +
    // Sub/Add rotary kernels bit-for-bit without nvcc --fmad contraction drift.
    output[base + i] =
        common::cuda::Cast<T>(__fsub_rn(__fmul_rn(c, xi), __fmul_rn(s, xl)));
    output[base + l] =
        common::cuda::Cast<T>(__fadd_rn(__fmul_rn(s, xi), __fmul_rn(c, xl)));
  }
}

template <typename T>
__global__ void BatchedTRoPEBackwardKernel(const T *__restrict__ grad_output,
                                           const float *__restrict__ freqs_cis,
                                           float *__restrict__ grad_input,
                                           int64_t rows_per_t, int64_t head_dim,
                                           int64_t total_pairs,
                                           bool interleaved) {
  const int64_t half_d = head_dim / 2;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pair_idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pair_idx < total_pairs; pair_idx += stride) {
    const int64_t j = pair_idx % half_d;
    const int64_t row_global = pair_idx / half_d;
    const int64_t t = row_global / rows_per_t;
    const int64_t base = row_global * head_dim;
    const int64_t i = interleaved ? 2 * j : j;
    const int64_t l = interleaved ? 2 * j + 1 : j + half_d;
    const int64_t f_base = (t * half_d + j) * 2;
    const float c = freqs_cis[f_base];
    const float s = freqs_cis[f_base + 1];
    const float gi = common::cuda::Cast<float>(grad_output[base + i]);
    const float gl = common::cuda::Cast<float>(grad_output[base + l]);
    grad_input[base + i] = __fadd_rn(__fmul_rn(c, gi), __fmul_rn(s, gl));
    grad_input[base + l] = __fadd_rn(__fmul_rn(-s, gi), __fmul_rn(c, gl));
  }
}

}  // namespace

template <typename T>
__global__ void TrilForwardKernel(const T *input, T *output, int rows, int cols,
                                  int64_t diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int row = idx / cols;
  int col = idx % cols;

  if (row - col + diagonal >= 0) {
    output[idx] = input[idx];
  } else {
    output[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TrilForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);
  int64_t rows = input->Dims()[0];
  int64_t cols = input->Dims()[1];

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (rows * cols == 0) {
    return output;
  }

  int threads_per_block = 256;
  int num_blocks = (rows * cols + threads_per_block - 1) / threads_per_block;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        TrilForwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), rows, cols, diagonal);
      },
      "CUDA TrilForward");

  return output;
}

template <typename T>
__global__ void TrilBackwardKernel(const T *grad_output, T *grad_input,
                                   int rows, int cols, int64_t diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int row = idx / cols;
  int col = idx % cols;

  if (row - col + diagonal >= 0) {
    grad_input[idx] = grad_output[idx];
  } else {
    grad_input[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TrilBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  int rows = grad_output->Dims()[0];
  int cols = grad_output->Dims()[1];

  auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                             grad_output->GetDevice());
  if (rows * cols == 0) {
    return grad_input;
  }

  int threads_per_block = 256;
  int num_blocks = (rows * cols + threads_per_block - 1) / threads_per_block;

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        TrilBackwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), rows, cols, diagonal);
      },
      "CUDA TrilBackward");

  return grad_input;
}

template <typename T>
__global__ void TriuForwardKernel(const T *input, T *output, int rows, int cols,
                                  int64_t diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int row = idx / cols;
  int col = idx % cols;

  if (row - col + diagonal <= 0) {
    output[idx] = input[idx];
  } else {
    output[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TriuForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);
  int64_t rows = input->Dims()[0];
  int64_t cols = input->Dims()[1];

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (rows * cols == 0) {
    return output;
  }

  int threads_per_block = 256;
  int num_blocks = (rows * cols + threads_per_block - 1) / threads_per_block;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        TriuForwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), rows, cols, diagonal);
      },
      "CUDA TriuForward");

  return output;
}

template <typename T>
__global__ void TriuBackwardKernel(const T *grad_output, T *grad_input,
                                   int rows, int cols, int64_t diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int row = idx / cols;
  int col = idx % cols;

  if (row - col + diagonal <= 0) {
    grad_input[idx] = grad_output[idx];
  } else {
    grad_input[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TriuBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  int rows = grad_output->Dims()[0];
  int cols = grad_output->Dims()[1];

  auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                             grad_output->GetDevice());
  if (rows * cols == 0) {
    return grad_input;
  }

  int threads_per_block = 256;
  int num_blocks = (rows * cols + threads_per_block - 1) / threads_per_block;
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        TriuBackwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), rows, cols, diagonal);
      },
      "CUDA TriuBackward");

  return grad_input;
}

std::shared_ptr<Tensor> TransposeForward(const std::shared_ptr<Tensor> &input,
                                         int64_t dim0, int64_t dim1) {
  const auto in_dims = input->Dims();
  const int64_t ndim = static_cast<int64_t>(in_dims.size());
  CHECK_LE(ndim, kMaxTransposeDims);
  if (ndim == 0) {
    CHECK(dim0 == 0 && dim1 == 0);
    auto output =
        std::make_shared<Tensor>(in_dims, input->Dtype(), input->GetDevice());
    auto device = input->GetDevice();
    const auto &stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();
    CUDA_CHECK(cudaMemcpyAsync(output->DataPtr(), input->DataPtr(),
                               input->SizeInBytes(), cudaMemcpyDeviceToDevice,
                               stream));
    return output;
  }
  dim0 = dim0 < 0 ? dim0 + ndim : dim0;
  dim1 = dim1 < 0 ? dim1 + ndim : dim1;
  CHECK(dim0 >= 0 && dim0 < ndim && dim1 >= 0 && dim1 < ndim);
  if (dim0 > dim1) {
    std::swap(dim0, dim1);
  }

  std::vector<int64_t> out_dims = in_dims;
  std::swap(out_dims[dim0], out_dims[dim1]);

  auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(out_dims, dtype, input->GetDevice());
  const int64_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return output;
  }

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  if (dim0 == dim1) {
    CUDA_CHECK(cudaMemcpyAsync(output->DataPtr(), input->DataPtr(),
                               input->SizeInBytes(), cudaMemcpyDeviceToDevice,
                               stream));
    return output;
  }

  int64_t outer = 1;
  for (int64_t i = 0; i < dim0; ++i) {
    outer *= in_dims[i];
  }
  const int64_t d0 = in_dims[dim0];
  int64_t mid = 1;
  for (int64_t i = dim0 + 1; i < dim1; ++i) {
    mid *= in_dims[i];
  }
  const int64_t d1 = in_dims[dim1];
  int64_t inner = 1;
  for (int64_t i = dim1 + 1; i < ndim; ++i) {
    inner *= in_dims[i];
  }

  if (inner > 1) {
    const int64_t total_rows = outer * d1 * mid * d0;
    constexpr int kThreads = 256;
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(input->DataPtr()) |
                               reinterpret_cast<uintptr_t>(output->DataPtr());
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          const int64_t inner_bytes = inner * static_cast<int64_t>(sizeof(T));
          const bool use_vec4 = (ptr_bits % 16 == 0) && (inner_bytes >= 16) &&
                                (inner_bytes % 16 == 0);
          const int64_t work = use_vec4 ? (inner_bytes / 16) : inner;
          const int tpr = ChooseThreadsPerRow(work, use_vec4 ? 8 : 1);
          const int rows_per_block = kThreads / tpr;
          const int num_blocks = static_cast<int>(std::min<int64_t>(
              (total_rows + rows_per_block - 1) / rows_per_block, 65535));
          TransposeInnerBlockKernel<T><<<num_blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), outer, d0, mid, d1, inner,
              use_vec4, tpr);
        },
        "CUDA TransposeForward(inner_block)");
    return output;
  }

  if (mid == 1) {
    const dim3 block(kTransposeTileDim, kTransposeBlockRows);
    const dim3 grid(
        static_cast<unsigned>((d1 + kTransposeTileDim - 1) / kTransposeTileDim),
        static_cast<unsigned>((d0 + kTransposeTileDim - 1) / kTransposeTileDim),
        static_cast<unsigned>(std::min<int64_t>(outer, 65535)));
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          Transpose2DTiledKernel<T><<<grid, block, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), outer, d0, d1);
        },
        "CUDA TransposeForward(tiled_2d)");
    return output;
  }

  TransposeMeta meta;
  meta.ndim = static_cast<int>(ndim);
  meta.dim0 = static_cast<int>(dim0);
  meta.dim1 = static_cast<int>(dim1);
  meta.in_strides[ndim - 1] = 1;
  meta.out_strides[ndim - 1] = 1;
  for (int i = static_cast<int>(ndim) - 2; i >= 0; --i) {
    meta.in_strides[i] = meta.in_strides[i + 1] * in_dims[i + 1];
    meta.out_strides[i] = meta.out_strides[i + 1] * out_dims[i + 1];
  }
  constexpr int kThreads = 256;
  const int num_blocks = static_cast<int>(
      std::min<int64_t>((num_elements + kThreads - 1) / kThreads, 65535));
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        TransposeGenericKernel<T><<<num_blocks, kThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), meta, num_elements);
      },
      "CUDA TransposeForward(generic)");
  return output;
}

std::shared_ptr<Tensor> TransposeBackward(
    const std::shared_ptr<Tensor> &grad_output, int64_t dim0, int64_t dim1) {
  return TransposeForward(grad_output, dim1, dim0);
}

void StridedCopy(Device device, layout::StridedCopyParams p) {
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const size_t elem_bytes = kDataTypeToSize.at(p.dtype);
  switch (elem_bytes) {
    case 1:
      LaunchStridedCopyTyped<uint8_t>(p, stream);
      break;
    case 2:
      LaunchStridedCopyTyped<uint16_t>(p, stream);
      break;
    case 4:
      LaunchStridedCopyTyped<uint32_t>(p, stream);
      break;
    case 8:
      LaunchStridedCopyTyped<uint64_t>(p, stream);
      break;
    default:
      LOG(FATAL) << "CUDA StridedCopy: unsupported element size " << elem_bytes;
  }
}

std::shared_ptr<Tensor> BatchedTRoPEForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &freqs_cis, bool interleaved) {
  CHECK(input && input->IsContiguous());
  CHECK(freqs_cis && freqs_cis->IsContiguous());
  CHECK(input->GetDevice() == freqs_cis->GetDevice());
  CHECK(freqs_cis->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(input->Dims().size(), 4);
  CHECK_EQ(freqs_cis->Dims().size(), 3);
  const auto &dims = input->Dims();
  const int64_t t = dims[0];
  const int64_t rows_per_t = dims[1] * dims[2];
  const int64_t head_dim = dims[3];
  CHECK_EQ(head_dim % 2, 0);
  CHECK_GE(freqs_cis->Dims()[0], t);
  CHECK_EQ(freqs_cis->Dims()[1], head_dim / 2);
  CHECK_EQ(freqs_cis->Dims()[2], 2);

  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  const int64_t total_pairs = t * rows_per_t * (head_dim / 2);
  if (total_pairs == 0) {
    return output;
  }

  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  constexpr int kThreads = 256;
  const int num_blocks = static_cast<int>(
      std::min<int64_t>((total_pairs + kThreads - 1) / kThreads, 65535));
  const auto *freqs_ptr = static_cast<const float *>(freqs_cis->DataPtr());

  switch (input->Dtype()) {
    case DataType::kFLOAT32:
      BatchedTRoPEForwardKernel<float><<<num_blocks, kThreads, 0, stream>>>(
          static_cast<const float *>(input->DataPtr()), freqs_ptr,
          static_cast<float *>(output->DataPtr()), rows_per_t, head_dim,
          total_pairs, interleaved);
      break;
    case DataType::kBFLOAT16:
      BatchedTRoPEForwardKernel<nv_bfloat16>
          <<<num_blocks, kThreads, 0, stream>>>(
              static_cast<const nv_bfloat16 *>(input->DataPtr()), freqs_ptr,
              static_cast<nv_bfloat16 *>(output->DataPtr()), rows_per_t,
              head_dim, total_pairs, interleaved);
      break;
    default:
      LOG(FATAL) << "CUDA BatchedTRoPEForward: unsupported dtype";
  }
  return output;
}

std::shared_ptr<Tensor> BatchedTRoPEBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &freqs_cis, bool interleaved) {
  CHECK(grad_output && grad_output->IsContiguous());
  CHECK(freqs_cis && freqs_cis->IsContiguous());
  CHECK(grad_output->GetDevice() == freqs_cis->GetDevice());
  CHECK(freqs_cis->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(grad_output->Dims().size(), 4);
  CHECK_EQ(freqs_cis->Dims().size(), 3);
  const auto &dims = grad_output->Dims();
  const int64_t t = dims[0];
  const int64_t rows_per_t = dims[1] * dims[2];
  const int64_t head_dim = dims[3];
  CHECK_EQ(head_dim % 2, 0);
  CHECK_GE(freqs_cis->Dims()[0], t);
  CHECK_EQ(freqs_cis->Dims()[1], head_dim / 2);
  CHECK_EQ(freqs_cis->Dims()[2], 2);

  auto grad_input = std::make_shared<Tensor>(dims, DataType::kFLOAT32,
                                             grad_output->GetDevice());
  const int64_t total_pairs = t * rows_per_t * (head_dim / 2);
  if (total_pairs == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  constexpr int kThreads = 256;
  const int num_blocks = static_cast<int>(
      std::min<int64_t>((total_pairs + kThreads - 1) / kThreads, 65535));
  const auto *freqs_ptr = static_cast<const float *>(freqs_cis->DataPtr());

  switch (grad_output->Dtype()) {
    case DataType::kFLOAT32:
      BatchedTRoPEBackwardKernel<float><<<num_blocks, kThreads, 0, stream>>>(
          static_cast<const float *>(grad_output->DataPtr()), freqs_ptr,
          static_cast<float *>(grad_input->DataPtr()), rows_per_t, head_dim,
          total_pairs, interleaved);
      break;
    case DataType::kBFLOAT16:
      BatchedTRoPEBackwardKernel<nv_bfloat16>
          <<<num_blocks, kThreads, 0, stream>>>(
              static_cast<const nv_bfloat16 *>(grad_output->DataPtr()),
              freqs_ptr, static_cast<float *>(grad_input->DataPtr()),
              rows_per_t, head_dim, total_pairs, interleaved);
      break;
    default:
      LOG(FATAL) << "CUDA BatchedTRoPEBackward: unsupported dtype";
  }
  return grad_input;
}

namespace {
enum class MaskMode { kLead, kTail };

static bool IsLeadMaskShape(const std::vector<int64_t> &in,
                            const std::vector<int64_t> &mk) {
  if (mk.empty() || in.empty()) {
    return false;
  }
  if (mk.size() > in.size()) {
    return false;
  }
  for (size_t d = 0; d < mk.size(); ++d) {
    if (!(mk[d] == in[d] || mk[d] == 1)) {
      return false;
    }
  }
  return true;
}

static bool IsTailMaskShape(const std::vector<int64_t> &in,
                            const std::vector<int64_t> &mk) {
  if (mk.size() > in.size()) {
    return false;
  }
  size_t k = mk.size();
  for (size_t i = 0; i < k; ++i) {
    int64_t in_dim = in[in.size() - k + i];
    int64_t mk_dim = mk[i];
    if (!(mk_dim == in_dim || mk_dim == 1)) {
      return false;
    }
  }
  return true;
}

static MaskMode DecideMaskMode(const std::vector<int64_t> &in,
                               const std::vector<int64_t> &mk) {
  bool lead = IsLeadMaskShape(in, mk);
  bool tail = IsTailMaskShape(in, mk);
  CHECK(lead || tail)
      << "Mask must align/broadcast to either leading or trailing axes.";
  // By default mask along tailing dims
  return tail ? MaskMode::kTail : MaskMode::kLead;
}
}  // namespace

template <typename T>
__global__ void MaskLeadsForwardKernel(const T *input, const T *mask, T *output,
                                       T value, int64_t rows, int64_t inner) {
  const int64_t total = rows * inner;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    output[i] = (mask[i / inner] == T(1)) ? value : input[i];
  }
}

std::shared_ptr<Tensor> MaskForward(const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &mask,
                                    float value) {
  auto input_shape = input->Dims();
  auto mask_shape = mask->Dims();
  auto dtype = input->Dtype();
  auto mask_casted =
      mask->Dtype() == dtype ? mask : std::make_shared<Tensor>(mask->To(dtype));
  // TODO(zbl): support bool mask
  CHECK_EQ(static_cast<int>(dtype), static_cast<int>(mask_casted->Dtype()))
      << "For now, input/mask dtypes must match.";

  MaskMode mode = DecideMaskMode(input_shape, mask_shape);

  auto output =
      std::make_shared<Tensor>(input_shape, dtype, input->GetDevice());
  if (input->NumElements() == 0) {
    return output;
  }
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kThreads = 256;

  if (mode == MaskMode::kLead) {
    const int64_t rows = mask->NumElements();
    const int64_t inner = input->NumElements() / rows;
    const int num_blocks = static_cast<int>(std::min<int64_t>(
        (input->NumElements() + kThreads - 1) / kThreads, 65535));

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          MaskLeadsForwardKernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(mask_casted->DataPtr()),
              static_cast<T *>(output->DataPtr()), common::cuda::Cast<T>(value),
              rows, inner);
        },
        "CUDA MaskForward(rows)");
  } else {  // kTail
    const int64_t mask_size = mask->NumElements();
    const int64_t batch_size = input->NumElements() / mask_size;
    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(input->DataPtr()) |
        reinterpret_cast<uintptr_t>(mask_casted->DataPtr()) |
        reinterpret_cast<uintptr_t>(output->DataPtr());

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          constexpr int kElemsPerVec =
              static_cast<int>(sizeof(uint4) / sizeof(T));
          const bool use_vec =
              (ptr_bits % 16 == 0) && (mask_size % kElemsPerVec == 0);
          const unsigned grid_y =
              static_cast<unsigned>(std::min<int64_t>(batch_size, 65535));
          if (use_vec) {
            const int64_t vec_cols = mask_size / kElemsPerVec;
            const dim3 grid(
                static_cast<unsigned>((vec_cols + kThreads - 1) / kThreads),
                grid_y);
            MaskTailVecKernel<T, false><<<grid, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(mask_casted->DataPtr()),
                static_cast<T *>(output->DataPtr()),
                common::cuda::Cast<T>(value), batch_size, vec_cols);
          } else {
            const dim3 grid(
                static_cast<unsigned>((mask_size + kThreads - 1) / kThreads),
                grid_y);
            MaskTailScalarKernel<T, false><<<grid, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(mask_casted->DataPtr()),
                static_cast<T *>(output->DataPtr()),
                common::cuda::Cast<T>(value), batch_size, mask_size);
          }
        },
        "CUDA MaskForward(tail)");
  }

  return output;
}

template <typename T>
__global__ void MaskLeadsBackwardKernel(const T *grad_output, const T *mask,
                                        T *grad_input, int64_t rows,
                                        int64_t inner) {
  const int64_t total = rows * inner;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    grad_input[i] = (mask[i / inner] == T(1)) ? T(0) : grad_output[i];
  }
}

std::shared_ptr<Tensor> MaskBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &mask) {
  auto output_shape = grad_output->Dims();
  auto mask_shape = mask->Dims();
  auto dtype = grad_output->Dtype();
  auto mask_casted =
      mask->Dtype() == dtype ? mask : std::make_shared<Tensor>(mask->To(dtype));

  MaskMode mode = DecideMaskMode(output_shape, mask_shape);

  auto grad_input =
      std::make_shared<Tensor>(output_shape, dtype, grad_output->GetDevice());
  if (grad_output->NumElements() == 0) {
    return grad_input;
  }
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kThreads = 256;

  if (mode == MaskMode::kLead) {
    const int64_t rows = mask->NumElements();
    const int64_t inner = grad_output->NumElements() / rows;
    const int num_blocks = static_cast<int>(std::min<int64_t>(
        (grad_output->NumElements() + kThreads - 1) / kThreads, 65535));

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          MaskLeadsBackwardKernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(mask_casted->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), rows, inner);
        },
        "CUDA MaskBackward(rows)");
  } else {  // kTail
    const int64_t mask_size = mask->NumElements();
    const int64_t batch_size = grad_output->NumElements() / mask_size;
    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(grad_output->DataPtr()) |
        reinterpret_cast<uintptr_t>(mask_casted->DataPtr()) |
        reinterpret_cast<uintptr_t>(grad_input->DataPtr());

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        dtype,
        [=]<typename T>() {
          constexpr int kElemsPerVec =
              static_cast<int>(sizeof(uint4) / sizeof(T));
          const bool use_vec =
              (ptr_bits % 16 == 0) && (mask_size % kElemsPerVec == 0);
          const unsigned grid_y =
              static_cast<unsigned>(std::min<int64_t>(batch_size, 65535));
          if (use_vec) {
            const int64_t vec_cols = mask_size / kElemsPerVec;
            const dim3 grid(
                static_cast<unsigned>((vec_cols + kThreads - 1) / kThreads),
                grid_y);
            MaskTailVecKernel<T, true><<<grid, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const T *>(mask_casted->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), T(0), batch_size,
                vec_cols);
          } else {
            const dim3 grid(
                static_cast<unsigned>((mask_size + kThreads - 1) / kThreads),
                grid_y);
            MaskTailScalarKernel<T, true><<<grid, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const T *>(mask_casted->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), T(0), batch_size,
                mask_size);
          }
        },
        "CUDA MaskBackward(tail)");
  }

  return grad_input;
}

template <typename T>
__global__ void RepeatInterleaveForwardKernel(const T *input, T *output,
                                              int64_t outer, int64_t dim_size,
                                              int64_t inner, int64_t repeat,
                                              StridedLayout source) {
  const int64_t total = outer * dim_size * repeat * inner;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t i = idx / inner;
    const int64_t j = idx % inner;
    output[idx] = input[source.Offset((i / repeat) * inner + j)];
  }
}

// Convert element offsets to uint4 offsets only if no vector crosses a
// discontinuity. The base pointer and logical row size are checked separately.
static bool VectorizeRepeatLayout(StridedLayout &source, int64_t pack) {
  if (source.rank == 0) {
    return true;
  }
  const int last = source.rank - 1;
  if (source.strides[last] != 1 || source.sizes[last] % pack != 0) {
    return false;
  }
  for (int i = 0; i < last; ++i) {
    if (source.strides[i] % pack != 0) {
      return false;
    }
    source.strides[i] /= pack;
  }
  source.sizes[last] /= pack;
  return true;
}

std::shared_ptr<Tensor> RepeatInterleaveForward(
    const std::shared_ptr<Tensor> &input, int64_t repeat, int64_t dim) {
  CHECK_GT(repeat, 0);
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input->Dims().size());

  const auto &input_dims = input->Dims();
  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t{1},
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  std::vector<int64_t> output_dims = input_dims;
  const auto expanded = layout::CheckedMul(dim_size, repeat);
  CHECK(expanded.has_value());
  output_dims[dim] = *expanded;
  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

  const int64_t total_elements = output->NumElements();
  if (total_elements == 0) {
    return output;
  }
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kThreads = 256;
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(input->DataPtr()) |
                             reinterpret_cast<uintptr_t>(output->DataPtr());

  const auto source = DescribeLayout(input);
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const int64_t inner_bytes = inner * static_cast<int64_t>(sizeof(T));
        auto vectors = source;
        if ((ptr_bits % 16 == 0) && (inner_bytes >= 16) &&
            (inner_bytes % 16 == 0) &&
            VectorizeRepeatLayout(vectors, sizeof(uint4) / sizeof(T))) {
          const int64_t total_out_rows = outer * dim_size * repeat;
          const int64_t inner_vec = inner_bytes / 16;
          const int tpr = ChooseThreadsPerRow(inner_vec, 8);
          const int rows_per_block = kThreads / tpr;
          const int num_blocks = static_cast<int>(std::min<int64_t>(
              (total_out_rows + rows_per_block - 1) / rows_per_block, 65535));
          RepeatInterleaveInnerVecKernel<T>
              <<<num_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(output->DataPtr()), outer, dim_size, repeat,
                  inner_vec, tpr, vectors);
        } else {
          const int num_blocks = static_cast<int>(std::min<int64_t>(
              (total_elements + kThreads - 1) / kThreads, 65535));
          RepeatInterleaveForwardKernel<T>
              <<<num_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(output->DataPtr()), outer, dim_size, inner,
                  repeat, source);
        }
      },
      "CUDA RepeatInterleaveForward");
  CUDA_CHECK(cudaGetLastError());

  return output;
}

template <typename T>
__global__ void RepeatInterleaveBackwardKernel(const T *grad_output,
                                               T *grad_input, int64_t outer,
                                               int64_t dim_size, int64_t inner,
                                               int64_t repeat,
                                               StridedLayout source) {
  const int64_t total = outer * dim_size * inner;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t i = idx / inner;
    const int64_t j = idx % inner;
    const int64_t o = i / dim_size;
    const int64_t di = i % dim_size;

    T sum = T(0);
    for (int64_t r = 0; r < repeat; ++r) {
      const int64_t out_idx =
          ((o * dim_size * repeat + di * repeat + r) * inner) + j;
      sum += grad_output[source.Offset(out_idx)];
    }
    grad_input[idx] = sum;
  }
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t dim) {
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());

  const auto &shape = grad_output->Dims();
  CHECK_EQ(shape.size(), input_dims.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    if (static_cast<int64_t>(i) != dim) {
      CHECK_EQ(shape[i], input_dims[i]);
    }
  }
  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const int64_t total_elements = grad_input->NumElements();
  if (total_elements == 0) {
    CHECK_EQ(grad_output->NumElements(), 0U);
    return grad_input;
  }
  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t{1},
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  const int64_t repeat = grad_output->Dims()[dim] / dim_size;
  CHECK_GT(repeat, 0);
  CHECK_EQ(grad_output->Dims()[dim], dim_size * repeat);

  const auto source = DescribeLayout(grad_output);
  constexpr int kThreads = 256;
  const int num_blocks = static_cast<int>(
      std::min<int64_t>((total_elements + kThreads - 1) / kThreads, 65535));
  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        RepeatInterleaveBackwardKernel<T>
            <<<num_blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), outer, dim_size, inner,
                repeat, source);
      },
      "CUDA RepeatInterleaveBackward");
  CUDA_CHECK(cudaGetLastError());

  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_TRANSFORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_TRANSFORM_KERNEL(TrilForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TrilBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(TriuForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TriuBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(TransposeForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TransposeBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(StridedCopy)
REGISTER_CUDA_TRANSFORM_KERNEL(BatchedTRoPEForward)
REGISTER_CUDA_TRANSFORM_KERNEL(BatchedTRoPEBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(MaskForward)
REGISTER_CUDA_TRANSFORM_KERNEL(MaskBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(RepeatInterleaveForward)
REGISTER_CUDA_TRANSFORM_KERNEL(RepeatInterleaveBackward)

#undef REGISTER_CUDA_TRANSFORM_KERNEL
