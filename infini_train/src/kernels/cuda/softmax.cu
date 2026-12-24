#include <cmath>
#include <cstddef>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <mma.h>

namespace infini_train::kernels::cuda {

// One warp per short row. Keep the two 32-element partial sums separate
// until lane zero, as in the block reduction. Reuse rounded exp values.
__device__ float RowSum64(float lo, float hi) {
#pragma unroll
  for (int offset = 1; offset < 32; offset *= 2) {
    lo += __shfl_down_sync(0xffffffff, lo, offset);
    hi += __shfl_down_sync(0xffffffff, hi, offset);
  }
  return __shfl_sync(0xffffffff, lo + hi, 0);
}

namespace {
using BF = nv_bfloat16;
// Match the individual scale, mask and rounded exponential boundaries.
// The mask is broadcast over batch and heads, not inferred from row indices.
__global__ void AttentionProbRows(BF *out, const BF *in, const float *mask,
                                  int64_t rows) {
  const int64_t row = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
  if (row >= rows) return;
  const int64_t i = row * 64 + threadIdx.x % 32;
  const int k = i % 4096;
  const float a =
      BF(mask[k]) == BF(1) ? -INFINITY : float(BF(float(in[i]) * .125f));
  const float b = BF(mask[k + 32]) == BF(1)
                      ? -INFINITY
                      : float(BF(float(in[i + 32]) * .125f));
  float m = fmaxf(a, b);
#pragma unroll
  for (int d = 1; d < 32; d *= 2)
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
  const float x = expf(a - m), y = expf(b - m);
  const float sum = RowSum64(x, y);
  out[i] = BF(float(BF(x)) / sum);
  out[i + 32] = BF(float(BF(y)) / sum);
}
__global__ void AttentionGradRows(BF *dx, const float *dy, const BF *prob,
                                  const float *mask, int64_t rows) {
  const int64_t row = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
  if (row >= rows) return;
  const int64_t i = row * 64 + threadIdx.x % 32;
  const int k = i % 4096;
  const float a = dy[i], b = dy[i + 32], u = float(prob[i]),
              v = float(prob[i + 32]);
  const float dot = RowSum64(a * u, b * v);
  dx[i] = BF(mask[k] == 1.f ? 0.f : (u * (a - dot)) * .125f);
  dx[i + 32] = BF(mask[k + 32] == 1.f ? 0.f : (v * (b - dot)) * .125f);
}
using Ptr = std::shared_ptr<Tensor>;
Ptr LaunchAttention64(const Ptr &x, const Ptr &mask, const Ptr &grad) {
  auto device = x->GetDevice();
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const int64_t rows = x->NumElements() / 64;
  auto out = std::make_shared<Tensor>(x->Dims(), x->Dtype(), device);
  auto *dst = static_cast<BF *>(out->DataPtr());
  const auto *src = static_cast<const BF *>(x->DataPtr());
  const auto *m = static_cast<const float *>(mask->DataPtr());
  if (grad) {
    CHECK(grad->Dtype() == DataType::kFLOAT32);
    AttentionGradRows<<<(rows + 7) / 8, 256, 0, stream>>>(
        dst, static_cast<const float *>(grad->DataPtr()), src, m, rows);
  } else {
    AttentionProbRows<<<(rows + 7) / 8, 256, 0, stream>>>(dst, src, m, rows);
  }
  return out;
}
}  // namespace
Ptr AttentionProb64(const Ptr &scores, const Ptr &mask) {
  return LaunchAttention64(scores, mask, nullptr);
}
Ptr AttentionGrad64(const Ptr &grad, const Ptr &prob, const Ptr &mask) {
  return LaunchAttention64(prob, mask, grad);
}

namespace {
namespace wm = nvcuda::wmma;
// One CTA per query head. Swapping the operands and storing the accumulator
// column-major uses the same multiplication order as the two cuBLAS calls.
template <int Warps>
__global__ void FusedGqa(const BF *__restrict__ packed,
                         const float *__restrict__ mask, BF *__restrict__ prob,
                         BF *__restrict__ out) {
#if __CUDA_ARCH__ >= 800
  __shared__ __align__(32) float acc[64][72];
  __shared__ __align__(32) BF local[64][80];
  const int bh = blockIdx.x, b = bh / 32, h = bh % 32;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const BF *base = packed + b * 64 * 3072;
  const BF *q = base + h * 64;
  const BF *k = base + 2048 + (h / 4) * 64;
  const BF *v = k + 512;
  BF *p = prob + bh * 4096;
  BF *y = out + b * 64 * 2048 + h * 64;
#pragma unroll
  for (int tile = w; tile < 16; tile += Warps) {
    const int r = (tile / 4) * 16, c = (tile % 4) * 16;
    wm::fragment<wm::accumulator, 16, 16, 16, float> sum;
    wm::fill_fragment(sum, 0.f);
#pragma unroll
    for (int z = 0; z < 64; z += 16) {
      wm::fragment<wm::matrix_a, 16, 16, 16, BF, wm::row_major> a;
      wm::fragment<wm::matrix_b, 16, 16, 16, BF, wm::col_major> bq;
      wm::load_matrix_sync(a, k + c * 3072 + z, 3072);
      wm::load_matrix_sync(bq, q + r * 3072 + z, 3072);
      wm::mma_sync(sum, a, bq, sum);
    }
    wm::store_matrix_sync(&acc[r][c], sum, 72, wm::mem_col_major);
  }
  __syncthreads();
#pragma unroll 2
  for (int r = w; r < 64; r += Warps) {
    const int i = r * 64 + lane;
    const BF lo = BF(acc[r][lane]), hi = BF(acc[r][lane + 32]);
    const float a =
        BF(mask[i]) == BF(1) ? -INFINITY : float(BF(float(lo) * .125f));
    const float b =
        BF(mask[i + 32]) == BF(1) ? -INFINITY : float(BF(float(hi) * .125f));
    float m = fmaxf(a, b);
#pragma unroll
    for (int d = 1; d < 32; d *= 2)
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    const float x = expf(a - m), yy = expf(b - m);
    const float sum = RowSum64(x, yy);
    const BF p0 = BF(float(BF(x)) / sum), p1 = BF(float(BF(yy)) / sum);
    local[r][lane] = p0;
    local[r][lane + 32] = p1;
    p[i] = p0;
    p[i + 32] = p1;
  }
  __syncthreads();
#pragma unroll
  for (int tile = w; tile < 16; tile += Warps) {
    const int r = (tile / 4) * 16, c = (tile % 4) * 16;
    wm::fragment<wm::accumulator, 16, 16, 16, float> sum;
    wm::fill_fragment(sum, 0.f);
#pragma unroll
    for (int z = 0; z < 64; z += 16) {
      wm::fragment<wm::matrix_a, 16, 16, 16, BF, wm::col_major> a;
      wm::fragment<wm::matrix_b, 16, 16, 16, BF, wm::col_major> bp;
      wm::load_matrix_sync(a, v + z * 3072 + c, 3072);
      wm::load_matrix_sync(bp, &local[r][z], 80);
      wm::mma_sync(sum, a, bp, sum);
    }
    wm::store_matrix_sync(&acc[r][c], sum, 72, wm::mem_col_major);
  }
  __syncthreads();
#pragma unroll
  for (int r = w; r < 64; r += Warps) {
    *reinterpret_cast<__nv_bfloat162 *>(y + r * 2048 + lane * 2) =
        __floats2bfloat162_rn(acc[r][lane * 2], acc[r][lane * 2 + 1]);
  }

#endif
}

}  // namespace
bool SupportsFusedGqa(const Tensor *q) {
  if (reinterpret_cast<uintptr_t>(q->DataPtr()) % 32) return false;
  cudaFuncAttributes attrs{};
  int major = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                    q->GetDevice().index()));
  if (major != 12) return false;
  CUDA_CHECK(cudaFuncGetAttributes(&attrs, FusedGqa<16>));
  return attrs.binaryVersion == 120;
}
std::vector<Ptr> FusedGqaForward(const Ptr &q, const Ptr &mask) {
  auto device = q->GetDevice();
  auto stream = static_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  auto prob = std::make_shared<Tensor>(q->Dims(), DataType::kBFLOAT16, device);
  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{q->Dims()[0], 64, 2048},
                               DataType::kBFLOAT16, device);
  FusedGqa<16><<<q->Dims()[0] * 32, 512, 0, stream>>>(
      static_cast<const BF *>(q->DataPtr()),
      static_cast<const float *>(mask->DataPtr()),
      static_cast<BF *>(prob->DataPtr()), static_cast<BF *>(output->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
  return {output, prob};
}
template <typename T>
__global__ void SoftmaxRow64(T *out, const T *in, int64_t rows) {
  const int64_t row = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
  if (row >= rows) return;
  const int64_t i = row * 64 + threadIdx.x % 32;
  const float a = common::cuda::Cast<float>(in[i]);
  const float b = common::cuda::Cast<float>(in[i + 32]);
  float m = fmaxf(a, b);
#pragma unroll
  for (int offset = 1; offset < 32; offset *= 2)
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, offset));
  const float x = expf(a - m), y = expf(b - m);
  const float sum = RowSum64(x, y);
  out[i] = common::cuda::Cast<T>(
      common::cuda::Cast<float>(common::cuda::Cast<T>(x)) / sum);
  out[i + 32] = common::cuda::Cast<T>(
      common::cuda::Cast<float>(common::cuda::Cast<T>(y)) / sum);
}

template <typename T>
__global__ void SoftmaxGradRow64(T *dx, const T *dy, const T *y, int64_t rows) {
  const int64_t row = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
  if (row >= rows) return;
  const int64_t i = row * 64 + threadIdx.x % 32;
  const T a = dy[i], b = dy[i + 32], u = y[i], v = y[i + 32];
  const T dot = common::cuda::Cast<T>(RowSum64(
      common::cuda::Cast<float>(a * u), common::cuda::Cast<float>(b * v)));
  dx[i] = u * (a - dot);
  dx[i + 32] = v * (b - dot);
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
void LaunchForward(const std::shared_ptr<Tensor> &output,
                   const std::shared_ptr<Tensor> &input, int64_t dim) {
  const auto &input_dims = input->Dims();
  int64_t outer_size = 1;
  int64_t axis_size = input_dims[dim];
  int64_t inner_size = 1;

  for (int i = 0; i < dim; ++i) {
    outer_size *= input_dims[i];
  };
  for (int i = dim + 1; i < input_dims.size(); ++i) {
    inner_size *= input_dims[i];
  };
  if (axis_size == 0) {
    LOG_LOC(INFO, "CUDA softmax forward: 'input_dims[dim] == 0'");
    return;
  }
  if (outer_size == 0) {
    return;
  }

  T *output_ptr = static_cast<T *>(output->DataPtr());
  const T *input_ptr = static_cast<const T *>(input->DataPtr());

  if (BLOCK_SIZE > 1024) {
    LOG_LOC(FATAL,
            "CUDA softmax forward: 'BLOCK_SIZE used is larger than the max "
            "number of thread per block'");
  }
  dim3 block_dims(BLOCK_SIZE);
  dim3 grid_dims(outer_size, inner_size);

  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  if (axis_size == 64 && inner_size == 1) {
    SoftmaxRow64<<<(outer_size + 7) / 8, 256, 0, cuda_stream>>>(
        output_ptr, input_ptr, outer_size);
    return;
  }
  SoftmaxForwardKernel<BLOCK_SIZE, T>
      <<<grid_dims, block_dims, 0, cuda_stream>>>(
          output_ptr, input_ptr, outer_size, axis_size, inner_size);
}

std::shared_ptr<Tensor> SoftmaxForward(const std::shared_ptr<Tensor> &input,
                                       int64_t dim) {
  auto dtype = input->Dtype();
  const auto &input_dims = input->Dims();
  dim = dim < 0 ? dim + input_dims.size() : dim;
  CHECK(dim >= 0 && dim < input_dims.size());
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

template <size_t BLOCK_SIZE, typename T>
__global__ void SoftmaxBackwardKernel(T *grad_input, const T *grad_output,
                                      const T *output, int64_t outer_size,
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
    thread_sum += common::cuda::Cast<float>(grad_output[idx] * output[idx]);
  }
  float block_sum = BlockReduce(temp_storage_sum).Sum(thread_sum);

  if (tid == 0) {
    row_sum = block_sum;
  }
  __syncthreads();

  // update the input gradient
  for (int64_t axis = tid; axis < axis_size; axis += BLOCK_SIZE) {
    const int64_t idx = (group * axis_size + axis) * inner_size + inner_idx;
    grad_input[idx] =
        output[idx] * (grad_output[idx] - common::cuda::Cast<T>(row_sum));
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

  for (int i = 0; i < dim; ++i) {
    outer_size *= output_dims[i];
  };
  for (int i = dim + 1; i < output_dims.size(); ++i) {
    inner_size *= output_dims[i];
  };
  if (axis_size == 0) {
    LOG_LOC(INFO, "CUDA softmax backward: 'output_dims[dim] == 0'");
    return;
  }
  if (outer_size == 0) {
    return;
  }

  T *grad_input_ptr = static_cast<T *>(grad_input->DataPtr());
  const T *grad_output_ptr = static_cast<const T *>(grad_output->DataPtr());
  const T *output_ptr = static_cast<const T *>(output->DataPtr());

  if (BLOCK_SIZE > 1024) {
    LOG_LOC(FATAL,
            "CUDA softmax backward: 'BLOCK_SIZE used is larger than the max "
            "number of thread per block'");
  }
  dim3 block(BLOCK_SIZE);
  dim3 grid(outer_size, inner_size);

  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  if (axis_size == 64 && inner_size == 1) {
    SoftmaxGradRow64<<<(outer_size + 7) / 8, 256, 0, cuda_stream>>>(
        grad_input_ptr, grad_output_ptr, output_ptr, outer_size);
    return;
  }
  SoftmaxBackwardKernel<BLOCK_SIZE, T><<<grid, block, 0, cuda_stream>>>(
      grad_input_ptr, grad_output_ptr, output_ptr, outer_size, axis_size,
      inner_size);
}

std::shared_ptr<Tensor> SoftmaxBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &output, int64_t dim) {
  auto grad_output_dtype = grad_output->Dtype();
  auto output_dtype = output->Dtype();
  DataType promoted_type = PromoteDataTypes(grad_output_dtype, output_dtype);

  auto grad_output_promoted =
      grad_output_dtype == promoted_type
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(promoted_type));
  auto output_promoted =
      output_dtype == promoted_type
          ? output
          : std::make_shared<Tensor>(output->To(promoted_type));

  const auto &output_dims = output->Dims();
  dim = dim < 0 ? dim + output->Dims().size() : dim;
  CHECK(dim >= 0 && dim < output->Dims().size());

  auto grad_input =
      std::make_shared<Tensor>(output_dims, promoted_type, output->GetDevice());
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
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SOFTMAX_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SOFTMAX_KERNEL(SupportsFusedGqa)
REGISTER_CUDA_SOFTMAX_KERNEL(FusedGqaForward)
REGISTER_CUDA_SOFTMAX_KERNEL(AttentionProb64)
REGISTER_CUDA_SOFTMAX_KERNEL(AttentionGrad64)
REGISTER_CUDA_SOFTMAX_KERNEL(SoftmaxForward)
REGISTER_CUDA_SOFTMAX_KERNEL(SoftmaxBackward)

#undef REGISTER_CUDA_SOFTMAX_KERNEL
