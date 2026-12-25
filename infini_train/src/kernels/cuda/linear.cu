#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

__global__ void BiasCopyVec4Kernel(uint4 *__restrict__ output,
                                   const uint4 *__restrict__ bias, int64_t bs,
                                   int64_t vec_cols) {
  const int64_t col =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= vec_cols) {
    return;
  }
  const uint4 val = bias[col];
  for (int64_t row = blockIdx.y; row < bs; row += gridDim.y) {
    output[row * vec_cols + col] = val;
  }
}

template <typename T>
__global__ void BiasCopy2DKernel(T *__restrict__ output,
                                 const T *__restrict__ bias, int64_t bs,
                                 int64_t out_features) {
  const int64_t col =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= out_features) {
    return;
  }
  const T val = bias[col];
  for (int64_t row = blockIdx.y; row < bs; row += gridDim.y) {
    output[row * out_features + col] = val;
  }
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor> &bias) {
  /*
      !transpose: output = input * weight + bias
      output[*, out_features] = input[*, in_features] * weight[in_features,
     out_features] + bias[out_features]

      transpose:  output = input * weight^T + bias
      output[*, out_features] = input[*, in_features] * weight[out_features,
     in_features]^T + bias[out_features]
  */

  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});
  const int64_t in_features = *input_dims.rbegin();

  const auto &weight_dims = weight->Dims();
  CHECK_EQ(weight_dims.size(), 2);
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);

  // As for cublas:
  // C = alpha * op(B) * op(A) + beta * C
  // Dimensions:
  //   input:  (bs, in_features)
  //   weight: (in_features, out_features) or (out_features, in_features) if
  //   transposed output: (bs, out_features)
  const int64_t out_features = weight_dims[transpose ? 0 : 1];

  auto dtype = input->Dtype();
  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  auto device = input->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const float beta = bias ? 1.0f : 0.0f;
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], out_features);
    if (bs > 0 && out_features > 0) {
      constexpr int kThreads = 256;
      const int grid_y = static_cast<int>(std::min<int64_t>(bs, 65535));
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            auto *out_ptr = static_cast<T *>(output->DataPtr());
            const auto *bias_ptr = static_cast<const T *>(bias->DataPtr());
            const bool aligned_vec4 =
                ((static_cast<size_t>(out_features) * sizeof(T)) %
                     sizeof(uint4) ==
                 0) &&
                ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) &&
                ((reinterpret_cast<uintptr_t>(bias_ptr) & 15) == 0);
            if (aligned_vec4) {
              const int64_t vec_cols =
                  (out_features * static_cast<int64_t>(sizeof(T))) /
                  static_cast<int64_t>(sizeof(uint4));
              const int grid_x =
                  static_cast<int>((vec_cols + kThreads - 1) / kThreads);
              BiasCopyVec4Kernel<<<dim3(grid_x, grid_y), kThreads, 0,
                                   cuda_stream>>>(
                  reinterpret_cast<uint4 *>(out_ptr),
                  reinterpret_cast<const uint4 *>(bias_ptr), bs, vec_cols);
            } else {
              const int grid_x =
                  static_cast<int>((out_features + kThreads - 1) / kThreads);
              BiasCopy2DKernel<T>
                  <<<dim3(grid_x, grid_y), kThreads, 0, cuda_stream>>>(
                      out_ptr, bias_ptr, bs, out_features);
            }
          },
          "CUDA LinearForward");
    }
  }
  // In the no-bias path, beta=0 makes cuBLAS fully overwrite output; no Fill is
  // needed.

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through to
  // Gemm.
  if (bs == 1 && dtype == DataType::kFLOAT32) {
    SgemvCuda(
        device,
        SgemvParams{
            .trans = transpose ? GemmTranspose::kTranspose
                               : GemmTranspose::kNoTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight->DataPtr()),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .x = static_cast<const float *>(input->DataPtr()),
            .y = static_cast<float *>(output->DataPtr()),
            .alpha = 1.0f,
            .beta = beta,
        });
  } else {
    // cuBLAS is colmun-major
    // - if a is transposed:
    // weight is [out_features, in_features] here
    // output = input * weight.T --> output.T = weight * input.T
    // C = output.T[out_features, bs]
    // A = weight.T[in_features, out_features]
    // B = input.T[in_features, bs]
    //
    // - if a is not transposed:
    // output = input * weight --> output.T =  weight.T * input.T
    // C = output.T[out_features, bs]
    // A = weight.T[out_features, in_features]
    // B = input.T[in_features, bs]
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = transpose ? GemmTranspose::kTranspose
                                 : GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(out_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(in_features),
            .A = weight->DataPtr(),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .B = input->DataPtr(),
            .ldb = static_cast<int>(in_features),
            .C = output->DataPtr(),
            .ldc = static_cast<int>(out_features),
            .alpha = 1.0f,
            .beta = beta,
            .batch_count = 1,
            .input_dtype = dtype,
            .output_dtype = dtype,
        });
  }

  return output;
}

// Coalesced 2D-tiled row reduction: 32 consecutive columns per warp across
// threadIdx.x and 16 rows across threadIdx.y. Deterministic (zero atomics) and
// supports an optional split-row grid dimension (blockIdx.y) to saturate SMs
// when num_cols is small relative to num_rows.
template <typename TIn, typename TOut>
__global__ void ReduceRowsPartialKernel(const TIn *__restrict__ input,
                                        TOut *__restrict__ output,
                                        int64_t num_rows, int64_t num_cols) {
  constexpr int kTileX = 32;
  constexpr int kTileY = 16;
  __shared__ float smem[kTileY][kTileX + 1];

  const int64_t col = static_cast<int64_t>(blockIdx.x) * kTileX + threadIdx.x;
  const int64_t split_id = blockIdx.y;
  const int64_t num_splits = gridDim.y;
  const int64_t row_start = (num_rows * split_id) / num_splits;
  const int64_t row_end = (num_rows * (split_id + 1)) / num_splits;

  float sum = 0.0f;
  if (col < num_cols) {
    for (int64_t row = row_start + threadIdx.y; row < row_end; row += kTileY) {
      sum += common::cuda::Cast<float>(input[row * num_cols + col]);
    }
  }
  smem[threadIdx.y][threadIdx.x] = sum;
  __syncthreads();

  if (threadIdx.y < 8) {
    smem[threadIdx.y][threadIdx.x] += smem[threadIdx.y + 8][threadIdx.x];
  }
  __syncthreads();
  if (threadIdx.y < 4) {
    smem[threadIdx.y][threadIdx.x] += smem[threadIdx.y + 4][threadIdx.x];
  }
  __syncthreads();
  if (threadIdx.y < 2) {
    smem[threadIdx.y][threadIdx.x] += smem[threadIdx.y + 2][threadIdx.x];
  }
  __syncthreads();

  if (threadIdx.y == 0 && col < num_cols) {
    output[split_id * num_cols + col] =
        common::cuda::Cast<TOut>(smem[0][threadIdx.x] + smem[1][threadIdx.x]);
  }
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});

  auto compute_dtype = weight->Dtype();
  auto grad_output_dtype = grad_output->Dtype();

  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  // No Fill(0) needed: cuBLAS beta=0.0f fully overwrites output.
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through to
  // Gemm.
  if (bs == 1 && compute_dtype == DataType::kFLOAT32) {
    SgemvCuda(
        grad_output->GetDevice(),
        SgemvParams{
            .trans = transpose ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight->DataPtr()),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .x = static_cast<const float *>(grad_output_promoted->DataPtr()),
            .y = static_cast<float *>(grad_input->DataPtr()),
            .alpha = 1.0f,
            .beta = 0.0f,
        });
  } else {
    // - if transpose:
    // weight is [out_features, in_features] here
    // d_input = d_output * weight --> d_input.T = weight.T * d_output.T
    // C = d_input.T[in_features, bs]
    // A = weight.T[in_features, out_features]
    // B = d_output.T[out_features, bs]
    //
    // - if not transpose:
    // weight is [in_features, out_features] here
    // d_input = d_output * weight.T --> d_input.T = weight * d_output.T
    // C = d_input.T[in_features, bs]
    // A = weight.T[out_features, in_features]
    // B = d_output.T[out_features, bs]
    Dispatcher::Instance().Call<void>(
        {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
        GemmParams{
            .trans_a = transpose ? GemmTranspose::kNoTranspose
                                 : GemmTranspose::kTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(in_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(out_features),
            .A = weight->DataPtr(),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .B = grad_output_promoted->DataPtr(),
            .ldb = static_cast<int>(out_features),
            .C = grad_input->DataPtr(),
            .ldc = static_cast<int>(in_features),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = 1,
            .input_dtype = compute_dtype,
            .output_dtype = output_dtype,
        });
  }

  return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(grad_output_dims.size(), 2);
  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 1, grad_output_dims.rend(), 1,
                      std::multiplies<int64_t>{});

  auto compute_dtype = input->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  const std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  // No Fill(0) needed: cuBLAS beta=0.0f fully overwrites output.
  auto grad_weight = std::make_shared<Tensor>(weight_dims, output_dtype,
                                              grad_output->GetDevice());

  // - if transpose:
  // d_weight = d_output.T * input --> d_weight.T = input.T * d_output
  // C = d_weight.T[in_features, out_features]
  // A = input.T[in_features, bs]
  // B = d_output.T[out_features, bs]
  //
  // - if not transpose:
  // d_weight = input.T * d_output --> d_weight.T = d_output.T * input
  // C = d_weight.T[out_features, in_features]
  // A = d_output.T[out_features, bs]
  // B = input.T[in_features, bs]
  const void *a =
      transpose ? input->DataPtr() : grad_output_promoted->DataPtr();
  const void *b =
      transpose ? grad_output_promoted->DataPtr() : input->DataPtr();
  const int lda = static_cast<int>(transpose ? in_features : out_features);
  const int ldb = static_cast<int>(transpose ? out_features : in_features);

  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = GemmTranspose::kNoTranspose,
          .trans_b = GemmTranspose::kTranspose,
          .m = static_cast<int>(transpose ? in_features : out_features),
          .n = static_cast<int>(transpose ? out_features : in_features),
          .k = static_cast<int>(bs),
          .A = a,
          .lda = lda,
          .B = b,
          .ldb = ldb,
          .C = grad_weight->DataPtr(),
          .ldc = static_cast<int>(transpose ? in_features : out_features),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = 1,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });

  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
  const auto &dims = grad_output->Dims();
  CHECK_GE(dims.size(), 2);
  CHECK_EQ(dims.back(), out_features);
  const int64_t bs = std::accumulate(dims.rbegin() + 1, dims.rend(), int64_t{1},
                                     std::multiplies<int64_t>{});

  auto compute_dtype = grad_output->Dtype();
  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_features}, output_dtype,
                               grad_output->GetDevice());

  auto device = grad_output->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (out_features == 0) {
    return grad_bias;
  }
  if (bs == 0) {
    grad_bias->Fill(0.0f);
    return grad_bias;
  }

  // d_bias = \sum_{i=0}^{bs-1} d_output[i]
  constexpr int kTileX = 32;
  constexpr int kTileY = 16;
  const int64_t col_blocks = (out_features + kTileX - 1) / kTileX;
  int64_t split_k = 1;
  if (col_blocks < 256 && bs >= 512) {
    const int64_t target_splits = (256 + col_blocks - 1) / col_blocks;
    const int64_t max_row_splits = bs / 256;
    split_k =
        std::min<int64_t>(int64_t{16}, std::min(target_splits, max_row_splits));
    if (split_k < 1) {
      split_k = 1;
    }
  }
  const dim3 block_dim(kTileX, kTileY);
  const dim3 grid_stage1(static_cast<unsigned int>(col_blocks),
                         static_cast<unsigned int>(split_k));
  const dim3 grid_stage2(static_cast<unsigned int>(col_blocks), 1);

  std::shared_ptr<Tensor> partials;
  if (split_k > 1) {
    partials =
        std::make_shared<Tensor>(std::vector<int64_t>{split_k, out_features},
                                 DataType::kFLOAT32, device);
  }

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
      compute_dtype,
      [=]<typename TIn>() {
        const auto *in_ptr = static_cast<const TIn *>(grad_output->DataPtr());
        auto *out_ptr = static_cast<float *>(grad_bias->DataPtr());
        if (split_k == 1) {
          ReduceRowsPartialKernel<TIn, float>
              <<<grid_stage1, block_dim, 0, cuda_stream>>>(in_ptr, out_ptr, bs,
                                                           out_features);
        } else {
          auto *part_ptr = static_cast<float *>(partials->DataPtr());
          ReduceRowsPartialKernel<TIn, float>
              <<<grid_stage1, block_dim, 0, cuda_stream>>>(in_ptr, part_ptr, bs,
                                                           out_features);
          ReduceRowsPartialKernel<float, float>
              <<<grid_stage2, block_dim, 0, cuda_stream>>>(
                  part_ptr, out_ptr, split_k, out_features);
        }
      },
      "CUDA LinearBackwardBias");

  return grad_bias;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LINEAR_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LINEAR_KERNEL(LinearForward)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_CUDA_LINEAR_KERNEL
