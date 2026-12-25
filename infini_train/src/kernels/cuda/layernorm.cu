#include <algorithm>
#include <cstdint>

#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormForwardKernel(const T *input, const T *weight,
                                       const T *bias, float *mean_out,
                                       float *rstd_out, T *output, float eps,
                                       int embed_dim) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int token_idx = blockIdx.x;
  const T *x = input + token_idx * embed_dim;
  T *y = output + token_idx * embed_dim;

  float sum = 0.0f;
  float sqsum = 0.0f;

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float val = common::cuda::Cast<float>(x[i]);
    sum += val;
    sqsum += val * val;
  }

  float total_sum = BlockReduce(temp_storage_mean).Sum(sum);
  float total_sqsum = BlockReduce(temp_storage_rstd).Sum(sqsum);

  if (threadIdx.x == 0) {
    float mean = total_sum / embed_dim;
    float var = total_sqsum / embed_dim - mean * mean;
    float rstd = rsqrtf(var + eps);
    shared_mean = mean;
    shared_rstd = rstd;
    if (mean_out) {
      mean_out[token_idx] = mean;
    }
    if (rstd_out) {
      rstd_out[token_idx] = rstd;
    }
  }
  __syncthreads();

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float norm = (common::cuda::Cast<float>(x[i]) - shared_mean) * shared_rstd;
    y[i] = common::cuda::Cast<T>(norm * common::cuda::Cast<float>(weight[i]) +
                                 common::cuda::Cast<float>(bias[i]));
  }
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  CHECK_EQ(input->Dims().size(), 3);
  CHECK_LE(input->Dims()[2], weight->Dims()[0]);
  CHECK_LE(input->Dims()[2], bias->Dims()[0]);

  const int batch_size = input->Dims()[0];
  const int max_seqlen = input->Dims()[1];
  const int embed_dim = input->Dims()[2];

  auto dtype = input->Dtype();

  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  auto mean =
      std::make_shared<Tensor>(std::vector<int64_t>{batch_size, max_seqlen},
                               DataType::kFLOAT32, input->GetDevice());
  auto rstd =
      std::make_shared<Tensor>(std::vector<int64_t>{batch_size, max_seqlen},
                               DataType::kFLOAT32, input->GetDevice());

  constexpr int BLOCK_SIZE = 256;
  int threads_per_block = BLOCK_SIZE;
  int num_blocks = batch_size * max_seqlen;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        // Each token block writes its mean and rstd exactly once; no Fill is
        // needed.
        LayerNormForwardKernel<BLOCK_SIZE>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(weight->DataPtr()),
                static_cast<const T *>(bias->DataPtr()),
                static_cast<float *>(mean->DataPtr()),
                static_cast<float *>(rstd->DataPtr()),
                static_cast<T *>(output->DataPtr()), eps, embed_dim);
      },
      "CUDA LayerNormForward");

  return {output, mean, rstd};
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormInputGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    const T *__restrict__ weight, T *__restrict__ grad_input, int embed_dim) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  int tid = threadIdx.x;
  int token_idx = blockIdx.x;

  const T *input_ptr = input + token_idx * embed_dim;
  const T *grad_output_ptr = grad_output + token_idx * embed_dim;
  T *grad_input_ptr = grad_input + token_idx * embed_dim;

  float mean_val = mean[token_idx];
  float rstd_val = rstd[token_idx];

  float dnorm_mean = 0.f;
  float dnorm_norm_mean = 0.f;

  for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float dnorm = common::cuda::Cast<float>(weight[i]) *
                  common::cuda::Cast<float>(grad_output_ptr[i]);
    float norm =
        (common::cuda::Cast<float>(input_ptr[i]) - mean_val) * rstd_val;
    dnorm_mean += dnorm;
    dnorm_norm_mean += dnorm * norm;
  }

  dnorm_mean = BlockReduce(temp_storage_mean).Sum(dnorm_mean);
  dnorm_norm_mean = BlockReduce(temp_storage_norm).Sum(dnorm_norm_mean);

  if (tid == 0) {
    float mean_d = dnorm_mean / embed_dim;
    float norm_d = dnorm_norm_mean / embed_dim;
    shared_mean = mean_d;
    shared_norm = norm_d;
  }
  __syncthreads();

  for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float norm =
        (common::cuda::Cast<float>(input_ptr[i]) - mean_val) * rstd_val;
    float grad_output_val = common::cuda::Cast<float>(grad_output_ptr[i]);

    grad_input_ptr[i] = common::cuda::Cast<T>(
        (common::cuda::Cast<float>(weight[i]) * grad_output_val - shared_mean -
         norm * shared_norm) *
        rstd_val);
  }
}

// Coalesced 2D-tiled parameter gradient reduction: 32 consecutive feature
// columns per warp across threadIdx.x and 16 token rows across threadIdx.y.
// Deterministic (zero atomics); supports optional split-row grid dimension
// (blockIdx.y) to saturate SMs when embed_dim is small relative to num_tokens.
template <typename T, typename TOut>
__global__ void LayerNormParameterGradPartialKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    TOut *__restrict__ grad_weight_out, TOut *__restrict__ grad_bias_out,
    int64_t num_tokens, int64_t embed_dim) {
  constexpr int kTileX = 32;
  constexpr int kTileY = 16;
  __shared__ float smem_w[kTileY][kTileX + 1];
  __shared__ float smem_b[kTileY][kTileX + 1];

  const int64_t col = static_cast<int64_t>(blockIdx.x) * kTileX + threadIdx.x;
  const int64_t split_id = blockIdx.y;
  const int64_t num_splits = gridDim.y;
  const int64_t row_start = (num_tokens * split_id) / num_splits;
  const int64_t row_end = (num_tokens * (split_id + 1)) / num_splits;

  float gw_sum = 0.0f;
  float gb_sum = 0.0f;
  if (col < embed_dim) {
    for (int64_t token_idx = row_start + threadIdx.y; token_idx < row_end;
         token_idx += kTileY) {
      const int64_t offset = token_idx * embed_dim + col;
      const float go_val = common::cuda::Cast<float>(grad_output[offset]);
      const float norm =
          (common::cuda::Cast<float>(input[offset]) - mean[token_idx]) *
          rstd[token_idx];
      gw_sum += go_val * norm;
      gb_sum += go_val;
    }
  }
  smem_w[threadIdx.y][threadIdx.x] = gw_sum;
  smem_b[threadIdx.y][threadIdx.x] = gb_sum;
  __syncthreads();

  if (threadIdx.y < 8) {
    smem_w[threadIdx.y][threadIdx.x] += smem_w[threadIdx.y + 8][threadIdx.x];
    smem_b[threadIdx.y][threadIdx.x] += smem_b[threadIdx.y + 8][threadIdx.x];
  }
  __syncthreads();
  if (threadIdx.y < 4) {
    smem_w[threadIdx.y][threadIdx.x] += smem_w[threadIdx.y + 4][threadIdx.x];
    smem_b[threadIdx.y][threadIdx.x] += smem_b[threadIdx.y + 4][threadIdx.x];
  }
  __syncthreads();
  if (threadIdx.y < 2) {
    smem_w[threadIdx.y][threadIdx.x] += smem_w[threadIdx.y + 2][threadIdx.x];
    smem_b[threadIdx.y][threadIdx.x] += smem_b[threadIdx.y + 2][threadIdx.x];
  }
  __syncthreads();

  if (threadIdx.y == 0 && col < embed_dim) {
    const int64_t out_idx = split_id * embed_dim + col;
    grad_weight_out[out_idx] = common::cuda::Cast<TOut>(smem_w[0][threadIdx.x] +
                                                        smem_w[1][threadIdx.x]);
    grad_bias_out[out_idx] = common::cuda::Cast<TOut>(smem_b[0][threadIdx.x] +
                                                      smem_b[1][threadIdx.x]);
  }
}

template <typename T>
__global__ void LayerNormParameterGradFinalizeKernel(
    const float *__restrict__ partial_w, const float *__restrict__ partial_b,
    T *__restrict__ grad_weight, T *__restrict__ grad_bias, int64_t num_splits,
    int64_t embed_dim) {
  const int64_t col =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= embed_dim) {
    return;
  }
  float gw = 0.0f;
  float gb = 0.0f;
  for (int64_t s = 0; s < num_splits; ++s) {
    gw += partial_w[s * embed_dim + col];
    gb += partial_b[s * embed_dim + col];
  }
  grad_weight[col] = common::cuda::Cast<T>(gw);
  grad_bias[col] = common::cuda::Cast<T>(gb);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormBackward(const std::shared_ptr<Tensor> &input,
                  const std::shared_ptr<Tensor> &weight,
                  const std::shared_ptr<Tensor> &bias,
                  const std::shared_ptr<Tensor> &mean,
                  const std::shared_ptr<Tensor> &rstd,
                  const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(input->Dims().size(), 3);
  CHECK_LE(input->Dims()[2], weight->Dims()[0]);
  CHECK_LE(input->Dims()[2], bias->Dims()[0]);

  const int batch_size = input->Dims()[0];
  const int max_seqlen = input->Dims()[1];
  const int embed_dim = input->Dims()[2];
  const int64_t num_tokens = static_cast<int64_t>(batch_size) * max_seqlen;

  auto dtype = input->Dtype();
  CHECK(dtype == weight->Dtype() && dtype == bias->Dtype() &&
        dtype == grad_output->Dtype() && mean->Dtype() == DataType::kFLOAT32 &&
        rstd->Dtype() == DataType::kFLOAT32);

  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), dtype, grad_output->GetDevice());
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), dtype, grad_output->GetDevice());
  auto grad_bias =
      std::make_shared<Tensor>(bias->Dims(), dtype, grad_output->GetDevice());

  constexpr int BLOCK_SIZE = 256;
  int threads_per_block = BLOCK_SIZE;
  int num_blocks = batch_size * max_seqlen;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  if (num_tokens == 0 || embed_dim == 0) {
    if (grad_weight->NumElements() > 0) {
      grad_weight->Fill(0);
    }
    if (grad_bias->NumElements() > 0) {
      grad_bias->Fill(0);
    }
    return {grad_input, grad_weight, grad_bias};
  }

  // Only zero-initialize when weight/bias has trailing elements beyond
  // embed_dim; otherwise the parameter grad kernel overwrites every element.
  if (weight->Dims()[0] > embed_dim) {
    grad_weight->Fill(0);
  }
  if (bias->Dims()[0] > embed_dim) {
    grad_bias->Fill(0);
  }

  constexpr int kTileX = 32;
  constexpr int kTileY = 16;
  const int64_t col_blocks = (embed_dim + kTileX - 1) / kTileX;
  int64_t split_k = 1;
  if (col_blocks < 256 && num_tokens >= 512) {
    const int64_t target_splits = (256 + col_blocks - 1) / col_blocks;
    const int64_t max_row_splits = num_tokens / 256;
    split_k =
        std::min<int64_t>(int64_t{16}, std::min(target_splits, max_row_splits));
    if (split_k < 1) {
      split_k = 1;
    }
  }
  const dim3 param_block_dim(kTileX, kTileY);
  const dim3 param_grid_dim(static_cast<unsigned int>(col_blocks),
                            static_cast<unsigned int>(split_k));

  std::shared_ptr<Tensor> partials;
  if (split_k > 1) {
    partials =
        std::make_shared<Tensor>(std::vector<int64_t>{2, split_k, embed_dim},
                                 DataType::kFLOAT32, device);
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        LayerNormInputGradKernel<BLOCK_SIZE>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const float *>(mean->DataPtr()),
                static_cast<const float *>(rstd->DataPtr()),
                static_cast<const T *>(weight->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), embed_dim);
        if (split_k == 1) {
          LayerNormParameterGradPartialKernel<T, T>
              <<<param_grid_dim, param_block_dim, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()),
                  static_cast<T *>(grad_bias->DataPtr()), num_tokens,
                  embed_dim);
        } else {
          auto *part_w = static_cast<float *>(partials->DataPtr());
          auto *part_b = part_w + split_k * embed_dim;
          LayerNormParameterGradPartialKernel<T, float>
              <<<param_grid_dim, param_block_dim, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()), part_w, part_b,
                  num_tokens, embed_dim);
          const int finalize_blocks =
              static_cast<int>((embed_dim + BLOCK_SIZE - 1) / BLOCK_SIZE);
          LayerNormParameterGradFinalizeKernel<T>
              <<<finalize_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                  part_w, part_b, static_cast<T *>(grad_weight->DataPtr()),
                  static_cast<T *>(grad_bias->DataPtr()), split_k, embed_dim);
        }
      },
      "CUDA LayerNormBackward");

  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormBackward)

#undef REGISTER_CUDA_LAYERNORM_KERNEL
