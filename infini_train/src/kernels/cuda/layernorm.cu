#include <algorithm>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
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

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormForwardKernel(const T *input, const T *weight,
                                       const T *bias, float *mean_out,
                                       float *rstd_out, T *output, float eps,
                                       int max_seqlen, int embed_dim,
                                       int64_t in_s0, int64_t in_s1,
                                       int64_t in_s2, int64_t w_stride,
                                       int64_t b_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int token_idx = blockIdx.x;
  const int b = token_idx / max_seqlen;
  const int t = token_idx % max_seqlen;
  const int64_t row_base =
      static_cast<int64_t>(b) * in_s0 + static_cast<int64_t>(t) * in_s1;
  T *y = output + static_cast<int64_t>(token_idx) * embed_dim;

  float sum = 0.0f;
  float sqsum = 0.0f;

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float val = common::cuda::Cast<float>(
        input[row_base + static_cast<int64_t>(i) * in_s2]);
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
    float val = common::cuda::Cast<float>(
        input[row_base + static_cast<int64_t>(i) * in_s2]);
    float norm = (val - shared_mean) * shared_rstd;
    y[i] = common::cuda::Cast<T>(
        norm * common::cuda::Cast<float>(
                   weight[static_cast<int64_t>(i) * w_stride]) +
        common::cuda::Cast<float>(bias[static_cast<int64_t>(i) * b_stride]));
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

  const int batch_size = static_cast<int>(input->Dims()[0]);
  const int max_seqlen = static_cast<int>(input->Dims()[1]);
  const int embed_dim = static_cast<int>(input->Dims()[2]);

  auto dtype = input->Dtype();

  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  auto mean =
      std::make_shared<Tensor>(std::vector<int64_t>{batch_size, max_seqlen},
                               DataType::kFLOAT32, input->GetDevice());
  auto rstd =
      std::make_shared<Tensor>(std::vector<int64_t>{batch_size, max_seqlen},
                               DataType::kFLOAT32, input->GetDevice());

  const int num_blocks = batch_size * max_seqlen;
  if (num_blocks == 0 || embed_dim == 0) {
    return {output, mean, rstd};
  }

  constexpr int BLOCK_SIZE = 256;
  const auto &in_strides = input->Strides();
  const int64_t in_s0 = in_strides[0];
  const int64_t in_s1 = in_strides[1];
  const int64_t in_s2 = in_strides[2];
  const int64_t w_stride = weight->Strides()[0];
  const int64_t b_stride = bias->Strides()[0];

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        LayerNormForwardKernel<BLOCK_SIZE>
            <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(weight->DataPtr()),
                static_cast<const T *>(bias->DataPtr()),
                static_cast<float *>(mean->DataPtr()),
                static_cast<float *>(rstd->DataPtr()),
                static_cast<T *>(output->DataPtr()), eps, max_seqlen, embed_dim,
                in_s0, in_s1, in_s2, w_stride, b_stride);
      },
      "CUDA LayerNormForward");

  return {output, mean, rstd};
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormInputGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    const T *__restrict__ weight, T *__restrict__ grad_input, int max_seqlen,
    int embed_dim, int64_t in_s0, int64_t in_s1, int64_t in_s2, int64_t go_s0,
    int64_t go_s1, int64_t go_s2, int64_t w_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  int tid = threadIdx.x;
  int token_idx = blockIdx.x;
  const int b = token_idx / max_seqlen;
  const int t = token_idx % max_seqlen;
  const int64_t in_base =
      static_cast<int64_t>(b) * in_s0 + static_cast<int64_t>(t) * in_s1;
  const int64_t go_base =
      static_cast<int64_t>(b) * go_s0 + static_cast<int64_t>(t) * go_s1;
  T *grad_input_ptr = grad_input + static_cast<int64_t>(token_idx) * embed_dim;

  float mean_val = mean[token_idx];
  float rstd_val = rstd[token_idx];

  float dnorm_mean = 0.f;
  float dnorm_norm_mean = 0.f;

  for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float dnorm =
        common::cuda::Cast<float>(weight[static_cast<int64_t>(i) * w_stride]) *
        common::cuda::Cast<float>(
            grad_output[go_base + static_cast<int64_t>(i) * go_s2]);
    float norm = (common::cuda::Cast<float>(
                      input[in_base + static_cast<int64_t>(i) * in_s2]) -
                  mean_val) *
                 rstd_val;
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
    float norm = (common::cuda::Cast<float>(
                      input[in_base + static_cast<int64_t>(i) * in_s2]) -
                  mean_val) *
                 rstd_val;
    float grad_output_val = common::cuda::Cast<float>(
        grad_output[go_base + static_cast<int64_t>(i) * go_s2]);

    grad_input_ptr[i] = common::cuda::Cast<T>(
        (common::cuda::Cast<float>(weight[static_cast<int64_t>(i) * w_stride]) *
             grad_output_val -
         shared_mean - norm * shared_norm) *
        rstd_val);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormParameterGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    T *__restrict__ grad_weight, T *__restrict__ grad_bias, int64_t num_tokens,
    int max_seqlen, int64_t in_s0, int64_t in_s1, int64_t in_s2, int64_t go_s0,
    int64_t go_s1, int64_t go_s2) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_weight;
  __shared__ typename BlockReduce::TempStorage temp_storage_bias;

  const int64_t feature_idx = blockIdx.x;
  float grad_weight_sum = 0.0f;
  float grad_bias_sum = 0.0f;

  for (int64_t token_idx = threadIdx.x; token_idx < num_tokens;
       token_idx += BLOCK_SIZE) {
    const int64_t b = token_idx / max_seqlen;
    const int64_t t = token_idx % max_seqlen;
    const int64_t in_off = b * in_s0 + t * in_s1 + feature_idx * in_s2;
    const int64_t go_off = b * go_s0 + t * go_s1 + feature_idx * go_s2;
    float grad_output_val = common::cuda::Cast<float>(grad_output[go_off]);
    float norm = (common::cuda::Cast<float>(input[in_off]) - mean[token_idx]) *
                 rstd[token_idx];
    grad_weight_sum += grad_output_val * norm;
    grad_bias_sum += grad_output_val;
  }

  float grad_weight_reduced =
      BlockReduce(temp_storage_weight).Sum(grad_weight_sum);
  float grad_bias_reduced = BlockReduce(temp_storage_bias).Sum(grad_bias_sum);

  if (threadIdx.x == 0) {
    grad_weight[feature_idx] = common::cuda::Cast<T>(grad_weight_reduced);
    grad_bias[feature_idx] = common::cuda::Cast<T>(grad_bias_reduced);
  }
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

  const int batch_size = static_cast<int>(input->Dims()[0]);
  const int max_seqlen = static_cast<int>(input->Dims()[1]);
  const int embed_dim = static_cast<int>(input->Dims()[2]);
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

  grad_weight->Fill(0);
  grad_bias->Fill(0);
  if (num_tokens == 0 || embed_dim == 0) {
    return {grad_input, grad_weight, grad_bias};
  }

  constexpr int BLOCK_SIZE = 256;
  const int num_blocks = batch_size * max_seqlen;
  const auto &in_strides = input->Strides();
  const auto &go_strides = grad_output->Strides();
  const int64_t in_s0 = in_strides[0];
  const int64_t in_s1 = in_strides[1];
  const int64_t in_s2 = in_strides[2];
  const int64_t go_s0 = go_strides[0];
  const int64_t go_s1 = go_strides[1];
  const int64_t go_s2 = go_strides[2];
  const int64_t w_stride = weight->Strides()[0];

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        LayerNormInputGradKernel<BLOCK_SIZE>
            <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const float *>(mean->DataPtr()),
                static_cast<const float *>(rstd->DataPtr()),
                static_cast<const T *>(weight->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), max_seqlen, embed_dim,
                in_s0, in_s1, in_s2, go_s0, go_s1, go_s2, w_stride);
        LayerNormParameterGradKernel<BLOCK_SIZE>
            <<<embed_dim, BLOCK_SIZE, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const float *>(mean->DataPtr()),
                static_cast<const float *>(rstd->DataPtr()),
                static_cast<T *>(grad_weight->DataPtr()),
                static_cast<T *>(grad_bias->DataPtr()), num_tokens, max_seqlen,
                in_s0, in_s1, in_s2, go_s0, go_s1, go_s2);
      },
      "CUDA LayerNormBackward");

  return {grad_input, grad_weight, grad_bias};
}

namespace {

template <int BLOCK_SIZE, int MAX_VECS_PER_THREAD>
__global__ void RMSNormForwardContigFloat4Kernel(
    const float *__restrict__ input, const float *__restrict__ weight,
    float *__restrict__ rstd_out, float *__restrict__ output, float eps,
    int embed_dim, int inner_vecs) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float shared_rstd;

  const int64_t row = blockIdx.x;
  const auto *x4 = reinterpret_cast<const float4 *>(input) + row * inner_vecs;
  const auto *w4 = reinterpret_cast<const float4 *>(weight);
  auto *y4 = reinterpret_cast<float4 *>(output) + row * inner_vecs;

  float4 reg_x[MAX_VECS_PER_THREAD];
  float sqsum = 0.0f;
#pragma unroll
  for (int k = 0; k < MAX_VECS_PER_THREAD; ++k) {
    const int idx = threadIdx.x + k * BLOCK_SIZE;
    if (idx < inner_vecs) {
      const float4 v = x4[idx];
      reg_x[k] = v;
      sqsum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }

  const float total_sqsum = BlockReduce(temp_storage).Sum(sqsum);
  if (threadIdx.x == 0) {
    const float inv_rms =
        rsqrtf(total_sqsum / static_cast<float>(embed_dim) + eps);
    shared_rstd = inv_rms;
    rstd_out[row] = inv_rms;
  }
  __syncthreads();

  const float r = shared_rstd;
#pragma unroll
  for (int k = 0; k < MAX_VECS_PER_THREAD; ++k) {
    const int idx = threadIdx.x + k * BLOCK_SIZE;
    if (idx < inner_vecs) {
      const float4 v = reg_x[k];
      const float4 w = w4[idx];
      y4[idx] = make_float4(v.x * r * w.x, v.y * r * w.y, v.z * r * w.z,
                            v.w * r * w.w);
    }
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void RMSNormForwardStridedKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    float *__restrict__ rstd_out, T *__restrict__ output, float eps,
    int64_t embed_dim, StridedIndex in_layout, int64_t w_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float shared_rstd;

  const int64_t row = blockIdx.x;
  const int64_t row_linear = row * embed_dim;
  T *y = output + row_linear;

  float sqsum = 0.0f;
  for (int64_t i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    const int64_t in_off = in_layout.rank == 0
                               ? (row_linear + i)
                               : in_layout.Offset(row_linear + i);
    const float val = common::cuda::Cast<float>(input[in_off]);
    sqsum += val * val;
  }

  const float total_sqsum = BlockReduce(temp_storage).Sum(sqsum);
  if (threadIdx.x == 0) {
    const float inv_rms =
        rsqrtf(total_sqsum / static_cast<float>(embed_dim) + eps);
    shared_rstd = inv_rms;
    rstd_out[row] = inv_rms;
  }
  __syncthreads();

  const float r = shared_rstd;
  for (int64_t i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    const int64_t in_off = in_layout.rank == 0
                               ? (row_linear + i)
                               : in_layout.Offset(row_linear + i);
    const float val = common::cuda::Cast<float>(input[in_off]);
    const float w = common::cuda::Cast<float>(weight[i * w_stride]);
    y[i] = common::cuda::Cast<T>(val * r * w);
  }
}

template <int BLOCK_SIZE, int MAX_VECS_PER_THREAD>
__global__ void RMSNormInputGradContigFloat4Kernel(
    const float *__restrict__ input, const float *__restrict__ grad_output,
    const float *__restrict__ rstd, const float *__restrict__ weight,
    float *__restrict__ grad_input, int embed_dim, int inner_vecs) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float shared_coeff;

  const int64_t row = blockIdx.x;
  const float r = rstd[row];
  const auto *x4 = reinterpret_cast<const float4 *>(input) + row * inner_vecs;
  const auto *go4 =
      reinterpret_cast<const float4 *>(grad_output) + row * inner_vecs;
  const auto *w4 = reinterpret_cast<const float4 *>(weight);
  auto *gi4 = reinterpret_cast<float4 *>(grad_input) + row * inner_vecs;

  float4 reg_x[MAX_VECS_PER_THREAD];
  float4 reg_gw[MAX_VECS_PER_THREAD];
  float dot = 0.0f;
#pragma unroll
  for (int k = 0; k < MAX_VECS_PER_THREAD; ++k) {
    const int idx = threadIdx.x + k * BLOCK_SIZE;
    if (idx < inner_vecs) {
      const float4 xv = x4[idx];
      const float4 gv = go4[idx];
      const float4 wv = w4[idx];
      const float4 gw =
          make_float4(gv.x * wv.x, gv.y * wv.y, gv.z * wv.z, gv.w * wv.w);
      reg_x[k] = xv;
      reg_gw[k] = gw;
      dot += gw.x * xv.x + gw.y * xv.y + gw.z * xv.z + gw.w * xv.w;
    }
  }

  const float total_dot = BlockReduce(temp_storage).Sum(dot);
  if (threadIdx.x == 0) {
    shared_coeff = total_dot * r * r / static_cast<float>(embed_dim);
  }
  __syncthreads();

  const float coeff = shared_coeff;
#pragma unroll
  for (int k = 0; k < MAX_VECS_PER_THREAD; ++k) {
    const int idx = threadIdx.x + k * BLOCK_SIZE;
    if (idx < inner_vecs) {
      const float4 xv = reg_x[k];
      const float4 gw = reg_gw[k];
      gi4[idx] =
          make_float4(r * (gw.x - xv.x * coeff), r * (gw.y - xv.y * coeff),
                      r * (gw.z - xv.z * coeff), r * (gw.w - xv.w * coeff));
    }
  }
}

__global__ void RMSNormWeightGradContigFloat4Kernel(
    const float *__restrict__ input, const float *__restrict__ grad_output,
    const float *__restrict__ rstd, float *__restrict__ grad_weight,
    int64_t num_tokens, int64_t inner_vecs) {
  const int64_t col_vec =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col_vec >= inner_vecs) {
    return;
  }
  const auto *x4 = reinterpret_cast<const float4 *>(input);
  const auto *go4 = reinterpret_cast<const float4 *>(grad_output);

  const int64_t rows_per_block = (num_tokens + gridDim.y - 1) / gridDim.y;
  const int64_t r_begin = static_cast<int64_t>(blockIdx.y) * rows_per_block;
  const int64_t r_end = min(r_begin + rows_per_block, num_tokens);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  for (int64_t row = r_begin; row < r_end; ++row) {
    const float r = rstd[row];
    const int64_t vidx = row * inner_vecs + col_vec;
    const float4 xv = x4[vidx];
    const float4 gv = go4[vidx];
    acc0 += gv.x * xv.x * r;
    acc1 += gv.y * xv.y * r;
    acc2 += gv.z * xv.z * r;
    acc3 += gv.w * xv.w * r;
  }
  const int64_t col = col_vec * 4;
  if (gridDim.y == 1) {
    reinterpret_cast<float4 *>(grad_weight)[col_vec] =
        make_float4(acc0, acc1, acc2, acc3);
  } else {
    atomicAdd(&grad_weight[col], acc0);
    atomicAdd(&grad_weight[col + 1], acc1);
    atomicAdd(&grad_weight[col + 2], acc2);
    atomicAdd(&grad_weight[col + 3], acc3);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void RMSNormInputGradStridedKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ rstd, const T *__restrict__ weight,
    T *__restrict__ grad_input, int64_t embed_dim, StridedIndex in_layout,
    StridedIndex go_layout, int64_t w_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float shared_coeff;

  const int64_t row = blockIdx.x;
  const int64_t row_linear = row * embed_dim;
  const float r = rstd[row];
  T *gi = grad_input + row_linear;

  float dot = 0.0f;
  for (int64_t i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    const int64_t in_off = in_layout.rank == 0
                               ? (row_linear + i)
                               : in_layout.Offset(row_linear + i);
    const int64_t go_off = go_layout.rank == 0
                               ? (row_linear + i)
                               : go_layout.Offset(row_linear + i);
    const float x = common::cuda::Cast<float>(input[in_off]);
    const float go = common::cuda::Cast<float>(grad_output[go_off]);
    const float w = common::cuda::Cast<float>(weight[i * w_stride]);
    dot += go * w * x;
  }

  const float total_dot = BlockReduce(temp_storage).Sum(dot);
  if (threadIdx.x == 0) {
    shared_coeff = total_dot * r * r / static_cast<float>(embed_dim);
  }
  __syncthreads();

  const float coeff = shared_coeff;
  for (int64_t i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    const int64_t in_off = in_layout.rank == 0
                               ? (row_linear + i)
                               : in_layout.Offset(row_linear + i);
    const int64_t go_off = go_layout.rank == 0
                               ? (row_linear + i)
                               : go_layout.Offset(row_linear + i);
    const float x = common::cuda::Cast<float>(input[in_off]);
    const float go = common::cuda::Cast<float>(grad_output[go_off]);
    const float w = common::cuda::Cast<float>(weight[i * w_stride]);
    gi[i] = common::cuda::Cast<T>(r * (go * w - x * coeff));
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void RMSNormWeightGradStridedKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ rstd, T *__restrict__ grad_weight,
    int64_t num_tokens, int64_t embed_dim, StridedIndex in_layout,
    StridedIndex go_layout) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t feature_idx = blockIdx.x;
  float sum = 0.0f;
  for (int64_t row = threadIdx.x; row < num_tokens; row += BLOCK_SIZE) {
    const int64_t lin = row * embed_dim + feature_idx;
    const int64_t in_off = in_layout.rank == 0 ? lin : in_layout.Offset(lin);
    const int64_t go_off = go_layout.rank == 0 ? lin : go_layout.Offset(lin);
    const float x = common::cuda::Cast<float>(input[in_off]);
    const float go = common::cuda::Cast<float>(grad_output[go_off]);
    sum += go * x * rstd[row];
  }
  const float reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    grad_weight[feature_idx] = common::cuda::Cast<T>(reduced);
  }
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> RMSNormForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const float eps) {
  CHECK(!input->Dims().empty());
  const int64_t embed_dim = input->Dims().back();
  CHECK_GE(weight->Dims().size(), 1);
  CHECK_LE(embed_dim, weight->Dims()[0]);

  const DataType dtype = PromoteDataTypes(input->Dtype(), weight->Dtype());
  auto in_src = input->Dtype() == dtype
                    ? input
                    : std::make_shared<Tensor>(input->To(dtype));
  auto w_src = weight->Dtype() == dtype
                   ? weight
                   : std::make_shared<Tensor>(weight->To(dtype));

  const int64_t num_tokens =
      embed_dim > 0 ? static_cast<int64_t>(in_src->NumElements()) / embed_dim
                    : 0;
  auto output =
      std::make_shared<Tensor>(in_src->Dims(), dtype, in_src->GetDevice());
  auto rstd = std::make_shared<Tensor>(std::vector<int64_t>{num_tokens},
                                       DataType::kFLOAT32, in_src->GetDevice());
  if (num_tokens == 0 || embed_dim == 0) {
    return {output, rstd};
  }

  auto device = in_src->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kBlockSize = 256;
  constexpr int kMaxVecsPerThread = 4;
  if (dtype == DataType::kFLOAT32 && in_src->IsContiguous() &&
      w_src->IsContiguous() && (embed_dim % 4) == 0 &&
      embed_dim <= kBlockSize * kMaxVecsPerThread * 4 &&
      reinterpret_cast<uintptr_t>(in_src->DataPtr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(w_src->DataPtr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(output->DataPtr()) % 16 == 0) {
    RMSNormForwardContigFloat4Kernel<kBlockSize, kMaxVecsPerThread>
        <<<static_cast<unsigned int>(num_tokens), kBlockSize, 0, cuda_stream>>>(
            static_cast<const float *>(in_src->DataPtr()),
            static_cast<const float *>(w_src->DataPtr()),
            static_cast<float *>(rstd->DataPtr()),
            static_cast<float *>(output->DataPtr()), eps,
            static_cast<int>(embed_dim), static_cast<int>(embed_dim / 4));
    return {output, rstd};
  }

  const auto in_layout = PrepareStridedIndex(in_src, "RMSNormForward");
  const int64_t w_stride = w_src->Strides()[0];
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        RMSNormForwardStridedKernel<kBlockSize>
            <<<static_cast<unsigned int>(num_tokens), kBlockSize, 0,
               cuda_stream>>>(static_cast<const T *>(in_src->DataPtr()),
                              static_cast<const T *>(w_src->DataPtr()),
                              static_cast<float *>(rstd->DataPtr()),
                              static_cast<T *>(output->DataPtr()), eps,
                              embed_dim, in_layout, w_stride);
      },
      "CUDA RMSNormForward");
  return {output, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> RMSNormBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &rstd,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(!input->Dims().empty());
  const int64_t embed_dim = input->Dims().back();
  CHECK_GE(weight->Dims().size(), 1);
  CHECK_LE(embed_dim, weight->Dims()[0]);
  CHECK_NE(rstd, nullptr);
  CHECK(rstd->Dtype() == DataType::kFLOAT32);

  const DataType dtype = PromoteDataTypes(
      PromoteDataTypes(input->Dtype(), weight->Dtype()), grad_output->Dtype());
  auto in_src = input->Dtype() == dtype
                    ? input
                    : std::make_shared<Tensor>(input->To(dtype));
  auto w_src = weight->Dtype() == dtype
                   ? weight
                   : std::make_shared<Tensor>(weight->To(dtype));
  auto go_src = grad_output->Dtype() == dtype
                    ? grad_output
                    : std::make_shared<Tensor>(grad_output->To(dtype));

  const int64_t num_tokens =
      embed_dim > 0 ? static_cast<int64_t>(in_src->NumElements()) / embed_dim
                    : 0;
  auto grad_input =
      std::make_shared<Tensor>(in_src->Dims(), dtype, go_src->GetDevice());
  auto grad_weight =
      std::make_shared<Tensor>(w_src->Dims(), dtype, go_src->GetDevice());
  if (num_tokens == 0 || embed_dim == 0) {
    grad_weight->Fill(0);
    return {grad_input, grad_weight};
  }

  auto device = in_src->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kBlockSize = 256;
  constexpr int kMaxVecsPerThread = 4;
  if (dtype == DataType::kFLOAT32 && in_src->IsContiguous() &&
      w_src->IsContiguous() && go_src->IsContiguous() && (embed_dim % 4) == 0 &&
      embed_dim <= kBlockSize * kMaxVecsPerThread * 4 &&
      reinterpret_cast<uintptr_t>(in_src->DataPtr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(w_src->DataPtr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(go_src->DataPtr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(grad_input->DataPtr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(grad_weight->DataPtr()) % 16 == 0) {
    const int inner_vecs = static_cast<int>(embed_dim / 4);
    RMSNormInputGradContigFloat4Kernel<kBlockSize, kMaxVecsPerThread>
        <<<static_cast<unsigned int>(num_tokens), kBlockSize, 0, cuda_stream>>>(
            static_cast<const float *>(in_src->DataPtr()),
            static_cast<const float *>(go_src->DataPtr()),
            static_cast<const float *>(rstd->DataPtr()),
            static_cast<const float *>(w_src->DataPtr()),
            static_cast<float *>(grad_input->DataPtr()),
            static_cast<int>(embed_dim), inner_vecs);

    constexpr int kWBlock = 128;
    const int grid_x = (inner_vecs + kWBlock - 1) / kWBlock;
    const int64_t rows_per_cta = (num_tokens >= 1024) ? 64 : 16;
    const int grid_y = static_cast<int>(std::max<int64_t>(
        1,
        std::min<int64_t>((num_tokens + rows_per_cta - 1) / rows_per_cta, 64)));
    if (grid_y > 1 || w_src->Dims()[0] > embed_dim) {
      grad_weight->Fill(0);
    }
    RMSNormWeightGradContigFloat4Kernel<<<dim3(grid_x, grid_y), kWBlock, 0,
                                          cuda_stream>>>(
        static_cast<const float *>(in_src->DataPtr()),
        static_cast<const float *>(go_src->DataPtr()),
        static_cast<const float *>(rstd->DataPtr()),
        static_cast<float *>(grad_weight->DataPtr()), num_tokens, inner_vecs);
    return {grad_input, grad_weight};
  }

  grad_weight->Fill(0);
  const auto in_layout = PrepareStridedIndex(in_src, "RMSNormBackward");
  const auto go_layout = PrepareStridedIndex(go_src, "RMSNormBackward");
  const int64_t w_stride = w_src->Strides()[0];
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        RMSNormInputGradStridedKernel<kBlockSize>
            <<<static_cast<unsigned int>(num_tokens), kBlockSize, 0,
               cuda_stream>>>(static_cast<const T *>(in_src->DataPtr()),
                              static_cast<const T *>(go_src->DataPtr()),
                              static_cast<const float *>(rstd->DataPtr()),
                              static_cast<const T *>(w_src->DataPtr()),
                              static_cast<T *>(grad_input->DataPtr()),
                              embed_dim, in_layout, go_layout, w_stride);
        RMSNormWeightGradStridedKernel<kBlockSize>
            <<<static_cast<unsigned int>(embed_dim), kBlockSize, 0,
               cuda_stream>>>(static_cast<const T *>(in_src->DataPtr()),
                              static_cast<const T *>(go_src->DataPtr()),
                              static_cast<const float *>(rstd->DataPtr()),
                              static_cast<T *>(grad_weight->DataPtr()),
                              num_tokens, embed_dim, in_layout, go_layout);
      },
      "CUDA RMSNormBackward");
  return {grad_input, grad_weight};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormBackward)
REGISTER_CUDA_LAYERNORM_KERNEL(RMSNormForward)
REGISTER_CUDA_LAYERNORM_KERNEL(RMSNormBackward)

#undef REGISTER_CUDA_LAYERNORM_KERNEL
