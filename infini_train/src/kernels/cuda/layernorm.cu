#include <algorithm>

#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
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

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormParameterGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    T *__restrict__ grad_weight, T *__restrict__ grad_bias, int64_t num_tokens,
    int embed_dim) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_weight;
  __shared__ typename BlockReduce::TempStorage temp_storage_bias;

  int feature_idx = blockIdx.x;
  float grad_weight_sum = 0.0f;
  float grad_bias_sum = 0.0f;

  for (int64_t token_idx = threadIdx.x; token_idx < num_tokens;
       token_idx += BLOCK_SIZE) {
    int64_t offset = token_idx * embed_dim + feature_idx;
    float grad_output_val = common::cuda::Cast<float>(grad_output[offset]);
    float norm = (common::cuda::Cast<float>(input[offset]) - mean[token_idx]) *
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
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        grad_weight->Fill(0);
        grad_bias->Fill(0);
        LayerNormInputGradKernel<BLOCK_SIZE>
            <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const float *>(mean->DataPtr()),
                static_cast<const float *>(rstd->DataPtr()),
                static_cast<const T *>(weight->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), embed_dim);
        LayerNormParameterGradKernel<BLOCK_SIZE>
            <<<embed_dim, threads_per_block, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const float *>(mean->DataPtr()),
                static_cast<const float *>(rstd->DataPtr()),
                static_cast<T *>(grad_weight->DataPtr()),
                static_cast<T *>(grad_bias->DataPtr()), num_tokens, embed_dim);
      },
      "CUDA LayerNormBackward");

  return {grad_input, grad_weight, grad_bias};
}
namespace {
// Element strides are relative to the logical first element (DataPtr
// already includes the storage offset). Outputs are always dense.
struct RmsView {
  const float *data;
  int64_t batch, time, channel;
  __host__ RmsView(const void *p, const int64_t *s)
      : data(static_cast<const float *>(p)),
        batch(s[0]),
        time(s[1]),
        channel(s[2]) {}
  __device__ const float *Row(int64_t r, int64_t length) const {
    return data + (r / length) * batch + (r % length) * time;
  }
};
constexpr int kRmsBlock = 256;
__global__ void RmsViewKernel(RmsView x, const float *w, int64_t ws,
                              int64_t rows, int64_t length, int64_t width,
                              float eps, float *y, float *means,
                              float exponent) {
  using Reduce = cub::BlockReduce<float, kRmsBlock>;
  __shared__ Reduce::TempStorage tmp;
  __shared__ float inv;
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    auto *row = x.Row(r, length);
    float acc = 0.f;
    for (int64_t j = threadIdx.x; j < width; j += kRmsBlock) {
      const float a = row[j * x.channel];
      // Match the runtime exponent in the unfused Pow kernel.
      acc += powf(a, exponent);
    }
    const float sum = Reduce(tmp).Reduce(acc, CubSumOp());
    if (!threadIdx.x) {
      const float m = __fdiv_rn(sum, static_cast<float>(width)) + eps;
      means[r] = m;
      inv = rsqrtf(m);
    }
    __syncthreads();
    for (int64_t j = threadIdx.x; j < width; j += kRmsBlock)
      y[r * width + j] = (row[j * x.channel] * inv) * w[j * ws];
    __syncthreads();
  }
}

// Keep both input edges separate. Match the 256-way row reduction used
// by MulScaleGrad and preserve the rounding points in Rsqrt and Mean.
__global__ void RmsInputGrad(RmsView x, RmsView dy, const float *w, int64_t ws,
                             const float *means, int64_t rows, int64_t length,
                             int64_t width, float *dx, float *dscale,
                             float exponent) {
  __shared__ float partial[kRmsBlock];
  const int t = threadIdx.x;
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const auto *row = x.Row(r, length);
    const auto *grad = dy.Row(r, length);
    const float m = means[r], inv = rsqrtf(m);
    float sum = 0.0f;
    for (int64_t j = t; j < width; j += kRmsBlock) {
      const float g = grad[j * dy.channel] * w[j * ws];
      if (dx) dx[r * width + j] = g * inv;
      if (dscale) sum += __fmul_rn(g, row[j * x.channel]);
    }
    if (!dscale) continue;
    partial[t] = sum;
    for (int stride = kRmsBlock / 2; stride; stride /= 2) {
      __syncthreads();
      if (t < stride) partial[t] += partial[t + stride];
    }
    __syncthreads();
    const float dm =
        partial[0] * (-0.5f * ((1.0f / m) * inv)) / static_cast<float>(width);
    for (int64_t j = t; j < width; j += kRmsBlock)
      dscale[r * width + j] =
          dm * (exponent * powf(row[j * x.channel], exponent - 1.0f));
    __syncthreads();
  }
}
__global__ void RmsWeightGrad(RmsView x, RmsView dy, const float *means,
                              int64_t rows, int64_t length, int64_t width,
                              float *dw) {
  __shared__ float partial[32][8];
  const int lane = threadIdx.y, col = threadIdx.x;
  for (int64_t tile = blockIdx.x * 8; tile < width; tile += gridDim.x * 8) {
    const int64_t j = tile + col;
    float sum = 0.f;
    if (j < width) {
      for (int64_t r = lane; r < rows; r += 32) {
        const float norm = x.Row(r, length)[j * x.channel] * rsqrtf(means[r]);
        sum += __fmul_rn(norm, dy.Row(r, length)[j * dy.channel]);
      }
    }
    partial[lane][col] = sum;
    for (int stride = 16; stride; stride /= 2) {
      __syncthreads();
      if (lane < stride) partial[lane][col] += partial[lane + stride][col];
    }
    if (lane == 0 && j < width) dw[j] = partial[0][col];
    __syncthreads();
  }
}
}  // namespace

void RMSNormViewForward(Device dev, const int64_t *dims, const int64_t *strides,
                        int64_t ws, float eps, const void *x, const void *w,
                        void *y, void *mean) {
  const auto rows = dims[0] * dims[1];
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
                    ->cuda_stream();
  RmsViewKernel<<<std::min<int64_t>(rows, 65535), kRmsBlock, 0, stream>>>(
      RmsView(x, strides), static_cast<const float *>(w), ws, rows, dims[1],
      dims[2], eps, static_cast<float *>(y), static_cast<float *>(mean), 2.0f);
  CUDA_CHECK(cudaGetLastError());
}
void RMSNormViewSplitBackward(Device dev, const int64_t *dims,
                              const int64_t *xs, const int64_t *gs, int64_t ws,
                              const void *x, const void *w, const void *mean,
                              const void *dy, void *dx, void *dw,
                              void *dscale) {
  const auto rows = dims[0] * dims[1];
  auto stream = dynamic_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
                    ->cuda_stream();
  if (dx || dscale) {
    RmsInputGrad<<<std::min<int64_t>(rows, 65535), kRmsBlock, 0, stream>>>(
        RmsView(x, xs), RmsView(dy, gs), static_cast<const float *>(w), ws,
        static_cast<const float *>(mean), rows, dims[1], dims[2],
        static_cast<float *>(dx), static_cast<float *>(dscale), 2.0f);
    CUDA_CHECK(cudaGetLastError());
  }
  if (dw) {
    RmsWeightGrad<<<std::min<int64_t>((dims[2] + 7) / 8, 65535), dim3(8, 32), 0,
                    stream>>>(RmsView(x, xs), RmsView(dy, gs),
                              static_cast<const float *>(mean), rows, dims[1],
                              dims[2], static_cast<float *>(dw));
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormBackward)

REGISTER_CUDA_LAYERNORM_KERNEL(RMSNormViewForward)
REGISTER_CUDA_LAYERNORM_KERNEL(RMSNormViewSplitBackward)

#undef REGISTER_CUDA_LAYERNORM_KERNEL
