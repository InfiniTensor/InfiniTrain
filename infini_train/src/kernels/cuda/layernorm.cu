#include <cstdint>
#include <limits>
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
#include "infini_train/src/kernels/cuda/parameter_grad.cuh"
#include "infini_train/src/kernels/cuda/strided_layout.cuh"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kNormThreads = 256;

void CheckLayerNormShape(const Tensor &input, const Tensor &weight,
                         const Tensor &bias) {
  const auto &dims = input.Dims();
  CHECK_EQ(dims.size(), 3);
  CHECK(!weight.Dims().empty() && !bias.Dims().empty());
  CHECK_LE(dims[2], weight.Dims()[0]);
  CHECK_LE(dims[2], bias.Dims()[0]);
  CHECK_GE(weight.NumElements(), dims[2]);
  CHECK_GE(bias.NumElements(), dims[2]);
  constexpr int kLimit = std::numeric_limits<int>::max();
  CHECK_LE(dims[0], kLimit);
  CHECK_LE(dims[1], kLimit);
  CHECK_LE(dims[0] * dims[1], kLimit);
  // The final loop increment and rounded block count must fit in int.
  CHECK_LE(dims[2], kLimit - (kNormThreads - 1));
}

template <typename T>
struct LayerRead {
  const T *data;
  StridedLayout layout;

  __device__ T operator[](int64_t i) const { return data[layout.Offset(i)]; }
};

template <typename Read>
__device__ auto LayerFeature(const Read &input, int row, int col, int width) {
  return input[static_cast<int64_t>(row) * width + col];
}

// Common [B,T,C] activations, [B,T] statistics and [C] parameters can
// address their elements directly from the known token and feature.
template <typename T>
struct BatchRead {
  const T *data;
  int64_t batch_stride, token_stride, feature_stride;
  int tokens;

  __device__ int64_t Row(int row) const {
    return (row / tokens) * batch_stride + (row % tokens) * token_stride;
  }
  __device__ T operator[](int i) const {
    return data[tokens ? Row(i) : i * feature_stride];
  }
};

template <typename T>
__device__ T LayerFeature(const BatchRead<T> &input, int row, int col, int) {
  return input.data[input.Row(row) + col * input.feature_stride];
}

template <typename T>
BatchRead<T> BatchInput(const Tensor &tensor) {
  auto data = static_cast<const T *>(tensor.DataPtr());
  const auto &strides = tensor.Strides();
  if (strides.size() == 1) {
    return {data, 0, 0, strides[0], 0};
  }
  return {data, strides[0], strides[1], strides.size() == 3 ? strides[2] : 0,
          static_cast<int>(tensor.Dims()[1])};
}

// Keep the dense specialization free of layout descriptors. Allow
// reshaped gradients and higher-rank parameters via the shared indexer.
template <typename... T, typename Launch, typename... Ptr>
void RunLayerNorm(Launch launch, bool canonical, const Ptr &...tensors) {
  if ((tensors->IsContiguous() && ...)) {
    launch(static_cast<const T *>(tensors->DataPtr())...);
  } else if (canonical) {
    launch(BatchInput<T>(*tensors)...);
  } else {
    launch(LayerRead<T>{static_cast<const T *>(tensors->DataPtr()),
                        DescribeLayout(tensors)}...);
  }
}
}  // namespace

template <int BLOCK_SIZE, typename Read, typename T>
__global__ void LayerNormForwardKernel(Read input, Read weight, Read bias,
                                       float *mean_out, float *rstd_out,
                                       T *output, float eps, int embed_dim) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int token_idx = blockIdx.x;
  const int64_t base = static_cast<int64_t>(token_idx) * embed_dim;

  float sum = 0.0f;
  float sqsum = 0.0f;

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float val =
        common::cuda::Cast<float>(LayerFeature(input, token_idx, i, embed_dim));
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
    float norm = (common::cuda::Cast<float>(
                      LayerFeature(input, token_idx, i, embed_dim)) -
                  shared_mean) *
                 shared_rstd;
    // Finish both address calculations before the multiply-add. A
    // strided lookup between the operations can inhibit FMA contraction.
    const float shift = common::cuda::Cast<float>(bias[i]);
    const float scale = common::cuda::Cast<float>(weight[i]);
    output[base + i] = common::cuda::Cast<T>(norm * scale + shift);
  }
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  CheckLayerNormShape(*input, *weight, *bias);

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

  constexpr int BLOCK_SIZE = kNormThreads;
  int threads_per_block = BLOCK_SIZE;
  int num_blocks = batch_size * max_seqlen;

  if (!num_blocks || !embed_dim) {
    if (num_blocks) {
      // Empty feature reductions have undefined mean and variance.
      mean->Fill(std::numeric_limits<float>::quiet_NaN());
      rstd->Fill(std::numeric_limits<float>::quiet_NaN());
    }
    return {output, mean, rstd};
  }

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        RunLayerNorm<T, T, T>(
            [&](auto x, auto w, auto b) {
              LayerNormForwardKernel<BLOCK_SIZE>
                  <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                      x, w, b, static_cast<float *>(mean->DataPtr()),
                      static_cast<float *>(rstd->DataPtr()),
                      static_cast<T *>(output->DataPtr()), eps, embed_dim);
            },
            weight->Dims().size() == 1 && bias->Dims().size() == 1, input,
            weight, bias);
      },
      "CUDA LayerNormForward");

  return {output, mean, rstd};
}

template <int BLOCK_SIZE, typename Read, typename Stat, typename T>
__global__ void LayerNormInputGradKernel(Read input, Read grad_output,
                                         Stat mean, Stat rstd, Read weight,
                                         T *__restrict__ grad_input,
                                         int embed_dim) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  int tid = threadIdx.x;
  int token_idx = blockIdx.x;

  const int64_t base = static_cast<int64_t>(token_idx) * embed_dim;

  float mean_val = mean[token_idx];
  float rstd_val = rstd[token_idx];

  float dnorm_mean = 0.f;
  float dnorm_norm_mean = 0.f;

  for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float dnorm = common::cuda::Cast<float>(weight[i]) *
                  common::cuda::Cast<float>(
                      LayerFeature(grad_output, token_idx, i, embed_dim));
    float norm = (common::cuda::Cast<float>(
                      LayerFeature(input, token_idx, i, embed_dim)) -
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
                      LayerFeature(input, token_idx, i, embed_dim)) -
                  mean_val) *
                 rstd_val;
    float grad_output_val = common::cuda::Cast<float>(
        LayerFeature(grad_output, token_idx, i, embed_dim));

    grad_input[base + i] = common::cuda::Cast<T>(
        (common::cuda::Cast<float>(weight[i]) * grad_output_val - shared_mean -
         norm * shared_norm) *
        rstd_val);
  }
}

namespace {
template <typename Read, typename Stat>
struct LayerParamReader {
  static constexpr bool kWeight = true;
  Read input, dy;
  Stat mean, rstd;

  __device__ float Gradient(int row, int col, int width) const {
    return common::cuda::Cast<float>(LayerFeature(dy, row, col, width));
  }
  __device__ float Normalized(int row, int col, int width) const {
    return (common::cuda::Cast<float>(LayerFeature(input, row, col, width)) -
            mean[row]) *
           rstd[row];
  }
};
}  // namespace
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormBackward(const std::shared_ptr<Tensor> &input,
                  const std::shared_ptr<Tensor> &weight,
                  const std::shared_ptr<Tensor> &bias,
                  const std::shared_ptr<Tensor> &mean,
                  const std::shared_ptr<Tensor> &rstd,
                  const std::shared_ptr<Tensor> &grad_output) {
  CheckLayerNormShape(*input, *weight, *bias);

  const int batch_size = input->Dims()[0];
  const int max_seqlen = input->Dims()[1];
  const int embed_dim = input->Dims()[2];
  const int64_t num_tokens = static_cast<int64_t>(batch_size) * max_seqlen;

  CHECK_EQ(grad_output->NumElements(), input->NumElements());
  CHECK_EQ(mean->NumElements(), num_tokens);
  CHECK_EQ(rstd->NumElements(), num_tokens);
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

  constexpr int BLOCK_SIZE = kNormThreads;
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
  if (weight->NumElements() > embed_dim) {
    grad_weight->Fill(0);
  }
  if (bias->NumElements() > embed_dim) {
    grad_bias->Fill(0);
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        RunLayerNorm<T, T, float, float, T>(
            [&](auto x, auto dy, auto avg, auto inv, auto w) {
              LayerNormInputGradKernel<BLOCK_SIZE>
                  <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                      x, dy, avg, inv, w,
                      static_cast<T *>(grad_input->DataPtr()), embed_dim);
              ParameterGradKernel<T><<<ParameterBlocks(embed_dim),
                                       kParamThreads, 0, cuda_stream>>>(
                  LayerParamReader<decltype(x), decltype(avg)>{x, dy, avg, inv},
                  static_cast<T *>(grad_weight->DataPtr()),
                  static_cast<T *>(grad_bias->DataPtr()), num_tokens,
                  embed_dim);
            },
            grad_output->Dims() == input->Dims() &&
                weight->Dims().size() == 1 && mean->Dims().size() == 2 &&
                rstd->Dims().size() == 2,
            input, grad_output, mean, rstd, weight);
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
