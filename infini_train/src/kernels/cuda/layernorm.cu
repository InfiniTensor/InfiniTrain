#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <cub/block/block_reduce.cuh>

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
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/kernels/cuda/common/normalization_rows.cuh"

namespace infini_train::kernels::cuda {
namespace {

void CheckLayerNormInputs(const Tensor &input, const Tensor &weight,
                          const Tensor &bias) {
  if (!IsFloatingPointDType(input.Dtype()) || input.Dtype() != weight.Dtype() ||
      input.Dtype() != bias.Dtype() ||
      input.GetDevice() != weight.GetDevice() ||
      input.GetDevice() != bias.GetDevice() || !input.GetDevice().IsCUDA()) {
    throw std::invalid_argument(
        "CUDA LayerNorm requires one floating dtype and device");
  }
  if (input.Dims().size() != 3 || weight.Dims().size() != 1 ||
      bias.Dims().size() != 1 || input.Dims()[2] > weight.Dims()[0] ||
      input.Dims()[2] > bias.Dims()[0]) {
    throw std::invalid_argument(
        "CUDA LayerNorm requires [B, S, C] input and parameters covering C");
  }
}

}  // namespace

template <int BLOCK_SIZE, bool strided, typename T>
__global__ void LayerNormForwardKernel(const T *input, const T *weight,
                                       const T *bias, float *mean_out,
                                       float *rstd_out, T *output, float eps,
                                       int64_t embed_dim, RowLayout rows,
                                       int64_t ws, int64_t bs) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage sum_storage;
  __shared__ typename BlockReduce::TempStorage square_storage;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;
  __shared__ bool recenter;

  const int64_t token_idx = blockIdx.x;
  const T *x = input + (strided ? rows.Base(token_idx) : token_idx * embed_dim);
  T *y = output + token_idx * embed_dim;

  const int64_t step = strided ? rows.channel_stride : 1;
  float sum = 0.0f;
  float sqsum = 0.0f;
  for (int64_t i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    const float value = common::cuda::Cast<float>(x[i * step]);
    sum += value;
    sqsum += value * value;
  }
  const float total_sum = BlockReduce(sum_storage).Sum(sum);
  const float total_sqsum = BlockReduce(square_storage).Sum(sqsum);
  if (threadIdx.x == 0) {
    const float mean = total_sum / embed_dim;
    const float second_moment = total_sqsum / embed_dim;
    const float variance = second_moment - mean * mean;
    // Preserve the single-pass reduction for well-conditioned rows. If
    // subtraction would lose four or more bits, sum centered squares instead.
    recenter = variance <= second_moment / 16.0f;
    shared_mean = mean;
    if (mean_out) mean_out[token_idx] = mean;
    if (!recenter) {
      shared_rstd = rsqrtf(variance + eps);
      if (rstd_out) rstd_out[token_idx] = shared_rstd;
    }
  }
  __syncthreads();

  if (recenter) {
    float centered_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
      const float delta = common::cuda::Cast<float>(x[i * step]) - shared_mean;
      centered_sum += delta * delta;
    }
    const float total = BlockReduce(square_storage).Sum(centered_sum);
    if (threadIdx.x == 0) {
      shared_rstd = rsqrtf(total / embed_dim + eps);
      if (rstd_out) rstd_out[token_idx] = shared_rstd;
    }
    __syncthreads();
  }

  for (int64_t i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    const float norm =
        (common::cuda::Cast<float>(x[i * step]) - shared_mean) * shared_rstd;
    y[i] =
        common::cuda::Cast<T>(norm * common::cuda::Cast<float>(weight[i * ws]) +
                              common::cuda::Cast<float>(bias[i * bs]));
  }
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  CheckLayerNormInputs(*input, *weight, *bias);

  const int64_t batch_size = input->Dims()[0];
  const int64_t max_seqlen = input->Dims()[1];
  const int64_t embed_dim = input->Dims()[2];
  const int64_t num_tokens =
      CheckedMulInt64(batch_size, max_seqlen, "CUDA LayerNorm num_tokens");
  const int num_blocks = CheckedInt32(num_tokens, "CUDA LayerNorm num_blocks");
  const int embed_blocks = CheckedInt32(embed_dim, "CUDA LayerNorm embed_dim");

  auto dtype = input->Dtype();

  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  auto mean =
      std::make_shared<Tensor>(std::vector<int64_t>{batch_size, max_seqlen},
                               DataType::kFLOAT32, input->GetDevice());
  auto rstd =
      std::make_shared<Tensor>(std::vector<int64_t>{batch_size, max_seqlen},
                               DataType::kFLOAT32, input->GetDevice());

  if (!mean->NumElements()) return {output, mean, rstd};
  if (!embed_blocks) {
    mean->Fill(std::numeric_limits<float>::quiet_NaN());
    rstd->Fill(std::numeric_limits<float>::quiet_NaN());
    return {output, mean, rstd};
  }

  constexpr int BLOCK_SIZE = 256;
  int threads_per_block = BLOCK_SIZE;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        auto launch = [&]<bool strided>() {
          LayerNormForwardKernel<BLOCK_SIZE, strided>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<const T *>(bias->DataPtr()),
                  static_cast<float *>(mean->DataPtr()),
                  static_cast<float *>(rstd->DataPtr()),
                  static_cast<T *>(output->DataPtr()), eps, embed_dim,
                  Rows(*input), weight->Strides()[0], bias->Strides()[0]);
          CUDA_CHECK(cudaGetLastError());
        };
        if (input->IsContiguous())
          launch.template operator()<false>();
        else
          launch.template operator()<true>();
      },
      "CUDA LayerNormForward");

  return {output, mean, rstd};
}

template <int BLOCK_SIZE, bool strided, typename T>
__global__ void LayerNormInputGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    const T *__restrict__ weight, T *__restrict__ grad_input, int64_t embed_dim,
    RowLayout rows, RowLayout grad_rows, RowLayout mean_rows,
    RowLayout rstd_rows, int64_t ws) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  int tid = threadIdx.x;
  int64_t token_idx = blockIdx.x;

  const T *input_ptr =
      input + (strided ? rows.Base(token_idx) : token_idx * embed_dim);
  const T *grad_output_ptr = grad_output + (strided ? grad_rows.Base(token_idx)
                                                    : token_idx * embed_dim);
  T *grad_input_ptr = grad_input + token_idx * embed_dim;

  float mean_val = mean[strided ? mean_rows.Base(token_idx) : token_idx];
  float rstd_val = rstd[strided ? rstd_rows.Base(token_idx) : token_idx];

  float dnorm_mean = 0.f;
  float dnorm_norm_mean = 0.f;

  for (int64_t i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float dnorm =
        common::cuda::Cast<float>(weight[strided ? i * ws : i]) *
        common::cuda::Cast<float>(
            grad_output_ptr[strided ? i * grad_rows.channel_stride : i]);
    float norm = (common::cuda::Cast<float>(
                      input_ptr[strided ? i * rows.channel_stride : i]) -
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

  for (int64_t i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float norm = (common::cuda::Cast<float>(
                      input_ptr[strided ? i * rows.channel_stride : i]) -
                  mean_val) *
                 rstd_val;
    float grad_output_val = common::cuda::Cast<float>(
        grad_output_ptr[strided ? i * grad_rows.channel_stride : i]);

    grad_input_ptr[i] = common::cuda::Cast<T>(
        (common::cuda::Cast<float>(weight[strided ? i * ws : i]) *
             grad_output_val -
         shared_mean - norm * shared_norm) *
        rstd_val);
  }
}

template <int BLOCK_SIZE, bool strided, typename T>
__global__ void LayerNormParameterGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    T *__restrict__ grad_weight, T *__restrict__ grad_bias, int64_t num_tokens,
    int64_t embed_dim, RowLayout rows, RowLayout grad_rows, RowLayout mean_rows,
    RowLayout rstd_rows) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_weight;
  __shared__ typename BlockReduce::TempStorage temp_storage_bias;

  int64_t feature_idx = blockIdx.x;
  float grad_weight_sum = 0.0f;
  float grad_bias_sum = 0.0f;

  for (int64_t token_idx = threadIdx.x; token_idx < num_tokens;
       token_idx += BLOCK_SIZE) {
    int64_t offset = token_idx * embed_dim + feature_idx;
    float grad_output_val = common::cuda::Cast<float>(
        grad_output[strided ? grad_rows.Base(token_idx) +
                                  feature_idx * grad_rows.channel_stride
                            : offset]);
    float norm = (common::cuda::Cast<float>(
                      input[strided ? rows.Base(token_idx) +
                                          feature_idx * rows.channel_stride
                                    : offset]) -
                  mean[strided ? mean_rows.Base(token_idx) : token_idx]) *
                 rstd[strided ? rstd_rows.Base(token_idx) : token_idx];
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
  CheckLayerNormInputs(*input, *weight, *bias);

  const int64_t batch_size = input->Dims()[0];
  const int64_t max_seqlen = input->Dims()[1];
  const int64_t embed_dim = input->Dims()[2];
  const int64_t num_tokens =
      CheckedMulInt64(batch_size, max_seqlen, "CUDA LayerNorm num_tokens");
  const int num_blocks = CheckedInt32(num_tokens, "CUDA LayerNorm num_blocks");
  const int embed_blocks = CheckedInt32(embed_dim, "CUDA LayerNorm embed_dim");

  auto dtype = input->Dtype();
  if (grad_output->Dtype() != dtype || mean->Dtype() != DataType::kFLOAT32 ||
      rstd->Dtype() != DataType::kFLOAT32 ||
      grad_output->GetDevice() != input->GetDevice() ||
      mean->GetDevice() != input->GetDevice() ||
      rstd->GetDevice() != input->GetDevice() ||
      grad_output->Dims() != input->Dims() || mean->Dims().size() != 2 ||
      mean->Dims()[0] != batch_size || mean->Dims()[1] != max_seqlen ||
      rstd->Dims() != mean->Dims()) {
    throw std::invalid_argument(
        "Invalid CUDA LayerNorm gradient or statistics");
  }

  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), dtype, grad_output->GetDevice());
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), dtype, grad_output->GetDevice());
  auto grad_bias =
      std::make_shared<Tensor>(bias->Dims(), dtype, grad_output->GetDevice());

  if (!input->NumElements()) {
    grad_weight->Fill(0.f);
    grad_bias->Fill(0.f);
    return {grad_input, grad_weight, grad_bias};
  }
  if (weight->NumElements() != static_cast<size_t>(embed_dim))
    grad_weight->Fill(0.f);
  if (bias->NumElements() != static_cast<size_t>(embed_dim))
    grad_bias->Fill(0.f);
  constexpr int BLOCK_SIZE = 256;
  int threads_per_block = BLOCK_SIZE;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        auto launch = [&]<bool strided>() {
          LayerNormInputGradKernel<BLOCK_SIZE, strided>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), embed_dim,
                  Rows(*input), Rows(*grad_output), Rows(*mean), Rows(*rstd),
                  weight->Strides()[0]);
          CUDA_CHECK(cudaGetLastError());
          LayerNormParameterGradKernel<BLOCK_SIZE, strided>
              <<<embed_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()),
                  static_cast<T *>(grad_bias->DataPtr()), num_tokens, embed_dim,
                  Rows(*input), Rows(*grad_output), Rows(*mean), Rows(*rstd));
          CUDA_CHECK(cudaGetLastError());
        };
        if (input->IsContiguous() && weight->IsContiguous() &&
            grad_output->IsContiguous() && mean->IsContiguous() &&
            rstd->IsContiguous())
          launch.template operator()<false>();
        else
          launch.template operator()<true>();
      },
      "CUDA LayerNormBackward");

  return {grad_input, grad_weight, grad_bias};
}

#define REGISTER_CUDA_LAYERNORM_KERNEL(kernel_name)         \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name,             \
      infini_train::DtypeCapabilities(                      \
          true, infini_train::AllowedDtypes<INFINI_ALL_FLOATING_TYPES>()))

REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormBackward)

#undef REGISTER_CUDA_LAYERNORM_KERNEL

}  // namespace infini_train::kernels::cuda
