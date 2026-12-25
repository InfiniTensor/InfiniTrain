#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm_layout.cuh"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"
#include "infini_train/src/kernels/layernorm_layout.h"

namespace infini_train::kernels::cuda {

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormForwardKernel(const T *input, const T *weight,
                                       const T *bias, float *mean_out,
                                       float *rstd_out, T *output, float eps,
                                       int embed_dim,
                                       StridedIndex input_layout) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int token_idx = blockIdx.x;
  const auto row_start = static_cast<size_t>(token_idx) * embed_dim;
  const T *x = input + input_layout.Offset(row_start);
  const auto feature_stride =
      input_layout.rank ? input_layout.strides[input_layout.rank - 1] : 1;
  T *y = output + row_start;

  float sum = 0.0f;
  float sqsum = 0.0f;

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float val = common::cuda::Cast<float>(x[i * feature_stride]);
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
    float norm =
        (common::cuda::Cast<float>(x[i * feature_stride]) - shared_mean) *
        shared_rstd;
    y[i] = common::cuda::Cast<T>(norm * common::cuda::Cast<float>(weight[i]) +
                                 common::cuda::Cast<float>(bias[i]));
  }
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  const int embed_dim = GemmDimension(LayerNormWidth(*input, *weight, *bias));
  const auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  const std::vector<int64_t> rows(input->Dims().begin(),
                                  input->Dims().end() - 1);
  auto mean =
      std::make_shared<Tensor>(rows, DataType::kFLOAT32, input->GetDevice());
  auto rstd =
      std::make_shared<Tensor>(rows, DataType::kFLOAT32, input->GetDevice());
  if (output->NumElements() == 0) {
    mean->Fill(0);
    rstd->Fill(0);
    return {output, mean, rstd};
  }
  constexpr int BLOCK_SIZE = 256;
  const int num_blocks = GemmDimension(mean->NumElements());
  const auto input_layout = MakeStridedIndex(*input);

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
            <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(weight->DataPtr()),
                static_cast<const T *>(bias->DataPtr()),
                static_cast<float *>(mean->DataPtr()),
                static_cast<float *>(rstd->DataPtr()),
                static_cast<T *>(output->DataPtr()), eps, embed_dim,
                input_layout);
      },
      "CUDA LayerNormForward");

  return {output, mean, rstd};
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormInputGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    const T *__restrict__ weight, T *__restrict__ grad_input, int embed_dim,
    StridedIndex input_layout, StridedIndex grad_layout) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  int tid = threadIdx.x;
  int token_idx = blockIdx.x;

  const auto row_start = static_cast<size_t>(token_idx) * embed_dim;
  const T *input_ptr = input + input_layout.Offset(row_start);
  const T *grad_output_ptr = grad_output + grad_layout.Offset(row_start);
  const auto input_stride =
      input_layout.rank ? input_layout.strides[input_layout.rank - 1] : 1;
  const auto grad_stride =
      grad_layout.rank ? grad_layout.strides[grad_layout.rank - 1] : 1;
  T *grad_input_ptr = grad_input + row_start;

  float mean_val = mean[token_idx];
  float rstd_val = rstd[token_idx];

  float dnorm_mean = 0.f;
  float dnorm_norm_mean = 0.f;

  for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float dnorm = common::cuda::Cast<float>(weight[i]) *
                  common::cuda::Cast<float>(grad_output_ptr[i * grad_stride]);
    float norm =
        (common::cuda::Cast<float>(input_ptr[i * input_stride]) - mean_val) *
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
    float norm =
        (common::cuda::Cast<float>(input_ptr[i * input_stride]) - mean_val) *
        rstd_val;
    float grad_output_val =
        common::cuda::Cast<float>(grad_output_ptr[i * grad_stride]);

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
    int embed_dim, StridedIndex input_layout, StridedIndex grad_layout) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_weight;
  __shared__ typename BlockReduce::TempStorage temp_storage_bias;

  int feature_idx = blockIdx.x;
  float grad_weight_sum = 0.0f;
  float grad_bias_sum = 0.0f;

  for (int64_t token_idx = threadIdx.x; token_idx < num_tokens;
       token_idx += BLOCK_SIZE) {
    int64_t offset = token_idx * embed_dim + feature_idx;
    float grad_output_val =
        common::cuda::Cast<float>(grad_output[grad_layout.Offset(offset)]);
    float norm =
        (common::cuda::Cast<float>(input[input_layout.Offset(offset)]) -
         mean[token_idx]) *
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
  const int embed_dim = GemmDimension(LayerNormWidth(*input, *weight, *bias));
  const int64_t num_tokens = mean->NumElements();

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

  if (grad_input->NumElements() == 0) {
    grad_weight->Fill(0);
    grad_bias->Fill(0);
    return {grad_input, grad_weight, grad_bias};
  }
  constexpr int BLOCK_SIZE = 256;
  const int num_blocks = GemmDimension(num_tokens);
  const auto input_layout = MakeStridedIndex(*input);
  const auto grad_layout = MakeStridedIndex(*grad_output);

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
            <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const float *>(mean->DataPtr()),
                static_cast<const float *>(rstd->DataPtr()),
                static_cast<const T *>(weight->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), embed_dim,
                input_layout, grad_layout);
        LayerNormParameterGradKernel<BLOCK_SIZE>
            <<<embed_dim, BLOCK_SIZE, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const float *>(mean->DataPtr()),
                static_cast<const float *>(rstd->DataPtr()),
                static_cast<T *>(grad_weight->DataPtr()),
                static_cast<T *>(grad_bias->DataPtr()), num_tokens, embed_dim,
                input_layout, grad_layout);
      },
      "CUDA LayerNormBackward");

  return {grad_input, grad_weight, grad_bias};
}

REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, LayerNormForward,
                            LayerNormForward, OperandLayout::kStrided)
REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, LayerNormBackward,
                            LayerNormBackward, OperandLayout::kStrided,
                            OperandLayout::kContiguous,
                            OperandLayout::kContiguous,
                            OperandLayout::kContiguous,
                            OperandLayout::kContiguous, OperandLayout::kStrided)

}  // namespace infini_train::kernels::cuda
