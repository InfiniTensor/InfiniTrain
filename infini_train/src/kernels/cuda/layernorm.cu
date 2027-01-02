#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {

void RecordNative(const char *op, const Tensor &layout_source) {
  auto &feedback = feedback::StrideFeedback::Instance();
  if (!feedback.enabled()) {
    return;
  }
  feedback.Record(op, feedback::StrideSupport::kNative,
                  "native strided layernorm",
                  feedback::DescribeLayout(layout_source));
}

}  // namespace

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

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormForwardStridedKernel(
    const T *input, const T *weight, const T *bias, float *mean_out,
    float *rstd_out, T *output, float eps, int embed_dim, int64_t batch_stride,
    int64_t seq_stride, int64_t embed_stride, int64_t weight_stride,
    int64_t bias_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int64_t b = blockIdx.x;
  const int64_t t = blockIdx.y;
  const int64_t token_idx = b * gridDim.y + t;
  const int64_t in_base = b * batch_stride + t * seq_stride;
  const T *x = input + in_base;
  T *y = output + token_idx * embed_dim;

  float sum = 0.0f;
  float sqsum = 0.0f;
  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    const float val = common::cuda::Cast<float>(x[i * embed_stride]);
    sum += val;
    sqsum += val * val;
  }
  const float total_sum = BlockReduce(temp_storage_mean).Sum(sum);
  const float total_sqsum = BlockReduce(temp_storage_rstd).Sum(sqsum);
  if (threadIdx.x == 0) {
    const float mean = total_sum / embed_dim;
    const float var = total_sqsum / embed_dim - mean * mean;
    const float rstd = rsqrtf(var + eps);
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
    const float norm =
        (common::cuda::Cast<float>(x[i * embed_stride]) - shared_mean) *
        shared_rstd;
    const float w = common::cuda::Cast<float>(weight[i * weight_stride]);
    const float b = common::cuda::Cast<float>(bias[i * bias_stride]);
    y[i] = common::cuda::Cast<T>(norm * w + b);
  }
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

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormInputGradStridedKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    const T *__restrict__ weight, T *__restrict__ grad_input, int embed_dim,
    int64_t batch_stride, int64_t seq_stride, int64_t embed_stride,
    int64_t go_batch_stride, int64_t go_seq_stride, int64_t go_embed_stride,
    int64_t weight_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  const int64_t b = blockIdx.x;
  const int64_t t = blockIdx.y;
  const int64_t token_idx = b * gridDim.y + t;
  const T *input_ptr = input + b * batch_stride + t * seq_stride;
  const T *grad_output_ptr =
      grad_output + b * go_batch_stride + t * go_seq_stride;
  T *grad_input_ptr = grad_input + token_idx * embed_dim;

  const float mean_val = mean[token_idx];
  const float rstd_val = rstd[token_idx];

  float dnorm_mean = 0.0f;
  float dnorm_norm_mean = 0.0f;
  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    const float dnorm =
        common::cuda::Cast<float>(weight[i * weight_stride]) *
        common::cuda::Cast<float>(grad_output_ptr[i * go_embed_stride]);
    const float norm =
        (common::cuda::Cast<float>(input_ptr[i * embed_stride]) - mean_val) *
        rstd_val;
    dnorm_mean += dnorm;
    dnorm_norm_mean += dnorm * norm;
  }
  dnorm_mean = BlockReduce(temp_storage_mean).Sum(dnorm_mean);
  dnorm_norm_mean = BlockReduce(temp_storage_norm).Sum(dnorm_norm_mean);
  if (threadIdx.x == 0) {
    shared_mean = dnorm_mean / embed_dim;
    shared_norm = dnorm_norm_mean / embed_dim;
  }
  __syncthreads();

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    const float norm =
        (common::cuda::Cast<float>(input_ptr[i * embed_stride]) - mean_val) *
        rstd_val;
    const float grad_output_val =
        common::cuda::Cast<float>(grad_output_ptr[i * go_embed_stride]);
    grad_input_ptr[i] = common::cuda::Cast<T>(
        (common::cuda::Cast<float>(weight[i * weight_stride]) *
             grad_output_val -
         shared_mean - norm * shared_norm) *
        rstd_val);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormParameterGradStridedKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    T *__restrict__ grad_weight, T *__restrict__ grad_bias, int64_t num_tokens,
    int embed_dim, int64_t batch_stride, int64_t seq_stride,
    int64_t embed_stride, int64_t go_batch_stride, int64_t go_seq_stride,
    int64_t go_embed_stride, int seq_len) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_weight;
  __shared__ typename BlockReduce::TempStorage temp_storage_bias;

  const int feature_idx = blockIdx.x;
  float grad_weight_sum = 0.0f;
  float grad_bias_sum = 0.0f;
  for (int64_t token_idx = threadIdx.x; token_idx < num_tokens;
       token_idx += BLOCK_SIZE) {
    const int64_t b = token_idx / seq_len;
    const int64_t t = token_idx % seq_len;
    const int64_t input_offset =
        b * batch_stride + t * seq_stride + feature_idx * embed_stride;
    const int64_t go_offset =
        b * go_batch_stride + t * go_seq_stride + feature_idx * go_embed_stride;
    const float grad_output_val =
        common::cuda::Cast<float>(grad_output[go_offset]);
    const float norm =
        (common::cuda::Cast<float>(input[input_offset]) - mean[token_idx]) *
        rstd[token_idx];
    grad_weight_sum += grad_output_val * norm;
    grad_bias_sum += grad_output_val;
  }
  const float grad_weight_reduced =
      BlockReduce(temp_storage_weight).Sum(grad_weight_sum);
  const float grad_bias_reduced =
      BlockReduce(temp_storage_bias).Sum(grad_bias_sum);
  if (threadIdx.x == 0) {
    grad_weight[feature_idx] = common::cuda::Cast<T>(grad_weight_reduced);
    grad_bias[feature_idx] = common::cuda::Cast<T>(grad_bias_reduced);
  }
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
LayerNormForward(const std::shared_ptr<Tensor> &input,
                 const std::shared_ptr<Tensor> &weight,
                 const std::shared_ptr<Tensor> &bias, const float eps) {
  CHECK_EQ(input->Dims().size(), 3);
  CHECK_EQ(weight->Dims().size(), 1);
  CHECK_EQ(bias->Dims().size(), 1);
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

  constexpr int BLOCK_SIZE = 256;
  const int threads_per_block = BLOCK_SIZE;
  const int num_blocks = batch_size * max_seqlen;
  const bool contiguous_layout =
      input->IsContiguous() && weight->IsContiguous() && bias->IsContiguous();
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int64_t in0 = input->Strides()[0];
  const int64_t in1 = input->Strides()[1];
  const int64_t in2 = input->Strides()[2];
  const int64_t w0 = weight->Strides()[0];
  const int64_t b0 = bias->Strides()[0];
  const dim3 strided_grid(batch_size, max_seqlen);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (contiguous_layout) {
          LayerNormForwardKernel<BLOCK_SIZE>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<const T *>(bias->DataPtr()),
                  static_cast<float *>(mean->DataPtr()),
                  static_cast<float *>(rstd->DataPtr()),
                  static_cast<T *>(output->DataPtr()), eps, embed_dim);
        } else {
          LayerNormForwardStridedKernel<BLOCK_SIZE>
              <<<strided_grid, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<const T *>(bias->DataPtr()),
                  static_cast<float *>(mean->DataPtr()),
                  static_cast<float *>(rstd->DataPtr()),
                  static_cast<T *>(output->DataPtr()), eps, embed_dim, in0, in1,
                  in2, w0, b0);
        }
      },
      "CUDA LayerNormForward");
  RecordNative("LayerNormForward", *input);
  return {output, mean, rstd};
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
  CHECK_EQ(weight->Dims().size(), 1);
  CHECK_EQ(bias->Dims().size(), 1);
  CHECK_LE(input->Dims()[2], weight->Dims()[0]);
  CHECK_LE(input->Dims()[2], bias->Dims()[0]);
  CHECK_NE(mean, nullptr);
  CHECK_NE(rstd, nullptr);

  const int batch_size = static_cast<int>(input->Dims()[0]);
  const int max_seqlen = static_cast<int>(input->Dims()[1]);
  const int embed_dim = static_cast<int>(input->Dims()[2]);
  const int64_t num_tokens = static_cast<int64_t>(batch_size) * max_seqlen;

  auto dtype = input->Dtype();
  CHECK(dtype == weight->Dtype() && dtype == bias->Dtype() &&
        dtype == grad_output->Dtype() && mean->Dtype() == DataType::kFLOAT32 &&
        rstd->Dtype() == DataType::kFLOAT32);
  if (!(input->IsContiguous() && weight->IsContiguous() &&
        bias->IsContiguous() && mean->IsContiguous() && rstd->IsContiguous() &&
        grad_output->IsContiguous())) {
    CHECK(mean->IsContiguous() && rstd->IsContiguous())
        << "LayerNormBackward strided path expects contiguous mean/rstd";
  }

  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), dtype, grad_output->GetDevice());
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), dtype, grad_output->GetDevice());
  auto grad_bias =
      std::make_shared<Tensor>(bias->Dims(), dtype, grad_output->GetDevice());

  constexpr int BLOCK_SIZE = 256;
  const int threads_per_block = BLOCK_SIZE;
  const int num_blocks = batch_size * max_seqlen;
  const bool contiguous_layout =
      input->IsContiguous() && weight->IsContiguous() && bias->IsContiguous() &&
      mean->IsContiguous() && rstd->IsContiguous() &&
      grad_output->IsContiguous();
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int64_t in0 = input->Strides()[0];
  const int64_t in1 = input->Strides()[1];
  const int64_t in2 = input->Strides()[2];
  const int64_t go0 = grad_output->Strides()[0];
  const int64_t go1 = grad_output->Strides()[1];
  const int64_t go2 = grad_output->Strides()[2];
  const int64_t w0 = weight->Strides()[0];
  const dim3 strided_grid(batch_size, max_seqlen);

  grad_weight->Fill(0);
  grad_bias->Fill(0);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (contiguous_layout) {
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
                  static_cast<T *>(grad_bias->DataPtr()), num_tokens,
                  embed_dim);
        } else {
          LayerNormInputGradStridedKernel<BLOCK_SIZE>
              <<<strided_grid, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), embed_dim, in0, in1,
                  in2, go0, go1, go2, w0);
          LayerNormParameterGradStridedKernel<BLOCK_SIZE>
              <<<embed_dim, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(mean->DataPtr()),
                  static_cast<const float *>(rstd->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()),
                  static_cast<T *>(grad_bias->DataPtr()), num_tokens, embed_dim,
                  in0, in1, in2, go0, go1, go2, max_seqlen);
        }
      },
      "CUDA LayerNormBackward");
  RecordNative("LayerNormBackward", *input);
  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormBackward)

#undef REGISTER_CUDA_LAYERNORM_KERNEL
