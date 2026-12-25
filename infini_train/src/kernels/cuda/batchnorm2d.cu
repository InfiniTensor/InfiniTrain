// CUDA kernel for BatchNorm2d: NCHW layout, FP32.
// Forward (training): normalize with batch stats, update running_mean/var.
// Forward (eval): normalize with running_mean/var.
// Backward: standard BN gradient computation.
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

static cudaStream_t GetStream(const Device &device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

// ---------------------------------------------------------------------------
// Forward (training): one block per channel
// ---------------------------------------------------------------------------
__global__ void BNForwardTrainKernel(const float *input, const float *weight,
                                     const float *bias, float *output,
                                     float *mean_out, float *rstd_out,
                                     float *running_mean, float *running_var,
                                     int N, int C, int H, int W, float eps,
                                     float momentum) {
  int c = blockIdx.x;
  if (c >= C) return;
  int spatial = N * H * W;

  // mean
  __shared__ float ssum[256];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < spatial; i += blockDim.x) {
    int n = i / (H * W), hw = i % (H * W);
    sum += input[n * C * H * W + c * H * W + hw];
  }
  ssum[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
    __syncthreads();
  }
  __shared__ float mean_val;
  if (threadIdx.x == 0) {
    mean_val = ssum[0] / spatial;
    mean_out[c] = mean_val;
  }
  __syncthreads();

  // var
  float var_sum = 0.0f;
  for (int i = threadIdx.x; i < spatial; i += blockDim.x) {
    int n = i / (H * W), hw = i % (H * W);
    float d = input[n * C * H * W + c * H * W + hw] - mean_val;
    var_sum += d * d;
  }
  ssum[threadIdx.x] = var_sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
    __syncthreads();
  }
  __shared__ float rstd_val;
  if (threadIdx.x == 0) {
    float var_val = ssum[0] / spatial;
    rstd_val = rsqrtf(var_val + eps);
    rstd_out[c] = rstd_val;
    running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean_val;
    float unbiased = var_val * spatial / (spatial - 1);
    running_var[c] = (1.0f - momentum) * running_var[c] + momentum * unbiased;
  }
  __syncthreads();

  // normalize
  float w = weight[c], b = bias[c];
  for (int i = threadIdx.x; i < spatial; i += blockDim.x) {
    int n = i / (H * W), hw = i % (H * W);
    int idx = n * C * H * W + c * H * W + hw;
    output[idx] = (input[idx] - mean_val) * rstd_val * w + b;
  }
}

// ---------------------------------------------------------------------------
// Forward (eval)
// ---------------------------------------------------------------------------
__global__ void BNForwardEvalKernel(const float *input, const float *weight,
                                    const float *bias,
                                    const float *running_mean,
                                    const float *running_var, float *output,
                                    int N, int C, int H, int W, float eps) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * C * H * W;
  if (idx >= total) return;
  int c = (idx / (H * W)) % C;
  float rstd = rsqrtf(running_var[c] + eps);
  output[idx] = (input[idx] - running_mean[c]) * rstd * weight[c] + bias[c];
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2dForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var, float eps, float momentum,
    bool training) {
  const auto &dims = input->Dims();
  int N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto mean = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                       DataType::kFLOAT32, device);
  auto rstd = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                       DataType::kFLOAT32, device);
  auto stream = GetStream(device);
  int threads = 256;

  if (training) {
    BNForwardTrainKernel<<<C, threads, 0, stream>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(weight->DataPtr()),
        static_cast<const float *>(bias->DataPtr()),
        static_cast<float *>(output->DataPtr()),
        static_cast<float *>(mean->DataPtr()),
        static_cast<float *>(rstd->DataPtr()),
        static_cast<float *>(running_mean->DataPtr()),
        static_cast<float *>(running_var->DataPtr()), N, C, H, W, eps,
        momentum);
  } else {
    int total = N * C * H * W;
    int blocks = (total + threads - 1) / threads;
    BNForwardEvalKernel<<<blocks, threads, 0, stream>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(weight->DataPtr()),
        static_cast<const float *>(bias->DataPtr()),
        static_cast<const float *>(running_mean->DataPtr()),
        static_cast<const float *>(running_var->DataPtr()),
        static_cast<float *>(output->DataPtr()), N, C, H, W, eps);
  }
  CUDA_CHECK(cudaGetLastError());
  return {output, mean, rstd};
}

// ---------------------------------------------------------------------------
// BackwardInput: one block per channel
// grad_input = w * rstd/N * (N*grad_out - sum(grad_out) - x_hat * sum(grad_out
// * x_hat))
// ---------------------------------------------------------------------------
__global__ void BNBackwardInputKernel(const float *grad_output,
                                      const float *input, const float *weight,
                                      const float *mean, const float *rstd,
                                      float *grad_input, int N, int C, int H,
                                      int W, float eps, bool training) {
  int c = blockIdx.x;
  if (c >= C) return;
  int spatial = N * H * W;
  float w = weight[c];
  float m = mean[c];
  float r = training ? rstd[c] : rsqrtf(rstd[c] + eps);

  __shared__ float ssum[256];

  // sum(grad_output) = grad_bias
  float gb = 0.0f;
  for (int i = threadIdx.x; i < spatial; i += blockDim.x) {
    int n = i / (H * W), hw = i % (H * W);
    gb += grad_output[n * C * H * W + c * H * W + hw];
  }
  ssum[threadIdx.x] = gb;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
    __syncthreads();
  }
  __shared__ float grad_bias_val;
  if (threadIdx.x == 0) grad_bias_val = ssum[0];
  __syncthreads();

  // sum(grad_output * x_hat) = grad_weight
  float gw = 0.0f;
  for (int i = threadIdx.x; i < spatial; i += blockDim.x) {
    int n = i / (H * W), hw = i % (H * W);
    int idx = n * C * H * W + c * H * W + hw;
    float x_hat = (input[idx] - m) * r;
    gw += grad_output[idx] * x_hat;
  }
  ssum[threadIdx.x] = gw;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
    __syncthreads();
  }
  __shared__ float grad_weight_val;
  if (threadIdx.x == 0) grad_weight_val = ssum[0];
  __syncthreads();

  // grad_input
  // In eval mode mean/running_var are constants, so only the direct term
  // survives: dx = grad_output * weight * rstd_eval (same as the CPU kernel).
  float inv_N = 1.0f / spatial;
  for (int i = threadIdx.x; i < spatial; i += blockDim.x) {
    int n = i / (H * W), hw = i % (H * W);
    int idx = n * C * H * W + c * H * W + hw;
    float go = grad_output[idx];
    if (training) {
      float x_hat = (input[idx] - m) * r;
      grad_input[idx] =
          w * r * inv_N *
          (spatial * go - grad_bias_val - x_hat * grad_weight_val);
    } else {
      grad_input[idx] = w * r * go;
    }
  }
}

std::shared_ptr<Tensor> BatchNorm2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight, const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &mean,
    const std::shared_ptr<Tensor> &rstd_or_var, float eps, bool training) {
  const auto &dims = input->Dims();
  int N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  auto device = input->GetDevice();
  auto grad_input = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto stream = GetStream(device);
  int threads = 256;
  BNBackwardInputKernel<<<C, threads, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(weight->DataPtr()),
      static_cast<const float *>(mean->DataPtr()),
      static_cast<const float *>(rstd_or_var->DataPtr()),
      static_cast<float *>(grad_input->DataPtr()), N, C, H, W, eps, training);
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

// ---------------------------------------------------------------------------
// BackwardWeight: grad_weight[c] = sum(grad_output * x_hat)
// ---------------------------------------------------------------------------
__global__ void BNBackwardWeightKernel(const float *grad_output,
                                       const float *input, const float *mean,
                                       const float *rstd, float *grad_weight,
                                       int N, int C, int H, int W, float eps,
                                       bool training) {
  int c = blockIdx.x;
  if (c >= C) return;
  int spatial = N * H * W;
  float m = mean[c];
  float r = training ? rstd[c] : rsqrtf(rstd[c] + eps);
  __shared__ float ssum[256];
  float gw = 0.0f;
  for (int i = threadIdx.x; i < spatial; i += blockDim.x) {
    int n = i / (H * W), hw = i % (H * W);
    int idx = n * C * H * W + c * H * W + hw;
    float x_hat = (input[idx] - m) * r;
    gw += grad_output[idx] * x_hat;
  }
  ssum[threadIdx.x] = gw;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) grad_weight[c] = ssum[0];
}

std::shared_ptr<Tensor> BatchNorm2dBackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &mean,
    const std::shared_ptr<Tensor> &rstd_or_var, float eps, bool training) {
  const auto &dims = input->Dims();
  int N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  auto device = input->GetDevice();
  auto grad_weight = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);
  auto stream = GetStream(device);
  int threads = 256;
  BNBackwardWeightKernel<<<C, threads, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(mean->DataPtr()),
      static_cast<const float *>(rstd_or_var->DataPtr()),
      static_cast<float *>(grad_weight->DataPtr()), N, C, H, W, eps, training);
  CUDA_CHECK(cudaGetLastError());
  return grad_weight;
}

// ---------------------------------------------------------------------------
// BackwardBias: grad_bias[c] = sum(grad_output)
// ---------------------------------------------------------------------------
__global__ void BNBackwardBiasKernel(const float *grad_output, float *grad_bias,
                                     int N, int C, int H, int W) {
  int c = blockIdx.x;
  if (c >= C) return;
  int spatial = N * H * W;
  __shared__ float ssum[256];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < spatial; i += blockDim.x) {
    int n = i / (H * W), hw = i % (H * W);
    sum += grad_output[n * C * H * W + c * H * W + hw];
  }
  ssum[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) grad_bias[c] = ssum[0];
}

std::shared_ptr<Tensor> BatchNorm2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &dims = grad_output->Dims();
  int N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  auto device = grad_output->GetDevice();
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);
  auto stream = GetStream(device);
  int threads = 256;
  BNBackwardBiasKernel<<<C, threads, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(grad_bias->DataPtr()), N, C, H, W);
  CUDA_CHECK(cudaGetLastError());
  return grad_bias;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BN_KERNEL(kernel_name)                            \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BN_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BN_KERNEL(BatchNorm2dBackwardInput)
REGISTER_CUDA_BN_KERNEL(BatchNorm2dBackwardWeight)
REGISTER_CUDA_BN_KERNEL(BatchNorm2dBackwardBias)

#undef REGISTER_CUDA_BN_KERNEL
