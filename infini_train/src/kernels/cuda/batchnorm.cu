#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
constexpr int kThreads = 256;

cudaStream_t BnStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

int GridBlocks(int64_t count) {
  return static_cast<int>(
      std::min<int64_t>((count + kThreads - 1) / kThreads, 4096));
}

__global__ void BatchNorm2dStatsKernel(
    const float *x, float *save_mean, float *save_invstd, float *running_mean,
    float *running_var, int64_t *num_batches_tracked, int64_t batch,
    int64_t channels, int64_t spatial, bool update_running_stats,
    double momentum_factor, double eps) {
  const int64_t c = blockIdx.x;
  const int64_t count = batch * spatial;
  __shared__ double smem[kThreads];

  double sum = 0.0;
  for (int64_t idx = threadIdx.x; idx < count; idx += blockDim.x) {
    const int64_t n = idx / spatial;
    const int64_t s = idx % spatial;
    sum += static_cast<double>(x[(n * channels + c) * spatial + s]);
  }
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const double mean_val = smem[0] / static_cast<double>(count);
  __syncthreads();

  double var_sum = 0.0;
  for (int64_t idx = threadIdx.x; idx < count; idx += blockDim.x) {
    const int64_t n = idx / spatial;
    const int64_t s = idx % spatial;
    const double diff =
        static_cast<double>(x[(n * channels + c) * spatial + s]) - mean_val;
    var_sum += diff * diff;
  }
  smem[threadIdx.x] = var_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem[threadIdx.x] += smem[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const double total_sq = smem[0];
    const double var_val = total_sq / static_cast<double>(count);
    const double invstd_val = rsqrt(var_val + eps);
    save_mean[c] = static_cast<float>(mean_val);
    save_invstd[c] = static_cast<float>(invstd_val);
    if (update_running_stats && running_mean && running_var) {
      const double unbiased = total_sq / static_cast<double>(count - 1);
      running_mean[c] = static_cast<float>(
          (1.0 - momentum_factor) * static_cast<double>(running_mean[c]) +
          momentum_factor * mean_val);
      running_var[c] = static_cast<float>(
          (1.0 - momentum_factor) * static_cast<double>(running_var[c]) +
          momentum_factor * unbiased);
    }
    if (c == 0 && update_running_stats && num_batches_tracked) {
      num_batches_tracked[0] += 1;
    }
  }
}

__global__ void BatchNorm2dEvalStatsKernel(const float *running_mean,
                                           const float *running_var,
                                           float *save_mean, float *save_invstd,
                                           int64_t channels, double eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c < channels) {
    save_mean[c] = running_mean[c];
    save_invstd[c] =
        static_cast<float>(rsqrt(static_cast<double>(running_var[c]) + eps));
  }
}

__global__ void BatchNorm2dForwardApplyKernel(const float *x, const float *w,
                                              const float *b,
                                              const float *save_mean,
                                              const float *save_invstd,
                                              float *y, int64_t channels,
                                              int64_t spatial, int64_t total) {
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t c = (idx / spatial) % channels;
    const float xhat = (x[idx] - save_mean[c]) * save_invstd[c];
    const float w_c = w ? w[c] : 1.0f;
    const float b_c = b ? b[c] : 0.0f;
    y[idx] = xhat * w_c + b_c;
  }
}

__global__ void BatchNorm2dBackwardReduceKernel(
    const float *dy, const float *x, const float *save_mean,
    const float *save_invstd, float *grad_weight, float *grad_bias,
    double *sum_dy_out, double *sum_dy_xhat_out, int64_t batch,
    int64_t channels, int64_t spatial) {
  const int64_t c = blockIdx.x;
  const int64_t count = batch * spatial;
  const double mean_c = static_cast<double>(save_mean[c]);
  const double invstd_c = static_cast<double>(save_invstd[c]);
  __shared__ double smem_dy[kThreads];
  __shared__ double smem_dy_xhat[kThreads];

  double s_dy = 0.0;
  double s_dy_xhat = 0.0;
  for (int64_t idx = threadIdx.x; idx < count; idx += blockDim.x) {
    const int64_t n = idx / spatial;
    const int64_t s = idx % spatial;
    const int64_t offset = (n * channels + c) * spatial + s;
    const double g = static_cast<double>(dy[offset]);
    s_dy += g;
    s_dy_xhat += g * (static_cast<double>(x[offset]) - mean_c) * invstd_c;
  }
  smem_dy[threadIdx.x] = s_dy;
  smem_dy_xhat[threadIdx.x] = s_dy_xhat;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smem_dy[threadIdx.x] += smem_dy[threadIdx.x + stride];
      smem_dy_xhat[threadIdx.x] += smem_dy_xhat[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    sum_dy_out[c] = smem_dy[0];
    sum_dy_xhat_out[c] = smem_dy_xhat[0];
    if (grad_weight) {
      grad_weight[c] = static_cast<float>(smem_dy_xhat[0]);
    }
    if (grad_bias) {
      grad_bias[c] = static_cast<float>(smem_dy[0]);
    }
  }
}

__global__ void BatchNorm2dBackwardInputKernel(
    const float *dy, const float *x, const float *w, const float *save_mean,
    const float *save_invstd, const double *sum_dy, const double *sum_dy_xhat,
    float *dx, int64_t channels, int64_t spatial, int64_t count, int64_t total,
    bool use_batch_stats) {
  const double inv_m = 1.0 / static_cast<double>(count);
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t c = (idx / spatial) % channels;
    const double w_c = w ? static_cast<double>(w[c]) : 1.0;
    const double invstd_c = static_cast<double>(save_invstd[c]);
    const double scale = w_c * invstd_c;
    if (use_batch_stats) {
      const double xhat =
          (static_cast<double>(x[idx]) - static_cast<double>(save_mean[c])) *
          invstd_c;
      const double g = static_cast<double>(dy[idx]);
      dx[idx] = static_cast<float>(
          scale * (g - sum_dy[c] * inv_m - xhat * (sum_dy_xhat[c] * inv_m)));
    } else {
      dx[idx] = static_cast<float>(static_cast<double>(dy[idx]) * scale);
    }
  }
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> BatchNorm2dForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked, bool use_batch_stats,
    bool update_running_stats, float momentum_factor, float eps) {
  auto input_float = input;
  auto weight_float = weight;
  auto bias_float = bias;
  if (input->Dtype() == DataType::kBFLOAT16) {
    input_float = std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
  }
  if (weight && weight->Dtype() == DataType::kBFLOAT16) {
    weight_float = std::make_shared<Tensor>(weight->To(DataType::kFLOAT32));
  }
  if (bias && bias->Dtype() == DataType::kBFLOAT16) {
    bias_float = std::make_shared<Tensor>(bias->To(DataType::kFLOAT32));
  }
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2] * dims[3];
  const int64_t total = input->NumElements();
  const Device device = input->GetDevice();
  cudaStream_t stream = BnStream(device);

  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32, device);

  if (use_batch_stats) {
    CHECK_GT(batch * spatial, 1);
    BatchNorm2dStatsKernel<<<static_cast<int>(channels), kThreads, 0, stream>>>(
        static_cast<const float *>(input_float->DataPtr()),
        static_cast<float *>(save_mean->DataPtr()),
        static_cast<float *>(save_invstd->DataPtr()),
        running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr,
        running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr,
        num_batches_tracked
            ? static_cast<int64_t *>(num_batches_tracked->DataPtr())
            : nullptr,
        batch, channels, spatial, update_running_stats,
        static_cast<double>(momentum_factor), static_cast<double>(eps));
  } else {
    CHECK(running_mean && running_var);
    const int c_blocks = static_cast<int>((channels + kThreads - 1) / kThreads);
    BatchNorm2dEvalStatsKernel<<<c_blocks, kThreads, 0, stream>>>(
        static_cast<const float *>(running_mean->DataPtr()),
        static_cast<const float *>(running_var->DataPtr()),
        static_cast<float *>(save_mean->DataPtr()),
        static_cast<float *>(save_invstd->DataPtr()), channels,
        static_cast<double>(eps));
  }
  CUDA_CHECK(cudaGetLastError());

  BatchNorm2dForwardApplyKernel<<<GridBlocks(total), kThreads, 0, stream>>>(
      static_cast<const float *>(input_float->DataPtr()),
      weight_float ? static_cast<const float *>(weight_float->DataPtr())
                   : nullptr,
      bias_float ? static_cast<const float *>(bias_float->DataPtr()) : nullptr,
      static_cast<const float *>(save_mean->DataPtr()),
      static_cast<const float *>(save_invstd->DataPtr()),
      static_cast<float *>(output->DataPtr()), channels, spatial, total);
  CUDA_CHECK(cudaGetLastError());

  if (input->Dtype() == DataType::kBFLOAT16) {
    output = std::make_shared<Tensor>(output->To(DataType::kBFLOAT16));
  }
  return {output, save_mean, save_invstd};
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &save_mean,
    const std::shared_ptr<Tensor> &save_invstd, bool use_batch_stats,
    std::array<bool, 3> requested) {
  auto input_float = input;
  auto grad_output_float = grad_output;
  auto weight_float = weight;
  if (input->Dtype() == DataType::kBFLOAT16) {
    input_float = std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
  }
  if (grad_output->Dtype() != DataType::kFLOAT32) {
    grad_output_float =
        std::make_shared<Tensor>(grad_output->To(DataType::kFLOAT32));
  }
  if (weight && weight->Dtype() == DataType::kBFLOAT16) {
    weight_float = std::make_shared<Tensor>(weight->To(DataType::kFLOAT32));
  }
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2] * dims[3];
  const int64_t count = batch * spatial;
  const int64_t total = input->NumElements();
  const Device device = input->GetDevice();
  cudaStream_t stream = BnStream(device);

  std::vector<std::shared_ptr<Tensor>> result(3);
  std::shared_ptr<Tensor> grad_input =
      requested[0] ? std::make_shared<Tensor>(dims, DataType::kFLOAT32, device)
                   : nullptr;
  std::shared_ptr<Tensor> grad_weight =
      requested[1] ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32, device)
                   : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      requested[2] ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32, device)
                   : nullptr;

  auto reduce_buf = std::make_shared<Tensor>(std::vector<int64_t>{channels * 4},
                                             DataType::kFLOAT32, device);
  auto *sum_dy_ptr = static_cast<double *>(reduce_buf->DataPtr());
  auto *sum_dy_xhat_ptr = sum_dy_ptr + channels;

  if (requested[1] || requested[2] || (requested[0] && use_batch_stats)) {
    BatchNorm2dBackwardReduceKernel<<<static_cast<int>(channels), kThreads, 0,
                                      stream>>>(
        static_cast<const float *>(grad_output_float->DataPtr()),
        static_cast<const float *>(input_float->DataPtr()),
        static_cast<const float *>(save_mean->DataPtr()),
        static_cast<const float *>(save_invstd->DataPtr()),
        grad_weight ? static_cast<float *>(grad_weight->DataPtr()) : nullptr,
        grad_bias ? static_cast<float *>(grad_bias->DataPtr()) : nullptr,
        sum_dy_ptr, sum_dy_xhat_ptr, batch, channels, spatial);
    CUDA_CHECK(cudaGetLastError());
  }

  if (requested[0]) {
    BatchNorm2dBackwardInputKernel<<<GridBlocks(total), kThreads, 0, stream>>>(
        static_cast<const float *>(grad_output_float->DataPtr()),
        static_cast<const float *>(input_float->DataPtr()),
        weight_float ? static_cast<const float *>(weight_float->DataPtr())
                     : nullptr,
        static_cast<const float *>(save_mean->DataPtr()),
        static_cast<const float *>(save_invstd->DataPtr()), sum_dy_ptr,
        sum_dy_xhat_ptr, static_cast<float *>(grad_input->DataPtr()), channels,
        spatial, count, total, use_batch_stats);
    CUDA_CHECK(cudaGetLastError());
  }

  if (grad_input && input->Dtype() == DataType::kBFLOAT16) {
    grad_input = std::make_shared<Tensor>(grad_input->To(DataType::kBFLOAT16));
  }
  if (weight && weight->Dtype() == DataType::kBFLOAT16) {
    if (grad_weight) {
      grad_weight =
          std::make_shared<Tensor>(grad_weight->To(DataType::kBFLOAT16));
    }
    if (grad_bias) {
      grad_bias = std::make_shared<Tensor>(grad_bias->To(DataType::kBFLOAT16));
    }
  }
  result[0] = grad_input;
  result[1] = grad_weight;
  result[2] = grad_bias;
  return result;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNorm2dForward,
                infini_train::kernels::cuda::BatchNorm2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNorm2dBackward,
                infini_train::kernels::cuda::BatchNorm2dBackward)
