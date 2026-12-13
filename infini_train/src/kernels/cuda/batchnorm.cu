#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include <cuda_bf16.h>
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

template <typename T>
__device__ float BnToFloat(T value) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat162float(value);
  } else {
    return value;
  }
}

template <typename T>
__device__ T BnFromFloat(float value) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __float2bfloat16(value);
  } else {
    return value;
  }
}

cudaStream_t BnStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

int GridBlocks(int64_t count) {
  return static_cast<int>(
      std::min<int64_t>((count + kThreads - 1) / kThreads, 4096));
}

template <typename T>
__global__ void BatchNorm2dStatsKernel(
    const T *x, float *save_mean, float *save_invstd, float *running_mean,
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
    sum += static_cast<double>(BnToFloat(x[(n * channels + c) * spatial + s]));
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
        static_cast<double>(BnToFloat(x[(n * channels + c) * spatial + s])) -
        mean_val;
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

template <typename T, typename A>
__global__ void BatchNorm2dForwardApplyKernel(const T *x, const A *w,
                                              const A *b,
                                              const float *save_mean,
                                              const float *save_invstd, T *y,
                                              int64_t channels, int64_t spatial,
                                              int64_t total) {
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t c = (idx / spatial) % channels;
    const float xhat = (BnToFloat(x[idx]) - save_mean[c]) * save_invstd[c];
    const float w_c = w ? BnToFloat(w[c]) : 1.0f;
    const float b_c = b ? BnToFloat(b[c]) : 0.0f;
    y[idx] = BnFromFloat<T>(xhat * w_c + b_c);
  }
}

template <typename T, typename D>
__global__ void BatchNorm2dBackwardReduceKernel(
    const D *dy, const T *x, const float *save_mean, const float *save_invstd,
    float *grad_weight, float *grad_bias, double *sum_dy_out,
    double *sum_dy_xhat_out, int64_t batch, int64_t channels, int64_t spatial) {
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
    const double g = static_cast<double>(BnToFloat(dy[offset]));
    s_dy += g;
    s_dy_xhat +=
        g * (static_cast<double>(BnToFloat(x[offset])) - mean_c) * invstd_c;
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

template <typename T, typename D, typename A>
__global__ void BatchNorm2dBackwardInputKernel(
    const D *dy, const T *x, const A *w, const float *save_mean,
    const float *save_invstd, const double *sum_dy, const double *sum_dy_xhat,
    T *dx, int64_t channels, int64_t spatial, int64_t count, int64_t total,
    bool use_batch_stats) {
  const double inv_m = 1.0 / static_cast<double>(count);
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t c = (idx / spatial) % channels;
    const double w_c = w ? static_cast<double>(BnToFloat(w[c])) : 1.0;
    const double invstd_c = static_cast<double>(save_invstd[c]);
    const double scale = w_c * invstd_c;
    if (use_batch_stats) {
      const double xhat = (static_cast<double>(BnToFloat(x[idx])) -
                           static_cast<double>(save_mean[c])) *
                          invstd_c;
      const double g = static_cast<double>(BnToFloat(dy[idx]));
      dx[idx] = BnFromFloat<T>(static_cast<float>(
          scale * (g - sum_dy[c] * inv_m - xhat * (sum_dy_xhat[c] * inv_m))));
    } else {
      dx[idx] = BnFromFloat<T>(
          static_cast<float>(static_cast<double>(BnToFloat(dy[idx])) * scale));
    }
  }
}
}  // namespace

template <typename T, typename A>
std::vector<std::shared_ptr<Tensor>> BatchNorm2dForwardImpl(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked, bool use_batch_stats,
    bool update_running_stats, float momentum_factor, float eps) {
  CHECK(input->Dtype() == DataType::kFLOAT32 ||
        input->Dtype() == DataType::kBFLOAT16);
  CHECK(!weight || weight->Dtype() == DataType::kFLOAT32 ||
        weight->Dtype() == DataType::kBFLOAT16);
  CHECK(!bias || bias->Dtype() == DataType::kFLOAT32 ||
        bias->Dtype() == DataType::kBFLOAT16);
  CHECK(!weight || !bias || weight->Dtype() == bias->Dtype());
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2] * dims[3];
  const int64_t total = input->NumElements();
  const Device device = input->GetDevice();
  cudaStream_t stream = BnStream(device);

  CHECK(!running_mean || running_mean->Dtype() == DataType::kFLOAT32);
  CHECK(!running_var || running_var->Dtype() == DataType::kFLOAT32);
  auto output = std::make_shared<Tensor>(dims, input->Dtype(), device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32, device);

  if (use_batch_stats) {
    CHECK_GT(batch * spatial, 1);
    BatchNorm2dStatsKernel<<<static_cast<int>(channels), kThreads, 0, stream>>>(
        static_cast<const T *>(input->DataPtr()),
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
      static_cast<const T *>(input->DataPtr()),
      weight ? static_cast<const A *>(weight->DataPtr()) : nullptr,
      bias ? static_cast<const A *>(bias->DataPtr()) : nullptr,
      static_cast<const float *>(save_mean->DataPtr()),
      static_cast<const float *>(save_invstd->DataPtr()),
      static_cast<T *>(output->DataPtr()), channels, spatial, total);
  CUDA_CHECK(cudaGetLastError());
  return {output, save_mean, save_invstd};
}

template <typename T, typename D, typename A>
std::vector<std::shared_ptr<Tensor>> BatchNorm2dBackwardImpl(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &save_mean,
    const std::shared_ptr<Tensor> &save_invstd, bool use_batch_stats,
    std::array<bool, 3> requested) {
  CHECK(grad_output->Dtype() == DataType::kFLOAT32 ||
        grad_output->Dtype() == DataType::kBFLOAT16);
  constexpr bool grad_output_is_bfloat16 = std::is_same_v<D, __nv_bfloat16>;
  constexpr bool input_is_bfloat16 = std::is_same_v<T, __nv_bfloat16>;
  CHECK(grad_output->Dtype() ==
        (grad_output_is_bfloat16 ? DataType::kBFLOAT16 : DataType::kFLOAT32));
  CHECK(input->Dtype() ==
        (input_is_bfloat16 ? DataType::kBFLOAT16 : DataType::kFLOAT32));
  CHECK(!weight || weight->Dtype() == DataType::kFLOAT32 ||
        weight->Dtype() == DataType::kBFLOAT16);
  CHECK(save_mean->Dtype() == DataType::kFLOAT32);
  CHECK(save_invstd->Dtype() == DataType::kFLOAT32);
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
      requested[0] ? std::make_shared<Tensor>(dims, input->Dtype(), device)
                   : nullptr;
  std::shared_ptr<Tensor> grad_weight =
      requested[1] ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32, device)
                   : nullptr;
  std::shared_ptr<Tensor> grad_bias =
      requested[2] ? std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32, device)
                   : nullptr;

  auto reduce_buf = std::make_shared<Tensor>(std::vector<int64_t>{channels * 2},
                                             DataType::kFLOAT64, device);
  auto *sum_dy_ptr = static_cast<double *>(reduce_buf->DataPtr());
  auto *sum_dy_xhat_ptr = sum_dy_ptr + channels;

  if (requested[1] || requested[2] || (requested[0] && use_batch_stats)) {
    BatchNorm2dBackwardReduceKernel<<<static_cast<int>(channels), kThreads, 0,
                                      stream>>>(
        static_cast<const D *>(grad_output->DataPtr()),
        static_cast<const T *>(input->DataPtr()),
        static_cast<const float *>(save_mean->DataPtr()),
        static_cast<const float *>(save_invstd->DataPtr()),
        grad_weight ? static_cast<float *>(grad_weight->DataPtr()) : nullptr,
        grad_bias ? static_cast<float *>(grad_bias->DataPtr()) : nullptr,
        sum_dy_ptr, sum_dy_xhat_ptr, batch, channels, spatial);
    CUDA_CHECK(cudaGetLastError());
  }

  if (requested[0]) {
    BatchNorm2dBackwardInputKernel<<<GridBlocks(total), kThreads, 0, stream>>>(
        static_cast<const D *>(grad_output->DataPtr()),
        static_cast<const T *>(input->DataPtr()),
        weight ? static_cast<const A *>(weight->DataPtr()) : nullptr,
        static_cast<const float *>(save_mean->DataPtr()),
        static_cast<const float *>(save_invstd->DataPtr()), sum_dy_ptr,
        sum_dy_xhat_ptr, static_cast<T *>(grad_input->DataPtr()), channels,
        spatial, count, total, use_batch_stats);
    CUDA_CHECK(cudaGetLastError());
  }

  if constexpr (std::is_same_v<A, __nv_bfloat16>) {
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

template <typename T, typename A>
std::vector<std::shared_ptr<Tensor>> BatchNorm2dBackwardForGradientDtype(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &save_mean,
    const std::shared_ptr<Tensor> &save_invstd, bool use_batch_stats,
    std::array<bool, 3> requested) {
  if (grad_output->Dtype() == DataType::kBFLOAT16) {
    return BatchNorm2dBackwardImpl<T, __nv_bfloat16, A>(
        grad_output, input, weight, save_mean, save_invstd, use_batch_stats,
        requested);
  }
  return BatchNorm2dBackwardImpl<T, float, A>(grad_output, input, weight,
                                              save_mean, save_invstd,
                                              use_batch_stats, requested);
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2dForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var,
    const std::shared_ptr<Tensor> &num_batches_tracked, bool use_batch_stats,
    bool update_running_stats, float momentum_factor, float eps) {
  const bool bf16_affine = weight && weight->Dtype() == DataType::kBFLOAT16;
  if (input->Dtype() == DataType::kBFLOAT16) {
    if (bf16_affine) {
      return BatchNorm2dForwardImpl<__nv_bfloat16, __nv_bfloat16>(
          input, weight, bias, running_mean, running_var, num_batches_tracked,
          use_batch_stats, update_running_stats, momentum_factor, eps);
    }
    return BatchNorm2dForwardImpl<__nv_bfloat16, float>(
        input, weight, bias, running_mean, running_var, num_batches_tracked,
        use_batch_stats, update_running_stats, momentum_factor, eps);
  }
  if (bf16_affine) {
    return BatchNorm2dForwardImpl<float, __nv_bfloat16>(
        input, weight, bias, running_mean, running_var, num_batches_tracked,
        use_batch_stats, update_running_stats, momentum_factor, eps);
  }
  return BatchNorm2dForwardImpl<float, float>(
      input, weight, bias, running_mean, running_var, num_batches_tracked,
      use_batch_stats, update_running_stats, momentum_factor, eps);
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &save_mean,
    const std::shared_ptr<Tensor> &save_invstd, bool use_batch_stats,
    std::array<bool, 3> requested) {
  const bool bf16_affine = weight && weight->Dtype() == DataType::kBFLOAT16;
  if (input->Dtype() == DataType::kBFLOAT16) {
    if (bf16_affine) {
      return BatchNorm2dBackwardForGradientDtype<__nv_bfloat16, __nv_bfloat16>(
          grad_output, input, weight, save_mean, save_invstd, use_batch_stats,
          requested);
    }
    return BatchNorm2dBackwardForGradientDtype<__nv_bfloat16, float>(
        grad_output, input, weight, save_mean, save_invstd, use_batch_stats,
        requested);
  }
  if (bf16_affine) {
    return BatchNorm2dBackwardForGradientDtype<float, __nv_bfloat16>(
        grad_output, input, weight, save_mean, save_invstd, use_batch_stats,
        requested);
  }
  return BatchNorm2dBackwardForGradientDtype<float, float>(
      grad_output, input, weight, save_mean, save_invstd, use_batch_stats,
      requested);
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNorm2dForward,
                infini_train::kernels::cuda::BatchNorm2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNorm2dBackward,
                infini_train::kernels::cuda::BatchNorm2dBackward)
