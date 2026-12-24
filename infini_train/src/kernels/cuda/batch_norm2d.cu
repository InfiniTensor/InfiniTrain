#include <stdint.h>

#include <limits>
#include <memory>
#include <tuple>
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
constexpr int kBlockSize = 256;
using Result = std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                          std::shared_ptr<Tensor>>;

__device__ float BlockSum(float value, float *scratch) {
  const int tid = threadIdx.x;
  scratch[tid] = value;
  __syncthreads();
  for (int stride = kBlockSize / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      scratch[tid] += scratch[tid + stride];
    }
    __syncthreads();
  }
  return scratch[0];
}

__global__ void ForwardKernel(const float *x, const float *weight,
                              const float *bias, float *running_mean,
                              float *running_var, int64_t *count, float *output,
                              float *means, float *rstds, int64_t channels,
                              int64_t spatial, int64_t samples, float eps,
                              float momentum, bool training) {
  __shared__ float scratch[kBlockSize];
  __shared__ float channel_mean;
  __shared__ float channel_rstd;
  const int64_t c = blockIdx.x;
  if (training) {
    float sum = 0.0f;
    for (int64_t k = threadIdx.x; k < samples; k += kBlockSize) {
      const int64_t offset =
          (k / spatial * channels + c) * spatial + k % spatial;
      sum += x[offset];
    }
    const float total = BlockSum(sum, scratch);
    if (threadIdx.x == 0) {
      channel_mean = total / static_cast<float>(samples);
    }
    __syncthreads();
    float squared_deviation = 0.0f;
    for (int64_t k = threadIdx.x; k < samples; k += kBlockSize) {
      const int64_t offset =
          (k / spatial * channels + c) * spatial + k % spatial;
      const float delta = x[offset] - channel_mean;
      squared_deviation += delta * delta;
    }
    const float total_squared = BlockSum(squared_deviation, scratch);
    if (threadIdx.x == 0) {
      channel_rstd = rsqrtf(total_squared / static_cast<float>(samples) + eps);
      running_mean[c] =
          (1.0f - momentum) * running_mean[c] + momentum * channel_mean;
      running_var[c] =
          (1.0f - momentum) * running_var[c] +
          momentum * total_squared / static_cast<float>(samples - 1);
      if (c == 0) {
        ++*count;
      }
    }
  } else if (threadIdx.x == 0) {
    channel_mean = running_mean[c];
    channel_rstd = rsqrtf(running_var[c] + eps);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    means[c] = channel_mean;
    rstds[c] = channel_rstd;
  }
  for (int64_t k = threadIdx.x; k < samples; k += kBlockSize) {
    const int64_t offset = (k / spatial * channels + c) * spatial + k % spatial;
    output[offset] =
        (x[offset] - channel_mean) * channel_rstd * weight[c] + bias[c];
  }
}

__global__ void BackwardKernel(const float *x, const float *weight,
                               const float *means, const float *rstds,
                               const float *dy, float *dx, float *dweight,
                               float *dbias, int64_t channels, int64_t spatial,
                               int64_t samples, bool training) {
  __shared__ float scratch_dy[kBlockSize];
  __shared__ float scratch_dy_xhat[kBlockSize];
  const int64_t c = blockIdx.x;
  const float mean = means[c];
  const float rstd = rstds[c];
  float sum_dy = 0.0f;
  float sum_dy_xhat = 0.0f;
  for (int64_t k = threadIdx.x; k < samples; k += kBlockSize) {
    const int64_t offset = (k / spatial * channels + c) * spatial + k % spatial;
    const float xhat = (x[offset] - mean) * rstd;
    sum_dy += dy[offset];
    sum_dy_xhat += dy[offset] * xhat;
  }
  const float total_dy = BlockSum(sum_dy, scratch_dy);
  const float total_dy_xhat = BlockSum(sum_dy_xhat, scratch_dy_xhat);
  if (threadIdx.x == 0) {
    dweight[c] = total_dy_xhat;
    dbias[c] = total_dy;
  }
  for (int64_t k = threadIdx.x; k < samples; k += kBlockSize) {
    const int64_t offset = (k / spatial * channels + c) * spatial + k % spatial;
    const float xhat = (x[offset] - mean) * rstd;
    const float corrected = training ? dy[offset] - total_dy / samples -
                                           xhat * total_dy_xhat / samples
                                     : dy[offset];
    dx[offset] = corrected * weight[c] * rstd;
  }
}

cudaStream_t CurrentStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}
}  // namespace

Result BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &weight,
                          const std::shared_ptr<Tensor> &bias,
                          const std::shared_ptr<Tensor> &running_mean,
                          const std::shared_ptr<Tensor> &running_var,
                          const std::shared_ptr<Tensor> &count, float eps,
                          float momentum, bool training) {
  const auto &dims = input->Dims();
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2] * dims[3];
  const int64_t samples = dims[0] * spatial;
  CHECK_LE(channels, std::numeric_limits<int>::max());
  const auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto mean = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                       DataType::kFLOAT32, device);
  auto rstd = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                       DataType::kFLOAT32, device);
  ForwardKernel<<<static_cast<int>(channels), kBlockSize, 0,
                  CurrentStream(device)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(weight->DataPtr()),
      static_cast<const float *>(bias->DataPtr()),
      static_cast<float *>(running_mean->DataPtr()),
      static_cast<float *>(running_var->DataPtr()),
      static_cast<int64_t *>(count->DataPtr()),
      static_cast<float *>(output->DataPtr()),
      static_cast<float *>(mean->DataPtr()),
      static_cast<float *>(rstd->DataPtr()), channels, spatial, samples, eps,
      momentum, training);
  CUDA_CHECK(cudaGetLastError());
  return {output, mean, rstd};
}

Result BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                           const std::shared_ptr<Tensor> &weight,
                           const std::shared_ptr<Tensor> &mean,
                           const std::shared_ptr<Tensor> &rstd,
                           const std::shared_ptr<Tensor> &grad_output,
                           bool training) {
  const auto &dims = input->Dims();
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2] * dims[3];
  const int64_t samples = dims[0] * spatial;
  CHECK_LE(channels, std::numeric_limits<int>::max());
  const auto device = input->GetDevice();
  auto dx = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto dw = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                     DataType::kFLOAT32, device);
  auto db = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                     DataType::kFLOAT32, device);
  BackwardKernel<<<static_cast<int>(channels), kBlockSize, 0,
                   CurrentStream(device)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(weight->DataPtr()),
      static_cast<const float *>(mean->DataPtr()),
      static_cast<const float *>(rstd->DataPtr()),
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(dx->DataPtr()), static_cast<float *>(dw->DataPtr()),
      static_cast<float *>(db->DataPtr()), channels, spatial, samples,
      training);
  CUDA_CHECK(cudaGetLastError());
  return {dx, dw, db};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCH_NORM_2D_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCH_NORM_2D_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCH_NORM_2D_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CUDA_BATCH_NORM_2D_KERNEL
