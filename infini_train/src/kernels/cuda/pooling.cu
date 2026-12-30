#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/layout_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kBlockSize = 256;

__device__ __forceinline__ int64_t AdaptiveStart(int64_t out_idx,
                                                 int64_t out_size,
                                                 int64_t in_size) {
  return (out_idx * in_size) / out_size;
}

__device__ __forceinline__ int64_t AdaptiveEnd(int64_t out_idx,
                                               int64_t out_size,
                                               int64_t in_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}

template <typename T>
__global__ void MaxPool2dForwardKernel(
    const T *__restrict__ x, T *__restrict__ y, int64_t *__restrict__ indices,
    int64_t nc, int64_t in_h, int64_t in_w, int64_t out_h, int64_t out_w,
    int64_t kernel_h, int64_t kernel_w, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w) {
  const int64_t total = nc * out_h * out_w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ow = idx % out_w;
  const int64_t tmp = idx / out_w;
  const int64_t oh = tmp % out_h;
  const int64_t plane = tmp / out_h;

  int64_t h_start = oh * stride_h - pad_h;
  int64_t w_start = ow * stride_w - pad_w;
  int64_t h_end = h_start + kernel_h;
  int64_t w_end = w_start + kernel_w;
  if (h_start < 0) h_start = 0;
  if (w_start < 0) w_start = 0;
  if (h_end > in_h) h_end = in_h;
  if (w_end > in_w) w_end = in_w;

  const T *x_p = x + plane * (in_h * in_w);
  float max_val = -INFINITY;
  int64_t max_idx = h_start * in_w + w_start;
  for (int64_t ih = h_start; ih < h_end; ++ih) {
    for (int64_t iw = w_start; iw < w_end; ++iw) {
      const int64_t pos = ih * in_w + iw;
      const float v = common::cuda::Cast<float>(x_p[pos]);
      if (v > max_val) {
        max_val = v;
        max_idx = pos;
      }
    }
  }
  y[idx] = common::cuda::Cast<T>(max_val);
  indices[idx] = max_idx;
}

template <typename T>
__global__ void MaxPool2dBackwardAccumFloatKernel(
    const T *__restrict__ dy, const int64_t *__restrict__ indices,
    float *__restrict__ dx_fp32, int64_t nc, int64_t in_hw, int64_t out_hw) {
  const int64_t total = nc * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t plane = idx / out_hw;
  const int64_t in_pos = indices[idx];
  atomicAdd(dx_fp32 + plane * in_hw + in_pos,
            common::cuda::Cast<float>(dy[idx]));
}

template <typename T>
__global__ void CastFloatToTypeKernel(const float *__restrict__ src,
                                      T *__restrict__ dst, int64_t numel) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    dst[idx] = common::cuda::Cast<T>(src[idx]);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void GlobalAvgPool2dForwardKernel(const T *__restrict__ x,
                                             T *__restrict__ y, int64_t in_hw) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t plane = blockIdx.x;
  const T *x_p = x + plane * in_hw;
  float sum = 0.0f;
  for (int64_t i = threadIdx.x; i < in_hw; i += BLOCK_SIZE) {
    sum += common::cuda::Cast<float>(x_p[i]);
  }
  const float total_sum = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    y[plane] = common::cuda::Cast<T>(total_sum / static_cast<float>(in_hw));
  }
}

// Fast sub-warp / warp GlobalAvgPool2d for small spatial sizes (in_hw <= 64).
// Eliminates idle threads and cub::BlockReduce shared-memory overhead
// (e.g., MobileNetV2 4x4=16: 16 planes/CTA with 4-step warp shuffle).
template <int kGroupSize, typename T>
__global__ void GlobalAvgPool2dGroupForwardKernel(const T *__restrict__ x,
                                                  T *__restrict__ y, int64_t nc,
                                                  int64_t in_hw) {
  constexpr int kGroupsPerBlock = kBlockSize / kGroupSize;
  const int group_in_block = threadIdx.x / kGroupSize;
  const int lane = threadIdx.x & (kGroupSize - 1);
  const int64_t plane =
      static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock + group_in_block;
  float sum = 0.0f;
  if (plane < nc) {
    const T *x_p = x + plane * in_hw;
    for (int64_t i = lane; i < in_hw; i += kGroupSize) {
      sum += common::cuda::Cast<float>(x_p[i]);
    }
  }
#pragma unroll
  for (int offset = kGroupSize / 2; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffU, sum, offset, kGroupSize);
  }
  if (plane < nc && lane == 0) {
    y[plane] = common::cuda::Cast<T>(sum / static_cast<float>(in_hw));
  }
}

template <typename T>
__global__ void GlobalAvgPool2dBackwardKernel(const T *__restrict__ dy,
                                              T *__restrict__ dx, int64_t nc,
                                              int64_t in_hw) {
  const int64_t total = nc * in_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t plane = idx / in_hw;
  const float scale = 1.0f / static_cast<float>(in_hw);
  dx[idx] = common::cuda::Cast<T>(common::cuda::Cast<float>(dy[plane]) * scale);
}

// Warp-grouped GlobalAvgPool2d backward (zero integer division).
template <int kGroupSize, typename T>
__global__ void GlobalAvgPool2dGroupBackwardKernel(const T *__restrict__ dy,
                                                   T *__restrict__ dx,
                                                   int64_t nc, int64_t in_hw) {
  constexpr int kGroupsPerBlock = kBlockSize / kGroupSize;
  const int group_in_block = threadIdx.x / kGroupSize;
  const int lane = threadIdx.x & (kGroupSize - 1);
  const int64_t plane =
      static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock + group_in_block;
  if (plane >= nc) {
    return;
  }
  const T val = common::cuda::Cast<T>(common::cuda::Cast<float>(dy[plane]) /
                                      static_cast<float>(in_hw));
  T *dx_p = dx + plane * in_hw;
  for (int64_t i = lane; i < in_hw; i += kGroupSize) {
    dx_p[i] = val;
  }
}

template <typename T>
__global__ void AdaptiveAvgPool2dForwardKernel(const T *__restrict__ x,
                                               T *__restrict__ y, int64_t nc,
                                               int64_t in_h, int64_t in_w,
                                               int64_t out_h, int64_t out_w) {
  const int64_t total = nc * out_h * out_w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ow = idx % out_w;
  const int64_t tmp = idx / out_w;
  const int64_t oh = tmp % out_h;
  const int64_t plane = tmp / out_h;

  const int64_t h0 = AdaptiveStart(oh, out_h, in_h);
  const int64_t h1 = AdaptiveEnd(oh, out_h, in_h);
  const int64_t w0 = AdaptiveStart(ow, out_w, in_w);
  const int64_t w1 = AdaptiveEnd(ow, out_w, in_w);

  const T *x_p = x + plane * (in_h * in_w);
  float sum = 0.0f;
  for (int64_t ih = h0; ih < h1; ++ih) {
    for (int64_t iw = w0; iw < w1; ++iw) {
      sum += common::cuda::Cast<float>(x_p[ih * in_w + iw]);
    }
  }
  const float denom = static_cast<float>((h1 - h0) * (w1 - w0));
  y[idx] = common::cuda::Cast<T>(sum / denom);
}

template <typename T>
__global__ void AdaptiveAvgPool2dBackwardAccumFloatKernel(
    const T *__restrict__ dy, float *__restrict__ dx_fp32, int64_t nc,
    int64_t in_h, int64_t in_w, int64_t out_h, int64_t out_w) {
  const int64_t total = nc * out_h * out_w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ow = idx % out_w;
  const int64_t tmp = idx / out_w;
  const int64_t oh = tmp % out_h;
  const int64_t plane = tmp / out_h;

  const int64_t h0 = AdaptiveStart(oh, out_h, in_h);
  const int64_t h1 = AdaptiveEnd(oh, out_h, in_h);
  const int64_t w0 = AdaptiveStart(ow, out_w, in_w);
  const int64_t w1 = AdaptiveEnd(ow, out_w, in_w);

  const float val = common::cuda::Cast<float>(dy[idx]) /
                    static_cast<float>((h1 - h0) * (w1 - w0));
  float *dx_p = dx_fp32 + plane * (in_h * in_w);
  for (int64_t ih = h0; ih < h1; ++ih) {
    for (int64_t iw = w0; iw < w1; ++iw) {
      atomicAdd(dx_p + ih * in_w + iw, val);
    }
  }
}

cudaStream_t GetCurrentCudaStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}
}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w) {
  const auto shape = nn::ValidateNCHW(input, "CUDA MaxPool2dForward");
  const int64_t out_h =
      nn::ComputePool2dOutputSize(shape.h, kernel_h, stride_h, pad_h);
  const int64_t out_w =
      nn::ComputePool2dOutputSize(shape.w, kernel_w, stride_w, pad_w);

  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{shape.n, shape.c, out_h, out_w}, input->Dtype(),
      device);
  auto indices = std::make_shared<Tensor>(
      std::vector<int64_t>{shape.n, shape.c, out_h, out_w}, DataType::kINT64,
      device);

  const int64_t nc = shape.n * shape.c;
  const int64_t total = nc * out_h * out_w;
  const int num_blocks =
      static_cast<int>((total + kBlockSize - 1) / kBlockSize);
  const cudaStream_t stream = GetCurrentCudaStream(device);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        MaxPool2dForwardKernel<T><<<num_blocks, kBlockSize, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<int64_t *>(indices->DataPtr()), nc, shape.h, shape.w,
            out_h, out_w, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w);
      },
      "CUDA MaxPool2dForward");
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4U);
  auto device = grad_output->GetDevice();
  auto dtype = grad_output->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  const int64_t nc = input_dims[0] * input_dims[1];
  const int64_t in_hw = input_dims[2] * input_dims[3];
  const int64_t out_hw = grad_output->Dims()[2] * grad_output->Dims()[3];
  const int64_t total_out = nc * out_hw;
  const int num_blocks =
      static_cast<int>((total_out + kBlockSize - 1) / kBlockSize);

  auto grad_fp32 =
      std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, device);
  CUDA_CHECK(cudaMemsetAsync(grad_fp32->DataPtr(), 0, grad_fp32->SizeInBytes(),
                             stream));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        MaxPool2dBackwardAccumFloatKernel<T>
            <<<num_blocks, kBlockSize, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const int64_t *>(indices->DataPtr()),
                static_cast<float *>(grad_fp32->DataPtr()), nc, in_hw, out_hw);
      },
      "CUDA MaxPool2dBackward");

  if (dtype == DataType::kFLOAT32) {
    return grad_fp32;
  }
  auto grad_input = std::make_shared<Tensor>(input_dims, dtype, device);
  const int64_t total_in = nc * in_hw;
  const int cast_blocks =
      static_cast<int>((total_in + kBlockSize - 1) / kBlockSize);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        CastFloatToTypeKernel<T><<<cast_blocks, kBlockSize, 0, stream>>>(
            static_cast<const float *>(grad_fp32->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), total_in);
      },
      "CUDA MaxPool2dBackward Cast");
  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t out_h, int64_t out_w) {
  const auto shape = nn::ValidateNCHW(input, "CUDA AdaptiveAvgPool2dForward");
  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{shape.n, shape.c, out_h, out_w}, input->Dtype(),
      device);
  const int64_t nc = shape.n * shape.c;
  const cudaStream_t stream = GetCurrentCudaStream(device);

  if (out_h == 1 && out_w == 1) {
    const int64_t in_hw = shape.h * shape.w;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          if (in_hw <= 16) {
            constexpr int kGroup = 16;
            const int groups_per_block = kBlockSize / kGroup;
            const int blocks = static_cast<int>((nc + groups_per_block - 1) /
                                                groups_per_block);
            GlobalAvgPool2dGroupForwardKernel<kGroup, T>
                <<<blocks, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(output->DataPtr()), nc, in_hw);
          } else if (in_hw <= 64) {
            constexpr int kGroup = 32;
            const int groups_per_block = kBlockSize / kGroup;
            const int blocks = static_cast<int>((nc + groups_per_block - 1) /
                                                groups_per_block);
            GlobalAvgPool2dGroupForwardKernel<kGroup, T>
                <<<blocks, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(output->DataPtr()), nc, in_hw);
          } else {
            GlobalAvgPool2dForwardKernel<kBlockSize, T>
                <<<static_cast<int>(nc), kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(output->DataPtr()), in_hw);
          }
        },
        "CUDA GlobalAvgPool2dForward");
    return output;
  }

  const int64_t total = nc * out_h * out_w;
  const int num_blocks =
      static_cast<int>((total + kBlockSize - 1) / kBlockSize);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        AdaptiveAvgPool2dForwardKernel<T>
            <<<num_blocks, kBlockSize, 0, stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(output->DataPtr()), nc, shape.h, shape.w,
                out_h, out_w);
      },
      "CUDA AdaptiveAvgPool2dForward");
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4U);
  auto device = grad_output->GetDevice();
  auto dtype = grad_output->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  const int64_t nc = input_dims[0] * input_dims[1];
  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];
  const int64_t out_h = grad_output->Dims()[2];
  const int64_t out_w = grad_output->Dims()[3];

  if (out_h == 1 && out_w == 1) {
    auto grad_input = std::make_shared<Tensor>(input_dims, dtype, device);
    const int64_t in_hw = in_h * in_w;
    const int64_t total_in = nc * in_hw;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          if (in_hw <= 16) {
            constexpr int kGroup = 16;
            const int groups_per_block = kBlockSize / kGroup;
            const int blocks = static_cast<int>((nc + groups_per_block - 1) /
                                                groups_per_block);
            GlobalAvgPool2dGroupBackwardKernel<kGroup, T>
                <<<blocks, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()), nc, in_hw);
          } else if (in_hw <= 64) {
            constexpr int kGroup = 32;
            const int groups_per_block = kBlockSize / kGroup;
            const int blocks = static_cast<int>((nc + groups_per_block - 1) /
                                                groups_per_block);
            GlobalAvgPool2dGroupBackwardKernel<kGroup, T>
                <<<blocks, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()), nc, in_hw);
          } else {
            const int num_blocks =
                static_cast<int>((total_in + kBlockSize - 1) / kBlockSize);
            GlobalAvgPool2dBackwardKernel<T>
                <<<num_blocks, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()), nc, in_hw);
          }
        },
        "CUDA GlobalAvgPool2dBackward");
    return grad_input;
  }

  auto grad_fp32 =
      std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, device);
  CUDA_CHECK(cudaMemsetAsync(grad_fp32->DataPtr(), 0, grad_fp32->SizeInBytes(),
                             stream));
  const int64_t total_out = nc * out_h * out_w;
  const int num_blocks =
      static_cast<int>((total_out + kBlockSize - 1) / kBlockSize);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        AdaptiveAvgPool2dBackwardAccumFloatKernel<T>
            <<<num_blocks, kBlockSize, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<float *>(grad_fp32->DataPtr()), nc, in_h, in_w,
                out_h, out_w);
      },
      "CUDA AdaptiveAvgPool2dBackward");

  if (dtype == DataType::kFLOAT32) {
    return grad_fp32;
  }
  auto grad_input = std::make_shared<Tensor>(input_dims, dtype, device);
  const int64_t total_in = nc * in_h * in_w;
  const int cast_blocks =
      static_cast<int>((total_in + kBlockSize - 1) / kBlockSize);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        CastFloatToTypeKernel<T><<<cast_blocks, kBlockSize, 0, stream>>>(
            static_cast<const float *>(grad_fp32->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), total_in);
      },
      "CUDA AdaptiveAvgPool2dBackward Cast");
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_POOLING_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_POOLING_KERNEL(MaxPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(MaxPool2dBackward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CUDA_POOLING_KERNEL
