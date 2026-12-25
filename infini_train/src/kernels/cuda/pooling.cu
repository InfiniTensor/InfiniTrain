#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {

__device__ __forceinline__ int64_t AdaptiveStartIdx(int64_t out_idx,
                                                    int64_t in_size,
                                                    int64_t out_size) {
  return (out_idx * in_size) / out_size;
}

__device__ __forceinline__ int64_t AdaptiveEndIdx(int64_t out_idx,
                                                  int64_t in_size,
                                                  int64_t out_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}

template <typename T>
__global__ void MaxPool2dForwardKernel(
    const T *__restrict__ input, T *__restrict__ output,
    int64_t *__restrict__ indices, int64_t nc, int64_t in_h, int64_t in_w,
    int64_t out_h, int64_t out_w, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w) {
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

  const int64_t h_start_raw = oh * stride_h - padding_h;
  const int64_t w_start_raw = ow * stride_w - padding_w;
  const int64_t h_end_raw = h_start_raw + kernel_h;
  const int64_t w_end_raw = w_start_raw + kernel_w;
  const int64_t h_start = h_start_raw < 0 ? 0 : h_start_raw;
  const int64_t w_start = w_start_raw < 0 ? 0 : w_start_raw;
  const int64_t h_end = h_end_raw > in_h ? in_h : h_end_raw;
  const int64_t w_end = w_end_raw > in_w ? in_w : w_end_raw;

  const T *x_plane = input + plane * in_h * in_w;
  float max_val = -INFINITY;
  int64_t max_idx = h_start * in_w + w_start;

  for (int64_t ih = h_start; ih < h_end; ++ih) {
    for (int64_t iw = w_start; iw < w_end; ++iw) {
      const int64_t offset = ih * in_w + iw;
      const float val = common::cuda::Cast<float>(x_plane[offset]);
      if (val > max_val) {
        max_val = val;
        max_idx = offset;
      }
    }
  }

  output[idx] = common::cuda::Cast<T>(max_val);
  indices[idx] = max_idx;
}

template <typename T>
__global__ void MaxPool2dBackwardKernel(const T *__restrict__ grad_output,
                                        const int64_t *__restrict__ indices,
                                        T *__restrict__ grad_input, int64_t nc,
                                        int64_t in_hw, int64_t out_hw) {
  const int64_t total_out = nc * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_out) {
    return;
  }

  const int64_t plane = idx / out_hw;
  const int64_t in_offset = plane * in_hw + indices[idx];
  common::cuda::fastAtomicAdd(grad_input, in_offset, nc * in_hw,
                              grad_output[idx], true);
}

template <int kLanes, typename T>
__global__ void GlobalAvgPool2dForwardWarpKernel(const T *__restrict__ input,
                                                 T *__restrict__ output,
                                                 int64_t nc, int64_t in_hw) {
  static_assert(kLanes == 16 || kLanes == 32);
  const int64_t global_tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t plane = global_tid / kLanes;
  const int lane = static_cast<int>(global_tid & (kLanes - 1));

  float sum = 0.0f;
  if (plane < nc) {
    const T *x_plane = input + plane * in_hw;
    for (int64_t i = lane; i < in_hw; i += kLanes) {
      sum += common::cuda::Cast<float>(x_plane[i]);
    }
  }
#pragma unroll
  for (int offset = kLanes >> 1; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  if (plane < nc && lane == 0) {
    output[plane] = common::cuda::Cast<T>(sum / static_cast<float>(in_hw));
  }
}

template <typename T>
__global__ void AdaptiveAvgPool2dForwardKernel(const T *__restrict__ input,
                                               T *__restrict__ output,
                                               int64_t nc, int64_t in_h,
                                               int64_t in_w, int64_t out_h,
                                               int64_t out_w) {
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

  const int64_t h_start = AdaptiveStartIdx(oh, in_h, out_h);
  const int64_t h_end = AdaptiveEndIdx(oh, in_h, out_h);
  const int64_t w_start = AdaptiveStartIdx(ow, in_w, out_w);
  const int64_t w_end = AdaptiveEndIdx(ow, in_w, out_w);

  const T *x_plane = input + plane * in_h * in_w;
  float sum = 0.0f;
  for (int64_t ih = h_start; ih < h_end; ++ih) {
    for (int64_t iw = w_start; iw < w_end; ++iw) {
      sum += common::cuda::Cast<float>(x_plane[ih * in_w + iw]);
    }
  }
  const float denom = static_cast<float>((h_end - h_start) * (w_end - w_start));
  output[idx] = common::cuda::Cast<T>(sum / denom);
}

template <typename T>
__global__ void GlobalAvgPool2dBackwardKernel(const T *__restrict__ grad_output,
                                              T *__restrict__ grad_input,
                                              int64_t nc, int64_t in_hw) {
  const int64_t total = nc * in_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t plane = idx / in_hw;
  const float val =
      common::cuda::Cast<float>(grad_output[plane]) / static_cast<float>(in_hw);
  grad_input[idx] = common::cuda::Cast<T>(val);
}

template <typename T>
__global__ void AdaptiveAvgPool2dBackwardKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input, int64_t nc,
    int64_t in_h, int64_t in_w, int64_t out_h, int64_t out_w) {
  const int64_t total = nc * in_h * in_w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t iw = idx % in_w;
  const int64_t tmp = idx / in_w;
  const int64_t ih = tmp % in_h;
  const int64_t plane = tmp / in_h;

  const int64_t oh_start = (ih * out_h) / in_h;
  const int64_t oh_end = ((ih + 1) * out_h - 1) / in_h;
  const int64_t ow_start = (iw * out_w) / in_w;
  const int64_t ow_end = ((iw + 1) * out_w - 1) / in_w;

  const T *dy_plane = grad_output + plane * out_h * out_w;
  float grad_sum = 0.0f;
  for (int64_t oh = oh_start; oh <= oh_end; ++oh) {
    const int64_t h_len =
        AdaptiveEndIdx(oh, in_h, out_h) - AdaptiveStartIdx(oh, in_h, out_h);
    for (int64_t ow = ow_start; ow <= ow_end; ++ow) {
      const int64_t w_len =
          AdaptiveEndIdx(ow, in_w, out_w) - AdaptiveStartIdx(ow, in_w, out_w);
      grad_sum += common::cuda::Cast<float>(dy_plane[oh * out_w + ow]) /
                  static_cast<float>(h_len * w_len);
    }
  }
  grad_input[idx] = common::cuda::Cast<T>(grad_sum);
}

}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w) {
  const auto in_shape = nn::vision::ValidateNCHWInput(input, "MaxPool2d");
  const auto [out_h, out_w] = nn::vision::ComputePool2dOutputHW(
      in_shape.h, in_shape.w, kernel_h, kernel_w, stride_h, stride_w, padding_h,
      padding_w, "MaxPool2d");

  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  const std::vector<int64_t> out_dims{in_shape.n, in_shape.c, out_h, out_w};
  auto output = std::make_shared<Tensor>(out_dims, dtype, device);
  auto indices = std::make_shared<Tensor>(out_dims, DataType::kINT64, device);

  const int64_t nc = in_shape.n * in_shape.c;
  const int64_t total = nc * out_h * out_w;
  constexpr int kThreads = 256;
  const int num_blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        MaxPool2dForwardKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<int64_t *>(indices->DataPtr()), nc, in_shape.h,
            in_shape.w, out_h, out_w, kernel_h, kernel_w, stride_h, stride_w,
            padding_h, padding_w);
      },
      "CUDA MaxPool2dForward");

  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4U);
  CHECK_EQ(static_cast<int>(indices->Dtype()),
           static_cast<int>(DataType::kINT64));
  const auto out_shape =
      nn::vision::ValidateNCHWInput(grad_output, "MaxPool2dBackward");
  CHECK(indices->Dims() == grad_output->Dims())
      << "MaxPool2dBackward: indices and grad_output shapes must match";

  const auto device = grad_output->GetDevice();
  const auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(input_dims, dtype, device);
  grad_input->Fill(0.0);

  const int64_t nc = input_dims[0] * input_dims[1];
  const int64_t in_hw = input_dims[2] * input_dims[3];
  const int64_t out_hw = out_shape.h * out_shape.w;
  const int64_t total_out = nc * out_hw;

  constexpr int kThreads = 256;
  const int num_blocks =
      static_cast<int>((total_out + kThreads - 1) / kThreads);
  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        MaxPool2dBackwardKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<const int64_t *>(indices->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), nc, in_hw, out_hw);
      },
      "CUDA MaxPool2dBackward");

  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t output_h, int64_t output_w) {
  const auto in_shape =
      nn::vision::ValidateNCHWInput(input, "AdaptiveAvgPool2d");
  nn::vision::ValidateAdaptivePool2dOutputSize(output_h, output_w);

  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{in_shape.n, in_shape.c, output_h, output_w}, dtype,
      device);

  const int64_t nc = in_shape.n * in_shape.c;
  const int64_t in_hw = in_shape.h * in_shape.w;
  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        if (output_h == 1 && output_w == 1) {
          constexpr int kThreads = 256;
          if (in_hw <= 16) {
            constexpr int kLanes = 16;
            const int num_blocks =
                static_cast<int>((nc * kLanes + kThreads - 1) / kThreads);
            GlobalAvgPool2dForwardWarpKernel<kLanes>
                <<<num_blocks, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(output->DataPtr()), nc, in_hw);
          } else {
            constexpr int kLanes = 32;
            const int num_blocks =
                static_cast<int>((nc * kLanes + kThreads - 1) / kThreads);
            GlobalAvgPool2dForwardWarpKernel<kLanes>
                <<<num_blocks, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(output->DataPtr()), nc, in_hw);
          }
        } else {
          constexpr int kThreads = 256;
          const int64_t total = nc * output_h * output_w;
          const int num_blocks =
              static_cast<int>((total + kThreads - 1) / kThreads);
          AdaptiveAvgPool2dForwardKernel<<<num_blocks, kThreads, 0,
                                           cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), nc, in_shape.h, in_shape.w,
              output_h, output_w);
        }
      },
      "CUDA AdaptiveAvgPool2dForward");

  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4U);
  const auto out_shape =
      nn::vision::ValidateNCHWInput(grad_output, "AdaptiveAvgPool2dBackward");

  const auto device = grad_output->GetDevice();
  const auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(input_dims, dtype, device);

  const int64_t nc = input_dims[0] * input_dims[1];
  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];
  const int64_t total = nc * in_h * in_w;
  constexpr int kThreads = 256;
  const int num_blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        if (out_shape.h == 1 && out_shape.w == 1) {
          GlobalAvgPool2dBackwardKernel<<<num_blocks, kThreads, 0,
                                          cuda_stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), nc, in_h * in_w);
        } else {
          AdaptiveAvgPool2dBackwardKernel<<<num_blocks, kThreads, 0,
                                            cuda_stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), nc, in_h, in_w,
              out_shape.h, out_shape.w);
        }
      },
      "CUDA AdaptiveAvgPool2dBackward");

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
