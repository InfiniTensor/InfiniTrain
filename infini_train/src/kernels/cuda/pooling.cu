#include "infini_train/src/kernels/common/pooling.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <math_constants.h>

namespace infini_train::kernels::cuda {
namespace {
constexpr int kThreads = 256;

cudaStream_t PoolStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

int PoolBlocks(int64_t count) {
  return static_cast<int>(
      std::min<int64_t>((count + kThreads - 1) / kThreads, 4096));
}

template <typename T>
__global__ void MaxPoolForwardKernel(const T *input, T *output,
                                     int64_t *indices, Pool2dGeometry shape,
                                     int64_t count) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t plane = index / (shape.output_h * shape.output_w);
    const int64_t hstart =
        index / shape.output_w % shape.output_h * shape.stride_h - shape.pad_h;
    const int64_t wstart =
        index % shape.output_w * shape.stride_w - shape.pad_w;
    float maximum = -CUDART_INF_F;
    int64_t selected = -1;
    for (int64_t h = max(hstart, int64_t{0});
         h < min(hstart + shape.kernel_h, shape.height); ++h) {
      for (int64_t w = max(wstart, int64_t{0});
           w < min(wstart + shape.kernel_w, shape.width); ++w) {
        const int64_t offset = (plane * shape.height + h) * shape.width + w;
        const float value = input[offset];
        if (selected < 0 || value > maximum || isnan(value)) {
          maximum = value;
          selected = offset;
        }
      }
    }
    output[index] = maximum;
    indices[index] = selected;
  }
}

template <typename T>
__global__ void MaxPoolBackwardKernel(const T *gradient, const int64_t *indices,
                                      float *output, int64_t count) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    atomicAdd(output + indices[index], static_cast<float>(gradient[index]));
  }
}

template <bool Backward, typename T>
__global__ void AdaptiveAvgPoolKernel(const T *input, T *output,
                                      Pool2dGeometry shape, int64_t count) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t plane = index / (shape.output_h * shape.output_w);
    const int64_t oh = index / shape.output_w % shape.output_h;
    const int64_t ow = index % shape.output_w;
    const int64_t hstart = oh * shape.height / shape.output_h;
    const int64_t hend =
        ((oh + 1) * shape.height + shape.output_h - 1) / shape.output_h;
    const int64_t wstart = ow * shape.width / shape.output_w;
    const int64_t wend =
        ((ow + 1) * shape.width + shape.output_w - 1) / shape.output_w;
    const float area = static_cast<float>((hend - hstart) * (wend - wstart));
    float sum = 0.0f;
    for (int64_t h = hstart; h < hend; ++h) {
      for (int64_t w = wstart; w < wend; ++w) {
        const int64_t offset = (plane * shape.height + h) * shape.width + w;
        if constexpr (Backward) {
          atomicAdd(output + offset, static_cast<float>(input[index]) / area);
        } else {
          sum += static_cast<float>(input[offset]);
        }
      }
    }
    if constexpr (!Backward) {
      output[index] = sum / area;
    }
  }
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, std::array<int64_t, 2> kernel_size,
    std::array<int64_t, 2> stride, std::array<int64_t, 2> padding) {
  ValidatePoolTensor(input);
  const Pool2dGeometry shape(input->Dims(), kernel_size, stride, padding);
  const auto device = input->GetDevice();
  auto output =
      std::make_shared<Tensor>(shape.OutputDims(), input->Dtype(), device);
  auto indices =
      std::make_shared<Tensor>(shape.OutputDims(), DataType::kINT64, device);
  if (input->Dtype() == DataType::kBFLOAT16) {
    MaxPoolForwardKernel<<<PoolBlocks(output->NumElements()), kThreads, 0,
                           PoolStream(device)>>>(
        static_cast<const __nv_bfloat16 *>(input->DataPtr()),
        static_cast<__nv_bfloat16 *>(output->DataPtr()),
        static_cast<int64_t *>(indices->DataPtr()), shape,
        output->NumElements());
  } else {
    MaxPoolForwardKernel<<<PoolBlocks(output->NumElements()), kThreads, 0,
                           PoolStream(device)>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<float *>(output->DataPtr()),
        static_cast<int64_t *>(indices->DataPtr()), shape,
        output->NumElements());
  }
  CUDA_CHECK(cudaGetLastError());
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &gradient,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  ValidatePoolGradient(gradient, indices);
  const auto device = gradient->GetDevice();
  auto result =
      std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, device);
  result->Fill(0.0f);
  if (gradient->Dtype() == DataType::kBFLOAT16) {
    MaxPoolBackwardKernel<<<PoolBlocks(gradient->NumElements()), kThreads, 0,
                            PoolStream(device)>>>(
        static_cast<const __nv_bfloat16 *>(gradient->DataPtr()),
        static_cast<const int64_t *>(indices->DataPtr()),
        static_cast<float *>(result->DataPtr()), gradient->NumElements());
  } else {
    MaxPoolBackwardKernel<<<PoolBlocks(gradient->NumElements()), kThreads, 0,
                            PoolStream(device)>>>(
        static_cast<const float *>(gradient->DataPtr()),
        static_cast<const int64_t *>(indices->DataPtr()),
        static_cast<float *>(result->DataPtr()), gradient->NumElements());
  }
  CUDA_CHECK(cudaGetLastError());
  if (gradient->Dtype() == DataType::kBFLOAT16) {
    return std::make_shared<Tensor>(result->To(DataType::kBFLOAT16));
  }
  return result;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, std::array<int64_t, 2> output_size) {
  ValidatePoolTensor(input);
  const Pool2dGeometry shape(input->Dims(), output_size);
  const auto device = input->GetDevice();
  auto output =
      std::make_shared<Tensor>(shape.OutputDims(), input->Dtype(), device);
  if (input->Dtype() == DataType::kBFLOAT16) {
    AdaptiveAvgPoolKernel<false><<<PoolBlocks(output->NumElements()), kThreads,
                                   0, PoolStream(device)>>>(
        static_cast<const __nv_bfloat16 *>(input->DataPtr()),
        static_cast<__nv_bfloat16 *>(output->DataPtr()), shape,
        output->NumElements());
  } else {
    AdaptiveAvgPoolKernel<false><<<PoolBlocks(output->NumElements()), kThreads,
                                   0, PoolStream(device)>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<float *>(output->DataPtr()), shape, output->NumElements());
  }
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &gradient,
    const std::vector<int64_t> &input_dims) {
  ValidatePoolTensor(gradient);
  const Pool2dGeometry shape(input_dims,
                             {gradient->Dims()[2], gradient->Dims()[3]});
  const auto device = gradient->GetDevice();
  auto result =
      std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, device);
  result->Fill(0.0f);
  auto accumulation_gradient = gradient;
  if (gradient->Dtype() == DataType::kBFLOAT16) {
    accumulation_gradient =
        std::make_shared<Tensor>(gradient->To(DataType::kFLOAT32));
  }
  AdaptiveAvgPoolKernel<true><<<PoolBlocks(gradient->NumElements()), kThreads,
                                0, PoolStream(device)>>>(
      static_cast<const float *>(accumulation_gradient->DataPtr()),
      static_cast<float *>(result->DataPtr()), shape, gradient->NumElements());
  CUDA_CHECK(cudaGetLastError());
  if (gradient->Dtype() == DataType::kBFLOAT16) {
    return std::make_shared<Tensor>(result->To(DataType::kBFLOAT16));
  }
  return result;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, MaxPool2dForward,
                infini_train::kernels::cuda::MaxPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, MaxPool2dBackward,
                infini_train::kernels::cuda::MaxPool2dBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                AdaptiveAvgPool2dForward,
                infini_train::kernels::cuda::AdaptiveAvgPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                AdaptiveAvgPool2dBackward,
                infini_train::kernels::cuda::AdaptiveAvgPool2dBackward)
