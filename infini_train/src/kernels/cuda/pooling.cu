#include "infini_train/src/kernels/common/pooling.h"

#include <stdint.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
__global__ void MaxForwardKernel(const float *x, float *y, int64_t *indices,
                                 int64_t count, pooling::Params p) {
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    pooling::MaxForwardAt(x, y, indices, i, p);
  }
}

__global__ void MaxBackwardKernel(const float *dy, const int64_t *indices,
                                  float *dx, int64_t count, pooling::Params p) {
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    dx[i] = pooling::MaxBackwardAt(dy, indices, i, p);
  }
}

__global__ void AverageForwardKernel(const float *x, float *y, int64_t count,
                                     pooling::Params p) {
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    y[i] = pooling::AverageForwardAt(x, i, p);
  }
}

__global__ void AverageBackwardKernel(const float *dy, float *dx, int64_t count,
                                      pooling::Params p) {
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    dx[i] = pooling::AverageBackwardAt(dy, i, p);
  }
}

pooling::Params ParamsFor(const std::shared_ptr<Tensor> &input, int64_t oh,
                          int64_t ow, int64_t kernel = 0, int64_t stride = 0,
                          int64_t padding = 0) {
  return {input->Dims()[2], input->Dims()[3], oh, ow, kernel, stride, padding};
}

std::vector<int64_t> OutputDims(const std::shared_ptr<Tensor> &input,
                                int64_t oh, int64_t ow) {
  return {input->Dims()[0], input->Dims()[1], oh, ow};
}

cudaStream_t CurrentStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

unsigned int Blocks(size_t count) {
  return static_cast<unsigned int>(
      std::min((count + 255) / 256, size_t{65535}));
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel, int64_t stride,
    int64_t padding) {
  core::DeviceGuard guard(input->GetDevice());
  const int64_t oh = (input->Dims()[2] + 2 * padding - kernel) / stride + 1;
  const int64_t ow = (input->Dims()[3] + 2 * padding - kernel) / stride + 1;
  const auto dims = OutputDims(input, oh, ow);
  auto output =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, input->GetDevice());
  auto indices =
      std::make_shared<Tensor>(dims, DataType::kINT64, input->GetDevice());
  const auto p = ParamsFor(input, oh, ow, kernel, stride, padding);
  const auto count = output->NumElements();
  if (count != 0) {
    MaxForwardKernel<<<Blocks(count), 256, 0,
                       CurrentStream(input->GetDevice())>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<float *>(output->DataPtr()),
        static_cast<int64_t *>(indices->DataPtr()), count, p);
    CUDA_CHECK(cudaGetLastError());
  }
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &indices,
    const std::shared_ptr<Tensor> &grad_output, int64_t kernel, int64_t stride,
    int64_t padding) {
  core::DeviceGuard guard(input->GetDevice());
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  const auto p = ParamsFor(input, grad_output->Dims()[2],
                           grad_output->Dims()[3], kernel, stride, padding);
  const auto count = input->NumElements();
  if (count != 0) {
    MaxBackwardKernel<<<Blocks(count), 256, 0,
                        CurrentStream(input->GetDevice())>>>(
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<const int64_t *>(indices->DataPtr()),
        static_cast<float *>(grad_input->DataPtr()), count, p);
    CUDA_CHECK(cudaGetLastError());
  }
  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t oh, int64_t ow) {
  core::DeviceGuard guard(input->GetDevice());
  auto output = std::make_shared<Tensor>(
      OutputDims(input, oh, ow), DataType::kFLOAT32, input->GetDevice());
  const auto p = ParamsFor(input, oh, ow);
  const auto count = output->NumElements();
  if (count != 0) {
    AverageForwardKernel<<<Blocks(count), 256, 0,
                           CurrentStream(input->GetDevice())>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<float *>(output->DataPtr()), count, p);
    CUDA_CHECK(cudaGetLastError());
  }
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  core::DeviceGuard guard(input->GetDevice());
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  const auto p =
      ParamsFor(input, grad_output->Dims()[2], grad_output->Dims()[3]);
  const auto count = input->NumElements();
  if (count != 0) {
    AverageBackwardKernel<<<Blocks(count), 256, 0,
                            CurrentStream(input->GetDevice())>>>(
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(grad_input->DataPtr()), count, p);
    CUDA_CHECK(cudaGetLastError());
  }
  return grad_input;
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
