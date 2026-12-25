#include <stdint.h>

#include <limits>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/vision_launch.cuh"

namespace infini_train::kernels::cuda {
namespace {
__global__ void MaxPoolForwardKernel(const float *input, float *output,
                                     int64_t *indices, int64_t height,
                                     int64_t width, int64_t out_height,
                                     int64_t out_width, int64_t kernel,
                                     int64_t stride, int64_t padding,
                                     int64_t count) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += step) {
    const auto col_start = idx % out_width * stride - padding;
    const auto row_start = idx / out_width % out_height * stride - padding;
    const auto plane = idx / out_width / out_height;
    float best = -std::numeric_limits<float>::infinity();
    int64_t chosen = -1;
    for (auto row = row_start < 0 ? 0 : row_start;
         row < height && row < row_start + kernel; ++row) {
      for (auto col = col_start < 0 ? 0 : col_start;
           col < width && col < col_start + kernel; ++col) {
        const auto index = (plane * height + row) * width + col;
        const auto value = input[index];
        if (chosen < 0 || value > best || isnan(value)) {
          chosen = index;
          best = value;
        }
      }
    }
    output[idx] = best;
    if (indices) {
      indices[idx] = chosen;
    }
  }
}

__global__ void MaxPoolBackwardKernel(const float *upstream,
                                      const int64_t *indices, float *gradient,
                                      int64_t count) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += step) {
    if (indices[idx] >= 0) {
      atomicAdd(gradient + indices[idx], upstream[idx]);
    }
  }
}

std::vector<std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &output_dims, int64_t kernel, int64_t stride,
    int64_t padding, bool save) {
  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  const auto &dims = input->Dims();
  auto output =
      std::make_shared<Tensor>(output_dims, DataType::kFLOAT32, device);
  auto indices =
      save ? std::make_shared<Tensor>(output_dims, DataType::kINT64, device)
           : nullptr;
  MaxPoolForwardKernel<<<vision::Blocks(output->NumElements()),
                         vision::kThreads, 0, vision::Stream(device)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(output->DataPtr()),
      indices ? static_cast<int64_t *>(indices->DataPtr()) : nullptr, dims[2],
      dims[3], output_dims[2], output_dims[3], kernel, stride, padding,
      output->NumElements());
  CUDA_CHECK(cudaGetLastError());
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  const auto device = grad_output->GetDevice();
  core::DeviceGuard guard(device);
  const auto stream = vision::Stream(device);
  auto gradient =
      std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, device);
  CUDA_CHECK(
      cudaMemsetAsync(gradient->DataPtr(), 0, gradient->SizeInBytes(), stream));
  MaxPoolBackwardKernel<<<vision::Blocks(grad_output->NumElements()),
                          vision::kThreads, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<const int64_t *>(indices->DataPtr()),
      static_cast<float *>(gradient->DataPtr()), grad_output->NumElements());
  CUDA_CHECK(cudaGetLastError());
  return gradient;
}
}  // namespace
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, MaxPool2dForward,
                infini_train::kernels::cuda::MaxPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, MaxPool2dBackward,
                infini_train::kernels::cuda::MaxPool2dBackward)
