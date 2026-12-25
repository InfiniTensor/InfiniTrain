#include "infini_train/include/autograd/conv.h"

#include <stdint.h>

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
using autograd::Conv2dGeometry;

struct Shape {
  int64_t batch;
  int64_t in_channels;
  int64_t in_height;
  int64_t in_width;
  int64_t out_channels;
  int64_t out_height;
  int64_t out_width;
  int64_t kernel_height;
  int64_t kernel_width;
  int64_t in_per_group;
  int64_t out_per_group;
  int64_t stride;
  int64_t padding;
};

Shape MakeShape(const Conv2dGeometry &dims) {
  return {dims.input[0],
          dims.input[1],
          dims.input[2],
          dims.input[3],
          dims.output[1],
          dims.output[2],
          dims.output[3],
          dims.weight[2],
          dims.weight[3],
          dims.weight[1],
          dims.output[1] / dims.groups,
          dims.stride,
          dims.padding};
}

__device__ int64_t Offset(int64_t plane, int64_t row, int64_t col,
                          int64_t height, int64_t width) {
  return (plane * height + row) * width + col;
}

__global__ void ConvForwardKernel(const float *input, const float *weight,
                                  const float *bias, float *output, Shape shape,
                                  int64_t count) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += step) {
    const auto col = idx % shape.out_width;
    const auto row = idx / shape.out_width % shape.out_height;
    const auto plane = idx / shape.out_width / shape.out_height;
    const auto channel = plane % shape.out_channels;
    const auto batch = plane / shape.out_channels;
    const auto group = channel / shape.out_per_group;
    float sum = bias ? bias[channel] : 0.0f;
    for (int64_t local = 0; local < shape.in_per_group; ++local) {
      const auto input_plane =
          batch * shape.in_channels + group * shape.in_per_group + local;
      const auto weight_plane = channel * shape.in_per_group + local;
      for (int64_t kr = 0; kr < shape.kernel_height; ++kr) {
        const auto ir = row * shape.stride + kr - shape.padding;
        if (ir < 0 || ir >= shape.in_height) {
          continue;
        }
        for (int64_t kc = 0; kc < shape.kernel_width; ++kc) {
          const auto ic = col * shape.stride + kc - shape.padding;
          if (ic >= 0 && ic < shape.in_width) {
            sum += input[Offset(input_plane, ir, ic, shape.in_height,
                                shape.in_width)] *
                   weight[Offset(weight_plane, kr, kc, shape.kernel_height,
                                 shape.kernel_width)];
          }
        }
      }
    }
    output[idx] = sum;
  }
}

__global__ void ConvInputGradKernel(const float *upstream, const float *weight,
                                    float *gradient, Shape shape,
                                    int64_t count) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += step) {
    const auto col = idx % shape.in_width;
    const auto row = idx / shape.in_width % shape.in_height;
    const auto plane = idx / shape.in_width / shape.in_height;
    const auto channel = plane % shape.in_channels;
    const auto batch = plane / shape.in_channels;
    const auto local = channel % shape.in_per_group;
    const auto first = channel / shape.in_per_group * shape.out_per_group;
    float sum = 0.0f;
    for (int64_t oc = first; oc < first + shape.out_per_group; ++oc) {
      for (int64_t kr = 0; kr < shape.kernel_height; ++kr) {
        const auto nr = row - kr + shape.padding;
        if (nr < 0 || nr % shape.stride ||
            nr / shape.stride >= shape.out_height) {
          continue;
        }
        for (int64_t kc = 0; kc < shape.kernel_width; ++kc) {
          const auto nc = col - kc + shape.padding;
          if (nc >= 0 && nc % shape.stride == 0 &&
              nc / shape.stride < shape.out_width) {
            sum += upstream[Offset(batch * shape.out_channels + oc,
                                   nr / shape.stride, nc / shape.stride,
                                   shape.out_height, shape.out_width)] *
                   weight[Offset(oc * shape.in_per_group + local, kr, kc,
                                 shape.kernel_height, shape.kernel_width)];
          }
        }
      }
    }
    gradient[idx] = sum;
  }
}

__global__ void ConvWeightGradKernel(const float *upstream, const float *input,
                                     float *gradient, Shape shape,
                                     int64_t count) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += step) {
    const auto kc = idx % shape.kernel_width;
    const auto kr = idx / shape.kernel_width % shape.kernel_height;
    const auto plane = idx / shape.kernel_width / shape.kernel_height;
    const auto oc = plane / shape.in_per_group;
    const auto ic = oc / shape.out_per_group * shape.in_per_group +
                    plane % shape.in_per_group;
    float sum = 0.0f;
    for (int64_t batch = 0; batch < shape.batch; ++batch) {
      for (int64_t row = 0; row < shape.out_height; ++row) {
        const auto ir = row * shape.stride + kr - shape.padding;
        if (ir < 0 || ir >= shape.in_height) {
          continue;
        }
        for (int64_t col = 0; col < shape.out_width; ++col) {
          const auto input_col = col * shape.stride + kc - shape.padding;
          if (input_col >= 0 && input_col < shape.in_width) {
            sum += upstream[Offset(batch * shape.out_channels + oc, row, col,
                                   shape.out_height, shape.out_width)] *
                   input[Offset(batch * shape.in_channels + ic, ir, input_col,
                                shape.in_height, shape.in_width)];
          }
        }
      }
    }
    gradient[idx] = sum;
  }
}

__global__ void ConvBiasGradKernel(const float *upstream, float *gradient,
                                   Shape shape) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const auto spatial = shape.out_height * shape.out_width;
  for (int64_t oc = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       oc < shape.out_channels; oc += step) {
    float sum = 0.0f;
    for (int64_t batch = 0; batch < shape.batch; ++batch) {
      const auto offset = (batch * shape.out_channels + oc) * spatial;
      for (int64_t idx = 0; idx < spatial; ++idx) {
        sum += upstream[offset + idx];
      }
    }
    gradient[oc] = sum;
  }
}

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      const Conv2dGeometry &geometry) {
  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto output =
      std::make_shared<Tensor>(geometry.output, DataType::kFLOAT32, device);
  ConvForwardKernel<<<vision::Blocks(output->NumElements()), vision::kThreads,
                      0, vision::Stream(device)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(weight->DataPtr()),
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr,
      static_cast<float *>(output->DataPtr()), MakeShape(geometry),
      output->NumElements());
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::vector<std::shared_ptr<Tensor>> Conv2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const Conv2dGeometry &geometry, const std::vector<bool> &needs) {
  const auto device = grad_output->GetDevice();
  core::DeviceGuard guard(device);
  const auto stream = vision::Stream(device);
  const auto shape = MakeShape(geometry);
  const auto *upstream = static_cast<const float *>(grad_output->DataPtr());
  std::vector<std::shared_ptr<Tensor>> gradients(needs.size());
  if (needs[0]) {
    auto &grad = gradients[0];
    grad = std::make_shared<Tensor>(geometry.input, DataType::kFLOAT32, device);
    ConvInputGradKernel<<<vision::Blocks(grad->NumElements()), vision::kThreads,
                          0, stream>>>(
        upstream, static_cast<const float *>(weight->DataPtr()),
        static_cast<float *>(grad->DataPtr()), shape, grad->NumElements());
    CUDA_CHECK(cudaGetLastError());
  }
  if (needs[1]) {
    auto &grad = gradients[1];
    grad =
        std::make_shared<Tensor>(geometry.weight, DataType::kFLOAT32, device);
    ConvWeightGradKernel<<<vision::Blocks(grad->NumElements()),
                           vision::kThreads, 0, stream>>>(
        upstream, static_cast<const float *>(input->DataPtr()),
        static_cast<float *>(grad->DataPtr()), shape, grad->NumElements());
    CUDA_CHECK(cudaGetLastError());
  }
  if (needs.size() == 3 && needs[2]) {
    auto &grad = gradients[2];
    grad = std::make_shared<Tensor>(std::vector<int64_t>{shape.out_channels},
                                    DataType::kFLOAT32, device);
    ConvBiasGradKernel<<<vision::Blocks(grad->NumElements()), vision::kThreads,
                         0, stream>>>(
        upstream, static_cast<float *>(grad->DataPtr()), shape);
    CUDA_CHECK(cudaGetLastError());
  }
  return gradients;
}
}  // namespace
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Conv2dForward,
                infini_train::kernels::cuda::Conv2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Conv2dBackward,
                infini_train::kernels::cuda::Conv2dBackward)
