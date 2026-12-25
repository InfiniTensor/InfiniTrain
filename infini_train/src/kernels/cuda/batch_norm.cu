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
using Tensors = std::vector<std::shared_ptr<Tensor>>;

__device__ int64_t ChannelIndex(int64_t sample, int64_t channel,
                                int64_t channels, int64_t plane) {
  return (sample / plane * channels + channel) * plane + sample % plane;
}

__global__ void BatchNormForwardKernel(
    const float *input, const float *scale, const float *shift, float *output,
    float *normalized, float *inverse, float *running_mean, float *running_var,
    int64_t *batches, int64_t channels, int64_t plane, int64_t samples,
    float eps, float momentum, bool training) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t channel =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       channel < channels; channel += step) {
    double mean = running_mean[channel];
    double variance = running_var[channel];
    if (training) {
      double sum = 0.0;
      for (int64_t sample = 0; sample < samples; ++sample) {
        sum += input[ChannelIndex(sample, channel, channels, plane)];
      }
      mean = sum / samples;
      double squared = 0.0;
      for (int64_t sample = 0; sample < samples; ++sample) {
        const auto delta =
            input[ChannelIndex(sample, channel, channels, plane)] - mean;
        squared += delta * delta;
      }
      variance = squared / samples;
      running_mean[channel] =
          (1.0f - momentum) * running_mean[channel] + momentum * mean;
      running_var[channel] = (1.0f - momentum) * running_var[channel] +
                             momentum * squared / (samples - 1);
      if (channel == 0) {
        ++*batches;
      }
    }
    const float factor = 1.0 / sqrt(variance + eps);
    if (inverse) {
      inverse[channel] = factor;
    }
    for (int64_t sample = 0; sample < samples; ++sample) {
      const auto index = ChannelIndex(sample, channel, channels, plane);
      const float value = (input[index] - mean) * factor;
      if (normalized) {
        normalized[index] = value;
      }
      output[index] = scale ? value * scale[channel] + shift[channel] : value;
    }
  }
}

__global__ void BatchNormBackwardKernel(
    const float *upstream, const float *normalized, const float *inverse,
    const float *scale, float *dx, float *dw, float *db, int64_t channels,
    int64_t plane, int64_t samples, bool training) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t channel =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       channel < channels; channel += step) {
    double sum = 0.0;
    double dot = 0.0;
    if (db || dw || (dx && training)) {
      for (int64_t sample = 0; sample < samples; ++sample) {
        const auto index = ChannelIndex(sample, channel, channels, plane);
        sum += upstream[index];
        if (dw || (dx && training)) {
          dot += static_cast<double>(upstream[index]) * normalized[index];
        }
      }
    }
    if (db) {
      db[channel] = sum;
    }
    if (dw) {
      dw[channel] = dot;
    }
    if (dx) {
      const float factor = inverse[channel] * (scale ? scale[channel] : 1.0f);
      for (int64_t sample = 0; sample < samples; ++sample) {
        const auto index = ChannelIndex(sample, channel, channels, plane);
        const auto centered = training ? upstream[index] - sum / samples -
                                             normalized[index] * dot / samples
                                       : upstream[index];
        dx[index] = factor * centered;
      }
    }
  }
}

float *Data(const std::shared_ptr<Tensor> &tensor) {
  return tensor ? static_cast<float *>(tensor->DataPtr()) : nullptr;
}

Tensors BatchNorm2dForward(const Tensors &inputs, const Tensors &buffers,
                           float eps, float momentum, bool training,
                           bool save) {
  const auto &input = inputs.front();
  const auto &dims = input->Dims();
  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  const auto channels = dims[1];
  const auto samples = input->NumElements() / channels;
  if (training) {
    CHECK_GT(samples, 1);
  }
  auto result = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  auto normalized =
      save ? std::make_shared<Tensor>(dims, DataType::kFLOAT32, device)
           : nullptr;
  auto inverse = save ? std::make_shared<Tensor>(buffers.front()->Dims(),
                                                 DataType::kFLOAT32, device)
                      : nullptr;
  BatchNormForwardKernel<<<vision::Blocks(channels), vision::kThreads, 0,
                           vision::Stream(device)>>>(
      Data(input), inputs.size() == 3 ? Data(inputs[1]) : nullptr,
      inputs.size() == 3 ? Data(inputs[2]) : nullptr, Data(result),
      Data(normalized), Data(inverse), Data(buffers[0]), Data(buffers[1]),
      static_cast<int64_t *>(buffers[2]->DataPtr()), channels,
      dims[2] * dims[3], samples, eps, momentum, training);
  CUDA_CHECK(cudaGetLastError());
  return {result, normalized, inverse};
}

Tensors BatchNorm2dBackward(const Tensors &grads, const Tensors &saved,
                            const std::vector<bool> &needs, bool training) {
  const auto &upstream = grads.front();
  const auto device = upstream->GetDevice();
  core::DeviceGuard guard(device);
  const auto &dims = upstream->Dims();
  const auto channels = dims[1];
  Tensors result(needs.size());
  for (size_t index = 0; index < needs.size(); ++index) {
    if (needs[index]) {
      result[index] = std::make_shared<Tensor>(
          index == 0 ? dims : saved[2]->Dims(), DataType::kFLOAT32, device);
    }
  }
  BatchNormBackwardKernel<<<vision::Blocks(channels), vision::kThreads, 0,
                            vision::Stream(device)>>>(
      Data(upstream), Data(saved[0]), Data(saved[1]), Data(saved[2]),
      Data(result[0]), result.size() == 3 ? Data(result[1]) : nullptr,
      result.size() == 3 ? Data(result[2]) : nullptr, channels,
      dims[2] * dims[3], upstream->NumElements() / channels, training);
  CUDA_CHECK(cudaGetLastError());
  return result;
}
}  // namespace
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNorm2dForward,
                infini_train::kernels::cuda::BatchNorm2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNorm2dBackward,
                infini_train::kernels::cuda::BatchNorm2dBackward)
