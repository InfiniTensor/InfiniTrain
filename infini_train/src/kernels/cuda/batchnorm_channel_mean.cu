#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#ifdef INFINITRAIN_USE_CUDNN_CONV2D
#include "infini_train/src/kernels/cuda/common/vision_cudnn.cuh"
#endif

namespace infini_train::kernels::cuda {
namespace {

constexpr int kThreads = 256;

cudaStream_t Stream(const Device &device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

__global__ void ChannelMeanKernel(const float *input, float *output,
                                  int64_t channels, int64_t plane,
                                  int64_t samples) {
  using Reduction = cub::BlockReduce<float, kThreads>;
  __shared__ Reduction::TempStorage storage;
  for (int64_t channel = blockIdx.x; channel < channels; channel += gridDim.x) {
    float sum = 0;
    for (int64_t i = threadIdx.x; i < samples; i += blockDim.x) {
      sum += input[(i / plane * channels + channel) * plane + i % plane];
    }
    const float total = Reduction(storage).Sum(sum);
    if (threadIdx.x == 0) {
      output[channel] = total / static_cast<float>(samples);
    }
    __syncthreads();
  }
}

__global__ void ChannelMeanBackwardKernel(const float *gradient, float *output,
                                          int64_t count, int64_t channels,
                                          int64_t plane, float scale) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    output[i] = gradient[i / plane % channels] * scale;
  }
}

}  // namespace

std::shared_ptr<Tensor> BatchNormChannelMean(std::shared_ptr<Tensor> input) {
  const auto &dims = input->Dims();
  const auto plane = dims[2] * dims[3];
  const auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(std::vector<int64_t>{1, dims[1], 1, 1},
                                         DataType::kFLOAT32, device);
  ChannelMeanKernel<<<std::min<int64_t>(dims[1], 65535), kThreads, 0,
                      Stream(device)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(output->DataPtr()), dims[1], plane, dims[0] * plane);
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::shared_ptr<Tensor> BatchNormChannelMeanBackward(
    std::shared_ptr<Tensor> gradient, std::vector<int64_t> dims) {
  const auto device = gradient->GetDevice();
  const auto plane = dims[2] * dims[3];
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  const int64_t count = output->NumElements();
  ChannelMeanBackwardKernel<<<std::min<int64_t>((count - 1) / kThreads + 1,
                                                65535),
                              kThreads, 0, Stream(device)>>>(
      static_cast<const float *>(gradient->DataPtr()),
      static_cast<float *>(output->DataPtr()), count, dims[1], plane,
      1.0f / static_cast<float>(dims[0] * plane));
  CUDA_CHECK(cudaGetLastError());
  return output;
}

namespace {

using TensorPtr = std::shared_ptr<Tensor>;

float *Data(const TensorPtr &tensor) {
  return static_cast<float *>(tensor->DataPtr());
}

// One block per NCHW channel. Center before squaring to avoid cancellation
// on low-variance channels. The backward pass reduces both affine gradients.
template <bool Backward>
__global__ void ChannelStats(const float *x, const float *dy, unsigned channels,
                             unsigned plane, unsigned count, float *mean,
                             float *inv, float *first, float *second, float eps,
                             float momentum) {
  using Reduce = cub::BlockReduce<float, kThreads>;
  __shared__ Reduce::TempStorage scratch;
  __shared__ float center;
  const unsigned c = blockIdx.x;
  float sum = 0, dot = 0;
  for (unsigned i = threadIdx.x; i < count; i += kThreads) {
    const unsigned j = (i / plane * channels + c) * plane + i % plane;
    if constexpr (Backward) {
      sum += dy[j];
      dot += dy[j] * (x[j] - mean[c]);
    } else {
      sum += x[j];
    }
  }
  const float total = Reduce(scratch).Sum(sum);
  if (threadIdx.x == 0) {
    if constexpr (Backward) {
      second[c] = total;
    } else {
      center = total / count;
      mean[c] = center;
      first[c] += momentum * (center - first[c]);
    }
  }
  __syncthreads();
  if constexpr (!Backward) {
    for (unsigned i = threadIdx.x; i < count; i += kThreads) {
      const unsigned j = (i / plane * channels + c) * plane + i % plane;
      const float diff = x[j] - center;
      dot += diff * diff;
    }
  }
  const float reduced = Reduce(scratch).Sum(dot);
  if (threadIdx.x == 0) {
    if constexpr (Backward) {
      first[c] = reduced * inv[c];
    } else {
      inv[c] = rsqrtf(reduced / count + eps);
      second[c] += momentum * (reduced / (count - 1) - second[c]);
    }
  }
}

template <bool Backward>
__global__ void ApplyNorm(const float *x, const float *weight,
                          const float *mean, const float *inv,
                          const float *bias, const float *dy, const float *dw,
                          float *out, unsigned channels, unsigned plane,
                          unsigned size, float scale) {
  const unsigned i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= size) {
    return;
  }
  const unsigned c = i / plane % channels;
  const float normalized = (x[i] - mean[c]) * inv[c];
  if constexpr (Backward) {
    out[i] =
        weight[c] * inv[c] * (dy[i] - scale * (bias[c] + normalized * dw[c]));
  } else {
    out[i] = normalized * weight[c] + bias[c];
  }
}

struct Layout {
  explicit Layout(const TensorPtr &input)
      : stream(Stream(input->GetDevice())),
        channels(input->Dims()[1]),
        plane(input->Dims()[2] * input->Dims()[3]),
        size(input->NumElements()),
        count(size / channels),
        blocks((size + kThreads - 1) / kThreads) {}
  cudaStream_t stream;
  unsigned channels, plane, size, count, blocks;
};

TensorPtr EmptyLike(const TensorPtr &tensor) {
  return std::make_shared<Tensor>(tensor->Dims(), DataType::kFLOAT32,
                                  tensor->GetDevice());
}

}  // namespace

std::vector<TensorPtr> BatchNormFusedTraining(TensorPtr input, TensorPtr weight,
                                              TensorPtr bias,
                                              TensorPtr running_mean,
                                              TensorPtr running_var, float eps,
                                              float momentum) {
  const Layout d(input);
  auto output = EmptyLike(input);
  auto mean = EmptyLike(weight);
  auto inv = EmptyLike(weight);
  ChannelStats<false><<<d.channels, kThreads, 0, d.stream>>>(
      Data(input), nullptr, d.channels, d.plane, d.count, Data(mean), Data(inv),
      Data(running_mean), Data(running_var), eps, momentum);
  CUDA_CHECK(cudaGetLastError());
  ApplyNorm<false><<<d.blocks, kThreads, 0, d.stream>>>(
      Data(input), Data(weight), Data(mean), Data(inv), Data(bias), nullptr,
      nullptr, Data(output), d.channels, d.plane, d.size, 0);
  CUDA_CHECK(cudaGetLastError());
  return {output, mean, inv};
}

std::vector<TensorPtr> BatchNormFusedBackward(TensorPtr input, TensorPtr weight,
                                              TensorPtr mean, TensorPtr inv,
                                              TensorPtr gradient,
                                              float /*eps*/) {
  const Layout d(input);
  auto dx = EmptyLike(input);
  auto dw = EmptyLike(weight);
  auto db = EmptyLike(weight);
  ChannelStats<true><<<d.channels, kThreads, 0, d.stream>>>(
      Data(input), Data(gradient), d.channels, d.plane, d.count, Data(mean),
      Data(inv), Data(dw), Data(db), 0, 0);
  CUDA_CHECK(cudaGetLastError());
  ApplyNorm<true><<<d.blocks, kThreads, 0, d.stream>>>(
      Data(input), Data(weight), Data(mean), Data(inv), Data(db),
      Data(gradient), Data(dw), Data(dx), d.channels, d.plane, d.size,
      1.0f / d.count);
  CUDA_CHECK(cudaGetLastError());
  return {dx, dw, db};
}

#ifdef INFINITRAIN_USE_CUDNN_CONV2D
namespace {

constexpr auto kBNMode = CUDNN_BATCHNORM_SPATIAL;
constexpr float kOne = 1.0f;
constexpr float kZero = 0.0f;

void DescribeBatchNorm(const Tensor &input, cudnnTensorDescriptor_t data,
                       cudnnTensorDescriptor_t channel) {
  const auto &dims = input.Dims();
  using vision_cudnn::Dim;
  vision_cudnn::Check(cudnnSetTensor4dDescriptor(
      data, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, Dim(dims[0]), Dim(dims[1]),
      Dim(dims[2]), Dim(dims[3])));
  vision_cudnn::Check(cudnnDeriveBNTensorDescriptor(channel, data, kBNMode));
}

}  // namespace

std::vector<std::shared_ptr<Tensor>> BatchNormCudnnTraining(
    std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> weight,
    std::shared_ptr<Tensor> bias, std::shared_ptr<Tensor> running_mean,
    std::shared_ptr<Tensor> running_var, float eps, float momentum) {
  const auto device = input->GetDevice();
  auto output =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
  auto mean =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
  auto inv_std =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
  const vision_cudnn::TensorDesc data, channel;
  DescribeBatchNorm(*input, data.value, channel.value);
  vision_cudnn::Check(cudnnBatchNormalizationForwardTraining(
      vision_cudnn::Handle(device), kBNMode, &kOne, &kZero, data.value,
      input->DataPtr(), data.value, output->DataPtr(), channel.value,
      weight->DataPtr(), bias->DataPtr(), momentum, running_mean->DataPtr(),
      running_var->DataPtr(), std::max<double>(eps, CUDNN_BN_MIN_EPSILON),
      mean->DataPtr(), inv_std->DataPtr()));
  return {output, mean, inv_std};
}

std::vector<std::shared_ptr<Tensor>> BatchNormCudnnBackward(
    std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> weight,
    std::shared_ptr<Tensor> mean, std::shared_ptr<Tensor> inv_std,
    std::shared_ptr<Tensor> gradient, float eps) {
  const auto device = input->GetDevice();
  auto dx = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
  auto dw =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
  auto db =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
  const vision_cudnn::TensorDesc data, channel;
  DescribeBatchNorm(*input, data.value, channel.value);
  vision_cudnn::Check(cudnnBatchNormalizationBackward(
      vision_cudnn::Handle(device), kBNMode, &kOne, &kZero, &kOne, &kZero,
      data.value, input->DataPtr(), data.value, gradient->DataPtr(), data.value,
      dx->DataPtr(), channel.value, weight->DataPtr(), dw->DataPtr(),
      db->DataPtr(), std::max<double>(eps, CUDNN_BN_MIN_EPSILON),
      mean->DataPtr(), inv_std->DataPtr()));
  return {dx, dw, db};
}
#endif

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNormFusedTraining,
                infini_train::kernels::cuda::BatchNormFusedTraining)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNormFusedBackward,
                infini_train::kernels::cuda::BatchNormFusedBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNormChannelMean,
                infini_train::kernels::cuda::BatchNormChannelMean)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                BatchNormChannelMeanBackward,
                infini_train::kernels::cuda::BatchNormChannelMeanBackward)
#ifdef INFINITRAIN_USE_CUDNN_CONV2D
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNormCudnnTraining,
                infini_train::kernels::cuda::BatchNormCudnnTraining)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, BatchNormCudnnBackward,
                infini_train::kernels::cuda::BatchNormCudnnBackward)
#endif
