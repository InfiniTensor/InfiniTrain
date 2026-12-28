#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/kernels/conv2d_direct.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"
#include "infini_train/src/kernels/cuda/deterministic.h"

namespace infini_train::kernels::cuda {
using conv2d::Direction;
using conv2d::Shape;
#ifdef USE_VISION_CUDNN
namespace vision_dnn {
void Convolve(Shape, const float *, const float *, float *, cudaStream_t);
void ConvolveGradient(Shape, Direction, const float *, const float *, float *,
                      cudaStream_t);
}  // namespace vision_dnn
#endif
template <Direction D>
__global__ void DirectKernel(Shape s, int64_t count, const float *a,
                             const float *b, const float *bias, float *output) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) output[i] = conv2d::Element<D>(s, i, a, b, bias);
}

// Specialize the two standard padded 3x3 input-gradient shapes used by
// CIFAR ResNet. Keep the output-channel, kernel-row, kernel-column sum order.
template <int Stride>
__global__ void InputGrad3x3Kernel(int count, int channels, int outputs, int h,
                                   int w, int oh, int ow, const float *dy,
                                   const float *weight, float *dx) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const int spatial = h * w;
  const int output_spatial = oh * ow;
  const int plane = index / spatial;
  const int channel = plane % channels;
  const int image = plane / channels;
  const int ix = index % w, iy = index / w % h;
  int row_offsets[3], col_offsets[3];

#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int y = iy + 1 - k;
    const int x = ix + 1 - k;
    row_offsets[k] =
        y >= 0 && y % Stride == 0 && y / Stride < oh ? y / Stride * ow : -1;
    col_offsets[k] =
        x >= 0 && x % Stride == 0 && x / Stride < ow ? x / Stride : -1;
  }

  const float *image_dy = dy + image * outputs * output_spatial;
  float sum = 0.0f;
  for (int output = 0; output < outputs; ++output) {
    const float *channel_dy = image_dy + output * output_spatial;
    const float *filter = weight + (output * channels + channel) * 9;
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        if (row_offsets[ky] >= 0 && col_offsets[kx] >= 0) {
          sum += channel_dy[row_offsets[ky] + col_offsets[kx]] *
                 filter[3 * ky + kx];
        }
      }
    }
  }
  dx[index] = sum;
}

bool LaunchInputGrad3x3(Shape s, int64_t count, const float *dy,
                        const float *weight, float *dx, cudaStream_t stream) {
  static const bool enabled = [] {
    const char *value = std::getenv("INFINITRAIN_CONV2D_INPUT_3X3");
    return value && std::string_view(value) == "1";
  }();
  constexpr int kMax = std::numeric_limits<int>::max();
  if (!enabled || s.groups != 1 || s.k != 3 || s.pad != 1 ||
      (s.stride != 1 && s.stride != 2) || count > kMax ||
      s.n * s.o * s.oh * s.ow > kMax || s.o * s.c * 9 > kMax) {
    return false;
  }
  const int blocks = (count + 255) / 256;
  if (s.stride == 1) {
    InputGrad3x3Kernel<1><<<blocks, 256, 0, stream>>>(
        count, s.c, s.o, s.h, s.w, s.oh, s.ow, dy, weight, dx);
  } else {
    InputGrad3x3Kernel<2><<<blocks, 256, 0, stream>>>(
        count, s.c, s.o, s.h, s.w, s.oh, s.ow, dy, weight, dx);
  }
  return true;
}

__global__ void ReduceWeightPartialsKernel(int count, int batch,
                                           const float *partials, float *dw) {
  const int weight = blockIdx.x * blockDim.x + threadIdx.x;
  if (weight >= count) return;
  float sum = 0.0f;
  for (int image = 0; image < batch; ++image) {
    sum += partials[image * count + weight];
  }
  dw[weight] = sum;
}

__global__ void GatherLayer2ProjectionInput(const float *x, float *compact) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int plane = index / 256;
  const int row = index / 16 % 16;
  const int col = index % 16;
  compact[index] = x[plane * 1024 + (2 * row) * 32 + 2 * col];
}

bool TryLayer2ProjectionWeightGradGemm(Shape s, const float *x, const float *dy,
                                       float *dw, Device device,
                                       cudaStream_t stream) {
  static const bool enabled = [] {
    const char *value =
        std::getenv("INFINITRAIN_CONV2D_LAYER2_PROJECTION_WEIGHT_GEMM");
    return value && std::string_view(value) == "1";
  }();
  constexpr int kBatch = 128, kChannels = 64, kOutputs = 128, kSpatial = 256;
  if (!enabled || s.n != kBatch || s.c != kChannels || s.o != kOutputs ||
      s.h != 32 || s.w != 32 || s.oh != 16 || s.ow != 16 || s.k != 1 ||
      s.stride != 2 || s.pad != 0 || s.groups != 1) {
    return false;
  }

  constexpr int kCompactCount = kBatch * kChannels * kSpatial;
  constexpr int kWeights = kChannels * kOutputs, kThreads = 256;
  float *compact = nullptr;
  float *partials = nullptr;
  CHECK_EQ(cudaMallocAsync(&compact, kCompactCount * sizeof(float), stream),
           cudaSuccess);
  CHECK_EQ(cudaMallocAsync(&partials, kBatch * kWeights * sizeof(float),
                           stream),
           cudaSuccess);
  GatherLayer2ProjectionInput<<<kCompactCount / kThreads, kThreads, 0,
                                stream>>>(x, compact);
  CHECK_EQ(cudaGetLastError(), cudaSuccess);

  GemmParams gemm;
  gemm.trans_a = GemmTranspose::kTranspose;
  gemm.trans_b = GemmTranspose::kNoTranspose;
  gemm.m = kChannels;
  gemm.n = kOutputs;
  gemm.k = kSpatial;
  gemm.lda = kSpatial;
  gemm.ldb = kSpatial;
  gemm.ldc = kChannels;
  gemm.A = compact;
  gemm.B = dy;
  gemm.C = partials;
  gemm.batch_count = kBatch;
  gemm.stride_a = kChannels * kSpatial;
  gemm.stride_b = kOutputs * kSpatial;
  gemm.stride_c = kWeights;
  gemm.input_dtype = DataType::kFLOAT32;
  gemm.output_dtype = DataType::kFLOAT32;
  Gemm(device, gemm);

  ReduceWeightPartialsKernel<<<kWeights / kThreads, kThreads, 0, stream>>>(
      kWeights, kBatch, partials, dw);
  CHECK_EQ(cudaGetLastError(), cudaSuccess);
  CHECK_EQ(cudaFreeAsync(partials, stream), cudaSuccess);
  CHECK_EQ(cudaFreeAsync(compact, stream), cudaSuccess);
  return true;
}

// One output per thread. Visit contributing output locations in row-major
// order by walking the filter backwards, with a single rounding per product.
__global__ void DepthwiseInput(Shape s, int64_t count, const float *dy,
                               const float *filter, float *dx) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  auto plane = i / (s.w * s.h);
  float sum = 0;
  for (auto r = s.k - 1; r >= 0; --r) {
    auto y = (i / s.w) % s.h + s.pad - r;
    if (y < 0 || y % s.stride || y / s.stride >= s.oh) continue;
    for (auto t = s.k - 1; t >= 0; --t) {
      auto x = i % s.w + s.pad - t;
      if (x < 0 || x % s.stride || x / s.stride >= s.ow) continue;
      sum = __fmaf_rn(dy[(plane * s.oh + y / s.stride) * s.ow + x / s.stride],
                      filter[((plane % s.c) * s.k + r) * s.k + t], sum);
    }
  }
  dx[i] = sum;
}

template <Direction D>
void Direct(Shape s, int64_t count, const float *a, const float *b,
            const float *bias, float *output, Device device) {
  core::DeviceGuard guard(device);
  auto *stream = static_cast<core::cuda::CudaStream *>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));
  const auto cuda_stream = stream->cuda_stream();
#ifdef USE_VISION_CUDNN
  constexpr auto limit = std::numeric_limits<int>::max();
  bool depthwise = s.groups == s.c && s.o == s.c && s.groups > 1;
  if (DeterministicVision() && (s.groups == 1 || depthwise) &&
      s.n * s.c * s.h * s.w <= limit && s.n * s.o * s.oh * s.ow <= limit &&
      s.o * (s.c / s.groups) * s.k * s.k <= limit && s.pad <= limit &&
      s.stride <= limit) {
    if constexpr (D == Direction::kForward) {
      if (!bias) {
        vision_dnn::Convolve(s, a, b, output, cuda_stream);
        return;
      }
    } else if constexpr (D == Direction::kWeight || D == Direction::kInput) {
      if (D == Direction::kInput && depthwise) {
        DepthwiseInput<<<(count + 255) / 256, 256, 0, cuda_stream>>>(
            s, count, a, b, output);
        CHECK_EQ(cudaGetLastError(), cudaSuccess);
      } else {
        vision_dnn::ConvolveGradient(s, D, a, b, output, cuda_stream);
      }
      return;
    }
  }
  if constexpr (D == Direction::kForward) {
    const char *flag = std::getenv("INFINITRAIN_CUDNN_CONV");
    constexpr int kMax = std::numeric_limits<int>::max();
    if (flag && std::string_view(flag) == "1" && !bias && count <= kMax &&
        s.n * s.c * s.h * s.w <= kMax &&
        s.o * (s.c / s.groups) * s.k * s.k <= kMax) {
      vision_dnn::Convolve(s, a, b, output, cuda_stream);
      return;
    }
  }
#endif
  bool launched = false;
  if constexpr (D == Direction::kWeight) {
    launched = TryLayer2ProjectionWeightGradGemm(s, a, b, output, device,
                                                 cuda_stream);
  }
  if constexpr (D == Direction::kInput) {
    if (!launched)
      launched = LaunchInputGrad3x3(s, count, a, b, output, cuda_stream);
  }
  if (!launched) {
    DirectKernel<D><<<(count + 255) / 256, 256, 0, cuda_stream>>>(
        s, count, a, b, bias, output);
  }
  const auto status = cudaGetLastError();
  CHECK(status == cudaSuccess) << cudaGetErrorString(status);
}
REGISTER_KERNEL(Device::DeviceType::kCUDA, Conv2dForward,
                Direct<Direction::kForward>)
REGISTER_KERNEL(Device::DeviceType::kCUDA, Conv2dInput,
                Direct<Direction::kInput>)
REGISTER_KERNEL(Device::DeviceType::kCUDA, Conv2dWeight,
                Direct<Direction::kWeight>)
REGISTER_KERNEL(Device::DeviceType::kCUDA, Conv2dBias, Direct<Direction::kBias>)
}  // namespace infini_train::kernels::cuda
