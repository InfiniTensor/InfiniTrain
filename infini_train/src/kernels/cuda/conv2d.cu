#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <ostream>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/conv2d_options.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/conv2d_geometry.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"
#ifdef INFINITRAIN_USE_CUDNN_CONV2D
#include "infini_train/src/kernels/cuda/common/vision_cudnn.cuh"
#endif

namespace infini_train::kernels::cuda {
namespace {

constexpr int kThreads = 256;

bool UseGemm(Conv2dOptions options) {
  const auto *value = std::getenv("INFINI_TRAIN_CUDA_CONV2D_GEMM");
  return options.groups == 1 && value != nullptr && value[0] == '1' &&
         value[1] == '\0';
}

int Blocks(int64_t elements) {
  return static_cast<int>(
      std::min<int64_t>((elements + kThreads - 1) / kThreads, 65535));
}

cudaStream_t GetStream(const Device &device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

struct OutputLayout {
  int64_t input_channels;
  int64_t channels;
  int64_t height;
  int64_t width;
  int64_t elements;
};

struct Gradients {
  float *input = nullptr;
  float *weight = nullptr;
  float *bias = nullptr;
};

int64_t WorkspaceMiB(const char *name, int64_t default_mib, int64_t max_mib) {
  const auto *setting = std::getenv(name);
  if (!setting) {
    return default_mib;
  }
  char *end = nullptr;
  const auto requested = std::strtol(setting, &end, 10);
  CHECK(end != setting && *end == '\0' && requested >= 1 &&
        requested <= max_mib)
      << name << " must be between 1 and " << max_mib << " MiB";
  return requested;
}

#ifdef INFINITRAIN_USE_CUDNN_CONV2D
bool UseCudnn() {
  const auto *setting = std::getenv("INFINI_TRAIN_CUDA_CONV2D_CUDNN");
  return setting && setting[0] == '1' && setting[1] == '\0';
}

template <typename Perf, size_t Count, typename Query, typename Run>
void RunCudnnConvolution(const Device &device, Query query, Run run) {
  std::array<Perf, Count> algorithms;
  int available = 0;
  vision_cudnn::Check(query(Count, &available, algorithms.data()));
  const auto budget = static_cast<size_t>(WorkspaceMiB(
                          "INFINI_TRAIN_CUDA_CUDNN_WORKSPACE_MIB", 512, 1024)) *
                      1024 * 1024;
  for (int i = 0; i < available; ++i) {
    const auto &algorithm = algorithms[i];
    if (algorithm.status != CUDNN_STATUS_SUCCESS ||
        algorithm.mathType != CUDNN_FMA_MATH || algorithm.memory > budget) {
      continue;
    }
    std::shared_ptr<Tensor> workspace;
    if (algorithm.memory != 0) {
      workspace = std::make_shared<Tensor>(
          std::vector<int64_t>{static_cast<int64_t>(algorithm.memory)},
          DataType::kUINT8, device);
    }
    vision_cudnn::Check(run(algorithm.algo,
                            workspace ? workspace->DataPtr() : nullptr,
                            algorithm.memory));
    return;
  }
  LOG(FATAL)
      << "cuDNN Conv2d has no FP32 algorithm within its workspace budget";
}

void ConvolutionCudnn(const Device &device, const std::vector<int64_t> &x,
                      const std::vector<int64_t> &w,
                      const std::vector<int64_t> &y, Conv2dOptions options,
                      const void *input, const void *weight, const void *bias,
                      void *output, const void *dy, Gradients grads) {
  const auto handle = vision_cudnn::Handle(device);
  using vision_cudnn::TensorDesc;
  const TensorDesc x_desc, y_desc;
  const vision_cudnn::Resource<cudnnFilterDescriptor_t,
                               cudnnCreateFilterDescriptor,
                               cudnnDestroyFilterDescriptor>
      w_desc;
  const vision_cudnn::Resource<cudnnConvolutionDescriptor_t,
                               cudnnCreateConvolutionDescriptor,
                               cudnnDestroyConvolutionDescriptor>
      conv_desc;
  const auto xd = x_desc.value;
  const auto yd = y_desc.value;
  const auto wd = w_desc.value;
  const auto cd = conv_desc.value;
  vision_cudnn::Check(cudnnSetTensor4dDescriptor(
      xd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, vision_cudnn::Dim(x[0]),
      vision_cudnn::Dim(x[1]), vision_cudnn::Dim(x[2]),
      vision_cudnn::Dim(x[3])));
  vision_cudnn::Check(cudnnSetTensor4dDescriptor(
      yd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, vision_cudnn::Dim(y[0]),
      vision_cudnn::Dim(y[1]), vision_cudnn::Dim(y[2]),
      vision_cudnn::Dim(y[3])));
  vision_cudnn::Check(cudnnSetFilter4dDescriptor(
      wd, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, vision_cudnn::Dim(w[0]),
      vision_cudnn::Dim(w[1]), vision_cudnn::Dim(w[2]),
      vision_cudnn::Dim(w[3])));
  vision_cudnn::Check(cudnnSetConvolution2dDescriptor(
      cd, vision_cudnn::Dim(options.padding),
      vision_cudnn::Dim(options.padding), vision_cudnn::Dim(options.stride),
      vision_cudnn::Dim(options.stride), 1, 1, CUDNN_CROSS_CORRELATION,
      CUDNN_DATA_FLOAT));
  vision_cudnn::Check(
      cudnnSetConvolutionGroupCount(cd, vision_cudnn::Dim(options.groups)));
  vision_cudnn::Check(cudnnSetConvolutionMathType(cd, CUDNN_FMA_MATH));
  constexpr float one = 1.0f;
  constexpr float zero = 0.0f;
  if (output) {
    RunCudnnConvolution<cudnnConvolutionFwdAlgoPerf_t,
                        CUDNN_CONVOLUTION_FWD_ALGO_COUNT>(
        device,
        [&](int count, int *available, auto *algorithms) {
          return cudnnGetConvolutionForwardAlgorithm_v7(
              handle, xd, wd, cd, yd, count, available, algorithms);
        },
        [&](auto algorithm, void *workspace, size_t bytes) {
          return cudnnConvolutionForward(handle, &one, xd, input, wd, weight,
                                         cd, algorithm, workspace, bytes, &zero,
                                         yd, output);
        });
  }
  if (grads.input) {
    RunCudnnConvolution<cudnnConvolutionBwdDataAlgoPerf_t,
                        CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT>(
        device,
        [&](int count, int *available, auto *algorithms) {
          return cudnnGetConvolutionBackwardDataAlgorithm_v7(
              handle, wd, yd, cd, xd, count, available, algorithms);
        },
        [&](auto algorithm, void *workspace, size_t bytes) {
          return cudnnConvolutionBackwardData(handle, &one, wd, weight, yd, dy,
                                              cd, algorithm, workspace, bytes,
                                              &zero, xd, grads.input);
        });
  }
  if (grads.weight) {
    RunCudnnConvolution<cudnnConvolutionBwdFilterAlgoPerf_t,
                        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT>(
        device,
        [&](int count, int *available, auto *algorithms) {
          return cudnnGetConvolutionBackwardFilterAlgorithm_v7(
              handle, xd, yd, cd, wd, count, available, algorithms);
        },
        [&](auto algorithm, void *workspace, size_t bytes) {
          return cudnnConvolutionBackwardFilter(handle, &one, xd, input, yd, dy,
                                                cd, algorithm, workspace, bytes,
                                                &zero, wd, grads.weight);
        });
  }
  if (bias || grads.bias) {
    const TensorDesc bias_desc;
    vision_cudnn::Check(cudnnSetTensor4dDescriptor(
        bias_desc.value, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1,
        vision_cudnn::Dim(w[0]), 1, 1));
    if (bias) {
      vision_cudnn::Check(cudnnAddTensor(handle, &one, bias_desc.value, bias,
                                         &one, yd, output));
    } else {
      vision_cudnn::Check(cudnnConvolutionBackwardBias(
          handle, &one, yd, dy, &zero, bias_desc.value, grads.bias));
    }
  }
}
#endif

// Same-size 3x3, stride 1, padding 1. Decode each pixel once for all
// nine offsets. For dX, reverse the spatial offset, retaining kh/kw sum order.
template <bool Gather, bool BatchReduction = false>
__global__ void Columns3x3(unsigned height, unsigned width, unsigned count,
                           unsigned channels, unsigned batches,
                           const float *src, float *dst) {
  const unsigned plane = height * width;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    const unsigned nc = i / plane;
    const unsigned p = i % plane;
    const unsigned row = p / width, col = p % width;
    const unsigned base =
        BatchReduction ? nc % channels * 9 * batches + nc / channels : nc * 9;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      // Unsigned underflow on the top/left border fails the bounds check.
      const unsigned y = row + (Gather ? 1 - k / 3 : k / 3 - 1);
      const unsigned x = col + (Gather ? 1 - k % 3 : k % 3 - 1);
      const bool valid = y < height && x < width;
      const unsigned offset = y * width + x;
      if constexpr (Gather) {
        if (valid) {
          sum +=
              src[(base + k * (BatchReduction ? batches : 1)) * plane + offset];
        }
      } else {
        dst[(base + k * (BatchReduction ? batches : 1)) * plane + p] =
            valid ? src[nc * plane + offset] : 0.0f;
      }
    }
    if constexpr (Gather) {
      dst[i] = sum;
    }
  }
}

template <bool BatchReduction = false>
__global__ void Im2Col(conv2d::Geometry shape, int64_t height, int64_t width,
                       int64_t count, const float *input, float *columns,
                       int64_t batches = 1) {
  const auto positions = height * width;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const auto position = i % positions;
    auto kernel = i / positions;
    int64_t batch_channel = 0;
    if constexpr (BatchReduction) {
      batch_channel = (kernel % batches) * shape.channels_per_group;
      kernel /= batches;
    }
    const auto kw = kernel % shape.kernel_width;
    const auto kh = kernel / shape.kernel_width % shape.kernel_height;
    const auto channel =
        batch_channel + kernel / shape.kernel_width / shape.kernel_height;
    const auto row = position / width * shape.stride - shape.padding + kh;
    const auto col = position % width * shape.stride - shape.padding + kw;
    columns[i] =
        row >= 0 && row < shape.input_height && col >= 0 &&
                col < shape.input_width
            ? input[(channel * shape.input_height + row) * shape.input_width +
                    col]
            : 0.0f;
  }
}

// Each input pixel gathers its own gradient, avoiding overlapping writes.
__global__ void Col2Im(conv2d::Geometry shape, int64_t height, int64_t width,
                       int64_t count, const float *columns, float *output) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const auto col = i % shape.input_width;
    const auto row = i / shape.input_width % shape.input_height;
    const auto channel = i / shape.input_width / shape.input_height;
    float sum = 0;
    for (int64_t kh = 0; kh < shape.kernel_height; ++kh) {
      const auto y = row + shape.padding - kh;
      if (y < 0 || y % shape.stride != 0 || y / shape.stride >= height) {
        continue;
      }
      for (int64_t kw = 0; kw < shape.kernel_width; ++kw) {
        const auto x = col + shape.padding - kw;
        if (x >= 0 && x % shape.stride == 0 && x / shape.stride < width) {
          const auto kernel =
              (channel * shape.kernel_height + kh) * shape.kernel_width + kw;
          sum += columns[(kernel * height + y / shape.stride) * width +
                         x / shape.stride];
        }
      }
    }
    output[i] = sum;
  }
}

__global__ void AddBias(int64_t count, int64_t channels, int64_t positions,
                        const float *bias, float *output) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    output[i] += bias[i / positions % channels];
  }
}

__global__ void BiasGradient(int64_t batches, int64_t channels,
                             int64_t positions, const float *dy, float *db) {
  for (int64_t channel = blockIdx.x * blockDim.x + threadIdx.x;
       channel < channels;
       channel += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    float sum = 0;
    for (int64_t n = 0; n < batches; ++n) {
      for (int64_t p = 0; p < positions; ++p) {
        sum += dy[(n * channels + channel) * positions + p];
      }
    }
    db[channel] = sum;
  }
}

// [batch, channel, position] -> [channel, batch, position].
// This makes the batch and spatial reduction one GEMM dimension for dWeight.
__global__ void PackBatchReduction(int64_t batches, int64_t channels,
                                   int64_t positions, const float *input,
                                   float *output) {
  const auto count = batches * channels * positions;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const auto position = i % positions;
    const auto batch = i / positions % batches;
    const auto channel = i / positions / batches;
    output[i] = input[(batch * channels + channel) * positions + position];
  }
}

// On even-sized stride-2 inputs each output corresponds to a 2x2 block.
// Write directly to the [C * KH * KW, N * OH * OW] GEMM operand. For dX
// the inverse mapping gives each thread exclusive ownership of one pixel.
template <bool Gather, unsigned Side>
__global__ void StrideTwoColumns(unsigned height, unsigned width,
                                 unsigned count, unsigned channels,
                                 unsigned batches, const float *src,
                                 float *dst) {
  const unsigned plane = height * width;
  const unsigned pixels = Gather ? 4 * plane : plane;
  const unsigned row_size = Gather ? 2 * width : width;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    const unsigned nc = i / pixels, p = i % pixels;
    const unsigned h = p / row_size, w = p % row_size;
    const unsigned base =
        nc % channels * (Side * Side) * batches + nc / channels;
    float sum = 0;
#pragma unroll
    for (unsigned k = 0; k < Side * Side; ++k) {
      const unsigned offset = (base + k * batches) * plane;
      if constexpr (Gather) {
        const unsigned y = h + Side / 2 - k / Side;
        const unsigned x = w + Side / 2 - k % Side;
        if (((x | y) & 1u) == 0 && y < 2 * height && x < 2 * width) {
          sum += src[offset + (y / 2) * width + x / 2];
        }
      } else {
        const unsigned y = 2 * h + k / Side - Side / 2;
        const unsigned x = 2 * w + k % Side - Side / 2;
        dst[offset + p] = y < 2 * height && x < 2 * width
                              ? src[(nc * 2 * height + y) * 2 * width + x]
                              : 0.0f;
      }
    }
    if constexpr (Gather) {
      dst[i] = sum;
    }
  }
}

template <bool Gather>
void StackedColumns(cudaStream_t stream, const conv2d::Geometry &shape,
                    int64_t h, int64_t w, int batch, const float *src,
                    float *dst) {
  const auto channels = shape.channels_per_group;
  const auto count =
      batch * channels * h * w * (Gather && shape.stride == 2 ? 4 : 1);
  const auto grid = Blocks(count);
  if (shape.stride == 1) {
    Columns3x3<Gather, true>
        <<<grid, kThreads, 0, stream>>>(h, w, count, channels, batch, src, dst);
  } else if (shape.kernel_height == 1) {
    StrideTwoColumns<Gather, 1>
        <<<grid, kThreads, 0, stream>>>(h, w, count, channels, batch, src, dst);
  } else {
    StrideTwoColumns<Gather, 3>
        <<<grid, kThreads, 0, stream>>>(h, w, count, channels, batch, src, dst);
  }
  CUDA_CHECK(cudaGetLastError());
}

// The transposed product has shape [kernel, output_channels]. A tile with
// one extra column keeps both the global loads and the stores coalesced.
__global__ void AccumulateTransposedWeight(int kernel, int channels,
                                           const float *product, float *dw) {
  __shared__ float tile[32][33];
  const int x = threadIdx.x;
  const int y = threadIdx.y;
  const int c = blockIdx.x * 32;
  const int k = blockIdx.y * 32;
#pragma unroll
  for (int j = y; j < 32; j += 8) {
    tile[j][x] = product[(k + j) * channels + c + x];
  }
  __syncthreads();
#pragma unroll
  for (int j = y; j < 32; j += 8) {
    dw[(c + j) * kernel + k + x] += tile[x][j];
  }
}

// F(2x2, 3x3). Apply the same one-dimensional map along both axes.
// Each transform coordinate is stored as a separate matrix, with the
// sample and spatial tile dimensions collapsed into one contiguous axis.
namespace winograd {
template <int In, int Out>
__device__ void TransformRow(const float (&x)[In], float (&y)[Out]) {
  if constexpr (In == 4 && Out == 4) {  // B^T, input tiles
    y[0] = x[0] - x[2];
    y[1] = x[1] + x[2];
    y[2] = x[2] - x[1];
    y[3] = x[1] - x[3];
  } else if constexpr (In == 3 && Out == 4) {  // G, filters
    y[0] = x[0];
    y[1] = 0.5f * (x[0] + x[1] + x[2]);
    y[2] = 0.5f * (x[0] - x[1] + x[2]);
    y[3] = x[2];
  } else if constexpr (In == 4 && Out == 2) {  // A^T, output
    y[0] = x[0] + x[1] + x[2];
    y[1] = x[1] - x[2] - x[3];
  } else if constexpr (In == 2 && Out == 4) {  // A, output gradient
    y[0] = x[0];
    y[1] = x[0] + x[1];
    y[2] = x[0] - x[1];
    y[3] = -x[1];
  } else {  // G^T, filter gradient
    static_assert(In == 4 && Out == 3);
    y[0] = x[0] + 0.5f * (x[1] + x[2]);
    y[1] = 0.5f * (x[1] - x[2]);
    y[2] = x[3] + 0.5f * (x[1] + x[2]);
  }
}

template <int In, int Out>
__device__ void Transform(const float (&x)[In][In], float (&y)[Out][Out]) {
  float tmp[In][Out];
#pragma unroll
  for (int i = 0; i < In; ++i) {
    TransformRow(x[i], tmp[i]);
  }
#pragma unroll
  for (int j = 0; j < Out; ++j) {
    float col[In], trans[Out];
#pragma unroll
    for (int i = 0; i < In; ++i) {
      col[i] = tmp[i][j];
    }
    TransformRow(col, trans);
#pragma unroll
    for (int i = 0; i < Out; ++i) {
      y[i][j] = trans[i];
    }
  }
}

template <int Side, int In>
__global__ void Pack(int tiles, int channels, const float *src, float *dst,
                     int splits = 1) {
  constexpr int per_image = Side * Side / 4;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = tiles * channels;
  if (id >= count) return;
  const int span = tiles / splits;
  const int block = id / span;
  const int t = (block / channels) * span + id % span;
  const int base = (t / per_image * channels + block % channels) * Side * Side;
  const int row = (t % per_image) / (Side / 2) * 2 - (In / 2 - 1);
  const int col = (t % (Side / 2)) * 2 - (In / 2 - 1);
  float data[In][In], result[4][4];
#pragma unroll
  for (int i = 0; i < In; ++i) {
#pragma unroll
    for (int j = 0; j < In; ++j) {
      const int y = row + i;
      const int x = col + j;
      data[i][j] = y >= 0 && x >= 0 && y < Side && x < Side
                       ? src[base + y * Side + x]
                       : 0.0f;
    }
  }
  Transform(data, result);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    dst[i * count + id] = result[i / 4][i % 4];
  }
}

template <int Side>
__global__ void Unpack(int tiles, int channels, const float *src, float *dst) {
  constexpr int per_image = Side * Side / 4;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = tiles * channels;
  if (id >= count) return;
  const int t = id % tiles;
  const int offset = (t / per_image * channels + id / tiles) * Side * Side +
                     (t % per_image) / (Side / 2) * 2 * Side +
                     (t % (Side / 2)) * 2;
  float data[4][4], result[2][2];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    data[i / 4][i % 4] = src[i * count + id];
  }
  Transform(data, result);
  dst[offset] = result[0][0];
  dst[offset + 1] = result[0][1];
  dst[offset + Side] = result[1][0];
  dst[offset + Side + 1] = result[1][1];
}

template <bool Grad>
__global__ void Filters(int count, const float *src, float *dst, bool flip,
                        int splits = 1) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= count) return;
  float spatial[3][3], transformed[4][4];
  if constexpr (Grad) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float sum = src[i * splits * count + id];
      for (int slice = 1; slice < splits; ++slice) {
        sum += src[(i * splits + slice) * count + id];
      }
      transformed[i / 4][i % 4] = sum;
    }
    Transform(transformed, spatial);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      dst[id * 9 + i] = spatial[i / 3][i % 3];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      spatial[i / 3][i % 3] = src[id * 9 + (flip ? 8 - i : i)];
    }
    Transform(spatial, transformed);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      dst[i * count + id] = transformed[i / 4][i % 4];
    }
  }
}

// Only for square feature maps, equal input/output channels and groups=1.
template <int Side>
void Run(Device device, int batch, int c, const float *input,
         const float *weight, float *output, const float *dy, Gradients grads) {
  const auto stream = GetStream(device);
  const int tiles = batch * (Side / 2) * (Side / 2);
  const int count = tiles * c;
  const int filters = c * c;
  // Small C x C products underfill the GPU. Split the reduction axis
  // into independent products and add them before applying G^T.
  int splits = 1;
  if (grads.weight && Side >= 8) {
    splits = batch % 16 == 0 && batch >= 64 ? 16 : 8;
  }
  Tensor workspace(std::vector<int64_t>{16LL * (2 * count + filters * splits)},
                   DataType::kFLOAT32, device);
  auto *a = static_cast<float *>(workspace.DataPtr());
  auto *b = a + 16 * count;
  auto *u = b + 16 * count;
  const int grid = Blocks(count);
  if (output || grads.input) {
    // dX is another padded cross-correlation with flipped, transposed filters.
    const bool dx = !output;
    Pack<Side, 4><<<grid, kThreads, 0, stream>>>(tiles, c, dx ? dy : input, a);
    Filters<false>
        <<<Blocks(filters), kThreads, 0, stream>>>(filters, weight, u, dx);
    CUDA_CHECK(cudaGetLastError());
    Gemm(device, {.trans_b = dx ? GemmTranspose::kTranspose
                                : GemmTranspose::kNoTranspose,
                  .m = tiles,
                  .n = c,
                  .k = c,
                  .A = a,
                  .lda = tiles,
                  .B = u,
                  .ldb = c,
                  .C = b,
                  .ldc = tiles,
                  .batch_count = 16,
                  .stride_a = count,
                  .stride_b = filters,
                  .stride_c = count,
                  .input_dtype = DataType::kFLOAT32,
                  .output_dtype = DataType::kFLOAT32});
    Unpack<Side>
        <<<grid, kThreads, 0, stream>>>(tiles, c, b, dx ? grads.input : output);
    CUDA_CHECK(cudaGetLastError());
  }
  if (grads.weight) {
    Pack<Side, 4><<<grid, kThreads, 0, stream>>>(tiles, c, input, a, splits);
    Pack<Side, 2><<<grid, kThreads, 0, stream>>>(tiles, c, dy, b, splits);
    const int span = tiles / splits;
    CUDA_CHECK(cudaGetLastError());
    Gemm(device, {.trans_a = GemmTranspose::kTranspose,
                  .m = c,
                  .n = c,
                  .k = span,
                  .A = a,
                  .lda = span,
                  .B = b,
                  .ldb = span,
                  .C = u,
                  .ldc = c,
                  .batch_count = 16 * splits,
                  .stride_a = span * c,
                  .stride_b = span * c,
                  .stride_c = filters,
                  .input_dtype = DataType::kFLOAT32,
                  .output_dtype = DataType::kFLOAT32});
    Filters<true><<<Blocks(filters), kThreads, 0, stream>>>(
        filters, u, grads.weight, false, splits);
    CUDA_CHECK(cudaGetLastError());
  }
}
}  // namespace winograd

void ConvolutionGemm(const Device &device, const std::vector<int64_t> &x,
                     const std::vector<int64_t> &w,
                     const std::vector<int64_t> &y, Conv2dOptions options,
                     const float *input, const float *weight, float *output,
                     const float *dy, Gradients grads) {
  // Opt in separately: two transformed feature maps can require up to
  // 512 MiB (N=256, C=64, H=W=32), in addition to transformed filters.
  const auto *wino = std::getenv("INFINI_TRAIN_CUDA_WINOGRAD");
  if (wino && wino[0] == '1' && wino[1] == '\0' && !grads.bias && x[0] >= 32 &&
      x[0] <= 256 && x[0] % 8 == 0 && x[1] == w[0] && x[2] == x[3] &&
      w[2] == 3 && w[3] == 3 && options.stride == 1 && options.padding == 1) {
    if (x[2] == 4 && x[1] == 512) {
      return winograd::Run<4>(device, x[0], x[1], input, weight, output, dy,
                              grads);
    }
    if (x[2] == 8 && x[1] == 256) {
      return winograd::Run<8>(device, x[0], x[1], input, weight, output, dy,
                              grads);
    }
    if (x[2] == 16 && x[1] == 128) {
      return winograd::Run<16>(device, x[0], x[1], input, weight, output, dy,
                               grads);
    }
    if (x[2] == 32 && x[1] == 64) {
      return winograd::Run<32>(device, x[0], x[1], input, weight, output, dy,
                               grads);
    }
  }
  const auto stream = GetStream(device);
  const auto shape = conv2d::MakeGeometry(x, w, options);
  const auto positions = y[2] * y[3];
  const auto kernel = w[1] * w[2] * w[3];
  const auto image = x[1] * x[2] * x[3];
  const bool pointwise =
      w[2] == 1 && w[3] == 1 && options.stride == 1 && options.padding == 0;
  CHECK_LE(positions, std::numeric_limits<int>::max());
  CHECK_LE(kernel, std::numeric_limits<int>::max());
  CHECK_LE(w[0], std::numeric_limits<int>::max());
  const auto workspace_mib =
      WorkspaceMiB("INFINI_TRAIN_CUDA_CONV2D_WORKSPACE_MIB", 16, 256);
  // dWeight packing uses additional storage beyond this im2col budget.
  const auto chunk = std::min<int64_t>(
      x[0], std::max<int64_t>(1, (workspace_mib * 1024 * 1024 / sizeof(float)) /
                                     (kernel * positions)));
  auto workspace = std::make_shared<Tensor>(
      std::vector<int64_t>{pointwise ? 1 : chunk * kernel * positions},
      DataType::kFLOAT32, device);
  auto *columns = static_cast<float *>(workspace->DataPtr());
  const auto *batch_setting =
      std::getenv("INFINI_TRAIN_CUDA_CONV2D_BATCH_WGRAD");
  const bool batch_weight = grads.weight != nullptr && chunk > 1 &&
                            !(batch_setting && batch_setting[0] == '0');
  const auto *direct_setting =
      std::getenv("INFINI_TRAIN_CUDA_CONV2D_DIRECT_WGRAD_PACK");
  const bool direct_weight =
      batch_weight && !pointwise && direct_setting && direct_setting[0] == '1';
  const auto *fast = std::getenv("INFINI_TRAIN_CUDA_CONV2D_COLUMNS3X3");
  const bool fast_columns =
      fast && fast[0] == '1' && fast[1] == '\0' && w[2] == 3 && w[3] == 3 &&
      options.stride == 1 && options.padding == 1 &&
      chunk * image <= std::numeric_limits<unsigned>::max() / 9;
  // Stack spatial positions across samples to avoid many narrow GEMMs.
  // dX can reuse the channel-major dY already packed for dW.
  const auto *merge = std::getenv("INFINI_TRAIN_CUDA_MERGE_GEMM");
  const auto *stride_two = std::getenv("INFINI_TRAIN_CUDA_MERGE_STRIDE2");
  const bool downsample =
      !(stride_two && stride_two[0] == '0') && options.stride == 2 &&
      w[2] == w[3] && (w[2] == 1 || w[2] == 3) && options.padding == w[2] / 2 &&
      x[2] == 2 * y[2] && x[3] == 2 * y[3] &&
      chunk * image <= std::numeric_limits<unsigned>::max() / 9;
  const bool stacked = (fast_columns || downsample) && merge &&
                       merge[0] == '1' && merge[1] == '\0' &&
                       positions <= 256 && chunk > 1;
  // For narrow dW with a long batch/spatial reduction, swapping the
  // operands avoids an inefficient split-K GEMM on SM120. The direct dW
  // pack leaves columns free until dX, so reuse it for the product.
  const auto *reverse = std::getenv("INFINI_TRAIN_CUDA_TRANSPOSE_WGRAD");
  const bool transpose_weight =
      direct_weight && fast_columns && !(reverse && reverse[0] == '0') &&
      w[1] == w[0] && (w[0] == 64 || w[0] == 128) && chunk * positions >= 8192;
  std::shared_ptr<Tensor> forward_workspace;
  if (stacked && output) {
    forward_workspace =
        std::make_shared<Tensor>(std::vector<int64_t>{chunk * w[0] * positions},
                                 DataType::kFLOAT32, device);
  }
  std::shared_ptr<Tensor> reduction_workspace;
  float *packed_input = nullptr;
  float *packed_gradient = nullptr;
  if (batch_weight) {
    reduction_workspace = std::make_shared<Tensor>(
        std::vector<int64_t>{chunk * (kernel + w[0]) * positions},
        DataType::kFLOAT32, device);
    packed_input = static_cast<float *>(reduction_workspace->DataPtr());
    packed_gradient = packed_input + chunk * kernel * positions;
  }
  for (int64_t n = 0; n < x[0]; n += chunk) {
    const auto batch = static_cast<int>(std::min<int64_t>(chunk, x[0] - n));
    const float *packed = pointwise ? input + n * image : columns;
    const bool direct_chunk = direct_weight && batch > 1;
    if (stacked && output && batch > 1) {
      auto *tmp = static_cast<float *>(forward_workspace->DataPtr());
      const int rows = static_cast<int>(batch * positions);
      StackedColumns<false>(stream, shape, y[2], y[3], batch, input + n * image,
                            columns);
      Gemm(device, {.m = rows,
                    .n = static_cast<int>(w[0]),
                    .k = static_cast<int>(kernel),
                    .A = columns,
                    .lda = rows,
                    .B = weight,
                    .ldb = static_cast<int>(kernel),
                    .C = tmp,
                    .ldc = rows,
                    .input_dtype = DataType::kFLOAT32,
                    .output_dtype = DataType::kFLOAT32});
      PackBatchReduction<<<Blocks(batch * w[0] * positions), kThreads, 0,
                           stream>>>(w[0], batch, positions, tmp,
                                     output + n * w[0] * positions);
      CUDA_CHECK(cudaGetLastError());
      continue;
    }
    if (!pointwise &&
        (output != nullptr || (grads.weight != nullptr && !direct_chunk))) {
      if (fast_columns) {
        Columns3x3<false><<<Blocks(batch * image), kThreads, 0, stream>>>(
            y[2], y[3], batch * image, x[1], batch, input + n * image, columns);
      } else {
        Im2Col<false>
            <<<Blocks(batch * kernel * positions), kThreads, 0, stream>>>(
                shape, y[2], y[3], batch * kernel * positions,
                input + n * image, columns);
      }
      CUDA_CHECK(cudaGetLastError());
    }
    if (output != nullptr) {
      Gemm(device, {.m = static_cast<int>(positions),
                    .n = static_cast<int>(w[0]),
                    .k = static_cast<int>(kernel),
                    .A = packed,
                    .lda = static_cast<int>(positions),
                    .B = weight,
                    .ldb = static_cast<int>(kernel),
                    .C = output + n * w[0] * positions,
                    .ldc = static_cast<int>(positions),
                    .batch_count = batch,
                    .stride_a = batch > 1 ? kernel * positions : 0,
                    .stride_b = 0,
                    .stride_c = batch > 1 ? w[0] * positions : 0,
                    .input_dtype = DataType::kFLOAT32,
                    .output_dtype = DataType::kFLOAT32});
    }
    if (grads.weight != nullptr) {
      if (batch_weight && batch > 1) {
        const auto reduction = batch * positions;
        CHECK_LE(reduction, std::numeric_limits<int>::max());
        if (direct_chunk && (stacked || fast_columns)) {
          StackedColumns<false>(stream, shape, y[2], y[3], batch,
                                input + n * image, packed_input);
        } else if (direct_chunk) {
          Im2Col<true>
              <<<Blocks(batch * kernel * positions), kThreads, 0, stream>>>(
                  shape, y[2], y[3], batch * kernel * positions,
                  input + n * image, packed_input, batch);
        } else {
          PackBatchReduction<<<Blocks(batch * kernel * positions), kThreads, 0,
                               stream>>>(batch, kernel, positions, packed,
                                         packed_input);
        }
        CUDA_CHECK(cudaGetLastError());
        PackBatchReduction<<<Blocks(batch * w[0] * positions), kThreads, 0,
                             stream>>>(
            batch, w[0], positions, dy + n * w[0] * positions, packed_gradient);
        CUDA_CHECK(cudaGetLastError());
        const bool swap = transpose_weight && reduction >= 8192;
        const int m = static_cast<int>(swap ? w[0] : kernel);
        const int ncols = static_cast<int>(swap ? kernel : w[0]);
        Gemm(device, {.trans_a = GemmTranspose::kTranspose,
                      .m = m,
                      .n = ncols,
                      .k = static_cast<int>(reduction),
                      .A = swap ? packed_gradient : packed_input,
                      .lda = static_cast<int>(reduction),
                      .B = swap ? packed_input : packed_gradient,
                      .ldb = static_cast<int>(reduction),
                      .C = swap ? columns : grads.weight,
                      .ldc = m,
                      .beta = swap ? 0.0f : 1.0f,
                      .input_dtype = DataType::kFLOAT32,
                      .output_dtype = DataType::kFLOAT32});
        if (swap) {
          AccumulateTransposedWeight<<<dim3(m / 32, ncols / 32), dim3(32, 8), 0,
                                       stream>>>(ncols, m, columns,
                                                 grads.weight);
          CUDA_CHECK(cudaGetLastError());
        }
      } else {
        for (int index = 0; index < batch; ++index) {
          Gemm(device, {.trans_a = GemmTranspose::kTranspose,
                        .m = static_cast<int>(kernel),
                        .n = static_cast<int>(w[0]),
                        .k = static_cast<int>(positions),
                        .A = packed + index * kernel * positions,
                        .lda = static_cast<int>(positions),
                        .B = dy + (n + index) * w[0] * positions,
                        .ldb = static_cast<int>(positions),
                        .C = grads.weight,
                        .ldc = static_cast<int>(kernel),
                        .beta = 1.0f,
                        .input_dtype = DataType::kFLOAT32,
                        .output_dtype = DataType::kFLOAT32});
        }
      }
    }
    if (grads.input && stacked && batch_weight && batch > 1) {
      const int rows = static_cast<int>(batch * positions);
      Gemm(device, {.trans_b = GemmTranspose::kTranspose,
                    .m = rows,
                    .n = static_cast<int>(kernel),
                    .k = static_cast<int>(w[0]),
                    .A = packed_gradient,
                    .lda = rows,
                    .B = weight,
                    .ldb = static_cast<int>(kernel),
                    .C = columns,
                    .ldc = rows,
                    .input_dtype = DataType::kFLOAT32,
                    .output_dtype = DataType::kFLOAT32});
      StackedColumns<true>(stream, shape, y[2], y[3], batch, columns,
                           grads.input + n * image);
    } else if (grads.input != nullptr) {
      Gemm(device, {.trans_b = GemmTranspose::kTranspose,
                    .m = static_cast<int>(positions),
                    .n = static_cast<int>(kernel),
                    .k = static_cast<int>(w[0]),
                    .A = dy + n * w[0] * positions,
                    .lda = static_cast<int>(positions),
                    .B = weight,
                    .ldb = static_cast<int>(kernel),
                    .C = pointwise ? grads.input + n * image : columns,
                    .ldc = static_cast<int>(positions),
                    .batch_count = batch,
                    .stride_a = batch > 1 ? w[0] * positions : 0,
                    .stride_b = 0,
                    .stride_c = batch > 1 ? kernel * positions : 0,
                    .input_dtype = DataType::kFLOAT32,
                    .output_dtype = DataType::kFLOAT32});
      if (!pointwise) {
        if (fast_columns) {
          Columns3x3<true><<<Blocks(batch * image), kThreads, 0, stream>>>(
              y[2], y[3], batch * image, x[1], batch, columns,
              grads.input + n * image);
        } else {
          Col2Im<<<Blocks(batch * image), kThreads, 0, stream>>>(
              shape, y[2], y[3], batch * image, columns,
              grads.input + n * image);
        }
        CUDA_CHECK(cudaGetLastError());
      }
    }
  }
  if (grads.bias != nullptr) {
    BiasGradient<<<Blocks(w[0]), kThreads, 0, stream>>>(x[0], w[0], positions,
                                                        dy, grads.bias);
    CUDA_CHECK(cudaGetLastError());
  }
}

// Depthwise multiplier one. Each thread owns a single input gradient.
template <int Side, int Stride>
__global__ void DepthwiseDx(int h, int w, int oh, int ow, int channels,
                            int size, const float *weight, const float *dy,
                            float *dx) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
       i += blockDim.x * gridDim.x) {
    const int nc = i / (h * w);
    const int row = i / w % h, col = i % w;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < Side * Side; ++k) {
      const int y = row + 1 - k / Side, x = col + 1 - k % Side;
      if (y >= 0 && x >= 0 && y % Stride == 0 && x % Stride == 0 &&
          y / Stride < oh && x / Stride < ow) {
        sum += dy[(nc * oh + y / Stride) * ow + x / Stride] *
               weight[(nc % channels) * Side * Side + k];
      }
    }
    dx[i] = sum;
  }
}

// One fixed reduction tree per weight, avoiding inter-block atomic updates.
template <int Side, int Stride>
__global__ void DepthwiseDw(int h, int w, int oh, int ow, int channels,
                            int count, const float *input, const float *dy,
                            float *dw) {
  using Reduce = cub::BlockReduce<float, kThreads>;
  __shared__ Reduce::TempStorage scratch;
  const int c = blockIdx.x / (Side * Side);
  const int k = blockIdx.x % (Side * Side);
  float sum = 0;
  for (unsigned i = threadIdx.x; i < count; i += kThreads) {
    const int nc = i / (oh * ow) * channels + c;
    const int y = static_cast<int>(i / ow % oh) * Stride - 1 + k / Side;
    const int x = static_cast<int>(i % ow) * Stride - 1 + k % Side;
    if (y >= 0 && x >= 0 && y < h && x < w) {
      sum += input[(nc * h + y) * w + x] * dy[nc * oh * ow + i % (oh * ow)];
    }
  }
  const float total = Reduce(scratch).Sum(sum);
  if (threadIdx.x == 0) {
    dw[blockIdx.x] = total;
  }
}

template <bool Backward>
__global__ void Conv2dKernel(conv2d::Geometry shape, OutputLayout layout,
                             const float *input, const float *weight,
                             const float *bias_or_grad_output, float *output,
                             Gradients gradients) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < layout.elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const auto column = i % layout.width;
    const auto row = i / layout.width % layout.height;
    const auto batch_and_channel = i / layout.width / layout.height;
    const auto channel = batch_and_channel % layout.channels;
    const auto batch_base =
        batch_and_channel / layout.channels * layout.input_channels;
    if constexpr (Backward) {
      const float grad = bias_or_grad_output[i];
      if (gradients.bias != nullptr) {
        atomicAdd(gradients.bias + channel, grad);
      }
      conv2d::VisitProducts(
          shape, batch_base, channel, row, column, [&](int64_t x, int64_t w) {
            if (gradients.input != nullptr) {
              atomicAdd(gradients.input + x, grad * weight[w]);
            }
            if (gradients.weight != nullptr) {
              atomicAdd(gradients.weight + w, grad * input[x]);
            }
          });
    } else {
      float sum = bias_or_grad_output ? bias_or_grad_output[channel] : 0.0f;
      conv2d::VisitProducts(
          shape, batch_base, channel, row, column,
          [&](int64_t x, int64_t w) { sum += input[x] * weight[w]; });
      output[i] = sum;
    }
  }
}

std::shared_ptr<Tensor> Zeros(const std::vector<int64_t> &dims,
                              const Device &device, cudaStream_t stream) {
  auto tensor = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  CUDA_CHECK(cudaMemsetAsync(tensor->DataPtr(), 0,
                             tensor->NumElements() * sizeof(float), stream));
  return tensor;
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(std::shared_ptr<Tensor> input,
                                      std::shared_ptr<Tensor> weight,
                                      std::shared_ptr<Tensor> bias,
                                      Conv2dOptions options) {
  const auto &x = input->Dims();
  const auto &w = weight->Dims();
  const auto y = conv2d::OutputDims(x, w, options);
  const auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(y, DataType::kFLOAT32, device);
#ifdef INFINITRAIN_USE_CUDNN_CONV2D
  if (UseCudnn()) {
    ConvolutionCudnn(device, x, w, y, options, input->DataPtr(),
                     weight->DataPtr(), bias ? bias->DataPtr() : nullptr,
                     output->DataPtr(), nullptr, {});
    return output;
  }
#endif
  if (UseGemm(options)) {
    ConvolutionGemm(device, x, w, y, options,
                    static_cast<const float *>(input->DataPtr()),
                    static_cast<const float *>(weight->DataPtr()),
                    static_cast<float *>(output->DataPtr()), nullptr, {});
    if (bias) {
      AddBias<<<Blocks(output->NumElements()), kThreads, 0,
                GetStream(device)>>>(
          output->NumElements(), y[1], y[2] * y[3],
          static_cast<const float *>(bias->DataPtr()),
          static_cast<float *>(output->DataPtr()));
      CUDA_CHECK(cudaGetLastError());
    }
    return output;
  }
  const OutputLayout layout{x[1], y[1], y[2], y[3],
                            static_cast<int64_t>(output->NumElements())};
  Conv2dKernel<false>
      <<<Blocks(layout.elements), kThreads, 0, GetStream(device)>>>(
          conv2d::MakeGeometry(x, w, options), layout,
          static_cast<const float *>(input->DataPtr()),
          static_cast<const float *>(weight->DataPtr()),
          bias ? static_cast<const float *>(bias->DataPtr()) : nullptr,
          static_cast<float *>(output->DataPtr()), {});
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::vector<std::shared_ptr<Tensor>> Conv2dBackward(
    std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> weight,
    std::shared_ptr<Tensor> grad_output, std::vector<bool> needed,
    Conv2dOptions options) {
  const auto &x = input->Dims();
  const auto &w = weight->Dims();
  const auto &y = grad_output->Dims();
  CHECK(y == conv2d::OutputDims(x, w, options));
  const auto device = input->GetDevice();
  const auto stream = GetStream(device);
  std::vector<std::shared_ptr<Tensor>> grads(needed.size());
  Gradients pointers;
  if (needed[0]) {
    grads[0] = Zeros(x, device, stream);
    pointers.input = static_cast<float *>(grads[0]->DataPtr());
  }
  if (needed[1]) {
    grads[1] = Zeros(w, device, stream);
    pointers.weight = static_cast<float *>(grads[1]->DataPtr());
  }
  if (needed.size() == 3 && needed[2]) {
    grads[2] = Zeros({w[0]}, device, stream);
    pointers.bias = static_cast<float *>(grads[2]->DataPtr());
  }

#ifdef INFINITRAIN_USE_CUDNN_CONV2D
  if (UseCudnn()) {
    ConvolutionCudnn(device, x, w, y, options, input->DataPtr(),
                     weight->DataPtr(), nullptr, nullptr,
                     grad_output->DataPtr(), pointers);
    return grads;
  }
#endif
  if (UseGemm(options)) {
    ConvolutionGemm(
        device, x, w, y, options, static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(weight->DataPtr()), nullptr,
        static_cast<const float *>(grad_output->DataPtr()), pointers);
    return grads;
  }
  const auto *reduce = std::getenv("INFINI_TRAIN_CUDA_DEPTHWISE_REDUCE");
  if (reduce && reduce[0] == '1' && reduce[1] == '\0' && x[0] > 0 &&
      options.groups == x[1] && w[0] == x[1] && options.padding == 1 &&
      w[2] == w[3] && (w[2] == 2 || w[2] == 3) &&
      (options.stride == 1 || options.stride == 2) &&
      input->NumElements() < (1U << 30) &&
      grad_output->NumElements() < (1U << 30) &&
      weight->NumElements() < (1U << 30)) {
    const auto *dy = static_cast<const float *>(grad_output->DataPtr());
    const auto launch = [&]<int Side, int Stride>() {
      if (pointers.input) {
        DepthwiseDx<Side, Stride>
            <<<Blocks(input->NumElements()), kThreads, 0, stream>>>(
                x[2], x[3], y[2], y[3], x[1], input->NumElements(),
                static_cast<const float *>(weight->DataPtr()), dy,
                pointers.input);
        CUDA_CHECK(cudaGetLastError());
      }
      if (pointers.weight) {
        DepthwiseDw<Side, Stride>
            <<<weight->NumElements(), kThreads, 0, stream>>>(
                x[2], x[3], y[2], y[3], x[1], y[0] * y[2] * y[3],
                static_cast<const float *>(input->DataPtr()), dy,
                pointers.weight);
        CUDA_CHECK(cudaGetLastError());
      }
    };
    if (w[2] == 3) {
      if (options.stride == 1)
        launch.operator()<3, 1>();
      else
        launch.operator()<3, 2>();
    } else {
      if (options.stride == 1)
        launch.operator()<2, 1>();
      else
        launch.operator()<2, 2>();
    }
    if (pointers.bias) {
      BiasGradient<<<Blocks(w[0]), kThreads, 0, stream>>>(
          x[0], w[0], y[2] * y[3], dy, pointers.bias);
      CUDA_CHECK(cudaGetLastError());
    }
    return grads;
  }
  const OutputLayout layout{x[1], y[1], y[2], y[3],
                            static_cast<int64_t>(grad_output->NumElements())};
  Conv2dKernel<true><<<Blocks(layout.elements), kThreads, 0, stream>>>(
      conv2d::MakeGeometry(x, w, options), layout,
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(weight->DataPtr()),
      static_cast<const float *>(grad_output->DataPtr()), nullptr, pointers);
  CUDA_CHECK(cudaGetLastError());
  return grads;
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Conv2dForward,
                infini_train::kernels::cuda::Conv2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Conv2dBackward,
                infini_train::kernels::cuda::Conv2dBackward)
