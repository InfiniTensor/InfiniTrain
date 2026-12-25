#include <cstdint>
#include <memory>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/cub_compat.cuh"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_layout.cuh"

namespace infini_train::kernels::cuda {
namespace {
constexpr int kThreads = 128;
using Reduction = cub::BlockReduce<float, kThreads>;

template <typename T>
__global__ void NormalizeHeads(const T *input, StridedLayout layout,
                               int64_t width, float eps, float *normalized,
                               float *inverse_rms) {
  const int64_t row = blockIdx.x;
  const auto element_stride = layout.strides[layout.rank - 1];
  const size_t base = layout.Offset(row * width);
  float sum = 0;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
    float x = common::cuda::Cast<float>(input[base + i * element_stride]);
    sum += x * x;
  }
  __shared__ typename Reduction::TempStorage scratch;
  __shared__ float scale;
  const float total = Reduction(scratch).Sum(sum);
  if (threadIdx.x == 0) {
    scale = rsqrtf(total / width + eps);
    inverse_rms[row] = scale;
  }
  __syncthreads();
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
    normalized[row * width + i] =
        common::cuda::Cast<float>(input[base + i * element_stride]) * scale;
  }
}

// Reproduce the FP32 Pow -> Mean -> Add -> Rsqrt forward reduction order.
__global__ void NormalizeDense(const float *input, const float *weight,
                               int64_t width, float eps, float exponent,
                               float *normalized, float *inverse_rms,
                               float *mean_square_eps) {
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage scratch;
  __shared__ float scale;
  const size_t start = static_cast<size_t>(blockIdx.x) * width;
  float sum = 0;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
    sum = __fadd_rn(sum, powf(input[start + i], exponent));
  const float total = Reduce(scratch).Reduce(sum, CubSumOp());
  if (threadIdx.x == 0) {
    mean_square_eps[blockIdx.x] =
        __fadd_rn(total / static_cast<float>(width), eps);
    scale = rsqrtf(mean_square_eps[blockIdx.x]);
    inverse_rms[blockIdx.x] = scale;
  }
  __syncthreads();
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
    normalized[start + i] = __fmul_rn(input[start + i], scale) * weight[i];
}

__global__ void NormalizeHeadsGrad(const float *normalized,
                                   const float *inverse_rms, const float *grad,
                                   int64_t width, float *dx) {
  const int64_t row = blockIdx.x;
  const int64_t base = row * width;
  float dot = 0;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
    dot += grad[base + i] * normalized[base + i];
  __shared__ typename Reduction::TempStorage scratch;
  __shared__ float mean;
  const float total = Reduction(scratch).Sum(dot);
  if (threadIdx.x == 0) mean = total / width;
  __syncthreads();
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
    dx[base + i] =
        (grad[base + i] - normalized[base + i] * mean) * inverse_rms[row];
}

cudaStream_t StreamFor(Device device) {
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> RMSNormalizeHeadsForward(
    const std::shared_ptr<Tensor> &input, float eps) {
  const auto &sizes = input->Dims();
  CHECK(!sizes.empty() && sizes.size() <= StridedLayout::kMaxRank);
  const auto layout = StridedLayout::From(*input);
  const auto device = input->GetDevice();
  auto y = std::make_shared<Tensor>(sizes, DataType::kFLOAT32, device);
  auto inv = std::make_shared<Tensor>(
      std::vector<int64_t>(sizes.begin(), sizes.end() - 1), DataType::kFLOAT32,
      device);
  const auto stream = StreamFor(device);
  auto launch = [&]<typename T>() {
    NormalizeHeads<<<inv->NumElements(), kThreads, 0, stream>>>(
        static_cast<const T *>(input->DataPtr()), layout, sizes.back(), eps,
        static_cast<float *>(y->DataPtr()),
        static_cast<float *>(inv->DataPtr()));
  };
  if (input->Dtype() == DataType::kFLOAT32) {
    launch.template operator()<float>();
  } else {
    CHECK(input->Dtype() == DataType::kBFLOAT16);
    launch.template operator()<__nv_bfloat16>();
  }
  CUDA_CHECK(cudaGetLastError());
  return {y, inv};
}

std::shared_ptr<Tensor> RMSNormalizeHeadsBackward(
    const std::shared_ptr<Tensor> &normalized,
    const std::shared_ptr<Tensor> &inverse_rms,
    const std::shared_ptr<Tensor> &grad) {
  const auto device = normalized->GetDevice();
  const auto dy = grad->Dtype() == DataType::kFLOAT32
                      ? grad
                      : std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
  auto dx =
      std::make_shared<Tensor>(normalized->Dims(), DataType::kFLOAT32, device);
  NormalizeHeadsGrad<<<inverse_rms->NumElements(), kThreads, 0,
                       StreamFor(device)>>>(
      static_cast<const float *>(normalized->DataPtr()),
      static_cast<const float *>(inverse_rms->DataPtr()),
      static_cast<const float *>(dy->DataPtr()), normalized->Dims().back(),
      static_cast<float *>(dx->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
  return dx;
}
std::vector<std::shared_ptr<Tensor>> WeightedRMSNormalizeDenseForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    float eps) {
  const auto device = input->GetDevice();
  auto shape = input->Dims();
  const int64_t width = shape.back();
  auto y = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  shape.back() = 1;
  auto inv = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  auto mean_square_eps =
      std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  NormalizeDense<<<inv->NumElements(), 256, 0, StreamFor(device)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(weight->DataPtr()), width, eps, 2.0f,
      static_cast<float *>(y->DataPtr()), static_cast<float *>(inv->DataPtr()),
      static_cast<float *>(mean_square_eps->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
  return {y, inv, mean_square_eps};
}

__global__ void DenseRMSGrad(const float *dy, const float *input,
                             const float *weight, const float *scale,
                             const float *mean_square_eps, int64_t width,
                             float exponent, float *dx, bool add) {
  // Follow Mul, Rsqrt, Mean and Pow backward in their original FP32 order.
  // Reducing dy*x also avoids reconstructing x from its normalized value.
  using Reduce = cub::BlockReduce<float, 256>;
  __shared__ typename Reduce::TempStorage scratch;
  __shared__ float dsquare;
  const int row = blockIdx.x;
  const size_t start = static_cast<size_t>(row) * width;
  float dot = 0;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
    dot = __fadd_rn(
        dot, __fmul_rn(__fmul_rn(dy[start + i], weight[i]), input[start + i]));
  const float dscale = Reduce(scratch).Reduce(dot, CubSumOp());
  const float inv = scale[row];
  if (threadIdx.x == 0) {
    const float derivative = -0.5f * ((1.0f / mean_square_eps[row]) * inv);
    dsquare = (dscale * derivative) / static_cast<float>(width);
  }
  __syncthreads();
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float direct = __fmul_rn(__fmul_rn(dy[start + i], weight[i]), inv);
    const float value = __fadd_rn(
        direct, __fmul_rn(dsquare, 2.0f * powf(input[start + i], exponent)));
    dx[start + i] = add ? __fadd_rn(dx[start + i], value) : value;
  }
}

// Reconstruct x * inv in registers. Keep the same 64-row partition and
// summation order as LastDimMulBackwardTile, including the final short tile.
__global__ void DenseWeightPartials(const float *dy, const float *x,
                                    const float *inv, int64_t rows,
                                    int64_t width, float *partials) {
  __shared__ float sums[8][32];
  const int64_t col = int64_t(blockIdx.x) * 32 + threadIdx.x;
  const int64_t begin = int64_t(blockIdx.y) * 64;
  float sum = 0;
  if (col < width) {
    for (int i = threadIdx.y; i < 64 && begin + i < rows; i += 8) {
      auto index = (begin + i) * width + col;
      sum += dy[index] * __fmul_rn(x[index], inv[begin + i]);
    }
  }
  sums[threadIdx.y][threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.y == 0 && col < width) {
    for (int lane = 1; lane < 8; ++lane) sum += sums[lane][threadIdx.x];
    partials[blockIdx.y * width + col] = sum;
  }
}

__global__ void DenseWeightReduce(const float *partials, int64_t tiles,
                                  int64_t width, float *dw) {
  const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= width) return;
  float sum = 0;
  for (int64_t t = 0; t < tiles; ++t) sum += partials[t * width + col];
  dw[col] = sum;
}

std::vector<std::shared_ptr<Tensor>> WeightedRMSNormalizeDenseBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &scale,
    const std::shared_ptr<Tensor> &mean_square_eps,
    const std::shared_ptr<Tensor> &dy, bool need_input, bool need_weight,
    const std::shared_ptr<Tensor> &residual) {
  const auto device = input->GetDevice();
  auto grad = dy->Dtype() == DataType::kFLOAT32
                  ? dy
                  : std::make_shared<Tensor>(dy->ToData(DataType::kFLOAT32));
  const auto stream = StreamFor(device);
  const int64_t rows = scale->NumElements();
  const int64_t width = input->Dims().back();
  std::shared_ptr<Tensor> dx, dw;
  if (need_weight) {
    const int64_t tiles = (rows + 63) / 64;
    dw = std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
    auto tmp = std::make_shared<Tensor>(std::vector<int64_t>{tiles, width},
                                        DataType::kFLOAT32, device);
    DenseWeightPartials<<<dim3((width + 31) / 32, tiles), dim3(32, 8), 0,
                          stream>>>(
        static_cast<const float *>(grad->DataPtr()),
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(scale->DataPtr()), rows, width,
        static_cast<float *>(tmp->DataPtr()));
    DenseWeightReduce<<<(width + 127) / 128, 128, 0, stream>>>(
        static_cast<const float *>(tmp->DataPtr()), tiles, width,
        static_cast<float *>(dw->DataPtr()));
  }
  if (need_input) {
    dx = residual ? residual
                  : std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             device);
    DenseRMSGrad<<<scale->NumElements(), 256, 0, StreamFor(device)>>>(
        static_cast<const float *>(grad->DataPtr()),
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(weight->DataPtr()),
        static_cast<const float *>(scale->DataPtr()),
        static_cast<const float *>(mean_square_eps->DataPtr()),
        input->Dims().back(), 1.0f, static_cast<float *>(dx->DataPtr()),
        bool(residual));
  }
  CUDA_CHECK(cudaGetLastError());
  return {dx, dw};
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                RMSNormalizeHeadsForward,
                infini_train::kernels::cuda::RMSNormalizeHeadsForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                RMSNormalizeHeadsBackward,
                infini_train::kernels::cuda::RMSNormalizeHeadsBackward)

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                WeightedRMSNormalizeDenseForward,
                infini_train::kernels::cuda::WeightedRMSNormalizeDenseForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                WeightedRMSNormalizeDenseBackward,
                infini_train::kernels::cuda::WeightedRMSNormalizeDenseBackward)
