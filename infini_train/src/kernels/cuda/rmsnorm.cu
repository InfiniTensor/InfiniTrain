#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/kernels/cuda/common/normalization_rows.cuh"

namespace infini_train::kernels::cuda {
namespace {
using TensorPtr = std::shared_ptr<Tensor>;
constexpr int kThreads = 256;
using Reduce = cub::BlockReduce<float, kThreads>;

struct RowInput {
  const float *data;
  RowLayout layout;

  __device__ float Get(int64_t row, int64_t col = 0) const {
    return data[layout.Base(row) + col * layout.channel_stride];
  }
};

RowInput ReadRows(const TensorPtr &t) {
  return {static_cast<const float *>(t->DataPtr()), Rows(*t)};
}

__global__ void RMSNormForwardKernel(RowInput input, const float *weight,
                                     int64_t ws, int64_t cols, float eps,
                                     float *output, float *stats) {
  __shared__ Reduce::TempStorage scratch;
  __shared__ float inv;
  const int64_t row = blockIdx.x;
  float squares = 0.f;
  for (int64_t c = threadIdx.x; c < cols; c += kThreads) {
    const float x = input.Get(row, c);
    squares += __fmul_rn(x, x);
  }
  const float sum = Reduce(scratch).Sum(squares);
  if (threadIdx.x == 0) {
    // Save the argument of rsqrt, as in the composite backward, instead of
    // retaining a full [batch, token, channel] normalized activation.
    const float stat = sum / cols + eps;
    stats[row] = stat;
    inv = rsqrtf(stat);
  }
  __syncthreads();
  for (int64_t c = threadIdx.x; c < cols; c += kThreads)
    output[row * cols + c] = (input.Get(row, c) * inv) * weight[c * ws];
}

template <int Width>
__global__ void RMSNormInputGradKernel(RowInput input, RowInput dy,
                                       RowInput stats, const float *weight,
                                       int64_t ws, int64_t cols, float *dx) {
  __shared__ Reduce::TempStorage scratch;
  __shared__ float dmean;
  const int64_t row = blockIdx.x;
  const float stat = stats.Get(row);
  const float inv = rsqrtf(stat);
  float dot = 0.f;
  // Match the lane grouping of the row-broadcast multiply in the composite
  // graph. Each multiplication rounds before the sum.
  for (int64_t group = threadIdx.x; group < cols / Width; group += kThreads) {
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      const int64_t c = group * Width + i;
      const float dn = dy.Get(row, c) * weight[c * ws];
      dot += __fmul_rn(dn, input.Get(row, c));
    }
  }
  const float dinv = Reduce(scratch).Sum(dot);
  if (threadIdx.x == 0) dmean = (dinv * (-0.5f * ((1.f / stat) * inv))) / cols;
  __syncthreads();
  for (int64_t c = threadIdx.x; c < cols; c += kThreads) {
    const float dn = dy.Get(row, c) * weight[c * ws];
    const float x = input.Get(row, c);
    dx[row * cols + c] = __fadd_rn(dn * inv, (x + x) * dmean);
  }
}

// One block owns a tile of channels. Accumulate in a fixed order without
// atomics or a workspace proportional to the number of tokens.
constexpr int kChannels = 32;
constexpr int kRows = 16;
__global__ void RMSNormWeightGradKernel(RowInput input, RowInput dy,
                                        RowInput stats, int64_t rows,
                                        int64_t cols, float *dw) {
  __shared__ float subtotal[kRows][kChannels];
  const int64_t c = int64_t{blockIdx.x} * kChannels + threadIdx.x;
  float sum = 0.f;
  if (c < cols) {
    for (int64_t r = threadIdx.y; r < rows; r += kRows) {
      const float norm = input.Get(r, c) * rsqrtf(stats.Get(r));
      sum += __fmul_rn(norm, dy.Get(r, c));
    }
  }
  subtotal[threadIdx.y][threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.y == 0 && c < cols) {
    for (int i = 1; i < kRows; ++i) sum += subtotal[i][threadIdx.x];
    dw[c] = sum;
  }
}

int CheckRmsNorm(const TensorPtr &input, const TensorPtr &weight) {
  if (!input || !weight || !input->GetDevice().IsCUDA() ||
      input->GetDevice() != weight->GetDevice() ||
      input->Dtype() != DataType::kFLOAT32 ||
      weight->Dtype() != input->Dtype() || input->Dims().size() != 3 ||
      !input->NumElements() || weight->Dims().size() != 1 ||
      weight->Dims()[0] != input->Dims()[2])
    throw std::invalid_argument(
        "CUDA RMSNorm requires nonempty FP32 [B,T,C] and [C] on one device");
  return CheckedInt32(
      CheckedMulInt64(input->Dims()[0], input->Dims()[1], "RMSNorm rows"),
      "RMSNorm grid");
}

cudaStream_t CurrentStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

std::pair<TensorPtr, TensorPtr> RMSNormForward(const TensorPtr &input,
                                               const TensorPtr &weight,
                                               float eps) {
  const int rows = CheckRmsNorm(input, weight);
  const auto device = input->GetDevice();
  const auto &dims = input->Dims();
  auto output = std::make_shared<Tensor>(dims, input->Dtype(), device);
  auto stats = std::make_shared<Tensor>(std::vector<int64_t>{dims[0], dims[1]},
                                        input->Dtype(), device);
  RMSNormForwardKernel<<<rows, kThreads, 0, CurrentStream(device)>>>(
      ReadRows(input), static_cast<const float *>(weight->DataPtr()),
      weight->Strides()[0], dims[2], eps,
      static_cast<float *>(output->DataPtr()),
      static_cast<float *>(stats->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
  return {output, stats};
}

std::pair<TensorPtr, TensorPtr> RMSNormBackward(const TensorPtr &input,
                                                const TensorPtr &weight,
                                                const TensorPtr &stats,
                                                const TensorPtr &dy,
                                                bool need_dx, bool need_dw) {
  const int rows = CheckRmsNorm(input, weight);
  const auto device = input->GetDevice();
  const auto &dims = input->Dims();
  if (!dy || !stats || dy->Dims() != dims || stats->Dims().size() != 2 ||
      stats->Dims()[0] != dims[0] || stats->Dims()[1] != dims[1] ||
      dy->GetDevice() != device || stats->GetDevice() != device ||
      dy->Dtype() != input->Dtype() || stats->Dtype() != input->Dtype())
    throw std::invalid_argument("CUDA RMSNorm invalid gradient or statistics");
  const auto stream = CurrentStream(device);
  const int64_t cols = dims[2];
  TensorPtr dx, dw;
  if (need_dx) {
    dx = std::make_shared<Tensor>(dims, input->Dtype(), device);
    auto launch = [&]<int width>() {
      RMSNormInputGradKernel<width><<<rows, kThreads, 0, stream>>>(
          ReadRows(input), ReadRows(dy), ReadRows(stats),
          static_cast<const float *>(weight->DataPtr()), weight->Strides()[0],
          cols, static_cast<float *>(dx->DataPtr()));
    };
    if (cols % 4 == 0)
      launch.template operator()<4>();
    else
      launch.template operator()<1>();
    CUDA_CHECK(cudaGetLastError());
  }
  if (need_dw) {
    const int blocks = CheckedGridBlocks(cols, kChannels, "RMSNorm weight");
    dw = std::make_shared<Tensor>(weight->Dims(), weight->Dtype(), device);
    RMSNormWeightGradKernel<<<blocks, dim3(kChannels, kRows), 0, stream>>>(
        ReadRows(input), ReadRows(dy), ReadRows(stats), rows, cols,
        static_cast<float *>(dw->DataPtr()));
    CUDA_CHECK(cudaGetLastError());
  }
  return {dx, dw};
}
}  // namespace
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA,
                                  RMSNormForward,
                                  infini_train::kernels::cuda::RMSNormForward,
                                  true, true)
REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA,
                                  RMSNormBackward,
                                  infini_train::kernels::cuda::RMSNormBackward,
                                  true, true)
