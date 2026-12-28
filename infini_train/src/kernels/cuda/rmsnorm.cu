#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kMaxRank = autograd::StridedRMSNorm::kMaxRank;
constexpr int kRmsThreads = 256;
constexpr int kTileCols = 32;
constexpr int kTileRows = 8;

// Pointers already include the storage offset. Rank zero denotes a dense
// leading layout. The feature stride is independent (e.g. x[..., ::2]).
struct RmsLayout {
  int64_t sizes[kMaxRank - 1];
  int64_t strides[kMaxRank - 1];
  int64_t col_stride;
  int leading_rank;
};

__device__ __forceinline__ int64_t RmsRowOffset(const RmsLayout &layout,
                                                int64_t row, int64_t width) {
  if (!layout.leading_rank) {
    return row * width;
  }
  int64_t base = 0;
  for (int d = layout.leading_rank - 1; d >= 0; --d) {
    base += (row % layout.sizes[d]) * layout.strides[d];
    row /= layout.sizes[d];
  }
  return base;
}

// Same 256-lane row partition as MeanForward. A fixed warp order removes
// atomic contention and run-to-run variation from the two broadcast adjoints.
__device__ __forceinline__ float RmsRowSum(float value, float *scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  if (!lane) {
    scratch[warp] = value;
  }
  __syncthreads();
  if (!threadIdx.x) {
    float sum = scratch[0];
#pragma unroll
    for (int i = 1; i < kRmsThreads / 32; ++i) {
      sum += scratch[i];
    }
    return sum;
  }
  return 0.f;
}

// A fixed register budget avoids local-memory spills. Larger rows and
// non-contiguous inputs retain the streaming kernels below.
constexpr int kCachedItems = 8;

template <bool Backward>
__global__ void RmsCachedRowsKernel(const float *x, const float *weight,
                                    float *out, float *stats, const float *dy,
                                    const float *saved, float eps, int64_t rows,
                                    int64_t width) {
  __shared__ float scratch[kRmsThreads / 32];
  __shared__ float factor;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t base = row * width + threadIdx.x;
    float values[kCachedItems], weights[kCachedItems];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kCachedItems; ++j) {
      const int idx = j * kRmsThreads;
      const int col = idx + threadIdx.x;
      if (col < width) {
        const float v = x[base + idx];
        const float w = weight[col];
        values[j] = v;
        weights[j] = Backward ? dy[base + idx] * w : w;
        sum += __fmul_rn(Backward ? weights[j] : v, v);
      }
    }
    const float total = RmsRowSum(sum, scratch);
    const float stat = Backward ? saved[row] : 0.f;
    const float inverse = Backward ? rsqrtf(stat) : 0.f;
    if (!threadIdx.x) {
      if constexpr (Backward) {
        const float d_stat = total * (-0.5f * ((1.f / stat) * inverse));
        factor = d_stat / static_cast<float>(width);
      } else {
        const float value = total / static_cast<float>(width) + eps;
        stats[row] = value;
        factor = rsqrtf(value);
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kCachedItems; ++j) {
      const int idx = j * kRmsThreads;
      if (idx + threadIdx.x < width) {
        const float v = values[j], w = weights[j];
        if constexpr (Backward) {
          out[base + idx] = __fmul_rn(w, inverse) + __fmul_rn(factor, 2.f * v);
        } else {
          out[base + idx] = (v * factor) * w;
        }
      }
    }
    __syncthreads();
  }
}

__global__ void RmsForwardKernel(const float *x, const float *weight,
                                 float *output, float *mean_eps,
                                 RmsLayout layout, int64_t weight_stride,
                                 float eps, int64_t rows, int64_t width) {
  __shared__ float scratch[kRmsThreads / 32];
  __shared__ float inverse;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t src = RmsRowOffset(layout, row, width);
    float squares = 0.f;
    for (int64_t col = threadIdx.x; col < width; col += kRmsThreads) {
      const float v = x[src + col * layout.col_stride];
      // Preserve the separate FP32 square and accumulation of the reference.
      squares += __fmul_rn(v, v);
    }
    const float sum = RmsRowSum(squares, scratch);
    if (!threadIdx.x) {
      const float stat = sum / static_cast<float>(width) + eps;
      mean_eps[row] = stat;
      inverse = rsqrtf(stat);
    }
    __syncthreads();
    for (int64_t col = threadIdx.x; col < width; col += kRmsThreads) {
      const float normalized = x[src + col * layout.col_stride] * inverse;
      output[row * width + col] = normalized * weight[col * weight_stride];
    }
    __syncthreads();
  }
}

__global__ void RmsInputGradKernel(const float *x, const float *weight,
                                   const float *mean_eps, const float *dy,
                                   float *dx, RmsLayout layout,
                                   RmsLayout grad_layout, int64_t weight_stride,
                                   int64_t rows, int64_t width) {
  __shared__ float scratch[kRmsThreads / 32];
  __shared__ float correction;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t src = RmsRowOffset(layout, row, width);
    const int64_t grad_src = RmsRowOffset(grad_layout, row, width);
    const float stat = mean_eps[row];
    const float inverse = rsqrtf(stat);
    float dot = 0.f;
    for (int64_t col = threadIdx.x; col < width; col += kRmsThreads) {
      const float g = dy[grad_src + col * grad_layout.col_stride] *
                      weight[col * weight_stride];
      dot += __fmul_rn(g, x[src + col * layout.col_stride]);
    }
    const float d_inverse = RmsRowSum(dot, scratch);
    if (!threadIdx.x) {
      // Follow RsqrtBackward, MeanBackward and PowBackward in FP32.
      const float d_stat = d_inverse * (-0.5f * ((1.f / stat) * inverse));
      correction = d_stat / static_cast<float>(width);
    }
    __syncthreads();
    for (int64_t col = threadIdx.x; col < width; col += kRmsThreads) {
      const float g = dy[grad_src + col * grad_layout.col_stride] *
                      weight[col * weight_stride];
      const float v = x[src + col * layout.col_stride];
      dx[row * width + col] =
          __fmul_rn(g, inverse) + __fmul_rn(correction, 2.f * v);
    }
    __syncthreads();
  }
}

// Each warp reads consecutive columns. Split long row ranges to keep enough
// blocks resident without allocating a token-by-channel gradient workspace.
__global__ void RmsWeightGradKernel(const float *x, const float *mean_eps,
                                    const float *dy, float *partials,
                                    RmsLayout layout, RmsLayout grad_layout,
                                    int64_t rows, int64_t width) {
  __shared__ float tile[kTileRows][kTileCols];
  const int lane = threadIdx.x;
  const int y = threadIdx.y;
  const int64_t split = blockIdx.y;
  const int64_t start = rows * split / gridDim.y;
  const int64_t stop = rows * (split + 1) / gridDim.y;
  for (int64_t base = static_cast<int64_t>(blockIdx.x) * kTileCols;
       base < width; base += static_cast<int64_t>(gridDim.x) * kTileCols) {
    const int64_t col = base + lane;
    float sum = 0.f;
    if (col < width) {
      for (int64_t row = start + y; row < stop; row += kTileRows) {
        const int64_t src = RmsRowOffset(layout, row, width);
        const int64_t grad_src = RmsRowOffset(grad_layout, row, width);
        const float normalized =
            x[src + col * layout.col_stride] * rsqrtf(mean_eps[row]);
        sum +=
            __fmul_rn(dy[grad_src + col * grad_layout.col_stride], normalized);
      }
    }
    tile[y][lane] = sum;
    __syncthreads();
#pragma unroll
    for (int stride = kTileRows / 2; stride > 0; stride /= 2) {
      if (y < stride) {
        tile[y][lane] += tile[y + stride][lane];
      }
      __syncthreads();
    }
    if (y == 0 && col < width) {
      partials[split * width + col] = tile[0][lane];
    }
    __syncthreads();
  }
}

// Each warp covers 128 adjacent features. Retain the scalar split
// boundaries, eight row lanes and reduction order for every feature.
__global__ void RmsPackedWeightGradKernel(const float4 *x,
                                          const float *mean_eps,
                                          const float4 *dy, float4 *partials,
                                          int64_t rows, int64_t packs) {
  __shared__ float4 tile[kTileRows][kTileCols];
  const int lane = threadIdx.x, y = threadIdx.y;
  const int64_t start = rows * blockIdx.y / gridDim.y;
  const int64_t stop = rows * (blockIdx.y + 1) / gridDim.y;
  const int64_t col = blockIdx.x * kTileCols + lane;
  float4 sum{};
  if (col < packs) {
#pragma unroll 2
    for (int64_t row = start + y; row < stop; row += kTileRows) {
      const int64_t i = row * packs + col;
      const float4 v = x[i], g = dy[i];
      const float inv = rsqrtf(mean_eps[row]);
      sum.x += __fmul_rn(g.x, v.x * inv);
      sum.y += __fmul_rn(g.y, v.y * inv);
      sum.z += __fmul_rn(g.z, v.z * inv);
      sum.w += __fmul_rn(g.w, v.w * inv);
    }
  }
  tile[y][lane] = sum;
  __syncthreads();
#pragma unroll
  for (int stride = kTileRows / 2; stride > 0; stride /= 2) {
    if (y < stride) {
      const float4 other = tile[y + stride][lane];
      sum.x += other.x;
      sum.y += other.y;
      sum.z += other.z;
      sum.w += other.w;
      tile[y][lane] = sum;
    }
    __syncthreads();
  }
  if (y == 0 && col < packs) {
    partials[blockIdx.y * packs + col] = sum;
  }
}

__global__ void RmsWeightSumKernel(const float *partials, float *dw,
                                   int64_t splits, int64_t width) {
  for (int64_t col =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       col < width; col += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float sum = 0.f;
    for (int64_t s = 0; s < splits; ++s) {
      sum += partials[s * width + col];
    }
    dw[col] = sum;
  }
}

using RmsTensor = std::shared_ptr<Tensor>;

RmsLayout DescribeRows(const Tensor &tensor) {
  CHECK(tensor.Dtype() == DataType::kFLOAT32);
  CHECK_GT(tensor.NumElements(), 0);
  CHECK_GE(tensor.Dims().size(), 1);
  CHECK_LE(tensor.Dims().size(), kMaxRank);
  RmsLayout result{};
  result.col_stride = tensor.Strides().back();
  if (!tensor.IsContiguous()) {
    result.leading_rank = static_cast<int>(tensor.Dims().size()) - 1;
    for (int d = 0; d < result.leading_rank; ++d) {
      result.sizes[d] = tensor.Dims()[d];
      result.strides[d] = tensor.Strides()[d];
    }
  }
  return result;
}

void CheckWeight(const Tensor &weight, int64_t width) {
  CHECK(weight.Dtype() == DataType::kFLOAT32);
  CHECK_EQ(weight.Dims().size(), 1);
  CHECK_EQ(weight.Dims()[0], width);
}

cudaStream_t RmsStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

int RmsBlocks(int64_t n) {
  return static_cast<int>(std::min<int64_t>(65535, n));
}
}  // namespace

std::pair<RmsTensor, RmsTensor> StridedRMSNormForward(const RmsTensor &x,
                                                      const RmsTensor &weight,
                                                      float eps) {
  const auto layout = DescribeRows(*x);
  const int64_t width = x->Dims().back();
  CheckWeight(*weight, width);
  const int64_t rows = x->NumElements() / width;
  const auto device = x->GetDevice();
  auto y = std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32, device);
  auto stats = std::make_shared<Tensor>(std::vector<int64_t>{rows},
                                        DataType::kFLOAT32, device);
  const auto stream = RmsStream(device);
  const auto *input = static_cast<const float *>(x->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  auto *out = static_cast<float *>(y->DataPtr());
  auto *mean_eps = static_cast<float *>(stats->DataPtr());
  if (x->IsContiguous() && weight->IsContiguous() &&
      width <= kRmsThreads * kCachedItems) {
    RmsCachedRowsKernel<false><<<RmsBlocks(rows), kRmsThreads, 0, stream>>>(
        input, w, out, mean_eps, nullptr, nullptr, eps, rows, width);
  } else {
    RmsForwardKernel<<<RmsBlocks(rows), kRmsThreads, 0, stream>>>(
        input, w, out, mean_eps, layout, weight->Strides()[0], eps, rows,
        width);
  }
  CUDA_CHECK(cudaGetLastError());
  return {y, stats};
}

std::pair<RmsTensor, RmsTensor> StridedRMSNormBackward(const RmsTensor &x,
                                                       const RmsTensor &weight,
                                                       const RmsTensor &stats,
                                                       const RmsTensor &dy) {
  const auto layout = DescribeRows(*x);
  const auto grad_layout = DescribeRows(*dy);
  CHECK(dy->Dims() == x->Dims());
  const int64_t width = x->Dims().back();
  CheckWeight(*weight, width);
  const int64_t rows = x->NumElements() / width;
  CHECK(stats->Dtype() == DataType::kFLOAT32 && stats->IsContiguous());
  CHECK_EQ(stats->NumElements(), rows);
  const auto device = x->GetDevice();
  const auto stream = RmsStream(device);
  auto dx = std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32, device);
  auto dw =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
  const auto *input = static_cast<const float *>(x->DataPtr());
  const auto *grad = static_cast<const float *>(dy->DataPtr());
  const auto *mean_eps = static_cast<const float *>(stats->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  auto *grad_input = static_cast<float *>(dx->DataPtr());
  const bool dense = x->IsContiguous() && dy->IsContiguous();
  if (dense && weight->IsContiguous() && width <= kRmsThreads * kCachedItems) {
    RmsCachedRowsKernel<true><<<RmsBlocks(rows), kRmsThreads, 0, stream>>>(
        input, w, grad_input, nullptr, grad, mean_eps, 0.f, rows, width);
  } else {
    RmsInputGradKernel<<<RmsBlocks(rows), kRmsThreads, 0, stream>>>(
        input, w, mean_eps, grad, grad_input, layout, grad_layout,
        weight->Strides()[0], rows, width);
  }
  CUDA_CHECK(cudaGetLastError());
  const int64_t splits = std::min<int64_t>(64, 1 + (rows - 1) / 128);
  auto partials = splits == 1 ? dw
                              : std::make_shared<Tensor>(
                                    std::vector<int64_t>{splits, width},
                                    DataType::kFLOAT32, device);
  auto *part = static_cast<float *>(partials->DataPtr());
  const auto aligned = [](const float *p) {
    return reinterpret_cast<uintptr_t>(p) % alignof(float4) == 0;
  };
  const dim3 block(kTileCols, kTileRows);
  const int64_t packs = width / 4;
  if (dense && width % 4 == 0 && packs >= kTileCols &&
      packs <= 65535 * kTileCols && aligned(input) && aligned(grad) &&
      aligned(part)) {
    const dim3 grid(RmsBlocks(1 + (packs - 1) / kTileCols), splits);
    RmsPackedWeightGradKernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4 *>(input), mean_eps,
        reinterpret_cast<const float4 *>(grad),
        reinterpret_cast<float4 *>(part), rows, packs);
  } else {
    const dim3 grid(RmsBlocks(1 + (width - 1) / kTileCols), splits);
    RmsWeightGradKernel<<<grid, block, 0, stream>>>(
        input, mean_eps, grad, part, layout, grad_layout, rows, width);
  }
  CUDA_CHECK(cudaGetLastError());
  if (splits > 1) {
    RmsWeightSumKernel<<<RmsBlocks(1 + (width - 1) / kRmsThreads), kRmsThreads,
                         0, stream>>>(
        static_cast<const float *>(partials->DataPtr()),
        static_cast<float *>(dw->DataPtr()), splits, width);
    CUDA_CHECK(cudaGetLastError());
  }
  return {dx, dw};
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, StridedRMSNormForward,
                infini_train::kernels::cuda::StridedRMSNormForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, StridedRMSNormBackward,
                infini_train::kernels::cuda::StridedRMSNormBackward)
