#pragma once

#include <algorithm>
#include <cstdint>

#include "infini_train/include/common/cuda/kernel_helper.cuh"

namespace infini_train::kernels::cuda {

constexpr int kParamThreads = 512;
constexpr int kParamColumns = 8;

inline int ParameterBlocks(int64_t width) {
  return static_cast<int>(
      std::min<int64_t>(1 + (width - 1) / kParamColumns, 65535));
}

// The original 256-lane reduction visits rows i, i + 256, ... in each
// lane. A warp then folds adjacent pairs at distances 1, 2, 4, 8 and 16.
// A group of eight physical lanes loads neighboring columns, with
// four adjacent logical rows per lane. Two physical warps cover each
// original warp. Join each pair before summing the eight warp results.
template <typename T, typename Reader>
__global__ void ParameterGradKernel(Reader reader, T *weight_out, T *bias_out,
                                    int64_t rows, int64_t width) {
  constexpr int kCols = kParamColumns;
  constexpr int kItems = 4;
  constexpr int kRows = kParamThreads / kCols * kItems;
  static_assert(kRows == 256);
  constexpr int kWarps = kParamThreads / 32;
  constexpr bool kWeight = Reader::kWeight;
  __shared__ float sum_w[kWarps][kCols];
  __shared__ float sum_b[kWarps][kCols];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int x = lane % kCols;
  const int first = (threadIdx.x / kCols) * kItems;
  const int64_t step = static_cast<int64_t>(gridDim.x) * kCols;
  for (int64_t tile = static_cast<int64_t>(blockIdx.x) * kCols; tile < width;
       tile += step) {
    const int64_t col = tile + x;
    float w[kItems]{}, b[kItems]{};
    if (col < width) {
#pragma unroll 1
      for (int64_t base = first; base < rows; base += kRows) {
#pragma unroll
        for (int i = 0; i < kItems; i++) {
          const int64_t row = base + i;
          if (row < rows) {
            const float grad = reader.Gradient(row, col, width);
            if constexpr (kWeight) {
              w[i] += grad * reader.Normalized(row, col, width);
            }
            b[i] += grad;
          }
        }
      }
    }
#pragma unroll
    for (int stride = 1; stride < kItems; stride *= 2) {
#pragma unroll
      for (int j = 0; j < kItems; j += stride * 2) {
        if constexpr (kWeight) {
          w[j] += w[j + stride];
        }
        b[j] += b[j + stride];
      }
    }
    float bias = b[0], weight = w[0];
#pragma unroll
    for (int stride = kCols; stride < 32; stride *= 2) {
      bias += __shfl_down_sync(0xffffffffu, bias, stride);
      if constexpr (kWeight) {
        weight += __shfl_down_sync(0xffffffffu, weight, stride);
      }
    }
    if (lane < kCols) {
      sum_b[warp][x] = bias;
      if constexpr (kWeight) {
        sum_w[warp][x] = weight;
      }
    }
    __syncthreads();
    if (threadIdx.x < kCols && col < width) {
      // The final distance-16 add joins each pair of half-warps.
      bias += sum_b[1][x];
      if constexpr (kWeight) {
        weight += sum_w[1][x];
      }
#pragma unroll
      for (int i = 2; i < kWarps; i += 2) {
        bias += sum_b[i][x] + sum_b[i + 1][x];
        if constexpr (kWeight) {
          weight += sum_w[i][x] + sum_w[i + 1][x];
        }
      }
      bias_out[col] = common::cuda::Cast<T>(bias);
      if constexpr (kWeight) {
        weight_out[col] = common::cuda::Cast<T>(weight);
      }
    }
    if (tile + step < width) {
      __syncthreads();
    }
  }
}
}  // namespace infini_train::kernels::cuda
