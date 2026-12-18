#include "infini_train/src/kernels/cuda/conv2d_winograd.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

// Winograd F(2x2, 3x3) with exact transforms (entries 0, +-1, +-1/2):
//   B^T = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]
//   G   = [[1, 0, 0], [1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [0, 0, 1]]
//   A^T = [[1, 1, 1, 0], [0, 1, -1, -1]]
// Forward / grad_input: Y = A^T [(G g G^T) .* (B^T d B)] A, where grad_input
// uses the 180-degree rotated filter with input/output channels swapped.
// grad_weight (F(3x3, 2x2)): dW = G^T [(A dy A^T) .* (B^T d B)] G.
// The 16 element-wise products become 16 batched GEMMs over channels.

namespace infini_train::kernels::cuda {
namespace {

using infini_train::common::cuda::DispatchIndexType;
using infini_train::core::cuda::GetCudaStream;

constexpr int kBlockSize = 256;
// A transformed tile has 4x4 elements; an output tile has 2x2 pixels.
constexpr int64_t kTileElems = 16;
// grad_weight splits the tile (GEMM K) dimension into slices of about
// kTilesPerSlice tiles so its batched GEMM exposes enough CTAs. Partial sums
// [slices, 16, c_out, c_in] are capped at kMaxSliceBytes and kMaxSlices.
constexpr int64_t kTilesPerSlice = 256;
constexpr int64_t kMaxSliceBytes = 32LL * 1024 * 1024;
constexpr int64_t kMaxSlices = 64;
constexpr int64_t kWorkspaceAlign = 256;

// Splits an h x w map into ceil(h/2) x ceil(w/2) output tiles; tile
// p = (n * tiles_h + th) * tiles_w + tw has its top-left pixel at
// (2 * th, 2 * tw).
struct TileGrid {
  int h;
  int w;
  int tiles_h;
  int tiles_w;
  int64_t tiles_per_sample;
};

TileGrid MakeTileGrid(int64_t h, int64_t w) {
  const int64_t tiles_h = CEIL_DIV(h, 2);
  const int64_t tiles_w = CEIL_DIV(w, 2);
  return TileGrid{
      .h = static_cast<int>(h),
      .w = static_cast<int>(w),
      .tiles_h = static_cast<int>(tiles_h),
      .tiles_w = static_cast<int>(tiles_w),
      .tiles_per_sample = tiles_h * tiles_w,
  };
}

template <typename IndexT>
struct TileOrigin {
  IndexT n;
  int row;
  int col;
};

template <typename IndexT>
__device__ __forceinline__ TileOrigin<IndexT> DecodeTile(IndexT p, int tiles_h,
                                                         int tiles_w) {
  const IndexT q = p / tiles_w;
  return TileOrigin<IndexT>{
      .n = q / tiles_h,
      .row = 2 * static_cast<int>(q % tiles_h),
      .col = 2 * static_cast<int>(p % tiles_w),
  };
}

// u[xi][r][c] = (G g G^T)[xi] for u of shape [16, rows, cols], one thread per
// (r, c) so stores are coalesced. Forward: rows = c_out, cols = c_in and
// g = weight[r][c]. Backward-input (kFlip): rows = c_in, cols = c_out and
// g = rot180(weight[c][r]).
template <bool kFlip>
__global__ void __launch_bounds__(kBlockSize)
    FilterTransformKernel(const float *__restrict__ weight,
                          float *__restrict__ u, int64_t rows, int64_t cols) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }
  const int64_t r = idx / cols;
  const int64_t c = idx - r * cols;
  const float *g9 = weight + (kFlip ? (c * rows + r) : idx) * 9;
  float g[3][3];
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    g[i / 3][i % 3] = __ldg(g9 + (kFlip ? 8 - i : i));
  }
  float t[4][3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    t[0][j] = g[0][j];
    t[1][j] = 0.5f * (g[0][j] + g[1][j] + g[2][j]);
    t[2][j] = 0.5f * (g[0][j] - g[1][j] + g[2][j]);
    t[3][j] = g[2][j];
  }
  const int64_t xi_stride = rows * cols;
  float *dst = u + idx;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[(i * 4 + 0) * xi_stride] = t[i][0];
    dst[(i * 4 + 1) * xi_stride] = 0.5f * (t[i][0] + t[i][1] + t[i][2]);
    dst[(i * 4 + 2) * xi_stride] = 0.5f * (t[i][0] - t[i][1] + t[i][2]);
    dst[(i * 4 + 3) * xi_stride] = t[i][2];
  }
}

// Transforms one (channel, tile) per thread into the batched-GEMM layout
// out[((xi * num_slices + s) * channels + c) * slice_tiles + pl] with tile
// p = s * slice_tiles + pl. Input tiles (B^T d B) read the 4x4 window at
// (row - 1, col - 1); grad_output tiles (kGradOutput, A dy A^T) read the 2x2
// window at (row, col). Pixels outside the map and padding tiles
// (p >= num_tiles) contribute zeros.
template <typename IndexT, bool kGradOutput>
__global__ void __launch_bounds__(kBlockSize)
    TileTransformKernel(const float *__restrict__ src, float *__restrict__ out,
                        IndexT channels, int h, int w, int tiles_h, int tiles_w,
                        IndexT num_tiles, IndexT slice_tiles,
                        IndexT num_slices) {
  const IndexT padded_tiles = num_slices * slice_tiles;
  const IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= channels * padded_tiles) {
    return;
  }
  const IndexT c = idx / padded_tiles;
  const IndexT p = idx - c * padded_tiles;
  const IndexT s = p / slice_tiles;

  float t[4][4] = {};
  if (p < num_tiles) {
    const auto tile = DecodeTile(p, tiles_h, tiles_w);
    const float *plane = src + (tile.n * channels + c) * h * w;
    if constexpr (kGradOutput) {
      float e[2][2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int r = tile.row + i;
          const int q = tile.col + j;
          e[i][j] = (r < h && q < w) ? __ldg(plane + r * w + q) : 0.0f;
        }
      }
      float a[4][2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        a[0][j] = e[0][j];
        a[1][j] = e[0][j] + e[1][j];
        a[2][j] = e[0][j] - e[1][j];
        a[3][j] = -e[1][j];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        t[i][0] = a[i][0];
        t[i][1] = a[i][0] + a[i][1];
        t[i][2] = a[i][0] - a[i][1];
        t[i][3] = -a[i][1];
      }
    } else {
      float d[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = tile.row - 1 + i;
          const int q = tile.col - 1 + j;
          d[i][j] = (r >= 0 && r < h && q >= 0 && q < w)
                        ? __ldg(plane + r * w + q)
                        : 0.0f;
        }
      }
      float b[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        b[0][j] = d[0][j] - d[2][j];
        b[1][j] = d[1][j] + d[2][j];
        b[2][j] = d[2][j] - d[1][j];
        b[3][j] = d[1][j] - d[3][j];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        t[i][0] = b[i][0] - b[i][2];
        t[i][1] = b[i][1] + b[i][2];
        t[i][2] = b[i][2] - b[i][1];
        t[i][3] = b[i][1] - b[i][3];
      }
    }
  }

  const IndexT xi_stride = num_slices * channels * slice_tiles;
  float *dst = out + (s * channels + c) * slice_tiles + (p - s * slice_tiles);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dst[(i * 4 + j) * xi_stride] = t[i][j];
    }
  }
}

// Y = A^T M A (+ bias[c]) per (channel, tile) from
// m[(xi * channels + c) * num_tiles + p]; pixels beyond an odd h/w are dropped.
template <typename IndexT>
__global__ void __launch_bounds__(kBlockSize)
    OutputTransformKernel(const float *__restrict__ m,
                          const float *__restrict__ bias, float *__restrict__ y,
                          IndexT channels, int h, int w, int tiles_h,
                          int tiles_w, IndexT num_tiles) {
  const IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= channels * num_tiles) {
    return;
  }
  const IndexT c = idx / num_tiles;
  const IndexT p = idx - c * num_tiles;
  const IndexT xi_stride = channels * num_tiles;
  float v[4][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i / 4][i % 4] = __ldg(m + i * xi_stride + idx);
  }
  float a[2][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a[0][j] = v[0][j] + v[1][j] + v[2][j];
    a[1][j] = v[1][j] - v[2][j] - v[3][j];
  }
  const float b = (bias != nullptr) ? __ldg(bias + c) : 0.0f;
  const auto tile = DecodeTile(p, tiles_h, tiles_w);
  float *plane = y + (tile.n * channels + c) * h * w;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = tile.row + i;
    if (r < h) {
      plane[r * w + tile.col] = a[i][0] + a[i][1] + a[i][2] + b;
      if (tile.col + 1 < w) {
        plane[r * w + tile.col + 1] = a[i][1] - a[i][2] - a[i][3] + b;
      }
    }
  }
}

// dw[k][c] = G^T (sum_s mw[s]) G for mw of shape [16 * num_slices, kc]
// (kc = c_out * c_in); slices are summed in FP64 in a fixed order.
__global__ void __launch_bounds__(kBlockSize)
    WeightGradOutputTransformKernel(const float *__restrict__ mw,
                                    float *__restrict__ dw, int64_t num_slices,
                                    int64_t kc) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= kc) {
    return;
  }
  double v[4][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    double acc = 0.0;
    for (int64_t s = 0; s < num_slices; ++s) {
      acc += static_cast<double>(__ldg(mw + (i * num_slices + s) * kc + idx));
    }
    v[i / 4][i % 4] = acc;
  }
  double a[3][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a[0][j] = v[0][j] + 0.5 * (v[1][j] + v[2][j]);
    a[1][j] = 0.5 * (v[1][j] - v[2][j]);
    a[2][j] = 0.5 * (v[1][j] + v[2][j]) + v[3][j];
  }
  float *dst = dw + idx * 9;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    dst[i * 3 + 0] = static_cast<float>(a[i][0] + 0.5 * (a[i][1] + a[i][2]));
    dst[i * 3 + 1] = static_cast<float>(0.5 * (a[i][1] - a[i][2]));
    dst[i * 3 + 2] = static_cast<float>(0.5 * (a[i][1] + a[i][2]) + a[i][3]);
  }
}

dim3 Grid1D(int64_t total) {
  return dim3(static_cast<unsigned int>(CEIL_DIV(total, kBlockSize)));
}

void LaunchFilterTransform(const float *weight, float *u, int64_t rows,
                           int64_t cols, bool flip, cudaStream_t stream) {
  const dim3 grid = Grid1D(rows * cols);
  if (flip) {
    FilterTransformKernel<true>
        <<<grid, kBlockSize, 0, stream>>>(weight, u, rows, cols);
  } else {
    FilterTransformKernel<false>
        <<<grid, kBlockSize, 0, stream>>>(weight, u, rows, cols);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <bool kGradOutput>
void LaunchTileTransform(const float *src, float *out, int64_t channels,
                         const TileGrid &grid, int64_t cur_n,
                         int64_t slice_tiles, int64_t num_slices,
                         cudaStream_t stream) {
  const int64_t total = channels * num_slices * slice_tiles;
  const int64_t src_elems =
      cur_n * channels * static_cast<int64_t>(grid.h) * grid.w;
  DispatchIndexType(
      std::max(total * kTileElems, src_elems), [&]<typename IndexT>() {
        TileTransformKernel<IndexT, kGradOutput>
            <<<Grid1D(total), kBlockSize, 0, stream>>>(
                src, out, static_cast<IndexT>(channels), grid.h, grid.w,
                grid.tiles_h, grid.tiles_w,
                static_cast<IndexT>(cur_n * grid.tiles_per_sample),
                static_cast<IndexT>(slice_tiles),
                static_cast<IndexT>(num_slices));
      });
  CUDA_CHECK(cudaGetLastError());
}

void LaunchOutputTransform(const float *m, const float *bias, float *y,
                           int64_t channels, const TileGrid &grid,
                           int64_t cur_n, cudaStream_t stream) {
  const int64_t num_tiles = cur_n * grid.tiles_per_sample;
  const int64_t total = channels * num_tiles;
  const int64_t dst_elems =
      cur_n * channels * static_cast<int64_t>(grid.h) * grid.w;
  DispatchIndexType(
      std::max(total * kTileElems, dst_elems), [&]<typename IndexT>() {
        OutputTransformKernel<IndexT><<<Grid1D(total), kBlockSize, 0, stream>>>(
            m, bias, y, static_cast<IndexT>(channels), grid.h, grid.w,
            grid.tiles_h, grid.tiles_w, static_cast<IndexT>(num_tiles));
      });
  CUDA_CHECK(cudaGetLastError());
}

// One device allocation split into kN 256-byte aligned FP32 regions.
template <size_t kN>
struct Workspace {
  Tensor buffer;
  std::array<float *, kN> regions;
};

template <size_t kN>
Workspace<kN> AllocateWorkspace(const Device &device,
                                const std::array<int64_t, kN> &elems) {
  std::array<int64_t, kN> offsets{};
  int64_t total_bytes = 0;
  for (size_t i = 0; i < kN; ++i) {
    offsets[i] = total_bytes;
    const int64_t bytes = elems[i] * static_cast<int64_t>(sizeof(float));
    total_bytes += CEIL_DIV(bytes, kWorkspaceAlign) * kWorkspaceAlign;
  }
  Workspace<kN> ws{
      .buffer =
          Tensor(std::vector<int64_t>{total_bytes}, DataType::kUINT8, device),
      .regions = {},
  };
  auto *base = static_cast<uint8_t *>(ws.buffer.DataPtr());
  for (size_t i = 0; i < kN; ++i) {
    ws.regions[i] = reinterpret_cast<float *>(base + offsets[i]);
  }
  return ws;
}

// y[n, c_out, h, w] = conv3x3(x[n, c_in, h, w]) with the filter taken from
// weight (rot180 with channels swapped when `flip`), chunked over the batch.
void RunWinogradConv(const Device &device, int64_t n, int64_t c_in,
                     int64_t c_out, int64_t h, int64_t w, const float *x,
                     const float *weight, bool flip, const float *bias,
                     float *y) {
  const cudaStream_t stream = GetCudaStream(device);
  const TileGrid grid = MakeTileGrid(h, w);
  const int64_t n_chunk = ComputeChunkBatchSize(
      n, grid.tiles_per_sample,
      kTileElems * (c_in + c_out) * grid.tiles_per_sample, sizeof(float));
  const int64_t max_tiles = n_chunk * grid.tiles_per_sample;
  const auto ws = AllocateWorkspace<3>(
      device, {kTileElems * c_out * c_in, kTileElems * c_in * max_tiles,
               kTileElems * c_out * max_tiles});
  const auto [u, v, m] = ws.regions;

  LaunchFilterTransform(weight, u, c_out, c_in, flip, stream);
  for (int64_t n_start = 0; n_start < n; n_start += n_chunk) {
    const int64_t cur_n = std::min(n_chunk, n - n_start);
    const int64_t num_tiles = cur_n * grid.tiles_per_sample;
    LaunchTileTransform</*kGradOutput=*/false>(
        x + n_start * c_in * h * w, v, c_in, grid, cur_n,
        /*slice_tiles=*/num_tiles, /*num_slices=*/1, stream);
    RowMajorGemm(device, /*trans_a=*/false, /*trans_b=*/false, c_out, num_tiles,
                 c_in, u, v, m, 1.0f, 0.0f, DataType::kFLOAT32,
                 /*batch_count=*/kTileElems,
                 /*stride_a=*/c_out * c_in, /*stride_b=*/c_in * num_tiles,
                 /*stride_c=*/c_out * num_tiles);
    LaunchOutputTransform(m, bias, y + n_start * c_out * h * w, c_out, grid,
                          cur_n, stream);
  }
}

}  // namespace

void Winograd3x3Forward(const Device &device, const Winograd3x3Shape &shape,
                        const float *x, const float *weight, const float *bias,
                        float *y) {
  RunWinogradConv(device, shape.n, shape.c_in, shape.c_out, shape.h, shape.w, x,
                  weight, /*flip=*/false, bias, y);
}

void Winograd3x3BackwardInput(const Device &device,
                              const Winograd3x3Shape &shape, const float *dy,
                              const float *weight, float *dx) {
  RunWinogradConv(device, shape.n, shape.c_out, shape.c_in, shape.h, shape.w,
                  dy, weight, /*flip=*/true, /*bias=*/nullptr, dx);
}

void Winograd3x3BackwardWeight(const Device &device,
                               const Winograd3x3Shape &shape, const float *dy,
                               const float *x, float *dw) {
  const cudaStream_t stream = GetCudaStream(device);
  const TileGrid grid = MakeTileGrid(shape.h, shape.w);
  const int64_t c_in = shape.c_in;
  const int64_t c_out = shape.c_out;
  const int64_t n_chunk = ComputeChunkBatchSize(
      shape.n, grid.tiles_per_sample,
      kTileElems * (c_in + c_out) * grid.tiles_per_sample, sizeof(float));
  const int64_t max_tiles = n_chunk * grid.tiles_per_sample;
  // The slice count is fixed by the first (largest) chunk so every chunk
  // accumulates into the same partial-sum layout.
  const int64_t slice_bytes =
      kTileElems * c_out * c_in * static_cast<int64_t>(sizeof(float));
  const int64_t num_slices =
      std::clamp<int64_t>(std::min(CEIL_DIV(max_tiles, kTilesPerSlice),
                                   kMaxSliceBytes / slice_bytes),
                          1, kMaxSlices);
  const int64_t max_slice_tiles = CEIL_DIV(max_tiles, num_slices);
  const auto ws = AllocateWorkspace<3>(
      device, {kTileElems * c_in * num_slices * max_slice_tiles,
               kTileElems * c_out * num_slices * max_slice_tiles,
               kTileElems * num_slices * c_out * c_in});
  const auto [v, d, mw] = ws.regions;

  const int64_t hw = shape.h * shape.w;
  for (int64_t n_start = 0; n_start < shape.n; n_start += n_chunk) {
    const int64_t cur_n = std::min(n_chunk, shape.n - n_start);
    const int64_t slice_tiles =
        CEIL_DIV(cur_n * grid.tiles_per_sample, num_slices);
    LaunchTileTransform</*kGradOutput=*/false>(x + n_start * c_in * hw, v, c_in,
                                               grid, cur_n, slice_tiles,
                                               num_slices, stream);
    LaunchTileTransform</*kGradOutput=*/true>(dy + n_start * c_out * hw, d,
                                              c_out, grid, cur_n, slice_tiles,
                                              num_slices, stream);
    RowMajorGemm(device, /*trans_a=*/false, /*trans_b=*/true, c_out, c_in,
                 slice_tiles, d, v, mw, 1.0f,
                 /*beta=*/(n_start == 0) ? 0.0f : 1.0f, DataType::kFLOAT32,
                 /*batch_count=*/kTileElems * num_slices,
                 /*stride_a=*/c_out * slice_tiles,
                 /*stride_b=*/c_in * slice_tiles,
                 /*stride_c=*/c_out * c_in);
  }

  const int64_t kc = c_out * c_in;
  WeightGradOutputTransformKernel<<<Grid1D(kc), kBlockSize, 0, stream>>>(
      mw, dw, num_slices, kc);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace infini_train::kernels::cuda
