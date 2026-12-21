#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kDefaultThreads = 256;
constexpr int64_t kMaxGridBlocks = 65535;
constexpr int kDepthwiseBlockSize = 128;
constexpr int kBnBlock = 256;
constexpr int kMaxSharedTileDim = 32;  // 32x32 + 1px halo = 34x34 tile

int GridBlocks(int64_t total, int threads = kDefaultThreads) {
  if (total <= 0) {
    return 1;
  }
  const int64_t blocks = (total + threads - 1) / threads;
  return static_cast<int>(std::min<int64_t>(blocks, kMaxGridBlocks));
}

int PlaneThreads(int64_t plane) {
  if (plane >= 256) {
    return 256;
  }
  if (plane >= 64) {
    return 64;
  }
  return 32;
}

dim3 Grid2D(int64_t x, int64_t y) {
  return dim3(static_cast<unsigned int>(std::min<int64_t>(x, kMaxGridBlocks)),
              static_cast<unsigned int>(std::min<int64_t>(y, kMaxGridBlocks)));
}

// cuda_stream() returns cudaStream_t by value, so this must return by value
// too: binding the reference across a return would leave it dangling.
cudaStream_t StreamFor(const std::shared_ptr<Tensor> &t) {
  const auto device = t->GetDevice();
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}

int64_t OutDim(int64_t in, int64_t k, int64_t s, int64_t p, int64_t d) {
  return (in + 2 * p - d * (k - 1) - 1) / s + 1;
}

bool IsReducedFloat(DataType dtype) {
  return dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16;
}

struct ConvGeometry {
  int64_t n = 0, c = 0, h = 0, w = 0;
  int64_t oc = 0, oh = 0, ow = 0;
  int64_t kh = 0, kw = 0;
  int64_t sh = 1, sw = 1;
  int64_t ph = 0, pw = 0;
  int64_t dh = 1, dw = 1;
  int64_t groups = 1, c_per_group = 0, oc_per_group = 0;
};

ConvGeometry MakeGeometry(const std::vector<int64_t> &input_dims,
                          const std::vector<int64_t> &weight_dims, int64_t sh,
                          int64_t sw, int64_t ph, int64_t pw, int64_t dh,
                          int64_t dw, int64_t groups) {
  CHECK_EQ(input_dims.size(), 4) << "Conv2d expects NCHW input";
  CHECK_EQ(weight_dims.size(), 4) << "Conv2d expects OIHW weight";
  CHECK_EQ(dh, 1) << "Conv2d dilation must be 1";
  CHECK_EQ(dw, 1) << "Conv2d dilation must be 1";

  ConvGeometry g;
  g.n = input_dims[0];
  g.c = input_dims[1];
  g.h = input_dims[2];
  g.w = input_dims[3];
  g.oc = weight_dims[0];
  g.kh = weight_dims[2];
  g.kw = weight_dims[3];
  g.sh = sh;
  g.sw = sw;
  g.ph = ph;
  g.pw = pw;
  g.dh = dh;
  g.dw = dw;
  g.groups = groups;
  CHECK_GT(g.groups, 0);
  CHECK_EQ(g.c % g.groups, 0);
  CHECK_EQ(g.oc % g.groups, 0);
  CHECK_EQ(weight_dims[1], g.c / g.groups);
  g.c_per_group = g.c / g.groups;
  g.oc_per_group = g.oc / g.groups;
  g.oh = OutDim(g.h, g.kh, g.sh, g.ph, g.dh);
  g.ow = OutDim(g.w, g.kw, g.sw, g.pw, g.dw);
  CHECK_GT(g.oh, 0);
  CHECK_GT(g.ow, 0);
  return g;
}

bool UseDepthwise3x3(const ConvGeometry &g) {
  return g.groups > 1 && g.c_per_group == 1 && g.oc_per_group == 1 &&
         g.kh == 3 && g.kw == 3 && g.n > 0;
}

bool IsUnit1x1(const ConvGeometry &g) {
  return g.kh == 1 && g.kw == 1 && g.sh == 1 && g.sw == 1 && g.ph == 0 &&
         g.pw == 0;
}

bool Is3x3S1P1(const ConvGeometry &g) {
  return g.kh == 3 && g.kw == 3 && g.sh == 1 && g.sw == 1 && g.ph == 1 &&
         g.pw == 1;
}

// ------------------------------------------------ Depthwise 3x3
// (FP32/BF16/FP16)

template <typename T>
__global__ void Depthwise3x3Forward(const T *__restrict__ input,
                                    const T *__restrict__ weight,
                                    const T *__restrict__ bias,
                                    T *__restrict__ output, ConvGeometry g) {
  const int plane = static_cast<int>(g.oh * g.ow);
  const int in_plane = static_cast<int>(g.h * g.w);
  const int ow = static_cast<int>(g.ow);
  const int h_dim = static_cast<int>(g.h);
  const int w_dim = static_cast<int>(g.w);
  const int sh = static_cast<int>(g.sh);
  const int sw = static_cast<int>(g.sw);
  const int ph = static_cast<int>(g.ph);
  const int pw = static_cast<int>(g.pw);
  const int64_t total = g.n * g.c * plane;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t nc = idx / plane;
    const int p = static_cast<int>(idx - nc * plane);
    const int64_t c = nc % g.c;
    const int oi = p / ow;
    const int oj = p - oi * ow;
    const int h0 = oi * sh - ph;
    const int w0 = oj * sw - pw;
    const T *image = input + nc * in_plane;
    const T *filter = weight + c * 9;
    float sum = 0.0f;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      const int h = h0 + kh;
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        const int w = w0 + kw;
        if (h >= 0 && h < h_dim && w >= 0 && w < w_dim) {
          sum = fmaf(common::cuda::Cast<float>(image[h * w_dim + w]),
                     common::cuda::Cast<float>(filter[kh * 3 + kw]), sum);
        }
      }
    }
    if (bias) {
      sum += common::cuda::Cast<float>(bias[c]);
    }
    output[idx] = common::cuda::Cast<T>(sum);
  }
}

// Each input element gathers its contributing outputs, so no atomic adds are
// needed where receptive fields overlap.
template <typename T>
__global__ void Depthwise3x3BackwardInput(const T *__restrict__ grad_output,
                                          const T *__restrict__ weight,
                                          T *__restrict__ grad_input,
                                          ConvGeometry g) {
  const int plane = static_cast<int>(g.h * g.w);
  const int out_plane = static_cast<int>(g.oh * g.ow);
  const int w_dim = static_cast<int>(g.w);
  const int oh_dim = static_cast<int>(g.oh);
  const int ow_dim = static_cast<int>(g.ow);
  const int sh = static_cast<int>(g.sh);
  const int sw = static_cast<int>(g.sw);
  const int ph = static_cast<int>(g.ph);
  const int pw = static_cast<int>(g.pw);
  const int64_t total = g.n * g.c * plane;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t nc = idx / plane;
    const int p = static_cast<int>(idx - nc * plane);
    const int64_t c = nc % g.c;
    const int hi = p / w_dim;
    const int wi = p - hi * w_dim;
    const int h = hi + ph;
    const int w = wi + pw;
    const T *grad = grad_output + nc * out_plane;
    const T *filter = weight + c * 9;
    float sum = 0.0f;
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      const int h_num = h - kh;
      if (h_num < 0 || h_num % sh != 0) {
        continue;
      }
      const int oh = h_num / sh;
      if (oh >= oh_dim) {
        continue;
      }
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        const int w_num = w - kw;
        if (w_num < 0 || w_num % sw != 0) {
          continue;
        }
        const int ow = w_num / sw;
        if (ow < ow_dim) {
          sum = fmaf(common::cuda::Cast<float>(grad[oh * ow_dim + ow]),
                     common::cuda::Cast<float>(filter[kh * 3 + kw]), sum);
        }
      }
    }
    grad_input[idx] = common::cuda::Cast<T>(sum);
  }
}

// A block owns one filter coefficient: per-thread FP32 accumulation avoids
// consumer-GPU FP64 throughput penalties while BlockReduce<double> keeps the
// cross-thread sum exact.
template <typename TIn, typename TOut>
__global__ void Depthwise3x3BackwardWeight(const TIn *__restrict__ input,
                                           const TIn *__restrict__ grad_output,
                                           TOut *__restrict__ grad_weight,
                                           ConvGeometry g) {
  using BlockReduce = cub::BlockReduce<double, kDepthwiseBlockSize>;
  __shared__ BlockReduce::TempStorage scratch;
  const int c = blockIdx.x / 9;
  const int kh = (blockIdx.x % 9) / 3;
  const int kw = blockIdx.x % 3;
  const int plane = static_cast<int>(g.oh * g.ow);
  const int in_plane = static_cast<int>(g.h * g.w);
  const int h_dim = static_cast<int>(g.h);
  const int w_dim = static_cast<int>(g.w);
  const int ow_dim = static_cast<int>(g.ow);
  const int sh = static_cast<int>(g.sh);
  const int sw = static_cast<int>(g.sw);
  const int ph = static_cast<int>(g.ph);
  const int pw = static_cast<int>(g.pw);
  const int total = static_cast<int>(g.n * plane);
  float sum = 0.0f;
  for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
    const int n = idx / plane;
    const int p = idx - n * plane;
    const int oi = p / ow_dim;
    const int oj = p - oi * ow_dim;
    const int h = oi * sh - ph + kh;
    const int w = oj * sw - pw + kw;
    if (h >= 0 && h < h_dim && w >= 0 && w < w_dim) {
      const int64_t nc = static_cast<int64_t>(n) * g.c + c;
      sum =
          fmaf(common::cuda::Cast<float>(input[nc * in_plane + h * w_dim + w]),
               common::cuda::Cast<float>(grad_output[nc * plane + p]), sum);
    }
  }
  const double total_sum = BlockReduce(scratch).Sum(static_cast<double>(sum));
  if (threadIdx.x == 0) {
    grad_weight[blockIdx.x] =
        common::cuda::Cast<TOut>(static_cast<float>(total_sum));
  }
}

// ----------------------------------------- Fast 2D Pack / Unpack / Im2Col /
// Col2Im

// Fast 1D fallback for tiny spatial planes (e.g. MobileNetV2 1x1 / 2x2 maps)
// where launching C * N blocks would waste 31/32 warp lanes per block.
template <typename T>
__global__ void PackNCHWToCNHW1DKernel(const T *__restrict__ src,
                                       T *__restrict__ dst, int N, int C,
                                       int plane) {
  const int n_plane = N * plane;
  const int total = C * n_plane;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += gridDim.x * blockDim.x) {
    const int c = idx / n_plane;
    const int rem = idx - c * n_plane;
    const int n = rem / plane;
    const int p = rem - n * plane;
    dst[idx] = src[(n * C + c) * plane + p];
  }
}

template <typename T>
__global__ void UnpackCNHWToNCHW1DKernel(const T *__restrict__ src,
                                         const T *__restrict__ bias,
                                         T *__restrict__ dst, int N, int C,
                                         int plane) {
  const int total = N * C * plane;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += gridDim.x * blockDim.x) {
    const int nc = idx / plane;
    const int p = idx - nc * plane;
    const int n = nc / C;
    const int c = nc - n * C;
    T v = src[(c * N + n) * plane + p];
    if (bias) {
      v = common::cuda::Add(v, bias[c]);
    }
    dst[idx] = v;
  }
}

// Reorders NCHW [N, C, plane] -> CNHW [C, N * plane] with zero index division
// and 128-bit vectorized transfers when the spatial plane is aligned.
template <typename T>
__global__ void PackNCHWToCNHW2DKernel(const T *__restrict__ src,
                                       T *__restrict__ dst, int64_t N,
                                       int64_t C, int64_t plane) {
  for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
    for (int64_t c = blockIdx.x; c < C; c += gridDim.x) {
      const T *src_plane = src + (n * C + c) * plane;
      T *dst_plane = dst + (c * N + n) * plane;
      if constexpr (std::is_same_v<T, float>) {
        if ((plane & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(src_plane) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(dst_plane) & 15) == 0) {
          const int vec_len = static_cast<int>(plane >> 2);
          const auto *src4 = reinterpret_cast<const float4 *>(src_plane);
          auto *dst4 = reinterpret_cast<float4 *>(dst_plane);
          for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
            dst4[i] = src4[i];
          }
          continue;
        }
      } else if constexpr (std::is_same_v<T, half> ||
                           std::is_same_v<T, nv_bfloat16>) {
        if ((plane & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(src_plane) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(dst_plane) & 15) == 0) {
          const int vec_len = static_cast<int>(plane >> 3);
          const auto *src8 = reinterpret_cast<const uint4 *>(src_plane);
          auto *dst8 = reinterpret_cast<uint4 *>(dst_plane);
          for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
            dst8[i] = src8[i];
          }
          continue;
        }
      }
      for (int64_t p = threadIdx.x; p < plane; p += blockDim.x) {
        dst_plane[p] = src_plane[p];
      }
    }
  }
}

// Reorders CNHW [C, N * plane] -> NCHW [N, C, plane], optionally fusing bias.
template <typename T>
__global__ void UnpackCNHWToNCHW2DKernel(const T *__restrict__ src,
                                         const T *__restrict__ bias,
                                         T *__restrict__ dst, int64_t N,
                                         int64_t C, int64_t plane) {
  for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
    for (int64_t c = blockIdx.x; c < C; c += gridDim.x) {
      const T *src_plane = src + (c * N + n) * plane;
      T *dst_plane = dst + (n * C + c) * plane;
      const T b = bias ? bias[c] : common::cuda::Cast<T>(0.0f);
      if constexpr (std::is_same_v<T, float>) {
        if ((plane & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(src_plane) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(dst_plane) & 15) == 0) {
          const int vec_len = static_cast<int>(plane >> 2);
          const auto *src4 = reinterpret_cast<const float4 *>(src_plane);
          auto *dst4 = reinterpret_cast<float4 *>(dst_plane);
          const float bf = bias ? common::cuda::Cast<float>(b) : 0.0f;
          for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
            float4 v = src4[i];
            if (bias) {
              v.x += bf;
              v.y += bf;
              v.z += bf;
              v.w += bf;
            }
            dst4[i] = v;
          }
          continue;
        }
      } else if constexpr (std::is_same_v<T, half> ||
                           std::is_same_v<T, nv_bfloat16>) {
        if (!bias && (plane & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(src_plane) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(dst_plane) & 15) == 0) {
          const int vec_len = static_cast<int>(plane >> 3);
          const auto *src8 = reinterpret_cast<const uint4 *>(src_plane);
          auto *dst8 = reinterpret_cast<uint4 *>(dst_plane);
          for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
            dst8[i] = src8[i];
          }
          continue;
        }
      }
      for (int64_t p = threadIdx.x; p < plane; p += blockDim.x) {
        T v = src_plane[p];
        if (bias) {
          v = common::cuda::Add(v, b);
        }
        dst_plane[p] = v;
      }
    }
  }
}

// Specialized shared-memory Im2Col for 3x3 stride=1 pad=1 with H, W <= 32:
// loads each input channel plane once into a zero-padded shared tile and writes
// all 9 unrolled col rows with coalesced stores and zero 64-bit divisions.
template <typename T>
__global__ void Im2ColPacked3x3S1P1SharedKernel(const T *__restrict__ input,
                                                T *__restrict__ col, int64_t N,
                                                int64_t C, int H, int W,
                                                int64_t M) {
  __shared__ T tile[(kMaxSharedTileDim + 2) * (kMaxSharedTileDim + 2)];
  const int plane = H * W;
  const int pw = W + 2;
  const int tile_elems = (H + 2) * pw;
  const T zero = common::cuda::Cast<T>(0.0f);

  for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
    const int64_t n_plane = n * plane;
    for (int64_t c = blockIdx.x; c < C; c += gridDim.x) {
      const T *in_plane = input + (n * C + c) * plane;
      for (int idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
        const int th = idx / pw;
        const int tw = idx - th * pw;
        if (th == 0 || th == H + 1 || tw == 0 || tw == W + 1) {
          tile[idx] = zero;
        } else {
          tile[idx] = in_plane[(th - 1) * W + (tw - 1)];
        }
      }
      __syncthreads();

      const int64_t base_k = c * 9;
      for (int p = threadIdx.x; p < plane; p += blockDim.x) {
        const int h = p / W;
        const int w = p - h * W;
        const int64_t col_off = n_plane + p;
        const int t0 = h * pw + w;
        const int t1 = t0 + pw;
        const int t2 = t1 + pw;
        col[(base_k + 0) * M + col_off] = tile[t0 + 0];
        col[(base_k + 1) * M + col_off] = tile[t0 + 1];
        col[(base_k + 2) * M + col_off] = tile[t0 + 2];
        col[(base_k + 3) * M + col_off] = tile[t1 + 0];
        col[(base_k + 4) * M + col_off] = tile[t1 + 1];
        col[(base_k + 5) * M + col_off] = tile[t1 + 2];
        col[(base_k + 6) * M + col_off] = tile[t2 + 0];
        col[(base_k + 7) * M + col_off] = tile[t2 + 1];
        col[(base_k + 8) * M + col_off] = tile[t2 + 2];
      }
      __syncthreads();
    }
  }
}

// General 2D packed Im2Col for groups == 1: writes col[K, N * plane] with
// 32-bit spatial coordinates and coalesced writes along output pixels.
template <typename T>
__global__ void Im2ColPacked2DKernel(const T *__restrict__ input,
                                     T *__restrict__ col, int64_t N, int64_t C,
                                     int H, int W, int KH, int KW, int OH,
                                     int OW, int SH, int SW, int PH, int PW,
                                     int64_t M) {
  const int in_plane = H * W;
  const int out_plane = OH * OW;
  const int kh_kw = KH * KW;
  const T zero = common::cuda::Cast<T>(0.0f);

  for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
    const int64_t n_plane = n * out_plane;
    for (int64_t c = blockIdx.x; c < C; c += gridDim.x) {
      const T *in_plane_ptr = input + (n * C + c) * in_plane;
      const int64_t k_base = c * kh_kw;
      for (int p = threadIdx.x; p < out_plane; p += blockDim.x) {
        const int oi = p / OW;
        const int oj = p - oi * OW;
        const int h0 = oi * SH - PH;
        const int w0 = oj * SW - PW;
        const int64_t col_off = n_plane + p;
        for (int ki = 0; ki < KH; ++ki) {
          const int ii = h0 + ki;
          const bool h_valid = (ii >= 0 && ii < H);
          const T *in_row = in_plane_ptr + ii * W;
          const int64_t k_row = k_base + ki * KW;
          for (int kj = 0; kj < KW; ++kj) {
            const int jj = w0 + kj;
            col[(k_row + kj) * M + col_off] =
                (h_valid && jj >= 0 && jj < W) ? in_row[jj] : zero;
          }
        }
      }
    }
  }
}

// Specialized deterministic gather Col2Im for 3x3 stride=1 pad=1:
// zero modulo, zero 64-bit divisions, unrolled 9-way gather, no atomicAdd.
template <typename T>
__global__ void Col2ImGather3x3S1P1Kernel(const T *__restrict__ col,
                                          T *__restrict__ grad_in, int64_t N,
                                          int64_t C, int H, int W, int64_t M) {
  const int plane = H * W;
  for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
    const int64_t n_plane = n * plane;
    for (int64_t c = blockIdx.x; c < C; c += gridDim.x) {
      T *out_plane = grad_in + (n * C + c) * plane;
      const int64_t k_base = c * 9;
      for (int p = threadIdx.x; p < plane; p += blockDim.x) {
        const int h = p / W;
        const int w = p - h * W;
        float sum = 0.0f;
#pragma unroll
        for (int ki = 0; ki < 3; ++ki) {
          const int oi = h + 1 - ki;
          if (oi < 0 || oi >= H) {
            continue;
          }
          const int64_t row_off = n_plane + oi * W;
#pragma unroll
          for (int kj = 0; kj < 3; ++kj) {
            const int oj = w + 1 - kj;
            if (oj >= 0 && oj < W) {
              sum += common::cuda::Cast<float>(
                  col[(k_base + ki * 3 + kj) * M + row_off + oj]);
            }
          }
        }
        out_plane[p] = common::cuda::Cast<T>(sum);
      }
    }
  }
}

// General deterministic gather Col2Im for groups == 1 (arbitrary stride/pad).
template <typename T>
__global__ void Col2ImGatherPacked2DKernel(const T *__restrict__ col,
                                           T *__restrict__ grad_in, int64_t N,
                                           int64_t C, int H, int W, int KH,
                                           int KW, int OH, int OW, int SH,
                                           int SW, int PH, int PW, int64_t M) {
  const int in_plane = H * W;
  const int out_plane = OH * OW;
  const int kh_kw = KH * KW;

  for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
    const int64_t n_plane = n * out_plane;
    for (int64_t c = blockIdx.x; c < C; c += gridDim.x) {
      T *out_plane_ptr = grad_in + (n * C + c) * in_plane;
      const int64_t k_base = c * kh_kw;
      for (int p = threadIdx.x; p < in_plane; p += blockDim.x) {
        const int h = p / W;
        const int w = p - h * W;
        const int h_pad = h + PH;
        const int w_pad = w + PW;
        float sum = 0.0f;
        for (int ki = 0; ki < KH; ++ki) {
          const int h_num = h_pad - ki;
          if (h_num < 0 || (h_num % SH) != 0) {
            continue;
          }
          const int oi = h_num / SH;
          if (oi >= OH) {
            continue;
          }
          const int64_t row_off = n_plane + oi * OW;
          const int64_t k_row = k_base + ki * KW;
          for (int kj = 0; kj < KW; ++kj) {
            const int w_num = w_pad - kj;
            if (w_num < 0 || (w_num % SW) != 0) {
              continue;
            }
            const int oj = w_num / SW;
            if (oj >= OW) {
              continue;
            }
            sum +=
                common::cuda::Cast<float>(col[(k_row + kj) * M + row_off + oj]);
          }
        }
        out_plane_ptr[p] = common::cuda::Cast<T>(sum);
      }
    }
  }
}

// col[(batch) * K * plane + k * plane + p] with batch = n * groups + g.
template <typename T>
__global__ void Im2ColKernel(const T *__restrict__ input, T *__restrict__ col,
                             int64_t N, int64_t C, int64_t H, int64_t W,
                             int64_t KH, int64_t KW, int64_t OH, int64_t OW,
                             int64_t SH, int64_t SW, int64_t PH, int64_t PW,
                             int64_t groups, int64_t c_per_group, int64_t K,
                             int64_t plane) {
  const int64_t total = N * groups * K * plane;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t p = idx % plane;
    const int64_t k = (idx / plane) % K;
    const int64_t batch = idx / (plane * K);
    const int64_t n = batch / groups;
    const int64_t g = batch % groups;

    const int64_t c_local = k / (KH * KW);
    const int64_t rem = k % (KH * KW);
    const int64_t ki = rem / KW;
    const int64_t kj = rem % KW;
    const int64_t c = g * c_per_group + c_local;

    const int64_t oi = p / OW;
    const int64_t oj = p % OW;
    const int64_t ii = oi * SH - PH + ki;
    const int64_t jj = oj * SW - PW + kj;

    T v = common::cuda::Cast<T>(0.0f);
    if (ii >= 0 && ii < H && jj >= 0 && jj < W) {
      v = input[((n * C + c) * H + ii) * W + jj];
    }
    col[idx] = v;
  }
}

// Deterministic gather-based Col2Im for general grouped convolutions.
template <typename T>
__global__ void Col2ImGatherGroupedKernel(
    const T *__restrict__ col, T *__restrict__ grad_in, int64_t N, int64_t C,
    int64_t H, int64_t W, int64_t KH, int64_t KW, int64_t OH, int64_t OW,
    int64_t SH, int64_t SW, int64_t PH, int64_t PW, int64_t groups,
    int64_t c_per_group, int64_t K, int64_t plane) {
  const int64_t total = N * C * H * W;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t w = idx % W;
    const int64_t h = (idx / W) % H;
    const int64_t c = (idx / (W * H)) % C;
    const int64_t n = idx / (W * H * C);

    const int64_t g = c / c_per_group;
    const int64_t c_local = c % c_per_group;
    const int64_t batch = n * groups + g;
    const int64_t h_pad = h + PH;
    const int64_t w_pad = w + PW;

    float sum = 0.0f;
    for (int64_t ki = 0; ki < KH; ++ki) {
      const int64_t h_num = h_pad - ki;
      if (h_num < 0 || (h_num % SH) != 0) {
        continue;
      }
      const int64_t oi = h_num / SH;
      if (oi >= OH) {
        continue;
      }
      for (int64_t kj = 0; kj < KW; ++kj) {
        const int64_t w_num = w_pad - kj;
        if (w_num < 0 || (w_num % SW) != 0) {
          continue;
        }
        const int64_t oj = w_num / SW;
        if (oj >= OW) {
          continue;
        }
        const int64_t k = (c_local * KH + ki) * KW + kj;
        const int64_t p = oi * OW + oj;
        sum += common::cuda::Cast<float>(col[(batch * K + k) * plane + p]);
      }
    }
    grad_in[idx] = common::cuda::Cast<T>(sum);
  }
}

template <typename T>
__global__ void BiasAddKernel(T *__restrict__ output,
                              const T *__restrict__ bias, int64_t N, int64_t C,
                              int64_t plane) {
  const int64_t total = N * C * plane;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t c = (idx / plane) % C;
    output[idx] = common::cuda::Add(output[idx], bias[c]);
  }
}

template <typename TIn, typename TOut>
__global__ void BiasGradKernel(const TIn *__restrict__ grad_output,
                               TOut *__restrict__ grad_bias, int64_t N,
                               int64_t C, int64_t plane) {
  using BlockReduce = cub::BlockReduce<double, kBnBlock>;
  __shared__ BlockReduce::TempStorage scratch;
  const int64_t c = blockIdx.x;
  float acc = 0.0f;
  for (int64_t n = 0; n < N; ++n) {
    const TIn *row = grad_output + (n * C + c) * plane;
    for (int64_t p = threadIdx.x; p < plane; p += blockDim.x) {
      acc += common::cuda::Cast<float>(row[p]);
    }
  }
  const double total = BlockReduce(scratch).Sum(static_cast<double>(acc));
  if (threadIdx.x == 0) {
    grad_bias[c] = common::cuda::Cast<TOut>(static_cast<float>(total));
  }
}

// -------------------------------------------------- Multi-block BatchNorm2d

int ChooseBnSplits(int64_t N, int64_t C, int64_t plane) {
  const int64_t m = N * plane;
  if (N < 8 || C >= 256 || m < 32768) {
    return 1;
  }
  const int target = static_cast<int>((512 + C - 1) / C);
  const int by_batch = static_cast<int>(N / 4);
  return std::max(1, std::min({target, by_batch, 32}));
}

// Single-kernel fast path when C is already large enough or m is small
// (avoids multi-kernel launch & scratch overhead on MobileNetV2's 52 BN layers)
// while keeping inner loops in pure FP32 and block reductions in double.
template <typename T>
__global__ void BnFwdSingleBlockKernel(
    const T *__restrict__ input, const float *__restrict__ gamma,
    const float *__restrict__ beta, float *__restrict__ running_mean,
    float *__restrict__ running_var, T *__restrict__ output,
    float *__restrict__ save_mean, float *__restrict__ save_invstd, int64_t N,
    int64_t C, int64_t plane, bool training, float momentum, float eps) {
  using BlockReduce = cub::BlockReduce<double, kBnBlock>;
  __shared__ BlockReduce::TempStorage scratch;
  __shared__ float s_mean;
  __shared__ float s_scale;
  __shared__ float s_shift;

  const int64_t c = blockIdx.x;
  const int64_t m = N * plane;
  const int plane_i = static_cast<int>(plane);

  if (training) {
    float sum = 0.0f;
    if (plane >= kBnBlock) {
      for (int64_t n = 0; n < N; ++n) {
        const T *row = input + (n * C + c) * plane;
        for (int p = threadIdx.x; p < plane_i; p += kBnBlock) {
          sum += common::cuda::Cast<float>(row[p]);
        }
      }
    } else {
      const int m_i = static_cast<int>(m);
      for (int idx = threadIdx.x; idx < m_i; idx += kBnBlock) {
        const int n = idx / plane_i;
        const int p = idx - n * plane_i;
        sum += common::cuda::Cast<float>(input[(n * C + c) * plane + p]);
      }
    }
    const double total_sum = BlockReduce(scratch).Sum(static_cast<double>(sum));
    if (threadIdx.x == 0) {
      s_mean = static_cast<float>(total_sum / static_cast<double>(m));
    }
    __syncthreads();
    const float mean_f = s_mean;

    float var_sum = 0.0f;
    if (plane >= kBnBlock) {
      for (int64_t n = 0; n < N; ++n) {
        const T *row = input + (n * C + c) * plane;
        for (int p = threadIdx.x; p < plane_i; p += kBnBlock) {
          const float d = common::cuda::Cast<float>(row[p]) - mean_f;
          var_sum = fmaf(d, d, var_sum);
        }
      }
    } else {
      const int m_i = static_cast<int>(m);
      for (int idx = threadIdx.x; idx < m_i; idx += kBnBlock) {
        const int n = idx / plane_i;
        const int p = idx - n * plane_i;
        const float d =
            common::cuda::Cast<float>(input[(n * C + c) * plane + p]) - mean_f;
        var_sum = fmaf(d, d, var_sum);
      }
    }
    const double total_var =
        BlockReduce(scratch).Sum(static_cast<double>(var_sum));
    if (threadIdx.x == 0) {
      const double var_d = total_var / static_cast<double>(m);
      const float invstd =
          static_cast<float>(1.0 / sqrt(var_d + static_cast<double>(eps)));
      save_mean[c] = mean_f;
      save_invstd[c] = invstd;
      if (running_mean) {
        running_mean[c] =
            (1.0f - momentum) * running_mean[c] + momentum * mean_f;
      }
      if (running_var) {
        const double unbiased =
            m > 1 ? var_d * static_cast<double>(m) / static_cast<double>(m - 1)
                  : var_d;
        running_var[c] = (1.0f - momentum) * running_var[c] +
                         momentum * static_cast<float>(unbiased);
      }
      const float g = gamma ? gamma[c] : 1.0f;
      const float b = beta ? beta[c] : 0.0f;
      s_scale = g * invstd;
      s_shift = b - mean_f * s_scale;
    }
    __syncthreads();
  } else {
    if (threadIdx.x == 0) {
      const float mean = running_mean[c];
      const float invstd =
          static_cast<float>(1.0 / sqrt(static_cast<double>(running_var[c]) +
                                        static_cast<double>(eps)));
      save_mean[c] = mean;
      save_invstd[c] = invstd;
      const float g = gamma ? gamma[c] : 1.0f;
      const float b = beta ? beta[c] : 0.0f;
      s_scale = g * invstd;
      s_shift = b - mean * s_scale;
    }
    __syncthreads();
  }

  const float scale = s_scale;
  const float shift = s_shift;
  if (plane >= kBnBlock) {
    for (int64_t n = 0; n < N; ++n) {
      const int64_t base = (n * C + c) * plane;
      const T *in_row = input + base;
      T *out_row = output + base;
      for (int p = threadIdx.x; p < plane_i; p += kBnBlock) {
        out_row[p] = common::cuda::Cast<T>(
            fmaf(common::cuda::Cast<float>(in_row[p]), scale, shift));
      }
    }
  } else {
    const int m_i = static_cast<int>(m);
    for (int idx = threadIdx.x; idx < m_i; idx += kBnBlock) {
      const int n = idx / plane_i;
      const int p = idx - n * plane_i;
      const int64_t off = (n * C + c) * plane + p;
      output[off] = common::cuda::Cast<T>(
          fmaf(common::cuda::Cast<float>(input[off]), scale, shift));
    }
  }
}

template <typename T>
__global__ void BnBwdSingleBlockKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const float *__restrict__ gamma, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ grad_input,
    float *__restrict__ grad_weight, float *__restrict__ grad_bias, int64_t N,
    int64_t C, int64_t plane, bool training) {
  using BlockReduce = cub::BlockReduce<double, kBnBlock>;
  __shared__ BlockReduce::TempStorage scratch;
  __shared__ float s_a;
  __shared__ float s_b;
  __shared__ float s_c;

  const int64_t c = blockIdx.x;
  const int64_t m = N * plane;
  const int plane_i = static_cast<int>(plane);
  const float mean = save_mean[c];
  const float invstd = save_invstd[c];

  float sum_dy = 0.0f;
  float sum_dyxmu = 0.0f;
  if (plane >= kBnBlock) {
    for (int64_t n = 0; n < N; ++n) {
      const int64_t base = (n * C + c) * plane;
      const T *go_row = grad_output + base;
      const T *in_row = input + base;
      for (int p = threadIdx.x; p < plane_i; p += kBnBlock) {
        const float gv = common::cuda::Cast<float>(go_row[p]);
        const float xmu = common::cuda::Cast<float>(in_row[p]) - mean;
        sum_dy += gv;
        sum_dyxmu = fmaf(gv, xmu, sum_dyxmu);
      }
    }
  } else {
    const int m_i = static_cast<int>(m);
    for (int idx = threadIdx.x; idx < m_i; idx += kBnBlock) {
      const int n = idx / plane_i;
      const int p = idx - n * plane_i;
      const int64_t off = (n * C + c) * plane + p;
      const float gv = common::cuda::Cast<float>(grad_output[off]);
      const float xmu = common::cuda::Cast<float>(input[off]) - mean;
      sum_dy += gv;
      sum_dyxmu = fmaf(gv, xmu, sum_dyxmu);
    }
  }

  const double total_dy = BlockReduce(scratch).Sum(static_cast<double>(sum_dy));
  __syncthreads();
  const double total_dyxmu =
      BlockReduce(scratch).Sum(static_cast<double>(sum_dyxmu));
  if (threadIdx.x == 0) {
    if (grad_bias) {
      grad_bias[c] = static_cast<float>(total_dy);
    }
    if (grad_weight) {
      grad_weight[c] =
          static_cast<float>(total_dyxmu * static_cast<double>(invstd));
    }
    const double g = gamma ? static_cast<double>(gamma[c]) : 1.0;
    const double invstd_d = static_cast<double>(invstd);
    const double g_invstd = g * invstd_d;
    s_a = static_cast<float>(g_invstd);
    if (training) {
      const double inv_m = 1.0 / static_cast<double>(m);
      s_b = static_cast<float>(-g_invstd * inv_m * total_dy);
      s_c = static_cast<float>(-g_invstd * invstd_d * invstd_d * inv_m *
                               total_dyxmu);
    } else {
      s_b = 0.0f;
      s_c = 0.0f;
    }
  }
  __syncthreads();

  const float a = s_a;
  const float b = s_b;
  const float cc = s_c;
  if (plane >= kBnBlock) {
    for (int64_t n = 0; n < N; ++n) {
      const int64_t base = (n * C + c) * plane;
      const T *go_row = grad_output + base;
      const T *in_row = input + base;
      T *gi_row = grad_input + base;
      if (training) {
        for (int p = threadIdx.x; p < plane_i; p += kBnBlock) {
          const float dy = common::cuda::Cast<float>(go_row[p]);
          const float x = common::cuda::Cast<float>(in_row[p]);
          gi_row[p] = common::cuda::Cast<T>(fmaf(a, dy, fmaf(cc, x - mean, b)));
        }
      } else {
        for (int p = threadIdx.x; p < plane_i; p += kBnBlock) {
          gi_row[p] =
              common::cuda::Cast<T>(a * common::cuda::Cast<float>(go_row[p]));
        }
      }
    }
  } else {
    const int m_i = static_cast<int>(m);
    if (training) {
      for (int idx = threadIdx.x; idx < m_i; idx += kBnBlock) {
        const int n = idx / plane_i;
        const int p = idx - n * plane_i;
        const int64_t off = (n * C + c) * plane + p;
        const float dy = common::cuda::Cast<float>(grad_output[off]);
        const float x = common::cuda::Cast<float>(input[off]);
        grad_input[off] =
            common::cuda::Cast<T>(fmaf(a, dy, fmaf(cc, x - mean, b)));
      }
    } else {
      for (int idx = threadIdx.x; idx < m_i; idx += kBnBlock) {
        const int n = idx / plane_i;
        const int p = idx - n * plane_i;
        const int64_t off = (n * C + c) * plane + p;
        grad_input[off] = common::cuda::Cast<T>(
            a * common::cuda::Cast<float>(grad_output[off]));
      }
    }
  }
}

// Stage 1: Each (c, split) block reduces a contiguous slice of samples [n0, n1)
// in FP32 (avoiding 1/64 GeForce FP64 inner-loop cost), then reduces the 256
// thread partials in double precision and emits (mean, m2) for Chan's merge.
template <typename T>
__global__ void BnFwdStatsStage1Kernel(const T *__restrict__ input,
                                       double *__restrict__ partial_mean,
                                       double *__restrict__ partial_m2,
                                       int64_t N, int64_t C, int64_t plane,
                                       int split_n) {
  using BlockReduce = cub::BlockReduce<double, kBnBlock>;
  __shared__ BlockReduce::TempStorage scratch;
  __shared__ float s_chunk_mean;

  const int64_t c = blockIdx.x;
  const int chunk = blockIdx.y;
  const int64_t n0 = (N * chunk) / split_n;
  const int64_t n1 = (N * (chunk + 1)) / split_n;
  const int64_t count = (n1 - n0) * plane;
  if (count <= 0) {
    if (threadIdx.x == 0) {
      partial_mean[c * split_n + chunk] = 0.0;
      partial_m2[c * split_n + chunk] = 0.0;
    }
    return;
  }

  const int plane_i = static_cast<int>(plane);
  float sum = 0.0f;
  if (plane >= kBnBlock) {
    for (int64_t n = n0; n < n1; ++n) {
      const T *row = input + (n * C + c) * plane;
      for (int p = threadIdx.x; p < plane_i; p += kBnBlock) {
        sum += common::cuda::Cast<float>(row[p]);
      }
    }
  } else {
    const int count_i = static_cast<int>(count);
    for (int idx = threadIdx.x; idx < count_i; idx += kBnBlock) {
      const int dn = idx / plane_i;
      const int p = idx - dn * plane_i;
      sum += common::cuda::Cast<float>(input[((n0 + dn) * C + c) * plane + p]);
    }
  }
  const double total_sum = BlockReduce(scratch).Sum(static_cast<double>(sum));
  if (threadIdx.x == 0) {
    const double mean_d = total_sum / static_cast<double>(count);
    s_chunk_mean = static_cast<float>(mean_d);
    partial_mean[c * split_n + chunk] = mean_d;
  }
  __syncthreads();

  const float chunk_mean = s_chunk_mean;
  float var_sum = 0.0f;
  if (plane >= kBnBlock) {
    for (int64_t n = n0; n < n1; ++n) {
      const T *row = input + (n * C + c) * plane;
      for (int p = threadIdx.x; p < plane_i; p += kBnBlock) {
        const float d = common::cuda::Cast<float>(row[p]) - chunk_mean;
        var_sum = fmaf(d, d, var_sum);
      }
    }
  } else {
    const int count_i = static_cast<int>(count);
    for (int idx = threadIdx.x; idx < count_i; idx += kBnBlock) {
      const int dn = idx / plane_i;
      const int p = idx - dn * plane_i;
      const float d =
          common::cuda::Cast<float>(input[((n0 + dn) * C + c) * plane + p]) -
          chunk_mean;
      var_sum = fmaf(d, d, var_sum);
    }
  }
  const double total_m2 =
      BlockReduce(scratch).Sum(static_cast<double>(var_sum));
  if (threadIdx.x == 0) {
    partial_m2[c * split_n + chunk] = total_m2;
  }
}

// Stage 1b: Deterministically combines split_n chunks per channel via Chan's
// parallel variance merge, updates running stats, and emits fused affine
// coefficients (scale, shift) for the fast apply kernel.
__global__ void BnFwdStatsCombineKernel(
    const double *__restrict__ partial_mean,
    const double *__restrict__ partial_m2, const float *__restrict__ gamma,
    const float *__restrict__ beta, float *__restrict__ running_mean,
    float *__restrict__ running_var, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ fused_scale,
    float *__restrict__ fused_shift, int64_t N, int64_t C, int64_t plane,
    int split_n, float momentum, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) {
    return;
  }
  double acc_n = 0.0;
  double acc_mean = 0.0;
  double acc_m2 = 0.0;
  for (int chunk = 0; chunk < split_n; ++chunk) {
    const int64_t n0 = (N * chunk) / split_n;
    const int64_t n1 = (N * (chunk + 1)) / split_n;
    const double nb = static_cast<double>((n1 - n0) * plane);
    if (nb <= 0.0) {
      continue;
    }
    const double mb = partial_mean[c * split_n + chunk];
    const double m2b = partial_m2[c * split_n + chunk];
    if (acc_n == 0.0) {
      acc_n = nb;
      acc_mean = mb;
      acc_m2 = m2b;
    } else {
      const double new_n = acc_n + nb;
      const double delta = mb - acc_mean;
      acc_mean += delta * (nb / new_n);
      acc_m2 += m2b + delta * delta * (acc_n * nb / new_n);
      acc_n = new_n;
    }
  }

  const int64_t m = N * plane;
  const double var_d = acc_m2 / static_cast<double>(m);
  const float mean_f = static_cast<float>(acc_mean);
  const float invstd =
      static_cast<float>(1.0 / sqrt(var_d + static_cast<double>(eps)));
  save_mean[c] = mean_f;
  save_invstd[c] = invstd;
  if (running_mean) {
    running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean_f;
  }
  if (running_var) {
    const double unbiased =
        m > 1 ? var_d * static_cast<double>(m) / static_cast<double>(m - 1)
              : var_d;
    running_var[c] = (1.0f - momentum) * running_var[c] +
                     momentum * static_cast<float>(unbiased);
  }
  const float g = gamma ? gamma[c] : 1.0f;
  const float b = beta ? beta[c] : 0.0f;
  const float s = g * invstd;
  fused_scale[c] = s;
  fused_shift[c] = b - mean_f * s;
}

__global__ void BnEvalPrepareKernel(
    const float *__restrict__ gamma, const float *__restrict__ beta,
    const float *__restrict__ running_mean,
    const float *__restrict__ running_var, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ fused_scale,
    float *__restrict__ fused_shift, int64_t C, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) {
    return;
  }
  const float mean = running_mean[c];
  const float invstd =
      static_cast<float>(1.0 / sqrt(static_cast<double>(running_var[c]) +
                                    static_cast<double>(eps)));
  save_mean[c] = mean;
  save_invstd[c] = invstd;
  const float g = gamma ? gamma[c] : 1.0f;
  const float b = beta ? beta[c] : 0.0f;
  const float s = g * invstd;
  fused_scale[c] = s;
  fused_shift[c] = b - mean * s;
}

// Stage 2: Full-grid affine normalization y = fmaf(x, scale[c], shift[c]).
template <typename T>
__global__ void BnApplyForward2DKernel(const T *__restrict__ input,
                                       const float *__restrict__ fused_scale,
                                       const float *__restrict__ fused_shift,
                                       T *__restrict__ output, int64_t N,
                                       int64_t C, int64_t plane) {
  for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
    for (int64_t c = blockIdx.x; c < C; c += gridDim.x) {
      const float s = fused_scale[c];
      const float b = fused_shift[c];
      const T *in_plane = input + (n * C + c) * plane;
      T *out_plane = output + (n * C + c) * plane;
      if constexpr (std::is_same_v<T, float>) {
        if ((plane & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(in_plane) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(out_plane) & 15) == 0) {
          const int vec_len = static_cast<int>(plane >> 2);
          const auto *in4 = reinterpret_cast<const float4 *>(in_plane);
          auto *out4 = reinterpret_cast<float4 *>(out_plane);
          for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
            const float4 x = in4[i];
            out4[i] = make_float4(fmaf(x.x, s, b), fmaf(x.y, s, b),
                                  fmaf(x.z, s, b), fmaf(x.w, s, b));
          }
          continue;
        }
      }
      for (int64_t p = threadIdx.x; p < plane; p += blockDim.x) {
        out_plane[p] = common::cuda::Cast<T>(
            fmaf(common::cuda::Cast<float>(in_plane[p]), s, b));
      }
    }
  }
}

// Backward Stage 1a: Multi-block FP32 reduction of sum(dy) and
// sum(dy*(x-mean)).
template <typename T>
__global__ void BnBwdReduceStage1Kernel(const T *__restrict__ grad_output,
                                        const T *__restrict__ input,
                                        const float *__restrict__ save_mean,
                                        double *__restrict__ partial_dy,
                                        double *__restrict__ partial_dyxmu,
                                        int64_t N, int64_t C, int64_t plane,
                                        int split_n) {
  using BlockReduce = cub::BlockReduce<double, kBnBlock>;
  __shared__ BlockReduce::TempStorage scratch;

  const int64_t c = blockIdx.x;
  const int chunk = blockIdx.y;
  const int64_t n0 = (N * chunk) / split_n;
  const int64_t n1 = (N * (chunk + 1)) / split_n;
  const int64_t count = (n1 - n0) * plane;
  if (count <= 0) {
    if (threadIdx.x == 0) {
      partial_dy[c * split_n + chunk] = 0.0;
      partial_dyxmu[c * split_n + chunk] = 0.0;
    }
    return;
  }

  const float mean = save_mean[c];
  const int plane_i = static_cast<int>(plane);
  float sum_dy = 0.0f;
  float sum_dyxmu = 0.0f;
  if (plane >= kBnBlock) {
    for (int64_t n = n0; n < n1; ++n) {
      const int64_t base = (n * C + c) * plane;
      const T *go_row = grad_output + base;
      const T *in_row = input + base;
      for (int p = threadIdx.x; p < plane_i; p += kBnBlock) {
        const float gv = common::cuda::Cast<float>(go_row[p]);
        const float xmu = common::cuda::Cast<float>(in_row[p]) - mean;
        sum_dy += gv;
        sum_dyxmu = fmaf(gv, xmu, sum_dyxmu);
      }
    }
  } else {
    const int count_i = static_cast<int>(count);
    for (int idx = threadIdx.x; idx < count_i; idx += kBnBlock) {
      const int dn = idx / plane_i;
      const int p = idx - dn * plane_i;
      const int64_t off = ((n0 + dn) * C + c) * plane + p;
      const float gv = common::cuda::Cast<float>(grad_output[off]);
      const float xmu = common::cuda::Cast<float>(input[off]) - mean;
      sum_dy += gv;
      sum_dyxmu = fmaf(gv, xmu, sum_dyxmu);
    }
  }

  const double total_dy = BlockReduce(scratch).Sum(static_cast<double>(sum_dy));
  __syncthreads();
  const double total_dyxmu =
      BlockReduce(scratch).Sum(static_cast<double>(sum_dyxmu));
  if (threadIdx.x == 0) {
    partial_dy[c * split_n + chunk] = total_dy;
    partial_dyxmu[c * split_n + chunk] = total_dyxmu;
  }
}

// Backward Stage 1b: Combine chunks deterministically, write grad_weight &
// grad_bias, and emit 3 FP32 apply coefficients per channel.
__global__ void BnBwdReduceCombineKernel(
    const double *__restrict__ partial_dy,
    const double *__restrict__ partial_dyxmu, const float *__restrict__ gamma,
    const float *__restrict__ save_invstd, float *__restrict__ grad_weight,
    float *__restrict__ grad_bias, float *__restrict__ a_coeff,
    float *__restrict__ b_coeff, float *__restrict__ c_coeff, int64_t N,
    int64_t C, int64_t plane, int split_n, bool training) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) {
    return;
  }
  double total_dy = 0.0;
  double total_dyxmu = 0.0;
  for (int chunk = 0; chunk < split_n; ++chunk) {
    total_dy += partial_dy[c * split_n + chunk];
    total_dyxmu += partial_dyxmu[c * split_n + chunk];
  }
  const double invstd = static_cast<double>(save_invstd[c]);
  if (grad_bias) {
    grad_bias[c] = static_cast<float>(total_dy);
  }
  if (grad_weight) {
    grad_weight[c] = static_cast<float>(total_dyxmu * invstd);
  }
  const double g = gamma ? static_cast<double>(gamma[c]) : 1.0;
  const double g_invstd = g * invstd;
  a_coeff[c] = static_cast<float>(g_invstd);
  if (training) {
    const double inv_m = 1.0 / static_cast<double>(N * plane);
    b_coeff[c] = static_cast<float>(-g_invstd * inv_m * total_dy);
    c_coeff[c] =
        static_cast<float>(-g_invstd * invstd * invstd * inv_m * total_dyxmu);
  } else {
    b_coeff[c] = 0.0f;
    c_coeff[c] = 0.0f;
  }
}

// Backward Stage 2: dx = a[c] * dy + b[c] + c[c] * (x - mean[c]) in pure FP32.
template <typename T>
__global__ void BnApplyBackward2DKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const float *__restrict__ save_mean, const float *__restrict__ a_coeff,
    const float *__restrict__ b_coeff, const float *__restrict__ c_coeff,
    T *__restrict__ grad_input, int64_t N, int64_t C, int64_t plane,
    bool training) {
  for (int64_t n = blockIdx.y; n < N; n += gridDim.y) {
    for (int64_t c = blockIdx.x; c < C; c += gridDim.x) {
      const float a = a_coeff[c];
      const float b = b_coeff[c];
      const float cc = c_coeff[c];
      const float mean = save_mean[c];
      const int64_t base = (n * C + c) * plane;
      const T *go_plane = grad_output + base;
      const T *in_plane = input + base;
      T *gi_plane = grad_input + base;
      if constexpr (std::is_same_v<T, float>) {
        if ((plane & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(go_plane) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(in_plane) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(gi_plane) & 15) == 0) {
          const int vec_len = static_cast<int>(plane >> 2);
          const auto *go4 = reinterpret_cast<const float4 *>(go_plane);
          const auto *in4 = reinterpret_cast<const float4 *>(in_plane);
          auto *gi4 = reinterpret_cast<float4 *>(gi_plane);
          if (training) {
            for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
              const float4 dy = go4[i];
              const float4 x = in4[i];
              gi4[i] = make_float4(fmaf(a, dy.x, fmaf(cc, x.x - mean, b)),
                                   fmaf(a, dy.y, fmaf(cc, x.y - mean, b)),
                                   fmaf(a, dy.z, fmaf(cc, x.z - mean, b)),
                                   fmaf(a, dy.w, fmaf(cc, x.w - mean, b)));
            }
          } else {
            for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
              const float4 dy = go4[i];
              gi4[i] = make_float4(a * dy.x, a * dy.y, a * dy.z, a * dy.w);
            }
          }
          continue;
        }
      }
      if (training) {
        for (int64_t p = threadIdx.x; p < plane; p += blockDim.x) {
          const float dy = common::cuda::Cast<float>(go_plane[p]);
          const float x = common::cuda::Cast<float>(in_plane[p]);
          gi_plane[p] =
              common::cuda::Cast<T>(fmaf(a, dy, fmaf(cc, x - mean, b)));
        }
      } else {
        for (int64_t p = threadIdx.x; p < plane; p += blockDim.x) {
          gi_plane[p] =
              common::cuda::Cast<T>(a * common::cuda::Cast<float>(go_plane[p]));
        }
      }
    }
  }
}

}  // namespace

// ---------------------------------------------------------------- ReLU

template <typename T>
__global__ void ReluKernel(const T *__restrict__ in, T *__restrict__ out,
                           int64_t n) {
  if constexpr (std::is_same_v<T, float>) {
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
      const int64_t vec_n = n >> 2;
      const auto *in4 = reinterpret_cast<const float4 *>(in);
      auto *out4 = reinterpret_cast<float4 *>(out);
      for (int64_t idx =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           idx < vec_n; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 v = in4[idx];
        out4[idx] =
            make_float4(v.x > 0.0f ? v.x : 0.0f, v.y > 0.0f ? v.y : 0.0f,
                        v.z > 0.0f ? v.z : 0.0f, v.w > 0.0f ? v.w : 0.0f);
      }
      return;
    }
  }
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float v = common::cuda::Cast<float>(in[idx]);
    out[idx] = common::cuda::Cast<T>(v > 0.0f ? v : 0.0f);
  }
}

std::shared_ptr<Tensor> ReluForward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const int64_t n = static_cast<int64_t>(input->NumElements());
  const int blocks = GridBlocks(n);
  const cudaStream_t stream = StreamFor(input);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        ReluKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), n);
      },
      "CUDA ReluForward");
  return output;
}

template <typename T>
__global__ void ReluBackwardKernel(const T *__restrict__ in,
                                   const T *__restrict__ grad_out,
                                   T *__restrict__ grad_in, int64_t n) {
  if constexpr (std::is_same_v<T, float>) {
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(grad_out) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(grad_in) & 15) == 0) {
      const int64_t vec_n = n >> 2;
      const auto *in4 = reinterpret_cast<const float4 *>(in);
      const auto *go4 = reinterpret_cast<const float4 *>(grad_out);
      auto *gi4 = reinterpret_cast<float4 *>(grad_in);
      for (int64_t idx =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           idx < vec_n; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 v = in4[idx];
        const float4 g = go4[idx];
        gi4[idx] =
            make_float4(v.x > 0.0f ? g.x : 0.0f, v.y > 0.0f ? g.y : 0.0f,
                        v.z > 0.0f ? g.z : 0.0f, v.w > 0.0f ? g.w : 0.0f);
      }
      return;
    }
  }
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    grad_in[idx] = common::cuda::Cast<float>(in[idx]) > 0.0f
                       ? grad_out[idx]
                       : common::cuda::Cast<T>(0.0f);
  }
}

std::shared_ptr<Tensor> ReluBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                             input->GetDevice());
  const int64_t n = static_cast<int64_t>(input->NumElements());
  const int blocks = GridBlocks(n);
  const cudaStream_t stream = StreamFor(input);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        ReluBackwardKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), n);
      },
      "CUDA ReluBackward");
  return grad_input;
}

// ---------------------------------------------------------------- ReLU6

template <typename T>
__global__ void Relu6Kernel(const T *__restrict__ in, T *__restrict__ out,
                            int64_t n) {
  if constexpr (std::is_same_v<T, float>) {
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
      const int64_t vec_n = n >> 2;
      const auto *in4 = reinterpret_cast<const float4 *>(in);
      auto *out4 = reinterpret_cast<float4 *>(out);
      for (int64_t idx =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           idx < vec_n; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 v = in4[idx];
        out4[idx] = make_float4(
            fminf(fmaxf(v.x, 0.0f), 6.0f), fminf(fmaxf(v.y, 0.0f), 6.0f),
            fminf(fmaxf(v.z, 0.0f), 6.0f), fminf(fmaxf(v.w, 0.0f), 6.0f));
      }
      return;
    }
  }
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float v = common::cuda::Cast<float>(in[idx]);
    out[idx] = common::cuda::Cast<T>(fminf(fmaxf(v, 0.0f), 6.0f));
  }
}

std::shared_ptr<Tensor> Relu6Forward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const int64_t n = static_cast<int64_t>(input->NumElements());
  const int blocks = GridBlocks(n);
  const cudaStream_t stream = StreamFor(input);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        Relu6Kernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), n);
      },
      "CUDA Relu6Forward");
  return output;
}

template <typename T>
__global__ void Relu6BackwardKernel(const T *__restrict__ in,
                                    const T *__restrict__ grad_out,
                                    T *__restrict__ grad_in, int64_t n) {
  if constexpr (std::is_same_v<T, float>) {
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(in) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(grad_out) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(grad_in) & 15) == 0) {
      const int64_t vec_n = n >> 2;
      const auto *in4 = reinterpret_cast<const float4 *>(in);
      const auto *go4 = reinterpret_cast<const float4 *>(grad_out);
      auto *gi4 = reinterpret_cast<float4 *>(grad_in);
      for (int64_t idx =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           idx < vec_n; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float4 v = in4[idx];
        const float4 g = go4[idx];
        gi4[idx] = make_float4((v.x > 0.0f && v.x < 6.0f) ? g.x : 0.0f,
                               (v.y > 0.0f && v.y < 6.0f) ? g.y : 0.0f,
                               (v.z > 0.0f && v.z < 6.0f) ? g.z : 0.0f,
                               (v.w > 0.0f && v.w < 6.0f) ? g.w : 0.0f);
      }
      return;
    }
  }
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float v = common::cuda::Cast<float>(in[idx]);
    grad_in[idx] =
        (v > 0.0f && v < 6.0f) ? grad_out[idx] : common::cuda::Cast<T>(0.0f);
  }
}

std::shared_ptr<Tensor> Relu6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                             input->GetDevice());
  const int64_t n = static_cast<int64_t>(input->NumElements());
  const int blocks = GridBlocks(n);
  const cudaStream_t stream = StreamFor(input);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        Relu6BackwardKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), n);
      },
      "CUDA Relu6Backward");
  return grad_input;
}

// ---------------------------------------------------------------- MaxPool2d

template <typename T>
__global__ void MaxPool2dKernel(const T *__restrict__ input,
                                T *__restrict__ out,
                                int64_t *__restrict__ indices, int64_t N,
                                int64_t C, int64_t H, int64_t W, int64_t KH,
                                int64_t KW, int64_t OH, int64_t OW, int64_t SH,
                                int64_t SW, int64_t PH, int64_t PW,
                                int64_t total) {
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t oj = idx % OW;
    const int64_t oi = (idx / OW) % OH;
    const int64_t c = (idx / (OW * OH)) % C;
    const int64_t n = idx / (OW * OH * C);

    float best = -INFINITY;
    int64_t best_idx = -1;
    for (int64_t ki = 0; ki < KH; ++ki) {
      const int64_t ii = oi * SH - PH + ki;
      if (ii < 0 || ii >= H) {
        continue;
      }
      for (int64_t kj = 0; kj < KW; ++kj) {
        const int64_t jj = oj * SW - PW + kj;
        if (jj < 0 || jj >= W) {
          continue;
        }
        const int64_t flat = ((n * C + c) * H + ii) * W + jj;
        const float v = common::cuda::Cast<float>(input[flat]);
        if (v > best) {
          best = v;
          best_idx = flat;
        }
      }
    }
    out[idx] = common::cuda::Cast<T>(best);
    indices[idx] = best_idx;
  }
}

std::vector<std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kh, int64_t kw, int64_t sh,
    int64_t sw, int64_t ph, int64_t pw) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  const int64_t OH = OutDim(H, kh, sh, ph, 1);
  const int64_t OW = OutDim(W, kw, sw, pw, 1);

  auto output = std::make_shared<Tensor>(std::vector<int64_t>{N, C, OH, OW},
                                         input->Dtype(), input->GetDevice());
  auto indices = std::make_shared<Tensor>(std::vector<int64_t>{N, C, OH, OW},
                                          DataType::kINT64, input->GetDevice());

  const int64_t total = N * C * OH * OW;
  const int blocks = GridBlocks(total);
  const cudaStream_t stream = StreamFor(input);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        MaxPool2dKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<int64_t *>(indices->DataPtr()), N, C, H, W, kh, kw, OH,
            OW, sh, sw, ph, pw, total);
      },
      "CUDA MaxPool2dForward");
  return {output, indices};
}

template <typename T>
__global__ void MaxPool2dBackwardKernel(const T *__restrict__ grad_output,
                                        const int64_t *__restrict__ indices,
                                        T *__restrict__ grad_input,
                                        int64_t total, int64_t total_in) {
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (indices[idx] >= 0) {
      common::cuda::fastAtomicAdd(grad_input, indices[idx], total_in,
                                  grad_output[idx], /*fast_atomics=*/true);
    }
  }
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  cudaMemsetAsync(grad_input->DataPtr(), 0, grad_input->SizeInBytes(),
                  StreamFor(grad_input));

  const int64_t total = static_cast<int64_t>(grad_output->NumElements());
  const int64_t total_in = static_cast<int64_t>(grad_input->NumElements());
  const int blocks = GridBlocks(total);
  const cudaStream_t stream = StreamFor(grad_output);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        MaxPool2dBackwardKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<const int64_t *>(indices->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), total, total_in);
      },
      "CUDA MaxPool2dBackward");
  return grad_input;
}

// ------------------------------------------------------- AdaptiveAvgPool2d

template <typename T>
__global__ void AdaptiveAvgPool2dKernel(const T *__restrict__ input,
                                        T *__restrict__ out, int64_t N,
                                        int64_t C, int64_t H, int64_t W,
                                        int64_t OH, int64_t OW, int64_t total) {
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t oj = idx % OW;
    const int64_t oi = (idx / OW) % OH;
    const int64_t c = (idx / (OW * OH)) % C;
    const int64_t n = idx / (OW * OH * C);

    const int64_t i0 = (oi * H) / OH;
    const int64_t i1 = ((oi + 1) * H + OH - 1) / OH;
    const int64_t j0 = (oj * W) / OW;
    const int64_t j1 = ((oj + 1) * W + OW - 1) / OW;

    float sum = 0.0f;
    for (int64_t ii = i0; ii < i1; ++ii) {
      for (int64_t jj = j0; jj < j1; ++jj) {
        sum +=
            common::cuda::Cast<float>(input[((n * C + c) * H + ii) * W + jj]);
      }
    }
    out[idx] =
        common::cuda::Cast<T>(sum / static_cast<float>((i1 - i0) * (j1 - j0)));
  }
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t oh, int64_t ow) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  CHECK_GT(oh, 0);
  CHECK_GT(ow, 0);

  auto output = std::make_shared<Tensor>(std::vector<int64_t>{N, C, oh, ow},
                                         input->Dtype(), input->GetDevice());
  const int64_t total = N * C * oh * ow;
  const int blocks = GridBlocks(total);
  const cudaStream_t stream = StreamFor(input);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        AdaptiveAvgPool2dKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), N, C, H, W, oh, ow, total);
      },
      "CUDA AdaptiveAvgPool2dForward");
  return output;
}

// Deterministic gather-based AdaptiveAvgPool2d backward without atomicAdd.
template <typename T>
__global__ void AdaptiveAvgPool2dBackwardKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input, int64_t N,
    int64_t C, int64_t H, int64_t W, int64_t OH, int64_t OW, int64_t total) {
  const int64_t hw = H * W;
  const int64_t oh_ow = OH * OW;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t nc = idx / hw;
    if (OH == 1 && OW == 1) {
      grad_input[idx] = common::cuda::Cast<T>(
          common::cuda::Cast<float>(grad_output[nc]) / static_cast<float>(hw));
      continue;
    }
    const int64_t rem = idx % hw;
    const int64_t ii = rem / W;
    const int64_t jj = rem % W;

    const int64_t oi_start = (ii * OH) / H;
    const int64_t oi_end = ((ii + 1) * OH + H - 1) / H;
    const int64_t oj_start = (jj * OW) / W;
    const int64_t oj_end = ((jj + 1) * OW + W - 1) / W;

    float sum = 0.0f;
    for (int64_t oi = oi_start; oi < oi_end; ++oi) {
      const int64_t i0 = (oi * H) / OH;
      const int64_t i1 = ((oi + 1) * H + OH - 1) / OH;
      for (int64_t oj = oj_start; oj < oj_end; ++oj) {
        const int64_t j0 = (oj * W) / OW;
        const int64_t j1 = ((oj + 1) * W + OW - 1) / OW;
        const float gout =
            common::cuda::Cast<float>(grad_output[nc * oh_ow + oi * OW + oj]);
        sum += gout / static_cast<float>((i1 - i0) * (j1 - j0));
      }
    }
    grad_input[idx] = common::cuda::Cast<T>(sum);
  }
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0], C = input_dims[1];
  const int64_t H = input_dims[2], W = input_dims[3];
  const int64_t oh = grad_output->Dims()[2];
  const int64_t ow = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const int64_t total = N * C * H * W;
  const int blocks = GridBlocks(total);
  const cudaStream_t stream = StreamFor(grad_output);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        AdaptiveAvgPool2dBackwardKernel<T>
            <<<blocks, kDefaultThreads, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), N, C, H, W, oh, ow,
                total);
      },
      "CUDA AdaptiveAvgPool2dBackward");
  return grad_input;
}

// ---------------------------------------------------------------- Conv2d

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t sh, int64_t sw, int64_t ph,
                                      int64_t pw, int64_t dh, int64_t dw,
                                      int64_t groups) {
  const auto g = MakeGeometry(input->Dims(), weight->Dims(), sh, sw, ph, pw, dh,
                              dw, groups);
  const auto device = input->GetDevice();
  const cudaStream_t stream = StreamFor(input);

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{g.n, g.oc, g.oh, g.ow}, input->Dtype(), device);
  if (UseDepthwise3x3(g)) {
    const int blocks = GridBlocks(static_cast<int64_t>(output->NumElements()),
                                  kDepthwiseBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          Depthwise3x3Forward<T><<<blocks, kDepthwiseBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              bias ? static_cast<const T *>(bias->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), g);
        },
        "CUDA Conv2dDepthwise3x3Forward");
    return output;
  }

  const int64_t K = g.c_per_group * g.kh * g.kw;
  const int64_t plane = g.oh * g.ow;
  const int64_t M = g.n * plane;

  // For standard (groups == 1) convolutions, pack all N samples along the GEMM
  // M dimension so the entire batch executes as a single cuBLAS GEMM.
  if (g.groups == 1 && M <= std::numeric_limits<int>::max()) {
    const bool unit_1x1 = IsUnit1x1(g);
    const bool fast_3x3 =
        Is3x3S1P1(g) && g.h <= kMaxSharedTileDim && g.w <= kMaxSharedTileDim;
    std::shared_ptr<Tensor> col_storage;
    const void *col_ptr = nullptr;
    if (unit_1x1 && g.n == 1) {
      col_ptr = input->DataPtr();
    } else {
      col_storage = std::make_shared<Tensor>(std::vector<int64_t>{K * M},
                                             input->Dtype(), device);
      col_ptr = col_storage->DataPtr();
      const dim3 grid = Grid2D(g.c, g.n);
      const int threads = PlaneThreads(plane);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          input->Dtype(),
          [=]<typename T>() {
            if (unit_1x1) {
              if (plane < 16 &&
                  g.n * g.c * plane <= std::numeric_limits<int>::max()) {
                PackNCHWToCNHW1DKernel<T>
                    <<<GridBlocks(g.n * g.c * plane), kDefaultThreads, 0,
                       stream>>>(static_cast<const T *>(input->DataPtr()),
                                 static_cast<T *>(col_storage->DataPtr()),
                                 static_cast<int>(g.n), static_cast<int>(g.c),
                                 static_cast<int>(plane));
              } else {
                PackNCHWToCNHW2DKernel<T><<<grid, threads, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(col_storage->DataPtr()), g.n, g.c, plane);
              }
            } else if (fast_3x3) {
              Im2ColPacked3x3S1P1SharedKernel<T><<<grid, threads, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(col_storage->DataPtr()), g.n, g.c,
                  static_cast<int>(g.h), static_cast<int>(g.w), M);
            } else {
              Im2ColPacked2DKernel<T><<<grid, threads, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(col_storage->DataPtr()), g.n, g.c,
                  static_cast<int>(g.h), static_cast<int>(g.w),
                  static_cast<int>(g.kh), static_cast<int>(g.kw),
                  static_cast<int>(g.oh), static_cast<int>(g.ow),
                  static_cast<int>(g.sh), static_cast<int>(g.sw),
                  static_cast<int>(g.ph), static_cast<int>(g.pw), M);
            }
          },
          "CUDA Conv2dIm2ColPacked");
    }

    std::shared_ptr<Tensor> out_packed;
    void *gemm_out_ptr = nullptr;
    if (g.n == 1) {
      gemm_out_ptr = output->DataPtr();
    } else {
      out_packed = std::make_shared<Tensor>(std::vector<int64_t>{g.oc * M},
                                            input->Dtype(), device);
      gemm_out_ptr = out_packed->DataPtr();
    }

    // Row-major out_packed[OC, M] = weight[OC, K] * col[K, M]
    // Column-major: C[M, OC] = A[M, K] * B[K, OC].
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(M),
            .n = static_cast<int>(g.oc),
            .k = static_cast<int>(K),
            .A = col_ptr,
            .lda = static_cast<int>(M),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(K),
            .C = gemm_out_ptr,
            .ldc = static_cast<int>(M),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = 1,
            .input_dtype = input->Dtype(),
            .output_dtype = input->Dtype(),
        });

    if (g.n > 1) {
      const dim3 grid = Grid2D(g.oc, g.n);
      const int threads = PlaneThreads(plane);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          input->Dtype(),
          [=]<typename T>() {
            if (plane < 16 &&
                g.n * g.oc * plane <= std::numeric_limits<int>::max()) {
              UnpackCNHWToNCHW1DKernel<T><<<GridBlocks(g.n * g.oc * plane),
                                            kDefaultThreads, 0, stream>>>(
                  static_cast<const T *>(out_packed->DataPtr()),
                  bias ? static_cast<const T *>(bias->DataPtr()) : nullptr,
                  static_cast<T *>(output->DataPtr()), static_cast<int>(g.n),
                  static_cast<int>(g.oc), static_cast<int>(plane));
            } else {
              UnpackCNHWToNCHW2DKernel<T><<<grid, threads, 0, stream>>>(
                  static_cast<const T *>(out_packed->DataPtr()),
                  bias ? static_cast<const T *>(bias->DataPtr()) : nullptr,
                  static_cast<T *>(output->DataPtr()), g.n, g.oc, plane);
            }
          },
          "CUDA Conv2dUnpackOutput");
    } else if (bias) {
      const int64_t total_out = g.n * g.oc * plane;
      const int blocks = GridBlocks(total_out);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          bias->Dtype(),
          [=]<typename T>() {
            BiasAddKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
                static_cast<T *>(output->DataPtr()),
                static_cast<const T *>(bias->DataPtr()), g.n, g.oc, plane);
          },
          "CUDA Conv2dBiasAdd");
    }
    return output;
  }

  auto col = std::make_shared<Tensor>(
      std::vector<int64_t>{g.n * g.groups * K * plane}, input->Dtype(), device);

  const int64_t total = g.n * g.groups * K * plane;
  const int blocks = GridBlocks(total);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        Im2ColKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(col->DataPtr()), g.n, g.c, g.h, g.w, g.kh, g.kw,
            g.oh, g.ow, g.sh, g.sw, g.ph, g.pw, g.groups, g.c_per_group, K,
            plane);
      },
      "CUDA Conv2dIm2Col");

  const int64_t ocg = g.oc_per_group;
  const int64_t elem = static_cast<int64_t>(kDataTypeToSize.at(input->Dtype()));
  for (int64_t n = 0; n < g.n; ++n) {
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(plane),
            .n = static_cast<int>(ocg),
            .k = static_cast<int>(K),
            .A = static_cast<const char *>(col->DataPtr()) +
                 n * g.groups * K * plane * elem,
            .lda = static_cast<int>(plane),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(K),
            .C = static_cast<char *>(output->DataPtr()) +
                 n * g.oc * plane * elem,
            .ldc = static_cast<int>(plane),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(g.groups),
            .stride_a = g.groups > 1 ? K * plane : 0,
            .stride_b = g.groups > 1 ? ocg * K : 0,
            .stride_c = g.groups > 1 ? ocg * plane : 0,
            .input_dtype = input->Dtype(),
            .output_dtype = input->Dtype(),
        });
  }

  if (bias) {
    const int64_t total_out = g.n * g.oc * plane;
    const int b_blocks = GridBlocks(total_out);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        bias->Dtype(),
        [=]<typename T>() {
          BiasAddKernel<T><<<b_blocks, kDefaultThreads, 0, stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(bias->DataPtr()), g.n, g.oc, plane);
        },
        "CUDA Conv2dBiasAdd");
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::vector<int64_t> &input_dims, int64_t sh, int64_t sw, int64_t ph,
    int64_t pw, int64_t dh, int64_t dw, int64_t groups) {
  const auto g =
      MakeGeometry(input_dims, weight->Dims(), sh, sw, ph, pw, dh, dw, groups);
  const auto device = grad_output->GetDevice();
  const cudaStream_t stream = StreamFor(grad_output);

  const auto compute_dtype = weight->Dtype();
  const auto gout =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  auto grad_input = std::make_shared<Tensor>(input_dims, compute_dtype, device);
  if (UseDepthwise3x3(g)) {
    const int blocks = GridBlocks(
        static_cast<int64_t>(grad_input->NumElements()), kDepthwiseBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        compute_dtype,
        [=]<typename T>() {
          Depthwise3x3BackwardInput<T>
              <<<blocks, kDepthwiseBlockSize, 0, stream>>>(
                  static_cast<const T *>(gout->DataPtr()),
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), g);
        },
        "CUDA Conv2dDepthwise3x3BackwardInput");
    return grad_input;
  }

  const int64_t K = g.c_per_group * g.kh * g.kw;
  const int64_t plane = g.oh * g.ow;
  const int64_t M = g.n * plane;

  if (g.groups == 1 && M <= std::numeric_limits<int>::max()) {
    const bool unit_1x1 = IsUnit1x1(g);
    const bool fast_3x3 = Is3x3S1P1(g);
    std::shared_ptr<Tensor> gout_packed;
    const void *gout_ptr = nullptr;
    if (g.n == 1) {
      gout_ptr = gout->DataPtr();
    } else {
      gout_packed = std::make_shared<Tensor>(std::vector<int64_t>{g.oc * M},
                                             compute_dtype, device);
      gout_ptr = gout_packed->DataPtr();
      const dim3 grid = Grid2D(g.oc, g.n);
      const int threads = PlaneThreads(plane);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          compute_dtype,
          [=]<typename T>() {
            if (plane < 16 &&
                g.n * g.oc * plane <= std::numeric_limits<int>::max()) {
              PackNCHWToCNHW1DKernel<T>
                  <<<GridBlocks(g.n * g.oc * plane), kDefaultThreads, 0,
                     stream>>>(static_cast<const T *>(gout->DataPtr()),
                               static_cast<T *>(gout_packed->DataPtr()),
                               static_cast<int>(g.n), static_cast<int>(g.oc),
                               static_cast<int>(plane));
            } else {
              PackNCHWToCNHW2DKernel<T><<<grid, threads, 0, stream>>>(
                  static_cast<const T *>(gout->DataPtr()),
                  static_cast<T *>(gout_packed->DataPtr()), g.n, g.oc, plane);
            }
          },
          "CUDA Conv2dPackGradOutput");
    }

    std::shared_ptr<Tensor> col;
    void *col_ptr = nullptr;
    if (unit_1x1 && g.n == 1) {
      col_ptr = grad_input->DataPtr();
    } else {
      col = std::make_shared<Tensor>(std::vector<int64_t>{K * M}, compute_dtype,
                                     device);
      col_ptr = col->DataPtr();
    }

    // Row-major col[K, M] = weight^T[K, OC] * gout_packed[OC, M]
    // Column-major: C[M, K] = A[M, OC] * B[K, OC]^T.
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kTranspose,
            .m = static_cast<int>(M),
            .n = static_cast<int>(K),
            .k = static_cast<int>(g.oc),
            .A = gout_ptr,
            .lda = static_cast<int>(M),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(K),
            .C = col_ptr,
            .ldc = static_cast<int>(M),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = 1,
            .input_dtype = compute_dtype,
            .output_dtype = compute_dtype,
        });

    if (!(unit_1x1 && g.n == 1)) {
      const dim3 grid = Grid2D(g.c, g.n);
      const int threads = PlaneThreads(g.h * g.w);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          compute_dtype,
          [=]<typename T>() {
            if (unit_1x1) {
              if (plane < 16 &&
                  g.n * g.c * plane <= std::numeric_limits<int>::max()) {
                UnpackCNHWToNCHW1DKernel<T><<<GridBlocks(g.n * g.c * plane),
                                              kDefaultThreads, 0, stream>>>(
                    static_cast<const T *>(col->DataPtr()), nullptr,
                    static_cast<T *>(grad_input->DataPtr()),
                    static_cast<int>(g.n), static_cast<int>(g.c),
                    static_cast<int>(plane));
              } else {
                UnpackCNHWToNCHW2DKernel<T><<<grid, threads, 0, stream>>>(
                    static_cast<const T *>(col->DataPtr()), nullptr,
                    static_cast<T *>(grad_input->DataPtr()), g.n, g.c, plane);
              }
            } else if (fast_3x3) {
              Col2ImGather3x3S1P1Kernel<T><<<grid, threads, 0, stream>>>(
                  static_cast<const T *>(col->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), g.n, g.c,
                  static_cast<int>(g.h), static_cast<int>(g.w), M);
            } else {
              Col2ImGatherPacked2DKernel<T><<<grid, threads, 0, stream>>>(
                  static_cast<const T *>(col->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), g.n, g.c,
                  static_cast<int>(g.h), static_cast<int>(g.w),
                  static_cast<int>(g.kh), static_cast<int>(g.kw),
                  static_cast<int>(g.oh), static_cast<int>(g.ow),
                  static_cast<int>(g.sh), static_cast<int>(g.sw),
                  static_cast<int>(g.ph), static_cast<int>(g.pw), M);
            }
          },
          "CUDA Conv2dCol2ImGatherPacked");
    }
    return grad_input;
  }

  auto col = std::make_shared<Tensor>(
      std::vector<int64_t>{g.n * g.groups * K * plane}, compute_dtype, device);
  const int64_t ocg = g.oc_per_group;
  const int64_t elem = static_cast<int64_t>(kDataTypeToSize.at(compute_dtype));
  for (int64_t n = 0; n < g.n; ++n) {
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kTranspose,
            .m = static_cast<int>(plane),
            .n = static_cast<int>(K),
            .k = static_cast<int>(ocg),
            .A = static_cast<const char *>(gout->DataPtr()) +
                 n * g.oc * plane * elem,
            .lda = static_cast<int>(plane),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(K),
            .C = static_cast<char *>(col->DataPtr()) +
                 n * g.groups * K * plane * elem,
            .ldc = static_cast<int>(plane),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(g.groups),
            .stride_a = g.groups > 1 ? ocg * plane : 0,
            .stride_b = g.groups > 1 ? ocg * K : 0,
            .stride_c = g.groups > 1 ? K * plane : 0,
            .input_dtype = compute_dtype,
            .output_dtype = compute_dtype,
        });
  }

  const int64_t total_in = g.n * g.c * g.h * g.w;
  const int blocks = GridBlocks(total_in);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      compute_dtype,
      [=]<typename T>() {
        Col2ImGatherGroupedKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(col->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), g.n, g.c, g.h, g.w, g.kh,
            g.kw, g.oh, g.ow, g.sh, g.sw, g.ph, g.pw, g.groups, g.c_per_group,
            K, plane);
      },
      "CUDA Conv2dCol2ImGatherGrouped");
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t sh, int64_t sw, int64_t ph,
    int64_t pw, int64_t dh, int64_t dw, int64_t groups) {
  const auto g =
      MakeGeometry(input->Dims(), weight_dims, sh, sw, ph, pw, dh, dw, groups);
  const auto device = input->GetDevice();
  const cudaStream_t stream = StreamFor(input);

  const auto compute_dtype = input->Dtype();
  const auto gout =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  // Promote reduced-precision weight gradients to FP32 so they accumulate
  // directly into FP32 master parameters without precision loss.
  const auto output_dtype =
      IsReducedFloat(compute_dtype) ? DataType::kFLOAT32 : compute_dtype;

  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, output_dtype, device);
  if (UseDepthwise3x3(g)) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        compute_dtype,
        [=]<typename T>() {
          using TOut =
              std::conditional_t<std::is_same_v<T, double>, double, float>;
          Depthwise3x3BackwardWeight<T, TOut>
              <<<grad_weight->NumElements(), kDepthwiseBlockSize, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(gout->DataPtr()),
                  static_cast<TOut *>(grad_weight->DataPtr()), g);
        },
        "CUDA Conv2dDepthwise3x3BackwardWeight");
    return grad_weight;
  }

  const int64_t K = g.c_per_group * g.kh * g.kw;
  const int64_t plane = g.oh * g.ow;
  const int64_t M = g.n * plane;

  if (g.groups == 1 && M <= std::numeric_limits<int>::max()) {
    const bool unit_1x1 = IsUnit1x1(g);
    const bool fast_3x3 =
        Is3x3S1P1(g) && g.h <= kMaxSharedTileDim && g.w <= kMaxSharedTileDim;
    std::shared_ptr<Tensor> col_storage;
    const void *col_ptr = nullptr;
    if (unit_1x1 && g.n == 1) {
      col_ptr = input->DataPtr();
    } else {
      col_storage = std::make_shared<Tensor>(std::vector<int64_t>{K * M},
                                             compute_dtype, device);
      col_ptr = col_storage->DataPtr();
      const dim3 grid = Grid2D(g.c, g.n);
      const int threads = PlaneThreads(plane);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          compute_dtype,
          [=]<typename T>() {
            if (unit_1x1) {
              if (plane < 16 &&
                  g.n * g.c * plane <= std::numeric_limits<int>::max()) {
                PackNCHWToCNHW1DKernel<T>
                    <<<GridBlocks(g.n * g.c * plane), kDefaultThreads, 0,
                       stream>>>(static_cast<const T *>(input->DataPtr()),
                                 static_cast<T *>(col_storage->DataPtr()),
                                 static_cast<int>(g.n), static_cast<int>(g.c),
                                 static_cast<int>(plane));
              } else {
                PackNCHWToCNHW2DKernel<T><<<grid, threads, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(col_storage->DataPtr()), g.n, g.c, plane);
              }
            } else if (fast_3x3) {
              Im2ColPacked3x3S1P1SharedKernel<T><<<grid, threads, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(col_storage->DataPtr()), g.n, g.c,
                  static_cast<int>(g.h), static_cast<int>(g.w), M);
            } else {
              Im2ColPacked2DKernel<T><<<grid, threads, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(col_storage->DataPtr()), g.n, g.c,
                  static_cast<int>(g.h), static_cast<int>(g.w),
                  static_cast<int>(g.kh), static_cast<int>(g.kw),
                  static_cast<int>(g.oh), static_cast<int>(g.ow),
                  static_cast<int>(g.sh), static_cast<int>(g.sw),
                  static_cast<int>(g.ph), static_cast<int>(g.pw), M);
            }
          },
          "CUDA Conv2dIm2ColPackedForWeight");
    }

    std::shared_ptr<Tensor> gout_packed;
    const void *gout_ptr = nullptr;
    if (g.n == 1) {
      gout_ptr = gout->DataPtr();
    } else {
      gout_packed = std::make_shared<Tensor>(std::vector<int64_t>{g.oc * M},
                                             compute_dtype, device);
      gout_ptr = gout_packed->DataPtr();
      const dim3 grid = Grid2D(g.oc, g.n);
      const int threads = PlaneThreads(plane);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          compute_dtype,
          [=]<typename T>() {
            if (plane < 16 &&
                g.n * g.oc * plane <= std::numeric_limits<int>::max()) {
              PackNCHWToCNHW1DKernel<T>
                  <<<GridBlocks(g.n * g.oc * plane), kDefaultThreads, 0,
                     stream>>>(static_cast<const T *>(gout->DataPtr()),
                               static_cast<T *>(gout_packed->DataPtr()),
                               static_cast<int>(g.n), static_cast<int>(g.oc),
                               static_cast<int>(plane));
            } else {
              PackNCHWToCNHW2DKernel<T><<<grid, threads, 0, stream>>>(
                  static_cast<const T *>(gout->DataPtr()),
                  static_cast<T *>(gout_packed->DataPtr()), g.n, g.oc, plane);
            }
          },
          "CUDA Conv2dPackGradOutputForWeight");
    }

    // Row-major grad_weight[OC, K] = gout_packed[OC, M] * col[K, M]^T
    // Column-major: C[K, OC] = A[M, K]^T * B[M, OC].
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(K),
            .n = static_cast<int>(g.oc),
            .k = static_cast<int>(M),
            .A = col_ptr,
            .lda = static_cast<int>(M),
            .B = gout_ptr,
            .ldb = static_cast<int>(M),
            .C = grad_weight->DataPtr(),
            .ldc = static_cast<int>(K),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = 1,
            .input_dtype = compute_dtype,
            .output_dtype = output_dtype,
        });
    return grad_weight;
  }

  cudaMemsetAsync(grad_weight->DataPtr(), 0, grad_weight->SizeInBytes(),
                  stream);
  auto col = std::make_shared<Tensor>(
      std::vector<int64_t>{g.n * g.groups * K * plane}, compute_dtype, device);

  const int64_t total = g.n * g.groups * K * plane;
  const int blocks = GridBlocks(total);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      compute_dtype,
      [=]<typename T>() {
        Im2ColKernel<T><<<blocks, kDefaultThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(col->DataPtr()), g.n, g.c, g.h, g.w, g.kh, g.kw,
            g.oh, g.ow, g.sh, g.sw, g.ph, g.pw, g.groups, g.c_per_group, K,
            plane);
      },
      "CUDA Conv2dIm2ColForWeight");

  const int64_t in_elem =
      static_cast<int64_t>(kDataTypeToSize.at(compute_dtype));
  const int64_t out_elem =
      static_cast<int64_t>(kDataTypeToSize.at(output_dtype));
  for (int64_t grp = 0; grp < g.groups; ++grp) {
    for (int64_t n = 0; n < g.n; ++n) {
      const int64_t batch = n * g.groups + grp;
      const auto *a = static_cast<const char *>(col->DataPtr()) +
                      batch * K * plane * in_elem;
      const auto *b = static_cast<const char *>(gout->DataPtr()) +
                      (n * g.oc + grp * g.oc_per_group) * plane * in_elem;
      auto *c = static_cast<char *>(grad_weight->DataPtr()) +
                grp * g.oc_per_group * K * out_elem;

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(K),
              .n = static_cast<int>(g.oc_per_group),
              .k = static_cast<int>(plane),
              .A = a,
              .lda = static_cast<int>(plane),
              .B = b,
              .ldb = static_cast<int>(plane),
              .C = c,
              .ldc = static_cast<int>(K),
              .alpha = 1.0f,
              .beta = n == 0 ? 0.0f : 1.0f,
              .batch_count = 1,
              .input_dtype = compute_dtype,
              .output_dtype = output_dtype,
          });
    }
  }

  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t channels) {
  const auto &dims = grad_output->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t plane = dims[2] * dims[3];
  const auto compute_dtype = grad_output->Dtype();
  const auto output_dtype =
      IsReducedFloat(compute_dtype) ? DataType::kFLOAT32 : compute_dtype;

  auto grad_bias = std::make_shared<Tensor>(
      std::vector<int64_t>{channels}, output_dtype, grad_output->GetDevice());
  const cudaStream_t stream = StreamFor(grad_output);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      compute_dtype,
      [=]<typename T>() {
        using TOut =
            std::conditional_t<std::is_same_v<T, double>, double, float>;
        BiasGradKernel<T, TOut>
            <<<static_cast<int>(channels), kBnBlock, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<TOut *>(grad_bias->DataPtr()), N, channels, plane);
      },
      "CUDA Conv2dBackwardBias");
  return grad_bias;
}

// ------------------------------------------------------------- BatchNorm2d

std::vector<std::shared_ptr<Tensor>> BatchNorm2dForward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var, bool training, float momentum,
    float eps) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  if (!training) {
    CHECK(running_mean && running_var)
        << "BatchNorm2d in eval mode requires running statistics";
  }
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  const int64_t plane = H * W;
  const auto device = input->GetDevice();
  const cudaStream_t stream = StreamFor(input);

  // Parameters and running statistics stay in FP32 even when input activations
  // are BF16/FP16 under autocast (matching PyTorch AMP BatchNorm semantics).
  const auto weight_fp32 =
      (weight && weight->Dtype() != DataType::kFLOAT32)
          ? std::make_shared<Tensor>(weight->To(DataType::kFLOAT32))
          : weight;
  const auto bias_fp32 =
      (bias && bias->Dtype() != DataType::kFLOAT32)
          ? std::make_shared<Tensor>(bias->To(DataType::kFLOAT32))
          : bias;
  if (running_mean) {
    CHECK(running_mean->Dtype() == DataType::kFLOAT32)
        << "BatchNorm2d running_mean must be float32";
  }
  if (running_var) {
    CHECK(running_var->Dtype() == DataType::kFLOAT32)
        << "BatchNorm2d running_var must be float32";
  }

  auto output = std::make_shared<Tensor>(dims, input->Dtype(), device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);
  const int split_n = ChooseBnSplits(N, C, plane);
  if (split_n == 1) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          BnFwdSingleBlockKernel<T>
              <<<static_cast<int>(C), kBnBlock, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  weight_fp32
                      ? static_cast<const float *>(weight_fp32->DataPtr())
                      : nullptr,
                  bias_fp32 ? static_cast<const float *>(bias_fp32->DataPtr())
                            : nullptr,
                  running_mean ? static_cast<float *>(running_mean->DataPtr())
                               : nullptr,
                  running_var ? static_cast<float *>(running_var->DataPtr())
                              : nullptr,
                  static_cast<T *>(output->DataPtr()),
                  static_cast<float *>(save_mean->DataPtr()),
                  static_cast<float *>(save_invstd->DataPtr()), N, C, plane,
                  training, momentum, eps);
        },
        "CUDA BatchNorm2dForwardSingle");
    return {output, save_mean, save_invstd};
  }

  auto fused_buf = std::make_shared<Tensor>(std::vector<int64_t>{2 * C},
                                            DataType::kFLOAT32, device);
  float *fused_scale_ptr = static_cast<float *>(fused_buf->DataPtr());
  float *fused_shift_ptr = fused_scale_ptr + C;

  const int c_blocks = GridBlocks(C, kDefaultThreads);
  if (training) {
    auto partial_buf = std::make_shared<Tensor>(
        std::vector<int64_t>{2 * C * split_n}, DataType::kFLOAT64, device);
    double *partial_mean_ptr = static_cast<double *>(partial_buf->DataPtr());
    double *partial_m2_ptr = partial_mean_ptr + C * split_n;

    const dim3 reduce_grid(static_cast<unsigned int>(C),
                           static_cast<unsigned int>(split_n));
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          BnFwdStatsStage1Kernel<T><<<reduce_grid, kBnBlock, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()), partial_mean_ptr,
              partial_m2_ptr, N, C, plane, split_n);
        },
        "CUDA BatchNorm2dForwardStats");

    BnFwdStatsCombineKernel<<<c_blocks, kDefaultThreads, 0, stream>>>(
        partial_mean_ptr, partial_m2_ptr,
        weight_fp32 ? static_cast<const float *>(weight_fp32->DataPtr())
                    : nullptr,
        bias_fp32 ? static_cast<const float *>(bias_fp32->DataPtr()) : nullptr,
        running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr,
        running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr,
        static_cast<float *>(save_mean->DataPtr()),
        static_cast<float *>(save_invstd->DataPtr()), fused_scale_ptr,
        fused_shift_ptr, N, C, plane, split_n, momentum, eps);
  } else {
    BnEvalPrepareKernel<<<c_blocks, kDefaultThreads, 0, stream>>>(
        weight_fp32 ? static_cast<const float *>(weight_fp32->DataPtr())
                    : nullptr,
        bias_fp32 ? static_cast<const float *>(bias_fp32->DataPtr()) : nullptr,
        static_cast<const float *>(running_mean->DataPtr()),
        static_cast<const float *>(running_var->DataPtr()),
        static_cast<float *>(save_mean->DataPtr()),
        static_cast<float *>(save_invstd->DataPtr()), fused_scale_ptr,
        fused_shift_ptr, C, eps);
  }

  const dim3 apply_grid = Grid2D(C, N);
  const int apply_threads = PlaneThreads(plane);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        BnApplyForward2DKernel<T><<<apply_grid, apply_threads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()), fused_scale_ptr,
            fused_shift_ptr, static_cast<T *>(output->DataPtr()), N, C, plane);
      },
      "CUDA BatchNorm2dForwardApply");

  return {output, save_mean, save_invstd};
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &save_mean,
    const std::shared_ptr<Tensor> &save_invstd, bool training) {
  const auto &dims = input->Dims();
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  const int64_t plane = H * W;
  const auto device = input->GetDevice();
  const cudaStream_t stream = StreamFor(input);

  const auto act_dtype = input->Dtype();
  const auto gout = grad_output->Dtype() == act_dtype
                        ? grad_output
                        : std::make_shared<Tensor>(grad_output->To(act_dtype));
  const auto weight_fp32 =
      (weight && weight->Dtype() != DataType::kFLOAT32)
          ? std::make_shared<Tensor>(weight->To(DataType::kFLOAT32))
          : weight;

  auto grad_input = std::make_shared<Tensor>(dims, act_dtype, device);
  auto grad_weight = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);
  const int split_n = ChooseBnSplits(N, C, plane);
  if (split_n == 1) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        act_dtype,
        [=]<typename T>() {
          BnBwdSingleBlockKernel<T>
              <<<static_cast<int>(C), kBnBlock, 0, stream>>>(
                  static_cast<const T *>(gout->DataPtr()),
                  static_cast<const T *>(input->DataPtr()),
                  weight_fp32
                      ? static_cast<const float *>(weight_fp32->DataPtr())
                      : nullptr,
                  static_cast<const float *>(save_mean->DataPtr()),
                  static_cast<const float *>(save_invstd->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()),
                  static_cast<float *>(grad_weight->DataPtr()),
                  static_cast<float *>(grad_bias->DataPtr()), N, C, plane,
                  training);
        },
        "CUDA BatchNorm2dBackwardSingle");
    return {grad_input, grad_weight, grad_bias};
  }

  auto coeff_buf = std::make_shared<Tensor>(std::vector<int64_t>{3 * C},
                                            DataType::kFLOAT32, device);
  float *a_coeff_ptr = static_cast<float *>(coeff_buf->DataPtr());
  float *b_coeff_ptr = a_coeff_ptr + C;
  float *c_coeff_ptr = b_coeff_ptr + C;

  auto partial_buf = std::make_shared<Tensor>(
      std::vector<int64_t>{2 * C * split_n}, DataType::kFLOAT64, device);
  double *partial_dy_ptr = static_cast<double *>(partial_buf->DataPtr());
  double *partial_dyxmu_ptr = partial_dy_ptr + C * split_n;

  const dim3 reduce_grid(static_cast<unsigned int>(C),
                         static_cast<unsigned int>(split_n));
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      act_dtype,
      [=]<typename T>() {
        BnBwdReduceStage1Kernel<T><<<reduce_grid, kBnBlock, 0, stream>>>(
            static_cast<const T *>(gout->DataPtr()),
            static_cast<const T *>(input->DataPtr()),
            static_cast<const float *>(save_mean->DataPtr()), partial_dy_ptr,
            partial_dyxmu_ptr, N, C, plane, split_n);
      },
      "CUDA BatchNorm2dBackwardReduce");

  const int c_blocks = GridBlocks(C, kDefaultThreads);
  BnBwdReduceCombineKernel<<<c_blocks, kDefaultThreads, 0, stream>>>(
      partial_dy_ptr, partial_dyxmu_ptr,
      weight_fp32 ? static_cast<const float *>(weight_fp32->DataPtr())
                  : nullptr,
      static_cast<const float *>(save_invstd->DataPtr()),
      static_cast<float *>(grad_weight->DataPtr()),
      static_cast<float *>(grad_bias->DataPtr()), a_coeff_ptr, b_coeff_ptr,
      c_coeff_ptr, N, C, plane, split_n, training);

  const dim3 apply_grid = Grid2D(C, N);
  const int apply_threads = PlaneThreads(plane);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      act_dtype,
      [=]<typename T>() {
        BnApplyBackward2DKernel<T><<<apply_grid, apply_threads, 0, stream>>>(
            static_cast<const T *>(gout->DataPtr()),
            static_cast<const T *>(input->DataPtr()),
            static_cast<const float *>(save_mean->DataPtr()), a_coeff_ptr,
            b_coeff_ptr, c_coeff_ptr, static_cast<T *>(grad_input->DataPtr()),
            N, C, plane, training);
      },
      "CUDA BatchNorm2dBackwardApply");

  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_VISION_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_VISION_KERNEL(ReluForward)
REGISTER_CUDA_VISION_KERNEL(ReluBackward)
REGISTER_CUDA_VISION_KERNEL(Relu6Forward)
REGISTER_CUDA_VISION_KERNEL(Relu6Backward)
REGISTER_CUDA_VISION_KERNEL(MaxPool2dForward)
REGISTER_CUDA_VISION_KERNEL(MaxPool2dBackward)
REGISTER_CUDA_VISION_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CUDA_VISION_KERNEL(AdaptiveAvgPool2dBackward)
REGISTER_CUDA_VISION_KERNEL(Conv2dForward)
REGISTER_CUDA_VISION_KERNEL(Conv2dBackwardInput)
REGISTER_CUDA_VISION_KERNEL(Conv2dBackwardWeight)
REGISTER_CUDA_VISION_KERNEL(Conv2dBackwardBias)
REGISTER_CUDA_VISION_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_VISION_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CUDA_VISION_KERNEL
