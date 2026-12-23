#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#ifdef USE_CUDNN_VISION
#include "infini_train/include/common/cuda/common_cuda.h"

#include "infini_train/src/core/runtime/cuda/vision_cudnn.h"
#endif
#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {

namespace {

// Default upper bound on temporary conv workspace bytes per batch chunk
// (32 MiB keeps Winograd/packed buffers L2-resident on modern GPUs).
constexpr int64_t kDefaultWorkspaceChunkMB = 32;
constexpr int kThreads = 256;

int64_t GetMaxWorkspaceChunkBytes() {
  static const int64_t bytes = []() {
    const char *env = std::getenv("INFINI_CONV2D_WORKSPACE_MB");
    if (env != nullptr && env[0] != '\0') {
      const long long mb = std::atoll(env);
      if (mb > 0 && mb <= 1024) {
        return static_cast<int64_t>(mb) * 1024LL * 1024LL;
      }
    }
    return kDefaultWorkspaceChunkMB * 1024LL * 1024LL;
  }();
  return bytes;
}

enum class Conv2dAlgo {
  kAuto = 0,
  kWinograd = 1,
  kPacked = 2,
  kBatched = 3,
  kNaive = 4,
};

Conv2dAlgo GetConv2dAlgo() {
  static const Conv2dAlgo algo = []() {
    const char *env = std::getenv("INFINI_CONV2D_ALGO");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0) {
      return Conv2dAlgo::kAuto;
    }
    if (std::strcmp(env, "winograd") == 0) {
      return Conv2dAlgo::kWinograd;
    }
    if (std::strcmp(env, "packed") == 0) {
      return Conv2dAlgo::kPacked;
    }
    if (std::strcmp(env, "batched") == 0) {
      return Conv2dAlgo::kBatched;
    }
    if (std::strcmp(env, "naive") == 0) {
      return Conv2dAlgo::kNaive;
    }
    LOG(WARNING) << "Unknown INFINI_CONV2D_ALGO='" << env
                 << "', falling back to auto";
    return Conv2dAlgo::kAuto;
  }();
  return algo;
}

int Log2IfPowerOfTwo(int64_t v) {
  if (v <= 0 || (v & (v - 1)) != 0) {
    return -1;
  }
  int shift = 0;
  while ((int64_t{1} << shift) < v) {
    ++shift;
  }
  return shift;
}

bool AllowBwdWeightSplitK() {
  static const bool enabled = []() {
    const char *env = std::getenv("INFINI_CONV2D_BWDW_SPLITK");
    if (env != nullptr &&
        (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
         std::strcmp(env, "OFF") == 0)) {
      return false;
    }
    return true;
  }();
  return enabled;
}

int ChooseBwdWeightSplitK(int64_t m, int64_t n, int64_t k, int64_t base_batches,
                          int64_t max_partial_bytes, int64_t min_k_slice,
                          int64_t elem_bytes) {
  if (!AllowBwdWeightSplitK() || m <= 0 || n <= 0 || k < min_k_slice * 2) {
    return 1;
  }
  const int64_t tiles_m = (m + 63) / 64;
  const int64_t tiles_n = (n + 63) / 64;
  const int64_t cur_blocks = base_batches * tiles_m * tiles_n;
  constexpr int64_t kTargetBlocks = 256;
  if (cur_blocks >= kTargetBlocks) {
    return 1;
  }
  const int64_t bytes_per_slice = base_batches * m * n * elem_bytes;
  if (bytes_per_slice <= 0 || bytes_per_slice * 2 > max_partial_bytes) {
    return 1;
  }
  const int64_t max_splits = std::min<int64_t>({
      (kTargetBlocks + cur_blocks - 1) / cur_blocks,
      k / min_k_slice,
      max_partial_bytes / bytes_per_slice,
      64,
  });
  int split = 1;
  for (int s = 2; s <= static_cast<int>(max_splits); s <<= 1) {
    if (k % s == 0) {
      split = s;
    }
  }
  return split;
}

__global__ void ReduceSplitKFloatKernel(const float *__restrict__ partial,
                                        float *__restrict__ output,
                                        int64_t elems, int split_k) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= elems) {
    return;
  }
  float acc = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    acc += partial[static_cast<int64_t>(s) * elems + idx];
  }
  output[idx] = acc;
}

int64_t ComputeBatchChunkSize(int64_t n, int64_t elems_per_sample,
                              DataType dtype) {
  const int64_t bytes_per_sample =
      elems_per_sample * static_cast<int64_t>(kDataTypeToSize.at(dtype));
  if (bytes_per_sample <= 0) {
    return n;
  }
  const int64_t max_chunk =
      std::max<int64_t>(1, GetMaxWorkspaceChunkBytes() / bytes_per_sample);
  return std::min(n, max_chunk);
}

// Add 1D channel bias to [N, C, H, W] output in-place.
template <typename T>
__global__ void AddBiasNCHWKernel(T *__restrict__ output,
                                  const T *__restrict__ bias, int64_t n,
                                  int64_t c, int64_t hw, int hw_log2,
                                  int c_log2) {
  const int64_t total = n * c * hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t plane = hw_log2 >= 0 ? (idx >> hw_log2) : (idx / hw);
  const int64_t ch =
      c_log2 >= 0 ? (plane & ((int64_t{1} << c_log2) - 1)) : (plane % c);
  output[idx] = common::cuda::Cast<T>(common::cuda::Cast<float>(output[idx]) +
                                      common::cuda::Cast<float>(bias[ch]));
}

// Batched im2col: maps [B, C, in_h, in_w] -> [B, C * kh * kw, out_h * out_w].
template <typename T>
__global__ void Im2ColBatchedKernel(const T *__restrict__ data_im,
                                    T *__restrict__ data_col, int64_t b,
                                    int64_t c, int64_t in_h, int64_t in_w,
                                    int64_t kh, int64_t kw, int64_t stride_h,
                                    int64_t stride_w, int64_t pad_h,
                                    int64_t pad_w, int64_t out_h,
                                    int64_t out_w) {
  const int64_t out_hw = out_h * out_w;
  const int64_t k_total = c * kh * kw;
  const int64_t total = b * k_total * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t sp = idx % out_hw;
  const int64_t tmp1 = idx / out_hw;
  const int64_t k_idx = tmp1 % k_total;
  const int64_t ni = tmp1 / k_total;

  const int64_t oh = sp / out_w;
  const int64_t ow = sp - oh * out_w;
  const int64_t s = k_idx % kw;
  const int64_t tmp2 = k_idx / kw;
  const int64_t r = tmp2 % kh;
  const int64_t ch = tmp2 / kh;

  const int64_t ih = oh * stride_h - pad_h + r;
  const int64_t iw = ow * stride_w - pad_w + s;
  if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
    data_col[idx] = data_im[((ni * c + ch) * in_h + ih) * in_w + iw];
  } else {
    data_col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

// Packed im2col for groups == 1 single-GEMM Forward & BackwardWeight:
// maps [B, C, in_h, in_w] -> [C * kh * kw, B * out_h * out_w].
template <typename T>
__global__ void Im2ColPackedKernel(const T *__restrict__ data_im,
                                   T *__restrict__ data_col, int64_t b,
                                   int64_t c, int64_t in_h, int64_t in_w,
                                   int64_t kh, int64_t kw, int64_t stride_h,
                                   int64_t stride_w, int64_t pad_h,
                                   int64_t pad_w, int64_t out_h, int64_t out_w,
                                   int out_w_log2, int out_hw_log2) {
  const int64_t out_hw = out_h * out_w;
  const int64_t bs = b * out_hw;
  const int64_t k_total = c * kh * kw;
  const int64_t total = k_total * bs;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t k_idx = idx / bs;
  const int64_t col_x = idx - k_idx * bs;
  int64_t ni = 0;
  int64_t sp = 0;
  if (out_hw_log2 >= 0) {
    ni = col_x >> out_hw_log2;
    sp = col_x & ((int64_t{1} << out_hw_log2) - 1);
  } else {
    ni = col_x / out_hw;
    sp = col_x - ni * out_hw;
  }
  int64_t oh = 0;
  int64_t ow = 0;
  if (out_w_log2 >= 0) {
    oh = sp >> out_w_log2;
    ow = sp & ((int64_t{1} << out_w_log2) - 1);
  } else {
    oh = sp / out_w;
    ow = sp - oh * out_w;
  }

  const int64_t s = k_idx % kw;
  const int64_t tmp = k_idx / kw;
  const int64_t r = tmp % kh;
  const int64_t ch = tmp / kh;

  const int64_t ih = oh * stride_h - pad_h + r;
  const int64_t iw = ow * stride_w - pad_w + s;
  if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
    data_col[idx] = data_im[((ni * c + ch) * in_h + ih) * in_w + iw];
  } else {
    data_col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

// Transpose [B, C, S] -> [C, B * S] for single-GEMM NHW-packed paths.
template <typename T>
__global__ void TransposeBCStoCBSKernel(const T *__restrict__ src,
                                        T *__restrict__ dst, int64_t b,
                                        int64_t c, int64_t s, int s_log2,
                                        int c_log2) {
  const int64_t total = b * c * s;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  int64_t tmp = 0;
  int64_t sp = 0;
  if (s_log2 >= 0) {
    tmp = idx >> s_log2;
    sp = idx & ((int64_t{1} << s_log2) - 1);
  } else {
    tmp = idx / s;
    sp = idx - tmp * s;
  }
  int64_t ni = 0;
  int64_t ch = 0;
  if (c_log2 >= 0) {
    ni = tmp >> c_log2;
    ch = tmp & ((int64_t{1} << c_log2) - 1);
  } else {
    ni = tmp / c;
    ch = tmp - ni * c;
  }
  dst[(ch * b + ni) * s + sp] = src[idx];
}

// 128-bit vectorized transpose [B, C, S_vec] -> [C, B * S_vec] for aligned S.
__global__ void TransposeBCStoCBSVec128Kernel(const uint4 *__restrict__ src,
                                              uint4 *__restrict__ dst,
                                              int64_t b, int64_t c,
                                              int64_t s_vec, int s_vec_log2,
                                              int c_log2) {
  const int64_t total = b * c * s_vec;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  int64_t tmp = 0;
  int64_t sp = 0;
  if (s_vec_log2 >= 0) {
    tmp = idx >> s_vec_log2;
    sp = idx & ((int64_t{1} << s_vec_log2) - 1);
  } else {
    tmp = idx / s_vec;
    sp = idx - tmp * s_vec;
  }
  int64_t ni = 0;
  int64_t ch = 0;
  if (c_log2 >= 0) {
    ni = tmp >> c_log2;
    ch = tmp & ((int64_t{1} << c_log2) - 1);
  } else {
    ni = tmp / c;
    ch = tmp - ni * c;
  }
  dst[(ch * b + ni) * s_vec + sp] = src[idx];
}

template <typename T>
void LaunchTransposeBCStoCBS(const T *src, T *dst, int64_t b, int64_t c,
                             int64_t s, int s_log2, int c_log2,
                             cudaStream_t stream) {
  constexpr int64_t kVecElems = static_cast<int64_t>(sizeof(uint4) / sizeof(T));
  const bool aligned = (s % kVecElems == 0) &&
                       ((reinterpret_cast<uintptr_t>(src) & 15U) == 0U) &&
                       ((reinterpret_cast<uintptr_t>(dst) & 15U) == 0U);
  if (aligned) {
    const int64_t s_vec = s / kVecElems;
    const int s_vec_log2 = Log2IfPowerOfTwo(s_vec);
    const int64_t total_vec = b * c * s_vec;
    const int blocks = static_cast<int>((total_vec + kThreads - 1) / kThreads);
    TransposeBCStoCBSVec128Kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint4 *>(dst), b,
        c, s_vec, s_vec_log2, c_log2);
    return;
  }
  const int blocks = static_cast<int>((b * c * s + kThreads - 1) / kThreads);
  TransposeBCStoCBSKernel<<<blocks, kThreads, 0, stream>>>(src, dst, b, c, s,
                                                           s_log2, c_log2);
}

// 128-bit vectorized unpack [C, B * S_vec] -> [B, C, S_vec] (no bias).
__global__ void UnpackCBStoBCSVec128Kernel(const uint4 *__restrict__ src,
                                           uint4 *__restrict__ dst, int64_t b,
                                           int64_t c, int64_t s_vec,
                                           int s_vec_log2, int c_log2) {
  const int64_t total = b * c * s_vec;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  int64_t tmp = 0;
  int64_t sp = 0;
  if (s_vec_log2 >= 0) {
    tmp = idx >> s_vec_log2;
    sp = idx & ((int64_t{1} << s_vec_log2) - 1);
  } else {
    tmp = idx / s_vec;
    sp = idx - tmp * s_vec;
  }
  int64_t ni = 0;
  int64_t ch = 0;
  if (c_log2 >= 0) {
    ni = tmp >> c_log2;
    ch = tmp & ((int64_t{1} << c_log2) - 1);
  } else {
    ni = tmp / c;
    ch = tmp - ni * c;
  }
  dst[idx] = src[(ch * b + ni) * s_vec + sp];
}

// Unpack [C, B * S] -> [B, C, S] with optional fused channel bias add.
template <typename T>
__global__ void UnpackCBStoBCSKernel(const T *__restrict__ src,
                                     const T *__restrict__ bias,
                                     T *__restrict__ dst, int64_t b, int64_t c,
                                     int64_t s, int s_log2, int c_log2) {
  const int64_t total = b * c * s;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  int64_t tmp = 0;
  int64_t sp = 0;
  if (s_log2 >= 0) {
    tmp = idx >> s_log2;
    sp = idx & ((int64_t{1} << s_log2) - 1);
  } else {
    tmp = idx / s;
    sp = idx - tmp * s;
  }
  int64_t ni = 0;
  int64_t ch = 0;
  if (c_log2 >= 0) {
    ni = tmp >> c_log2;
    ch = tmp & ((int64_t{1} << c_log2) - 1);
  } else {
    ni = tmp / c;
    ch = tmp - ni * c;
  }
  const T val = src[(ch * b + ni) * s + sp];
  if (bias != nullptr) {
    dst[idx] = common::cuda::Cast<T>(common::cuda::Cast<float>(val) +
                                     common::cuda::Cast<float>(bias[ch]));
  } else {
    dst[idx] = val;
  }
}

template <typename T>
void LaunchUnpackCBStoBCS(const T *src, const T *bias, T *dst, int64_t b,
                          int64_t c, int64_t s, int s_log2, int c_log2,
                          cudaStream_t stream) {
  constexpr int64_t kVecElems = static_cast<int64_t>(sizeof(uint4) / sizeof(T));
  const bool aligned = (bias == nullptr) && (s % kVecElems == 0) &&
                       ((reinterpret_cast<uintptr_t>(src) & 15U) == 0U) &&
                       ((reinterpret_cast<uintptr_t>(dst) & 15U) == 0U);
  if (aligned) {
    const int64_t s_vec = s / kVecElems;
    const int s_vec_log2 = Log2IfPowerOfTwo(s_vec);
    const int64_t total_vec = b * c * s_vec;
    const int blocks = static_cast<int>((total_vec + kThreads - 1) / kThreads);
    UnpackCBStoBCSVec128Kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint4 *>(dst), b,
        c, s_vec, s_vec_log2, c_log2);
    return;
  }
  const int blocks = static_cast<int>((b * c * s + kThreads - 1) / kThreads);
  UnpackCBStoBCSKernel<<<blocks, kThreads, 0, stream>>>(src, bias, dst, b, c, s,
                                                        s_log2, c_log2);
}

// Specialized parity-unrolled packed col2im for 3x3 stride=2 pad=1:
// each input pixel touches only 1, 2, or 4 output taps with zero divisions.
template <typename T>
__global__ void Col2ImPacked3x3S2P1Kernel(const T *__restrict__ data_col,
                                          T *__restrict__ data_im, int64_t b,
                                          int64_t c, int64_t in_h, int64_t in_w,
                                          int64_t out_h, int64_t out_w,
                                          int in_w_log2, int in_h_log2,
                                          int c_log2) {
  const int64_t total = b * c * in_h * in_w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  int64_t tmp1 = 0;
  int64_t iw = 0;
  if (in_w_log2 >= 0) {
    tmp1 = idx >> in_w_log2;
    iw = idx & ((int64_t{1} << in_w_log2) - 1);
  } else {
    tmp1 = idx / in_w;
    iw = idx - tmp1 * in_w;
  }
  int64_t tmp2 = 0;
  int64_t ih = 0;
  if (in_h_log2 >= 0) {
    tmp2 = tmp1 >> in_h_log2;
    ih = tmp1 & ((int64_t{1} << in_h_log2) - 1);
  } else {
    tmp2 = tmp1 / in_h;
    ih = tmp1 - tmp2 * in_h;
  }
  int64_t ni = 0;
  int64_t ch = 0;
  if (c_log2 >= 0) {
    ni = tmp2 >> c_log2;
    ch = tmp2 & ((int64_t{1} << c_log2) - 1);
  } else {
    ni = tmp2 / c;
    ch = tmp2 - ni * c;
  }

  const int64_t out_hw = out_h * out_w;
  const int64_t bs = b * out_hw;
  const int64_t n_base = ni * out_hw;
  const int64_t ch_row_base = ch * 9;
  const int64_t oh0 = ih >> 1;
  const int64_t ow0 = iw >> 1;

  float acc = 0.0f;
  if ((ih & 1) == 0) {
    if (oh0 < out_h) {
      const int64_t col_h = n_base + oh0 * out_w;
      if ((iw & 1) == 0) {
        if (ow0 < out_w) {
          acc = common::cuda::Cast<float>(
              data_col[(ch_row_base + 4) * bs + col_h + ow0]);
        }
      } else {
        if (ow0 < out_w) {
          acc += common::cuda::Cast<float>(
              data_col[(ch_row_base + 5) * bs + col_h + ow0]);
        }
        if (ow0 + 1 < out_w) {
          acc += common::cuda::Cast<float>(
              data_col[(ch_row_base + 3) * bs + col_h + ow0 + 1]);
        }
      }
    }
  } else {
    if ((iw & 1) == 0) {
      if (ow0 < out_w) {
        if (oh0 < out_h) {
          acc += common::cuda::Cast<float>(
              data_col[(ch_row_base + 7) * bs + n_base + oh0 * out_w + ow0]);
        }
        if (oh0 + 1 < out_h) {
          acc += common::cuda::Cast<float>(
              data_col[(ch_row_base + 1) * bs + n_base + (oh0 + 1) * out_w +
                       ow0]);
        }
      }
    } else {
      if (oh0 < out_h) {
        const int64_t col_h0 = n_base + oh0 * out_w;
        if (ow0 < out_w) {
          acc += common::cuda::Cast<float>(
              data_col[(ch_row_base + 8) * bs + col_h0 + ow0]);
        }
        if (ow0 + 1 < out_w) {
          acc += common::cuda::Cast<float>(
              data_col[(ch_row_base + 6) * bs + col_h0 + ow0 + 1]);
        }
      }
      if (oh0 + 1 < out_h) {
        const int64_t col_h1 = n_base + (oh0 + 1) * out_w;
        if (ow0 < out_w) {
          acc += common::cuda::Cast<float>(
              data_col[(ch_row_base + 2) * bs + col_h1 + ow0]);
        }
        if (ow0 + 1 < out_w) {
          acc += common::cuda::Cast<float>(
              data_col[(ch_row_base + 0) * bs + col_h1 + ow0 + 1]);
        }
      }
    }
  }
  data_im[idx] = common::cuda::Cast<T>(acc);
}

// Gather-style atomic-free packed col2im:
// maps [C * kh * kw, B * out_h * out_w] -> [B, C, in_h, in_w].
template <typename T>
__global__ void Col2ImPackedKernel(const T *__restrict__ data_col,
                                   T *__restrict__ data_im, int64_t b,
                                   int64_t c, int64_t in_h, int64_t in_w,
                                   int64_t kh, int64_t kw, int64_t stride_h,
                                   int64_t stride_w, int64_t pad_h,
                                   int64_t pad_w, int64_t out_h, int64_t out_w,
                                   int in_w_log2, int in_h_log2, int c_log2) {
  const int64_t total = b * c * in_h * in_w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  int64_t tmp1 = 0;
  int64_t iw = 0;
  if (in_w_log2 >= 0) {
    tmp1 = idx >> in_w_log2;
    iw = idx & ((int64_t{1} << in_w_log2) - 1);
  } else {
    tmp1 = idx / in_w;
    iw = idx - tmp1 * in_w;
  }
  int64_t tmp2 = 0;
  int64_t ih = 0;
  if (in_h_log2 >= 0) {
    tmp2 = tmp1 >> in_h_log2;
    ih = tmp1 & ((int64_t{1} << in_h_log2) - 1);
  } else {
    tmp2 = tmp1 / in_h;
    ih = tmp1 - tmp2 * in_h;
  }
  int64_t ni = 0;
  int64_t ch = 0;
  if (c_log2 >= 0) {
    ni = tmp2 >> c_log2;
    ch = tmp2 & ((int64_t{1} << c_log2) - 1);
  } else {
    ni = tmp2 / c;
    ch = tmp2 - ni * c;
  }

  const int64_t out_hw = out_h * out_w;
  const int64_t bs = b * out_hw;
  const int64_t n_base = ni * out_hw;

  const int64_t h_p = ih + pad_h;
  const int64_t w_p = iw + pad_w;
  const int64_t oh_start = (h_p < kh) ? 0 : (h_p - kh) / stride_h + 1;
  const int64_t oh_end_raw = h_p / stride_h + 1;
  const int64_t oh_end = oh_end_raw < out_h ? oh_end_raw : out_h;

  const int64_t ow_start = (w_p < kw) ? 0 : (w_p - kw) / stride_w + 1;
  const int64_t ow_end_raw = w_p / stride_w + 1;
  const int64_t ow_end = ow_end_raw < out_w ? ow_end_raw : out_w;

  float acc = 0.0f;
  for (int64_t oh = oh_start; oh < oh_end; ++oh) {
    const int64_t r = h_p - oh * stride_h;
    const int64_t row_prefix = (ch * kh + r) * kw;
    const int64_t col_h_base = n_base + oh * out_w;
    for (int64_t ow = ow_start; ow < ow_end; ++ow) {
      const int64_t s = w_p - ow * stride_w;
      const int64_t col_row = row_prefix + s;
      acc +=
          common::cuda::Cast<float>(data_col[col_row * bs + col_h_base + ow]);
    }
  }
  data_im[idx] = common::cuda::Cast<T>(acc);
}

// Gather-style atomic-free batched col2im:
// maps [B, C * kh * kw, out_h * out_w] -> [B, C, in_h, in_w].
template <typename T>
__global__ void Col2ImBatchedKernel(const T *__restrict__ data_col,
                                    T *__restrict__ data_im, int64_t b,
                                    int64_t c, int64_t in_h, int64_t in_w,
                                    int64_t kh, int64_t kw, int64_t stride_h,
                                    int64_t stride_w, int64_t pad_h,
                                    int64_t pad_w, int64_t out_h,
                                    int64_t out_w) {
  const int64_t total = b * c * in_h * in_w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t iw = idx % in_w;
  const int64_t tmp1 = idx / in_w;
  const int64_t ih = tmp1 % in_h;
  const int64_t tmp2 = tmp1 / in_h;
  const int64_t ch = tmp2 % c;
  const int64_t ni = tmp2 / c;

  const int64_t out_hw = out_h * out_w;
  const int64_t k_total = c * kh * kw;
  const T *col_n = data_col + ni * k_total * out_hw;

  const int64_t h_p = ih + pad_h;
  const int64_t w_p = iw + pad_w;
  const int64_t oh_start = (h_p < kh) ? 0 : (h_p - kh) / stride_h + 1;
  const int64_t oh_end_raw = h_p / stride_h + 1;
  const int64_t oh_end = oh_end_raw < out_h ? oh_end_raw : out_h;

  const int64_t ow_start = (w_p < kw) ? 0 : (w_p - kw) / stride_w + 1;
  const int64_t ow_end_raw = w_p / stride_w + 1;
  const int64_t ow_end = ow_end_raw < out_w ? ow_end_raw : out_w;

  float acc = 0.0f;
  for (int64_t oh = oh_start; oh < oh_end; ++oh) {
    const int64_t r = h_p - oh * stride_h;
    for (int64_t ow = ow_start; ow < ow_end; ++ow) {
      const int64_t s = w_p - ow * stride_w;
      const int64_t col_row = (ch * kh + r) * kw + s;
      acc +=
          common::cuda::Cast<float>(col_n[col_row * out_hw + oh * out_w + ow]);
    }
  }
  data_im[idx] = common::cuda::Cast<T>(acc);
}

// ============================================================================
// Winograd F(2x2, 3x3) kernels for 3x3 stride=1 padding=1 groups=1
// Forward & BackwardInput (2.25x FLOP reduction, FP32 transform accumulation).
// ============================================================================

// Filter transform U = G * g * G^T.
// When kForBackwardInput is false:
//   reads W[oc, ic, r, s] -> writes U[p, oc, ic] for p in [0, 16).
// When kForBackwardInput is true:
//   reads rot180(W)[oc, ic, 2-r, 2-s] -> writes U[p, ic, oc] for p in [0, 16).
template <typename T, bool kForBackwardInput>
__global__ void WinogradF2x3FilterTransformKernel(const T *__restrict__ weight,
                                                  T *__restrict__ u_buf,
                                                  int64_t out_c, int64_t in_c) {
  const int64_t total = out_c * in_c;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  // Traverse in output-coalesced order so all 16 plane writes to u_buf are
  // contiguous across the warp for both forward and backward-input transforms.
  const int64_t oc = kForBackwardInput ? (idx % out_c) : (idx / in_c);
  const int64_t ic = kForBackwardInput ? (idx / out_c) : (idx - oc * in_c);
  const T *w_ptr = weight + (oc * in_c + ic) * 9;

  float g[3][3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      const int wr = kForBackwardInput ? (2 - r) : r;
      const int ws = kForBackwardInput ? (2 - s) : s;
      g[r][s] = common::cuda::Cast<float>(w_ptr[wr * 3 + ws]);
    }
  }

  // t = G * g (4x3)
  float t[4][3];
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    t[0][s] = g[0][s];
    t[1][s] = 0.5f * (g[0][s] + g[1][s] + g[2][s]);
    t[2][s] = 0.5f * (g[0][s] - g[1][s] + g[2][s]);
    t[3][s] = g[2][s];
  }

  // U = t * G^T (4x4)
  float u[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    u[i][0] = t[i][0];
    u[i][1] = 0.5f * (t[i][0] + t[i][1] + t[i][2]);
    u[i][2] = 0.5f * (t[i][0] - t[i][1] + t[i][2]);
    u[i][3] = t[i][2];
  }

  const int64_t plane_stride = total;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = i * 4 + j;
      u_buf[static_cast<int64_t>(p) * plane_stride + idx] =
          common::cuda::Cast<T>(u[i][j]);
    }
  }
}

// Input transform V = B^T * d * B.
// Maps [B, C, H, W] -> V[16, C, B * tiles_h * tiles_w] with coalesced writes
// along the tile dimension and shift/mask decoding for power-of-two shapes.
template <typename T>
__global__ void WinogradF2x3InputTransformKernel(
    const T *__restrict__ input, T *__restrict__ v_buf, int64_t b, int64_t c,
    int64_t h, int64_t w, int64_t tiles_h, int64_t tiles_w, int tiles_w_log2,
    int tiles_hw_log2, int p_total_log2, int split_k = 1,
    int k_slice_log2 = -1) {
  const int64_t tiles_hw = tiles_h * tiles_w;
  const int64_t p_total = b * tiles_hw;
  const int64_t total = c * p_total;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  int64_t ch = 0;
  int64_t tile_idx = 0;
  if (p_total_log2 >= 0) {
    ch = idx >> p_total_log2;
    tile_idx = idx & ((int64_t{1} << p_total_log2) - 1);
  } else {
    ch = idx / p_total;
    tile_idx = idx - ch * p_total;
  }
  int64_t ni = 0;
  int64_t t_rem = 0;
  if (tiles_hw_log2 >= 0) {
    ni = tile_idx >> tiles_hw_log2;
    t_rem = tile_idx & ((int64_t{1} << tiles_hw_log2) - 1);
  } else {
    ni = tile_idx / tiles_hw;
    t_rem = tile_idx - ni * tiles_hw;
  }
  int64_t ty = 0;
  int64_t tx = 0;
  if (tiles_w_log2 >= 0) {
    ty = t_rem >> tiles_w_log2;
    tx = t_rem & ((int64_t{1} << tiles_w_log2) - 1);
  } else {
    ty = t_rem / tiles_w;
    tx = t_rem - ty * tiles_w;
  }

  const int64_t ih0 = ty * 2 - 1;
  const int64_t iw0 = tx * 2 - 1;
  const T *x_plane = input + (ni * c + ch) * h * w;

  float d[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int64_t ih = ih0 + i;
    const bool h_valid = (ih >= 0 && ih < h);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int64_t iw = iw0 + j;
      if (h_valid && iw >= 0 && iw < w) {
        d[i][j] = common::cuda::Cast<float>(x_plane[ih * w + iw]);
      } else {
        d[i][j] = 0.0f;
      }
    }
  }

  // t = B^T * d
  float t[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    t[0][j] = d[0][j] - d[2][j];
    t[1][j] = d[1][j] + d[2][j];
    t[2][j] = d[2][j] - d[1][j];
    t[3][j] = d[1][j] - d[3][j];
  }

  // V = t * B
  float v[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i][0] = t[i][0] - t[i][2];
    v[i][1] = t[i][1] + t[i][2];
    v[i][2] = t[i][2] - t[i][1];
    v[i][3] = t[i][1] - t[i][3];
  }

  int64_t dst_base = idx;
  int64_t plane_stride = total;
  if (split_k > 1) {
    const int64_t k_slice = p_total / split_k;
    int64_t split_id = 0;
    int64_t local_t = 0;
    if (k_slice_log2 >= 0) {
      split_id = tile_idx >> k_slice_log2;
      local_t = tile_idx & ((int64_t{1} << k_slice_log2) - 1);
    } else {
      split_id = tile_idx / k_slice;
      local_t = tile_idx - split_id * k_slice;
    }
    plane_stride = c * k_slice;
    dst_base = split_id * 16 * plane_stride + ch * k_slice + local_t;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = i * 4 + j;
      v_buf[dst_base + static_cast<int64_t>(p) * plane_stride] =
          common::cuda::Cast<T>(v[i][j]);
    }
  }
}

// Output inverse transform Y = A^T * M * A (+ optional bias).
// Maps M[16, C_out, B * tiles_h * tiles_w] -> [B, C_out, H, W].
template <typename T>
__global__ void WinogradF2x3OutputTransformKernel(
    const T *__restrict__ m_buf, const T *__restrict__ bias,
    T *__restrict__ output, int64_t b, int64_t out_c, int64_t h, int64_t w,
    int64_t tiles_h, int64_t tiles_w, int tiles_w_log2, int tiles_hw_log2,
    int p_total_log2) {
  const int64_t tiles_hw = tiles_h * tiles_w;
  const int64_t p_total = b * tiles_hw;
  const int64_t total = out_c * p_total;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  int64_t oc = 0;
  int64_t tile_idx = 0;
  if (p_total_log2 >= 0) {
    oc = idx >> p_total_log2;
    tile_idx = idx & ((int64_t{1} << p_total_log2) - 1);
  } else {
    oc = idx / p_total;
    tile_idx = idx - oc * p_total;
  }
  int64_t ni = 0;
  int64_t t_rem = 0;
  if (tiles_hw_log2 >= 0) {
    ni = tile_idx >> tiles_hw_log2;
    t_rem = tile_idx & ((int64_t{1} << tiles_hw_log2) - 1);
  } else {
    ni = tile_idx / tiles_hw;
    t_rem = tile_idx - ni * tiles_hw;
  }
  int64_t ty = 0;
  int64_t tx = 0;
  if (tiles_w_log2 >= 0) {
    ty = t_rem >> tiles_w_log2;
    tx = t_rem & ((int64_t{1} << tiles_w_log2) - 1);
  } else {
    ty = t_rem / tiles_w;
    tx = t_rem - ty * tiles_w;
  }

  const int64_t plane_stride = total;
  float m[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = i * 4 + j;
      m[i][j] = common::cuda::Cast<float>(
          m_buf[static_cast<int64_t>(p) * plane_stride + idx]);
    }
  }

  // t = A^T * m (2x4)
  float t[2][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    t[0][j] = m[0][j] + m[1][j] + m[2][j];
    t[1][j] = m[1][j] - m[2][j] - m[3][j];
  }

  // y = t * A (2x2)
  const float b_val =
      bias != nullptr ? common::cuda::Cast<float>(bias[oc]) : 0.0f;
  const float y00 = t[0][0] + t[0][1] + t[0][2] + b_val;
  const float y01 = t[0][1] - t[0][2] - t[0][3] + b_val;
  const float y10 = t[1][0] + t[1][1] + t[1][2] + b_val;
  const float y11 = t[1][1] - t[1][2] - t[1][3] + b_val;

  T *y_plane = output + (ni * out_c + oc) * h * w;
  const int64_t oh0 = ty * 2;
  const int64_t ow0 = tx * 2;
  if (oh0 < h && ow0 < w) {
    y_plane[oh0 * w + ow0] = common::cuda::Cast<T>(y00);
  }
  if (oh0 < h && (ow0 + 1) < w) {
    y_plane[oh0 * w + ow0 + 1] = common::cuda::Cast<T>(y01);
  }
  if ((oh0 + 1) < h && ow0 < w) {
    y_plane[(oh0 + 1) * w + ow0] = common::cuda::Cast<T>(y10);
  }
  if ((oh0 + 1) < h && (ow0 + 1) < w) {
    y_plane[(oh0 + 1) * w + ow0 + 1] = common::cuda::Cast<T>(y11);
  }
}

// Grad-output transform E = A * dY * A^T for Winograd F(2x2, 3x3)
// BackwardWeight. Maps dY[B, C_out, H, W] -> E[16, C_out, B * tiles_h *
// tiles_w]. Out-of-bounds pixels (odd H/W) are zero-padded for exact adjoint.
template <typename T>
__global__ void WinogradF2x3GradOutputTransformKernel(
    const T *__restrict__ grad_output, T *__restrict__ e_buf, int64_t b,
    int64_t out_c, int64_t h, int64_t w, int64_t tiles_h, int64_t tiles_w,
    int tiles_w_log2, int tiles_hw_log2, int p_total_log2, int split_k = 1,
    int k_slice_log2 = -1) {
  const int64_t tiles_hw = tiles_h * tiles_w;
  const int64_t p_total = b * tiles_hw;
  const int64_t total = out_c * p_total;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  int64_t oc = 0;
  int64_t tile_idx = 0;
  if (p_total_log2 >= 0) {
    oc = idx >> p_total_log2;
    tile_idx = idx & ((int64_t{1} << p_total_log2) - 1);
  } else {
    oc = idx / p_total;
    tile_idx = idx - oc * p_total;
  }
  int64_t ni = 0;
  int64_t t_rem = 0;
  if (tiles_hw_log2 >= 0) {
    ni = tile_idx >> tiles_hw_log2;
    t_rem = tile_idx & ((int64_t{1} << tiles_hw_log2) - 1);
  } else {
    ni = tile_idx / tiles_hw;
    t_rem = tile_idx - ni * tiles_hw;
  }
  int64_t ty = 0;
  int64_t tx = 0;
  if (tiles_w_log2 >= 0) {
    ty = t_rem >> tiles_w_log2;
    tx = t_rem & ((int64_t{1} << tiles_w_log2) - 1);
  } else {
    ty = t_rem / tiles_w;
    tx = t_rem - ty * tiles_w;
  }

  const int64_t oh0 = ty * 2;
  const int64_t ow0 = tx * 2;
  const T *dy_plane = grad_output + (ni * out_c + oc) * h * w;

  const float dy00 = (oh0 < h && ow0 < w)
                         ? common::cuda::Cast<float>(dy_plane[oh0 * w + ow0])
                         : 0.0f;
  const float dy01 =
      (oh0 < h && (ow0 + 1) < w)
          ? common::cuda::Cast<float>(dy_plane[oh0 * w + ow0 + 1])
          : 0.0f;
  const float dy10 =
      ((oh0 + 1) < h && ow0 < w)
          ? common::cuda::Cast<float>(dy_plane[(oh0 + 1) * w + ow0])
          : 0.0f;
  const float dy11 =
      ((oh0 + 1) < h && (ow0 + 1) < w)
          ? common::cuda::Cast<float>(dy_plane[(oh0 + 1) * w + ow0 + 1])
          : 0.0f;

  // t = A * dY (4x2)
  float t[4][2];
  t[0][0] = dy00;
  t[0][1] = dy01;
  t[1][0] = dy00 + dy10;
  t[1][1] = dy01 + dy11;
  t[2][0] = dy00 - dy10;
  t[2][1] = dy01 - dy11;
  t[3][0] = -dy10;
  t[3][1] = -dy11;

  // E = t * A^T (4x4)
  float e[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    e[i][0] = t[i][0];
    e[i][1] = t[i][0] + t[i][1];
    e[i][2] = t[i][0] - t[i][1];
    e[i][3] = -t[i][1];
  }

  int64_t dst_base = idx;
  int64_t plane_stride = total;
  if (split_k > 1) {
    const int64_t k_slice = p_total / split_k;
    int64_t split_id = 0;
    int64_t local_t = 0;
    if (k_slice_log2 >= 0) {
      split_id = tile_idx >> k_slice_log2;
      local_t = tile_idx & ((int64_t{1} << k_slice_log2) - 1);
    } else {
      split_id = tile_idx / k_slice;
      local_t = tile_idx - split_id * k_slice;
    }
    plane_stride = out_c * k_slice;
    dst_base = split_id * 16 * plane_stride + oc * k_slice + local_t;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = i * 4 + j;
      e_buf[dst_base + static_cast<int64_t>(p) * plane_stride] =
          common::cuda::Cast<T>(e[i][j]);
    }
  }
}

// Inverse grad-weight transform dW = G^T * M_dw * G (with optional split-K
// reduction across [split_k, 16, C_out, C_in] partials).
__global__ void WinogradF2x3GradWeightTransformKernel(
    const float *__restrict__ m_dw, float *__restrict__ grad_weight,
    int64_t out_c, int64_t in_c, int split_k = 1) {
  const int64_t total = out_c * in_c;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  float m[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = i * 4 + j;
      float acc = 0.0f;
      for (int s = 0; s < split_k; ++s) {
        acc += m_dw[(static_cast<int64_t>(s) * 16 + p) * total + idx];
      }
      m[i][j] = acc;
    }
  }

  // t = G^T * m (3x4)
  float t[3][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float p = 0.5f * (m[1][j] + m[2][j]);
    const float q = 0.5f * (m[1][j] - m[2][j]);
    t[0][j] = m[0][j] + p;
    t[1][j] = q;
    t[2][j] = p + m[3][j];
  }

  // dw = t * G (3x3)
  float *dst = grad_weight + idx * 9;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const float p = 0.5f * (t[r][1] + t[r][2]);
    const float q = 0.5f * (t[r][1] - t[r][2]);
    dst[r * 3 + 0] = t[r][0] + p;
    dst[r * 3 + 1] = q;
    dst[r * 3 + 2] = p + t[r][3];
  }
}

// ============================================================================
// Shared-Memory Halo-Tiled Depthwise 3x3 Kernels (stride 1 & 2, pad 1)
// ============================================================================

template <typename T, int kStride>
__global__ void Depthwise3x3ForwardTiledKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, T *__restrict__ output, int64_t c, int64_t in_h,
    int64_t in_w, int64_t out_h, int64_t out_w) {
  constexpr int kTile = 16;
  constexpr int kSmemSide = (kTile - 1) * kStride + 3;  // 18 (s=1) or 33 (s=2)

  __shared__ float smem_in[kSmemSide][kSmemSide];
  __shared__ float smem_w[9];

  const int64_t plane = static_cast<int64_t>(blockIdx.x);
  const int64_t ch = plane % c;
  const int64_t tile_x0 = static_cast<int64_t>(blockIdx.y) * kTile;
  const int64_t tile_y0 = static_cast<int64_t>(blockIdx.z) * kTile;

  const int tid = threadIdx.y * kTile + threadIdx.x;
  if (tid < 9) {
    smem_w[tid] = common::cuda::Cast<float>(weight[ch * 9 + tid]);
  }

  const T *x_plane = input + plane * in_h * in_w;
  const int64_t in_y0 = tile_y0 * kStride - 1;
  const int64_t in_x0 = tile_x0 * kStride - 1;
  constexpr int kSmemTotal = kSmemSide * kSmemSide;

  for (int load_idx = tid; load_idx < kSmemTotal; load_idx += kTile * kTile) {
    const int sy = load_idx / kSmemSide;
    const int sx = load_idx - sy * kSmemSide;
    const int64_t ih = in_y0 + sy;
    const int64_t iw = in_x0 + sx;
    if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
      smem_in[sy][sx] = common::cuda::Cast<float>(x_plane[ih * in_w + iw]);
    } else {
      smem_in[sy][sx] = 0.0f;
    }
  }
  __syncthreads();

  const int64_t oh = tile_y0 + threadIdx.y;
  const int64_t ow = tile_x0 + threadIdx.x;
  if (oh >= out_h || ow >= out_w) {
    return;
  }

  const int sy0 = static_cast<int>(threadIdx.y) * kStride;
  const int sx0 = static_cast<int>(threadIdx.x) * kStride;
  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;
  acc = fmaf(smem_in[sy0 + 0][sx0 + 0], smem_w[0], acc);
  acc = fmaf(smem_in[sy0 + 0][sx0 + 1], smem_w[1], acc);
  acc = fmaf(smem_in[sy0 + 0][sx0 + 2], smem_w[2], acc);
  acc = fmaf(smem_in[sy0 + 1][sx0 + 0], smem_w[3], acc);
  acc = fmaf(smem_in[sy0 + 1][sx0 + 1], smem_w[4], acc);
  acc = fmaf(smem_in[sy0 + 1][sx0 + 2], smem_w[5], acc);
  acc = fmaf(smem_in[sy0 + 2][sx0 + 0], smem_w[6], acc);
  acc = fmaf(smem_in[sy0 + 2][sx0 + 1], smem_w[7], acc);
  acc = fmaf(smem_in[sy0 + 2][sx0 + 2], smem_w[8], acc);

  output[(plane * out_h + oh) * out_w + ow] = common::cuda::Cast<T>(acc);
}

// Multi-plane tiled Depthwise 3x3 Forward for small spatial maps (<=8x8 or
// <=4x4): packs kPlanes (4 or 16) planes per 256-thread block for full warp
// utilization instead of wasting 75%-94% threads in a 16x16 block.
template <typename T, int kStride, int kTile, int kPlanes>
__global__ void Depthwise3x3ForwardSmallTiledKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, T *__restrict__ output, int64_t total_planes,
    int64_t c, int64_t in_h, int64_t in_w, int64_t out_h, int64_t out_w) {
  constexpr int kTileElems = kTile * kTile;
  constexpr int kSmemSide = (kTile - 1) * kStride + 3;
  constexpr int kSmemTotal = kSmemSide * kSmemSide;

  __shared__ float smem_in[kPlanes][kSmemSide][kSmemSide];
  __shared__ float smem_w[kPlanes][9];

  const int p_local = static_cast<int>(threadIdx.y);
  const int t_local = static_cast<int>(threadIdx.x);
  const int64_t plane = static_cast<int64_t>(blockIdx.x) * kPlanes +
                        static_cast<int64_t>(p_local);

  if (plane < total_planes) {
    const int64_t ch = plane % c;
    if (t_local < 9) {
      smem_w[p_local][t_local] =
          common::cuda::Cast<float>(weight[ch * 9 + t_local]);
    }
    const T *x_plane = input + plane * in_h * in_w;
    for (int load_idx = t_local; load_idx < kSmemTotal;
         load_idx += kTileElems) {
      const int sy = load_idx / kSmemSide;
      const int sx = load_idx - sy * kSmemSide;
      const int64_t ih = sy - 1;
      const int64_t iw = sx - 1;
      if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
        smem_in[p_local][sy][sx] =
            common::cuda::Cast<float>(x_plane[ih * in_w + iw]);
      } else {
        smem_in[p_local][sy][sx] = 0.0f;
      }
    }
  }
  __syncthreads();

  if (plane >= total_planes) {
    return;
  }
  const int oh = t_local / kTile;
  const int ow = t_local - oh * kTile;
  if (oh >= out_h || ow >= out_w) {
    return;
  }

  const int64_t ch = plane % c;
  const int sy0 = oh * kStride;
  const int sx0 = ow * kStride;
  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;
  acc = fmaf(smem_in[p_local][sy0 + 0][sx0 + 0], smem_w[p_local][0], acc);
  acc = fmaf(smem_in[p_local][sy0 + 0][sx0 + 1], smem_w[p_local][1], acc);
  acc = fmaf(smem_in[p_local][sy0 + 0][sx0 + 2], smem_w[p_local][2], acc);
  acc = fmaf(smem_in[p_local][sy0 + 1][sx0 + 0], smem_w[p_local][3], acc);
  acc = fmaf(smem_in[p_local][sy0 + 1][sx0 + 1], smem_w[p_local][4], acc);
  acc = fmaf(smem_in[p_local][sy0 + 1][sx0 + 2], smem_w[p_local][5], acc);
  acc = fmaf(smem_in[p_local][sy0 + 2][sx0 + 0], smem_w[p_local][6], acc);
  acc = fmaf(smem_in[p_local][sy0 + 2][sx0 + 1], smem_w[p_local][7], acc);
  acc = fmaf(smem_in[p_local][sy0 + 2][sx0 + 2], smem_w[p_local][8], acc);
  output[(plane * out_h + oh) * out_w + ow] = common::cuda::Cast<T>(acc);
}

// Shared-Memory Halo-Tiled Depthwise 3x3 BackwardInput (stride=1, pad=1).
template <typename T>
__global__ void Depthwise3x3S1BackwardInputTiledKernel(
    const T *__restrict__ weight, const T *__restrict__ grad_output,
    T *__restrict__ grad_input, int64_t c, int64_t h, int64_t w) {
  constexpr int kTile = 16;
  constexpr int kSmemSide = kTile + 2;  // 18

  __shared__ float smem_dy[kSmemSide][kSmemSide];
  __shared__ float smem_w[9];

  const int64_t plane = static_cast<int64_t>(blockIdx.x);
  const int64_t ch = plane % c;
  const int64_t tile_x0 = static_cast<int64_t>(blockIdx.y) * kTile;
  const int64_t tile_y0 = static_cast<int64_t>(blockIdx.z) * kTile;

  const int tid = threadIdx.y * kTile + threadIdx.x;
  if (tid < 9) {
    // Rotate 180 degrees for backward input correlation.
    smem_w[tid] = common::cuda::Cast<float>(weight[ch * 9 + (8 - tid)]);
  }

  const T *dy_plane = grad_output + plane * h * w;
  const int64_t y0 = tile_y0 - 1;
  const int64_t x0 = tile_x0 - 1;
  constexpr int kSmemTotal = kSmemSide * kSmemSide;

  for (int load_idx = tid; load_idx < kSmemTotal; load_idx += kTile * kTile) {
    const int sy = load_idx / kSmemSide;
    const int sx = load_idx - sy * kSmemSide;
    const int64_t oh = y0 + sy;
    const int64_t ow = x0 + sx;
    if (oh >= 0 && oh < h && ow >= 0 && ow < w) {
      smem_dy[sy][sx] = common::cuda::Cast<float>(dy_plane[oh * w + ow]);
    } else {
      smem_dy[sy][sx] = 0.0f;
    }
  }
  __syncthreads();

  const int64_t ih = tile_y0 + threadIdx.y;
  const int64_t iw = tile_x0 + threadIdx.x;
  if (ih >= h || iw >= w) {
    return;
  }

  const int sy0 = static_cast<int>(threadIdx.y);
  const int sx0 = static_cast<int>(threadIdx.x);
  float acc = 0.0f;
  // Accumulate in filter order, despite the rotated input traversal.
  acc = fmaf(smem_dy[sy0 + 2][sx0 + 2], smem_w[8], acc);
  acc = fmaf(smem_dy[sy0 + 2][sx0 + 1], smem_w[7], acc);
  acc = fmaf(smem_dy[sy0 + 2][sx0 + 0], smem_w[6], acc);
  acc = fmaf(smem_dy[sy0 + 1][sx0 + 2], smem_w[5], acc);
  acc = fmaf(smem_dy[sy0 + 1][sx0 + 1], smem_w[4], acc);
  acc = fmaf(smem_dy[sy0 + 1][sx0 + 0], smem_w[3], acc);
  acc = fmaf(smem_dy[sy0 + 0][sx0 + 2], smem_w[2], acc);
  acc = fmaf(smem_dy[sy0 + 0][sx0 + 1], smem_w[1], acc);
  acc = fmaf(smem_dy[sy0 + 0][sx0 + 0], smem_w[0], acc);

  grad_input[(plane * h + ih) * w + iw] = common::cuda::Cast<T>(acc);
}

// Multi-plane tiled Depthwise 3x3 BackwardInput (stride=1, pad=1) for <=8x8 /
// <=4x4 spatial maps.
template <typename T, int kTile, int kPlanes>
__global__ void Depthwise3x3S1BackwardInputSmallTiledKernel(
    const T *__restrict__ weight, const T *__restrict__ grad_output,
    T *__restrict__ grad_input, int64_t total_planes, int64_t c, int64_t h,
    int64_t w) {
  constexpr int kTileElems = kTile * kTile;
  constexpr int kSmemSide = kTile + 2;
  constexpr int kSmemTotal = kSmemSide * kSmemSide;

  __shared__ float smem_dy[kPlanes][kSmemSide][kSmemSide];
  __shared__ float smem_w[kPlanes][9];

  const int p_local = static_cast<int>(threadIdx.y);
  const int t_local = static_cast<int>(threadIdx.x);
  const int64_t plane = static_cast<int64_t>(blockIdx.x) * kPlanes +
                        static_cast<int64_t>(p_local);

  if (plane < total_planes) {
    const int64_t ch = plane % c;
    if (t_local < 9) {
      smem_w[p_local][t_local] =
          common::cuda::Cast<float>(weight[ch * 9 + (8 - t_local)]);
    }
    const T *dy_plane = grad_output + plane * h * w;
    for (int load_idx = t_local; load_idx < kSmemTotal;
         load_idx += kTileElems) {
      const int sy = load_idx / kSmemSide;
      const int sx = load_idx - sy * kSmemSide;
      const int64_t oh = sy - 1;
      const int64_t ow = sx - 1;
      if (oh >= 0 && oh < h && ow >= 0 && ow < w) {
        smem_dy[p_local][sy][sx] =
            common::cuda::Cast<float>(dy_plane[oh * w + ow]);
      } else {
        smem_dy[p_local][sy][sx] = 0.0f;
      }
    }
  }
  __syncthreads();

  if (plane >= total_planes) {
    return;
  }
  const int ih = t_local / kTile;
  const int iw = t_local - ih * kTile;
  if (ih >= h || iw >= w) {
    return;
  }

  float acc = 0.0f;
  // Accumulate in filter order, despite the rotated input traversal.
  acc = fmaf(smem_dy[p_local][ih + 2][iw + 2], smem_w[p_local][8], acc);
  acc = fmaf(smem_dy[p_local][ih + 2][iw + 1], smem_w[p_local][7], acc);
  acc = fmaf(smem_dy[p_local][ih + 2][iw + 0], smem_w[p_local][6], acc);
  acc = fmaf(smem_dy[p_local][ih + 1][iw + 2], smem_w[p_local][5], acc);
  acc = fmaf(smem_dy[p_local][ih + 1][iw + 1], smem_w[p_local][4], acc);
  acc = fmaf(smem_dy[p_local][ih + 1][iw + 0], smem_w[p_local][3], acc);
  acc = fmaf(smem_dy[p_local][ih + 0][iw + 2], smem_w[p_local][2], acc);
  acc = fmaf(smem_dy[p_local][ih + 0][iw + 1], smem_w[p_local][1], acc);
  acc = fmaf(smem_dy[p_local][ih + 0][iw + 0], smem_w[p_local][0], acc);
  grad_input[(plane * h + ih) * w + iw] = common::cuda::Cast<T>(acc);
}

// Parity-unrolled shared-memory tiled Depthwise 3x3 BackwardInput (stride=2,
// pad=1). Each input pixel evaluates only 1, 2, or 4 FMAs from a compact dy
// tile of side (kTile/2 + 1).
template <typename T, int kTile, int kPlanes>
__global__ void Depthwise3x3S2BackwardInputTiledKernel(
    const T *__restrict__ weight, const T *__restrict__ grad_output,
    T *__restrict__ grad_input, int64_t total_planes, int64_t c, int64_t in_h,
    int64_t in_w, int64_t out_h, int64_t out_w) {
  constexpr int kTileElems = kTile * kTile;
  constexpr int kDySide = (kTile / 2) + 1;
  constexpr int kDyTotal = kDySide * kDySide;

  __shared__ float smem_dy[kPlanes][kDySide][kDySide];
  __shared__ float smem_w[kPlanes][9];

  const int p_local = static_cast<int>(threadIdx.y);
  const int t_local = static_cast<int>(threadIdx.x);
  const int64_t plane = static_cast<int64_t>(blockIdx.x) * kPlanes +
                        static_cast<int64_t>(p_local);
  const int64_t tile_x0 = static_cast<int64_t>(blockIdx.y) * kTile;
  const int64_t tile_y0 = static_cast<int64_t>(blockIdx.z) * kTile;
  const int64_t dy_x0 = tile_x0 >> 1;
  const int64_t dy_y0 = tile_y0 >> 1;

  if (plane < total_planes) {
    const int64_t ch = plane % c;
    if (t_local < 9) {
      smem_w[p_local][t_local] =
          common::cuda::Cast<float>(weight[ch * 9 + t_local]);
    }
    const T *dy_plane = grad_output + plane * out_h * out_w;
    for (int load_idx = t_local; load_idx < kDyTotal; load_idx += kTileElems) {
      const int sy = load_idx / kDySide;
      const int sx = load_idx - sy * kDySide;
      const int64_t oh = dy_y0 + sy;
      const int64_t ow = dy_x0 + sx;
      if (oh < out_h && ow < out_w) {
        smem_dy[p_local][sy][sx] =
            common::cuda::Cast<float>(dy_plane[oh * out_w + ow]);
      } else {
        smem_dy[p_local][sy][sx] = 0.0f;
      }
    }
  }
  __syncthreads();

  if (plane >= total_planes) {
    return;
  }
  const int ly = t_local / kTile;
  const int lx = t_local - ly * kTile;
  const int64_t ih = tile_y0 + ly;
  const int64_t iw = tile_x0 + lx;
  if (ih >= in_h || iw >= in_w) {
    return;
  }

  const int yh = ly >> 1;
  const int xh = lx >> 1;
  float acc = 0.0f;
  if ((ly & 1) == 0) {
    if ((lx & 1) == 0) {
      acc = smem_dy[p_local][yh][xh] * smem_w[p_local][4];
    } else {
      acc = fmaf(smem_dy[p_local][yh][xh], smem_w[p_local][5],
                 smem_dy[p_local][yh][xh + 1] * smem_w[p_local][3]);
    }
  } else {
    if ((lx & 1) == 0) {
      acc = fmaf(smem_dy[p_local][yh][xh], smem_w[p_local][7],
                 smem_dy[p_local][yh + 1][xh] * smem_w[p_local][1]);
    } else {
      // Accumulate in filter order, despite the rotated input traversal.
      acc = fmaf(smem_dy[p_local][yh + 1][xh + 1], smem_w[p_local][0], acc);
      acc = fmaf(smem_dy[p_local][yh + 1][xh], smem_w[p_local][2], acc);
      acc = fmaf(smem_dy[p_local][yh][xh + 1], smem_w[p_local][6], acc);
      acc = fmaf(smem_dy[p_local][yh][xh], smem_w[p_local][8], acc);
    }
  }
  grad_input[(plane * in_h + ih) * in_w + iw] = common::cuda::Cast<T>(acc);
}

// Fused 9-accumulator Halo-Tiled Split-N Depthwise 3x3 BackwardWeight.
// Reads each input and grad_output pixel once instead of 9x, cutting DRAM
// bandwidth ~9x with deterministic 2-pass Split-N reduction.
template <typename TIn, int kStride>
__global__ void Depthwise3x3BackwardWeightTiledKernel(
    const TIn *__restrict__ input, const TIn *__restrict__ grad_output,
    float *__restrict__ partial_grad_weight, int64_t n, int64_t c, int64_t in_h,
    int64_t in_w, int64_t out_h, int64_t out_w, int num_splits) {
  constexpr int kTile = 16;
  constexpr int kSmemSide = (kTile - 1) * kStride + 3;  // 18 (s=1) or 33 (s=2)
  constexpr int kSmemTotal = kSmemSide * kSmemSide;

  __shared__ float smem_in[kSmemSide][kSmemSide];
  __shared__ float warp_sums[8][9];

  const int64_t ch = static_cast<int64_t>(blockIdx.x);
  const int split_id = static_cast<int>(blockIdx.y);
  const int64_t n_per_split = (n + num_splits - 1) / num_splits;
  const int64_t n_begin = static_cast<int64_t>(split_id) * n_per_split;
  const int64_t n_end =
      (n_begin + n_per_split) < n ? (n_begin + n_per_split) : n;

  const int tid =
      static_cast<int>(threadIdx.y) * kTile + static_cast<int>(threadIdx.x);
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int64_t ni = n_begin; ni < n_end; ++ni) {
    const TIn *x_plane = input + (ni * c + ch) * in_hw;
    const TIn *dy_plane = grad_output + (ni * c + ch) * out_hw;
    for (int64_t tile_y0 = 0; tile_y0 < out_h; tile_y0 += kTile) {
      for (int64_t tile_x0 = 0; tile_x0 < out_w; tile_x0 += kTile) {
        const int64_t in_y0 = tile_y0 * kStride - 1;
        const int64_t in_x0 = tile_x0 * kStride - 1;
        for (int load_idx = tid; load_idx < kSmemTotal;
             load_idx += kTile * kTile) {
          const int sy = load_idx / kSmemSide;
          const int sx = load_idx - sy * kSmemSide;
          const int64_t ih = in_y0 + sy;
          const int64_t iw = in_x0 + sx;
          if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
            smem_in[sy][sx] =
                common::cuda::Cast<float>(x_plane[ih * in_w + iw]);
          } else {
            smem_in[sy][sx] = 0.0f;
          }
        }
        __syncthreads();

        const int64_t oh = tile_y0 + threadIdx.y;
        const int64_t ow = tile_x0 + threadIdx.x;
        if (oh < out_h && ow < out_w) {
          const float dy = common::cuda::Cast<float>(dy_plane[oh * out_w + ow]);
          const int sy0 = static_cast<int>(threadIdx.y) * kStride;
          const int sx0 = static_cast<int>(threadIdx.x) * kStride;
          acc[0] = fmaf(dy, smem_in[sy0 + 0][sx0 + 0], acc[0]);
          acc[1] = fmaf(dy, smem_in[sy0 + 0][sx0 + 1], acc[1]);
          acc[2] = fmaf(dy, smem_in[sy0 + 0][sx0 + 2], acc[2]);
          acc[3] = fmaf(dy, smem_in[sy0 + 1][sx0 + 0], acc[3]);
          acc[4] = fmaf(dy, smem_in[sy0 + 1][sx0 + 1], acc[4]);
          acc[5] = fmaf(dy, smem_in[sy0 + 1][sx0 + 2], acc[5]);
          acc[6] = fmaf(dy, smem_in[sy0 + 2][sx0 + 0], acc[6]);
          acc[7] = fmaf(dy, smem_in[sy0 + 2][sx0 + 1], acc[7]);
          acc[8] = fmaf(dy, smem_in[sy0 + 2][sx0 + 2], acc[8]);
        }
        __syncthreads();
      }
    }
  }

  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = acc[k];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane_id == 0) {
      warp_sums[warp_id][k] = v;
    }
  }
  __syncthreads();

  if (tid < 9) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      total += warp_sums[w][tid];
    }
    partial_grad_weight[(ch * num_splits + split_id) * 9 + tid] = total;
  }
}

// Multi-image-per-block Split-N Depthwise 3x3 BackwardWeight for small spatial
// maps (<=8x8 or <=4x4): processes kImgsPerBlock (4 or 16) batch images
// simultaneously per block with 4x-16x fewer barriers and full warp activity.
template <typename TIn, int kStride, int kTile, int kImgsPerBlock>
__global__ void Depthwise3x3BackwardWeightSmallTiledKernel(
    const TIn *__restrict__ input, const TIn *__restrict__ grad_output,
    float *__restrict__ partial_grad_weight, int64_t n, int64_t c, int64_t in_h,
    int64_t in_w, int64_t out_h, int64_t out_w, int num_splits) {
  constexpr int kTileElems = kTile * kTile;
  constexpr int kSmemSide = (kTile - 1) * kStride + 3;
  constexpr int kSmemTotal = kSmemSide * kSmemSide;

  __shared__ float smem_in[kImgsPerBlock][kSmemSide][kSmemSide];
  __shared__ float warp_sums[8][9];

  const int64_t ch = static_cast<int64_t>(blockIdx.x);
  const int split_id = static_cast<int>(blockIdx.y);
  const int64_t n_per_split = (n + num_splits - 1) / num_splits;
  const int64_t n_begin = static_cast<int64_t>(split_id) * n_per_split;
  const int64_t n_end =
      (n_begin + n_per_split) < n ? (n_begin + n_per_split) : n;

  const int img_local = static_cast<int>(threadIdx.y);
  const int t_local = static_cast<int>(threadIdx.x);
  const int tid = img_local * kTileElems + t_local;
  const int oh = t_local / kTile;
  const int ow = t_local - oh * kTile;
  const bool valid_out = (oh < out_h && ow < out_w);
  const int sy0 = oh * kStride;
  const int sx0 = ow * kStride;

  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int64_t ni_base = n_begin; ni_base < n_end; ni_base += kImgsPerBlock) {
    const int64_t ni = ni_base + static_cast<int64_t>(img_local);
    if (ni < n_end) {
      const TIn *x_plane = input + (ni * c + ch) * in_hw;
      for (int load_idx = t_local; load_idx < kSmemTotal;
           load_idx += kTileElems) {
        const int sy = load_idx / kSmemSide;
        const int sx = load_idx - sy * kSmemSide;
        const int64_t ih = sy - 1;
        const int64_t iw = sx - 1;
        if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
          smem_in[img_local][sy][sx] =
              common::cuda::Cast<float>(x_plane[ih * in_w + iw]);
        } else {
          smem_in[img_local][sy][sx] = 0.0f;
        }
      }
    }
    __syncthreads();

    if (ni < n_end && valid_out) {
      const TIn *dy_plane = grad_output + (ni * c + ch) * out_hw;
      const float dy = common::cuda::Cast<float>(dy_plane[oh * out_w + ow]);
      acc[0] = fmaf(dy, smem_in[img_local][sy0 + 0][sx0 + 0], acc[0]);
      acc[1] = fmaf(dy, smem_in[img_local][sy0 + 0][sx0 + 1], acc[1]);
      acc[2] = fmaf(dy, smem_in[img_local][sy0 + 0][sx0 + 2], acc[2]);
      acc[3] = fmaf(dy, smem_in[img_local][sy0 + 1][sx0 + 0], acc[3]);
      acc[4] = fmaf(dy, smem_in[img_local][sy0 + 1][sx0 + 1], acc[4]);
      acc[5] = fmaf(dy, smem_in[img_local][sy0 + 1][sx0 + 2], acc[5]);
      acc[6] = fmaf(dy, smem_in[img_local][sy0 + 2][sx0 + 0], acc[6]);
      acc[7] = fmaf(dy, smem_in[img_local][sy0 + 2][sx0 + 1], acc[7]);
      acc[8] = fmaf(dy, smem_in[img_local][sy0 + 2][sx0 + 2], acc[8]);
    }
    __syncthreads();
  }

  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = acc[k];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane_id == 0) {
      warp_sums[warp_id][k] = v;
    }
  }
  __syncthreads();

  if (tid < 9) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      total += warp_sums[w][tid];
    }
    partial_grad_weight[(ch * num_splits + split_id) * 9 + tid] = total;
  }
}

__global__ void Depthwise3x3BackwardWeightMergeKernel(
    const float *__restrict__ partial_grad_weight,
    float *__restrict__ grad_weight, int64_t c, int num_splits) {
  const int64_t total = c * 9;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ch = idx / 9;
  const int64_t k = idx - ch * 9;
  float sum = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    sum += partial_grad_weight[(ch * num_splits + s) * 9 + k];
  }
  grad_weight[idx] = sum;
}

// General Direct Depthwise Conv2d Forward Kernel (groups == C_in == C_out).
template <typename T>
__global__ void DepthwiseConv2dForwardKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, T *__restrict__ output, int64_t n, int64_t c,
    int64_t in_h, int64_t in_w, int64_t kh, int64_t kw, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t out_h,
    int64_t out_w) {
  const int64_t total = n * c * out_h * out_w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t ow = idx % out_w;
  const int64_t tmp1 = idx / out_w;
  const int64_t oh = tmp1 % out_h;
  const int64_t tmp2 = tmp1 / out_h;
  const int64_t ch = tmp2 % c;
  const int64_t ni = tmp2 / c;

  const T *x_nc = input + (ni * c + ch) * in_h * in_w;
  const T *w_c = weight + ch * kh * kw;

  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;
  for (int64_t r = 0; r < kh; ++r) {
    const int64_t ih = oh * stride_h - pad_h + r;
    if (ih < 0 || ih >= in_h) {
      continue;
    }
    for (int64_t s = 0; s < kw; ++s) {
      const int64_t iw = ow * stride_w - pad_w + s;
      if (iw >= 0 && iw < in_w) {
        acc = fmaf(common::cuda::Cast<float>(x_nc[ih * in_w + iw]),
                   common::cuda::Cast<float>(w_c[r * kw + s]), acc);
      }
    }
  }
  output[idx] = common::cuda::Cast<T>(acc);
}

// General Atomic-Free Direct Depthwise Conv2d BackwardInput Kernel.
template <typename T>
__global__ void DepthwiseConv2dBackwardInputKernel(
    const T *__restrict__ weight, const T *__restrict__ grad_output,
    T *__restrict__ grad_input, int64_t n, int64_t c, int64_t in_h,
    int64_t in_w, int64_t kh, int64_t kw, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t out_h, int64_t out_w) {
  const int64_t total = n * c * in_h * in_w;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t iw = idx % in_w;
  const int64_t tmp1 = idx / in_w;
  const int64_t ih = tmp1 % in_h;
  const int64_t tmp2 = tmp1 / in_h;
  const int64_t ch = tmp2 % c;
  const int64_t ni = tmp2 / c;

  const T *dy_nc = grad_output + (ni * c + ch) * out_h * out_w;
  const T *w_c = weight + ch * kh * kw;

  const int64_t h_p = ih + pad_h;
  const int64_t w_p = iw + pad_w;
  const int64_t oh_start = (h_p < kh) ? 0 : (h_p - kh) / stride_h + 1;
  const int64_t oh_end_raw = h_p / stride_h + 1;
  const int64_t oh_end = oh_end_raw < out_h ? oh_end_raw : out_h;

  const int64_t ow_start = (w_p < kw) ? 0 : (w_p - kw) / stride_w + 1;
  const int64_t ow_end_raw = w_p / stride_w + 1;
  const int64_t ow_end = ow_end_raw < out_w ? ow_end_raw : out_w;

  float acc = 0.0f;
  for (int64_t oh = oh_start; oh < oh_end; ++oh) {
    const int64_t r = h_p - oh * stride_h;
    for (int64_t ow = ow_start; ow < ow_end; ++ow) {
      const int64_t s = w_p - ow * stride_w;
      acc = fmaf(common::cuda::Cast<float>(dy_nc[oh * out_w + ow]),
                 common::cuda::Cast<float>(w_c[r * kw + s]), acc);
    }
  }
  grad_input[idx] = common::cuda::Cast<T>(acc);
}

#ifdef USE_CUDNN_VISION
// Keep one spatial reduction per image warp before combining batch partials.
// This order is independent of the spatial tile and needs no atomic updates.
__global__ void Depthwise3x3WeightByImageKernel(const float *input,
                                                const float *dy, float *dw,
                                                int64_t n, int64_t c, int64_t h,
                                                int64_t w, int64_t oh,
                                                int64_t ow, int stride) {
  __shared__ float partial[8];
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int warps = blockDim.x / 32;
  const int ch = blockIdx.x / 9;
  const int r = blockIdx.x % 9 / 3;
  const int s = blockIdx.x % 3;
  float sum = 0.0f;
  for (int64_t i = warp; i < n; i += warps) {
    const int64_t plane = i * c + ch;
    for (int64_t pos = lane; pos < oh * ow; pos += 32) {
      const int64_t y = pos / ow * stride + r - 1;
      const int64_t x = pos % ow * stride + s - 1;
      if (y >= 0 && y < h && x >= 0 && x < w) {
        sum = fmaf(input[(plane * h + y) * w + x], dy[plane * oh * ow + pos],
                   sum);
      }
    }
  }
  for (int delta = 16; delta > 0; delta /= 2) {
    sum += __shfl_down_sync(0xffffffff, sum, delta);
  }
  if (lane == 0) {
    partial[warp] = sum;
  }
  __syncthreads();
  if (warp == 0) {
    sum = lane < warps ? partial[lane] : 0.0f;
    for (int delta = 4; delta > 0; delta /= 2) {
      sum += __shfl_down_sync(0xffffffff, sum, delta);
    }
    if (lane == 0) {
      dw[blockIdx.x] = sum;
    }
  }
}
#endif

// Atomic-Free Depthwise Conv2d BackwardWeight Kernel (BlockReduce + bit-shift).
template <int kBlockSize, typename TIn, typename TOut>
__global__ void DepthwiseConv2dBackwardWeightKernel(
    const TIn *__restrict__ input, const TIn *__restrict__ grad_output,
    TOut *__restrict__ grad_weight, int64_t n, int64_t c, int64_t in_h,
    int64_t in_w, int64_t kh, int64_t kw, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t out_h, int64_t out_w, int out_w_log2,
    int out_hw_log2) {
  using BlockReduce = cub::BlockReduce<float, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t w_idx = blockIdx.x;
  const int64_t s = w_idx % kw;
  const int64_t tmp = w_idx / kw;
  const int64_t r = tmp % kh;
  const int64_t ch = tmp / kh;

  const int64_t out_hw = out_h * out_w;
  const int64_t total_sp = n * out_hw;
  float sum = 0.0f;

  for (int64_t idx = threadIdx.x; idx < total_sp; idx += kBlockSize) {
    int64_t ni = 0;
    int64_t sp = 0;
    if (out_hw_log2 >= 0) {
      ni = idx >> out_hw_log2;
      sp = idx & ((int64_t{1} << out_hw_log2) - 1);
    } else {
      ni = idx / out_hw;
      sp = idx - ni * out_hw;
    }
    int64_t oh = 0;
    int64_t ow = 0;
    if (out_w_log2 >= 0) {
      oh = sp >> out_w_log2;
      ow = sp & ((int64_t{1} << out_w_log2) - 1);
    } else {
      oh = sp / out_w;
      ow = sp - oh * out_w;
    }
    const int64_t ih = oh * stride_h - pad_h + r;
    const int64_t iw = ow * stride_w - pad_w + s;
    if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
      const float dy =
          common::cuda::Cast<float>(grad_output[(ni * c + ch) * out_hw + sp]);
      const float xv = common::cuda::Cast<float>(
          input[((ni * c + ch) * in_h + ih) * in_w + iw]);
      sum = fmaf(dy, xv, sum);
    }
  }

  const float reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    grad_weight[w_idx] = common::cuda::Cast<TOut>(reduced);
  }
}

template <int kBlockSize, typename TIn, typename TOut>
__global__ void Conv2dBackwardBiasKernel(const TIn *__restrict__ grad_output,
                                         TOut *__restrict__ grad_bias,
                                         int64_t n, int64_t out_c,
                                         int64_t out_hw, int out_hw_log2) {
  using BlockReduce = cub::BlockReduce<float, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t ch = blockIdx.x;
  const int64_t total = n * out_hw;
  float sum = 0.0f;
  for (int64_t idx = threadIdx.x; idx < total; idx += kBlockSize) {
    int64_t ni = 0;
    int64_t sp = 0;
    if (out_hw_log2 >= 0) {
      ni = idx >> out_hw_log2;
      sp = idx & ((int64_t{1} << out_hw_log2) - 1);
    } else {
      ni = idx / out_hw;
      sp = idx - ni * out_hw;
    }
    sum +=
        common::cuda::Cast<float>(grad_output[(ni * out_c + ch) * out_hw + sp]);
  }
  const float reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    grad_bias[ch] = common::cuda::Cast<TOut>(reduced);
  }
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t padding_h, int64_t padding_w,
                                      int64_t groups) {
  const auto shape = nn::vision::ValidateConv2dInputs(
      input, weight, bias, stride_h, stride_w, padding_h, padding_w, groups,
      "Conv2dForward");

  const int64_t n = shape.input.n;
  const int64_t in_c = shape.input.c;
  const int64_t in_h = shape.input.h;
  const int64_t in_w = shape.input.w;
  const int64_t out_c = shape.out_channels;
  const int64_t kh = shape.kernel_h;
  const int64_t kw = shape.kernel_w;
  const int64_t out_h = shape.out_h;
  const int64_t out_w = shape.out_w;
  const int64_t in_c_per_g = shape.in_channels_per_group;
  const int64_t out_c_per_g = shape.out_channels_per_group;
  const int64_t out_hw = out_h * out_w;
  const int64_t k_per_g = in_c_per_g * kh * kw;

  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{n, out_c, out_h, out_w}, dtype, device);

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  const Conv2dAlgo algo = GetConv2dAlgo();
#ifdef USE_CUDNN_VISION
  const auto cudnn_mode = nn::vision::GetCudnnVisionMode();
  if (cudnn_mode != nn::vision::CudnnVisionMode::kOff &&
      algo == Conv2dAlgo::kAuto && groups == 1 && !bias && in_c > 1 &&
      core::cuda::TryCudnnConv(
          core::cuda::ConvPass::kForward, cuda_stream, *input, *weight, *output,
          stride_h, stride_w, padding_h, padding_w,
          cudnn_mode == nn::vision::CudnnVisionMode::kDeterministic)) {
    return output;
  }
#endif
  const int out_w_log2 = Log2IfPowerOfTwo(out_w);
  const int out_hw_log2 = Log2IfPowerOfTwo(out_hw);
  const int out_c_log2 = Log2IfPowerOfTwo(out_c);
  const int in_c_log2 = Log2IfPowerOfTwo(in_c);

  // Path B: dedicated depthwise Conv2d kernel (groups == in_c == out_c).
  if (groups == in_c && out_c == in_c) {
    const bool can_tiled_dw3x3 =
        (algo != Conv2dAlgo::kNaive && algo != Conv2dAlgo::kBatched &&
         kh == 3 && kw == 3 && padding_h == 1 && padding_w == 1 &&
         stride_h == stride_w && (stride_h == 1 || stride_h == 2));
    if (can_tiled_dw3x3) {
      const int64_t total_planes = n * out_c;
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            const auto *in_ptr = static_cast<const T *>(input->DataPtr());
            const auto *w_ptr = static_cast<const T *>(weight->DataPtr());
            const T *b_ptr = nullptr;
            if (bias != nullptr) {
              b_ptr = static_cast<const T *>(bias->DataPtr());
            }
            auto *out_ptr = static_cast<T *>(output->DataPtr());
            if (out_h <= 4 && out_w <= 4) {
              constexpr int kTile = 4;
              constexpr int kPlanes = 16;
              const dim3 block(kTile * kTile, kPlanes);
              const int64_t blocks = (total_planes + kPlanes - 1) / kPlanes;
              const dim3 grid(static_cast<unsigned int>(blocks));
              if (stride_h == 1) {
                Depthwise3x3ForwardSmallTiledKernel<T, 1, kTile, kPlanes>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, w_ptr, b_ptr, out_ptr, total_planes, out_c,
                        in_h, in_w, out_h, out_w);
              } else {
                Depthwise3x3ForwardSmallTiledKernel<T, 2, kTile, kPlanes>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, w_ptr, b_ptr, out_ptr, total_planes, out_c,
                        in_h, in_w, out_h, out_w);
              }
            } else if (out_h <= 8 && out_w <= 8) {
              constexpr int kTile = 8;
              constexpr int kPlanes = 4;
              const dim3 block(kTile * kTile, kPlanes);
              const int64_t blocks = (total_planes + kPlanes - 1) / kPlanes;
              const dim3 grid(static_cast<unsigned int>(blocks));
              if (stride_h == 1) {
                Depthwise3x3ForwardSmallTiledKernel<T, 1, kTile, kPlanes>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, w_ptr, b_ptr, out_ptr, total_planes, out_c,
                        in_h, in_w, out_h, out_w);
              } else {
                Depthwise3x3ForwardSmallTiledKernel<T, 2, kTile, kPlanes>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, w_ptr, b_ptr, out_ptr, total_planes, out_c,
                        in_h, in_w, out_h, out_w);
              }
            } else {
              constexpr int kTile = 16;
              const dim3 block(kTile, kTile);
              const dim3 grid(
                  static_cast<unsigned int>(total_planes),
                  static_cast<unsigned int>((out_w + kTile - 1) / kTile),
                  static_cast<unsigned int>((out_h + kTile - 1) / kTile));
              if (stride_h == 1) {
                Depthwise3x3ForwardTiledKernel<T, 1>
                    <<<grid, block, 0, cuda_stream>>>(in_ptr, w_ptr, b_ptr,
                                                      out_ptr, out_c, in_h,
                                                      in_w, out_h, out_w);
              } else {
                Depthwise3x3ForwardTiledKernel<T, 2>
                    <<<grid, block, 0, cuda_stream>>>(in_ptr, w_ptr, b_ptr,
                                                      out_ptr, out_c, in_h,
                                                      in_w, out_h, out_w);
              }
            }
          },
          "CUDA Depthwise3x3ForwardTiled");
      return output;
    }

    const int64_t total = n * out_c * out_hw;
    const int num_blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dForwardKernel<<<num_blocks, kThreads, 0,
                                         cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              bias != nullptr ? static_cast<const T *>(bias->DataPtr())
                              : nullptr,
              static_cast<T *>(output->DataPtr()), n, out_c, in_h, in_w, kh, kw,
              stride_h, stride_w, padding_h, padding_w, out_h, out_w);
        },
        "CUDA DepthwiseConv2dForward");
    return output;
  }

  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const auto *x_bytes = static_cast<const uint8_t *>(input->DataPtr());
  auto *y_bytes = static_cast<uint8_t *>(output->DataPtr());
  const int64_t x_sample_bytes =
      in_c * in_h * in_w * static_cast<int64_t>(elem_bytes);
  const int64_t y_sample_bytes =
      out_c * out_hw * static_cast<int64_t>(elem_bytes);

  const bool is_1x1_direct =
      (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && padding_h == 0 &&
       padding_w == 0);
  const bool can_winograd =
      (groups == 1 && kh == 3 && kw == 3 && stride_h == 1 && stride_w == 1 &&
       padding_h == 1 && padding_w == 1 && in_h >= 2 && in_w >= 2);
  const int64_t tiles_h = (in_h + 1) / 2;
  const int64_t tiles_w = (in_w + 1) / 2;
  const int64_t tiles_hw = tiles_h * tiles_w;
  const bool use_winograd =
      can_winograd && (algo == Conv2dAlgo::kWinograd ||
                       (algo == Conv2dAlgo::kAuto && in_c >= 16 &&
                        out_c >= 16 && n * tiles_hw >= 64));

  // Path W: Winograd F(2x2, 3x3) for 3x3 s=1 p=1 groups=1 (bias fused).
  if (use_winograd) {
    auto u_buf = std::make_shared<Tensor>(std::vector<int64_t>{16, out_c, in_c},
                                          dtype, device);
    const int u_blocks =
        static_cast<int>((out_c * in_c + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          WinogradF2x3FilterTransformKernel<T, false>
              <<<u_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<T *>(u_buf->DataPtr()), out_c, in_c);
        },
        "CUDA WinogradFilterTransform Forward");

    const int64_t chunk_n =
        ComputeBatchChunkSize(n, 16 * (in_c + out_c) * tiles_hw, dtype);
    auto v_buf = std::make_shared<Tensor>(
        std::vector<int64_t>{16, in_c, chunk_n * tiles_hw}, dtype, device);
    auto m_buf = std::make_shared<Tensor>(
        std::vector<int64_t>{16, out_c, chunk_n * tiles_hw}, dtype, device);

    const int tiles_w_log2 = Log2IfPowerOfTwo(tiles_w);
    const int tiles_hw_log2 = Log2IfPowerOfTwo(tiles_hw);
    for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
      const int64_t cur_n = std::min(chunk_n, n - n_start);
      const int64_t p_total = cur_n * tiles_hw;
      const int p_total_log2 = Log2IfPowerOfTwo(p_total);
      const void *x_chunk = x_bytes + n_start * x_sample_bytes;
      void *y_chunk = y_bytes + n_start * y_sample_bytes;

      const int v_blocks =
          static_cast<int>((in_c * p_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            WinogradF2x3InputTransformKernel<<<v_blocks, kThreads, 0,
                                               cuda_stream>>>(
                static_cast<const T *>(x_chunk),
                static_cast<T *>(v_buf->DataPtr()), cur_n, in_c, in_h, in_w,
                tiles_h, tiles_w, tiles_w_log2, tiles_hw_log2, p_total_log2);
          },
          "CUDA WinogradInputTransform Forward");

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(p_total),
              .n = static_cast<int>(out_c),
              .k = static_cast<int>(in_c),
              .A = v_buf->DataPtr(),
              .lda = static_cast<int>(p_total),
              .B = u_buf->DataPtr(),
              .ldb = static_cast<int>(in_c),
              .C = m_buf->DataPtr(),
              .ldc = static_cast<int>(p_total),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = 16,
              .stride_a = static_cast<long long>(in_c * p_total),
              .stride_b = static_cast<long long>(out_c * in_c),
              .stride_c = static_cast<long long>(out_c * p_total),
              .input_dtype = dtype,
              .output_dtype = dtype,
          });

      const int y_blocks =
          static_cast<int>((out_c * p_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            WinogradF2x3OutputTransformKernel<<<y_blocks, kThreads, 0,
                                                cuda_stream>>>(
                static_cast<const T *>(m_buf->DataPtr()),
                bias != nullptr ? static_cast<const T *>(bias->DataPtr())
                                : nullptr,
                static_cast<T *>(y_chunk), cur_n, out_c, out_h, out_w, tiles_h,
                tiles_w, tiles_w_log2, tiles_hw_log2, p_total_log2);
          },
          "CUDA WinogradOutputTransform Forward");
    }
    return output;
  }

  const bool prefer_packed =
      (algo != Conv2dAlgo::kBatched && algo != Conv2dAlgo::kNaive);

  if (groups == 1 && is_1x1_direct) {
    if (prefer_packed && n > 1 && out_hw <= 128) {
      // Path A-Packed: merge N * out_hw into one large GEMM to avoid tiny m.
      const int64_t chunk_n =
          ComputeBatchChunkSize(n, (in_c + out_c) * out_hw, dtype);
      auto x_packed = std::make_shared<Tensor>(
          std::vector<int64_t>{in_c, chunk_n * out_hw}, dtype, device);
      auto y_packed = std::make_shared<Tensor>(
          std::vector<int64_t>{out_c, chunk_n * out_hw}, dtype, device);

      for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
        const int64_t cur_n = std::min(chunk_n, n - n_start);
        const int64_t bs = cur_n * out_hw;
        const void *x_chunk = x_bytes + n_start * x_sample_bytes;
        void *y_chunk = y_bytes + n_start * y_sample_bytes;

        const void *a_ptr = x_chunk;
        if (cur_n > 1) {
          core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                       DataType::kBFLOAT16>(
              dtype,
              [=]<typename T>() {
                LaunchTransposeBCStoCBS(static_cast<const T *>(x_chunk),
                                        static_cast<T *>(x_packed->DataPtr()),
                                        cur_n, in_c, out_hw, out_hw_log2,
                                        in_c_log2, cuda_stream);
              },
              "CUDA Pack1x1 Forward");
          a_ptr = x_packed->DataPtr();
        }

        void *c_ptr = (cur_n > 1) ? y_packed->DataPtr() : y_chunk;
        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(bs),
                .n = static_cast<int>(out_c),
                .k = static_cast<int>(in_c),
                .A = a_ptr,
                .lda = static_cast<int>(bs),
                .B = weight->DataPtr(),
                .ldb = static_cast<int>(in_c),
                .C = c_ptr,
                .ldc = static_cast<int>(bs),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = 1,
                .input_dtype = dtype,
                .output_dtype = dtype,
            });

        if (cur_n > 1) {
          core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                       DataType::kBFLOAT16>(
              dtype,
              [=]<typename T>() {
                LaunchUnpackCBStoBCS(
                    static_cast<const T *>(y_packed->DataPtr()),
                    bias != nullptr ? static_cast<const T *>(bias->DataPtr())
                                    : nullptr,
                    static_cast<T *>(y_chunk), cur_n, out_c, out_hw,
                    out_hw_log2, out_c_log2, cuda_stream);
              },
              "CUDA Unpack1x1 Forward");
        } else if (bias != nullptr) {
          const int b_blocks =
              static_cast<int>((out_c * out_hw + kThreads - 1) / kThreads);
          core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                       DataType::kBFLOAT16>(
              dtype,
              [=]<typename T>() {
                AddBiasNCHWKernel<<<b_blocks, kThreads, 0, cuda_stream>>>(
                    static_cast<T *>(y_chunk),
                    static_cast<const T *>(bias->DataPtr()), 1, out_c, out_hw,
                    out_hw_log2, out_c_log2);
              },
              "CUDA Conv2dAddBias");
        }
      }
      return output;
    }

    // Path A-Direct: zero-copy 1x1 pointwise strided batched GEMM.
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(out_hw),
            .n = static_cast<int>(out_c),
            .k = static_cast<int>(in_c),
            .A = input->DataPtr(),
            .lda = static_cast<int>(out_hw),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(in_c),
            .C = output->DataPtr(),
            .ldc = static_cast<int>(out_hw),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(n),
            .stride_a = n > 1 ? static_cast<long long>(in_c * out_hw) : 0LL,
            .stride_b = 0LL,
            .stride_c = n > 1 ? static_cast<long long>(out_c * out_hw) : 0LL,
            .input_dtype = dtype,
            .output_dtype = dtype,
        });
  } else if (groups == 1 && prefer_packed) {
    // Path C1-Packed: NHW-packed Im2Col -> single large GEMM -> fused bias
    // unpack.
    const int64_t chunk_n =
        ComputeBatchChunkSize(n, (k_per_g + out_c) * out_hw, dtype);
    auto col_packed = std::make_shared<Tensor>(
        std::vector<int64_t>{k_per_g, chunk_n * out_hw}, dtype, device);
    auto y_packed =
        chunk_n > 1
            ? std::make_shared<Tensor>(
                  std::vector<int64_t>{out_c, chunk_n * out_hw}, dtype, device)
            : nullptr;

    for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
      const int64_t cur_n = std::min(chunk_n, n - n_start);
      const int64_t bs = cur_n * out_hw;
      const void *x_chunk = x_bytes + n_start * x_sample_bytes;
      void *y_chunk = y_bytes + n_start * y_sample_bytes;

      const int col_blocks =
          static_cast<int>((k_per_g * bs + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            Im2ColPackedKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(x_chunk),
                static_cast<T *>(col_packed->DataPtr()), cur_n, in_c, in_h,
                in_w, kh, kw, stride_h, stride_w, padding_h, padding_w, out_h,
                out_w, out_w_log2, out_hw_log2);
          },
          "CUDA Im2ColPacked Forward");

      void *c_ptr = (cur_n > 1) ? y_packed->DataPtr() : y_chunk;
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(bs),
              .n = static_cast<int>(out_c),
              .k = static_cast<int>(k_per_g),
              .A = col_packed->DataPtr(),
              .lda = static_cast<int>(bs),
              .B = weight->DataPtr(),
              .ldb = static_cast<int>(k_per_g),
              .C = c_ptr,
              .ldc = static_cast<int>(bs),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = 1,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });

      if (cur_n > 1) {
        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            dtype,
            [=]<typename T>() {
              LaunchUnpackCBStoBCS(
                  static_cast<const T *>(y_packed->DataPtr()),
                  bias != nullptr ? static_cast<const T *>(bias->DataPtr())
                                  : nullptr,
                  static_cast<T *>(y_chunk), cur_n, out_c, out_hw, out_hw_log2,
                  out_c_log2, cuda_stream);
            },
            "CUDA UnpackConv2d Forward");
      } else if (bias != nullptr) {
        const int b_blocks =
            static_cast<int>((out_c * out_hw + kThreads - 1) / kThreads);
        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            dtype,
            [=]<typename T>() {
              AddBiasNCHWKernel<<<b_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<T *>(y_chunk),
                  static_cast<const T *>(bias->DataPtr()), 1, out_c, out_hw,
                  out_hw_log2, out_c_log2);
            },
            "CUDA Conv2dAddBias");
      }
    }
    return output;
  } else if (groups == 1) {
    // Path C1-Batched (ablation reference): chunked im2col + strided batched
    // GEMM.
    const int64_t chunk_n = ComputeBatchChunkSize(n, k_per_g * out_hw, dtype);
    auto col_buf = std::make_shared<Tensor>(
        std::vector<int64_t>{chunk_n, k_per_g, out_hw}, dtype, device);

    for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
      const int64_t cur_n = std::min(chunk_n, n - n_start);
      const void *x_chunk = x_bytes + n_start * x_sample_bytes;
      void *y_chunk = y_bytes + n_start * y_sample_bytes;

      const int64_t col_total = cur_n * k_per_g * out_hw;
      const int num_blocks =
          static_cast<int>((col_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            Im2ColBatchedKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(x_chunk),
                static_cast<T *>(col_buf->DataPtr()), cur_n, in_c, in_h, in_w,
                kh, kw, stride_h, stride_w, padding_h, padding_w, out_h, out_w);
          },
          "CUDA Im2ColBatched Forward");

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(out_hw),
              .n = static_cast<int>(out_c),
              .k = static_cast<int>(k_per_g),
              .A = col_buf->DataPtr(),
              .lda = static_cast<int>(out_hw),
              .B = weight->DataPtr(),
              .ldb = static_cast<int>(k_per_g),
              .C = y_chunk,
              .ldc = static_cast<int>(out_hw),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(cur_n),
              .stride_a =
                  cur_n > 1 ? static_cast<long long>(k_per_g * out_hw) : 0LL,
              .stride_b = 0LL,
              .stride_c =
                  cur_n > 1 ? static_cast<long long>(out_c * out_hw) : 0LL,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });
    }
  } else {
    // Path C2: general grouped convolution (groups > 1, non-depthwise).
    std::shared_ptr<Tensor> col_buf =
        is_1x1_direct ? nullptr
                      : std::make_shared<Tensor>(
                            std::vector<int64_t>{groups * k_per_g, out_hw},
                            dtype, device);

    for (int64_t ni = 0; ni < n; ++ni) {
      const void *x_n = x_bytes + ni * x_sample_bytes;
      void *y_n = y_bytes + ni * y_sample_bytes;
      const void *a_ptr = x_n;

      if (!is_1x1_direct) {
        const int64_t col_total = groups * k_per_g * out_hw;
        const int num_blocks =
            static_cast<int>((col_total + kThreads - 1) / kThreads);
        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            dtype,
            [=]<typename T>() {
              Im2ColBatchedKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(x_n),
                  static_cast<T *>(col_buf->DataPtr()), 1, in_c, in_h, in_w, kh,
                  kw, stride_h, stride_w, padding_h, padding_w, out_h, out_w);
            },
            "CUDA Im2ColGrouped Forward");
        a_ptr = col_buf->DataPtr();
      }

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(out_hw),
              .n = static_cast<int>(out_c_per_g),
              .k = static_cast<int>(k_per_g),
              .A = a_ptr,
              .lda = static_cast<int>(out_hw),
              .B = weight->DataPtr(),
              .ldb = static_cast<int>(k_per_g),
              .C = y_n,
              .ldc = static_cast<int>(out_hw),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(groups),
              .stride_a = static_cast<long long>(k_per_g * out_hw),
              .stride_b = static_cast<long long>(out_c_per_g * k_per_g),
              .stride_c = static_cast<long long>(out_c_per_g * out_hw),
              .input_dtype = dtype,
              .output_dtype = dtype,
          });
    }
  }

  if (bias != nullptr) {
    const int64_t total = n * out_c * out_hw;
    const int num_blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          AddBiasNCHWKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(bias->DataPtr()), n, out_c, out_hw,
              out_hw_log2, out_c_log2);
        },
        "CUDA Conv2dAddBias");
  }

  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t groups) {
  CHECK_EQ(input_dims.size(), 4U);
  const auto dy_shape =
      nn::vision::ValidateNCHWInput(grad_output, "Conv2dBackwardInput");
  const auto &w_dims = weight->Dims();
  CHECK_EQ(w_dims.size(), 4U);

  const int64_t n = input_dims[0];
  const int64_t in_c = input_dims[1];
  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];
  const int64_t out_c = w_dims[0];
  const int64_t in_c_per_g = w_dims[1];
  const int64_t kh = w_dims[2];
  const int64_t kw = w_dims[3];
  const int64_t out_h = dy_shape.h;
  const int64_t out_w = dy_shape.w;
  const int64_t out_c_per_g = out_c / groups;
  const int64_t out_hw = out_h * out_w;
  const int64_t k_per_g = in_c_per_g * kh * kw;

  const auto device = grad_output->GetDevice();
  // Keep activation gradient in compute_dtype (BF16/FP16 under AMP, FP32
  // otherwise) so residual Add / BatchNorm / ReLU backward chains stay in
  // low precision without redundant casts or FP32 VRAM bloat.
  const auto compute_dtype = weight->Dtype();
  const auto output_dtype = compute_dtype;
  auto grad_out_promoted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, device);

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  const Conv2dAlgo algo = GetConv2dAlgo();
  const int out_hw_log2 = Log2IfPowerOfTwo(out_hw);
  const int out_c_log2 = Log2IfPowerOfTwo(out_c);
  const int in_c_log2 = Log2IfPowerOfTwo(in_c);
  const int in_h_log2 = Log2IfPowerOfTwo(in_h);
  const int in_w_log2 = Log2IfPowerOfTwo(in_w);

#ifdef USE_CUDNN_VISION
  const auto cudnn_mode = nn::vision::GetCudnnVisionMode();
  if (cudnn_mode != nn::vision::CudnnVisionMode::kOff &&
      algo == Conv2dAlgo::kAuto && groups == 1 && in_c > 1 &&
      core::cuda::TryCudnnConv(
          core::cuda::ConvPass::kInputGrad, cuda_stream, *grad_input, *weight,
          *grad_out_promoted, stride_h, stride_w, padding_h, padding_w,
          cudnn_mode == nn::vision::CudnnVisionMode::kDeterministic)) {
    return grad_input;
  }
#endif
  // Path B: direct atomic-free depthwise backward input.
  if (groups == in_c && out_c == in_c) {
    const bool can_tiled_dw3x3_s1 =
        (algo != Conv2dAlgo::kNaive && algo != Conv2dAlgo::kBatched &&
         kh == 3 && kw == 3 && padding_h == 1 && padding_w == 1 &&
         stride_h == 1 && stride_w == 1 && in_h == out_h && in_w == out_w);
    if (can_tiled_dw3x3_s1) {
      const int64_t total_planes = n * in_c;
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            const auto *w_ptr = static_cast<const T *>(weight->DataPtr());
            const auto *dy_ptr =
                static_cast<const T *>(grad_out_promoted->DataPtr());
            auto *dx_ptr = static_cast<T *>(grad_input->DataPtr());
            if (in_h <= 4 && in_w <= 4) {
              constexpr int kTile = 4;
              constexpr int kPlanes = 16;
              const dim3 block(kTile * kTile, kPlanes);
              const int64_t blocks = (total_planes + kPlanes - 1) / kPlanes;
              const dim3 grid(static_cast<unsigned int>(blocks));
              Depthwise3x3S1BackwardInputSmallTiledKernel<T, kTile, kPlanes>
                  <<<grid, block, 0, cuda_stream>>>(
                      w_ptr, dy_ptr, dx_ptr, total_planes, in_c, in_h, in_w);
            } else if (in_h <= 8 && in_w <= 8) {
              constexpr int kTile = 8;
              constexpr int kPlanes = 4;
              const dim3 block(kTile * kTile, kPlanes);
              const int64_t blocks = (total_planes + kPlanes - 1) / kPlanes;
              const dim3 grid(static_cast<unsigned int>(blocks));
              Depthwise3x3S1BackwardInputSmallTiledKernel<T, kTile, kPlanes>
                  <<<grid, block, 0, cuda_stream>>>(
                      w_ptr, dy_ptr, dx_ptr, total_planes, in_c, in_h, in_w);
            } else {
              constexpr int kTile = 16;
              const dim3 block(kTile, kTile);
              const dim3 grid(
                  static_cast<unsigned int>(total_planes),
                  static_cast<unsigned int>((in_w + kTile - 1) / kTile),
                  static_cast<unsigned int>((in_h + kTile - 1) / kTile));
              Depthwise3x3S1BackwardInputTiledKernel<T>
                  <<<grid, block, 0, cuda_stream>>>(w_ptr, dy_ptr, dx_ptr, in_c,
                                                    in_h, in_w);
            }
          },
          "CUDA Depthwise3x3S1BackwardInputTiled");
      return grad_input;
    }

    const bool can_tiled_dw3x3_s2 =
        (algo != Conv2dAlgo::kNaive && algo != Conv2dAlgo::kBatched &&
         kh == 3 && kw == 3 && padding_h == 1 && padding_w == 1 &&
         stride_h == 2 && stride_w == 2);
    if (can_tiled_dw3x3_s2) {
      const int64_t total_planes = n * in_c;
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            const auto *w_ptr = static_cast<const T *>(weight->DataPtr());
            const auto *dy_ptr =
                static_cast<const T *>(grad_out_promoted->DataPtr());
            auto *dx_ptr = static_cast<T *>(grad_input->DataPtr());
            if (in_h <= 8 && in_w <= 8) {
              constexpr int kTile = 8;
              constexpr int kPlanes = 4;
              const dim3 block(kTile * kTile, kPlanes);
              const int64_t blocks = (total_planes + kPlanes - 1) / kPlanes;
              const dim3 grid(static_cast<unsigned int>(blocks), 1U, 1U);
              Depthwise3x3S2BackwardInputTiledKernel<T, kTile, kPlanes>
                  <<<grid, block, 0, cuda_stream>>>(w_ptr, dy_ptr, dx_ptr,
                                                    total_planes, in_c, in_h,
                                                    in_w, out_h, out_w);
            } else {
              constexpr int kTile = 16;
              constexpr int kPlanes = 1;
              const dim3 block(kTile * kTile, kPlanes);
              const dim3 grid(
                  static_cast<unsigned int>(total_planes),
                  static_cast<unsigned int>((in_w + kTile - 1) / kTile),
                  static_cast<unsigned int>((in_h + kTile - 1) / kTile));
              Depthwise3x3S2BackwardInputTiledKernel<T, kTile, kPlanes>
                  <<<grid, block, 0, cuda_stream>>>(w_ptr, dy_ptr, dx_ptr,
                                                    total_planes, in_c, in_h,
                                                    in_w, out_h, out_w);
            }
          },
          "CUDA Depthwise3x3S2BackwardInputTiled");
      return grad_input;
    }

    const int64_t total = n * in_c * in_h * in_w;
    const int num_blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        compute_dtype,
        [=]<typename T>() {
          DepthwiseConv2dBackwardInputKernel<T>
              <<<num_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<const T *>(grad_out_promoted->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), n, in_c, in_h, in_w,
                  kh, kw, stride_h, stride_w, padding_h, padding_w, out_h,
                  out_w);
        },
        "CUDA DepthwiseConv2dBackwardInput");
    return grad_input;
  }

  const size_t elem_bytes = kDataTypeToSize.at(compute_dtype);
  const int64_t dy_sample_bytes =
      out_c * out_hw * static_cast<int64_t>(elem_bytes);
  const int64_t dx_sample_bytes =
      in_c * in_h * in_w * static_cast<int64_t>(elem_bytes);
  const auto *dy_bytes =
      static_cast<const uint8_t *>(grad_out_promoted->DataPtr());
  auto *dx_bytes = static_cast<uint8_t *>(grad_input->DataPtr());

  const bool is_1x1_direct =
      (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && padding_h == 0 &&
       padding_w == 0);
  const bool can_winograd =
      (groups == 1 && kh == 3 && kw == 3 && stride_h == 1 && stride_w == 1 &&
       padding_h == 1 && padding_w == 1 && in_h == out_h && in_w == out_w &&
       in_h >= 2 && in_w >= 2);
  const int64_t tiles_h = (in_h + 1) / 2;
  const int64_t tiles_w = (in_w + 1) / 2;
  const int64_t tiles_hw = tiles_h * tiles_w;
  const bool use_winograd =
      can_winograd && (algo == Conv2dAlgo::kWinograd ||
                       (algo == Conv2dAlgo::kAuto && in_c >= 16 &&
                        out_c >= 16 && n * tiles_hw >= 64));

  // Path W: Winograd F(2x2, 3x3) BackwardInput (rot180(W^T) * dY).
  if (use_winograd) {
    auto u_bwd = std::make_shared<Tensor>(std::vector<int64_t>{16, in_c, out_c},
                                          compute_dtype, device);
    const int u_blocks =
        static_cast<int>((out_c * in_c + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        compute_dtype,
        [=]<typename T>() {
          WinogradF2x3FilterTransformKernel<T, true>
              <<<u_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(weight->DataPtr()),
                  static_cast<T *>(u_bwd->DataPtr()), out_c, in_c);
        },
        "CUDA WinogradFilterTransform BackwardInput");

    const int64_t chunk_n =
        ComputeBatchChunkSize(n, 16 * (in_c + out_c) * tiles_hw, compute_dtype);
    auto v_buf = std::make_shared<Tensor>(
        std::vector<int64_t>{16, out_c, chunk_n * tiles_hw}, compute_dtype,
        device);
    auto m_buf = std::make_shared<Tensor>(
        std::vector<int64_t>{16, in_c, chunk_n * tiles_hw}, compute_dtype,
        device);

    const int tiles_w_log2 = Log2IfPowerOfTwo(tiles_w);
    const int tiles_hw_log2 = Log2IfPowerOfTwo(tiles_hw);
    for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
      const int64_t cur_n = std::min(chunk_n, n - n_start);
      const int64_t p_total = cur_n * tiles_hw;
      const int p_total_log2 = Log2IfPowerOfTwo(p_total);
      const void *dy_chunk = dy_bytes + n_start * dy_sample_bytes;
      void *dx_chunk = dx_bytes + n_start * dx_sample_bytes;

      const int v_blocks =
          static_cast<int>((out_c * p_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            WinogradF2x3InputTransformKernel<<<v_blocks, kThreads, 0,
                                               cuda_stream>>>(
                static_cast<const T *>(dy_chunk),
                static_cast<T *>(v_buf->DataPtr()), cur_n, out_c, out_h, out_w,
                tiles_h, tiles_w, tiles_w_log2, tiles_hw_log2, p_total_log2);
          },
          "CUDA WinogradInputTransform BackwardInput");

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(p_total),
              .n = static_cast<int>(in_c),
              .k = static_cast<int>(out_c),
              .A = v_buf->DataPtr(),
              .lda = static_cast<int>(p_total),
              .B = u_bwd->DataPtr(),
              .ldb = static_cast<int>(out_c),
              .C = m_buf->DataPtr(),
              .ldc = static_cast<int>(p_total),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = 16,
              .stride_a = static_cast<long long>(out_c * p_total),
              .stride_b = static_cast<long long>(in_c * out_c),
              .stride_c = static_cast<long long>(in_c * p_total),
              .input_dtype = compute_dtype,
              .output_dtype = output_dtype,
          });

      const int dx_blocks =
          static_cast<int>((in_c * p_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            WinogradF2x3OutputTransformKernel<<<dx_blocks, kThreads, 0,
                                                cuda_stream>>>(
                static_cast<const T *>(m_buf->DataPtr()),
                static_cast<const T *>(nullptr), static_cast<T *>(dx_chunk),
                cur_n, in_c, in_h, in_w, tiles_h, tiles_w, tiles_w_log2,
                tiles_hw_log2, p_total_log2);
          },
          "CUDA WinogradOutputTransform BackwardInput");
    }
    return grad_input;
  }

  const bool prefer_packed =
      (algo != Conv2dAlgo::kBatched && algo != Conv2dAlgo::kNaive);

  if (groups == 1 && is_1x1_direct) {
    if (prefer_packed && n > 1 && out_hw <= 128) {
      // Path A-Packed: merge N * out_hw into one large GEMM for 1x1 dX.
      const int64_t chunk_n =
          ComputeBatchChunkSize(n, (out_c + in_c) * out_hw, compute_dtype);
      auto dy_packed = std::make_shared<Tensor>(
          std::vector<int64_t>{out_c, chunk_n * out_hw}, compute_dtype, device);
      auto dx_packed = std::make_shared<Tensor>(
          std::vector<int64_t>{in_c, chunk_n * out_hw}, output_dtype, device);

      for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
        const int64_t cur_n = std::min(chunk_n, n - n_start);
        const int64_t bs = cur_n * out_hw;
        const void *dy_chunk = dy_bytes + n_start * dy_sample_bytes;
        void *dx_chunk = dx_bytes + n_start * dx_sample_bytes;

        const void *a_ptr = dy_chunk;
        if (cur_n > 1) {
          core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                       DataType::kBFLOAT16>(
              compute_dtype,
              [=]<typename T>() {
                LaunchTransposeBCStoCBS(static_cast<const T *>(dy_chunk),
                                        static_cast<T *>(dy_packed->DataPtr()),
                                        cur_n, out_c, out_hw, out_hw_log2,
                                        out_c_log2, cuda_stream);
              },
              "CUDA Pack1x1 BackwardInput");
          a_ptr = dy_packed->DataPtr();
        }

        void *c_ptr = (cur_n > 1) ? dx_packed->DataPtr() : dx_chunk;
        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kTranspose,
                .m = static_cast<int>(bs),
                .n = static_cast<int>(in_c),
                .k = static_cast<int>(out_c),
                .A = a_ptr,
                .lda = static_cast<int>(bs),
                .B = weight->DataPtr(),
                .ldb = static_cast<int>(in_c),
                .C = c_ptr,
                .ldc = static_cast<int>(bs),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = 1,
                .input_dtype = compute_dtype,
                .output_dtype = output_dtype,
            });

        if (cur_n > 1) {
          core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                       DataType::kBFLOAT16>(
              output_dtype,
              [=]<typename T>() {
                LaunchUnpackCBStoBCS(
                    static_cast<const T *>(dx_packed->DataPtr()),
                    static_cast<const T *>(nullptr), static_cast<T *>(dx_chunk),
                    cur_n, in_c, out_hw, out_hw_log2, in_c_log2, cuda_stream);
              },
              "CUDA Unpack1x1 BackwardInput");
        }
      }
      return grad_input;
    }

    // Path A-Direct: 1x1 pointwise zero-copy strided batched GEMM directly to
    // dX.
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kTranspose,
            .m = static_cast<int>(out_hw),
            .n = static_cast<int>(in_c),
            .k = static_cast<int>(out_c),
            .A = grad_out_promoted->DataPtr(),
            .lda = static_cast<int>(out_hw),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(in_c),
            .C = grad_input->DataPtr(),
            .ldc = static_cast<int>(out_hw),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(n),
            .stride_a = n > 1 ? static_cast<long long>(out_c * out_hw) : 0LL,
            .stride_b = 0LL,
            .stride_c = n > 1 ? static_cast<long long>(in_c * out_hw) : 0LL,
            .input_dtype = compute_dtype,
            .output_dtype = output_dtype,
        });
    return grad_input;
  }

  if (groups == 1 && prefer_packed) {
    // Path C1-Packed: pack dY -> single large GEMM -> packed Col2Im.
    const int64_t chunk_n =
        ComputeBatchChunkSize(n, (out_c + k_per_g) * out_hw, compute_dtype);
    auto dy_packed = chunk_n > 1
                         ? std::make_shared<Tensor>(
                               std::vector<int64_t>{out_c, chunk_n * out_hw},
                               compute_dtype, device)
                         : nullptr;
    auto col_packed = std::make_shared<Tensor>(
        std::vector<int64_t>{k_per_g, chunk_n * out_hw}, output_dtype, device);

    for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
      const int64_t cur_n = std::min(chunk_n, n - n_start);
      const int64_t bs = cur_n * out_hw;
      const void *dy_chunk = dy_bytes + n_start * dy_sample_bytes;
      void *dx_chunk = dx_bytes + n_start * dx_sample_bytes;

      const void *a_ptr = dy_chunk;
      if (cur_n > 1) {
        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            compute_dtype,
            [=]<typename T>() {
              LaunchTransposeBCStoCBS(static_cast<const T *>(dy_chunk),
                                      static_cast<T *>(dy_packed->DataPtr()),
                                      cur_n, out_c, out_hw, out_hw_log2,
                                      out_c_log2, cuda_stream);
            },
            "CUDA PackDY BackwardInput");
        a_ptr = dy_packed->DataPtr();
      }

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kTranspose,
              .m = static_cast<int>(bs),
              .n = static_cast<int>(k_per_g),
              .k = static_cast<int>(out_c),
              .A = a_ptr,
              .lda = static_cast<int>(bs),
              .B = weight->DataPtr(),
              .ldb = static_cast<int>(k_per_g),
              .C = col_packed->DataPtr(),
              .ldc = static_cast<int>(bs),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = 1,
              .input_dtype = compute_dtype,
              .output_dtype = output_dtype,
          });

      const int64_t dx_total = cur_n * in_c * in_h * in_w;
      const int num_blocks =
          static_cast<int>((dx_total + kThreads - 1) / kThreads);
      const bool is_3x3_s2_p1 =
          (kh == 3 && kw == 3 && stride_h == 2 && stride_w == 2 &&
           padding_h == 1 && padding_w == 1);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          output_dtype,
          [=]<typename T>() {
            if (is_3x3_s2_p1) {
              Col2ImPacked3x3S2P1Kernel<<<num_blocks, kThreads, 0,
                                          cuda_stream>>>(
                  static_cast<const T *>(col_packed->DataPtr()),
                  static_cast<T *>(dx_chunk), cur_n, in_c, in_h, in_w, out_h,
                  out_w, in_w_log2, in_h_log2, in_c_log2);
            } else {
              Col2ImPackedKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(col_packed->DataPtr()),
                  static_cast<T *>(dx_chunk), cur_n, in_c, in_h, in_w, kh, kw,
                  stride_h, stride_w, padding_h, padding_w, out_h, out_w,
                  in_w_log2, in_h_log2, in_c_log2);
            }
          },
          "CUDA Col2ImPacked BackwardInput");
    }
    return grad_input;
  }

  if (groups == 1) {
    // Path C1-Batched (ablation reference): chunked batched GEMM -> col2im.
    const int64_t chunk_n =
        ComputeBatchChunkSize(n, k_per_g * out_hw, output_dtype);
    auto col_buf = std::make_shared<Tensor>(
        std::vector<int64_t>{chunk_n, k_per_g, out_hw}, output_dtype, device);

    for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
      const int64_t cur_n = std::min(chunk_n, n - n_start);
      const void *dy_chunk = dy_bytes + n_start * dy_sample_bytes;
      void *dx_chunk = dx_bytes + n_start * dx_sample_bytes;

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kTranspose,
              .m = static_cast<int>(out_hw),
              .n = static_cast<int>(k_per_g),
              .k = static_cast<int>(out_c),
              .A = dy_chunk,
              .lda = static_cast<int>(out_hw),
              .B = weight->DataPtr(),
              .ldb = static_cast<int>(k_per_g),
              .C = col_buf->DataPtr(),
              .ldc = static_cast<int>(out_hw),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(cur_n),
              .stride_a =
                  cur_n > 1 ? static_cast<long long>(out_c * out_hw) : 0LL,
              .stride_b = 0LL,
              .stride_c =
                  cur_n > 1 ? static_cast<long long>(k_per_g * out_hw) : 0LL,
              .input_dtype = compute_dtype,
              .output_dtype = output_dtype,
          });

      const int64_t dx_total = cur_n * in_c * in_h * in_w;
      const int num_blocks =
          static_cast<int>((dx_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          output_dtype,
          [=]<typename T>() {
            Col2ImBatchedKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(col_buf->DataPtr()),
                static_cast<T *>(dx_chunk), cur_n, in_c, in_h, in_w, kh, kw,
                stride_h, stride_w, padding_h, padding_w, out_h, out_w);
          },
          "CUDA Col2ImBatched BackwardInput");
    }
    return grad_input;
  }

  // Path C2: general grouped convolution backward input.
  std::shared_ptr<Tensor> col_buf =
      is_1x1_direct ? nullptr
                    : std::make_shared<Tensor>(
                          std::vector<int64_t>{groups * k_per_g, out_hw},
                          output_dtype, device);

  for (int64_t ni = 0; ni < n; ++ni) {
    const void *dy_n = dy_bytes + ni * dy_sample_bytes;
    void *dx_n = dx_bytes + ni * dx_sample_bytes;
    void *c_ptr = is_1x1_direct ? dx_n : col_buf->DataPtr();

    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kTranspose,
            .m = static_cast<int>(out_hw),
            .n = static_cast<int>(k_per_g),
            .k = static_cast<int>(out_c_per_g),
            .A = dy_n,
            .lda = static_cast<int>(out_hw),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(k_per_g),
            .C = c_ptr,
            .ldc = static_cast<int>(out_hw),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(groups),
            .stride_a = static_cast<long long>(out_c_per_g * out_hw),
            .stride_b = static_cast<long long>(out_c_per_g * k_per_g),
            .stride_c = static_cast<long long>(k_per_g * out_hw),
            .input_dtype = compute_dtype,
            .output_dtype = output_dtype,
        });

    if (!is_1x1_direct) {
      const int64_t dx_total = in_c * in_h * in_w;
      const int num_blocks =
          static_cast<int>((dx_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          output_dtype,
          [=]<typename T>() {
            Col2ImBatchedKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(col_buf->DataPtr()),
                static_cast<T *>(dx_n), 1, in_c, in_h, in_w, kh, kw, stride_h,
                stride_w, padding_h, padding_w, out_h, out_w);
          },
          "CUDA Col2ImGrouped BackwardInput");
    }
  }

  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t groups) {
  CHECK_EQ(weight_dims.size(), 4U);
  const auto in_shape =
      nn::vision::ValidateNCHWInput(input, "Conv2dBackwardWeight");
  const auto dy_shape =
      nn::vision::ValidateNCHWInput(grad_output, "Conv2dBackwardWeight");

  const int64_t n = in_shape.n;
  const int64_t in_c = in_shape.c;
  const int64_t in_h = in_shape.h;
  const int64_t in_w = in_shape.w;
  const int64_t out_c = weight_dims[0];
  const int64_t in_c_per_g = weight_dims[1];
  const int64_t kh = weight_dims[2];
  const int64_t kw = weight_dims[3];
  const int64_t out_h = dy_shape.h;
  const int64_t out_w = dy_shape.w;
  const int64_t out_c_per_g = out_c / groups;
  const int64_t out_hw = out_h * out_w;
  const int64_t k_per_g = in_c_per_g * kh * kw;

  const auto device = input->GetDevice();
  const auto compute_dtype = input->Dtype();
  // Parameter gradients promote to FP32 for FP32 master weights in AMP.
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16 ||
                             compute_dtype == DataType::kFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  auto grad_out_promoted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, output_dtype, device);

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  const Conv2dAlgo algo = GetConv2dAlgo();
  const int out_w_log2 = Log2IfPowerOfTwo(out_w);
  const int out_hw_log2 = Log2IfPowerOfTwo(out_hw);
  const int out_c_log2 = Log2IfPowerOfTwo(out_c);
  const int in_c_log2 = Log2IfPowerOfTwo(in_c);

#ifdef USE_CUDNN_VISION
  const auto cudnn_mode = nn::vision::GetCudnnVisionMode();
  if (cudnn_mode != nn::vision::CudnnVisionMode::kOff &&
      algo == Conv2dAlgo::kAuto && groups == 1 && in_c > 1 &&
      core::cuda::TryCudnnConv(
          core::cuda::ConvPass::kWeightGrad, cuda_stream, *input, *grad_weight,
          *grad_out_promoted, stride_h, stride_w, padding_h, padding_w,
          cudnn_mode == nn::vision::CudnnVisionMode::kDeterministic)) {
    return grad_weight;
  }
#endif
  // Path B: dedicated depthwise backward weight (fused halo-tiled for 3x3 s1/2
  // with 9x DRAM reduction, general BlockReduce fallback otherwise).
  if (groups == in_c && out_c == in_c) {
    const bool can_tiled_dw3x3 =
        (algo != Conv2dAlgo::kNaive && algo != Conv2dAlgo::kBatched &&
         kh == 3 && kw == 3 && padding_h == 1 && padding_w == 1 &&
         stride_h == stride_w && (stride_h == 1 || stride_h == 2) &&
         output_dtype == DataType::kFLOAT32);
    if (can_tiled_dw3x3) {
#ifdef USE_CUDNN_VISION
      if (cudnn_mode == nn::vision::CudnnVisionMode::kDeterministic &&
          algo == Conv2dAlgo::kAuto && compute_dtype == DataType::kFLOAT32) {
        Depthwise3x3WeightByImageKernel<<<
            in_c * 9, 32 * std::min<int64_t>(n, 8), 0, cuda_stream>>>(
            static_cast<const float *>(input->DataPtr()),
            static_cast<const float *>(grad_out_promoted->DataPtr()),
            static_cast<float *>(grad_weight->DataPtr()), n, in_c, in_h, in_w,
            out_h, out_w, stride_h);
        CUDA_CHECK(cudaGetLastError());
        return grad_weight;
      }
#endif
      int num_splits = 1;
      if (out_c < 2048 && n > 1) {
        num_splits = static_cast<int>(
            std::min<int64_t>({n, 32, (2048 + out_c - 1) / out_c}));
      }
      std::shared_ptr<Tensor> partial_buf =
          num_splits > 1 ? std::make_shared<Tensor>(
                               std::vector<int64_t>{out_c, num_splits, 9},
                               DataType::kFLOAT32, device)
                         : nullptr;
      float *partial_ptr = num_splits > 1
                               ? static_cast<float *>(partial_buf->DataPtr())
                               : static_cast<float *>(grad_weight->DataPtr());

      const dim3 grid(static_cast<unsigned int>(out_c),
                      static_cast<unsigned int>(num_splits));
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            const auto *in_ptr = static_cast<const T *>(input->DataPtr());
            const auto *dy_ptr =
                static_cast<const T *>(grad_out_promoted->DataPtr());
            if (out_h <= 4 && out_w <= 4) {
              constexpr int kTile = 4;
              constexpr int kImgs = 16;
              const dim3 block(kTile * kTile, kImgs);
              if (stride_h == 1) {
                Depthwise3x3BackwardWeightSmallTiledKernel<T, 1, kTile, kImgs>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, dy_ptr, partial_ptr, n, out_c, in_h, in_w,
                        out_h, out_w, num_splits);
              } else {
                Depthwise3x3BackwardWeightSmallTiledKernel<T, 2, kTile, kImgs>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, dy_ptr, partial_ptr, n, out_c, in_h, in_w,
                        out_h, out_w, num_splits);
              }
            } else if (out_h <= 8 && out_w <= 8) {
              constexpr int kTile = 8;
              constexpr int kImgs = 4;
              const dim3 block(kTile * kTile, kImgs);
              if (stride_h == 1) {
                Depthwise3x3BackwardWeightSmallTiledKernel<T, 1, kTile, kImgs>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, dy_ptr, partial_ptr, n, out_c, in_h, in_w,
                        out_h, out_w, num_splits);
              } else {
                Depthwise3x3BackwardWeightSmallTiledKernel<T, 2, kTile, kImgs>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, dy_ptr, partial_ptr, n, out_c, in_h, in_w,
                        out_h, out_w, num_splits);
              }
            } else {
              constexpr int kTile = 16;
              const dim3 block(kTile, kTile);
              if (stride_h == 1) {
                Depthwise3x3BackwardWeightTiledKernel<T, 1>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, dy_ptr, partial_ptr, n, out_c, in_h, in_w,
                        out_h, out_w, num_splits);
              } else {
                Depthwise3x3BackwardWeightTiledKernel<T, 2>
                    <<<grid, block, 0, cuda_stream>>>(
                        in_ptr, dy_ptr, partial_ptr, n, out_c, in_h, in_w,
                        out_h, out_w, num_splits);
              }
            }
          },
          "CUDA Depthwise3x3BackwardWeightTiled");

      if (num_splits > 1) {
        const int merge_blocks =
            static_cast<int>((out_c * 9 + kThreads - 1) / kThreads);
        Depthwise3x3BackwardWeightMergeKernel<<<merge_blocks, kThreads, 0,
                                                cuda_stream>>>(
            partial_ptr, static_cast<float *>(grad_weight->DataPtr()), out_c,
            num_splits);
      }
      return grad_weight;
    }

    constexpr int kBlockSize = 256;
    const int num_blocks = static_cast<int>(out_c * kh * kw);
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        compute_dtype,
        [=]<typename T>() {
          if (output_dtype == DataType::kFLOAT32) {
            DepthwiseConv2dBackwardWeightKernel<kBlockSize, T, float>
                <<<num_blocks, kBlockSize, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const T *>(grad_out_promoted->DataPtr()),
                    static_cast<float *>(grad_weight->DataPtr()), n, out_c,
                    in_h, in_w, kh, kw, stride_h, stride_w, padding_h,
                    padding_w, out_h, out_w, out_w_log2, out_hw_log2);
          } else {
            DepthwiseConv2dBackwardWeightKernel<kBlockSize, T, T>
                <<<num_blocks, kBlockSize, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const T *>(grad_out_promoted->DataPtr()),
                    static_cast<T *>(grad_weight->DataPtr()), n, out_c, in_h,
                    in_w, kh, kw, stride_h, stride_w, padding_h, padding_w,
                    out_h, out_w, out_w_log2, out_hw_log2);
          }
        },
        "CUDA DepthwiseConv2dBackwardWeight");
    return grad_weight;
  }

  const size_t elem_bytes = kDataTypeToSize.at(compute_dtype);
  const auto *x_bytes = static_cast<const uint8_t *>(input->DataPtr());
  const auto *dy_bytes =
      static_cast<const uint8_t *>(grad_out_promoted->DataPtr());
  const int64_t x_sample_bytes =
      in_c * in_h * in_w * static_cast<int64_t>(elem_bytes);
  const int64_t dy_sample_bytes =
      out_c * out_hw * static_cast<int64_t>(elem_bytes);
  const bool is_1x1_direct =
      (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && padding_h == 0 &&
       padding_w == 0);
  const bool can_winograd =
      (groups == 1 && kh == 3 && kw == 3 && stride_h == 1 && stride_w == 1 &&
       padding_h == 1 && padding_w == 1 && in_h == out_h && in_w == out_w &&
       in_h >= 2 && in_w >= 2 && output_dtype == DataType::kFLOAT32);
  const int64_t tiles_h = (in_h + 1) / 2;
  const int64_t tiles_w = (in_w + 1) / 2;
  const int64_t tiles_hw = tiles_h * tiles_w;
  const bool use_winograd =
      can_winograd && (algo == Conv2dAlgo::kWinograd ||
                       (algo == Conv2dAlgo::kAuto && in_c >= 16 &&
                        out_c >= 16 && n * tiles_hw >= 64));

  // Path W: Winograd F(2x2, 3x3) BackwardWeight (eliminates 9x Im2Col + 2.25x
  // fewer GEMM FLOPs + Split-K batched GEMM to saturate wide GPUs when C_in /
  // C_out are small and K = cur_n * tiles_hw is large).
  if (use_winograd) {
    const int64_t chunk_n =
        ComputeBatchChunkSize(n, 16 * (in_c + out_c) * tiles_hw, compute_dtype);
    const int64_t first_n = std::min(chunk_n, n);
    constexpr int64_t kMaxSplitKBytes = 8LL * 1024LL * 1024LL;
    const int split_k = ChooseBwdWeightSplitK(
        in_c, out_c, first_n * tiles_hw, /*base_batches=*/16, kMaxSplitKBytes,
        /*min_k_slice=*/256, /*elem_bytes=*/sizeof(float));

    auto v_buf = std::make_shared<Tensor>(
        std::vector<int64_t>{16, in_c, chunk_n * tiles_hw}, compute_dtype,
        device);
    auto e_buf = std::make_shared<Tensor>(
        std::vector<int64_t>{16, out_c, chunk_n * tiles_hw}, compute_dtype,
        device);
    auto m_dw = std::make_shared<Tensor>(
        std::vector<int64_t>{split_k * 16, out_c, in_c}, DataType::kFLOAT32,
        device);

    const int tiles_w_log2 = Log2IfPowerOfTwo(tiles_w);
    const int tiles_hw_log2 = Log2IfPowerOfTwo(tiles_hw);
    for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
      const int64_t cur_n = std::min(chunk_n, n - n_start);
      const int64_t p_total = cur_n * tiles_hw;
      const int p_total_log2 = Log2IfPowerOfTwo(p_total);
      const int cur_split_k = (p_total % split_k == 0) ? split_k : 1;
      const int64_t k_slice = p_total / cur_split_k;
      const int k_slice_log2 = Log2IfPowerOfTwo(k_slice);
      const void *x_chunk = x_bytes + n_start * x_sample_bytes;
      const void *dy_chunk = dy_bytes + n_start * dy_sample_bytes;

      const int v_blocks =
          static_cast<int>((in_c * p_total + kThreads - 1) / kThreads);
      const int e_blocks =
          static_cast<int>((out_c * p_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            WinogradF2x3InputTransformKernel<<<v_blocks, kThreads, 0,
                                               cuda_stream>>>(
                static_cast<const T *>(x_chunk),
                static_cast<T *>(v_buf->DataPtr()), cur_n, in_c, in_h, in_w,
                tiles_h, tiles_w, tiles_w_log2, tiles_hw_log2, p_total_log2,
                cur_split_k, k_slice_log2);
            WinogradF2x3GradOutputTransformKernel<<<e_blocks, kThreads, 0,
                                                    cuda_stream>>>(
                static_cast<const T *>(dy_chunk),
                static_cast<T *>(e_buf->DataPtr()), cur_n, out_c, out_h, out_w,
                tiles_h, tiles_w, tiles_w_log2, tiles_hw_log2, p_total_log2,
                cur_split_k, k_slice_log2);
          },
          "CUDA WinogradTransform BackwardWeight");

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(in_c),
              .n = static_cast<int>(out_c),
              .k = static_cast<int>(k_slice),
              .A = v_buf->DataPtr(),
              .lda = static_cast<int>(k_slice),
              .B = e_buf->DataPtr(),
              .ldb = static_cast<int>(k_slice),
              .C = m_dw->DataPtr(),
              .ldc = static_cast<int>(in_c),
              .alpha = 1.0f,
              .beta = n_start == 0 ? 0.0f : 1.0f,
              .batch_count = 16 * cur_split_k,
              .stride_a = static_cast<long long>(in_c * k_slice),
              .stride_b = static_cast<long long>(out_c * k_slice),
              .stride_c = static_cast<long long>(out_c * in_c),
              .input_dtype = compute_dtype,
              .output_dtype = DataType::kFLOAT32,
          });
    }

    const int dw_blocks =
        static_cast<int>((out_c * in_c + kThreads - 1) / kThreads);
    WinogradF2x3GradWeightTransformKernel<<<dw_blocks, kThreads, 0,
                                            cuda_stream>>>(
        static_cast<const float *>(m_dw->DataPtr()),
        static_cast<float *>(grad_weight->DataPtr()), out_c, in_c, split_k);
    return grad_weight;
  }

  if (groups == 1) {
    // Pack chunk into [C_out, cur_n * out_hw] and [K, cur_n * out_hw] so each
    // chunk runs a single large GEMM (or Split-K strided-batched GEMM when
    // M*N is small and K = cur_n * out_hw is huge).
    const int64_t chunk_n =
        ComputeBatchChunkSize(n, (k_per_g + out_c) * out_hw, compute_dtype);
    const int64_t first_n = std::min(chunk_n, n);
    constexpr int64_t kMaxSplitKBytes = 8LL * 1024LL * 1024LL;
    // For single-GEMM (batch_count=1) packed layers, cuBLAS already applies
    // internal split-K on medium shapes; only apply explicit strided-batched
    // Split-K on ultra-skinny stem layers (e.g. 3x3 stem C_in=3 -> C_out=32/64
    // with huge K >= 32768) where cuBLAS falls back to a 1-block gemmSN kernel.
    const int split_k =
        (output_dtype == DataType::kFLOAT32 && k_per_g * out_c <= 2048 &&
         first_n * out_hw >= 32768)
            ? ChooseBwdWeightSplitK(k_per_g, out_c, first_n * out_hw,
                                    /*base_batches=*/1, kMaxSplitKBytes,
                                    /*min_k_slice=*/512,
                                    /*elem_bytes=*/sizeof(float))
            : 1;
    std::shared_ptr<Tensor> partial_dw =
        split_k > 1 ? std::make_shared<Tensor>(
                          std::vector<int64_t>{split_k, out_c * k_per_g},
                          DataType::kFLOAT32, device)
                    : nullptr;

    auto col_packed = (is_1x1_direct && chunk_n == 1)
                          ? nullptr
                          : std::make_shared<Tensor>(
                                std::vector<int64_t>{k_per_g, chunk_n * out_hw},
                                compute_dtype, device);
    auto dy_packed = chunk_n > 1
                         ? std::make_shared<Tensor>(
                               std::vector<int64_t>{out_c, chunk_n * out_hw},
                               compute_dtype, device)
                         : nullptr;

    for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
      const int64_t cur_n = std::min(chunk_n, n - n_start);
      const void *x_chunk = x_bytes + n_start * x_sample_bytes;
      const void *dy_chunk = dy_bytes + n_start * dy_sample_bytes;
      const int64_t bs = cur_n * out_hw;

      const void *a_ptr = x_chunk;
      const void *b_ptr = dy_chunk;
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            if (cur_n > 1) {
              LaunchTransposeBCStoCBS(static_cast<const T *>(dy_chunk),
                                      static_cast<T *>(dy_packed->DataPtr()),
                                      cur_n, out_c, out_hw, out_hw_log2,
                                      out_c_log2, cuda_stream);
            }

            if (is_1x1_direct) {
              if (cur_n > 1) {
                LaunchTransposeBCStoCBS(static_cast<const T *>(x_chunk),
                                        static_cast<T *>(col_packed->DataPtr()),
                                        cur_n, in_c, out_hw, out_hw_log2,
                                        in_c_log2, cuda_stream);
              }
            } else {
              const int col_blocks =
                  static_cast<int>((k_per_g * bs + kThreads - 1) / kThreads);
              Im2ColPackedKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(x_chunk),
                  static_cast<T *>(col_packed->DataPtr()), cur_n, in_c, in_h,
                  in_w, kh, kw, stride_h, stride_w, padding_h, padding_w, out_h,
                  out_w, out_w_log2, out_hw_log2);
            }
          },
          "CUDA Pack Conv2dBackwardWeight");

      if (!is_1x1_direct || cur_n > 1) {
        a_ptr = col_packed->DataPtr();
      }
      if (cur_n > 1) {
        b_ptr = dy_packed->DataPtr();
      }

      const int cur_split_k = (split_k > 1 && bs % split_k == 0) ? split_k : 1;
      const int64_t k_slice = bs / cur_split_k;
      void *c_ptr =
          split_k > 1 ? partial_dw->DataPtr() : grad_weight->DataPtr();

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(k_per_g),
              .n = static_cast<int>(out_c),
              .k = static_cast<int>(k_slice),
              .A = a_ptr,
              .lda = static_cast<int>(bs),
              .B = b_ptr,
              .ldb = static_cast<int>(bs),
              .C = c_ptr,
              .ldc = static_cast<int>(k_per_g),
              .alpha = 1.0f,
              .beta = n_start == 0 ? 0.0f : 1.0f,
              .batch_count = cur_split_k,
              .stride_a =
                  cur_split_k > 1 ? static_cast<long long>(k_slice) : 0LL,
              .stride_b =
                  cur_split_k > 1 ? static_cast<long long>(k_slice) : 0LL,
              .stride_c = cur_split_k > 1
                              ? static_cast<long long>(out_c * k_per_g)
                              : 0LL,
              .input_dtype = compute_dtype,
              .output_dtype = output_dtype,
          });
    }
    if (split_k > 1) {
      const int64_t elems = out_c * k_per_g;
      const int r_blocks = static_cast<int>((elems + kThreads - 1) / kThreads);
      ReduceSplitKFloatKernel<<<r_blocks, kThreads, 0, cuda_stream>>>(
          static_cast<const float *>(partial_dw->DataPtr()),
          static_cast<float *>(grad_weight->DataPtr()), elems, split_k);
    }
    return grad_weight;
  }

  // Path C2: general grouped convolution backward weight.
  std::shared_ptr<Tensor> col_buf =
      is_1x1_direct ? nullptr
                    : std::make_shared<Tensor>(
                          std::vector<int64_t>{groups * k_per_g, out_hw},
                          compute_dtype, device);

  for (int64_t ni = 0; ni < n; ++ni) {
    const void *x_n = x_bytes + ni * x_sample_bytes;
    const void *dy_n = dy_bytes + ni * dy_sample_bytes;
    const void *a_ptr = x_n;

    if (!is_1x1_direct) {
      const int64_t col_total = groups * k_per_g * out_hw;
      const int num_blocks =
          static_cast<int>((col_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            Im2ColBatchedKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(x_n),
                static_cast<T *>(col_buf->DataPtr()), 1, in_c, in_h, in_w, kh,
                kw, stride_h, stride_w, padding_h, padding_w, out_h, out_w);
          },
          "CUDA Im2ColGrouped BackwardWeight");
      a_ptr = col_buf->DataPtr();
    }

    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(k_per_g),
            .n = static_cast<int>(out_c_per_g),
            .k = static_cast<int>(out_hw),
            .A = a_ptr,
            .lda = static_cast<int>(out_hw),
            .B = dy_n,
            .ldb = static_cast<int>(out_hw),
            .C = grad_weight->DataPtr(),
            .ldc = static_cast<int>(k_per_g),
            .alpha = 1.0f,
            .beta = ni == 0 ? 0.0f : 1.0f,
            .batch_count = static_cast<int>(groups),
            .stride_a = static_cast<long long>(k_per_g * out_hw),
            .stride_b = static_cast<long long>(out_c_per_g * out_hw),
            .stride_c = static_cast<long long>(out_c_per_g * k_per_g),
            .input_dtype = compute_dtype,
            .output_dtype = output_dtype,
        });
  }

  return grad_weight;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Conv2dBackwardInputWeight(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &weight,
                          const std::shared_ptr<Tensor> &grad_output,
                          int64_t stride_h, int64_t stride_w, int64_t padding_h,
                          int64_t padding_w, int64_t groups) {
  const auto shape = nn::vision::ValidateConv2dInputs(
      input, weight, /*bias=*/nullptr, stride_h, stride_w, padding_h, padding_w,
      groups, "Conv2dBackwardInputWeight");
  const auto dy_shape =
      nn::vision::ValidateNCHWInput(grad_output, "Conv2dBackwardInputWeight");
  CHECK_EQ(dy_shape.n, shape.input.n);
  CHECK_EQ(dy_shape.c, shape.out_channels);
  CHECK_EQ(dy_shape.h, shape.out_h);
  CHECK_EQ(dy_shape.w, shape.out_w);

  const int64_t n = shape.input.n;
  const int64_t in_c = shape.input.c;
  const int64_t in_h = shape.input.h;
  const int64_t in_w = shape.input.w;
  const int64_t out_c = shape.out_channels;
  const int64_t in_c_per_g = shape.in_channels_per_group;
  const int64_t kh = shape.kernel_h;
  const int64_t kw = shape.kernel_w;
  const int64_t out_h = shape.out_h;
  const int64_t out_w = shape.out_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t k_per_g = in_c_per_g * kh * kw;

  const auto device = input->GetDevice();
  const auto compute_dtype = input->Dtype();
  const auto dx_output_dtype = compute_dtype;
  const auto dw_output_dtype = (compute_dtype == DataType::kBFLOAT16 ||
                                compute_dtype == DataType::kFLOAT16)
                                   ? DataType::kFLOAT32
                                   : compute_dtype;
  const Conv2dAlgo algo = GetConv2dAlgo();
  const bool prefer_packed =
      (algo != Conv2dAlgo::kBatched && algo != Conv2dAlgo::kNaive);
  const bool is_depthwise = (groups == in_c && out_c == in_c);
  const bool is_1x1_direct =
      (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && padding_h == 0 &&
       padding_w == 0);
  const bool can_winograd =
      (groups == 1 && kh == 3 && kw == 3 && stride_h == 1 && stride_w == 1 &&
       padding_h == 1 && padding_w == 1 && in_h == out_h && in_w == out_w &&
       in_h >= 2 && in_w >= 2 && dw_output_dtype == DataType::kFLOAT32);
  const int64_t tiles_h = (in_h + 1) / 2;
  const int64_t tiles_w = (in_w + 1) / 2;
  const int64_t tiles_hw = tiles_h * tiles_w;
  const bool use_winograd =
      can_winograd && (algo == Conv2dAlgo::kWinograd ||
                       (algo == Conv2dAlgo::kAuto && in_c >= 16 &&
                        out_c >= 16 && n * tiles_hw >= 64));

  bool use_cudnn_candidate = false;
#ifdef USE_CUDNN_VISION
  use_cudnn_candidate =
      (nn::vision::GetCudnnVisionMode() != nn::vision::CudnnVisionMode::kOff &&
       algo == Conv2dAlgo::kAuto && groups == 1 && in_c > 1 &&
       compute_dtype == DataType::kFLOAT32);
#endif

  // Fuse dX + dW for standard packed Conv2d when both passes pack grad_output
  // into [C_out, cur_n * out_hw], eliminating the duplicate dy transpose and
  // reusing the temporary column/packed buffer between dX and dW.
  const bool can_fuse_packed =
      (groups == 1 && !is_depthwise && prefer_packed && !use_cudnn_candidate &&
       n > 1 && weight->Dtype() == compute_dtype &&
       ((is_1x1_direct && out_hw <= 128) || (!is_1x1_direct && !use_winograd)));

  if (!can_fuse_packed) {
    auto grad_input =
        Conv2dBackwardInput(weight, grad_output, input->Dims(), stride_h,
                            stride_w, padding_h, padding_w, groups);
    auto grad_weight =
        Conv2dBackwardWeight(input, grad_output, weight->Dims(), stride_h,
                             stride_w, padding_h, padding_w, groups);
    return {std::move(grad_input), std::move(grad_weight)};
  }

  auto grad_out_promoted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), dx_output_dtype, device);
  auto grad_weight =
      std::make_shared<Tensor>(weight->Dims(), dw_output_dtype, device);

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  const int out_w_log2 = Log2IfPowerOfTwo(out_w);
  const int out_hw_log2 = Log2IfPowerOfTwo(out_hw);
  const int out_c_log2 = Log2IfPowerOfTwo(out_c);
  const int in_c_log2 = Log2IfPowerOfTwo(in_c);
  const int in_h_log2 = Log2IfPowerOfTwo(in_h);
  const int in_w_log2 = Log2IfPowerOfTwo(in_w);

  const size_t elem_bytes = kDataTypeToSize.at(compute_dtype);
  const auto *x_bytes = static_cast<const uint8_t *>(input->DataPtr());
  const auto *dy_bytes =
      static_cast<const uint8_t *>(grad_out_promoted->DataPtr());
  auto *dx_bytes = static_cast<uint8_t *>(grad_input->DataPtr());
  const int64_t x_sample_bytes =
      in_c * in_h * in_w * static_cast<int64_t>(elem_bytes);
  const int64_t dy_sample_bytes =
      out_c * out_hw * static_cast<int64_t>(elem_bytes);
  const int64_t dx_sample_bytes = x_sample_bytes;

  const int64_t chunk_n =
      ComputeBatchChunkSize(n, (out_c + k_per_g) * out_hw, compute_dtype);
  const int64_t first_n = std::min(chunk_n, n);
  constexpr int64_t kMaxSplitKBytes = 8LL * 1024LL * 1024LL;
  const int split_k =
      (dw_output_dtype == DataType::kFLOAT32 && k_per_g * out_c <= 2048 &&
       first_n * out_hw >= 32768)
          ? ChooseBwdWeightSplitK(k_per_g, out_c, first_n * out_hw,
                                  /*base_batches=*/1, kMaxSplitKBytes,
                                  /*min_k_slice=*/512,
                                  /*elem_bytes=*/sizeof(float))
          : 1;
  std::shared_ptr<Tensor> partial_dw =
      split_k > 1 ? std::make_shared<Tensor>(
                        std::vector<int64_t>{split_k, out_c * k_per_g},
                        DataType::kFLOAT32, device)
                  : nullptr;

  auto dy_packed = chunk_n > 1
                       ? std::make_shared<Tensor>(
                             std::vector<int64_t>{out_c, chunk_n * out_hw},
                             compute_dtype, device)
                       : nullptr;
  auto scratch_col = (is_1x1_direct && chunk_n == 1)
                         ? nullptr
                         : std::make_shared<Tensor>(
                               std::vector<int64_t>{k_per_g, chunk_n * out_hw},
                               compute_dtype, device);
  const bool is_3x3_s2_p1 = (kh == 3 && kw == 3 && stride_h == 2 &&
                             stride_w == 2 && padding_h == 1 && padding_w == 1);

  for (int64_t n_start = 0; n_start < n; n_start += chunk_n) {
    const int64_t cur_n = std::min(chunk_n, n - n_start);
    const int64_t bs = cur_n * out_hw;
    const void *x_chunk = x_bytes + n_start * x_sample_bytes;
    const void *dy_chunk = dy_bytes + n_start * dy_sample_bytes;
    void *dx_chunk = dx_bytes + n_start * dx_sample_bytes;

    // 1) Transpose grad_output once per chunk and share across dX and dW.
    const void *dy_ptr = dy_chunk;
    if (cur_n > 1) {
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            LaunchTransposeBCStoCBS(static_cast<const T *>(dy_chunk),
                                    static_cast<T *>(dy_packed->DataPtr()),
                                    cur_n, out_c, out_hw, out_hw_log2,
                                    out_c_log2, cuda_stream);
          },
          "CUDA PackDY Conv2dBackwardInputWeight");
      dy_ptr = dy_packed->DataPtr();
    }

    // 2) Compute dX into scratch_col (or dx_chunk directly for 1x1 cur_n == 1),
    // then unpack / Col2Im to dx_chunk.
    void *dx_c_ptr =
        (is_1x1_direct && cur_n == 1) ? dx_chunk : scratch_col->DataPtr();
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kTranspose,
            .m = static_cast<int>(bs),
            .n = static_cast<int>(k_per_g),
            .k = static_cast<int>(out_c),
            .A = dy_ptr,
            .lda = static_cast<int>(bs),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(k_per_g),
            .C = dx_c_ptr,
            .ldc = static_cast<int>(bs),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = 1,
            .input_dtype = compute_dtype,
            .output_dtype = dx_output_dtype,
        });

    if (is_1x1_direct) {
      if (cur_n > 1) {
        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            dx_output_dtype,
            [=]<typename T>() {
              LaunchUnpackCBStoBCS(
                  static_cast<const T *>(scratch_col->DataPtr()),
                  static_cast<const T *>(nullptr), static_cast<T *>(dx_chunk),
                  cur_n, in_c, out_hw, out_hw_log2, in_c_log2, cuda_stream);
            },
            "CUDA Unpack1x1 Conv2dBackwardInputWeight");
      }
    } else {
      const int64_t dx_total = cur_n * in_c * in_h * in_w;
      const int num_blocks =
          static_cast<int>((dx_total + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dx_output_dtype,
          [=]<typename T>() {
            if (is_3x3_s2_p1) {
              Col2ImPacked3x3S2P1Kernel<<<num_blocks, kThreads, 0,
                                          cuda_stream>>>(
                  static_cast<const T *>(scratch_col->DataPtr()),
                  static_cast<T *>(dx_chunk), cur_n, in_c, in_h, in_w, out_h,
                  out_w, in_w_log2, in_h_log2, in_c_log2);
            } else {
              Col2ImPackedKernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(scratch_col->DataPtr()),
                  static_cast<T *>(dx_chunk), cur_n, in_c, in_h, in_w, kh, kw,
                  stride_h, stride_w, padding_h, padding_w, out_h, out_w,
                  in_w_log2, in_h_log2, in_c_log2);
            }
          },
          "CUDA Col2ImPacked Conv2dBackwardInputWeight");
    }

    // 3) Pack input into the same scratch_col buffer and compute dW reusing
    // dy_ptr.
    const void *a_ptr = x_chunk;
    if (is_1x1_direct) {
      if (cur_n > 1) {
        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            compute_dtype,
            [=]<typename T>() {
              LaunchTransposeBCStoCBS(static_cast<const T *>(x_chunk),
                                      static_cast<T *>(scratch_col->DataPtr()),
                                      cur_n, in_c, out_hw, out_hw_log2,
                                      in_c_log2, cuda_stream);
            },
            "CUDA PackX1x1 Conv2dBackwardInputWeight");
        a_ptr = scratch_col->DataPtr();
      }
    } else {
      const int col_blocks =
          static_cast<int>((k_per_g * bs + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          compute_dtype,
          [=]<typename T>() {
            Im2ColPackedKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(x_chunk),
                static_cast<T *>(scratch_col->DataPtr()), cur_n, in_c, in_h,
                in_w, kh, kw, stride_h, stride_w, padding_h, padding_w, out_h,
                out_w, out_w_log2, out_hw_log2);
          },
          "CUDA Im2ColPacked Conv2dBackwardInputWeight");
      a_ptr = scratch_col->DataPtr();
    }

    const int cur_split_k = (split_k > 1 && bs % split_k == 0) ? split_k : 1;
    const int64_t k_slice = bs / cur_split_k;
    void *dw_c_ptr =
        split_k > 1 ? partial_dw->DataPtr() : grad_weight->DataPtr();

    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(k_per_g),
            .n = static_cast<int>(out_c),
            .k = static_cast<int>(k_slice),
            .A = a_ptr,
            .lda = static_cast<int>(bs),
            .B = dy_ptr,
            .ldb = static_cast<int>(bs),
            .C = dw_c_ptr,
            .ldc = static_cast<int>(k_per_g),
            .alpha = 1.0f,
            .beta = n_start == 0 ? 0.0f : 1.0f,
            .batch_count = cur_split_k,
            .stride_a = cur_split_k > 1 ? static_cast<long long>(k_slice) : 0LL,
            .stride_b = cur_split_k > 1 ? static_cast<long long>(k_slice) : 0LL,
            .stride_c =
                cur_split_k > 1 ? static_cast<long long>(out_c * k_per_g) : 0LL,
            .input_dtype = compute_dtype,
            .output_dtype = dw_output_dtype,
        });
  }

  if (split_k > 1) {
    const int64_t elems = out_c * k_per_g;
    const int r_blocks = static_cast<int>((elems + kThreads - 1) / kThreads);
    ReduceSplitKFloatKernel<<<r_blocks, kThreads, 0, cuda_stream>>>(
        static_cast<const float *>(partial_dw->DataPtr()),
        static_cast<float *>(grad_weight->DataPtr()), elems, split_k);
  }

  return {std::move(grad_input), std::move(grad_weight)};
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  const auto dy_shape =
      nn::vision::ValidateNCHWInput(grad_output, "Conv2dBackwardBias");
  const int64_t n = dy_shape.n;
  const int64_t out_c = dy_shape.c;
  const int64_t out_hw = dy_shape.h * dy_shape.w;

  const auto device = grad_output->GetDevice();
  const auto compute_dtype = grad_output->Dtype();
  const auto output_dtype = (compute_dtype == DataType::kBFLOAT16 ||
                             compute_dtype == DataType::kFLOAT16)
                                ? DataType::kFLOAT32
                                : compute_dtype;
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_c},
                                            output_dtype, device);

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  const int out_hw_log2 = Log2IfPowerOfTwo(out_hw);
  constexpr int kBlockSize = 256;
  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      compute_dtype,
      [=]<typename T>() {
        if (output_dtype == DataType::kFLOAT32) {
          Conv2dBackwardBiasKernel<kBlockSize, T, float>
              <<<static_cast<int>(out_c), kBlockSize, 0, cuda_stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<float *>(grad_bias->DataPtr()), n, out_c, out_hw,
                  out_hw_log2);
        } else {
          Conv2dBackwardBiasKernel<kBlockSize, T, T>
              <<<static_cast<int>(out_c), kBlockSize, 0, cuda_stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<T *>(grad_bias->DataPtr()), n, out_c, out_hw,
                  out_hw_log2);
        }
      },
      "CUDA Conv2dBackwardBias");

  return grad_bias;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV2D_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInputWeight)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CUDA_CONV2D_KERNEL
