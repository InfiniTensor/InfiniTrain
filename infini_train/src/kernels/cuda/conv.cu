#include "infini_train/include/autograd/conv.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/gemm.h"
#ifdef USE_CUDNN
#include "infini_train/src/kernels/cuda/common/cudnn.cuh"
#endif
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

constexpr size_t kMaxIm2ColWorkspaceBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxCustomConvWorkspaceBytes = 320ULL * 1024ULL * 1024ULL;

std::atomic<int64_t> g_auto_depthwise_fwd_calls{0};
std::atomic<int64_t> g_auto_depthwise_bwd_calls{0};
std::atomic<int64_t> g_cudnn_findex_calls{0};
std::atomic<int64_t> g_cudnn_plan_cache_hits{0};

inline size_t AlignUp256(size_t bytes) { return (bytes + 255ULL) & ~255ULL; }

inline bool MulSizeChecked(size_t a, size_t b, size_t *out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    return false;
  }
  *out = a * b;
  return true;
}

template <typename T>
__global__ void WinogradFilterTransform3x3Kernel(const T *__restrict__ w_ptr,
                                                 float *__restrict__ u_ptr,
                                                 int64_t out_ch, int64_t in_ch,
                                                 bool flip_and_transpose) {
  const int64_t total = out_ch * in_ch;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t oc = idx / in_ch;
    const int64_t ic = idx % in_ch;
    float g[3][3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const int64_t w_idx =
            flip_and_transpose
                ? ((ic * out_ch + oc) * 9 + (2 - r) * 3 + (2 - c))
                : ((oc * in_ch + ic) * 9 + r * 3 + c);
        g[r][c] = common::cuda::Cast<float>(w_ptr[w_idx]);
      }
    }

    float tmp[4][3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      tmp[0][c] = g[0][c];
      tmp[1][c] = 0.5f * (g[0][c] + g[1][c] + g[2][c]);
      tmp[2][c] = 0.5f * (g[0][c] - g[1][c] + g[2][c]);
      tmp[3][c] = g[2][c];
    }

    const int64_t mat_stride = out_ch * in_ch;
    const int64_t base = oc * in_ch + ic;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float u0 = tmp[i][0];
      const float u1 = 0.5f * (tmp[i][0] + tmp[i][1] + tmp[i][2]);
      const float u2 = 0.5f * (tmp[i][0] - tmp[i][1] + tmp[i][2]);
      const float u3 = tmp[i][2];
      u_ptr[(i * 4 + 0) * mat_stride + base] = u0;
      u_ptr[(i * 4 + 1) * mat_stride + base] = u1;
      u_ptr[(i * 4 + 2) * mat_stride + base] = u2;
      u_ptr[(i * 4 + 3) * mat_stride + base] = u3;
    }
  }
}

template <typename T>
__global__ void WinogradInputTransform3x3Kernel(
    const T *__restrict__ in_ptr, float *__restrict__ v_ptr, int64_t cur_n,
    int64_t in_ch, int64_t h, int64_t w, int64_t tiles_h, int64_t tiles_w) {
  const int64_t tiles_per_sample = tiles_h * tiles_w;
  const int64_t p_dim = cur_n * tiles_per_sample;
  const int64_t total = in_ch * p_dim;
  const int64_t hw = h * w;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t ci = idx / p_dim;
    const int64_t tile_p = idx % p_dim;
    const int64_t sub_n = tile_p / tiles_per_sample;
    const int64_t t_rem = tile_p % tiles_per_sample;
    const int64_t oh = (t_rem / tiles_w) * 2;
    const int64_t ow = (t_rem % tiles_w) * 2;
    const T *plane = in_ptr + (sub_n * in_ch + ci) * hw;

    float d[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int64_t ih = oh - 1 + r;
      const bool row_ok = (ih >= 0 && ih < h);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int64_t iw = ow - 1 + c;
        d[r][c] = (row_ok && iw >= 0 && iw < w)
                      ? common::cuda::Cast<float>(plane[ih * w + iw])
                      : 0.0f;
      }
    }

    float tmp[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      tmp[0][c] = d[0][c] - d[2][c];
      tmp[1][c] = d[1][c] + d[2][c];
      tmp[2][c] = d[2][c] - d[1][c];
      tmp[3][c] = d[1][c] - d[3][c];
    }

    const int64_t mat_stride = in_ch * p_dim;
    const int64_t base = ci * p_dim + tile_p;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v0 = tmp[i][0] - tmp[i][2];
      const float v1 = tmp[i][1] + tmp[i][2];
      const float v2 = tmp[i][2] - tmp[i][1];
      const float v3 = tmp[i][1] - tmp[i][3];
      v_ptr[(i * 4 + 0) * mat_stride + base] = v0;
      v_ptr[(i * 4 + 1) * mat_stride + base] = v1;
      v_ptr[(i * 4 + 2) * mat_stride + base] = v2;
      v_ptr[(i * 4 + 3) * mat_stride + base] = v3;
    }
  }
}

template <typename T>
__global__ void WinogradOutputTransform3x3Kernel(
    const float *__restrict__ m_ptr, const T *__restrict__ bias_ptr,
    T *__restrict__ out_ptr, int64_t cur_n, int64_t out_ch, int64_t h,
    int64_t w, int64_t tiles_h, int64_t tiles_w) {
  const int64_t tiles_per_sample = tiles_h * tiles_w;
  const int64_t p_dim = cur_n * tiles_per_sample;
  const int64_t total = out_ch * p_dim;
  const int64_t hw = h * w;
  const int64_t mat_stride = out_ch * p_dim;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t co = idx / p_dim;
    const int64_t tile_p = idx % p_dim;
    const int64_t sub_n = tile_p / tiles_per_sample;
    const int64_t t_rem = tile_p % tiles_per_sample;
    const int64_t oh = (t_rem / tiles_w) * 2;
    const int64_t ow = (t_rem % tiles_w) * 2;
    const int64_t base = co * p_dim + tile_p;

    float m[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        m[i][j] = m_ptr[(i * 4 + j) * mat_stride + base];
      }
    }

    float tmp[2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      tmp[0][j] = m[0][j] + m[1][j] + m[2][j];
      tmp[1][j] = m[1][j] - m[2][j] - m[3][j];
    }

    const float bias_val =
        bias_ptr ? common::cuda::Cast<float>(bias_ptr[co]) : 0.0f;
    T *plane = out_ptr + (sub_n * out_ch + co) * hw;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int64_t oy = oh + r;
      if (oy < h) {
        const float y0 = tmp[r][0] + tmp[r][1] + tmp[r][2] + bias_val;
        const float y1 = tmp[r][1] - tmp[r][2] - tmp[r][3] + bias_val;
        if (ow < w) {
          plane[oy * w + ow] = common::cuda::Cast<T>(y0);
        }
        if (ow + 1 < w) {
          plane[oy * w + ow + 1] = common::cuda::Cast<T>(y1);
        }
      }
    }
  }
}

template <typename T>
__global__ void WinogradGradTransform3x3Kernel(
    const T *__restrict__ dy_ptr, float *__restrict__ y_ptr, int64_t cur_n,
    int64_t out_ch, int64_t h, int64_t w, int64_t tiles_h, int64_t tiles_w) {
  const int64_t tiles_per_sample = tiles_h * tiles_w;
  const int64_t p_dim = cur_n * tiles_per_sample;
  const int64_t total = out_ch * p_dim;
  const int64_t hw = h * w;
  const int64_t mat_stride = out_ch * p_dim;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    const int64_t co = idx / p_dim;
    const int64_t tile_p = idx % p_dim;
    const int64_t sub_n = tile_p / tiles_per_sample;
    const int64_t t_rem = tile_p % tiles_per_sample;
    const int64_t oh = (t_rem / tiles_w) * 2;
    const int64_t ow = (t_rem % tiles_w) * 2;
    const T *plane = dy_ptr + (sub_n * out_ch + co) * hw;

    float dy[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int64_t oy = oh + r;
      const bool row_ok = (oy < h);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int64_t ox = ow + c;
        dy[r][c] = (row_ok && ox < w)
                       ? common::cuda::Cast<float>(plane[oy * w + ox])
                       : 0.0f;
      }
    }

    float tmp[4][2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      tmp[0][c] = dy[0][c];
      tmp[1][c] = dy[0][c] + dy[1][c];
      tmp[2][c] = dy[0][c] - dy[1][c];
      tmp[3][c] = -dy[1][c];
    }

    const int64_t base = co * p_dim + tile_p;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y_ptr[(i * 4 + 0) * mat_stride + base] = tmp[i][0];
      y_ptr[(i * 4 + 1) * mat_stride + base] = tmp[i][0] + tmp[i][1];
      y_ptr[(i * 4 + 2) * mat_stride + base] = tmp[i][0] - tmp[i][1];
      y_ptr[(i * 4 + 3) * mat_stride + base] = -tmp[i][1];
    }
  }
}

template <typename T>
__global__ void WinogradWeightOutputTransform3x3Kernel(
    const float *__restrict__ m_ptr, T *__restrict__ dw_ptr, int64_t out_ch,
    int64_t in_ch) {
  const int64_t total = out_ch * in_ch;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += grid_stride) {
    float m[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        m[i][j] = m_ptr[(i * 4 + j) * total + idx];
      }
    }

    float tmp[3][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float s = 0.5f * (m[1][j] + m[2][j]);
      tmp[0][j] = m[0][j] + s;
      tmp[1][j] = 0.5f * (m[1][j] - m[2][j]);
      tmp[2][j] = s + m[3][j];
    }

    T *w_out = dw_ptr + idx * 9;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      const float s = 0.5f * (tmp[r][1] + tmp[r][2]);
      w_out[r * 3 + 0] = common::cuda::Cast<T>(tmp[r][0] + s);
      w_out[r * 3 + 1] = common::cuda::Cast<T>(0.5f * (tmp[r][1] - tmp[r][2]));
      w_out[r * 3 + 2] = common::cuda::Cast<T>(s + tmp[r][3]);
    }
  }
}

int64_t ComputeConvOutDimCuda(int64_t in_dim, int64_t kernel, int64_t stride,
                              int64_t pad, int64_t dilation) {
  const int64_t numer = in_dim + 2 * pad - dilation * (kernel - 1) - 1;
  CHECK_GE(numer, 0) << "Conv2d kernel exceeds padded input size";
  const int64_t out_dim = numer / stride + 1;
  CHECK_GT(out_dim, 0);
  return out_dim;
}

template <typename T>
__global__ void AddConvBiasNCHWKernel(T *__restrict__ out_ptr,
                                      const T *__restrict__ bias_ptr,
                                      int64_t total_elems, int64_t c_out,
                                      int64_t out_hw) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_elems; idx += grid_stride) {
    const int64_t co = (idx / out_hw) % c_out;
    const float v = common::cuda::Cast<float>(out_ptr[idx]) +
                    common::cuda::Cast<float>(bias_ptr[co]);
    out_ptr[idx] = common::cuda::Cast<T>(v);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void Conv2dBackwardBiasKernel(const T *__restrict__ go_ptr,
                                         T *__restrict__ gb_ptr,
                                         int64_t n_batch, int64_t c_out,
                                         int64_t out_hw) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t count = n_batch * out_hw;
  for (int64_t co = blockIdx.x; co < c_out; co += gridDim.x) {
    float local_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < count; i += BLOCK_SIZE) {
      const int64_t n = i / out_hw;
      const int64_t s = i % out_hw;
      const int64_t offset = (n * c_out + co) * out_hw + s;
      local_sum += common::cuda::Cast<float>(go_ptr[offset]);
    }
    const float reduced = BlockReduce(temp_storage).Sum(local_sum);
    if (threadIdx.x == 0) {
      gb_ptr[co] = common::cuda::Cast<T>(reduced);
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void DepthwiseConv2d3x3ForwardKernel(
    const T *__restrict__ in_ptr, const T *__restrict__ w_ptr,
    const T *__restrict__ bias_ptr, T *__restrict__ out_ptr, int64_t total_out,
    int64_t c_in, int64_t c_out, int64_t c_mul, int64_t in_h, int64_t in_w,
    int64_t out_h, int64_t out_w, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_out; idx += grid_stride) {
    const int64_t rem_s = idx % out_hw;
    const int64_t plane = idx / out_hw;
    const int64_t n = plane / c_out;
    const int64_t co = plane % c_out;
    const int64_t ci = co / c_mul;
    const int64_t oh = rem_s / out_w;
    const int64_t ow = rem_s % out_w;

    const T *im_channel = in_ptr + (n * c_in + ci) * in_hw;
    const T *w_filter = w_ptr + co * 9;
    float acc = bias_ptr ? common::cuda::Cast<float>(bias_ptr[co]) : 0.0f;

#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int64_t ih = oh * stride_h - pad_h + ky;
      if (ih >= 0 && ih < in_h) {
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
          const int64_t iw = ow * stride_w - pad_w + kx;
          if (iw >= 0 && iw < in_w) {
            acc = __fmaf_rn(
                common::cuda::Cast<float>(w_filter[ky * 3 + kx]),
                common::cuda::Cast<float>(im_channel[ih * in_w + iw]), acc);
          }
        }
      }
    }
    out_ptr[idx] = common::cuda::Cast<T>(acc);
  }
}

template <typename T>
__global__ void DepthwiseConv2dForwardKernel(
    const T *__restrict__ in_ptr, const T *__restrict__ w_ptr,
    const T *__restrict__ bias_ptr, T *__restrict__ out_ptr, int64_t total_out,
    int64_t c_in, int64_t c_out, int64_t c_mul, int64_t in_h, int64_t in_w,
    int64_t out_h, int64_t out_w, int64_t kh, int64_t kw, Conv2dParams params) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t kernel_hw = kh * kw;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_out; idx += grid_stride) {
    const int64_t rem_s = idx % out_hw;
    const int64_t plane = idx / out_hw;
    const int64_t n = plane / c_out;
    const int64_t co = plane % c_out;
    const int64_t ci = co / c_mul;
    const int64_t oh = rem_s / out_w;
    const int64_t ow = rem_s % out_w;

    const T *im_channel = in_ptr + (n * c_in + ci) * in_hw;
    const T *w_filter = w_ptr + co * kernel_hw;
    float acc = bias_ptr ? common::cuda::Cast<float>(bias_ptr[co]) : 0.0f;

    for (int64_t ky = 0; ky < kh; ++ky) {
      const int64_t ih =
          oh * params.stride_h - params.pad_h + ky * params.dilation_h;
      if (ih < 0 || ih >= in_h) {
        continue;
      }
      for (int64_t kx = 0; kx < kw; ++kx) {
        const int64_t iw =
            ow * params.stride_w - params.pad_w + kx * params.dilation_w;
        if (iw >= 0 && iw < in_w) {
          acc = __fmaf_rn(common::cuda::Cast<float>(w_filter[ky * kw + kx]),
                          common::cuda::Cast<float>(im_channel[ih * in_w + iw]),
                          acc);
        }
      }
    }
    out_ptr[idx] = common::cuda::Cast<T>(acc);
  }
}

template <typename T>
__global__ void DepthwiseConv2d3x3BackwardInputKernel(
    const T *__restrict__ go_ptr, const T *__restrict__ w_ptr,
    T *__restrict__ gi_ptr, int64_t total_in, int64_t c_in, int64_t in_h,
    int64_t in_w, int64_t out_h, int64_t out_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_in; idx += grid_stride) {
    const int64_t rem_s = idx % in_hw;
    const int64_t plane = idx / in_hw;
    const int64_t ci = plane % c_in;
    const int64_t ih = rem_s / in_w;
    const int64_t iw = rem_s % in_w;

    const T *go_channel = go_ptr + plane * out_hw;
    const T *w_filter = w_ptr + ci * 9;
    float acc = 0.0f;

#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int64_t h_pad = ih + pad_h - ky;
      if (h_pad >= 0 && (h_pad % stride_h) == 0) {
        const int64_t oh = h_pad / stride_h;
        if (oh < out_h) {
#pragma unroll
          for (int kx = 0; kx < 3; ++kx) {
            const int64_t w_pad = iw + pad_w - kx;
            if (w_pad >= 0 && (w_pad % stride_w) == 0) {
              const int64_t ow = w_pad / stride_w;
              if (ow < out_w) {
                acc = __fmaf_rn(
                    common::cuda::Cast<float>(w_filter[ky * 3 + kx]),
                    common::cuda::Cast<float>(go_channel[oh * out_w + ow]),
                    acc);
              }
            }
          }
        }
      }
    }
    gi_ptr[idx] = common::cuda::Cast<T>(acc);
  }
}

template <typename T>
__global__ void DepthwiseConv2dBackwardInputKernel(
    const T *__restrict__ go_ptr, const T *__restrict__ w_ptr,
    T *__restrict__ gi_ptr, int64_t total_in, int64_t c_in, int64_t c_out,
    int64_t c_mul, int64_t in_h, int64_t in_w, int64_t out_h, int64_t out_w,
    int64_t kh, int64_t kw, Conv2dParams params) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t kernel_hw = kh * kw;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_in; idx += grid_stride) {
    const int64_t rem_s = idx % in_hw;
    const int64_t plane = idx / in_hw;
    const int64_t n = plane / c_in;
    const int64_t ci = plane % c_in;
    const int64_t ih = rem_s / in_w;
    const int64_t iw = rem_s % in_w;

    float acc = 0.0f;
    for (int64_t m = 0; m < c_mul; ++m) {
      const int64_t co = ci * c_mul + m;
      const T *go_channel = go_ptr + (n * c_out + co) * out_hw;
      const T *w_filter = w_ptr + co * kernel_hw;

      for (int64_t ky = 0; ky < kh; ++ky) {
        const int64_t h_pad = ih + params.pad_h - ky * params.dilation_h;
        if (h_pad < 0 || h_pad % params.stride_h != 0) {
          continue;
        }
        const int64_t oh = h_pad / params.stride_h;
        if (oh >= out_h) {
          continue;
        }
        for (int64_t kx = 0; kx < kw; ++kx) {
          const int64_t w_pad = iw + params.pad_w - kx * params.dilation_w;
          if (w_pad < 0 || w_pad % params.stride_w != 0) {
            continue;
          }
          const int64_t ow = w_pad / params.stride_w;
          if (ow >= out_w) {
            continue;
          }
          acc = __fmaf_rn(
              common::cuda::Cast<float>(w_filter[ky * kw + kx]),
              common::cuda::Cast<float>(go_channel[oh * out_w + ow]), acc);
        }
      }
    }
    gi_ptr[idx] = common::cuda::Cast<T>(acc);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void DepthwiseConv2dBackwardWeightKernel(
    const T *__restrict__ in_ptr, const T *__restrict__ go_ptr,
    T *__restrict__ gw_ptr, int64_t n_batch, int64_t c_in, int64_t c_out,
    int64_t c_mul, int64_t in_h, int64_t in_w, int64_t out_h, int64_t out_w,
    int64_t kh, int64_t kw, Conv2dParams params) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t kernel_hw = kh * kw;
  const int64_t total_weights = c_out * kernel_hw;
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t total_spatial = n_batch * out_hw;

  for (int64_t w_idx = blockIdx.x; w_idx < total_weights; w_idx += gridDim.x) {
    const int64_t co = w_idx / kernel_hw;
    const int64_t rem_k = w_idx % kernel_hw;
    const int64_t ky = rem_k / kw;
    const int64_t kx = rem_k % kw;
    const int64_t ci = co / c_mul;

    float local_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < total_spatial; i += BLOCK_SIZE) {
      const int64_t n = i / out_hw;
      const int64_t rem_s = i % out_hw;
      const int64_t oh = rem_s / out_w;
      const int64_t ow = rem_s % out_w;

      const int64_t ih =
          oh * params.stride_h - params.pad_h + ky * params.dilation_h;
      const int64_t iw =
          ow * params.stride_w - params.pad_w + kx * params.dilation_w;
      if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
        const float dy = common::cuda::Cast<float>(
            go_ptr[(n * c_out + co) * out_hw + rem_s]);
        const float x = common::cuda::Cast<float>(
            in_ptr[(n * c_in + ci) * in_hw + ih * in_w + iw]);
        local_sum = __fmaf_rn(dy, x, local_sum);
      }
    }
    const float reduced = BlockReduce(temp_storage).Sum(local_sum);
    if (threadIdx.x == 0) {
      gw_ptr[w_idx] = common::cuda::Cast<T>(reduced);
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void Im2ColBatchedKernel(const T *__restrict__ im_ptr,
                                    T *__restrict__ col_ptr,
                                    int64_t total_col_elems, int64_t c_in,
                                    int64_t in_h, int64_t in_w, int64_t kh,
                                    int64_t kw, int64_t out_h, int64_t out_w,
                                    Conv2dParams params) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t channels_col = c_in * kh * kw;
  const int64_t per_sample_col = channels_col * out_hw;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_col_elems; idx += grid_stride) {
    const int64_t n = idx / per_sample_col;
    const int64_t rem = idx % per_sample_col;
    const int64_t c_col = rem / out_hw;
    const int64_t s_out = rem % out_hw;
    const int64_t oh = s_out / out_w;
    const int64_t ow = s_out % out_w;

    const int64_t kx = c_col % kw;
    const int64_t ky = (c_col / kw) % kh;
    const int64_t ci = c_col / (kh * kw);

    const int64_t ih =
        oh * params.stride_h - params.pad_h + ky * params.dilation_h;
    const int64_t iw =
        ow * params.stride_w - params.pad_w + kx * params.dilation_w;

    T val = common::cuda::Cast<T>(0.0f);
    if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
      val = im_ptr[(n * c_in + ci) * in_hw + ih * in_w + iw];
    }
    col_ptr[idx] = val;
  }
}

// Packs NCHW [cur_n, channels, hw] -> [channels, cur_n * hw] so that dW across
// an entire batch chunk executes in a single GEMM (or grouped StridedBatched
// GEMM) instead of cur_n serialized per-sample GEMMs.
template <typename T>
__global__ void PackNCHWToCHWBatchKernel(const T *__restrict__ src,
                                         T *__restrict__ dst,
                                         int64_t total_elems, int64_t cur_n,
                                         int64_t channels, int64_t hw) {
  const int64_t p_dim = cur_n * hw;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_elems; idx += grid_stride) {
    const int64_t c = idx / p_dim;
    const int64_t rem = idx % p_dim;
    const int64_t sub_n = rem / hw;
    const int64_t s = rem % hw;
    dst[idx] = src[(sub_n * channels + c) * hw + s];
  }
}

// Writes im2col directly in [c_in * kh * kw, cur_n * out_hw] layout
// (= [groups, k_dim, cur_n * out_hw]) for single-GEMM dW accumulation.
template <typename T>
__global__ void Im2ColPackedKernel(const T *__restrict__ im_ptr,
                                   T *__restrict__ col_packed,
                                   int64_t total_col_elems, int64_t cur_n,
                                   int64_t c_in, int64_t in_h, int64_t in_w,
                                   int64_t kh, int64_t kw, int64_t out_h,
                                   int64_t out_w, Conv2dParams params) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t p_dim = cur_n * out_hw;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_col_elems; idx += grid_stride) {
    const int64_t c_col = idx / p_dim;
    const int64_t rem_p = idx % p_dim;
    const int64_t sub_n = rem_p / out_hw;
    const int64_t s_out = rem_p % out_hw;
    const int64_t oh = s_out / out_w;
    const int64_t ow = s_out % out_w;

    const int64_t kx = c_col % kw;
    const int64_t ky = (c_col / kw) % kh;
    const int64_t ci = c_col / (kh * kw);

    const int64_t ih =
        oh * params.stride_h - params.pad_h + ky * params.dilation_h;
    const int64_t iw =
        ow * params.stride_w - params.pad_w + kx * params.dilation_w;

    T val = common::cuda::Cast<T>(0.0f);
    if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
      val = im_ptr[(sub_n * c_in + ci) * in_hw + ih * in_w + iw];
    }
    col_packed[idx] = val;
  }
}

template <typename T>
__global__ void Col2ImBatchedKernel(const T *__restrict__ col_ptr,
                                    T *__restrict__ im_ptr,
                                    int64_t total_im_elems, int64_t c_in,
                                    int64_t in_h, int64_t in_w, int64_t kh,
                                    int64_t kw, int64_t out_h, int64_t out_w,
                                    Conv2dParams params) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t kernel_hw = kh * kw;
  const int64_t per_sample_col = c_in * kernel_hw * out_hw;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_im_elems; idx += grid_stride) {
    const int64_t rem_s = idx % in_hw;
    const int64_t plane = idx / in_hw;
    const int64_t n = plane / c_in;
    const int64_t ci = plane % c_in;
    const int64_t ih = rem_s / in_w;
    const int64_t iw = rem_s % in_w;

    const T *col_channel =
        col_ptr + n * per_sample_col + ci * kernel_hw * out_hw;
    float sum = 0.0f;

    for (int64_t ky = 0; ky < kh; ++ky) {
      const int64_t h_pad = ih + params.pad_h - ky * params.dilation_h;
      if (h_pad < 0 || h_pad % params.stride_h != 0) {
        continue;
      }
      const int64_t oh = h_pad / params.stride_h;
      if (oh >= out_h) {
        continue;
      }
      for (int64_t kx = 0; kx < kw; ++kx) {
        const int64_t w_pad = iw + params.pad_w - kx * params.dilation_w;
        if (w_pad < 0 || w_pad % params.stride_w != 0) {
          continue;
        }
        const int64_t ow = w_pad / params.stride_w;
        if (ow >= out_w) {
          continue;
        }
        sum += common::cuda::Cast<float>(
            col_channel[(ky * kw + kx) * out_hw + oh * out_w + ow]);
      }
    }
    im_ptr[idx] = common::cuda::Cast<T>(sum);
  }
}

void LaunchGemmSafe(Device device, GemmParams p) {
  if (p.batch_count == 1) {
    p.stride_a = 0;
    p.stride_b = 0;
    p.stride_c = 0;
  }
  Gemm(device, p);
}

bool TryRunWinograd3x3(Device device, DataType dtype, const void *in_ptr,
                       size_t in_storage_bytes, const void *w_ptr,
                       size_t w_storage_bytes, const void *bias_ptr,
                       size_t bias_storage_bytes, void *out_ptr,
                       size_t out_storage_bytes, int64_t n_batch, int64_t in_ch,
                       int64_t out_ch, int64_t h, int64_t w,
                       bool flip_and_transpose,
                       core::DeviceGuardImpl *guard_impl,
                       core::Stream *stream_obj, cudaStream_t stream) {
  if (n_batch <= 0 || in_ch <= 0 || out_ch <= 0 || h <= 0 || w <= 0) {
    return false;
  }
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
  constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();
  if (in_ch > kIntMax || out_ch > kIntMax) {
    return false;
  }
  const int64_t tiles_h = (h >> 1) + (h & 1);
  const int64_t tiles_w = (w >> 1) + (w & 1);
  if (tiles_h <= 0 || tiles_w <= 0 || tiles_h > kInt64Max / tiles_w) {
    return false;
  }
  const int64_t tiles_per_sample = tiles_h * tiles_w;
  const int64_t max_ch = std::max(in_ch, out_ch);
  if (max_ch > kIntMax / 16 || (16 * max_ch) > kIntMax / tiles_per_sample) {
    return false;
  }
  const int64_t max_stride_per_sample = 16 * max_ch * tiles_per_sample;
  const int64_t max_by_int = kIntMax / max_stride_per_sample;

  const size_t elem_size = kDataTypeToSize.at(dtype);
  constexpr size_t kFp32Size = sizeof(float);

  size_t u_raw = 0;
  size_t per_sample_v_bytes = 0;
  size_t per_sample_m_bytes = 0;
  if (!MulSizeChecked(16ULL, static_cast<size_t>(out_ch), &u_raw) ||
      !MulSizeChecked(u_raw, static_cast<size_t>(in_ch), &u_raw) ||
      !MulSizeChecked(u_raw, kFp32Size, &u_raw) || u_raw > kSizeMax - 255ULL) {
    return false;
  }
  if (!MulSizeChecked(16ULL, static_cast<size_t>(in_ch), &per_sample_v_bytes) ||
      !MulSizeChecked(per_sample_v_bytes, static_cast<size_t>(tiles_per_sample),
                      &per_sample_v_bytes) ||
      !MulSizeChecked(per_sample_v_bytes, kFp32Size, &per_sample_v_bytes)) {
    return false;
  }
  if (!MulSizeChecked(16ULL, static_cast<size_t>(out_ch),
                      &per_sample_m_bytes) ||
      !MulSizeChecked(per_sample_m_bytes, static_cast<size_t>(tiles_per_sample),
                      &per_sample_m_bytes) ||
      !MulSizeChecked(per_sample_m_bytes, kFp32Size, &per_sample_m_bytes)) {
    return false;
  }

  const size_t u_bytes = AlignUp256(u_raw);
  auto fits_ws = [&](int64_t cn, size_t *v_bytes_out,
                     size_t *m_bytes_out) -> bool {
    if (u_bytes >= kMaxCustomConvWorkspaceBytes) {
      return false;
    }
    const size_t rem = kMaxCustomConvWorkspaceBytes - u_bytes;
    size_t v_raw = 0;
    size_t m_raw = 0;
    if (!MulSizeChecked(static_cast<size_t>(cn), per_sample_v_bytes, &v_raw) ||
        v_raw > kSizeMax - 255ULL ||
        !MulSizeChecked(static_cast<size_t>(cn), per_sample_m_bytes, &m_raw)) {
      return false;
    }
    const size_t v_aligned = AlignUp256(v_raw);
    if (v_aligned > rem || m_raw > rem - v_aligned) {
      return false;
    }
    if (v_bytes_out != nullptr) {
      *v_bytes_out = v_aligned;
    }
    if (m_bytes_out != nullptr) {
      *m_bytes_out = m_raw;
    }
    return true;
  };

  if (!fits_ws(1, nullptr, nullptr)) {
    return false;
  }
  const size_t rem_after_u = kMaxCustomConvWorkspaceBytes - u_bytes;
  int64_t max_by_ws = 1;
  if (rem_after_u > 256ULL &&
      per_sample_v_bytes <= kSizeMax - per_sample_m_bytes) {
    const size_t per_sample_vm = per_sample_v_bytes + per_sample_m_bytes;
    if (per_sample_vm > 0) {
      const size_t est =
          std::max<size_t>(1, (rem_after_u - 256ULL) / per_sample_vm);
      max_by_ws = static_cast<int64_t>(
          std::min<size_t>(est, static_cast<size_t>(kInt64Max)));
    }
  }
  int64_t chunk_n = std::min({n_batch, max_by_ws, max_by_int});
  size_t v_bytes = 0;
  size_t m_bytes = 0;
  while (chunk_n > 1 && !fits_ws(chunk_n, &v_bytes, &m_bytes)) {
    --chunk_n;
  }
  if (!fits_ws(chunk_n, &v_bytes, &m_bytes)) {
    return false;
  }

  const int64_t hw = h * w;
  size_t total_in_bytes = 0;
  size_t total_out_bytes = 0;
  if (!MulSizeChecked(static_cast<size_t>(n_batch), static_cast<size_t>(in_ch),
                      &total_in_bytes) ||
      !MulSizeChecked(total_in_bytes, static_cast<size_t>(hw),
                      &total_in_bytes) ||
      !MulSizeChecked(total_in_bytes, elem_size, &total_in_bytes)) {
    return false;
  }
  if (!MulSizeChecked(static_cast<size_t>(n_batch), static_cast<size_t>(out_ch),
                      &total_out_bytes) ||
      !MulSizeChecked(total_out_bytes, static_cast<size_t>(hw),
                      &total_out_bytes) ||
      !MulSizeChecked(total_out_bytes, elem_size, &total_out_bytes)) {
    return false;
  }
  size_t w_expected_bytes = 0;
  if (!MulSizeChecked(static_cast<size_t>(out_ch), static_cast<size_t>(in_ch),
                      &w_expected_bytes) ||
      !MulSizeChecked(w_expected_bytes, 9ULL, &w_expected_bytes) ||
      !MulSizeChecked(w_expected_bytes, elem_size, &w_expected_bytes)) {
    return false;
  }
  CHECK_LE(total_in_bytes, in_storage_bytes)
      << "Winograd input buffer smaller than required byte extent";
  CHECK_LE(w_expected_bytes, w_storage_bytes)
      << "Winograd weight buffer smaller than required byte extent";
  CHECK_LE(total_out_bytes, out_storage_bytes)
      << "Winograd output buffer smaller than required byte extent";
  if (bias_ptr != nullptr) {
    size_t bias_expected_bytes = 0;
    CHECK(MulSizeChecked(static_cast<size_t>(out_ch), elem_size,
                         &bias_expected_bytes));
    CHECK_LE(bias_expected_bytes, bias_storage_bytes)
        << "Winograd bias buffer smaller than required byte extent";
  }

  const size_t v_offset = u_bytes;
  const size_t m_offset = v_offset + v_bytes;
  const size_t total_ws_bytes = m_offset + m_bytes;
  CHECK_LE(total_ws_bytes, kMaxCustomConvWorkspaceBytes);

  void *ws = nullptr;
  guard_impl->MallocAsync(&ws, total_ws_bytes, stream_obj);
  uint8_t *ws_bytes = static_cast<uint8_t *>(ws);
  float *u_buf = reinterpret_cast<float *>(ws_bytes);
  float *v_buf = reinterpret_cast<float *>(ws_bytes + v_offset);
  float *m_buf = reinterpret_cast<float *>(ws_bytes + m_offset);

  constexpr int kBlock = 256;
  const int64_t u_pairs = out_ch * in_ch;
  const int grid_u =
      static_cast<int>(std::min<int64_t>(CEIL_DIV(u_pairs, kBlock), 65535));
  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        WinogradFilterTransform3x3Kernel<T><<<grid_u, kBlock, 0, stream>>>(
            static_cast<const T *>(w_ptr), u_buf, out_ch, in_ch,
            flip_and_transpose);
      },
      "CUDA WinogradFilterTransform3x3");

  const uint8_t *in_bytes = static_cast<const uint8_t *>(in_ptr);
  uint8_t *out_bytes = static_cast<uint8_t *>(out_ptr);

  for (int64_t n0 = 0; n0 < n_batch; n0 += chunk_n) {
    const int64_t cur_n = std::min(chunk_n, n_batch - n0);
    const int64_t p_dim = cur_n * tiles_per_sample;
    CHECK_LE(p_dim, kIntMax);
    size_t in_offset_bytes = 0;
    size_t out_offset_bytes = 0;
    CHECK(MulSizeChecked(static_cast<size_t>(n0), static_cast<size_t>(in_ch),
                         &in_offset_bytes));
    CHECK(MulSizeChecked(in_offset_bytes, static_cast<size_t>(hw),
                         &in_offset_bytes));
    CHECK(MulSizeChecked(in_offset_bytes, elem_size, &in_offset_bytes));
    CHECK(MulSizeChecked(static_cast<size_t>(n0), static_cast<size_t>(out_ch),
                         &out_offset_bytes));
    CHECK(MulSizeChecked(out_offset_bytes, static_cast<size_t>(hw),
                         &out_offset_bytes));
    CHECK(MulSizeChecked(out_offset_bytes, elem_size, &out_offset_bytes));
    const uint8_t *in_chunk = in_bytes + in_offset_bytes;
    uint8_t *out_chunk = out_bytes + out_offset_bytes;

    const int grid_v = static_cast<int>(
        std::min<int64_t>(CEIL_DIV(in_ch * p_dim, kBlock), 65535));
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          WinogradInputTransform3x3Kernel<T><<<grid_v, kBlock, 0, stream>>>(
              reinterpret_cast<const T *>(in_chunk), v_buf, cur_n, in_ch, h, w,
              tiles_h, tiles_w);
        },
        "CUDA WinogradInputTransform3x3");

    LaunchGemmSafe(device, GemmParams{
                               .trans_a = GemmTranspose::kNoTranspose,
                               .trans_b = GemmTranspose::kNoTranspose,
                               .m = static_cast<int>(p_dim),
                               .n = static_cast<int>(out_ch),
                               .k = static_cast<int>(in_ch),
                               .A = v_buf,
                               .lda = static_cast<int>(p_dim),
                               .B = u_buf,
                               .ldb = static_cast<int>(in_ch),
                               .C = m_buf,
                               .ldc = static_cast<int>(p_dim),
                               .alpha = 1.0f,
                               .beta = 0.0f,
                               .batch_count = 16,
                               .stride_a = in_ch * p_dim,
                               .stride_b = out_ch * in_ch,
                               .stride_c = out_ch * p_dim,
                               .input_dtype = DataType::kFLOAT32,
                               .output_dtype = DataType::kFLOAT32,
                           });

    const int grid_y = static_cast<int>(
        std::min<int64_t>(CEIL_DIV(out_ch * p_dim, kBlock), 65535));
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          WinogradOutputTransform3x3Kernel<T><<<grid_y, kBlock, 0, stream>>>(
              m_buf, static_cast<const T *>(bias_ptr),
              reinterpret_cast<T *>(out_chunk), cur_n, out_ch, h, w, tiles_h,
              tiles_w);
        },
        "CUDA WinogradOutputTransform3x3");
  }

  guard_impl->FreeAsync(ws, stream_obj);
  return true;
}

bool TryRunWinograd3x3BackwardWeight(
    Device device, DataType dtype, const void *in_ptr, size_t in_storage_bytes,
    const void *dy_ptr, size_t dy_storage_bytes, void *dw_ptr,
    size_t dw_storage_bytes, int64_t n_batch, int64_t in_ch, int64_t out_ch,
    int64_t h, int64_t w, core::DeviceGuardImpl *guard_impl,
    core::Stream *stream_obj, cudaStream_t stream) {
  if (n_batch <= 0 || in_ch <= 0 || out_ch <= 0 || h <= 0 || w <= 0) {
    return false;
  }
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
  constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();
  if (in_ch > kIntMax || out_ch > kIntMax || out_ch > kInt64Max / in_ch) {
    return false;
  }
  const int64_t tiles_h = (h >> 1) + (h & 1);
  const int64_t tiles_w = (w >> 1) + (w & 1);
  if (tiles_h <= 0 || tiles_w <= 0 || tiles_h > kInt64Max / tiles_w) {
    return false;
  }
  const int64_t tiles_per_sample = tiles_h * tiles_w;
  const int64_t max_ch = std::max(in_ch, out_ch);
  if (max_ch > kIntMax / 16 || (16 * max_ch) > kIntMax / tiles_per_sample) {
    return false;
  }
  const int64_t max_stride_per_sample = 16 * max_ch * tiles_per_sample;
  const int64_t max_by_int = kIntMax / max_stride_per_sample;

  const size_t elem_size = kDataTypeToSize.at(dtype);
  constexpr size_t kFp32Size = sizeof(float);

  size_t m_raw = 0;
  size_t per_sample_v_bytes = 0;
  size_t per_sample_y_bytes = 0;
  if (!MulSizeChecked(16ULL, static_cast<size_t>(out_ch), &m_raw) ||
      !MulSizeChecked(m_raw, static_cast<size_t>(in_ch), &m_raw) ||
      !MulSizeChecked(m_raw, kFp32Size, &m_raw) || m_raw > kSizeMax - 255ULL) {
    return false;
  }
  if (!MulSizeChecked(16ULL, static_cast<size_t>(in_ch), &per_sample_v_bytes) ||
      !MulSizeChecked(per_sample_v_bytes, static_cast<size_t>(tiles_per_sample),
                      &per_sample_v_bytes) ||
      !MulSizeChecked(per_sample_v_bytes, kFp32Size, &per_sample_v_bytes)) {
    return false;
  }
  if (!MulSizeChecked(16ULL, static_cast<size_t>(out_ch),
                      &per_sample_y_bytes) ||
      !MulSizeChecked(per_sample_y_bytes, static_cast<size_t>(tiles_per_sample),
                      &per_sample_y_bytes) ||
      !MulSizeChecked(per_sample_y_bytes, kFp32Size, &per_sample_y_bytes)) {
    return false;
  }

  const size_t m_bytes = AlignUp256(m_raw);
  auto fits_ws = [&](int64_t cn, size_t *v_bytes_out,
                     size_t *y_bytes_out) -> bool {
    if (m_bytes >= kMaxCustomConvWorkspaceBytes) {
      return false;
    }
    const size_t rem = kMaxCustomConvWorkspaceBytes - m_bytes;
    size_t v_raw = 0;
    size_t y_raw = 0;
    if (!MulSizeChecked(static_cast<size_t>(cn), per_sample_v_bytes, &v_raw) ||
        v_raw > kSizeMax - 255ULL ||
        !MulSizeChecked(static_cast<size_t>(cn), per_sample_y_bytes, &y_raw)) {
      return false;
    }
    const size_t v_aligned = AlignUp256(v_raw);
    if (v_aligned > rem || y_raw > rem - v_aligned) {
      return false;
    }
    if (v_bytes_out != nullptr) {
      *v_bytes_out = v_aligned;
    }
    if (y_bytes_out != nullptr) {
      *y_bytes_out = y_raw;
    }
    return true;
  };

  if (!fits_ws(1, nullptr, nullptr)) {
    return false;
  }
  const size_t rem_after_m = kMaxCustomConvWorkspaceBytes - m_bytes;
  int64_t max_by_ws = 1;
  if (rem_after_m > 256ULL &&
      per_sample_v_bytes <= kSizeMax - per_sample_y_bytes) {
    const size_t per_sample_vy = per_sample_v_bytes + per_sample_y_bytes;
    if (per_sample_vy > 0) {
      const size_t est =
          std::max<size_t>(1, (rem_after_m - 256ULL) / per_sample_vy);
      max_by_ws = static_cast<int64_t>(
          std::min<size_t>(est, static_cast<size_t>(kInt64Max)));
    }
  }
  int64_t chunk_n = std::min({n_batch, max_by_ws, max_by_int});
  size_t v_bytes = 0;
  size_t y_bytes = 0;
  while (chunk_n > 1 && !fits_ws(chunk_n, &v_bytes, &y_bytes)) {
    --chunk_n;
  }
  if (!fits_ws(chunk_n, &v_bytes, &y_bytes)) {
    return false;
  }

  const int64_t hw = h * w;
  size_t total_in_bytes = 0;
  size_t total_dy_bytes = 0;
  size_t dw_expected_bytes = 0;
  if (!MulSizeChecked(static_cast<size_t>(n_batch), static_cast<size_t>(in_ch),
                      &total_in_bytes) ||
      !MulSizeChecked(total_in_bytes, static_cast<size_t>(hw),
                      &total_in_bytes) ||
      !MulSizeChecked(total_in_bytes, elem_size, &total_in_bytes)) {
    return false;
  }
  if (!MulSizeChecked(static_cast<size_t>(n_batch), static_cast<size_t>(out_ch),
                      &total_dy_bytes) ||
      !MulSizeChecked(total_dy_bytes, static_cast<size_t>(hw),
                      &total_dy_bytes) ||
      !MulSizeChecked(total_dy_bytes, elem_size, &total_dy_bytes)) {
    return false;
  }
  if (!MulSizeChecked(static_cast<size_t>(out_ch), static_cast<size_t>(in_ch),
                      &dw_expected_bytes) ||
      !MulSizeChecked(dw_expected_bytes, 9ULL, &dw_expected_bytes) ||
      !MulSizeChecked(dw_expected_bytes, elem_size, &dw_expected_bytes)) {
    return false;
  }
  CHECK_LE(total_in_bytes, in_storage_bytes)
      << "Winograd dW input buffer smaller than required byte extent";
  CHECK_LE(total_dy_bytes, dy_storage_bytes)
      << "Winograd dW grad_output buffer smaller than required byte extent";
  CHECK_LE(dw_expected_bytes, dw_storage_bytes)
      << "Winograd dW output buffer smaller than required byte extent";

  const size_t v_offset = m_bytes;
  const size_t y_offset = v_offset + v_bytes;
  const size_t total_ws_bytes = y_offset + y_bytes;
  CHECK_LE(total_ws_bytes, kMaxCustomConvWorkspaceBytes);

  void *ws = nullptr;
  guard_impl->MallocAsync(&ws, total_ws_bytes, stream_obj);
  uint8_t *ws_bytes = static_cast<uint8_t *>(ws);
  float *m_buf = reinterpret_cast<float *>(ws_bytes);
  float *v_buf = reinterpret_cast<float *>(ws_bytes + v_offset);
  float *y_buf = reinterpret_cast<float *>(ws_bytes + y_offset);

  constexpr int kBlock = 256;
  const uint8_t *in_bytes = static_cast<const uint8_t *>(in_ptr);
  const uint8_t *dy_bytes = static_cast<const uint8_t *>(dy_ptr);

  for (int64_t n0 = 0; n0 < n_batch; n0 += chunk_n) {
    const int64_t cur_n = std::min(chunk_n, n_batch - n0);
    const int64_t p_dim = cur_n * tiles_per_sample;
    CHECK_LE(p_dim, kIntMax);
    size_t in_offset_bytes = 0;
    size_t dy_offset_bytes = 0;
    CHECK(MulSizeChecked(static_cast<size_t>(n0), static_cast<size_t>(in_ch),
                         &in_offset_bytes));
    CHECK(MulSizeChecked(in_offset_bytes, static_cast<size_t>(hw),
                         &in_offset_bytes));
    CHECK(MulSizeChecked(in_offset_bytes, elem_size, &in_offset_bytes));
    CHECK(MulSizeChecked(static_cast<size_t>(n0), static_cast<size_t>(out_ch),
                         &dy_offset_bytes));
    CHECK(MulSizeChecked(dy_offset_bytes, static_cast<size_t>(hw),
                         &dy_offset_bytes));
    CHECK(MulSizeChecked(dy_offset_bytes, elem_size, &dy_offset_bytes));
    const uint8_t *in_chunk = in_bytes + in_offset_bytes;
    const uint8_t *dy_chunk = dy_bytes + dy_offset_bytes;

    const int grid_v = static_cast<int>(
        std::min<int64_t>(CEIL_DIV(in_ch * p_dim, kBlock), 65535));
    const int grid_y = static_cast<int>(
        std::min<int64_t>(CEIL_DIV(out_ch * p_dim, kBlock), 65535));
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          WinogradInputTransform3x3Kernel<T><<<grid_v, kBlock, 0, stream>>>(
              reinterpret_cast<const T *>(in_chunk), v_buf, cur_n, in_ch, h, w,
              tiles_h, tiles_w);
          WinogradGradTransform3x3Kernel<T><<<grid_y, kBlock, 0, stream>>>(
              reinterpret_cast<const T *>(dy_chunk), y_buf, cur_n, out_ch, h, w,
              tiles_h, tiles_w);
        },
        "CUDA WinogradBwdWeightTransform3x3");

    LaunchGemmSafe(device, GemmParams{
                               .trans_a = GemmTranspose::kTranspose,
                               .trans_b = GemmTranspose::kNoTranspose,
                               .m = static_cast<int>(in_ch),
                               .n = static_cast<int>(out_ch),
                               .k = static_cast<int>(p_dim),
                               .A = v_buf,
                               .lda = static_cast<int>(p_dim),
                               .B = y_buf,
                               .ldb = static_cast<int>(p_dim),
                               .C = m_buf,
                               .ldc = static_cast<int>(in_ch),
                               .alpha = 1.0f,
                               .beta = (n0 == 0) ? 0.0f : 1.0f,
                               .batch_count = 16,
                               .stride_a = in_ch * p_dim,
                               .stride_b = out_ch * p_dim,
                               .stride_c = out_ch * in_ch,
                               .input_dtype = DataType::kFLOAT32,
                               .output_dtype = DataType::kFLOAT32,
                           });
  }

  const int grid_w = static_cast<int>(
      std::min<int64_t>(CEIL_DIV(out_ch * in_ch, kBlock), 65535));
  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        WinogradWeightOutputTransform3x3Kernel<T>
            <<<grid_w, kBlock, 0, stream>>>(m_buf, static_cast<T *>(dw_ptr),
                                            out_ch, in_ch);
      },
      "CUDA WinogradWeightOutputTransform3x3");

  guard_impl->FreeAsync(ws, stream_obj);
  return true;
}

#ifdef USE_CUDNN
constexpr size_t kMaxCachedPlansPerDevice = 512;

// Parse env override once per process; otherwise derive a safe memory-aware
// workspace budget from the target device's global memory.
size_t CudnnWorkspaceLimit(Device device) {
  static const int env_mb = []() {
    const char *value = std::getenv("INFINITRAIN_CUDNN_WORKSPACE_MB");
    if (!value || value[0] == '\0') {
      return -1;
    }
    char *end = nullptr;
    const long mb = std::strtol(value, &end, 10);
    CHECK(end != value && *end == 0 && mb >= 0 && mb <= 4096)
        << "Expected INFINITRAIN_CUDNN_WORKSPACE_MB in [0, 4096]";
    return static_cast<int>(mb);
  }();
  if (env_mb >= 0) {
    return static_cast<size_t>(env_mb) * 1024ULL * 1024ULL;
  }

  static constexpr size_t kMinWorkspaceBytes = 64ULL * 1024ULL * 1024ULL;
  static constexpr size_t kDefaultWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;
  static constexpr size_t kT4MaxWorkspaceBytes = 1024ULL * 1024ULL * 1024ULL;
  static constexpr size_t kLargeVramMaxWorkspaceBytes =
      4096ULL * 1024ULL * 1024ULL;
  static constexpr size_t kLargeVramThresholdBytes = 17ULL << 30;
  auto compute_limit = [](size_t total_bytes) -> size_t {
    if (total_bytes <= kLargeVramThresholdBytes) {
      return std::clamp<size_t>(total_bytes / 4, kMinWorkspaceBytes,
                                kT4MaxWorkspaceBytes);
    }
    return std::clamp<size_t>(total_bytes / 8, kT4MaxWorkspaceBytes,
                              kLargeVramMaxWorkspaceBytes);
  };
  static std::mutex cache_mutex;
  static std::array<size_t, kMaxGpus> cached_limits{};
  const int dev_idx = device.index();
  if (dev_idx >= 0 && dev_idx < kMaxGpus) {
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (cached_limits[dev_idx] > 0) {
      return cached_limits[dev_idx];
    }
  }

  size_t limit = kDefaultWorkspaceBytes;
  bool queried = false;
  {
    core::DeviceGuard guard(device);
    if (dev_idx >= 0) {
      cudaDeviceProp prop{};
      const cudaError_t prop_err = cudaGetDeviceProperties(&prop, dev_idx);
      if (prop_err == cudaSuccess) {
        if (prop.totalGlobalMem > 0) {
          limit = compute_limit(prop.totalGlobalMem);
          queried = true;
        }
      } else {
        LOG(WARNING) << "cudaGetDeviceProperties failed for device " << dev_idx
                     << ": " << cudaGetErrorString(prop_err);
        (void)cudaGetLastError();
      }
    }
    if (!queried) {
      size_t free_bytes = 0;
      size_t total_bytes = 0;
      const cudaError_t mem_err = cudaMemGetInfo(&free_bytes, &total_bytes);
      if (mem_err == cudaSuccess) {
        if (total_bytes > 0) {
          limit = compute_limit(total_bytes);
        }
      } else {
        LOG(WARNING) << "cudaMemGetInfo failed for device " << dev_idx << ": "
                     << cudaGetErrorString(mem_err);
        (void)cudaGetLastError();
      }
    }
  }

  if (dev_idx >= 0 && dev_idx < kMaxGpus) {
    std::lock_guard<std::mutex> lock(cache_mutex);
    cached_limits[dev_idx] = limit;
  }
  return limit;
}

// Optional process-wide preference for reproducible algorithm comparisons.
// cuDNN only returns legal algorithms for the current convolution descriptor.
int ParsePreferredAlgoEnv(const char *env_name, int algo_count) {
  const char *value = std::getenv(env_name);
  if (value == nullptr || value[0] == '\0') {
    return -1;
  }
  char *end = nullptr;
  const long id = std::strtol(value, &end, 10);
  CHECK(end != value && *end == 0 && id >= 0 && id < algo_count)
      << "Invalid " << env_name;
  return static_cast<int>(id);
}

int PreferredForwardAlgorithm() {
  return ParsePreferredAlgoEnv("INFINITRAIN_CUDNN_FWD_ALGO",
                               CUDNN_CONVOLUTION_FWD_ALGO_COUNT);
}

int PreferredBackwardDataAlgorithm() {
  return ParsePreferredAlgoEnv("INFINITRAIN_CUDNN_BWD_DATA_ALGO",
                               CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT);
}

int PreferredBackwardFilterAlgorithm() {
  return ParsePreferredAlgoEnv("INFINITRAIN_CUDNN_BWD_FILTER_ALGO",
                               CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT);
}

bool IsTensorOpMathType(cudnnMathType_t math_type) {
  return math_type == CUDNN_TENSOR_OP_MATH ||
         math_type == CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION;
}

cudnnDataType_t ToCudnnDataType(DataType dt) {
  switch (dt) {
    case DataType::kFLOAT32:
      return CUDNN_DATA_FLOAT;
    case DataType::kFLOAT16:
      return CUDNN_DATA_HALF;
    case DataType::kBFLOAT16:
      return CUDNN_DATA_BFLOAT16;
    default:
      LOG(FATAL) << "cuDNN Conv2d unsupported DataType: "
                 << static_cast<int>(dt);
      return CUDNN_DATA_FLOAT;
  }
}

bool AllowTf32Env() {
  const char *env = std::getenv("INFINITRAIN_ALLOW_TF32");
  return env != nullptr && env[0] == '1';
}

bool RequireDeterministicEnv() {
  const char *env = std::getenv("INFINITRAIN_DETERMINISTIC");
  if (env == nullptr || env[0] == '\0') {
    return false;
  }
  return std::strcmp(env, "0") != 0;
}

bool UseCudnnBenchmarkEnv(bool want_deterministic) {
  const char *env = std::getenv("INFINITRAIN_CUDNN_BENCHMARK");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  return !want_deterministic;
}

struct PreferredAlgos {
  int fwd = -1;
  int bwd_data = -1;
  int bwd_filter = -1;
};

PreferredAlgos ReadPreferredAlgos() {
  return {
      .fwd = PreferredForwardAlgorithm(),
      .bwd_data = PreferredBackwardDataAlgorithm(),
      .bwd_filter = PreferredBackwardFilterAlgorithm(),
  };
}

bool ShouldUseAutoDepthwise3x3FastPath(ConvBackend requested_backend,
                                       PreferredAlgos preferred_algos,
                                       int64_t c_in, int64_t c_out, int64_t kh,
                                       int64_t kw, Conv2dParams params) {
  if (requested_backend != ConvBackend::kAuto) {
    return false;
  }
  if (preferred_algos.fwd >= 0 || preferred_algos.bwd_data >= 0 ||
      preferred_algos.bwd_filter >= 0) {
    return false;
  }
  return c_in > 0 && params.groups == c_in && c_out == c_in && kh == 3 &&
         kw == 3 && params.dilation_h == 1 && params.dilation_w == 1;
}

struct CudnnConvKey {
  DataType dtype = DataType::kFLOAT32;
  int n = 0;
  int c_in = 0;
  int in_h = 0;
  int in_w = 0;
  int c_out = 0;
  int c_in_per_group = 0;
  int kh = 0;
  int kw = 0;
  int out_h = 0;
  int out_w = 0;
  int stride_h = 1;
  int stride_w = 1;
  int pad_h = 0;
  int pad_w = 0;
  int dilation_h = 1;
  int dilation_w = 1;
  int groups = 1;
  bool allow_tf32 = false;
  bool deterministic = true;
  bool benchmark = false;
  int pref_fwd = -1;
  int pref_bwd_data = -1;
  int pref_bwd_filter = -1;

  bool operator==(const CudnnConvKey &other) const = default;
};

struct CudnnConvKeyHash {
  size_t operator()(const CudnnConvKey &k) const noexcept {
    size_t h = static_cast<size_t>(k.dtype);
    auto mix = [&h](int64_t v) {
      h ^=
          std::hash<int64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(k.n);
    mix(k.c_in);
    mix(k.in_h);
    mix(k.in_w);
    mix(k.c_out);
    mix(k.c_in_per_group);
    mix(k.kh);
    mix(k.kw);
    mix(k.out_h);
    mix(k.out_w);
    mix(k.stride_h);
    mix(k.stride_w);
    mix(k.pad_h);
    mix(k.pad_w);
    mix(k.dilation_h);
    mix(k.dilation_w);
    mix(k.groups);
    mix(k.allow_tf32 ? 1 : 0);
    mix(k.deterministic ? 1 : 0);
    mix(k.benchmark ? 1 : 0);
    mix(k.pref_fwd);
    mix(k.pref_bwd_data);
    mix(k.pref_bwd_filter);
    return h;
  }
};

template <typename AlgoT>
struct CudnnDirectionConfig {
  AlgoT algo{};
  size_t ws_bytes = 0;
  cudnnMathType_t math_type = CUDNN_DEFAULT_MATH;
  cudnnConvolutionDescriptor_t conv_desc = nullptr;

  CudnnDirectionConfig() = default;
  CudnnDirectionConfig(const CudnnDirectionConfig &) = delete;
  CudnnDirectionConfig &operator=(const CudnnDirectionConfig &) = delete;
  CudnnDirectionConfig(CudnnDirectionConfig &&) = delete;
  CudnnDirectionConfig &operator=(CudnnDirectionConfig &&) = delete;

  ~CudnnDirectionConfig() {
    if (conv_desc != nullptr) {
      cudnnDestroyConvolutionDescriptor(conv_desc);
    }
  }
};

cudnnConvolutionDescriptor_t CreateCudnnConvDesc(int pad_h, int pad_w,
                                                 int stride_h, int stride_w,
                                                 int dilation_h, int dilation_w,
                                                 int groups,
                                                 cudnnMathType_t math_type) {
  cudnnConvolutionDescriptor_t desc = nullptr;
  CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&desc));
  CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
      desc, pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
      CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CUDNN_CHECK(cudnnSetConvolutionGroupCount(desc, groups));
  CUDNN_CHECK(cudnnSetConvolutionMathType(desc, math_type));
  return desc;
}

struct CachedCudnnPlan {
  std::mutex mutex;
  cudnnTensorDescriptor_t x_desc = nullptr;
  cudnnTensorDescriptor_t y_desc = nullptr;
  cudnnFilterDescriptor_t w_desc = nullptr;
  int pad_h = 0;
  int pad_w = 0;
  int stride_h = 1;
  int stride_w = 1;
  int dilation_h = 1;
  int dilation_w = 1;
  int groups = 1;
  DataType dtype = DataType::kFLOAT32;
  bool strict_fp32_fma = false;
  cudnnMathType_t init_math_type = CUDNN_DEFAULT_MATH;

  // Immutable once published; in-flight callers hold their own shared_ptr.
  std::shared_ptr<const CudnnDirectionConfig<cudnnConvolutionFwdAlgo_t>>
      fwd_cfg;
  std::shared_ptr<const CudnnDirectionConfig<cudnnConvolutionBwdDataAlgo_t>>
      bwd_data_cfg;
  std::shared_ptr<const CudnnDirectionConfig<cudnnConvolutionBwdFilterAlgo_t>>
      bwd_filter_cfg;

  ~CachedCudnnPlan() {
    if (x_desc != nullptr) {
      cudnnDestroyTensorDescriptor(x_desc);
    }
    if (y_desc != nullptr) {
      cudnnDestroyTensorDescriptor(y_desc);
    }
    if (w_desc != nullptr) {
      cudnnDestroyFilterDescriptor(w_desc);
    }
  }
};

struct DevicePlanCache {
  std::mutex mutex;
  std::unordered_map<CudnnConvKey, std::shared_ptr<CachedCudnnPlan>,
                     CudnnConvKeyHash>
      plans;
};

std::array<DevicePlanCache, kMaxGpus> &GetGlobalPlanCaches() {
  static auto *global_caches = new std::array<DevicePlanCache, kMaxGpus>();
  return *global_caches;
}

std::shared_ptr<CachedCudnnPlan> GetOrCreateCudnnPlan(
    Device device, DataType dtype, const std::vector<int64_t> &in_dims,
    const std::vector<int64_t> &w_dims, const std::vector<int64_t> &out_dims,
    Conv2dParams params, bool allow_tf32, bool deterministic, bool benchmark,
    PreferredAlgos preferred) {
  const int dev_idx = device.index();
  CHECK(dev_idx >= 0 && dev_idx < kMaxGpus);
  auto &dev_cache = GetGlobalPlanCaches().at(dev_idx);

  const CudnnConvKey key{
      .dtype = dtype,
      .n = static_cast<int>(in_dims[0]),
      .c_in = static_cast<int>(in_dims[1]),
      .in_h = static_cast<int>(in_dims[2]),
      .in_w = static_cast<int>(in_dims[3]),
      .c_out = static_cast<int>(w_dims[0]),
      .c_in_per_group = static_cast<int>(w_dims[1]),
      .kh = static_cast<int>(w_dims[2]),
      .kw = static_cast<int>(w_dims[3]),
      .out_h = static_cast<int>(out_dims[2]),
      .out_w = static_cast<int>(out_dims[3]),
      .stride_h = static_cast<int>(params.stride_h),
      .stride_w = static_cast<int>(params.stride_w),
      .pad_h = static_cast<int>(params.pad_h),
      .pad_w = static_cast<int>(params.pad_w),
      .dilation_h = static_cast<int>(params.dilation_h),
      .dilation_w = static_cast<int>(params.dilation_w),
      .groups = static_cast<int>(params.groups),
      .allow_tf32 = allow_tf32,
      .deterministic = deterministic,
      .benchmark = benchmark,
      .pref_fwd = preferred.fwd,
      .pref_bwd_data = preferred.bwd_data,
      .pref_bwd_filter = preferred.bwd_filter,
  };

  {
    std::lock_guard<std::mutex> lock(dev_cache.mutex);
    auto it = dev_cache.plans.find(key);
    if (it != dev_cache.plans.end()) {
      return it->second;
    }
    if (dev_cache.plans.size() >= kMaxCachedPlansPerDevice) {
      dev_cache.plans.clear();
    }

    auto plan = std::make_shared<CachedCudnnPlan>();
    const cudnnDataType_t cudnn_dt = ToCudnnDataType(dtype);
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&plan->x_desc));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&plan->y_desc));
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&plan->w_desc));

    CUDNN_CHECK(cudnnSetTensor4dDescriptor(plan->x_desc, CUDNN_TENSOR_NCHW,
                                           cudnn_dt, key.n, key.c_in, key.in_h,
                                           key.in_w));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(plan->y_desc, CUDNN_TENSOR_NCHW,
                                           cudnn_dt, key.n, key.c_out,
                                           key.out_h, key.out_w));
    CUDNN_CHECK(cudnnSetFilter4dDescriptor(plan->w_desc, cudnn_dt,
                                           CUDNN_TENSOR_NCHW, key.c_out,
                                           key.c_in_per_group, key.kh, key.kw));

    plan->pad_h = key.pad_h;
    plan->pad_w = key.pad_w;
    plan->stride_h = key.stride_h;
    plan->stride_w = key.stride_w;
    plan->dilation_h = key.dilation_h;
    plan->dilation_w = key.dilation_w;
    plan->groups = key.groups;
    plan->dtype = dtype;
    plan->strict_fp32_fma = (dtype == DataType::kFLOAT32 && !allow_tf32);
    plan->init_math_type = CUDNN_DEFAULT_MATH;
    if (dtype == DataType::kFLOAT16 || dtype == DataType::kBFLOAT16) {
      plan->init_math_type = CUDNN_TENSOR_OP_MATH;
    } else if (plan->strict_fp32_fma) {
      plan->init_math_type = CUDNN_FMA_MATH;
    }

    dev_cache.plans.emplace(key, plan);
    return plan;
  }
}

std::shared_ptr<const CudnnDirectionConfig<cudnnConvolutionFwdAlgo_t>>
GetCachedFwdConfig(
    const std::shared_ptr<CachedCudnnPlan> &plan, cudnnHandle_t handle,
    Device device, bool want_deterministic, bool use_benchmark, int preferred,
    const void *x_ptr, const void *w_ptr, void *y_ptr, cudaStream_t stream,
    size_t max_ws_override = std::numeric_limits<size_t>::max()) {
  std::lock_guard<std::mutex> lock(plan->mutex);
  if (plan->fwd_cfg != nullptr && plan->fwd_cfg->ws_bytes <= max_ws_override) {
    g_cudnn_plan_cache_hits.fetch_add(1, std::memory_order_relaxed);
    return plan->fwd_cfg;
  }

  auto cfg =
      std::make_shared<CudnnDirectionConfig<cudnnConvolutionFwdAlgo_t>>();
  cfg->algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
  cfg->math_type = plan->init_math_type;
  cfg->conv_desc = CreateCudnnConvDesc(
      plan->pad_h, plan->pad_w, plan->stride_h, plan->stride_w,
      plan->dilation_h, plan->dilation_w, plan->groups, plan->init_math_type);

  const size_t ws_limit = CudnnWorkspaceLimit(device);
  size_t hard_ws_cap = std::min(ws_limit, max_ws_override);
  int returned_cnt = 0;
  std::array<cudnnConvolutionFwdAlgoPerf_t,
             2 * CUDNN_CONVOLUTION_FWD_ALGO_COUNT>
      perf_results{};
  CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(
      handle, plan->x_desc, plan->w_desc, cfg->conv_desc, plan->y_desc,
      static_cast<int>(perf_results.size()), &returned_cnt,
      perf_results.data()));

  auto select_pass = [&](const auto &results, int count, bool strict_det,
                         bool tensor_op_only, bool require_preferred_match,
                         size_t max_ws, cudnnConvolutionFwdAlgo_t *algo_out,
                         cudnnMathType_t *math_out) -> bool {
    bool ok = false;
    for (int i = 0; i < count; ++i) {
      const auto &candidate = results[i];
      if (candidate.status != CUDNN_STATUS_SUCCESS ||
          candidate.memory > max_ws ||
          (plan->strict_fp32_fma && candidate.mathType != CUDNN_FMA_MATH) ||
          (strict_det && candidate.determinism != CUDNN_DETERMINISTIC) ||
          (tensor_op_only && !IsTensorOpMathType(candidate.mathType))) {
        continue;
      }
      const bool match = static_cast<int>(candidate.algo) == preferred;
      if (require_preferred_match && !match) {
        continue;
      }
      if (!ok || match) {
        *algo_out = candidate.algo;
        *math_out = candidate.mathType;
        ok = true;
      }
      if (preferred < 0 || match) {
        break;
      }
    }
    return ok;
  };

  static constexpr size_t kMinRetryFindWsBytes = 1024ULL * 1024ULL;
  size_t effective_ws_limit = hard_ws_cap;
  bool ran_find = false;
  int find_cnt = 0;
  std::array<cudnnConvolutionFwdAlgoPerf_t,
             2 * CUDNN_CONVOLUTION_FWD_ALGO_COUNT>
      find_results{};
  if (use_benchmark && preferred < 0 && x_ptr != nullptr && w_ptr != nullptr &&
      y_ptr != nullptr) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    {
      core::DeviceGuard guard(device);
      if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        free_bytes = 0;
      }
    }
    if (free_bytes > 0) {
      effective_ws_limit = std::min(hard_ws_cap, (free_bytes / 4) * 3);
    }
    size_t max_candidate_ws = 0;
    for (int i = 0; i < returned_cnt; ++i) {
      if (perf_results[i].status == CUDNN_STATUS_SUCCESS &&
          perf_results[i].memory <= effective_ws_limit &&
          !(plan->strict_fp32_fma &&
            perf_results[i].mathType != CUDNN_FMA_MATH)) {
        max_candidate_ws = std::max(max_candidate_ws, perf_results[i].memory);
      }
    }
    size_t find_ws_bytes = max_candidate_ws;
    void *find_ws = nullptr;
    while (find_ws_bytes > 0) {
      const size_t try_bytes = find_ws_bytes;
      const cudaError_t alloc_err =
          cudaMallocAsync(&find_ws, try_bytes, stream);
      if (alloc_err == cudaSuccess) {
        break;
      }
      if (alloc_err != cudaErrorMemoryAllocation) {
        CUDA_CHECK(alloc_err);
      }
      (void)cudaGetLastError();
      find_ws = nullptr;
      hard_ws_cap = std::min(hard_ws_cap, try_bytes - 1);
      effective_ws_limit = std::min(effective_ws_limit, hard_ws_cap);
      find_ws_bytes = try_bytes / 2;
      if (find_ws_bytes < kMinRetryFindWsBytes) {
        find_ws_bytes = 0;
      }
    }
    CUDNN_CHECK(
        cudnnSetConvolutionMathType(cfg->conv_desc, plan->init_math_type));
    const cudnnStatus_t find_st = cudnnFindConvolutionForwardAlgorithmEx(
        handle, plan->x_desc, x_ptr, plan->w_desc, w_ptr, cfg->conv_desc,
        plan->y_desc, y_ptr, static_cast<int>(find_results.size()), &find_cnt,
        find_results.data(), find_ws, find_ws_bytes);
    if (find_st != CUDNN_STATUS_SUCCESS &&
        cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
    }
    if (find_ws != nullptr) {
      CUDA_CHECK(cudaFreeAsync(find_ws, stream));
    }
    if (find_st == CUDNN_STATUS_SUCCESS && find_cnt > 0) {
      ran_find = true;
      g_cudnn_findex_calls.fetch_add(1, std::memory_order_relaxed);
    }
  }

  const bool prefer_tensor_op =
      (plan->dtype == DataType::kFLOAT16 || plan->dtype == DataType::kBFLOAT16);
  auto try_ws_budget = [&](size_t max_ws, cudnnMathType_t *math_out) -> bool {
    auto try_math = [&](bool tensor_op_only,
                        bool require_preferred_match) -> bool {
      bool ok = false;
      if (ran_find) {
        ok = select_pass(find_results, find_cnt, want_deterministic,
                         tensor_op_only, require_preferred_match, max_ws,
                         &cfg->algo, math_out);
      }
      if (!ok) {
        ok = select_pass(perf_results, returned_cnt, want_deterministic,
                         tensor_op_only, require_preferred_match, max_ws,
                         &cfg->algo, math_out);
      }
      return ok;
    };
    auto try_pref_tier = [&](bool require_preferred_match) -> bool {
      if (prefer_tensor_op &&
          try_math(/*tensor_op_only=*/true, require_preferred_match)) {
        return true;
      }
      return try_math(/*tensor_op_only=*/false, require_preferred_match);
    };
    if (preferred >= 0 && try_pref_tier(/*require_preferred_match=*/true)) {
      return true;
    }
    return try_pref_tier(/*require_preferred_match=*/false);
  };

  cudnnMathType_t chosen_math_type = CUDNN_DEFAULT_MATH;
  bool found = try_ws_budget(effective_ws_limit, &chosen_math_type);
  if (!found && effective_ws_limit < hard_ws_cap) {
    found = try_ws_budget(hard_ws_cap, &chosen_math_type);
  }
  if (!found) {
    const std::array<cudnnConvolutionFwdAlgo_t, 2> fallback_algos = {
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM,
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
    };
    CUDNN_CHECK(
        cudnnSetConvolutionMathType(cfg->conv_desc, plan->init_math_type));
    for (cudnnConvolutionFwdAlgo_t fallback : fallback_algos) {
      size_t probe_ws = 0;
      const cudnnStatus_t probe_status =
          cudnnGetConvolutionForwardWorkspaceSize(
              handle, plan->x_desc, plan->w_desc, cfg->conv_desc, plan->y_desc,
              fallback, &probe_ws);
      if (probe_status == CUDNN_STATUS_SUCCESS && probe_ws <= hard_ws_cap) {
        cfg->algo = fallback;
        chosen_math_type = plan->init_math_type;
        found = true;
        break;
      }
    }
  }
  CHECK(found) << "cuDNN failed to find a valid forward conv algorithm";

  cfg->math_type = chosen_math_type;
  CUDNN_CHECK(cudnnSetConvolutionMathType(cfg->conv_desc, cfg->math_type));
  CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
      handle, plan->x_desc, plan->w_desc, cfg->conv_desc, plan->y_desc,
      cfg->algo, &cfg->ws_bytes));
  CHECK_LE(cfg->ws_bytes, hard_ws_cap);
  if (std::getenv("INFINITRAIN_CUDNN_TRACE") != nullptr) {
    LOG(ERROR) << "[CUDNN-FWD] algo=" << static_cast<int>(cfg->algo)
               << " bytes=" << cfg->ws_bytes;
  }
  if (max_ws_override == std::numeric_limits<size_t>::max()) {
    plan->fwd_cfg = cfg;
  }
  return cfg;
}

std::shared_ptr<const CudnnDirectionConfig<cudnnConvolutionBwdDataAlgo_t>>
GetCachedBwdDataConfig(
    const std::shared_ptr<CachedCudnnPlan> &plan, cudnnHandle_t handle,
    Device device, bool want_deterministic, bool use_benchmark, int preferred,
    const void *w_ptr, const void *dy_ptr, void *dx_ptr, cudaStream_t stream,
    size_t max_ws_override = std::numeric_limits<size_t>::max()) {
  std::lock_guard<std::mutex> lock(plan->mutex);
  if (plan->bwd_data_cfg != nullptr &&
      plan->bwd_data_cfg->ws_bytes <= max_ws_override) {
    g_cudnn_plan_cache_hits.fetch_add(1, std::memory_order_relaxed);
    return plan->bwd_data_cfg;
  }

  auto cfg =
      std::make_shared<CudnnDirectionConfig<cudnnConvolutionBwdDataAlgo_t>>();
  cfg->algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
  cfg->math_type = plan->init_math_type;
  cfg->conv_desc = CreateCudnnConvDesc(
      plan->pad_h, plan->pad_w, plan->stride_h, plan->stride_w,
      plan->dilation_h, plan->dilation_w, plan->groups, plan->init_math_type);

  const size_t ws_limit = CudnnWorkspaceLimit(device);
  size_t hard_ws_cap = std::min(ws_limit, max_ws_override);
  int returned_cnt = 0;
  std::array<cudnnConvolutionBwdDataAlgoPerf_t,
             2 * CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT>
      perf_results{};
  CUDNN_CHECK(cudnnGetConvolutionBackwardDataAlgorithm_v7(
      handle, plan->w_desc, plan->y_desc, cfg->conv_desc, plan->x_desc,
      static_cast<int>(perf_results.size()), &returned_cnt,
      perf_results.data()));

  auto select_pass = [&](const auto &results, int count, bool strict_det,
                         bool tensor_op_only, bool require_preferred_match,
                         size_t max_ws, cudnnConvolutionBwdDataAlgo_t *algo_out,
                         cudnnMathType_t *math_out) -> bool {
    bool ok = false;
    for (int i = 0; i < count; ++i) {
      const auto &candidate = results[i];
      if (candidate.status != CUDNN_STATUS_SUCCESS ||
          candidate.memory > max_ws ||
          (plan->strict_fp32_fma && candidate.mathType != CUDNN_FMA_MATH) ||
          (strict_det && candidate.determinism != CUDNN_DETERMINISTIC) ||
          (tensor_op_only && !IsTensorOpMathType(candidate.mathType))) {
        continue;
      }
      const bool match = static_cast<int>(candidate.algo) == preferred;
      if (require_preferred_match && !match) {
        continue;
      }
      if (!ok || match) {
        *algo_out = candidate.algo;
        *math_out = candidate.mathType;
        ok = true;
      }
      if (preferred < 0 || match) {
        break;
      }
    }
    return ok;
  };

  static constexpr size_t kMinRetryFindWsBytes = 1024ULL * 1024ULL;
  size_t effective_ws_limit = hard_ws_cap;
  bool ran_find = false;
  int find_cnt = 0;
  std::array<cudnnConvolutionBwdDataAlgoPerf_t,
             2 * CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT>
      find_results{};
  if (use_benchmark && preferred < 0 && w_ptr != nullptr && dy_ptr != nullptr &&
      dx_ptr != nullptr) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    {
      core::DeviceGuard guard(device);
      if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        free_bytes = 0;
      }
    }
    if (free_bytes > 0) {
      effective_ws_limit = std::min(hard_ws_cap, (free_bytes / 4) * 3);
    }
    size_t max_candidate_ws = 0;
    for (int i = 0; i < returned_cnt; ++i) {
      if (perf_results[i].status == CUDNN_STATUS_SUCCESS &&
          perf_results[i].memory <= effective_ws_limit &&
          !(plan->strict_fp32_fma &&
            perf_results[i].mathType != CUDNN_FMA_MATH)) {
        max_candidate_ws = std::max(max_candidate_ws, perf_results[i].memory);
      }
    }
    size_t find_ws_bytes = max_candidate_ws;
    void *find_ws = nullptr;
    while (find_ws_bytes > 0) {
      const size_t try_bytes = find_ws_bytes;
      const cudaError_t alloc_err =
          cudaMallocAsync(&find_ws, try_bytes, stream);
      if (alloc_err == cudaSuccess) {
        break;
      }
      if (alloc_err != cudaErrorMemoryAllocation) {
        CUDA_CHECK(alloc_err);
      }
      (void)cudaGetLastError();
      find_ws = nullptr;
      hard_ws_cap = std::min(hard_ws_cap, try_bytes - 1);
      effective_ws_limit = std::min(effective_ws_limit, hard_ws_cap);
      find_ws_bytes = try_bytes / 2;
      if (find_ws_bytes < kMinRetryFindWsBytes) {
        find_ws_bytes = 0;
      }
    }
    CUDNN_CHECK(
        cudnnSetConvolutionMathType(cfg->conv_desc, plan->init_math_type));
    const cudnnStatus_t find_st = cudnnFindConvolutionBackwardDataAlgorithmEx(
        handle, plan->w_desc, w_ptr, plan->y_desc, dy_ptr, cfg->conv_desc,
        plan->x_desc, dx_ptr, static_cast<int>(find_results.size()), &find_cnt,
        find_results.data(), find_ws, find_ws_bytes);
    if (find_st != CUDNN_STATUS_SUCCESS &&
        cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
    }
    if (find_ws != nullptr) {
      CUDA_CHECK(cudaFreeAsync(find_ws, stream));
    }
    if (find_st == CUDNN_STATUS_SUCCESS && find_cnt > 0) {
      ran_find = true;
      g_cudnn_findex_calls.fetch_add(1, std::memory_order_relaxed);
    }
  }

  const bool prefer_tensor_op =
      (plan->dtype == DataType::kFLOAT16 || plan->dtype == DataType::kBFLOAT16);
  auto try_ws_budget = [&](size_t max_ws, cudnnMathType_t *math_out) -> bool {
    auto try_math = [&](bool tensor_op_only,
                        bool require_preferred_match) -> bool {
      bool ok = false;
      if (ran_find) {
        ok = select_pass(find_results, find_cnt, want_deterministic,
                         tensor_op_only, require_preferred_match, max_ws,
                         &cfg->algo, math_out);
      }
      if (!ok) {
        ok = select_pass(perf_results, returned_cnt, want_deterministic,
                         tensor_op_only, require_preferred_match, max_ws,
                         &cfg->algo, math_out);
      }
      return ok;
    };
    auto try_pref_tier = [&](bool require_preferred_match) -> bool {
      if (prefer_tensor_op &&
          try_math(/*tensor_op_only=*/true, require_preferred_match)) {
        return true;
      }
      return try_math(/*tensor_op_only=*/false, require_preferred_match);
    };
    if (preferred >= 0 && try_pref_tier(/*require_preferred_match=*/true)) {
      return true;
    }
    return try_pref_tier(/*require_preferred_match=*/false);
  };

  cudnnMathType_t chosen_math_type = CUDNN_DEFAULT_MATH;
  bool found = try_ws_budget(effective_ws_limit, &chosen_math_type);
  if (!found && effective_ws_limit < hard_ws_cap) {
    found = try_ws_budget(hard_ws_cap, &chosen_math_type);
  }
  if (!found) {
    const cudnnConvolutionBwdDataAlgo_t fallback =
        CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
    size_t probe_ws = 0;
    CUDNN_CHECK(
        cudnnSetConvolutionMathType(cfg->conv_desc, plan->init_math_type));
    const cudnnStatus_t probe_status =
        cudnnGetConvolutionBackwardDataWorkspaceSize(
            handle, plan->w_desc, plan->y_desc, cfg->conv_desc, plan->x_desc,
            fallback, &probe_ws);
    if (probe_status == CUDNN_STATUS_SUCCESS && probe_ws <= hard_ws_cap) {
      cfg->algo = fallback;
      chosen_math_type = plan->init_math_type;
      found = true;
    }
  }
  CHECK(found) << "cuDNN failed to find a valid backward-data algorithm";

  cfg->math_type = chosen_math_type;
  CUDNN_CHECK(cudnnSetConvolutionMathType(cfg->conv_desc, cfg->math_type));
  CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
      handle, plan->w_desc, plan->y_desc, cfg->conv_desc, plan->x_desc,
      cfg->algo, &cfg->ws_bytes));
  CHECK_LE(cfg->ws_bytes, hard_ws_cap);
  if (max_ws_override == std::numeric_limits<size_t>::max()) {
    plan->bwd_data_cfg = cfg;
  }
  return cfg;
}

std::shared_ptr<const CudnnDirectionConfig<cudnnConvolutionBwdFilterAlgo_t>>
GetCachedBwdFilterConfig(
    const std::shared_ptr<CachedCudnnPlan> &plan, cudnnHandle_t handle,
    Device device, bool want_deterministic, bool use_benchmark, int preferred,
    const void *x_ptr, const void *dy_ptr, void *dw_ptr, cudaStream_t stream,
    size_t max_ws_override = std::numeric_limits<size_t>::max()) {
  std::lock_guard<std::mutex> lock(plan->mutex);
  if (plan->bwd_filter_cfg != nullptr &&
      plan->bwd_filter_cfg->ws_bytes <= max_ws_override) {
    g_cudnn_plan_cache_hits.fetch_add(1, std::memory_order_relaxed);
    return plan->bwd_filter_cfg;
  }

  auto cfg =
      std::make_shared<CudnnDirectionConfig<cudnnConvolutionBwdFilterAlgo_t>>();
  cfg->algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
  cfg->math_type = plan->init_math_type;
  cfg->conv_desc = CreateCudnnConvDesc(
      plan->pad_h, plan->pad_w, plan->stride_h, plan->stride_w,
      plan->dilation_h, plan->dilation_w, plan->groups, plan->init_math_type);

  const size_t ws_limit = CudnnWorkspaceLimit(device);
  size_t hard_ws_cap = std::min(ws_limit, max_ws_override);
  int returned_cnt = 0;
  std::array<cudnnConvolutionBwdFilterAlgoPerf_t,
             2 * CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT>
      perf_results{};
  CUDNN_CHECK(cudnnGetConvolutionBackwardFilterAlgorithm_v7(
      handle, plan->x_desc, plan->y_desc, cfg->conv_desc, plan->w_desc,
      static_cast<int>(perf_results.size()), &returned_cnt,
      perf_results.data()));

  auto select_pass = [&](const auto &results, int count, bool strict_det,
                         bool tensor_op_only, bool require_preferred_match,
                         size_t max_ws,
                         cudnnConvolutionBwdFilterAlgo_t *algo_out,
                         cudnnMathType_t *math_out) -> bool {
    bool ok = false;
    for (int i = 0; i < count; ++i) {
      const auto &candidate = results[i];
      if (candidate.status != CUDNN_STATUS_SUCCESS ||
          candidate.memory > max_ws ||
          (plan->strict_fp32_fma && candidate.mathType != CUDNN_FMA_MATH) ||
          (strict_det && candidate.determinism != CUDNN_DETERMINISTIC) ||
          (tensor_op_only && !IsTensorOpMathType(candidate.mathType))) {
        continue;
      }
      const bool match = static_cast<int>(candidate.algo) == preferred;
      if (require_preferred_match && !match) {
        continue;
      }
      if (!ok || match) {
        *algo_out = candidate.algo;
        *math_out = candidate.mathType;
        ok = true;
      }
      if (preferred < 0 || match) {
        break;
      }
    }
    return ok;
  };

  static constexpr size_t kMinRetryFindWsBytes = 1024ULL * 1024ULL;
  size_t effective_ws_limit = hard_ws_cap;
  bool ran_find = false;
  int find_cnt = 0;
  std::array<cudnnConvolutionBwdFilterAlgoPerf_t,
             2 * CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT>
      find_results{};
  if (use_benchmark && preferred < 0 && x_ptr != nullptr && dy_ptr != nullptr &&
      dw_ptr != nullptr) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    {
      core::DeviceGuard guard(device);
      if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        free_bytes = 0;
      }
    }
    if (free_bytes > 0) {
      effective_ws_limit = std::min(hard_ws_cap, (free_bytes / 4) * 3);
    }
    size_t max_candidate_ws = 0;
    for (int i = 0; i < returned_cnt; ++i) {
      if (perf_results[i].status == CUDNN_STATUS_SUCCESS &&
          perf_results[i].memory <= effective_ws_limit &&
          !(plan->strict_fp32_fma &&
            perf_results[i].mathType != CUDNN_FMA_MATH)) {
        max_candidate_ws = std::max(max_candidate_ws, perf_results[i].memory);
      }
    }
    size_t find_ws_bytes = max_candidate_ws;
    void *find_ws = nullptr;
    while (find_ws_bytes > 0) {
      const size_t try_bytes = find_ws_bytes;
      const cudaError_t alloc_err =
          cudaMallocAsync(&find_ws, try_bytes, stream);
      if (alloc_err == cudaSuccess) {
        break;
      }
      if (alloc_err != cudaErrorMemoryAllocation) {
        CUDA_CHECK(alloc_err);
      }
      (void)cudaGetLastError();
      find_ws = nullptr;
      hard_ws_cap = std::min(hard_ws_cap, try_bytes - 1);
      effective_ws_limit = std::min(effective_ws_limit, hard_ws_cap);
      find_ws_bytes = try_bytes / 2;
      if (find_ws_bytes < kMinRetryFindWsBytes) {
        find_ws_bytes = 0;
      }
    }
    CUDNN_CHECK(
        cudnnSetConvolutionMathType(cfg->conv_desc, plan->init_math_type));
    const cudnnStatus_t find_st = cudnnFindConvolutionBackwardFilterAlgorithmEx(
        handle, plan->x_desc, x_ptr, plan->y_desc, dy_ptr, cfg->conv_desc,
        plan->w_desc, dw_ptr, static_cast<int>(find_results.size()), &find_cnt,
        find_results.data(), find_ws, find_ws_bytes);
    if (find_st != CUDNN_STATUS_SUCCESS &&
        cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
    }
    if (find_ws != nullptr) {
      CUDA_CHECK(cudaFreeAsync(find_ws, stream));
    }
    if (find_st == CUDNN_STATUS_SUCCESS && find_cnt > 0) {
      ran_find = true;
      g_cudnn_findex_calls.fetch_add(1, std::memory_order_relaxed);
    }
  }

  const bool prefer_tensor_op =
      (plan->dtype == DataType::kFLOAT16 || plan->dtype == DataType::kBFLOAT16);
  auto try_ws_budget = [&](size_t max_ws, cudnnMathType_t *math_out) -> bool {
    auto try_math = [&](bool tensor_op_only,
                        bool require_preferred_match) -> bool {
      bool ok = false;
      if (ran_find) {
        ok = select_pass(find_results, find_cnt, want_deterministic,
                         tensor_op_only, require_preferred_match, max_ws,
                         &cfg->algo, math_out);
      }
      if (!ok) {
        ok = select_pass(perf_results, returned_cnt, want_deterministic,
                         tensor_op_only, require_preferred_match, max_ws,
                         &cfg->algo, math_out);
      }
      return ok;
    };
    auto try_pref_tier = [&](bool require_preferred_match) -> bool {
      if (prefer_tensor_op &&
          try_math(/*tensor_op_only=*/true, require_preferred_match)) {
        return true;
      }
      return try_math(/*tensor_op_only=*/false, require_preferred_match);
    };
    if (preferred >= 0 && try_pref_tier(/*require_preferred_match=*/true)) {
      return true;
    }
    return try_pref_tier(/*require_preferred_match=*/false);
  };

  cudnnMathType_t chosen_math_type = CUDNN_DEFAULT_MATH;
  bool found = try_ws_budget(effective_ws_limit, &chosen_math_type);
  if (!found && effective_ws_limit < hard_ws_cap) {
    found = try_ws_budget(hard_ws_cap, &chosen_math_type);
  }
  if (!found) {
    const cudnnConvolutionBwdFilterAlgo_t fallback =
        CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
    size_t probe_ws = 0;
    CUDNN_CHECK(
        cudnnSetConvolutionMathType(cfg->conv_desc, plan->init_math_type));
    const cudnnStatus_t probe_status =
        cudnnGetConvolutionBackwardFilterWorkspaceSize(
            handle, plan->x_desc, plan->y_desc, cfg->conv_desc, plan->w_desc,
            fallback, &probe_ws);
    if (probe_status == CUDNN_STATUS_SUCCESS && probe_ws <= hard_ws_cap) {
      cfg->algo = fallback;
      chosen_math_type = plan->init_math_type;
      found = true;
    }
  }
  CHECK(found) << "cuDNN failed to find a valid backward-filter algorithm";

  cfg->math_type = chosen_math_type;
  CUDNN_CHECK(cudnnSetConvolutionMathType(cfg->conv_desc, cfg->math_type));
  CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
      handle, plan->x_desc, plan->y_desc, cfg->conv_desc, plan->w_desc,
      cfg->algo, &cfg->ws_bytes));
  CHECK_LE(cfg->ws_bytes, hard_ws_cap);
  if (max_ws_override == std::numeric_limits<size_t>::max()) {
    plan->bwd_filter_cfg = cfg;
  }
  return cfg;
}

std::shared_ptr<Tensor> Conv2dForwardCudnn(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &bias, Conv2dParams params,
    const std::vector<int64_t> &out_dims, PreferredAlgos preferred,
    cudaStream_t stream) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  const DataType dtype = input->Dtype();
  const Device device = input->GetDevice();

  auto output = std::make_shared<Tensor>(out_dims, dtype, device);
  if (output->NumElements() == 0) {
    return output;
  }

  cudnnHandle_t handle = GetCudnnHandle(device, stream);
  const bool allow_tf32 = AllowTf32Env();
  const bool want_deterministic = RequireDeterministicEnv();
  const bool use_benchmark = UseCudnnBenchmarkEnv(want_deterministic);
  auto plan = GetOrCreateCudnnPlan(device, dtype, in_dims, w_dims, out_dims,
                                   params, allow_tf32, want_deterministic,
                                   use_benchmark, preferred);
  size_t max_ws_override = std::numeric_limits<size_t>::max();
  std::shared_ptr<const CudnnDirectionConfig<cudnnConvolutionFwdAlgo_t>> cfg;
  void *workspace = nullptr;
  while (true) {
    cfg = GetCachedFwdConfig(plan, handle, device, want_deterministic,
                             use_benchmark, preferred.fwd, input->DataPtr(),
                             weight->DataPtr(), output->DataPtr(), stream,
                             max_ws_override);
    if (cfg->ws_bytes == 0) {
      break;
    }
    const cudaError_t alloc_err =
        cudaMallocAsync(&workspace, cfg->ws_bytes, stream);
    if (alloc_err == cudaSuccess) {
      break;
    }
    if (alloc_err != cudaErrorMemoryAllocation) {
      LOG(FATAL) << "CUDA Error: " << cudaGetErrorString(alloc_err) << " at "
                 << __FILE__ << ":" << __LINE__;
    }
    (void)cudaGetLastError();
    workspace = nullptr;
    max_ws_override = cfg->ws_bytes - 1;
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionForward(
      handle, &alpha, plan->x_desc, input->DataPtr(), plan->w_desc,
      weight->DataPtr(), cfg->conv_desc, cfg->algo, workspace, cfg->ws_bytes,
      &beta, plan->y_desc, output->DataPtr()));

  if (workspace != nullptr) {
    CUDA_CHECK(cudaFreeAsync(workspace, stream));
  }

  if (bias != nullptr) {
    const int64_t total_elems = static_cast<int64_t>(output->NumElements());
    const int64_t c_out = out_dims[1];
    const int64_t out_hw = out_dims[2] * out_dims[3];
    const int block = 256;
    const int grid = static_cast<int>(
        std::min<int64_t>(CEIL_DIV(total_elems, block), 65535));
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          AddConvBiasNCHWKernel<T><<<grid, block, 0, stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(bias->DataPtr()), total_elems, c_out,
              out_hw);
        },
        "CUDA AddConvBiasNCHW");
  }
  return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackwardCudnn(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &grad_output,
                    const std::vector<int64_t> &input_dims,
                    const std::vector<int64_t> &weight_dims,
                    Conv2dParams params, bool need_input_grad,
                    bool need_weight_grad, bool need_bias_grad,
                    PreferredAlgos preferred, cudaStream_t stream) {
  const DataType dtype = grad_output->Dtype();
  const Device device = grad_output->GetDevice();
  const auto &out_dims = grad_output->Dims();
  cudnnHandle_t handle = GetCudnnHandle(device, stream);
  const bool allow_tf32 = AllowTf32Env();
  const bool want_deterministic = RequireDeterministicEnv();
  const bool use_benchmark = UseCudnnBenchmarkEnv(want_deterministic);
  auto plan = GetOrCreateCudnnPlan(
      device, dtype, input_dims, weight_dims, out_dims, params, allow_tf32,
      want_deterministic, use_benchmark, preferred);

  const float alpha = 1.0f;
  const float beta = 0.0f;

  std::shared_ptr<Tensor> grad_input = nullptr;
  if (need_input_grad) {
    CHECK_NE(weight, nullptr);
    auto w_cast = (weight->Dtype() == dtype)
                      ? weight
                      : std::make_shared<Tensor>(weight->To(dtype));
    grad_input = std::make_shared<Tensor>(input_dims, dtype, device);
    size_t max_ws_override = std::numeric_limits<size_t>::max();
    std::shared_ptr<const CudnnDirectionConfig<cudnnConvolutionBwdDataAlgo_t>>
        cfg;
    void *ws = nullptr;
    while (true) {
      cfg = GetCachedBwdDataConfig(
          plan, handle, device, want_deterministic, use_benchmark,
          preferred.bwd_data, w_cast->DataPtr(), grad_output->DataPtr(),
          grad_input->DataPtr(), stream, max_ws_override);
      if (cfg->ws_bytes == 0) {
        break;
      }
      const cudaError_t alloc_err = cudaMallocAsync(&ws, cfg->ws_bytes, stream);
      if (alloc_err == cudaSuccess) {
        break;
      }
      if (alloc_err != cudaErrorMemoryAllocation) {
        LOG(FATAL) << "CUDA Error: " << cudaGetErrorString(alloc_err) << " at "
                   << __FILE__ << ":" << __LINE__;
      }
      (void)cudaGetLastError();
      ws = nullptr;
      max_ws_override = cfg->ws_bytes - 1;
    }
    CUDNN_CHECK(cudnnConvolutionBackwardData(
        handle, &alpha, plan->w_desc, w_cast->DataPtr(), plan->y_desc,
        grad_output->DataPtr(), cfg->conv_desc, cfg->algo, ws, cfg->ws_bytes,
        &beta, plan->x_desc, grad_input->DataPtr()));
    if (ws != nullptr) {
      CUDA_CHECK(cudaFreeAsync(ws, stream));
    }
  }

  std::shared_ptr<Tensor> grad_weight = nullptr;
  if (need_weight_grad) {
    CHECK_NE(input, nullptr);
    auto in_cast = (input->Dtype() == dtype)
                       ? input
                       : std::make_shared<Tensor>(input->To(dtype));
    grad_weight = std::make_shared<Tensor>(weight_dims, dtype, device);
    size_t max_ws_override = std::numeric_limits<size_t>::max();
    std::shared_ptr<const CudnnDirectionConfig<cudnnConvolutionBwdFilterAlgo_t>>
        cfg;
    void *ws = nullptr;
    while (true) {
      cfg = GetCachedBwdFilterConfig(
          plan, handle, device, want_deterministic, use_benchmark,
          preferred.bwd_filter, in_cast->DataPtr(), grad_output->DataPtr(),
          grad_weight->DataPtr(), stream, max_ws_override);
      if (cfg->ws_bytes == 0) {
        break;
      }
      const cudaError_t alloc_err = cudaMallocAsync(&ws, cfg->ws_bytes, stream);
      if (alloc_err == cudaSuccess) {
        break;
      }
      if (alloc_err != cudaErrorMemoryAllocation) {
        LOG(FATAL) << "CUDA Error: " << cudaGetErrorString(alloc_err) << " at "
                   << __FILE__ << ":" << __LINE__;
      }
      (void)cudaGetLastError();
      ws = nullptr;
      max_ws_override = cfg->ws_bytes - 1;
    }
    CUDNN_CHECK(cudnnConvolutionBackwardFilter(
        handle, &alpha, plan->x_desc, in_cast->DataPtr(), plan->y_desc,
        grad_output->DataPtr(), cfg->conv_desc, cfg->algo, ws, cfg->ws_bytes,
        &beta, plan->w_desc, grad_weight->DataPtr()));
    if (ws != nullptr) {
      CUDA_CHECK(cudaFreeAsync(ws, stream));
    }
  }

  std::shared_ptr<Tensor> grad_bias = nullptr;
  if (need_bias_grad) {
    const int64_t n_batch = out_dims[0];
    const int64_t c_out = out_dims[1];
    const int64_t out_hw = out_dims[2] * out_dims[3];
    const int grid = static_cast<int>(std::min<int64_t>(c_out, 65535));
    grad_bias =
        std::make_shared<Tensor>(std::vector<int64_t>{c_out}, dtype, device);
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          Conv2dBackwardBiasKernel<256, T><<<grid, 256, 0, stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_bias->DataPtr()), n_batch, c_out, out_hw);
        },
        "CUDA Conv2dBackwardBias");
  }

  return {grad_input, grad_weight, grad_bias};
}
#endif  // USE_CUDNN

// Pre-Ampere cuDNN and cuBLAS lack native BF16 convolution/GEMM.
// Preserve the public BF16 inputs and outputs, using FP32 internally.
bool EmulateBFloat16Conv(DataType dtype, Device device) {
  if (dtype != DataType::kBFLOAT16) {
    return false;
  }
  int major = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                    device.index()));
  return major < 8;
}

std::shared_ptr<Tensor> CastConvTensor(const std::shared_ptr<Tensor> &tensor,
                                       DataType dtype) {
  if (!tensor || tensor->Dtype() == dtype) {
    return tensor;
  }
  return std::make_shared<Tensor>(tensor->To(dtype));
}

ConvBackend ResolveCudaConvBackend(ConvBackend requested) {
  if (requested == ConvBackend::kAuto) {
#ifdef USE_CUDNN
    return ConvBackend::kCudnn;
#else
    return ConvBackend::kCustom;
#endif
  }
  if (requested == ConvBackend::kCudnn) {
#ifdef USE_CUDNN
    return ConvBackend::kCudnn;
#else
    LOG(WARNING) << "ConvBackend::kCudnn requested, but InfiniTrain was built "
                    "without USE_CUDNN; falling back to ConvBackend::kCustom.";
    return ConvBackend::kCustom;
#endif
  }
  return requested;
}

}  // namespace

#ifdef USE_CUDNN
bool Conv2dCudnnAvailable() { return true; }
#endif

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      Conv2dParams params) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  CHECK_EQ(in_dims.size(), 4) << "Conv2d expects 4D NCHW input";
  CHECK_EQ(w_dims.size(), 4) << "Conv2d expects 4D OIHW weight";

  const int64_t n_batch = in_dims[0];
  const int64_t c_in = in_dims[1];
  const int64_t in_h = in_dims[2];
  const int64_t in_w = in_dims[3];

  const int64_t c_out = w_dims[0];
  const int64_t c_in_per_group = w_dims[1];
  const int64_t kh = w_dims[2];
  const int64_t kw = w_dims[3];
  const int64_t groups = params.groups;

  CHECK_EQ(c_in, c_in_per_group * groups);
  CHECK_EQ(c_out % groups, 0);
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], c_out);
  }

  const int64_t out_h = ComputeConvOutDimCuda(in_h, kh, params.stride_h,
                                              params.pad_h, params.dilation_h);
  const int64_t out_w = ComputeConvOutDimCuda(in_w, kw, params.stride_w,
                                              params.pad_w, params.dilation_w);
  const std::vector<int64_t> out_dims = {n_batch, c_out, out_h, out_w};

  const DataType dtype = input->Dtype();
  const Device device = input->GetDevice();
  auto w_typed = CastConvTensor(weight, dtype);
  auto b_typed = CastConvTensor(bias, dtype);
  if (EmulateBFloat16Conv(dtype, device)) {
    auto output =
        Conv2dForward(CastConvTensor(input, DataType::kFLOAT32),
                      CastConvTensor(w_typed, DataType::kFLOAT32),
                      CastConvTensor(b_typed, DataType::kFLOAT32), params);
    return CastConvTensor(output, dtype);
  }

  auto *guard_impl = core::GetDeviceGuardImpl(device.type());
  core::Stream *stream_obj = guard_impl->GetStream(device);
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(stream_obj)->cuda_stream();

  const ConvBackend requested_backend = GetConvBackend();
  const ConvBackend backend = ResolveCudaConvBackend(requested_backend);
#ifdef USE_CUDNN
  const PreferredAlgos preferred_algos = ReadPreferredAlgos();
  const bool use_auto_dw3x3 = ShouldUseAutoDepthwise3x3FastPath(
      requested_backend, preferred_algos, c_in, c_out, kh, kw, params);
  if (backend == ConvBackend::kCudnn && !use_auto_dw3x3) {
    return Conv2dForwardCudnn(input, w_typed, b_typed, params, out_dims,
                              preferred_algos, stream);
  }
  if (use_auto_dw3x3) {
    g_auto_depthwise_fwd_calls.fetch_add(1, std::memory_order_relaxed);
  }
  const ConvBackend effective_backend =
      use_auto_dw3x3 ? ConvBackend::kCustom : backend;
#else
  const ConvBackend effective_backend = backend;
#endif

  auto output = std::make_shared<Tensor>(out_dims, dtype, device);
  const int64_t total_out = static_cast<int64_t>(output->NumElements());
  if (total_out == 0) {
    return output;
  }

  const int64_t out_hw = out_h * out_w;
  const int64_t in_hw = in_h * in_w;
  const int64_t c_out_per_group = c_out / groups;

  if (groups == c_in && effective_backend == ConvBackend::kCustom) {
    const int64_t c_mul = c_out / c_in;
    const int block = 256;
    const int grid =
        static_cast<int>(std::min<int64_t>(CEIL_DIV(total_out, block), 65535));
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          const T *in_ptr = static_cast<const T *>(input->DataPtr());
          const T *w_ptr = static_cast<const T *>(w_typed->DataPtr());
          const T *b_ptr =
              b_typed ? static_cast<const T *>(b_typed->DataPtr()) : nullptr;
          T *out_ptr = static_cast<T *>(output->DataPtr());
          if (kh == 3 && kw == 3 && params.dilation_h == 1 &&
              params.dilation_w == 1) {
            DepthwiseConv2d3x3ForwardKernel<T><<<grid, block, 0, stream>>>(
                in_ptr, w_ptr, b_ptr, out_ptr, total_out, c_in, c_out, c_mul,
                in_h, in_w, out_h, out_w, params.stride_h, params.stride_w,
                params.pad_h, params.pad_w);
          } else {
            DepthwiseConv2dForwardKernel<T><<<grid, block, 0, stream>>>(
                in_ptr, w_ptr, b_ptr, out_ptr, total_out, c_in, c_out, c_mul,
                in_h, in_w, out_h, out_w, kh, kw, params);
          }
        },
        "CUDA DepthwiseConv2dForward");
    return output;
  }

  const int64_t k_dim = c_in_per_group * kh * kw;
  const size_t elem_size = kDataTypeToSize.at(dtype);
  const size_t max_ws_bytes = (effective_backend == ConvBackend::kCustom)
                                  ? kMaxCustomConvWorkspaceBytes
                                  : kMaxIm2ColWorkspaceBytes;
  const bool is_winograd_3x3 =
      (kh == 3 && kw == 3 && params.stride_h == 1 && params.stride_w == 1 &&
       params.pad_h == 1 && params.pad_w == 1 && params.dilation_h == 1 &&
       params.dilation_w == 1 && groups == 1 &&
       effective_backend == ConvBackend::kCustom);
  if (is_winograd_3x3 &&
      TryRunWinograd3x3(device, dtype, input->DataPtr(), input->SizeInBytes(),
                        w_typed->DataPtr(), w_typed->SizeInBytes(),
                        b_typed ? b_typed->DataPtr() : nullptr,
                        b_typed ? b_typed->SizeInBytes() : 0, output->DataPtr(),
                        output->SizeInBytes(), n_batch, c_in, c_out, in_h, in_w,
                        /*flip_and_transpose=*/false, guard_impl, stream_obj,
                        stream)) {
    return output;
  }
  const bool is_1x1_unit =
      (kh == 1 && kw == 1 && params.stride_h == 1 && params.stride_w == 1 &&
       params.pad_h == 0 && params.pad_w == 0 &&
       effective_backend == ConvBackend::kCustom);

  if (is_1x1_unit) {
    if (groups == 1) {
      LaunchGemmSafe(device, GemmParams{
                                 .trans_a = GemmTranspose::kNoTranspose,
                                 .trans_b = GemmTranspose::kNoTranspose,
                                 .m = static_cast<int>(out_hw),
                                 .n = static_cast<int>(c_out),
                                 .k = static_cast<int>(c_in),
                                 .A = input->DataPtr(),
                                 .lda = static_cast<int>(out_hw),
                                 .B = w_typed->DataPtr(),
                                 .ldb = static_cast<int>(c_in),
                                 .C = output->DataPtr(),
                                 .ldc = static_cast<int>(out_hw),
                                 .alpha = 1.0f,
                                 .beta = 0.0f,
                                 .batch_count = static_cast<int>(n_batch),
                                 .stride_a = c_in * out_hw,
                                 .stride_b = 0,
                                 .stride_c = c_out * out_hw,
                                 .input_dtype = dtype,
                                 .output_dtype = dtype,
                             });
    } else {
      const uint8_t *in_bytes = static_cast<const uint8_t *>(input->DataPtr());
      uint8_t *out_bytes = static_cast<uint8_t *>(output->DataPtr());
      for (int64_t n = 0; n < n_batch; ++n) {
        LaunchGemmSafe(
            device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(out_hw),
                .n = static_cast<int>(c_out_per_group),
                .k = static_cast<int>(k_dim),
                .A = in_bytes +
                     static_cast<size_t>(n * c_in * out_hw) * elem_size,
                .lda = static_cast<int>(out_hw),
                .B = w_typed->DataPtr(),
                .ldb = static_cast<int>(k_dim),
                .C = out_bytes +
                     static_cast<size_t>(n * c_out * out_hw) * elem_size,
                .ldc = static_cast<int>(out_hw),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(groups),
                .stride_a = k_dim * out_hw,
                .stride_b = c_out_per_group * k_dim,
                .stride_c = c_out_per_group * out_hw,
                .input_dtype = dtype,
                .output_dtype = dtype,
            });
      }
    }
  } else {
    // max_ws_bytes is a soft batch-chunking target (minimum 1 sample).
    size_t per_sample_col_bytes = 0;
    CHECK(MulSizeChecked(static_cast<size_t>(groups),
                         static_cast<size_t>(k_dim), &per_sample_col_bytes));
    CHECK(MulSizeChecked(per_sample_col_bytes, static_cast<size_t>(out_hw),
                         &per_sample_col_bytes));
    CHECK(
        MulSizeChecked(per_sample_col_bytes, elem_size, &per_sample_col_bytes));
    const int64_t max_chunk = static_cast<int64_t>(std::max<size_t>(
        1, max_ws_bytes / std::max<size_t>(1, per_sample_col_bytes)));
    const int64_t chunk_n = std::min(n_batch, max_chunk);

    void *col_workspace = nullptr;
    size_t ws_bytes = 0;
    CHECK(MulSizeChecked(static_cast<size_t>(chunk_n), per_sample_col_bytes,
                         &ws_bytes));
    if (ws_bytes > max_ws_bytes) {
      core::DeviceGuard guard(device);
      size_t free_bytes = 0;
      size_t total_bytes = 0;
      if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
          free_bytes > 0) {
        CHECK_LE(ws_bytes, free_bytes)
            << "Single-sample Conv2d im2col workspace exceeds free GPU memory";
      } else {
        (void)cudaGetLastError();
      }
    }
    if (ws_bytes > 0) {
      guard_impl->MallocAsync(&col_workspace, ws_bytes, stream_obj);
    }

    const uint8_t *in_bytes = static_cast<const uint8_t *>(input->DataPtr());
    uint8_t *out_bytes = static_cast<uint8_t *>(output->DataPtr());

    for (int64_t n0 = 0; n0 < n_batch; n0 += chunk_n) {
      const int64_t cur_n = std::min(chunk_n, n_batch - n0);
      const int64_t total_col_elems = cur_n * groups * k_dim * out_hw;
      const int block = 256;
      const int grid = static_cast<int>(
          std::min<int64_t>(CEIL_DIV(total_col_elems, block), 65535));
      const uint8_t *im_chunk =
          in_bytes + static_cast<size_t>(n0 * c_in * in_hw) * elem_size;

      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            Im2ColBatchedKernel<T><<<grid, block, 0, stream>>>(
                reinterpret_cast<const T *>(im_chunk),
                static_cast<T *>(col_workspace), total_col_elems, c_in, in_h,
                in_w, kh, kw, out_h, out_w, params);
          },
          "CUDA Im2ColBatched");

      if (groups == 1) {
        LaunchGemmSafe(
            device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(out_hw),
                .n = static_cast<int>(c_out),
                .k = static_cast<int>(k_dim),
                .A = col_workspace,
                .lda = static_cast<int>(out_hw),
                .B = w_typed->DataPtr(),
                .ldb = static_cast<int>(k_dim),
                .C = out_bytes +
                     static_cast<size_t>(n0 * c_out * out_hw) * elem_size,
                .ldc = static_cast<int>(out_hw),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(cur_n),
                .stride_a = k_dim * out_hw,
                .stride_b = 0,
                .stride_c = c_out * out_hw,
                .input_dtype = dtype,
                .output_dtype = dtype,
            });
      } else {
        const uint8_t *col_bytes = static_cast<const uint8_t *>(col_workspace);
        for (int64_t sub_n = 0; sub_n < cur_n; ++sub_n) {
          LaunchGemmSafe(
              device, GemmParams{
                          .trans_a = GemmTranspose::kNoTranspose,
                          .trans_b = GemmTranspose::kNoTranspose,
                          .m = static_cast<int>(out_hw),
                          .n = static_cast<int>(c_out_per_group),
                          .k = static_cast<int>(k_dim),
                          .A = col_bytes + static_cast<size_t>(sub_n) *
                                               per_sample_col_bytes,
                          .lda = static_cast<int>(out_hw),
                          .B = w_typed->DataPtr(),
                          .ldb = static_cast<int>(k_dim),
                          .C = out_bytes + static_cast<size_t>((n0 + sub_n) *
                                                               c_out * out_hw) *
                                               elem_size,
                          .ldc = static_cast<int>(out_hw),
                          .alpha = 1.0f,
                          .beta = 0.0f,
                          .batch_count = static_cast<int>(groups),
                          .stride_a = k_dim * out_hw,
                          .stride_b = c_out_per_group * k_dim,
                          .stride_c = c_out_per_group * out_hw,
                          .input_dtype = dtype,
                          .output_dtype = dtype,
                      });
        }
      }
    }

    if (col_workspace != nullptr) {
      guard_impl->FreeAsync(col_workspace, stream_obj);
    }
  }

  if (b_typed != nullptr) {
    const int block = 256;
    const int grid =
        static_cast<int>(std::min<int64_t>(CEIL_DIV(total_out, block), 65535));
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          AddConvBiasNCHWKernel<T><<<grid, block, 0, stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(b_typed->DataPtr()), total_out, c_out,
              out_hw);
        },
        "CUDA AddConvBiasNCHW");
  }

  return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackward(const std::shared_ptr<Tensor> &input,
               const std::shared_ptr<Tensor> &weight,
               const std::shared_ptr<Tensor> &grad_output,
               const std::vector<int64_t> &input_dims,
               const std::vector<int64_t> &weight_dims, Conv2dParams params,
               bool need_input_grad, bool need_weight_grad,
               bool need_bias_grad) {
  CHECK_EQ(input_dims.size(), 4);
  CHECK_EQ(weight_dims.size(), 4);
  CHECK_EQ(grad_output->Dims().size(), 4);

  const DataType dtype = grad_output->Dtype();
  const Device device = grad_output->GetDevice();
  if (EmulateBFloat16Conv(dtype, device)) {
    auto [dx, dw, db] = Conv2dBackward(
        CastConvTensor(input, DataType::kFLOAT32),
        CastConvTensor(weight, DataType::kFLOAT32),
        CastConvTensor(grad_output, DataType::kFLOAT32), input_dims,
        weight_dims, params, need_input_grad, need_weight_grad, need_bias_grad);
    return {CastConvTensor(dx, dtype), CastConvTensor(dw, dtype),
            CastConvTensor(db, dtype)};
  }
  auto *guard_impl = core::GetDeviceGuardImpl(device.type());
  core::Stream *stream_obj = guard_impl->GetStream(device);
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(stream_obj)->cuda_stream();

  const ConvBackend requested_backend = GetConvBackend();
  const ConvBackend backend = ResolveCudaConvBackend(requested_backend);
#ifdef USE_CUDNN
  const PreferredAlgos preferred_algos = ReadPreferredAlgos();
  const bool use_auto_dw3x3 = ShouldUseAutoDepthwise3x3FastPath(
      requested_backend, preferred_algos, input_dims[1], weight_dims[0],
      weight_dims[2], weight_dims[3], params);
  if (backend == ConvBackend::kCudnn && !use_auto_dw3x3) {
    return Conv2dBackwardCudnn(input, weight, grad_output, input_dims,
                               weight_dims, params, need_input_grad,
                               need_weight_grad, need_bias_grad,
                               preferred_algos, stream);
  }
  if (use_auto_dw3x3) {
    g_auto_depthwise_bwd_calls.fetch_add(1, std::memory_order_relaxed);
  }
  const ConvBackend effective_backend =
      use_auto_dw3x3 ? ConvBackend::kCustom : backend;
#else
  const ConvBackend effective_backend = backend;
#endif

  const int64_t n_batch = input_dims[0];
  const int64_t c_in = input_dims[1];
  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];

  const int64_t c_out = weight_dims[0];
  const int64_t c_in_per_group = weight_dims[1];
  const int64_t kh = weight_dims[2];
  const int64_t kw = weight_dims[3];
  const int64_t groups = params.groups;

  const int64_t out_h = grad_output->Dims()[2];
  const int64_t out_w = grad_output->Dims()[3];
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t c_out_per_group = c_out / groups;
  const int64_t k_dim = c_in_per_group * kh * kw;

  std::shared_ptr<Tensor> grad_bias = nullptr;
  if (need_bias_grad) {
    const int grid = static_cast<int>(std::min<int64_t>(c_out, 65535));
    grad_bias =
        std::make_shared<Tensor>(std::vector<int64_t>{c_out}, dtype, device);
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          Conv2dBackwardBiasKernel<256, T><<<grid, 256, 0, stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_bias->DataPtr()), n_batch, c_out, out_hw);
        },
        "CUDA Conv2dBackwardBias");
  }

  std::shared_ptr<Tensor> grad_input =
      need_input_grad ? std::make_shared<Tensor>(input_dims, dtype, device)
                      : nullptr;
  std::shared_ptr<Tensor> grad_weight =
      need_weight_grad ? std::make_shared<Tensor>(weight_dims, dtype, device)
                       : nullptr;

  if (n_batch == 0 || out_hw == 0) {
    if (grad_weight != nullptr) {
      grad_weight->Fill(0.0f);
    }
    return {grad_input, grad_weight, grad_bias};
  }

  if (groups == c_in && effective_backend == ConvBackend::kCustom) {
    const int64_t c_mul = c_out / c_in;
    if (need_input_grad) {
      CHECK_NE(weight, nullptr);
      auto w_typed = (weight->Dtype() == dtype)
                         ? weight
                         : std::make_shared<Tensor>(weight->To(dtype));
      const int64_t total_in = static_cast<int64_t>(grad_input->NumElements());
      const int block = 256;
      const int grid =
          static_cast<int>(std::min<int64_t>(CEIL_DIV(total_in, block), 65535));
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            const T *go_ptr = static_cast<const T *>(grad_output->DataPtr());
            const T *w_ptr = static_cast<const T *>(w_typed->DataPtr());
            T *gi_ptr = static_cast<T *>(grad_input->DataPtr());
            if (kh == 3 && kw == 3 && params.dilation_h == 1 &&
                params.dilation_w == 1 && c_mul == 1) {
              DepthwiseConv2d3x3BackwardInputKernel<T>
                  <<<grid, block, 0, stream>>>(go_ptr, w_ptr, gi_ptr, total_in,
                                               c_in, in_h, in_w, out_h, out_w,
                                               params.stride_h, params.stride_w,
                                               params.pad_h, params.pad_w);
            } else {
              DepthwiseConv2dBackwardInputKernel<T><<<grid, block, 0, stream>>>(
                  go_ptr, w_ptr, gi_ptr, total_in, c_in, c_out, c_mul, in_h,
                  in_w, out_h, out_w, kh, kw, params);
            }
          },
          "CUDA DepthwiseConv2dBackwardInput");
    }

    if (need_weight_grad) {
      CHECK_NE(input, nullptr);
      auto in_typed = (input->Dtype() == dtype)
                          ? input
                          : std::make_shared<Tensor>(input->To(dtype));
      const int64_t total_weights = c_out * kh * kw;
      const int grid =
          static_cast<int>(std::min<int64_t>(total_weights, 65535));
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            DepthwiseConv2dBackwardWeightKernel<256, T>
                <<<grid, 256, 0, stream>>>(
                    static_cast<const T *>(in_typed->DataPtr()),
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<T *>(grad_weight->DataPtr()), n_batch, c_in,
                    c_out, c_mul, in_h, in_w, out_h, out_w, kh, kw, params);
          },
          "CUDA DepthwiseConv2dBackwardWeight");
    }
    return {grad_input, grad_weight, grad_bias};
  }

  const size_t elem_size = kDataTypeToSize.at(dtype);
  const size_t max_ws_bytes = (effective_backend == ConvBackend::kCustom)
                                  ? kMaxCustomConvWorkspaceBytes
                                  : kMaxIm2ColWorkspaceBytes;
  const int64_t max_chunk_int =
      std::max<int64_t>(1, (1LL << 30) / std::max<int64_t>(1, out_hw));
  const bool is_winograd_3x3 =
      (kh == 3 && kw == 3 && params.stride_h == 1 && params.stride_w == 1 &&
       params.pad_h == 1 && params.pad_w == 1 && params.dilation_h == 1 &&
       params.dilation_w == 1 && groups == 1 &&
       effective_backend == ConvBackend::kCustom);
  bool ran_winograd_dx = false;
  if (is_winograd_3x3 && need_input_grad) {
    CHECK_NE(weight, nullptr);
    auto w_typed = CastConvTensor(weight, dtype);
    ran_winograd_dx = TryRunWinograd3x3(
        device, dtype, grad_output->DataPtr(), grad_output->SizeInBytes(),
        w_typed->DataPtr(), w_typed->SizeInBytes(), /*bias_ptr=*/nullptr,
        /*bias_storage_bytes=*/0, grad_input->DataPtr(),
        grad_input->SizeInBytes(), n_batch, c_out, c_in, in_h, in_w,
        /*flip_and_transpose=*/true, guard_impl, stream_obj, stream);
  }
  bool ran_winograd_dw = false;
  if (is_winograd_3x3 && need_weight_grad) {
    CHECK_NE(input, nullptr);
    auto in_typed = CastConvTensor(input, dtype);
    ran_winograd_dw = TryRunWinograd3x3BackwardWeight(
        device, dtype, in_typed->DataPtr(), in_typed->SizeInBytes(),
        grad_output->DataPtr(), grad_output->SizeInBytes(),
        grad_weight->DataPtr(), grad_weight->SizeInBytes(), n_batch, c_in,
        c_out, in_h, in_w, guard_impl, stream_obj, stream);
  }
  const bool need_im2col_dx = (need_input_grad && !ran_winograd_dx);
  const bool need_im2col_dw = (need_weight_grad && !ran_winograd_dw);
  const bool is_1x1_unit =
      (kh == 1 && kw == 1 && params.stride_h == 1 && params.stride_w == 1 &&
       params.pad_h == 0 && params.pad_w == 0 &&
       effective_backend == ConvBackend::kCustom);

  if (is_1x1_unit) {
    const uint8_t *go_bytes =
        static_cast<const uint8_t *>(grad_output->DataPtr());
    if (need_im2col_dx) {
      CHECK_NE(weight, nullptr);
      auto w_typed = (weight->Dtype() == dtype)
                         ? weight
                         : std::make_shared<Tensor>(weight->To(dtype));
      if (groups == 1) {
        LaunchGemmSafe(device, GemmParams{
                                   .trans_a = GemmTranspose::kNoTranspose,
                                   .trans_b = GemmTranspose::kTranspose,
                                   .m = static_cast<int>(out_hw),
                                   .n = static_cast<int>(c_in),
                                   .k = static_cast<int>(c_out),
                                   .A = grad_output->DataPtr(),
                                   .lda = static_cast<int>(out_hw),
                                   .B = w_typed->DataPtr(),
                                   .ldb = static_cast<int>(c_in),
                                   .C = grad_input->DataPtr(),
                                   .ldc = static_cast<int>(out_hw),
                                   .alpha = 1.0f,
                                   .beta = 0.0f,
                                   .batch_count = static_cast<int>(n_batch),
                                   .stride_a = c_out * out_hw,
                                   .stride_b = 0,
                                   .stride_c = c_in * out_hw,
                                   .input_dtype = dtype,
                                   .output_dtype = dtype,
                               });
      } else {
        uint8_t *gi_bytes = static_cast<uint8_t *>(grad_input->DataPtr());
        for (int64_t n = 0; n < n_batch; ++n) {
          LaunchGemmSafe(
              device,
              GemmParams{
                  .trans_a = GemmTranspose::kNoTranspose,
                  .trans_b = GemmTranspose::kTranspose,
                  .m = static_cast<int>(out_hw),
                  .n = static_cast<int>(k_dim),
                  .k = static_cast<int>(c_out_per_group),
                  .A = go_bytes +
                       static_cast<size_t>(n * c_out * out_hw) * elem_size,
                  .lda = static_cast<int>(out_hw),
                  .B = w_typed->DataPtr(),
                  .ldb = static_cast<int>(k_dim),
                  .C = gi_bytes +
                       static_cast<size_t>(n * c_in * out_hw) * elem_size,
                  .ldc = static_cast<int>(out_hw),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = static_cast<int>(groups),
                  .stride_a = c_out_per_group * out_hw,
                  .stride_b = c_out_per_group * k_dim,
                  .stride_c = k_dim * out_hw,
                  .input_dtype = dtype,
                  .output_dtype = dtype,
              });
        }
      }
    }

    if (need_weight_grad) {
      CHECK_NE(input, nullptr);
      auto in_typed = (input->Dtype() == dtype)
                          ? input
                          : std::make_shared<Tensor>(input->To(dtype));
      auto gw_accum = (dtype == DataType::kFLOAT32)
                          ? grad_weight
                          : std::make_shared<Tensor>(
                                weight_dims, DataType::kFLOAT32, device);
      const uint8_t *in_bytes =
          static_cast<const uint8_t *>(in_typed->DataPtr());

      // max_ws_bytes is a soft batch-chunking target (minimum 1 sample).
      size_t per_sample_pack_bytes = 0;
      CHECK(MulSizeChecked(static_cast<size_t>(c_in + c_out),
                           static_cast<size_t>(out_hw),
                           &per_sample_pack_bytes));
      CHECK(MulSizeChecked(per_sample_pack_bytes, elem_size,
                           &per_sample_pack_bytes));
      int64_t chunk_n = 1;
      size_t pack_ws_bytes = 0;
      if (n_batch > 1) {
        const int64_t max_pack = static_cast<int64_t>(
            max_ws_bytes / std::max<size_t>(1, per_sample_pack_bytes));
        chunk_n =
            std::min({n_batch, std::max<int64_t>(1, max_pack), max_chunk_int});
        if (chunk_n > 1) {
          CHECK(MulSizeChecked(static_cast<size_t>(chunk_n),
                               per_sample_pack_bytes, &pack_ws_bytes));
        }
      }

      void *pack_ws = nullptr;
      if (pack_ws_bytes > 0) {
        guard_impl->MallocAsync(&pack_ws, pack_ws_bytes, stream_obj);
      }

      for (int64_t n0 = 0; n0 < n_batch; n0 += chunk_n) {
        const int64_t cur_n = std::min(chunk_n, n_batch - n0);
        const int64_t p_dim = cur_n * out_hw;
        const uint8_t *in_chunk =
            in_bytes + static_cast<size_t>(n0 * c_in * out_hw) * elem_size;
        const uint8_t *go_chunk =
            go_bytes + static_cast<size_t>(n0 * c_out * out_hw) * elem_size;

        const void *a_ptr = in_chunk;
        const void *b_ptr = go_chunk;
        if (cur_n > 1) {
          uint8_t *in_packed = static_cast<uint8_t *>(pack_ws);
          uint8_t *go_packed =
              in_packed + static_cast<size_t>(c_in * p_dim) * elem_size;
          const int64_t in_elems = c_in * p_dim;
          const int64_t go_elems = c_out * p_dim;
          const int block = 256;
          const int grid_in = static_cast<int>(
              std::min<int64_t>(CEIL_DIV(in_elems, block), 65535));
          const int grid_go = static_cast<int>(
              std::min<int64_t>(CEIL_DIV(go_elems, block), 65535));

          core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                       DataType::kBFLOAT16>(
              dtype,
              [=]<typename T>() {
                PackNCHWToCHWBatchKernel<T><<<grid_in, block, 0, stream>>>(
                    reinterpret_cast<const T *>(in_chunk),
                    reinterpret_cast<T *>(in_packed), in_elems, cur_n, c_in,
                    out_hw);
                PackNCHWToCHWBatchKernel<T><<<grid_go, block, 0, stream>>>(
                    reinterpret_cast<const T *>(go_chunk),
                    reinterpret_cast<T *>(go_packed), go_elems, cur_n, c_out,
                    out_hw);
              },
              "CUDA Pack1x1BwdWeight");
          a_ptr = in_packed;
          b_ptr = go_packed;
        }

        LaunchGemmSafe(device, GemmParams{
                                   .trans_a = GemmTranspose::kTranspose,
                                   .trans_b = GemmTranspose::kNoTranspose,
                                   .m = static_cast<int>(k_dim),
                                   .n = static_cast<int>(c_out_per_group),
                                   .k = static_cast<int>(p_dim),
                                   .A = a_ptr,
                                   .lda = static_cast<int>(p_dim),
                                   .B = b_ptr,
                                   .ldb = static_cast<int>(p_dim),
                                   .C = gw_accum->DataPtr(),
                                   .ldc = static_cast<int>(k_dim),
                                   .alpha = 1.0f,
                                   .beta = (n0 == 0) ? 0.0f : 1.0f,
                                   .batch_count = static_cast<int>(groups),
                                   .stride_a = k_dim * p_dim,
                                   .stride_b = c_out_per_group * p_dim,
                                   .stride_c = c_out_per_group * k_dim,
                                   .input_dtype = dtype,
                                   .output_dtype = DataType::kFLOAT32,
                               });
      }

      if (pack_ws != nullptr) {
        guard_impl->FreeAsync(pack_ws, stream_obj);
      }
      if (dtype != DataType::kFLOAT32) {
        grad_weight = std::make_shared<Tensor>(gw_accum->To(dtype));
      }
    }
    return {grad_input, grad_weight, grad_bias};
  }

  if (need_im2col_dx || need_im2col_dw) {
    // max_ws_bytes is a soft batch-chunking target (minimum 1 sample).
    size_t per_sample_col_bytes = 0;
    CHECK(MulSizeChecked(static_cast<size_t>(groups),
                         static_cast<size_t>(k_dim), &per_sample_col_bytes));
    CHECK(MulSizeChecked(per_sample_col_bytes, static_cast<size_t>(out_hw),
                         &per_sample_col_bytes));
    CHECK(
        MulSizeChecked(per_sample_col_bytes, elem_size, &per_sample_col_bytes));
    size_t per_sample_go_bytes = 0;
    CHECK(MulSizeChecked(static_cast<size_t>(c_out),
                         static_cast<size_t>(out_hw), &per_sample_go_bytes));
    CHECK(MulSizeChecked(per_sample_go_bytes, elem_size, &per_sample_go_bytes));

    int64_t chunk_n_dw = 1;
    size_t ws_bytes_dw = 0;
    if (need_im2col_dw) {
      if (n_batch == 1) {
        chunk_n_dw = 1;
        ws_bytes_dw = per_sample_col_bytes;
      } else {
        CHECK_LE(per_sample_col_bytes,
                 std::numeric_limits<size_t>::max() - per_sample_go_bytes);
        const size_t per_sample_dw_bytes =
            per_sample_col_bytes + per_sample_go_bytes;
        const int64_t max_dw = static_cast<int64_t>(
            max_ws_bytes / std::max<size_t>(1, per_sample_dw_bytes));
        chunk_n_dw =
            std::min({n_batch, std::max<int64_t>(1, max_dw), max_chunk_int});
        if (chunk_n_dw == 1) {
          ws_bytes_dw = per_sample_col_bytes;
        } else {
          CHECK(MulSizeChecked(static_cast<size_t>(chunk_n_dw),
                               per_sample_dw_bytes, &ws_bytes_dw));
        }
      }
    }

    int64_t chunk_n_dx = 1;
    size_t ws_bytes_dx = 0;
    if (need_im2col_dx) {
      const int64_t max_dx = static_cast<int64_t>(std::max<size_t>(
          1, max_ws_bytes / std::max<size_t>(1, per_sample_col_bytes)));
      chunk_n_dx = std::min(n_batch, max_dx);
      CHECK(MulSizeChecked(static_cast<size_t>(chunk_n_dx),
                           per_sample_col_bytes, &ws_bytes_dx));
    }

    const size_t total_ws_bytes = std::max(ws_bytes_dw, ws_bytes_dx);
    if (total_ws_bytes > max_ws_bytes) {
      core::DeviceGuard guard(device);
      size_t free_bytes = 0;
      size_t total_bytes = 0;
      if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
          free_bytes > 0) {
        CHECK_LE(total_ws_bytes, free_bytes)
            << "Single-sample Conv2d im2col workspace exceeds free GPU memory";
      } else {
        (void)cudaGetLastError();
      }
    }
    void *col_workspace = nullptr;
    if (total_ws_bytes > 0) {
      guard_impl->MallocAsync(&col_workspace, total_ws_bytes, stream_obj);
    }

    const uint8_t *go_bytes =
        static_cast<const uint8_t *>(grad_output->DataPtr());

    if (need_im2col_dw) {
      CHECK_NE(input, nullptr);
      auto in_typed = (input->Dtype() == dtype)
                          ? input
                          : std::make_shared<Tensor>(input->To(dtype));
      auto gw_accum = (dtype == DataType::kFLOAT32)
                          ? grad_weight
                          : std::make_shared<Tensor>(
                                weight_dims, DataType::kFLOAT32, device);
      const uint8_t *in_bytes =
          static_cast<const uint8_t *>(in_typed->DataPtr());
      uint8_t *col_packed_bytes = static_cast<uint8_t *>(col_workspace);

      for (int64_t n0 = 0; n0 < n_batch; n0 += chunk_n_dw) {
        const int64_t cur_n = std::min(chunk_n_dw, n_batch - n0);
        const int64_t p_dim = cur_n * out_hw;
        const int64_t total_col_elems = groups * k_dim * p_dim;
        const int block = 256;
        const int grid_col = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(total_col_elems, block), 65535));
        const uint8_t *im_chunk =
            in_bytes + static_cast<size_t>(n0 * c_in * in_hw) * elem_size;
        const uint8_t *go_chunk =
            go_bytes + static_cast<size_t>(n0 * c_out * out_hw) * elem_size;

        const void *b_ptr = go_chunk;
        uint8_t *go_packed_bytes =
            col_packed_bytes + static_cast<size_t>(total_col_elems) * elem_size;
        const int64_t go_elems = c_out * p_dim;
        const int grid_go = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(go_elems, block), 65535));
        if (cur_n > 1) {
          b_ptr = go_packed_bytes;
        }

        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            dtype,
            [=]<typename T>() {
              Im2ColPackedKernel<T><<<grid_col, block, 0, stream>>>(
                  reinterpret_cast<const T *>(im_chunk),
                  reinterpret_cast<T *>(col_packed_bytes), total_col_elems,
                  cur_n, c_in, in_h, in_w, kh, kw, out_h, out_w, params);
              if (cur_n > 1) {
                PackNCHWToCHWBatchKernel<T><<<grid_go, block, 0, stream>>>(
                    reinterpret_cast<const T *>(go_chunk),
                    reinterpret_cast<T *>(go_packed_bytes), go_elems, cur_n,
                    c_out, out_hw);
              }
            },
            "CUDA Im2ColPackedBwdWeight");

        LaunchGemmSafe(device, GemmParams{
                                   .trans_a = GemmTranspose::kTranspose,
                                   .trans_b = GemmTranspose::kNoTranspose,
                                   .m = static_cast<int>(k_dim),
                                   .n = static_cast<int>(c_out_per_group),
                                   .k = static_cast<int>(p_dim),
                                   .A = col_packed_bytes,
                                   .lda = static_cast<int>(p_dim),
                                   .B = b_ptr,
                                   .ldb = static_cast<int>(p_dim),
                                   .C = gw_accum->DataPtr(),
                                   .ldc = static_cast<int>(k_dim),
                                   .alpha = 1.0f,
                                   .beta = (n0 == 0) ? 0.0f : 1.0f,
                                   .batch_count = static_cast<int>(groups),
                                   .stride_a = k_dim * p_dim,
                                   .stride_b = c_out_per_group * p_dim,
                                   .stride_c = c_out_per_group * k_dim,
                                   .input_dtype = dtype,
                                   .output_dtype = DataType::kFLOAT32,
                               });
      }
      if (dtype != DataType::kFLOAT32) {
        grad_weight = std::make_shared<Tensor>(gw_accum->To(dtype));
      }
    }

    if (need_im2col_dx) {
      CHECK_NE(weight, nullptr);
      auto w_typed = (weight->Dtype() == dtype)
                         ? weight
                         : std::make_shared<Tensor>(weight->To(dtype));
      uint8_t *gi_bytes = static_cast<uint8_t *>(grad_input->DataPtr());
      uint8_t *dcol_bytes = static_cast<uint8_t *>(col_workspace);

      for (int64_t n0 = 0; n0 < n_batch; n0 += chunk_n_dx) {
        const int64_t cur_n = std::min(chunk_n_dx, n_batch - n0);
        if (groups == 1) {
          LaunchGemmSafe(
              device,
              GemmParams{
                  .trans_a = GemmTranspose::kNoTranspose,
                  .trans_b = GemmTranspose::kTranspose,
                  .m = static_cast<int>(out_hw),
                  .n = static_cast<int>(k_dim),
                  .k = static_cast<int>(c_out),
                  .A = go_bytes +
                       static_cast<size_t>(n0 * c_out * out_hw) * elem_size,
                  .lda = static_cast<int>(out_hw),
                  .B = w_typed->DataPtr(),
                  .ldb = static_cast<int>(k_dim),
                  .C = col_workspace,
                  .ldc = static_cast<int>(out_hw),
                  .alpha = 1.0f,
                  .beta = 0.0f,
                  .batch_count = static_cast<int>(cur_n),
                  .stride_a = c_out * out_hw,
                  .stride_b = 0,
                  .stride_c = k_dim * out_hw,
                  .input_dtype = dtype,
                  .output_dtype = dtype,
              });
        } else {
          for (int64_t sub_n = 0; sub_n < cur_n; ++sub_n) {
            LaunchGemmSafe(
                device, GemmParams{
                            .trans_a = GemmTranspose::kNoTranspose,
                            .trans_b = GemmTranspose::kTranspose,
                            .m = static_cast<int>(out_hw),
                            .n = static_cast<int>(k_dim),
                            .k = static_cast<int>(c_out_per_group),
                            .A = go_bytes + static_cast<size_t>(
                                                (n0 + sub_n) * c_out * out_hw) *
                                                elem_size,
                            .lda = static_cast<int>(out_hw),
                            .B = w_typed->DataPtr(),
                            .ldb = static_cast<int>(k_dim),
                            .C = dcol_bytes + static_cast<size_t>(sub_n) *
                                                  per_sample_col_bytes,
                            .ldc = static_cast<int>(out_hw),
                            .alpha = 1.0f,
                            .beta = 0.0f,
                            .batch_count = static_cast<int>(groups),
                            .stride_a = c_out_per_group * out_hw,
                            .stride_b = c_out_per_group * k_dim,
                            .stride_c = k_dim * out_hw,
                            .input_dtype = dtype,
                            .output_dtype = dtype,
                        });
          }
        }

        const int64_t total_im_elems = cur_n * c_in * in_hw;
        const int block = 256;
        const int grid = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(total_im_elems, block), 65535));
        uint8_t *gi_chunk =
            gi_bytes + static_cast<size_t>(n0 * c_in * in_hw) * elem_size;

        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            dtype,
            [=]<typename T>() {
              Col2ImBatchedKernel<T><<<grid, block, 0, stream>>>(
                  static_cast<const T *>(col_workspace),
                  reinterpret_cast<T *>(gi_chunk), total_im_elems, c_in, in_h,
                  in_w, kh, kw, out_h, out_w, params);
            },
            "CUDA Col2ImBatched");
      }
    }

    if (col_workspace != nullptr) {
      guard_impl->FreeAsync(col_workspace, stream_obj);
    }
  }

  return {grad_input, grad_weight, grad_bias};
}

namespace {

std::shared_ptr<Tensor> Conv2dForwardDispatch(std::shared_ptr<Tensor> input,
                                              std::shared_ptr<Tensor> weight,
                                              std::shared_ptr<Tensor> bias,
                                              Conv2dParams params) {
  return Conv2dForward(input, weight, bias, params);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackwardDispatch(std::shared_ptr<Tensor> input,
                       std::shared_ptr<Tensor> weight,
                       std::shared_ptr<Tensor> grad_output,
                       std::vector<int64_t> input_dims,
                       std::vector<int64_t> weight_dims, Conv2dParams params,
                       bool need_input_grad, bool need_weight_grad,
                       bool need_bias_grad) {
  return Conv2dBackward(input, weight, grad_output, input_dims, weight_dims,
                        params, need_input_grad, need_weight_grad,
                        need_bias_grad);
}

std::tuple<int64_t, int64_t, int64_t, int64_t> Conv2dDebugStats() {
  return {
      g_auto_depthwise_fwd_calls.load(std::memory_order_relaxed),
      g_auto_depthwise_bwd_calls.load(std::memory_order_relaxed),
      g_cudnn_findex_calls.load(std::memory_order_relaxed),
      g_cudnn_plan_cache_hits.load(std::memory_order_relaxed),
  };
}

void Conv2dResetPlanCacheForTest() {
#ifdef USE_CUDNN
  auto &caches = GetGlobalPlanCaches();
  for (int d = 0; d < kMaxGpus; ++d) {
    std::lock_guard<std::mutex> lock(caches[d].mutex);
    caches[d].plans.clear();
  }
#endif
}

}  // namespace

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name##Dispatch)

REGISTER_CUDA_CONV_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV_KERNEL(Conv2dBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Conv2dDebugStats,
                infini_train::kernels::cuda::Conv2dDebugStats)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                Conv2dResetPlanCacheForTest,
                infini_train::kernels::cuda::Conv2dResetPlanCacheForTest)
#ifdef USE_CUDNN
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Conv2dCudnnAvailable,
                infini_train::kernels::cuda::Conv2dCudnnAvailable)
#endif

#undef REGISTER_CUDA_CONV_KERNEL
