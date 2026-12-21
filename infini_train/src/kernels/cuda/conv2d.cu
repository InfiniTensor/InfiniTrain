#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#ifdef USE_CUDNN
#include <cudnn.h>
#endif

#include "glog/logging.h"

#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/layout_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kBlockSize = 256;
constexpr size_t kMaxIm2ColWorkspaceBytes = 48ULL * 1024ULL * 1024ULL;

cudaStream_t GetCurrentCudaStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}

// Per-thread, per-device reusable device scratch buffer (avoids per-step
// cudaMalloc/cudaFree overhead while remaining lock-free under multi-thread
// DDP).
struct DeviceWorkspace {
  void *ptr = nullptr;
  size_t capacity = 0;
  int device_index = -1;

  void *Ensure(int dev_idx, size_t bytes) {
    if (bytes == 0) {
      return nullptr;
    }
    if (ptr != nullptr && capacity >= bytes && device_index == dev_idx) {
      return ptr;
    }
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      capacity = 0;
    }
    CUDA_CHECK(cudaSetDevice(dev_idx));
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
    capacity = bytes;
    device_index = dev_idx;
    return ptr;
  }

  ~DeviceWorkspace() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
  }
};

void *GetScratchWorkspace(const Device &device, size_t bytes) {
  thread_local std::unordered_map<int, DeviceWorkspace> workspaces;
  return workspaces[device.index()].Ensure(device.index(), bytes);
}

void *GetAuxWorkspace(const Device &device, size_t bytes) {
  thread_local std::unordered_map<int, DeviceWorkspace> workspaces;
  return workspaces[device.index()].Ensure(device.index(), bytes);
}

template <typename T>
__global__ void PackNCHWToCNHWKernel(const T *__restrict__ src,
                                     T *__restrict__ dst, int64_t cur_b,
                                     int64_t c_stride, int64_t c_g,
                                     int64_t hw) {
  const int64_t total = cur_b * c_g * hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t s = idx % hw;
  const int64_t tmp = idx / hw;
  const int64_t c = tmp % c_g;
  const int64_t b = tmp / c_g;
  dst[c * (cur_b * hw) + b * hw + s] = src[(b * c_stride + c) * hw + s];
}

template <typename T>
__global__ void BatchedIm2ColPackKDimKernel(
    const T *__restrict__ x, T *__restrict__ col, int64_t cur_b, int64_t c_in,
    int64_t c_in_g, int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
    int64_t h_out, int64_t w_out) {
  const int64_t out_hw = h_out * w_out;
  const int64_t k_dim = c_in_g * k_h * k_w;
  const int64_t total = cur_b * k_dim * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t k_total = cur_b * out_hw;
  const int64_t s_all = idx % k_total;
  const int64_t k_idx = idx / k_total;
  const int64_t b = s_all / out_hw;
  const int64_t hw = s_all % out_hw;
  const int64_t oh = hw / w_out;
  const int64_t ow = hw % w_out;

  const int64_t kw = k_idx % k_w;
  const int64_t t1 = k_idx / k_w;
  const int64_t kh = t1 % k_h;
  const int64_t ci = t1 / k_h;

  const int64_t ih = oh * stride_h - pad_h + kh;
  const int64_t iw = ow * stride_w - pad_w + kw;
  if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
    col[idx] = x[((b * c_in + ci) * h_in + ih) * w_in + iw];
  } else {
    col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

// -----------------------------------------------------------------------------
// Shared helper kernels (bias add, bias backward, im2col, col2im, depthwise,
// naive)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void AddBiasNCHWKernel(T *__restrict__ y, const T *__restrict__ bias,
                                  int64_t total, int64_t c_out,
                                  int64_t out_hw) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ch = (idx / out_hw) % c_out;
  const float val =
      common::cuda::Cast<float>(y[idx]) + common::cuda::Cast<float>(bias[ch]);
  y[idx] = common::cuda::Cast<T>(val);
}

template <int BLOCK_SIZE, typename T>
__global__ void Conv2dBackwardBiasKernel(const T *__restrict__ dy,
                                         T *__restrict__ db, int64_t n,
                                         int64_t c_out, int64_t out_hw) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t ch = blockIdx.x;
  const int64_t m = n * out_hw;
  float sum = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += BLOCK_SIZE) {
    const int64_t ni = idx / out_hw;
    const int64_t s = idx % out_hw;
    sum += common::cuda::Cast<float>(dy[(ni * c_out + ch) * out_hw + s]);
  }
  const float total = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    db[ch] = common::cuda::Cast<T>(total);
  }
}

// Batched im2col for chunk of `batch_chunk` samples, group `g`:
// x_base points to sample `n_start`, channel `g * c_in_g` with sample stride
// `c_in * h_in * w_in`. Output `col` has shape [batch_chunk, c_in_g * k_h * k_w,
// h_out * w_out].
template <typename T>
__global__ void BatchedIm2ColKernel(
    const T *__restrict__ x_base, T *__restrict__ col, int64_t batch_chunk,
    int64_t c_in_total, int64_t c_in_g, int64_t h_in, int64_t w_in,
    int64_t k_h, int64_t k_w, int64_t stride_h, int64_t stride_w, int64_t pad_h,
    int64_t pad_w, int64_t h_out, int64_t w_out) {
  const int64_t out_hw = h_out * w_out;
  const int64_t k_dim = c_in_g * k_h * k_w;
  const int64_t total = batch_chunk * k_dim * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t out_pos = idx % out_hw;
  const int64_t tmp1 = idx / out_hw;
  const int64_t k_idx = tmp1 % k_dim;
  const int64_t b = tmp1 / k_dim;

  const int64_t ow = out_pos % w_out;
  const int64_t oh = out_pos / w_out;
  const int64_t kw = k_idx % k_w;
  const int64_t tmp2 = k_idx / k_w;
  const int64_t kh = tmp2 % k_h;
  const int64_t c = tmp2 / k_h;

  const int64_t ih = oh * stride_h - pad_h + kh;
  const int64_t iw = ow * stride_w - pad_w + kw;
  if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
    const int64_t x_off =
        (b * c_in_total + c) * (h_in * w_in) + ih * w_in + iw;
    col[idx] = x_base[x_off];
  } else {
    col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

// Gather-based batched col2im (zero atomics, works across FP32/BF16/FP16 on all
// sm architectures).
template <typename T>
__global__ void BatchedCol2ImKernel(
    const T *__restrict__ col, T *__restrict__ dx_base, int64_t batch_chunk,
    int64_t c_in_total, int64_t c_in_g, int64_t h_in, int64_t w_in,
    int64_t k_h, int64_t k_w, int64_t stride_h, int64_t stride_w, int64_t pad_h,
    int64_t pad_w, int64_t h_out, int64_t w_out) {
  const int64_t in_hw = h_in * w_in;
  const int64_t total = batch_chunk * c_in_g * in_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t in_pos = idx % in_hw;
  const int64_t tmp = idx / in_hw;
  const int64_t c = tmp % c_in_g;
  const int64_t b = tmp / c_in_g;
  const int64_t iw = in_pos % w_in;
  const int64_t ih = in_pos / w_in;

  const int64_t out_hw = h_out * w_out;
  const int64_t k_dim = c_in_g * k_h * k_w;
  const T *col_b = col + b * (k_dim * out_hw);

  float acc = 0.0f;
  for (int64_t kh = 0; kh < k_h; ++kh) {
    const int64_t h_num = ih + pad_h - kh;
    if (h_num < 0 || (h_num % stride_h) != 0) {
      continue;
    }
    const int64_t oh = h_num / stride_h;
    if (oh < 0 || oh >= h_out) {
      continue;
    }
    for (int64_t kw = 0; kw < k_w; ++kw) {
      const int64_t w_num = iw + pad_w - kw;
      if (w_num < 0 || (w_num % stride_w) != 0) {
        continue;
      }
      const int64_t ow = w_num / stride_w;
      if (ow < 0 || ow >= w_out) {
        continue;
      }
      const int64_t col_row = (c * k_h + kh) * k_w + kw;
      acc += common::cuda::Cast<float>(col_b[col_row * out_hw + oh * w_out + ow]);
    }
  }
  const int64_t dx_off = (b * c_in_total + c) * in_hw + in_pos;
  dx_base[dx_off] = common::cuda::Cast<T>(acc);
}

// -----------------------------------------------------------------------------
// Dedicated Depthwise Conv2d CUDA kernels (groups == c_in == c_out, zero
// atomics)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void DepthwiseConv2dForwardKernel(
    const T *__restrict__ x, const T *__restrict__ w,
    const T *__restrict__ bias, T *__restrict__ y, int64_t n, int64_t c,
    int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t h_out,
    int64_t w_out) {
  const int64_t out_hw = h_out * w_out;
  const int64_t total = n * c * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t ow = idx % w_out;
  const int64_t tmp1 = idx / w_out;
  const int64_t oh = tmp1 % h_out;
  const int64_t plane = tmp1 / h_out;
  const int64_t ch = plane % c;

  const T *x_p = x + plane * (h_in * w_in);
  const T *w_c = w + ch * (k_h * k_w);
  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;

  for (int64_t kh = 0; kh < k_h; ++kh) {
    const int64_t ih = oh * stride_h - pad_h + kh;
    if (ih < 0 || ih >= h_in) {
      continue;
    }
    for (int64_t kw = 0; kw < k_w; ++kw) {
      const int64_t iw = ow * stride_w - pad_w + kw;
      if (iw >= 0 && iw < w_in) {
        acc += common::cuda::Cast<float>(x_p[ih * w_in + iw]) *
               common::cuda::Cast<float>(w_c[kh * k_w + kw]);
      }
    }
  }
  y[idx] = common::cuda::Cast<T>(acc);
}

template <typename T>
__global__ void DepthwiseConv2dBackwardInputKernel(
    const T *__restrict__ dy, const T *__restrict__ w, T *__restrict__ dx,
    int64_t n, int64_t c, int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
    int64_t h_out, int64_t w_out) {
  const int64_t in_hw = h_in * w_in;
  const int64_t total = n * c * in_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t iw = idx % w_in;
  const int64_t tmp1 = idx / w_in;
  const int64_t ih = tmp1 % h_in;
  const int64_t plane = tmp1 / h_in;
  const int64_t ch = plane % c;

  const T *dy_p = dy + plane * (h_out * w_out);
  const T *w_c = w + ch * (k_h * k_w);
  float acc = 0.0f;

  for (int64_t kh = 0; kh < k_h; ++kh) {
    const int64_t h_num = ih + pad_h - kh;
    if (h_num < 0 || (h_num % stride_h) != 0) {
      continue;
    }
    const int64_t oh = h_num / stride_h;
    if (oh < 0 || oh >= h_out) {
      continue;
    }
    for (int64_t kw = 0; kw < k_w; ++kw) {
      const int64_t w_num = iw + pad_w - kw;
      if (w_num < 0 || (w_num % stride_w) != 0) {
        continue;
      }
      const int64_t ow = w_num / stride_w;
      if (ow < 0 || ow >= w_out) {
        continue;
      }
      acc += common::cuda::Cast<float>(dy_p[oh * w_out + ow]) *
             common::cuda::Cast<float>(w_c[kh * k_w + kw]);
    }
  }
  dx[idx] = common::cuda::Cast<T>(acc);
}

template <int BLOCK_SIZE, typename T>
__global__ void DepthwiseConv2dBackwardWeightKernel(
    const T *__restrict__ dy, const T *__restrict__ x, T *__restrict__ dw,
    int64_t n, int64_t c, int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
    int64_t h_out, int64_t w_out) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t w_idx = blockIdx.x;
  const int64_t kw = w_idx % k_w;
  const int64_t tmp = w_idx / k_w;
  const int64_t kh = tmp % k_h;
  const int64_t ch = tmp / k_h;

  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;
  const int64_t m = n * out_hw;

  float acc = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += BLOCK_SIZE) {
    const int64_t ni = idx / out_hw;
    const int64_t rem = idx % out_hw;
    const int64_t oh = rem / w_out;
    const int64_t ow = rem % w_out;
    const int64_t ih = oh * stride_h - pad_h + kh;
    const int64_t iw = ow * stride_w - pad_w + kw;
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
      const float dy_v =
          common::cuda::Cast<float>(dy[(ni * c + ch) * out_hw + rem]);
      const float x_v =
          common::cuda::Cast<float>(x[(ni * c + ch) * in_hw + ih * w_in + iw]);
      acc += dy_v * x_v;
    }
  }
  const float total = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    dw[w_idx] = common::cuda::Cast<T>(total);
  }
}

// -----------------------------------------------------------------------------
// Naive direct CUDA Conv2d kernels (baseline for ablation benchmarking)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void NaiveConv2dForwardKernel(
    const T *__restrict__ x, const T *__restrict__ w,
    const T *__restrict__ bias, T *__restrict__ y, int64_t n, int64_t c_in,
    int64_t h_in, int64_t w_in, int64_t c_out, int64_t c_in_g, int64_t k_h,
    int64_t k_w, int64_t stride_h, int64_t stride_w, int64_t pad_h,
    int64_t pad_w, int64_t groups, int64_t h_out, int64_t w_out) {
  const int64_t out_hw = h_out * w_out;
  const int64_t total = n * c_out * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t ow = idx % w_out;
  const int64_t tmp1 = idx / w_out;
  const int64_t oh = tmp1 % h_out;
  const int64_t tmp2 = tmp1 / h_out;
  const int64_t co = tmp2 % c_out;
  const int64_t ni = tmp2 / c_out;
  const int64_t c_out_g = c_out / groups;
  const int64_t g = co / c_out_g;

  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[co]) : 0.0f;
  const int64_t in_hw = h_in * w_in;
  const T *w_co = w + co * (c_in_g * k_h * k_w);
  for (int64_t ci_l = 0; ci_l < c_in_g; ++ci_l) {
    const T *x_nc = x + (ni * c_in + g * c_in_g + ci_l) * in_hw;
    const T *w_ci = w_co + ci_l * (k_h * k_w);
    for (int64_t kh = 0; kh < k_h; ++kh) {
      const int64_t ih = oh * stride_h - pad_h + kh;
      if (ih < 0 || ih >= h_in) {
        continue;
      }
      for (int64_t kw = 0; kw < k_w; ++kw) {
        const int64_t iw = ow * stride_w - pad_w + kw;
        if (iw >= 0 && iw < w_in) {
          acc += common::cuda::Cast<float>(x_nc[ih * w_in + iw]) *
                 common::cuda::Cast<float>(w_ci[kh * k_w + kw]);
        }
      }
    }
  }
  y[idx] = common::cuda::Cast<T>(acc);
}

template <typename T>
__global__ void NaiveConv2dBackwardInputKernel(
    const T *__restrict__ dy, const T *__restrict__ w, T *__restrict__ dx,
    int64_t n, int64_t c_in, int64_t h_in, int64_t w_in, int64_t c_out,
    int64_t c_in_g, int64_t k_h, int64_t k_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t groups,
    int64_t h_out, int64_t w_out) {
  const int64_t in_hw = h_in * w_in;
  const int64_t total = n * c_in * in_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t iw = idx % w_in;
  const int64_t tmp1 = idx / w_in;
  const int64_t ih = tmp1 % h_in;
  const int64_t tmp2 = tmp1 / h_in;
  const int64_t ci = tmp2 % c_in;
  const int64_t ni = tmp2 / c_in;

  const int64_t g = ci / c_in_g;
  const int64_t ci_l = ci % c_in_g;
  const int64_t c_out_g = c_out / groups;
  const int64_t out_hw = h_out * w_out;

  float acc = 0.0f;
  for (int64_t co_l = 0; co_l < c_out_g; ++co_l) {
    const int64_t co = g * c_out_g + co_l;
    const T *dy_nc = dy + (ni * c_out + co) * out_hw;
    const T *w_ci = w + (co * c_in_g + ci_l) * (k_h * k_w);
    for (int64_t kh = 0; kh < k_h; ++kh) {
      const int64_t h_num = ih + pad_h - kh;
      if (h_num < 0 || (h_num % stride_h) != 0) {
        continue;
      }
      const int64_t oh = h_num / stride_h;
      if (oh < 0 || oh >= h_out) {
        continue;
      }
      for (int64_t kw = 0; kw < k_w; ++kw) {
        const int64_t w_num = iw + pad_w - kw;
        if (w_num < 0 || (w_num % stride_w) != 0) {
          continue;
        }
        const int64_t ow = w_num / stride_w;
        if (ow < 0 || ow >= w_out) {
          continue;
        }
        acc += common::cuda::Cast<float>(dy_nc[oh * w_out + ow]) *
               common::cuda::Cast<float>(w_ci[kh * k_w + kw]);
      }
    }
  }
  dx[idx] = common::cuda::Cast<T>(acc);
}

template <int BLOCK_SIZE, typename T>
__global__ void NaiveConv2dBackwardWeightKernel(
    const T *__restrict__ dy, const T *__restrict__ x, T *__restrict__ dw,
    int64_t n, int64_t c_in, int64_t h_in, int64_t w_in, int64_t c_out,
    int64_t c_in_g, int64_t k_h, int64_t k_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t groups,
    int64_t h_out, int64_t w_out) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t w_idx = blockIdx.x;
  const int64_t kw = w_idx % k_w;
  const int64_t t1 = w_idx / k_w;
  const int64_t kh = t1 % k_h;
  const int64_t t2 = t1 / k_h;
  const int64_t ci_l = t2 % c_in_g;
  const int64_t co = t2 / c_in_g;

  const int64_t c_out_g = c_out / groups;
  const int64_t g = co / c_out_g;
  const int64_t ci = g * c_in_g + ci_l;

  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;
  const int64_t m = n * out_hw;

  float acc = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += BLOCK_SIZE) {
    const int64_t ni = idx / out_hw;
    const int64_t rem = idx % out_hw;
    const int64_t oh = rem / w_out;
    const int64_t ow = rem % w_out;
    const int64_t ih = oh * stride_h - pad_h + kh;
    const int64_t iw = ow * stride_w - pad_w + kw;
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
      const float dy_v =
          common::cuda::Cast<float>(dy[(ni * c_out + co) * out_hw + rem]);
      const float x_v =
          common::cuda::Cast<float>(x[(ni * c_in + ci) * in_hw + ih * w_in + iw]);
      acc += dy_v * x_v;
    }
  }
  const float total = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    dw[w_idx] = common::cuda::Cast<T>(total);
  }
}

#ifdef USE_CUDNN
#define CUDNN_CHECK(call)                                                      \
  do {                                                                         \
    cudnnStatus_t status__ = (call);                                           \
    CHECK_EQ(status__, CUDNN_STATUS_SUCCESS)                                   \
        << "cuDNN error: " << cudnnGetErrorString(status__);                   \
  } while (0)

struct CudnnHandleGuard {
  cudnnHandle_t handle = nullptr;
  int device_index = -1;

  cudnnHandle_t Get(int dev_idx, cudaStream_t stream) {
    if (handle == nullptr || device_index != dev_idx) {
      if (handle != nullptr) {
        cudnnDestroy(handle);
        handle = nullptr;
      }
      CUDA_CHECK(cudaSetDevice(dev_idx));
      CUDNN_CHECK(cudnnCreate(&handle));
      device_index = dev_idx;
    }
    CUDNN_CHECK(cudnnSetStream(handle, stream));
    return handle;
  }

  ~CudnnHandleGuard() {
    if (handle != nullptr) {
      cudnnDestroy(handle);
      handle = nullptr;
    }
  }
};

cudnnHandle_t GetCudnnHandle(const Device &device, cudaStream_t stream) {
  thread_local std::unordered_map<int, CudnnHandleGuard> handles;
  return handles[device.index()].Get(device.index(), stream);
}

cudnnDataType_t ToCudnnDataType(DataType dt) {
  switch (dt) {
    case DataType::kFLOAT32:
      return CUDNN_DATA_FLOAT;
    case DataType::kBFLOAT16:
      return CUDNN_DATA_BFLOAT16;
    case DataType::kFLOAT16:
      return CUDNN_DATA_HALF;
    default:
      LOG(FATAL) << "Unsupported cuDNN DataType: " << static_cast<int>(dt);
      return CUDNN_DATA_FLOAT;
  }
}

struct CudnnConvKey {
  int dev_idx;
  int n, c_in, h_in, w_in;
  int c_out, c_in_g, k_h, k_w;
  int h_out, w_out;
  int stride_h, stride_w, pad_h, pad_w, groups;
  int dtype;

  bool operator==(const CudnnConvKey &o) const = default;
};

struct CudnnConvKeyHash {
  size_t operator()(const CudnnConvKey &k) const noexcept {
    size_t h = std::hash<int>{}(k.dev_idx);
    auto mix = [&](int v) {
      h ^= std::hash<int>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(k.n);
    mix(k.c_in);
    mix(k.h_in);
    mix(k.w_in);
    mix(k.c_out);
    mix(k.c_in_g);
    mix(k.k_h);
    mix(k.k_w);
    mix(k.h_out);
    mix(k.w_out);
    mix(k.stride_h);
    mix(k.stride_w);
    mix(k.pad_h);
    mix(k.pad_w);
    mix(k.groups);
    mix(k.dtype);
    return h;
  }
};

struct CudnnConvPlan {
  cudnnTensorDescriptor_t x_desc = nullptr;
  cudnnTensorDescriptor_t y_desc = nullptr;
  cudnnFilterDescriptor_t w_desc = nullptr;
  cudnnConvolutionDescriptor_t conv_desc = nullptr;

  bool has_fwd = false;
  cudnnConvolutionFwdAlgo_t fwd_algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
  size_t fwd_ws = 0;

  bool has_bwd_data = false;
  cudnnConvolutionBwdDataAlgo_t bwd_data_algo =
      CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
  size_t bwd_data_ws = 0;

  bool has_bwd_filter = false;
  cudnnConvolutionBwdFilterAlgo_t bwd_filter_algo =
      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0;
  size_t bwd_filter_ws = 0;

  CudnnConvPlan() = default;
  CudnnConvPlan(const CudnnConvPlan &) = delete;
  CudnnConvPlan &operator=(const CudnnConvPlan &) = delete;

  ~CudnnConvPlan() {
    if (conv_desc != nullptr) cudnnDestroyConvolutionDescriptor(conv_desc);
    if (w_desc != nullptr) cudnnDestroyFilterDescriptor(w_desc);
    if (y_desc != nullptr) cudnnDestroyTensorDescriptor(y_desc);
    if (x_desc != nullptr) cudnnDestroyTensorDescriptor(x_desc);
  }
};

CudnnConvPlan &GetCudnnConvPlan(const CudnnConvKey &key, DataType dtype) {
  thread_local std::unordered_map<CudnnConvKey, std::unique_ptr<CudnnConvPlan>,
                                  CudnnConvKeyHash>
      cache;
  auto it = cache.find(key);
  if (it != cache.end()) {
    return *it->second;
  }
  auto plan = std::make_unique<CudnnConvPlan>();
  const cudnnDataType_t cdtype = ToCudnnDataType(dtype);
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&plan->x_desc));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&plan->y_desc));
  CUDNN_CHECK(cudnnCreateFilterDescriptor(&plan->w_desc));
  CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&plan->conv_desc));

  CUDNN_CHECK(cudnnSetTensor4dDescriptor(plan->x_desc, CUDNN_TENSOR_NCHW,
                                         cdtype, key.n, key.c_in, key.h_in,
                                         key.w_in));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(plan->y_desc, CUDNN_TENSOR_NCHW,
                                         cdtype, key.n, key.c_out, key.h_out,
                                         key.w_out));
  CUDNN_CHECK(cudnnSetFilter4dDescriptor(plan->w_desc, cdtype,
                                         CUDNN_TENSOR_NCHW, key.c_out,
                                         key.c_in_g, key.k_h, key.k_w));
  CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
      plan->conv_desc, key.pad_h, key.pad_w, key.stride_h, key.stride_w, 1, 1,
      CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CUDNN_CHECK(cudnnSetConvolutionGroupCount(plan->conv_desc, key.groups));
  CUDNN_CHECK(cudnnSetConvolutionMathType(
      plan->conv_desc, dtype == DataType::kFLOAT32
                           ? CUDNN_FMA_MATH
                           : CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));
  auto *raw = plan.get();
  cache.emplace(key, std::move(plan));
  return *raw;
}
#endif

autograd::Conv2dBackend ResolveBackend() {
  const auto req = autograd::GetDefaultConv2dBackend();
  if (req == autograd::Conv2dBackend::kAuto) {
#ifdef USE_CUDNN
    return autograd::Conv2dBackend::kCudnn;
#else
    return autograd::Conv2dBackend::kIm2Col;
#endif
  }
#ifndef USE_CUDNN
  if (req == autograd::Conv2dBackend::kCudnn) {
    LOG(WARNING)
        << "Conv2dBackend::kCudnn requested but built with USE_CUDNN=OFF; "
           "falling back to kIm2Col.";
    return autograd::Conv2dBackend::kIm2Col;
  }
#endif
  return req;
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t pad_h, int64_t pad_w,
                                      int64_t groups) {
  const auto in_shape = nn::ValidateNCHW(input, "CUDA Conv2dForward");
  const auto &w_dims = weight->Dims();
  const int64_t n = in_shape.n;
  const int64_t c_in = in_shape.c;
  const int64_t h_in = in_shape.h;
  const int64_t w_in = in_shape.w;
  const int64_t c_out = w_dims[0];
  const int64_t c_in_g = w_dims[1];
  const int64_t k_h = w_dims[2];
  const int64_t k_w = w_dims[3];
  const int64_t c_out_g = c_out / groups;

  const int64_t h_out =
      nn::ComputeConv2dOutputSize(h_in, k_h, stride_h, pad_h);
  const int64_t w_out =
      nn::ComputeConv2dOutputSize(w_in, k_w, stride_w, pad_w);
  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;

  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  auto w_match = weight->Dtype() == dtype
                     ? weight
                     : std::make_shared<Tensor>(weight->To(dtype));
  std::shared_ptr<Tensor> b_match = nullptr;
  if (bias != nullptr) {
    b_match = bias->Dtype() == dtype ? bias
                                     : std::make_shared<Tensor>(bias->To(dtype));
  }

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{n, c_out, h_out, w_out}, dtype, device);

  const auto backend = ResolveBackend();

  if (backend == autograd::Conv2dBackend::kNaive) {
    const int64_t total = n * c_out * out_hw;
    const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          NaiveConv2dForwardKernel<T><<<blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(w_match->DataPtr()),
              b_match ? static_cast<const T *>(b_match->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), n, c_in, h_in, w_in, c_out,
              c_in_g, k_h, k_w, stride_h, stride_w, pad_h, pad_w, groups, h_out,
              w_out);
        },
        "CUDA NaiveConv2dForward");
    return output;
  }

#ifdef USE_CUDNN
  if (backend == autograd::Conv2dBackend::kCudnn) {
    cudnnHandle_t handle = GetCudnnHandle(device, stream);
    const CudnnConvKey key{
        device.index(),
        static_cast<int>(n),
        static_cast<int>(c_in),
        static_cast<int>(h_in),
        static_cast<int>(w_in),
        static_cast<int>(c_out),
        static_cast<int>(c_in_g),
        static_cast<int>(k_h),
        static_cast<int>(k_w),
        static_cast<int>(h_out),
        static_cast<int>(w_out),
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(groups),
        static_cast<int>(dtype),
    };
    CudnnConvPlan &plan = GetCudnnConvPlan(key, dtype);
    if (!plan.has_fwd) {
      int returned_algo_count = 0;
      cudnnConvolutionFwdAlgoPerf_t perf_results[8];
      CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(
          handle, plan.x_desc, plan.w_desc, plan.conv_desc, plan.y_desc, 8,
          &returned_algo_count, perf_results));
      plan.fwd_algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
      plan.fwd_ws = 0;
      for (int i = 0; i < returned_algo_count; ++i) {
        if (perf_results[i].status == CUDNN_STATUS_SUCCESS &&
            perf_results[i].memory <= kMaxIm2ColWorkspaceBytes) {
          plan.fwd_algo = perf_results[i].algo;
          plan.fwd_ws = perf_results[i].memory;
          break;
        }
      }
      CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
          handle, plan.x_desc, plan.w_desc, plan.conv_desc, plan.y_desc,
          plan.fwd_algo, &plan.fwd_ws));
      plan.has_fwd = true;
    }
    void *ws = GetScratchWorkspace(device, plan.fwd_ws);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionForward(
        handle, &alpha, plan.x_desc, input->DataPtr(), plan.w_desc,
        w_match->DataPtr(), plan.conv_desc, plan.fwd_algo, ws, plan.fwd_ws,
        &beta, plan.y_desc, output->DataPtr()));

    if (b_match != nullptr) {
      const int64_t total = n * c_out * out_hw;
      const int blocks =
          static_cast<int>((total + kBlockSize - 1) / kBlockSize);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            AddBiasNCHWKernel<T><<<blocks, kBlockSize, 0, stream>>>(
                static_cast<T *>(output->DataPtr()),
                static_cast<const T *>(b_match->DataPtr()), total, c_out,
                out_hw);
          },
          "CUDA Conv2dForward AddBias");
    }
    return output;
  }
#endif

  // Custom optimized kIm2Col backend:
  // Path A: Dedicated Depthwise kernel (zero im2col overhead)
  if (groups == c_in && c_out == c_in) {
    const int64_t total = n * c_in * out_hw;
    const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dForwardKernel<T><<<blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(w_match->DataPtr()),
              b_match ? static_cast<const T *>(b_match->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), n, c_in, h_in, w_in, k_h,
              k_w, stride_h, stride_w, pad_h, pad_w, h_out, w_out);
        },
        "CUDA DepthwiseConv2dForward");
    return output;
  }

  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const int64_t k_dim = c_in_g * k_h * k_w;
  const bool is_1x1_direct =
      (k_h == 1 && k_w == 1 && stride_h == 1 && stride_w == 1 && pad_h == 0 &&
       pad_w == 0);

  const auto *x_bytes = static_cast<const uint8_t *>(input->DataPtr());
  const auto *w_bytes = static_cast<const uint8_t *>(w_match->DataPtr());
  auto *y_bytes = static_cast<uint8_t *>(output->DataPtr());

  // Path B: Zero-copy direct 1x1 strided-batched cuBLAS GEMM
  if (is_1x1_direct) {
    for (int64_t g = 0; g < groups; ++g) {
      const void *x_g = x_bytes + (g * c_in_g * in_hw) * elem_bytes;
      const void *w_g = w_bytes + (g * c_out_g * c_in_g) * elem_bytes;
      void *y_g = y_bytes + (g * c_out_g * out_hw) * elem_bytes;
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(out_hw),
              .n = static_cast<int>(c_out_g),
              .k = static_cast<int>(c_in_g),
              .A = x_g,
              .lda = static_cast<int>(out_hw),
              .B = w_g,
              .ldb = static_cast<int>(c_in_g),
              .C = y_g,
              .ldc = static_cast<int>(out_hw),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(n),
              .stride_a = n > 1 ? c_in * in_hw : 0LL,
              .stride_b = 0LL,
              .stride_c = n > 1 ? c_out * out_hw : 0LL,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });
    }
  } else {
    // Path C: Chunked batched im2col + strided-batched cuBLAS GEMM
    const size_t per_sample_col_bytes =
        static_cast<size_t>(k_dim * out_hw) * elem_bytes;
    const int64_t max_chunk = std::max<int64_t>(
        1, static_cast<int64_t>(kMaxIm2ColWorkspaceBytes /
                                std::max<size_t>(1, per_sample_col_bytes)));
    const int64_t chunk_size = std::min<int64_t>(n, max_chunk);
    void *col_ws = GetScratchWorkspace(device, chunk_size * per_sample_col_bytes);

    for (int64_t n0 = 0; n0 < n; n0 += chunk_size) {
      const int64_t cur_b = std::min<int64_t>(chunk_size, n - n0);
      for (int64_t g = 0; g < groups; ++g) {
        const void *x_ng =
            x_bytes + ((n0 * c_in + g * c_in_g) * in_hw) * elem_bytes;
        const void *w_g = w_bytes + (g * c_out_g * k_dim) * elem_bytes;
        void *y_ng =
            y_bytes + ((n0 * c_out + g * c_out_g) * out_hw) * elem_bytes;

        const int64_t total_col = cur_b * k_dim * out_hw;
        const int blocks =
            static_cast<int>((total_col + kBlockSize - 1) / kBlockSize);
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              BatchedIm2ColKernel<T><<<blocks, kBlockSize, 0, stream>>>(
                  static_cast<const T *>(x_ng), static_cast<T *>(col_ws), cur_b,
                  c_in, c_in_g, h_in, w_in, k_h, k_w, stride_h, stride_w, pad_h,
                  pad_w, h_out, w_out);
            },
            "CUDA BatchedIm2Col Forward");

        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(out_hw),
                .n = static_cast<int>(c_out_g),
                .k = static_cast<int>(k_dim),
                .A = col_ws,
                .lda = static_cast<int>(out_hw),
                .B = w_g,
                .ldb = static_cast<int>(k_dim),
                .C = y_ng,
                .ldc = static_cast<int>(out_hw),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(cur_b),
                .stride_a = cur_b > 1 ? k_dim * out_hw : 0LL,
                .stride_b = 0LL,
                .stride_c = cur_b > 1 ? c_out * out_hw : 0LL,
                .input_dtype = dtype,
                .output_dtype = dtype,
            });
      }
    }
  }

  if (b_match != nullptr) {
    const int64_t total = n * c_out * out_hw;
    const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          AddBiasNCHWKernel<T><<<blocks, kBlockSize, 0, stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(b_match->DataPtr()), total, c_out, out_hw);
        },
        "CUDA Conv2dForward AddBias");
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::vector<int64_t> &input_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  const int64_t n = input_dims[0];
  const int64_t c_in = input_dims[1];
  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];
  const auto &w_dims = weight->Dims();
  const int64_t c_out = w_dims[0];
  const int64_t c_in_g = w_dims[1];
  const int64_t k_h = w_dims[2];
  const int64_t k_w = w_dims[3];
  const int64_t c_out_g = c_out / groups;
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];
  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;

  auto device = grad_output->GetDevice();
  auto dtype = grad_output->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  auto w_match = weight->Dtype() == dtype
                     ? weight
                     : std::make_shared<Tensor>(weight->To(dtype));
  auto grad_input = std::make_shared<Tensor>(input_dims, dtype, device);

  const auto backend = ResolveBackend();

  if (backend == autograd::Conv2dBackend::kNaive) {
    const int64_t total = n * c_in * in_hw;
    const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          NaiveConv2dBackwardInputKernel<T><<<blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(w_match->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), n, c_in, h_in, w_in,
              c_out, c_in_g, k_h, k_w, stride_h, stride_w, pad_h, pad_w, groups,
              h_out, w_out);
        },
        "CUDA NaiveConv2dBackwardInput");
    return grad_input;
  }

#ifdef USE_CUDNN
  if (backend == autograd::Conv2dBackend::kCudnn) {
    cudnnHandle_t handle = GetCudnnHandle(device, stream);
    const CudnnConvKey key{
        device.index(),
        static_cast<int>(n),
        static_cast<int>(c_in),
        static_cast<int>(h_in),
        static_cast<int>(w_in),
        static_cast<int>(c_out),
        static_cast<int>(c_in_g),
        static_cast<int>(k_h),
        static_cast<int>(k_w),
        static_cast<int>(h_out),
        static_cast<int>(w_out),
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(groups),
        static_cast<int>(dtype),
    };
    CudnnConvPlan &plan = GetCudnnConvPlan(key, dtype);
    if (!plan.has_bwd_data) {
      int returned_algo_count = 0;
      cudnnConvolutionBwdDataAlgoPerf_t perf_results[8];
      CUDNN_CHECK(cudnnGetConvolutionBackwardDataAlgorithm_v7(
          handle, plan.w_desc, plan.y_desc, plan.conv_desc, plan.x_desc, 8,
          &returned_algo_count, perf_results));
      plan.bwd_data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
      plan.bwd_data_ws = 0;
      for (int i = 0; i < returned_algo_count; ++i) {
        if (perf_results[i].status == CUDNN_STATUS_SUCCESS &&
            perf_results[i].memory <= kMaxIm2ColWorkspaceBytes) {
          plan.bwd_data_algo = perf_results[i].algo;
          plan.bwd_data_ws = perf_results[i].memory;
          break;
        }
      }
      CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
          handle, plan.w_desc, plan.y_desc, plan.conv_desc, plan.x_desc,
          plan.bwd_data_algo, &plan.bwd_data_ws));
      plan.has_bwd_data = true;
    }
    void *ws = GetScratchWorkspace(device, plan.bwd_data_ws);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionBackwardData(
        handle, &alpha, plan.w_desc, w_match->DataPtr(), plan.y_desc,
        grad_output->DataPtr(), plan.conv_desc, plan.bwd_data_algo, ws,
        plan.bwd_data_ws, &beta, plan.x_desc, grad_input->DataPtr()));
    return grad_input;
  }
#endif

  if (groups == c_in && c_out == c_in) {
    const int64_t total = n * c_in * in_hw;
    const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dBackwardInputKernel<T>
              <<<blocks, kBlockSize, 0, stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const T *>(w_match->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), n, c_in, h_in, w_in,
                  k_h, k_w, stride_h, stride_w, pad_h, pad_w, h_out, w_out);
        },
        "CUDA DepthwiseConv2dBackwardInput");
    return grad_input;
  }

  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const int64_t k_dim = c_in_g * k_h * k_w;
  const bool is_1x1_direct =
      (k_h == 1 && k_w == 1 && stride_h == 1 && stride_w == 1 && pad_h == 0 &&
       pad_w == 0);

  const auto *dy_bytes = static_cast<const uint8_t *>(grad_output->DataPtr());
  const auto *w_bytes = static_cast<const uint8_t *>(w_match->DataPtr());
  auto *dx_bytes = static_cast<uint8_t *>(grad_input->DataPtr());

  if (is_1x1_direct) {
    for (int64_t g = 0; g < groups; ++g) {
      const void *dy_g = dy_bytes + (g * c_out_g * out_hw) * elem_bytes;
      const void *w_g = w_bytes + (g * c_out_g * c_in_g) * elem_bytes;
      void *dx_g = dx_bytes + (g * c_in_g * in_hw) * elem_bytes;
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kTranspose,
              .m = static_cast<int>(in_hw),
              .n = static_cast<int>(c_in_g),
              .k = static_cast<int>(c_out_g),
              .A = dy_g,
              .lda = static_cast<int>(out_hw),
              .B = w_g,
              .ldb = static_cast<int>(c_in_g),
              .C = dx_g,
              .ldc = static_cast<int>(in_hw),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(n),
              .stride_a = n > 1 ? c_out * out_hw : 0LL,
              .stride_b = 0LL,
              .stride_c = n > 1 ? c_in * in_hw : 0LL,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });
    }
    return grad_input;
  }

  const size_t per_sample_col_bytes =
      static_cast<size_t>(k_dim * out_hw) * elem_bytes;
  const int64_t max_chunk = std::max<int64_t>(
      1, static_cast<int64_t>(kMaxIm2ColWorkspaceBytes /
                              std::max<size_t>(1, per_sample_col_bytes)));
  const int64_t chunk_size = std::min<int64_t>(n, max_chunk);
  void *col_ws = GetScratchWorkspace(device, chunk_size * per_sample_col_bytes);

  for (int64_t n0 = 0; n0 < n; n0 += chunk_size) {
    const int64_t cur_b = std::min<int64_t>(chunk_size, n - n0);
    for (int64_t g = 0; g < groups; ++g) {
      const void *dy_ng =
          dy_bytes + ((n0 * c_out + g * c_out_g) * out_hw) * elem_bytes;
      const void *w_g = w_bytes + (g * c_out_g * k_dim) * elem_bytes;
      void *dx_ng =
          dx_bytes + ((n0 * c_in + g * c_in_g) * in_hw) * elem_bytes;

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kTranspose,
              .m = static_cast<int>(out_hw),
              .n = static_cast<int>(k_dim),
              .k = static_cast<int>(c_out_g),
              .A = dy_ng,
              .lda = static_cast<int>(out_hw),
              .B = w_g,
              .ldb = static_cast<int>(k_dim),
              .C = col_ws,
              .ldc = static_cast<int>(out_hw),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(cur_b),
              .stride_a = cur_b > 1 ? c_out * out_hw : 0LL,
              .stride_b = 0LL,
              .stride_c = cur_b > 1 ? k_dim * out_hw : 0LL,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });

      const int64_t total_in = cur_b * c_in_g * in_hw;
      const int blocks =
          static_cast<int>((total_in + kBlockSize - 1) / kBlockSize);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            BatchedCol2ImKernel<T><<<blocks, kBlockSize, 0, stream>>>(
                static_cast<const T *>(col_ws), static_cast<T *>(dx_ng), cur_b,
                c_in, c_in_g, h_in, w_in, k_h, k_w, stride_h, stride_w, pad_h,
                pad_w, h_out, w_out);
          },
          "CUDA BatchedCol2Im BackwardInput");
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  const auto in_shape = nn::ValidateNCHW(input, "CUDA Conv2dBackwardWeight");
  const int64_t n = in_shape.n;
  const int64_t c_in = in_shape.c;
  const int64_t h_in = in_shape.h;
  const int64_t w_in = in_shape.w;
  const int64_t c_out = weight_dims[0];
  const int64_t c_in_g = weight_dims[1];
  const int64_t k_h = weight_dims[2];
  const int64_t k_w = weight_dims[3];
  const int64_t c_out_g = c_out / groups;
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];
  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;

  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  auto dy_match = grad_output->Dtype() == dtype
                      ? grad_output
                      : std::make_shared<Tensor>(grad_output->To(dtype));
  auto grad_weight = std::make_shared<Tensor>(weight_dims, dtype, device);

  const auto backend = ResolveBackend();

  if (backend == autograd::Conv2dBackend::kNaive) {
    const int64_t total_w = c_out * c_in_g * k_h * k_w;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          NaiveConv2dBackwardWeightKernel<kBlockSize, T>
              <<<static_cast<int>(total_w), kBlockSize, 0, stream>>>(
                  static_cast<const T *>(dy_match->DataPtr()),
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in, w_in,
                  c_out, c_in_g, k_h, k_w, stride_h, stride_w, pad_h, pad_w,
                  groups, h_out, w_out);
        },
        "CUDA NaiveConv2dBackwardWeight");
    return grad_weight;
  }

#ifdef USE_CUDNN
  if (backend == autograd::Conv2dBackend::kCudnn) {
    cudnnHandle_t handle = GetCudnnHandle(device, stream);
    const CudnnConvKey key{
        device.index(),
        static_cast<int>(n),
        static_cast<int>(c_in),
        static_cast<int>(h_in),
        static_cast<int>(w_in),
        static_cast<int>(c_out),
        static_cast<int>(c_in_g),
        static_cast<int>(k_h),
        static_cast<int>(k_w),
        static_cast<int>(h_out),
        static_cast<int>(w_out),
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(groups),
        static_cast<int>(dtype),
    };
    CudnnConvPlan &plan = GetCudnnConvPlan(key, dtype);
    if (!plan.has_bwd_filter) {
      int returned_algo_count = 0;
      cudnnConvolutionBwdFilterAlgoPerf_t perf_results[8];
      CUDNN_CHECK(cudnnGetConvolutionBackwardFilterAlgorithm_v7(
          handle, plan.x_desc, plan.y_desc, plan.conv_desc, plan.w_desc, 8,
          &returned_algo_count, perf_results));
      plan.bwd_filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0;
      plan.bwd_filter_ws = 0;
      for (int i = 0; i < returned_algo_count; ++i) {
        if (perf_results[i].status == CUDNN_STATUS_SUCCESS &&
            perf_results[i].memory <= kMaxIm2ColWorkspaceBytes) {
          plan.bwd_filter_algo = perf_results[i].algo;
          plan.bwd_filter_ws = perf_results[i].memory;
          break;
        }
      }
      CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
          handle, plan.x_desc, plan.y_desc, plan.conv_desc, plan.w_desc,
          plan.bwd_filter_algo, &plan.bwd_filter_ws));
      plan.has_bwd_filter = true;
    }
    void *ws = GetScratchWorkspace(device, plan.bwd_filter_ws);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionBackwardFilter(
        handle, &alpha, plan.x_desc, input->DataPtr(), plan.y_desc,
        dy_match->DataPtr(), plan.conv_desc, plan.bwd_filter_algo, ws,
        plan.bwd_filter_ws, &beta, plan.w_desc, grad_weight->DataPtr()));
    return grad_weight;
  }
#endif

  if (groups == c_in && c_out == c_in) {
    const int64_t total_w = c_in * k_h * k_w;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dBackwardWeightKernel<kBlockSize, T>
              <<<static_cast<int>(total_w), kBlockSize, 0, stream>>>(
                  static_cast<const T *>(dy_match->DataPtr()),
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in, w_in,
                  k_h, k_w, stride_h, stride_w, pad_h, pad_w, h_out, w_out);
        },
        "CUDA DepthwiseConv2dBackwardWeight");
    return grad_weight;
  }

  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const int64_t k_dim = c_in_g * k_h * k_w;
  const bool is_1x1_direct =
      (k_h == 1 && k_w == 1 && stride_h == 1 && stride_w == 1 && pad_h == 0 &&
       pad_w == 0);

  const auto *x_bytes = static_cast<const uint8_t *>(input->DataPtr());
  const auto *dy_bytes = static_cast<const uint8_t *>(dy_match->DataPtr());
  auto *dw_bytes = static_cast<uint8_t *>(grad_weight->DataPtr());

  if (is_1x1_direct) {
    const size_t x_pack_bytes =
        static_cast<size_t>(n * c_in_g * in_hw) * elem_bytes;
    const size_t dy_pack_bytes =
        static_cast<size_t>(n * c_out_g * out_hw) * elem_bytes;
    void *x_pack = GetScratchWorkspace(device, x_pack_bytes);
    void *dy_pack = GetAuxWorkspace(device, dy_pack_bytes);
    const int x_blocks =
        static_cast<int>((n * c_in_g * in_hw + kBlockSize - 1) / kBlockSize);
    const int dy_blocks =
        static_cast<int>((n * c_out_g * out_hw + kBlockSize - 1) / kBlockSize);
    for (int64_t g = 0; g < groups; ++g) {
      const void *x_g = x_bytes + (g * c_in_g * in_hw) * elem_bytes;
      const void *dy_g = dy_bytes + (g * c_out_g * out_hw) * elem_bytes;
      void *dw_g = dw_bytes + (g * c_out_g * c_in_g) * elem_bytes;
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            PackNCHWToCNHWKernel<T><<<x_blocks, kBlockSize, 0, stream>>>(
                static_cast<const T *>(x_g), static_cast<T *>(x_pack), n, c_in,
                c_in_g, in_hw);
            PackNCHWToCNHWKernel<T><<<dy_blocks, kBlockSize, 0, stream>>>(
                static_cast<const T *>(dy_g), static_cast<T *>(dy_pack), n,
                c_out, c_out_g, out_hw);
          },
          "CUDA Conv2dBackwardWeight 1x1 Pack");
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(c_in_g),
              .n = static_cast<int>(c_out_g),
              .k = static_cast<int>(n * out_hw),
              .A = x_pack,
              .lda = static_cast<int>(n * out_hw),
              .B = dy_pack,
              .ldb = static_cast<int>(n * out_hw),
              .C = dw_g,
              .ldc = static_cast<int>(c_in_g),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = 1,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });
    }
    return grad_weight;
  }

  const size_t per_sample_col_bytes =
      static_cast<size_t>(k_dim * out_hw) * elem_bytes;
  const int64_t max_chunk = std::max<int64_t>(
      1, static_cast<int64_t>(kMaxIm2ColWorkspaceBytes /
                              std::max<size_t>(1, per_sample_col_bytes)));
  const int64_t chunk_size = std::min<int64_t>(n, max_chunk);
  void *col_ws = GetScratchWorkspace(device, chunk_size * per_sample_col_bytes);
  void *dy_ws = GetAuxWorkspace(
      device, static_cast<size_t>(chunk_size * c_out_g * out_hw) * elem_bytes);

  for (int64_t n0 = 0; n0 < n; n0 += chunk_size) {
    const int64_t cur_b = std::min<int64_t>(chunk_size, n - n0);
    const float beta = (n0 == 0) ? 0.0f : 1.0f;
    const int64_t k_total = cur_b * out_hw;
    for (int64_t g = 0; g < groups; ++g) {
      const void *x_ng =
          x_bytes + ((n0 * c_in + g * c_in_g) * in_hw) * elem_bytes;
      const void *dy_ng =
          dy_bytes + ((n0 * c_out + g * c_out_g) * out_hw) * elem_bytes;
      void *dw_g = dw_bytes + (g * c_out_g * k_dim) * elem_bytes;

      const int64_t total_col = cur_b * k_dim * out_hw;
      const int col_blocks =
          static_cast<int>((total_col + kBlockSize - 1) / kBlockSize);
      const int dy_blocks = static_cast<int>(
          (cur_b * c_out_g * out_hw + kBlockSize - 1) / kBlockSize);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            BatchedIm2ColPackKDimKernel<T>
                <<<col_blocks, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(x_ng), static_cast<T *>(col_ws),
                    cur_b, c_in, c_in_g, h_in, w_in, k_h, k_w, stride_h,
                    stride_w, pad_h, pad_w, h_out, w_out);
            PackNCHWToCNHWKernel<T><<<dy_blocks, kBlockSize, 0, stream>>>(
                static_cast<const T *>(dy_ng), static_cast<T *>(dy_ws), cur_b,
                c_out, c_out_g, out_hw);
          },
          "CUDA BatchedIm2ColPack BackwardWeight");

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(k_dim),
              .n = static_cast<int>(c_out_g),
              .k = static_cast<int>(k_total),
              .A = col_ws,
              .lda = static_cast<int>(k_total),
              .B = dy_ws,
              .ldb = static_cast<int>(k_total),
              .C = dw_g,
              .ldc = static_cast<int>(k_dim),
              .alpha = 1.0f,
              .beta = beta,
              .batch_count = 1,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });
    }
  }
  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  const auto shape = nn::ValidateNCHW(grad_output, "CUDA Conv2dBackwardBias");
  auto device = grad_output->GetDevice();
  auto dtype = grad_output->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{shape.c}, dtype, device);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        Conv2dBackwardBiasKernel<kBlockSize, T>
            <<<static_cast<int>(shape.c), kBlockSize, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_bias->DataPtr()), shape.n, shape.c,
                shape.h * shape.w);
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
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CUDA_CONV2D_KERNEL
