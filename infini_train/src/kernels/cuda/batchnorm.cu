#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using TensorPtr = std::shared_ptr<Tensor>;
using Triple = std::tuple<TensorPtr, TensorPtr, TensorPtr>;

constexpr int kReduceBlockSize = 256;
constexpr int64_t kMaxBlocksPerChannel = 32;
constexpr int64_t kMaxGridY = 65535;

cudaStream_t GetCudaStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

void CheckChannelVector(const TensorPtr &tensor, Device device, DataType dtype,
                        int64_t channels, const char *name) {
  if (!tensor) {
    return;
  }
  DCHECK(tensor->GetDevice() == device) << name << ": device mismatch";
  DCHECK(tensor->IsContiguous()) << name << ": expected contiguous tensor";
  CHECK(tensor->Dtype() == dtype) << name << ": dtype mismatch";
  CHECK_EQ(tensor->Dims().size(), 1) << name << ": expected a 1-D tensor";
  CHECK_EQ(tensor->Dims()[0], channels) << name << ": channel count mismatch";
}

bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

int ComputeTxBits(int64_t width_items) {
  int bits = 0;
  while (bits < 8 && (1LL << (bits + 1)) <= width_items) {
    ++bits;
  }
  return bits;
}

int64_t ChooseBlocksPerChannel(int64_t channels, int64_t batch, int64_t hw) {
  const int64_t count = batch * hw;
  if (batch <= 1 || count < 4096 || channels > kMaxGridY) {
    return 1;
  }
  const int64_t work_blocks = count / 2048;
  const int64_t sm_target =
      std::max<int64_t>(1, (1024 + channels - 1) / channels);
  return std::min<int64_t>(
      {kMaxBlocksPerChannel, batch, work_blocks, sm_target});
}

template <typename T>
__device__ __forceinline__ void WriteForwardStats(
    int64_t c, double anchor, double total_sum, double total_sq, int64_t count,
    float momentum, float eps, T *__restrict__ running_mean,
    T *__restrict__ running_var, T *__restrict__ save_mean,
    T *__restrict__ save_invstd) {
  const double mean_d = total_sum / static_cast<double>(count);
  const double mean = anchor + mean_d;
  const double m2 = fmax(0.0, total_sq - total_sum * mean_d);
  const double var = m2 / static_cast<double>(count);
  const double invstd = 1.0 / sqrt(var + static_cast<double>(eps));
  save_mean[c] = common::cuda::Cast<T>(mean);
  save_invstd[c] = common::cuda::Cast<T>(invstd);
  if (running_mean != nullptr) {
    const double unbiased = m2 / static_cast<double>(count - 1);
    const double m_coef = static_cast<double>(momentum);
    const double prev_mean = common::cuda::Cast<double>(running_mean[c]);
    const double prev_var = common::cuda::Cast<double>(running_var[c]);
    running_mean[c] =
        common::cuda::Cast<T>((1.0 - m_coef) * prev_mean + m_coef * mean);
    running_var[c] =
        common::cuda::Cast<T>((1.0 - m_coef) * prev_var + m_coef * unbiased);
  }
}

template <int kBlockSize, bool kPartial>
__global__ void BatchNorm2dForwardStatsFloat4Kernel(
    const float4 *__restrict__ x_vec, const float *__restrict__ x_scalar,
    double *__restrict__ partials, float *__restrict__ running_mean,
    float *__restrict__ running_var, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, int64_t batch, int64_t channels,
    int64_t hw, int64_t hw_vec, int64_t blocks_per_channel, int tx_bits,
    float momentum, float eps) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t bx = kPartial ? static_cast<int64_t>(blockIdx.x) : 0;
  const int64_t c = kPartial ? static_cast<int64_t>(blockIdx.y)
                             : static_cast<int64_t>(blockIdx.x);
  const int64_t n_chunk =
      kPartial ? (batch + blocks_per_channel - 1) / blocks_per_channel : batch;
  const int64_t n_start = bx * n_chunk;
  const int64_t n_end = n_start + n_chunk < batch ? n_start + n_chunk : batch;

  const int step_x = 1 << tx_bits;
  const int tx_mask = step_x - 1;
  const int step_y = kBlockSize >> tx_bits;
  const int tx = static_cast<int>(threadIdx.x) & tx_mask;
  const int ty = static_cast<int>(threadIdx.x) >> tx_bits;

  const float anchor = x_scalar[c * hw];
  const int64_t n_stride_vec = channels * hw_vec;
  const int64_t c_offset_vec = c * hw_vec;

  double sum_d = 0.0;
  double sq_d = 0.0;
  for (int64_t n = n_start + ty; n < n_end; n += step_y) {
    const float4 *row = x_vec + n * n_stride_vec + c_offset_vec;
    float row_sum = 0.0f;
    float row_sq = 0.0f;
    for (int64_t pv = tx; pv < hw_vec; pv += step_x) {
      const float4 v = row[pv];
      const float d0 = v.x - anchor;
      const float d1 = v.y - anchor;
      const float d2 = v.z - anchor;
      const float d3 = v.w - anchor;
      row_sum += (d0 + d1) + (d2 + d3);
      row_sq = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, row_sq))));
    }
    sum_d += static_cast<double>(row_sum);
    sq_d += static_cast<double>(row_sq);
  }

  const double total_sum = BlockReduce(temp_storage).Sum(sum_d);
  __syncthreads();
  const double total_sq = BlockReduce(temp_storage).Sum(sq_d);

  if (threadIdx.x == 0) {
    if constexpr (kPartial) {
      const int64_t slot = (c * blocks_per_channel + bx) * 2;
      partials[slot + 0] = total_sum;
      partials[slot + 1] = total_sq;
    } else {
      WriteForwardStats<float>(
          c, static_cast<double>(anchor), total_sum, total_sq, batch * hw,
          momentum, eps, running_mean, running_var, save_mean, save_invstd);
    }
  }
}

template <int kBlockSize, bool kPartial, typename T>
__global__ void BatchNorm2dForwardStatsScalarKernel(
    const T *__restrict__ x, double *__restrict__ partials,
    T *__restrict__ running_mean, T *__restrict__ running_var,
    T *__restrict__ save_mean, T *__restrict__ save_invstd, int64_t batch,
    int64_t channels, int64_t hw, int64_t blocks_per_channel, int tx_bits,
    float momentum, float eps) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t bx = kPartial ? static_cast<int64_t>(blockIdx.x) : 0;
  const int64_t c = kPartial ? static_cast<int64_t>(blockIdx.y)
                             : static_cast<int64_t>(blockIdx.x);
  const int64_t n_chunk =
      kPartial ? (batch + blocks_per_channel - 1) / blocks_per_channel : batch;
  const int64_t n_start = bx * n_chunk;
  const int64_t n_end = n_start + n_chunk < batch ? n_start + n_chunk : batch;

  const int step_x = 1 << tx_bits;
  const int tx_mask = step_x - 1;
  const int step_y = kBlockSize >> tx_bits;
  const int tx = static_cast<int>(threadIdx.x) & tx_mask;
  const int ty = static_cast<int>(threadIdx.x) >> tx_bits;

  const float anchor = common::cuda::Cast<float>(x[c * hw]);
  const int64_t n_stride = channels * hw;
  const int64_t c_offset = c * hw;

  double sum_d = 0.0;
  double sq_d = 0.0;
  for (int64_t n = n_start + ty; n < n_end; n += step_y) {
    const T *row = x + n * n_stride + c_offset;
    float row_sum = 0.0f;
    float row_sq = 0.0f;
    for (int64_t p = tx; p < hw; p += step_x) {
      const float d = common::cuda::Cast<float>(row[p]) - anchor;
      row_sum += d;
      row_sq = fmaf(d, d, row_sq);
    }
    sum_d += static_cast<double>(row_sum);
    sq_d += static_cast<double>(row_sq);
  }

  const double total_sum = BlockReduce(temp_storage).Sum(sum_d);
  __syncthreads();
  const double total_sq = BlockReduce(temp_storage).Sum(sq_d);

  if (threadIdx.x == 0) {
    if constexpr (kPartial) {
      const int64_t slot = (c * blocks_per_channel + bx) * 2;
      partials[slot + 0] = total_sum;
      partials[slot + 1] = total_sq;
    } else {
      WriteForwardStats<T>(c, static_cast<double>(anchor), total_sum, total_sq,
                           batch * hw, momentum, eps, running_mean, running_var,
                           save_mean, save_invstd);
    }
  }
}

template <typename T>
__global__ void BatchNorm2dForwardStatsFinalizeKernel(
    const T *__restrict__ x, const double *__restrict__ partials,
    T *__restrict__ running_mean, T *__restrict__ running_var,
    T *__restrict__ save_mean, T *__restrict__ save_invstd, int64_t channels,
    int64_t hw, int64_t count, int64_t blocks_per_channel, float momentum,
    float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  double total_sum = 0.0;
  double total_sq = 0.0;
  for (int64_t bx = 0; bx < blocks_per_channel; ++bx) {
    const int64_t slot = (c * blocks_per_channel + bx) * 2;
    total_sum += partials[slot + 0];
    total_sq += partials[slot + 1];
  }
  const double anchor =
      static_cast<double>(common::cuda::Cast<float>(x[c * hw]));
  WriteForwardStats<T>(c, anchor, total_sum, total_sq, count, momentum, eps,
                       running_mean, running_var, save_mean, save_invstd);
}

template <typename T>
__global__ void BatchNorm2dEvalStatsKernel(const T *__restrict__ running_mean,
                                           const T *__restrict__ running_var,
                                           T *__restrict__ save_mean,
                                           T *__restrict__ save_invstd,
                                           int64_t channels, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const double var = common::cuda::Cast<double>(running_var[c]);
  save_mean[c] = running_mean[c];
  save_invstd[c] =
      common::cuda::Cast<T>(1.0 / sqrt(var + static_cast<double>(eps)));
}

__global__ void BatchNorm2dForwardApplyFloat4Kernel(
    const float4 *__restrict__ x_vec, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, float4 *__restrict__ y_vec,
    int64_t batch, int64_t channels, int64_t hw_vec, int tx_bits) {
  const int step_x = 1 << tx_bits;
  const int tx_mask = step_x - 1;
  const int step_y = kReduceBlockSize >> tx_bits;
  const int tx = static_cast<int>(threadIdx.x) & tx_mask;
  const int ty = static_cast<int>(threadIdx.x) >> tx_bits;

  const int64_t n = static_cast<int64_t>(blockIdx.x) * step_y + ty;
  if (n >= batch) {
    return;
  }
  const int64_t c = blockIdx.y;
  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float w = weight != nullptr ? weight[c] : 1.0f;
  const float b = bias != nullptr ? bias[c] : 0.0f;
  const float scale = invstd * w;
  const float shift = fmaf(-mean, scale, b);

  const int64_t base = (n * channels + c) * hw_vec;
  for (int64_t pv = tx; pv < hw_vec; pv += step_x) {
    float4 v = x_vec[base + pv];
    v.x = fmaf(v.x, scale, shift);
    v.y = fmaf(v.y, scale, shift);
    v.z = fmaf(v.z, scale, shift);
    v.w = fmaf(v.w, scale, shift);
    y_vec[base + pv] = v;
  }
}

template <typename T>
__global__ void BatchNorm2dForwardApply2DKernel(
    const T *__restrict__ x, const T *__restrict__ weight,
    const T *__restrict__ bias, const T *__restrict__ save_mean,
    const T *__restrict__ save_invstd, T *__restrict__ y, int64_t batch,
    int64_t channels, int64_t hw, int tx_bits) {
  const int step_x = 1 << tx_bits;
  const int tx_mask = step_x - 1;
  const int step_y = kReduceBlockSize >> tx_bits;
  const int tx = static_cast<int>(threadIdx.x) & tx_mask;
  const int ty = static_cast<int>(threadIdx.x) >> tx_bits;

  const int64_t n = static_cast<int64_t>(blockIdx.x) * step_y + ty;
  if (n >= batch) {
    return;
  }
  const int64_t c = blockIdx.y;
  const float mean = common::cuda::Cast<float>(save_mean[c]);
  const float invstd = common::cuda::Cast<float>(save_invstd[c]);
  const float w =
      weight != nullptr ? common::cuda::Cast<float>(weight[c]) : 1.0f;
  const float b = bias != nullptr ? common::cuda::Cast<float>(bias[c]) : 0.0f;
  const float scale = invstd * w;
  const float shift = fmaf(-mean, scale, b);

  const int64_t base = (n * channels + c) * hw;
  for (int64_t p = tx; p < hw; p += step_x) {
    const float val =
        fmaf(common::cuda::Cast<float>(x[base + p]), scale, shift);
    y[base + p] = common::cuda::Cast<T>(val);
  }
}

template <typename T>
__global__ void BatchNorm2dForwardApplyFallbackKernel(
    const T *__restrict__ x, const T *__restrict__ weight,
    const T *__restrict__ bias, const T *__restrict__ save_mean,
    const T *__restrict__ save_invstd, T *__restrict__ y, int64_t channels,
    int64_t hw, int64_t total) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t c = (idx / hw) % channels;
  const float mean = common::cuda::Cast<float>(save_mean[c]);
  const float invstd = common::cuda::Cast<float>(save_invstd[c]);
  const float norm = (common::cuda::Cast<float>(x[idx]) - mean) * invstd;
  const float val = weight != nullptr
                        ? norm * common::cuda::Cast<float>(weight[c]) +
                              common::cuda::Cast<float>(bias[c])
                        : norm;
  y[idx] = common::cuda::Cast<T>(val);
}

template <int kBlockSize, bool kPartial>
__global__ void BatchNorm2dBackwardReduceFloat4Kernel(
    const float4 *__restrict__ dy_vec, const float4 *__restrict__ x_vec,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    double *__restrict__ partials, double *__restrict__ sum_dy_out,
    double *__restrict__ sum_dy_xhat_out, float *__restrict__ dw,
    float *__restrict__ db, int64_t batch, int64_t channels, int64_t hw_vec,
    int64_t blocks_per_channel, int tx_bits) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t bx = kPartial ? static_cast<int64_t>(blockIdx.x) : 0;
  const int64_t c = kPartial ? static_cast<int64_t>(blockIdx.y)
                             : static_cast<int64_t>(blockIdx.x);
  const int64_t n_chunk =
      kPartial ? (batch + blocks_per_channel - 1) / blocks_per_channel : batch;
  const int64_t n_start = bx * n_chunk;
  const int64_t n_end = n_start + n_chunk < batch ? n_start + n_chunk : batch;

  const int step_x = 1 << tx_bits;
  const int tx_mask = step_x - 1;
  const int step_y = kBlockSize >> tx_bits;
  const int tx = static_cast<int>(threadIdx.x) & tx_mask;
  const int ty = static_cast<int>(threadIdx.x) >> tx_bits;

  const float mean_f = save_mean[c];
  const double invstd_d = static_cast<double>(save_invstd[c]);
  const int64_t n_stride_vec = channels * hw_vec;
  const int64_t c_offset_vec = c * hw_vec;

  double sum_dy_d = 0.0;
  double sum_dy_xc_d = 0.0;
  for (int64_t n = n_start + ty; n < n_end; n += step_y) {
    const int64_t base = n * n_stride_vec + c_offset_vec;
    const float4 *dy_row = dy_vec + base;
    const float4 *x_row = x_vec + base;
    float row_dy = 0.0f;
    float row_dy_xc = 0.0f;
    for (int64_t pv = tx; pv < hw_vec; pv += step_x) {
      const float4 g = dy_row[pv];
      const float4 v = x_row[pv];
      row_dy += (g.x + g.y) + (g.z + g.w);
      row_dy_xc = fmaf(
          g.x, v.x - mean_f,
          fmaf(g.y, v.y - mean_f,
               fmaf(g.z, v.z - mean_f, fmaf(g.w, v.w - mean_f, row_dy_xc))));
    }
    sum_dy_d += static_cast<double>(row_dy);
    sum_dy_xc_d += static_cast<double>(row_dy_xc);
  }

  const double sum_dy_xhat_d = sum_dy_xc_d * invstd_d;
  const double total_dy = BlockReduce(temp_storage).Sum(sum_dy_d);
  __syncthreads();
  const double total_dy_xhat = BlockReduce(temp_storage).Sum(sum_dy_xhat_d);

  if (threadIdx.x == 0) {
    if constexpr (kPartial) {
      const int64_t slot = (c * blocks_per_channel + bx) * 2;
      partials[slot + 0] = total_dy;
      partials[slot + 1] = total_dy_xhat;
    } else {
      if (sum_dy_out != nullptr) {
        sum_dy_out[c] = total_dy;
        sum_dy_xhat_out[c] = total_dy_xhat;
      }
      if (dw != nullptr) {
        dw[c] = static_cast<float>(total_dy_xhat);
        db[c] = static_cast<float>(total_dy);
      }
    }
  }
}

template <int kBlockSize, bool kPartial, typename T>
__global__ void BatchNorm2dBackwardReduceScalarKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const T *__restrict__ save_mean, const T *__restrict__ save_invstd,
    double *__restrict__ partials, double *__restrict__ sum_dy_out,
    double *__restrict__ sum_dy_xhat_out, T *__restrict__ dw,
    T *__restrict__ db, int64_t batch, int64_t channels, int64_t hw,
    int64_t blocks_per_channel, int tx_bits) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t bx = kPartial ? static_cast<int64_t>(blockIdx.x) : 0;
  const int64_t c = kPartial ? static_cast<int64_t>(blockIdx.y)
                             : static_cast<int64_t>(blockIdx.x);
  const int64_t n_chunk =
      kPartial ? (batch + blocks_per_channel - 1) / blocks_per_channel : batch;
  const int64_t n_start = bx * n_chunk;
  const int64_t n_end = n_start + n_chunk < batch ? n_start + n_chunk : batch;

  const int step_x = 1 << tx_bits;
  const int tx_mask = step_x - 1;
  const int step_y = kBlockSize >> tx_bits;
  const int tx = static_cast<int>(threadIdx.x) & tx_mask;
  const int ty = static_cast<int>(threadIdx.x) >> tx_bits;

  const float mean_f = common::cuda::Cast<float>(save_mean[c]);
  const double invstd_d = common::cuda::Cast<double>(save_invstd[c]);
  const int64_t n_stride = channels * hw;
  const int64_t c_offset = c * hw;

  double sum_dy_d = 0.0;
  double sum_dy_xc_d = 0.0;
  for (int64_t n = n_start + ty; n < n_end; n += step_y) {
    const int64_t base = n * n_stride + c_offset;
    const T *dy_row = dy + base;
    const T *x_row = x + base;
    float row_dy = 0.0f;
    float row_dy_xc = 0.0f;
    for (int64_t p = tx; p < hw; p += step_x) {
      const float g = common::cuda::Cast<float>(dy_row[p]);
      const float v = common::cuda::Cast<float>(x_row[p]);
      row_dy += g;
      row_dy_xc = fmaf(g, v - mean_f, row_dy_xc);
    }
    sum_dy_d += static_cast<double>(row_dy);
    sum_dy_xc_d += static_cast<double>(row_dy_xc);
  }

  const double sum_dy_xhat_d = sum_dy_xc_d * invstd_d;
  const double total_dy = BlockReduce(temp_storage).Sum(sum_dy_d);
  __syncthreads();
  const double total_dy_xhat = BlockReduce(temp_storage).Sum(sum_dy_xhat_d);

  if (threadIdx.x == 0) {
    if constexpr (kPartial) {
      const int64_t slot = (c * blocks_per_channel + bx) * 2;
      partials[slot + 0] = total_dy;
      partials[slot + 1] = total_dy_xhat;
    } else {
      if (sum_dy_out != nullptr) {
        sum_dy_out[c] = total_dy;
        sum_dy_xhat_out[c] = total_dy_xhat;
      }
      if (dw != nullptr) {
        dw[c] = common::cuda::Cast<T>(total_dy_xhat);
        db[c] = common::cuda::Cast<T>(total_dy);
      }
    }
  }
}

template <typename T>
__global__ void BatchNorm2dBackwardReduceFinalizeKernel(
    const double *__restrict__ partials, double *__restrict__ sum_dy_out,
    double *__restrict__ sum_dy_xhat_out, T *__restrict__ dw,
    T *__restrict__ db, int64_t channels, int64_t blocks_per_channel) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  double total_dy = 0.0;
  double total_dy_xhat = 0.0;
  for (int64_t bx = 0; bx < blocks_per_channel; ++bx) {
    const int64_t slot = (c * blocks_per_channel + bx) * 2;
    total_dy += partials[slot + 0];
    total_dy_xhat += partials[slot + 1];
  }
  if (sum_dy_out != nullptr) {
    sum_dy_out[c] = total_dy;
    sum_dy_xhat_out[c] = total_dy_xhat;
  }
  if (dw != nullptr) {
    dw[c] = common::cuda::Cast<T>(total_dy_xhat);
    db[c] = common::cuda::Cast<T>(total_dy);
  }
}

__global__ void BatchNorm2dBackwardInputFloat4Kernel(
    const float4 *__restrict__ dy_vec, const float4 *__restrict__ x_vec,
    const float *__restrict__ weight, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, const double *__restrict__ sum_dy,
    const double *__restrict__ sum_dy_xhat, float4 *__restrict__ dx_vec,
    int64_t batch, int64_t channels, int64_t hw_vec, int64_t count, int tx_bits,
    bool training) {
  const int step_x = 1 << tx_bits;
  const int tx_mask = step_x - 1;
  const int step_y = kReduceBlockSize >> tx_bits;
  const int tx = static_cast<int>(threadIdx.x) & tx_mask;
  const int ty = static_cast<int>(threadIdx.x) >> tx_bits;

  const int64_t n = static_cast<int64_t>(blockIdx.x) * step_y + ty;
  if (n >= batch) {
    return;
  }
  const int64_t c = blockIdx.y;
  const double invstd_d = static_cast<double>(save_invstd[c]);
  const double scale_d =
      invstd_d * (weight != nullptr ? static_cast<double>(weight[c]) : 1.0);
  const float scale = static_cast<float>(scale_d);

  const int64_t base = (n * channels + c) * hw_vec;
  if (training) {
    const double inv_count = 1.0 / static_cast<double>(count);
    const double s_dy = sum_dy[c] * inv_count;
    const double s_dy_xhat = sum_dy_xhat[c] * inv_count;
    const float mean_f = save_mean[c];
    const float k1 = static_cast<float>(-scale_d * invstd_d * s_dy_xhat);
    const float k2 = static_cast<float>(-scale_d * s_dy);
    for (int64_t pv = tx; pv < hw_vec; pv += step_x) {
      const float4 g = dy_vec[base + pv];
      const float4 v = x_vec[base + pv];
      float4 out;
      out.x = fmaf(scale, g.x, fmaf(k1, v.x - mean_f, k2));
      out.y = fmaf(scale, g.y, fmaf(k1, v.y - mean_f, k2));
      out.z = fmaf(scale, g.z, fmaf(k1, v.z - mean_f, k2));
      out.w = fmaf(scale, g.w, fmaf(k1, v.w - mean_f, k2));
      dx_vec[base + pv] = out;
    }
  } else {
    for (int64_t pv = tx; pv < hw_vec; pv += step_x) {
      const float4 g = dy_vec[base + pv];
      float4 out;
      out.x = scale * g.x;
      out.y = scale * g.y;
      out.z = scale * g.z;
      out.w = scale * g.w;
      dx_vec[base + pv] = out;
    }
  }
}

template <typename T>
__global__ void BatchNorm2dBackwardInput2DKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const T *__restrict__ weight, const T *__restrict__ save_mean,
    const T *__restrict__ save_invstd, const double *__restrict__ sum_dy,
    const double *__restrict__ sum_dy_xhat, T *__restrict__ dx, int64_t batch,
    int64_t channels, int64_t hw, int64_t count, int tx_bits, bool training) {
  const int step_x = 1 << tx_bits;
  const int tx_mask = step_x - 1;
  const int step_y = kReduceBlockSize >> tx_bits;
  const int tx = static_cast<int>(threadIdx.x) & tx_mask;
  const int ty = static_cast<int>(threadIdx.x) >> tx_bits;

  const int64_t n = static_cast<int64_t>(blockIdx.x) * step_y + ty;
  if (n >= batch) {
    return;
  }
  const int64_t c = blockIdx.y;
  const double invstd_d = common::cuda::Cast<double>(save_invstd[c]);
  const double scale_d =
      invstd_d *
      (weight != nullptr ? common::cuda::Cast<double>(weight[c]) : 1.0);
  const float scale = static_cast<float>(scale_d);

  const int64_t base = (n * channels + c) * hw;
  if (training) {
    const double inv_count = 1.0 / static_cast<double>(count);
    const double s_dy = sum_dy[c] * inv_count;
    const double s_dy_xhat = sum_dy_xhat[c] * inv_count;
    const float mean_f = common::cuda::Cast<float>(save_mean[c]);
    const float k1 = static_cast<float>(-scale_d * invstd_d * s_dy_xhat);
    const float k2 = static_cast<float>(-scale_d * s_dy);
    for (int64_t p = tx; p < hw; p += step_x) {
      const float g = common::cuda::Cast<float>(dy[base + p]);
      const float v = common::cuda::Cast<float>(x[base + p]);
      dx[base + p] =
          common::cuda::Cast<T>(fmaf(scale, g, fmaf(k1, v - mean_f, k2)));
    }
  } else {
    for (int64_t p = tx; p < hw; p += step_x) {
      const float g = common::cuda::Cast<float>(dy[base + p]);
      dx[base + p] = common::cuda::Cast<T>(scale * g);
    }
  }
}

template <typename T>
__global__ void BatchNorm2dBackwardInputFallbackKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const T *__restrict__ weight, const T *__restrict__ save_mean,
    const T *__restrict__ save_invstd, const double *__restrict__ sum_dy,
    const double *__restrict__ sum_dy_xhat, T *__restrict__ dx,
    int64_t channels, int64_t hw, int64_t count, int64_t total, bool training) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t c = (idx / hw) % channels;
  const double invstd = common::cuda::Cast<double>(save_invstd[c]);
  const double scale =
      invstd *
      (weight != nullptr ? common::cuda::Cast<double>(weight[c]) : 1.0);
  const double grad = common::cuda::Cast<double>(dy[idx]);
  double value = grad;
  if (training) {
    const double inv_count = 1.0 / static_cast<double>(count);
    const double mean = common::cuda::Cast<double>(save_mean[c]);
    const double xhat = (common::cuda::Cast<double>(x[idx]) - mean) * invstd;
    value = grad - sum_dy[c] * inv_count - xhat * (sum_dy_xhat[c] * inv_count);
  }
  dx[idx] = common::cuda::Cast<T>(scale * value);
}

__global__ void IncrementNumBatchesTrackedKernel(int64_t *value) {
  *value += 1;
}

}  // namespace

Triple BatchNorm2dForward(const TensorPtr &x, const TensorPtr &weight,
                          const TensorPtr &bias, const TensorPtr &running_mean,
                          const TensorPtr &running_var, bool training,
                          float momentum, float eps) {
  DCHECK(x != nullptr);
  const auto device = x->GetDevice();
  DCHECK(device.IsCUDA());
  DCHECK(x->IsContiguous());
  DCHECK_EQ(x->Dims().size(), 4);
  const auto dtype = x->Dtype();

  const auto &dims = x->Dims();
  const int64_t batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t hw = dims[2] * dims[3];
  const int64_t count = batch * hw;
  const int64_t total = count * channels;
  CHECK_GT(channels, 0);
  CHECK_GT(count, 0);
  CHECK_EQ(weight != nullptr, bias != nullptr);
  CHECK_EQ(running_mean != nullptr, running_var != nullptr);
  if (training) {
    CHECK_GT(count, 1);
  } else {
    CHECK(running_mean != nullptr);
  }
  CheckChannelVector(weight, device, dtype, channels, "weight");
  CheckChannelVector(bias, device, dtype, channels, "bias");
  CheckChannelVector(running_mean, device, dtype, channels, "running_mean");
  CheckChannelVector(running_var, device, dtype, channels, "running_var");

  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);

  auto y = std::make_shared<Tensor>(dims, dtype, device);
  auto save_mean =
      std::make_shared<Tensor>(std::vector<int64_t>{channels}, dtype, device);
  auto save_invstd =
      std::make_shared<Tensor>(std::vector<int64_t>{channels}, dtype, device);

  const int64_t blocks_per_channel =
      training ? ChooseBlocksPerChannel(channels, batch, hw) : 1;
  TensorPtr partials;
  if (training && blocks_per_channel > 1) {
    partials = std::make_shared<Tensor>(
        std::vector<int64_t>{channels, blocks_per_channel, 2},
        DataType::kFLOAT64, device);
  }

  const bool use_float4 = (dtype == DataType::kFLOAT32) && ((hw & 3) == 0) &&
                          hw > 0 && IsAligned16(x->DataPtr()) &&
                          IsAligned16(y->DataPtr());
  const int64_t hw_vec = hw >> 2;
  const int tx_bits_vec = use_float4 ? ComputeTxBits(hw_vec) : 0;
  const int tx_bits_scalar = ComputeTxBits(hw);

  if (use_float4 && channels <= kMaxGridY) {
    const auto *x_ptr = static_cast<const float *>(x->DataPtr());
    const auto *x_vec = reinterpret_cast<const float4 *>(x_ptr);
    const auto *w_ptr =
        weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
    const auto *b_ptr =
        bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
    auto *rm_ptr =
        running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr;
    auto *rv_ptr =
        running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr;
    auto *y_vec = reinterpret_cast<float4 *>(y->DataPtr());
    auto *mean_ptr = static_cast<float *>(save_mean->DataPtr());
    auto *inv_ptr = static_cast<float *>(save_invstd->DataPtr());

    if (training) {
      if (blocks_per_channel == 1) {
        BatchNorm2dForwardStatsFloat4Kernel<kReduceBlockSize, false>
            <<<static_cast<unsigned int>(channels), kReduceBlockSize, 0,
               stream>>>(x_vec, x_ptr, nullptr, rm_ptr, rv_ptr, mean_ptr,
                         inv_ptr, batch, channels, hw, hw_vec, 1, tx_bits_vec,
                         momentum, eps);
        CUDA_CHECK(cudaGetLastError());
      } else {
        auto *partials_ptr = static_cast<double *>(partials->DataPtr());
        const dim3 grid(static_cast<unsigned int>(blocks_per_channel),
                        static_cast<unsigned int>(channels));
        BatchNorm2dForwardStatsFloat4Kernel<kReduceBlockSize, true>
            <<<grid, kReduceBlockSize, 0, stream>>>(
                x_vec, x_ptr, partials_ptr, nullptr, nullptr, nullptr, nullptr,
                batch, channels, hw, hw_vec, blocks_per_channel, tx_bits_vec,
                momentum, eps);
        CUDA_CHECK(cudaGetLastError());

        const size_t fin_threads =
            common::cuda::ChooseBlockSize(static_cast<size_t>(channels));
        const size_t fin_blocks =
            (static_cast<size_t>(channels) + fin_threads - 1) / fin_threads;
        BatchNorm2dForwardStatsFinalizeKernel<float>
            <<<fin_blocks, fin_threads, 0, stream>>>(
                x_ptr, partials_ptr, rm_ptr, rv_ptr, mean_ptr, inv_ptr,
                channels, hw, count, blocks_per_channel, momentum, eps);
        CUDA_CHECK(cudaGetLastError());
      }
    } else {
      const size_t stats_threads =
          common::cuda::ChooseBlockSize(static_cast<size_t>(channels));
      const size_t stats_blocks =
          (static_cast<size_t>(channels) + stats_threads - 1) / stats_threads;
      BatchNorm2dEvalStatsKernel<float>
          <<<stats_blocks, stats_threads, 0, stream>>>(rm_ptr, rv_ptr, mean_ptr,
                                                       inv_ptr, channels, eps);
      CUDA_CHECK(cudaGetLastError());
    }

    const int step_y = kReduceBlockSize >> tx_bits_vec;
    const int64_t n_blocks = (batch + step_y - 1) / step_y;
    const dim3 apply_grid(static_cast<unsigned int>(n_blocks),
                          static_cast<unsigned int>(channels));
    BatchNorm2dForwardApplyFloat4Kernel<<<apply_grid, kReduceBlockSize, 0,
                                          stream>>>(
        x_vec, w_ptr, b_ptr, mean_ptr, inv_ptr, y_vec, batch, channels, hw_vec,
        tx_bits_vec);
    CUDA_CHECK(cudaGetLastError());
    return {y, save_mean, save_invstd};
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const auto *x_ptr = static_cast<const T *>(x->DataPtr());
        const auto *w_ptr =
            weight ? static_cast<const T *>(weight->DataPtr()) : nullptr;
        const auto *b_ptr =
            bias ? static_cast<const T *>(bias->DataPtr()) : nullptr;
        auto *rm_ptr =
            running_mean ? static_cast<T *>(running_mean->DataPtr()) : nullptr;
        auto *rv_ptr =
            running_var ? static_cast<T *>(running_var->DataPtr()) : nullptr;
        auto *y_ptr = static_cast<T *>(y->DataPtr());
        auto *mean_ptr = static_cast<T *>(save_mean->DataPtr());
        auto *inv_ptr = static_cast<T *>(save_invstd->DataPtr());

        if (training) {
          if (blocks_per_channel == 1) {
            BatchNorm2dForwardStatsScalarKernel<kReduceBlockSize, false, T>
                <<<static_cast<unsigned int>(channels), kReduceBlockSize, 0,
                   stream>>>(x_ptr, nullptr, rm_ptr, rv_ptr, mean_ptr, inv_ptr,
                             batch, channels, hw, 1, tx_bits_scalar, momentum,
                             eps);
            CUDA_CHECK(cudaGetLastError());
          } else {
            auto *partials_ptr = static_cast<double *>(partials->DataPtr());
            const dim3 grid(static_cast<unsigned int>(blocks_per_channel),
                            static_cast<unsigned int>(channels));
            BatchNorm2dForwardStatsScalarKernel<kReduceBlockSize, true, T>
                <<<grid, kReduceBlockSize, 0, stream>>>(
                    x_ptr, partials_ptr, nullptr, nullptr, nullptr, nullptr,
                    batch, channels, hw, blocks_per_channel, tx_bits_scalar,
                    momentum, eps);
            CUDA_CHECK(cudaGetLastError());

            const size_t fin_threads =
                common::cuda::ChooseBlockSize(static_cast<size_t>(channels));
            const size_t fin_blocks =
                (static_cast<size_t>(channels) + fin_threads - 1) / fin_threads;
            BatchNorm2dForwardStatsFinalizeKernel<T>
                <<<fin_blocks, fin_threads, 0, stream>>>(
                    x_ptr, partials_ptr, rm_ptr, rv_ptr, mean_ptr, inv_ptr,
                    channels, hw, count, blocks_per_channel, momentum, eps);
            CUDA_CHECK(cudaGetLastError());
          }
        } else {
          const size_t stats_threads =
              common::cuda::ChooseBlockSize(static_cast<size_t>(channels));
          const size_t stats_blocks =
              (static_cast<size_t>(channels) + stats_threads - 1) /
              stats_threads;
          BatchNorm2dEvalStatsKernel<T>
              <<<stats_blocks, stats_threads, 0, stream>>>(
                  rm_ptr, rv_ptr, mean_ptr, inv_ptr, channels, eps);
          CUDA_CHECK(cudaGetLastError());
        }

        if (channels <= kMaxGridY) {
          const int step_y = kReduceBlockSize >> tx_bits_scalar;
          const int64_t n_blocks = (batch + step_y - 1) / step_y;
          const dim3 apply_grid(static_cast<unsigned int>(n_blocks),
                                static_cast<unsigned int>(channels));
          BatchNorm2dForwardApply2DKernel<T>
              <<<apply_grid, kReduceBlockSize, 0, stream>>>(
                  x_ptr, w_ptr, b_ptr, mean_ptr, inv_ptr, y_ptr, batch,
                  channels, hw, tx_bits_scalar);
        } else {
          const size_t apply_threads =
              common::cuda::ChooseBlockSize(static_cast<size_t>(total));
          const size_t apply_blocks =
              (static_cast<size_t>(total) + apply_threads - 1) / apply_threads;
          BatchNorm2dForwardApplyFallbackKernel<T>
              <<<apply_blocks, apply_threads, 0, stream>>>(
                  x_ptr, w_ptr, b_ptr, mean_ptr, inv_ptr, y_ptr, channels, hw,
                  total);
        }
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA BatchNorm2dForward");

  return {y, save_mean, save_invstd};
}

Triple BatchNorm2dBackward(const TensorPtr &dy, const TensorPtr &x,
                           const TensorPtr &weight, const TensorPtr &bias,
                           const TensorPtr &save_mean,
                           const TensorPtr &save_invstd, bool training,
                           float /*eps*/) {
  DCHECK(x != nullptr && dy != nullptr);
  const auto device = x->GetDevice();
  DCHECK(device.IsCUDA());
  DCHECK(dy->GetDevice() == device);
  DCHECK(x->IsContiguous() && dy->IsContiguous());
  DCHECK_EQ(x->Dims().size(), 4);
  CHECK(dy->Dims() == x->Dims());
  const auto dtype = x->Dtype();
  CHECK(dy->Dtype() == dtype);

  const auto &dims = x->Dims();
  const int64_t batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t hw = dims[2] * dims[3];
  const int64_t count = batch * hw;
  const int64_t total = count * channels;
  CHECK_GT(channels, 0);
  CHECK_GT(count, 0);
  CHECK(save_mean != nullptr && save_invstd != nullptr);
  CHECK_EQ(weight != nullptr, bias != nullptr);
  CheckChannelVector(weight, device, dtype, channels, "weight");
  CheckChannelVector(bias, device, dtype, channels, "bias");
  CheckChannelVector(save_mean, device, dtype, channels, "save_mean");
  CheckChannelVector(save_invstd, device, dtype, channels, "save_invstd");

  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);

  auto dx = std::make_shared<Tensor>(dims, dtype, device);
  TensorPtr dw;
  TensorPtr db;
  if (weight != nullptr) {
    dw =
        std::make_shared<Tensor>(std::vector<int64_t>{channels}, dtype, device);
    db =
        std::make_shared<Tensor>(std::vector<int64_t>{channels}, dtype, device);
  }

  const bool need_reduce = training || weight != nullptr;
  const int64_t blocks_per_channel =
      need_reduce ? ChooseBlocksPerChannel(channels, batch, hw) : 1;
  TensorPtr sum_dy_buf;
  TensorPtr sum_dy_xhat_buf;
  TensorPtr partials;
  if (training) {
    sum_dy_buf = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                          DataType::kFLOAT64, device);
    sum_dy_xhat_buf = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                               DataType::kFLOAT64, device);
  }
  if (need_reduce && blocks_per_channel > 1) {
    partials = std::make_shared<Tensor>(
        std::vector<int64_t>{channels, blocks_per_channel, 2},
        DataType::kFLOAT64, device);
  }

  const bool use_float4 = (dtype == DataType::kFLOAT32) && ((hw & 3) == 0) &&
                          hw > 0 && IsAligned16(dy->DataPtr()) &&
                          IsAligned16(x->DataPtr()) &&
                          IsAligned16(dx->DataPtr());
  const int64_t hw_vec = hw >> 2;
  const int tx_bits_vec = use_float4 ? ComputeTxBits(hw_vec) : 0;
  const int tx_bits_scalar = ComputeTxBits(hw);

  if (use_float4 && channels <= kMaxGridY) {
    const auto *dy_vec = reinterpret_cast<const float4 *>(dy->DataPtr());
    const auto *x_vec = reinterpret_cast<const float4 *>(x->DataPtr());
    const auto *w_ptr =
        weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
    const auto *mean_ptr = static_cast<const float *>(save_mean->DataPtr());
    const auto *inv_ptr = static_cast<const float *>(save_invstd->DataPtr());
    auto *dx_vec = reinterpret_cast<float4 *>(dx->DataPtr());
    auto *dw_ptr = dw ? static_cast<float *>(dw->DataPtr()) : nullptr;
    auto *db_ptr = db ? static_cast<float *>(db->DataPtr()) : nullptr;
    auto *sum_dy_ptr =
        sum_dy_buf ? static_cast<double *>(sum_dy_buf->DataPtr()) : nullptr;
    auto *sum_dy_xhat_ptr =
        sum_dy_xhat_buf ? static_cast<double *>(sum_dy_xhat_buf->DataPtr())
                        : nullptr;

    if (need_reduce) {
      if (blocks_per_channel == 1) {
        BatchNorm2dBackwardReduceFloat4Kernel<kReduceBlockSize, false>
            <<<static_cast<unsigned int>(channels), kReduceBlockSize, 0,
               stream>>>(dy_vec, x_vec, mean_ptr, inv_ptr, nullptr, sum_dy_ptr,
                         sum_dy_xhat_ptr, dw_ptr, db_ptr, batch, channels,
                         hw_vec, 1, tx_bits_vec);
        CUDA_CHECK(cudaGetLastError());
      } else {
        auto *partials_ptr = static_cast<double *>(partials->DataPtr());
        const dim3 grid(static_cast<unsigned int>(blocks_per_channel),
                        static_cast<unsigned int>(channels));
        BatchNorm2dBackwardReduceFloat4Kernel<kReduceBlockSize, true>
            <<<grid, kReduceBlockSize, 0, stream>>>(
                dy_vec, x_vec, mean_ptr, inv_ptr, partials_ptr, nullptr,
                nullptr, nullptr, nullptr, batch, channels, hw_vec,
                blocks_per_channel, tx_bits_vec);
        CUDA_CHECK(cudaGetLastError());

        const size_t fin_threads =
            common::cuda::ChooseBlockSize(static_cast<size_t>(channels));
        const size_t fin_blocks =
            (static_cast<size_t>(channels) + fin_threads - 1) / fin_threads;
        BatchNorm2dBackwardReduceFinalizeKernel<float>
            <<<fin_blocks, fin_threads, 0, stream>>>(
                partials_ptr, sum_dy_ptr, sum_dy_xhat_ptr, dw_ptr, db_ptr,
                channels, blocks_per_channel);
        CUDA_CHECK(cudaGetLastError());
      }
    }

    const int step_y = kReduceBlockSize >> tx_bits_vec;
    const int64_t n_blocks = (batch + step_y - 1) / step_y;
    const dim3 dx_grid(static_cast<unsigned int>(n_blocks),
                       static_cast<unsigned int>(channels));
    BatchNorm2dBackwardInputFloat4Kernel<<<dx_grid, kReduceBlockSize, 0,
                                           stream>>>(
        dy_vec, x_vec, w_ptr, mean_ptr, inv_ptr, sum_dy_ptr, sum_dy_xhat_ptr,
        dx_vec, batch, channels, hw_vec, count, tx_bits_vec, training);
    CUDA_CHECK(cudaGetLastError());
    return {dx, dw, db};
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const auto *dy_ptr = static_cast<const T *>(dy->DataPtr());
        const auto *x_ptr = static_cast<const T *>(x->DataPtr());
        const auto *w_ptr =
            weight ? static_cast<const T *>(weight->DataPtr()) : nullptr;
        const auto *mean_ptr = static_cast<const T *>(save_mean->DataPtr());
        const auto *inv_ptr = static_cast<const T *>(save_invstd->DataPtr());
        auto *dx_ptr = static_cast<T *>(dx->DataPtr());
        auto *dw_ptr = dw ? static_cast<T *>(dw->DataPtr()) : nullptr;
        auto *db_ptr = db ? static_cast<T *>(db->DataPtr()) : nullptr;
        auto *sum_dy_ptr =
            sum_dy_buf ? static_cast<double *>(sum_dy_buf->DataPtr()) : nullptr;
        auto *sum_dy_xhat_ptr =
            sum_dy_xhat_buf ? static_cast<double *>(sum_dy_xhat_buf->DataPtr())
                            : nullptr;

        if (need_reduce) {
          if (blocks_per_channel == 1) {
            BatchNorm2dBackwardReduceScalarKernel<kReduceBlockSize, false, T>
                <<<static_cast<unsigned int>(channels), kReduceBlockSize, 0,
                   stream>>>(dy_ptr, x_ptr, mean_ptr, inv_ptr, nullptr,
                             sum_dy_ptr, sum_dy_xhat_ptr, dw_ptr, db_ptr, batch,
                             channels, hw, 1, tx_bits_scalar);
            CUDA_CHECK(cudaGetLastError());
          } else {
            auto *partials_ptr = static_cast<double *>(partials->DataPtr());
            const dim3 grid(static_cast<unsigned int>(blocks_per_channel),
                            static_cast<unsigned int>(channels));
            BatchNorm2dBackwardReduceScalarKernel<kReduceBlockSize, true, T>
                <<<grid, kReduceBlockSize, 0, stream>>>(
                    dy_ptr, x_ptr, mean_ptr, inv_ptr, partials_ptr, nullptr,
                    nullptr, nullptr, nullptr, batch, channels, hw,
                    blocks_per_channel, tx_bits_scalar);
            CUDA_CHECK(cudaGetLastError());

            const size_t fin_threads =
                common::cuda::ChooseBlockSize(static_cast<size_t>(channels));
            const size_t fin_blocks =
                (static_cast<size_t>(channels) + fin_threads - 1) / fin_threads;
            BatchNorm2dBackwardReduceFinalizeKernel<T>
                <<<fin_blocks, fin_threads, 0, stream>>>(
                    partials_ptr, sum_dy_ptr, sum_dy_xhat_ptr, dw_ptr, db_ptr,
                    channels, blocks_per_channel);
            CUDA_CHECK(cudaGetLastError());
          }
        }

        if (channels <= kMaxGridY) {
          const int step_y = kReduceBlockSize >> tx_bits_scalar;
          const int64_t n_blocks = (batch + step_y - 1) / step_y;
          const dim3 dx_grid(static_cast<unsigned int>(n_blocks),
                             static_cast<unsigned int>(channels));
          BatchNorm2dBackwardInput2DKernel<T>
              <<<dx_grid, kReduceBlockSize, 0, stream>>>(
                  dy_ptr, x_ptr, w_ptr, mean_ptr, inv_ptr, sum_dy_ptr,
                  sum_dy_xhat_ptr, dx_ptr, batch, channels, hw, count,
                  tx_bits_scalar, training);
        } else {
          const size_t dx_threads =
              common::cuda::ChooseBlockSize(static_cast<size_t>(total));
          const size_t dx_blocks =
              (static_cast<size_t>(total) + dx_threads - 1) / dx_threads;
          BatchNorm2dBackwardInputFallbackKernel<T>
              <<<dx_blocks, dx_threads, 0, stream>>>(
                  dy_ptr, x_ptr, w_ptr, mean_ptr, inv_ptr, sum_dy_ptr,
                  sum_dy_xhat_ptr, dx_ptr, channels, hw, count, total,
                  training);
        }
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA BatchNorm2dBackward");

  return {dx, dw, db};
}

// num_batches_tracked is an integer scalar buffer updated once per training
// forward; it has no gradient, so it is a plain kernel rather than a Function.
void IncrementNumBatchesTracked(
    const std::shared_ptr<Tensor> &num_batches_tracked) {
  CHECK(num_batches_tracked != nullptr)
      << "IncrementNumBatchesTracked: buffer must not be null";
  CHECK(num_batches_tracked->Dtype() == DataType::kINT64)
      << "IncrementNumBatchesTracked: buffer must be int64";
  CHECK_EQ(num_batches_tracked->NumElements(), 1)
      << "IncrementNumBatchesTracked: buffer must hold exactly one value";

  const auto device = num_batches_tracked->GetDevice();
  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);
  IncrementNumBatchesTrackedKernel<<<1, 1, 0, stream>>>(
      static_cast<int64_t *>(num_batches_tracked->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)
REGISTER_CUDA_BATCHNORM_KERNEL(IncrementNumBatchesTracked)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
