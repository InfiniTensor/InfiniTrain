#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

inline cudaStream_t GetStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}

constexpr int kBlockSize = 256;

inline int NumBlocks(int64_t n) {
  return static_cast<int>((n + kBlockSize - 1) / kBlockSize);
}

// ReLU
__global__ void ReLUForwardKernel(const float *x, float *y, int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = x[idx];
    y[idx] = v > 0.0f ? v : 0.0f;
  }
}

__global__ void ReLUBackwardKernel(const float *x, const float *dy, float *dx,
                                   int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    dx[idx] = x[idx] > 0.0f ? dy[idx] : 0.0f;
  }
}

// ReLU6
__global__ void ReLU6ForwardKernel(const float *x, float *y, int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = x[idx];
    y[idx] = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
  }
}

__global__ void ReLU6BackwardKernel(const float *x, const float *dy, float *dx,
                                    int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = x[idx];
    dx[idx] = (v > 0.0f && v < 6.0f) ? dy[idx] : 0.0f;
  }
}

// Conv2d (NCHW, dilation=1, supports groups / depthwise / 1x1)
__global__ void Conv2dForwardKernel(const float *x, const float *w,
                                    const float *b, float *y, int64_t N,
                                    int64_t C_in, int64_t H, int64_t W,
                                    int64_t C_out, int64_t C_in_per_group,
                                    int64_t C_out_per_group, int64_t kH,
                                    int64_t kW, int64_t stride_h,
                                    int64_t stride_w, int64_t pad_h,
                                    int64_t pad_w, int64_t out_H, int64_t out_W,
                                    int64_t total) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t ow = idx % out_W;
  int64_t t = idx / out_W;
  const int64_t oh = t % out_H;
  t /= out_H;
  const int64_t co = t % C_out;
  const int64_t n = t / C_out;

  const int64_t g = co / C_out_per_group;
  const int64_t ci_start = g * C_in_per_group;
  float acc = b ? b[co] : 0.0f;
  for (int64_t ci = 0; ci < C_in_per_group; ++ci) {
    const int64_t x_c = (n * C_in + ci_start + ci) * H;
    const int64_t w_c = (co * C_in_per_group + ci) * kH;
    for (int64_t kh = 0; kh < kH; ++kh) {
      const int64_t ih = oh * stride_h - pad_h + kh;
      if (ih < 0 || ih >= H) continue;
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t iw = ow * stride_w - pad_w + kw;
        if (iw < 0 || iw >= W) continue;
        acc += x[(x_c + ih) * W + iw] * w[(w_c + kh) * kW + kw];
      }
    }
  }
  y[idx] = acc;
}

__global__ void Conv2dBackwardInputKernel(
    const float *dy, const float *w, float *dx, int64_t N, int64_t C_in,
    int64_t H, int64_t W, int64_t C_out, int64_t C_in_per_group,
    int64_t C_out_per_group, int64_t kH, int64_t kW, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t out_H,
    int64_t out_W, int64_t total) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t iw = idx % W;
  int64_t t = idx / W;
  const int64_t ih = t % H;
  t /= H;
  const int64_t ci_full = t % C_in;
  const int64_t n = t / C_in;

  const int64_t g = ci_full / C_in_per_group;
  const int64_t ci = ci_full % C_in_per_group;
  const int64_t co_start = g * C_out_per_group;

  float acc = 0.0f;
  for (int64_t co_l = 0; co_l < C_out_per_group; ++co_l) {
    const int64_t co = co_start + co_l;
    const int64_t w_c = (co * C_in_per_group + ci) * kH;
    for (int64_t kh = 0; kh < kH; ++kh) {
      int64_t num_h = ih + pad_h - kh;
      if (num_h < 0 || num_h % stride_h != 0) continue;
      int64_t oh = num_h / stride_h;
      if (oh >= out_H) continue;
      for (int64_t kw = 0; kw < kW; ++kw) {
        int64_t num_w = iw + pad_w - kw;
        if (num_w < 0 || num_w % stride_w != 0) continue;
        int64_t ow = num_w / stride_w;
        if (ow >= out_W) continue;
        acc += dy[((n * C_out + co) * out_H + oh) * out_W + ow] *
               w[(w_c + kh) * kW + kw];
      }
    }
  }
  dx[idx] = acc;
}

__global__ void Conv2dBackwardWeightKernel(
    const float *x, const float *dy, float *dw, int64_t N, int64_t C_in,
    int64_t H, int64_t W, int64_t C_out, int64_t C_in_per_group,
    int64_t C_out_per_group, int64_t kH, int64_t kW, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t out_H,
    int64_t out_W, int64_t total) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t kw = idx % kW;
  int64_t t = idx / kW;
  const int64_t kh = t % kH;
  t /= kH;
  const int64_t ci = t % C_in_per_group;
  const int64_t co = t / C_in_per_group;

  const int64_t g = co / C_out_per_group;
  const int64_t ci_full = g * C_in_per_group + ci;

  double acc = 0.0;
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t oh = 0; oh < out_H; ++oh) {
      int64_t ih = oh * stride_h - pad_h + kh;
      if (ih < 0 || ih >= H) continue;
      for (int64_t ow = 0; ow < out_W; ++ow) {
        int64_t iw = ow * stride_w - pad_w + kw;
        if (iw < 0 || iw >= W) continue;
        acc += static_cast<double>(
                   dy[((n * C_out + co) * out_H + oh) * out_W + ow]) *
               static_cast<double>(x[((n * C_in + ci_full) * H + ih) * W + iw]);
      }
    }
  }
  dw[idx] = static_cast<float>(acc);
}

__global__ void Conv2dBackwardBiasKernel(const float *dy, float *db, int64_t N,
                                         int64_t C_out, int64_t out_HW) {
  const int64_t co = blockIdx.x;
  if (co >= C_out) return;
  __shared__ double sdata[kBlockSize];
  double sum = 0.0;
  const int64_t total = N * out_HW;
  for (int64_t i = threadIdx.x; i < total; i += blockDim.x) {
    int64_t n = i / out_HW;
    int64_t s = i % out_HW;
    sum += dy[(n * C_out + co) * out_HW + s];
  }
  sdata[threadIdx.x] = sum;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) sdata[threadIdx.x] += sdata[threadIdx.x + offset];
    __syncthreads();
  }
  if (threadIdx.x == 0) db[co] = static_cast<float>(sdata[0]);
}

// BatchNorm2d (1 block per channel, FP64 reduction matching PyTorch)
__global__ void BatchNorm2dForwardKernel(const float *x, const float *gamma,
                                         const float *beta, float *rm,
                                         float *rv, float *sm, float *si,
                                         float *y, int64_t N, int64_t C,
                                         int64_t HW, bool training,
                                         float momentum, float eps) {
  const int64_t c = blockIdx.x;
  if (c >= C) return;
  const int64_t count = N * HW;
  __shared__ double sbuf[kBlockSize];
  __shared__ double sh_mean, sh_invstd;

  if (training) {
    double sum = 0.0;
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
      int64_t n = i / HW;
      int64_t s = i % HW;
      sum += x[(n * C + c) * HW + s];
    }
    sbuf[threadIdx.x] = sum;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
      if (threadIdx.x < o) sbuf[threadIdx.x] += sbuf[threadIdx.x + o];
      __syncthreads();
    }
    double mean = sbuf[0] / static_cast<double>(count);
    __syncthreads();

    double vsum = 0.0;
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
      int64_t n = i / HW;
      int64_t s = i % HW;
      double d = static_cast<double>(x[(n * C + c) * HW + s]) - mean;
      vsum += d * d;
    }
    sbuf[threadIdx.x] = vsum;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
      if (threadIdx.x < o) sbuf[threadIdx.x] += sbuf[threadIdx.x + o];
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      double var = sbuf[0] / static_cast<double>(count);
      double unbiased =
          count > 1 ? sbuf[0] / static_cast<double>(count - 1) : 0.0;
      double invstd = 1.0 / sqrt(var + static_cast<double>(eps));
      sh_mean = mean;
      sh_invstd = invstd;
      sm[c] = static_cast<float>(mean);
      si[c] = static_cast<float>(invstd);
      rm[c] = static_cast<float>((1.0 - momentum) * rm[c] + momentum * mean);
      rv[c] = static_cast<float>((1.0 - momentum) * rv[c] + momentum * unbiased);
    }
  } else {
    if (threadIdx.x == 0) {
      double mean = rm[c];
      double invstd =
          1.0 / sqrt(static_cast<double>(rv[c]) + static_cast<double>(eps));
      sh_mean = mean;
      sh_invstd = invstd;
      sm[c] = static_cast<float>(mean);
      si[c] = static_cast<float>(invstd);
    }
  }
  __syncthreads();

  const double mean = sh_mean;
  const double invstd = sh_invstd;
  const double g = gamma[c];
  const double b = beta[c];
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    int64_t n = i / HW;
    int64_t s = i % HW;
    int64_t off = (n * C + c) * HW + s;
    double xhat = (static_cast<double>(x[off]) - mean) * invstd;
    y[off] = static_cast<float>(xhat * g + b);
  }
}

__global__ void BatchNorm2dBackwardKernel(
    const float *x, const float *gamma, const float *dy, const float *sm,
    const float *si, const float *rm, const float *rv, float *dx, float *dg,
    float *db, int64_t N, int64_t C, int64_t HW, bool training, float eps) {
  const int64_t c = blockIdx.x;
  if (c >= C) return;
  const int64_t count = N * HW;
  __shared__ double s_dy[kBlockSize];
  __shared__ double s_dyx[kBlockSize];

  const double mean = training ? sm[c] : rm[c];
  const double invstd =
      training ? si[c]
               : 1.0 / sqrt(static_cast<double>(rv[c]) + static_cast<double>(eps));
  const double g = gamma[c];

  double sum_dy = 0.0;
  double sum_dyx = 0.0;
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    int64_t n = i / HW;
    int64_t s = i % HW;
    int64_t off = (n * C + c) * HW + s;
    double d = dy[off];
    double xhat = (static_cast<double>(x[off]) - mean) * invstd;
    sum_dy += d;
    sum_dyx += d * xhat;
  }
  s_dy[threadIdx.x] = sum_dy;
  s_dyx[threadIdx.x] = sum_dyx;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) {
      s_dy[threadIdx.x] += s_dy[threadIdx.x + o];
      s_dyx[threadIdx.x] += s_dyx[threadIdx.x + o];
    }
    __syncthreads();
  }
  double total_dy = s_dy[0];
  double total_dyx = s_dyx[0];
  if (threadIdx.x == 0) {
    dg[c] = static_cast<float>(total_dyx);
    db[c] = static_cast<float>(total_dy);
  }
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    int64_t n = i / HW;
    int64_t s = i % HW;
    int64_t off = (n * C + c) * HW + s;
    if (training) {
      double xhat = (static_cast<double>(x[off]) - mean) * invstd;
      dx[off] = static_cast<float>(
          g * invstd *
          (static_cast<double>(dy[off]) - total_dy / count -
           xhat * (total_dyx / count)));
    } else {
      dx[off] = static_cast<float>(g * invstd * dy[off]);
    }
  }
}

// MaxPool2d
__global__ void MaxPool2dForwardKernel(const float *x, float *y, int64_t *idx,
                                       int64_t N, int64_t C, int64_t H,
                                       int64_t W, int64_t kH, int64_t kW,
                                       int64_t stride_h, int64_t stride_w,
                                       int64_t pad_h, int64_t pad_w,
                                       int64_t out_H, int64_t out_W,
                                       int64_t total) {
  int64_t oidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (oidx >= total) return;
  const int64_t ow = oidx % out_W;
  int64_t t = oidx / out_W;
  const int64_t oh = t % out_H;
  t /= out_H;
  const int64_t nc = t;
  const float *x_nc = x + nc * H * W;

  float best = -FLT_MAX;
  int64_t best_pos = -1;
  for (int64_t kh = 0; kh < kH; ++kh) {
    int64_t ih = oh * stride_h - pad_h + kh;
    if (ih < 0 || ih >= H) continue;
    for (int64_t kw = 0; kw < kW; ++kw) {
      int64_t iw = ow * stride_w - pad_w + kw;
      if (iw < 0 || iw >= W) continue;
      int64_t pos = ih * W + iw;
      float v = x_nc[pos];
      if (best_pos < 0 || v > best) {
        best = v;
        best_pos = pos;
      }
    }
  }
  y[oidx] = best;
  idx[oidx] = best_pos;
}

__global__ void MaxPool2dBackwardKernel(const float *dy, const int64_t *idx,
                                        float *dx, int64_t H, int64_t W,
                                        int64_t out_HW, int64_t total) {
  int64_t oidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (oidx >= total) return;
  int64_t nc = oidx / out_HW;
  int64_t pos = idx[oidx];
  if (pos >= 0) {
    atomicAdd(&dx[nc * H * W + pos], dy[oidx]);
  }
}

// AdaptiveAvgPool2d
__device__ inline int64_t StartIdx(int64_t out_idx, int64_t out_size,
                                   int64_t in_size) {
  return (out_idx * in_size) / out_size;
}

__device__ inline int64_t EndIdx(int64_t out_idx, int64_t out_size,
                                 int64_t in_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}

__global__ void AdaptiveAvgPool2dForwardKernel(const float *x, float *y,
                                               int64_t H, int64_t W,
                                               int64_t out_H, int64_t out_W,
                                               int64_t total) {
  int64_t oidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (oidx >= total) return;
  const int64_t ow = oidx % out_W;
  int64_t t = oidx / out_W;
  const int64_t oh = t % out_H;
  const int64_t nc = t / out_H;

  int64_t ih0 = StartIdx(oh, out_H, H), ih1 = EndIdx(oh, out_H, H);
  int64_t iw0 = StartIdx(ow, out_W, W), iw1 = EndIdx(ow, out_W, W);
  const float *x_nc = x + nc * H * W;
  double sum = 0.0;
  for (int64_t ih = ih0; ih < ih1; ++ih) {
    for (int64_t iw = iw0; iw < iw1; ++iw) {
      sum += x_nc[ih * W + iw];
    }
  }
  int64_t cnt = (ih1 - ih0) * (iw1 - iw0);
  y[oidx] = static_cast<float>(sum / cnt);
}

__global__ void AdaptiveAvgPool2dBackwardKernel(const float *dy, float *dx,
                                                int64_t H, int64_t W,
                                                int64_t out_H, int64_t out_W,
                                                int64_t total) {
  int64_t oidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (oidx >= total) return;
  const int64_t ow = oidx % out_W;
  int64_t t = oidx / out_W;
  const int64_t oh = t % out_H;
  const int64_t nc = t / out_H;

  int64_t ih0 = StartIdx(oh, out_H, H), ih1 = EndIdx(oh, out_H, H);
  int64_t iw0 = StartIdx(ow, out_W, W), iw1 = EndIdx(ow, out_W, W);
  int64_t cnt = (ih1 - ih0) * (iw1 - iw0);
  float g = dy[oidx] / static_cast<float>(cnt);
  float *dx_nc = dx + nc * H * W;
  for (int64_t ih = ih0; ih < ih1; ++ih) {
    for (int64_t iw = iw0; iw < iw1; ++iw) {
      atomicAdd(&dx_nc[ih * W + iw], g);
    }
  }
}

}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  auto dev = input->GetDevice();
  auto out = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, dev);
  int64_t n = input->NumElements();
  ReLUForwardKernel<<<NumBlocks(n), kBlockSize, 0, GetStream(dev)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(out->DataPtr()), n);
  return out;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto dev = input->GetDevice();
  auto dx = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, dev);
  int64_t n = input->NumElements();
  ReLUBackwardKernel<<<NumBlocks(n), kBlockSize, 0, GetStream(dev)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(dx->DataPtr()), n);
  return dx;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  auto dev = input->GetDevice();
  auto out = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, dev);
  int64_t n = input->NumElements();
  ReLU6ForwardKernel<<<NumBlocks(n), kBlockSize, 0, GetStream(dev)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(out->DataPtr()), n);
  return out;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto dev = input->GetDevice();
  auto dx = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, dev);
  int64_t n = input->NumElements();
  ReLU6BackwardKernel<<<NumBlocks(n), kBlockSize, 0, GetStream(dev)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(dx->DataPtr()), n);
  return dx;
}

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t pad_h, int64_t pad_w,
                                      int64_t groups) {
  auto dev = input->GetDevice();
  const int64_t N = input->Dims()[0], C_in = input->Dims()[1],
                H = input->Dims()[2], W = input->Dims()[3];
  const int64_t C_out = weight->Dims()[0], C_in_g = weight->Dims()[1],
                kH = weight->Dims()[2], kW = weight->Dims()[3];
  const int64_t C_out_g = C_out / groups;
  const int64_t out_H = (H + 2 * pad_h - kH) / stride_h + 1;
  const int64_t out_W = (W + 2 * pad_w - kW) / stride_w + 1;
  auto out = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_out, out_H, out_W}, DataType::kFLOAT32, dev);
  int64_t total = out->NumElements();
  Conv2dForwardKernel<<<NumBlocks(total), kBlockSize, 0, GetStream(dev)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(weight->DataPtr()),
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr,
      static_cast<float *>(out->DataPtr()), N, C_in, H, W, C_out, C_in_g,
      C_out_g, kH, kW, stride_h, stride_w, pad_h, pad_w, out_H, out_W, total);
  return out;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackward(const std::shared_ptr<Tensor> &input,
               const std::shared_ptr<Tensor> &weight,
               const std::shared_ptr<Tensor> &grad_output, int64_t stride_h,
               int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t groups,
               bool has_bias) {
  auto dev = input->GetDevice();
  auto stream = GetStream(dev);
  const int64_t N = input->Dims()[0], C_in = input->Dims()[1],
                H = input->Dims()[2], W = input->Dims()[3];
  const int64_t C_out = weight->Dims()[0], C_in_g = weight->Dims()[1],
                kH = weight->Dims()[2], kW = weight->Dims()[3];
  const int64_t C_out_g = C_out / groups;
  const int64_t out_H = grad_output->Dims()[2], out_W = grad_output->Dims()[3];

  auto dx = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, dev);
  auto dw = std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, dev);
  std::shared_ptr<Tensor> db =
      has_bias ? std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                          DataType::kFLOAT32, dev)
               : nullptr;

  int64_t total_x = dx->NumElements();
  int64_t total_w = dw->NumElements();
  Conv2dBackwardInputKernel<<<NumBlocks(total_x), kBlockSize, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<const float *>(weight->DataPtr()),
      static_cast<float *>(dx->DataPtr()), N, C_in, H, W, C_out, C_in_g,
      C_out_g, kH, kW, stride_h, stride_w, pad_h, pad_w, out_H, out_W, total_x);
  Conv2dBackwardWeightKernel<<<NumBlocks(total_w), kBlockSize, 0, stream>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(dw->DataPtr()), N, C_in, H, W, C_out, C_in_g,
      C_out_g, kH, kW, stride_h, stride_w, pad_h, pad_w, out_H, out_W, total_w);
  if (db) {
    Conv2dBackwardBiasKernel<<<static_cast<int>(C_out), kBlockSize, 0, stream>>>(
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(db->DataPtr()), N, C_out, out_H * out_W);
  }
  return {dx, dw, db};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var, bool training,
                   float momentum, float eps) {
  auto dev = input->GetDevice();
  const int64_t N = input->Dims()[0], C = input->Dims()[1],
                H = input->Dims()[2], W = input->Dims()[3];
  auto out = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, dev);
  auto sm = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                     DataType::kFLOAT32, dev);
  auto si = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                     DataType::kFLOAT32, dev);
  BatchNorm2dForwardKernel<<<static_cast<int>(C), kBlockSize, 0, GetStream(dev)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(weight->DataPtr()),
      static_cast<const float *>(bias->DataPtr()),
      static_cast<float *>(running_mean->DataPtr()),
      static_cast<float *>(running_var->DataPtr()),
      static_cast<float *>(sm->DataPtr()), static_cast<float *>(si->DataPtr()),
      static_cast<float *>(out->DataPtr()), N, C, H * W, training, momentum,
      eps);
  return {out, sm, si};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    const std::shared_ptr<Tensor> &running_mean,
                    const std::shared_ptr<Tensor> &running_var, bool training,
                    float eps) {
  auto dev = input->GetDevice();
  const int64_t N = input->Dims()[0], C = input->Dims()[1],
                H = input->Dims()[2], W = input->Dims()[3];
  auto dx = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, dev);
  auto dg = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                     DataType::kFLOAT32, dev);
  auto db = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                     DataType::kFLOAT32, dev);
  BatchNorm2dBackwardKernel<<<static_cast<int>(C), kBlockSize, 0, GetStream(dev)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<const float *>(weight->DataPtr()),
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<const float *>(save_mean->DataPtr()),
      static_cast<const float *>(save_invstd->DataPtr()),
      static_cast<const float *>(running_mean->DataPtr()),
      static_cast<const float *>(running_var->DataPtr()),
      static_cast<float *>(dx->DataPtr()), static_cast<float *>(dg->DataPtr()),
      static_cast<float *>(db->DataPtr()), N, C, H * W, training, eps);
  return {dx, dg, db};
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kH, int64_t kW,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w) {
  auto dev = input->GetDevice();
  const int64_t N = input->Dims()[0], C = input->Dims()[1],
                H = input->Dims()[2], W = input->Dims()[3];
  const int64_t out_H = (H + 2 * pad_h - kH) / stride_h + 1;
  const int64_t out_W = (W + 2 * pad_w - kW) / stride_w + 1;
  auto out = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, DataType::kFLOAT32, dev);
  auto idx = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, DataType::kINT64, dev);
  int64_t total = out->NumElements();
  MaxPool2dForwardKernel<<<NumBlocks(total), kBlockSize, 0, GetStream(dev)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(out->DataPtr()),
      static_cast<int64_t *>(idx->DataPtr()), N, C, H, W, kH, kW, stride_h,
      stride_w, pad_h, pad_w, out_H, out_W, total);
  return {out, idx};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  auto dev = grad_output->GetDevice();
  auto dx = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, dev);
  dx->Fill(0.0f);
  int64_t total = grad_output->NumElements();
  MaxPool2dBackwardKernel<<<NumBlocks(total), kBlockSize, 0, GetStream(dev)>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<const int64_t *>(indices->DataPtr()),
      static_cast<float *>(dx->DataPtr()), input_dims[2], input_dims[3],
      grad_output->Dims()[2] * grad_output->Dims()[3], total);
  return dx;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t out_H, int64_t out_W) {
  auto dev = input->GetDevice();
  const int64_t N = input->Dims()[0], C = input->Dims()[1],
                H = input->Dims()[2], W = input->Dims()[3];
  auto out = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, DataType::kFLOAT32, dev);
  int64_t total = out->NumElements();
  AdaptiveAvgPool2dForwardKernel<<<NumBlocks(total), kBlockSize, 0,
                                   GetStream(dev)>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(out->DataPtr()), H, W, out_H, out_W, total);
  return out;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  auto dev = grad_output->GetDevice();
  auto dx = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, dev);
  dx->Fill(0.0f);
  int64_t total = grad_output->NumElements();
  AdaptiveAvgPool2dBackwardKernel<<<NumBlocks(total), kBlockSize, 0,
                                    GetStream(dev)>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(dx->DataPtr()), input_dims[2], input_dims[3],
      grad_output->Dims()[2], grad_output->Dims()[3], total);
  return dx;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_VISION_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_VISION_KERNEL(ReLUForward)
REGISTER_CUDA_VISION_KERNEL(ReLUBackward)
REGISTER_CUDA_VISION_KERNEL(ReLU6Forward)
REGISTER_CUDA_VISION_KERNEL(ReLU6Backward)
REGISTER_CUDA_VISION_KERNEL(Conv2dForward)
REGISTER_CUDA_VISION_KERNEL(Conv2dBackward)
REGISTER_CUDA_VISION_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_VISION_KERNEL(BatchNorm2dBackward)
REGISTER_CUDA_VISION_KERNEL(MaxPool2dForward)
REGISTER_CUDA_VISION_KERNEL(MaxPool2dBackward)
REGISTER_CUDA_VISION_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CUDA_VISION_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CUDA_VISION_KERNEL
