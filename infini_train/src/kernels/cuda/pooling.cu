#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
__device__ __forceinline__ int64_t MinI64(int64_t a, int64_t b) {
  return a < b ? a : b;
}

__device__ __forceinline__ int64_t MaxI64(int64_t a, int64_t b) {
  return a > b ? a : b;
}

int64_t ComputePoolOutputDim(int64_t in_size, int64_t kernel_size,
                             int64_t stride, int64_t padding, int64_t dilation,
                             bool ceil_mode) {
  const int64_t effective_k = dilation * (kernel_size - 1) + 1;
  const int64_t num = in_size + 2 * padding - effective_k;
  int64_t out_size = 0;
  if (ceil_mode) {
    out_size =
        (num >= 0) ? ((num + stride - 1) / stride + 1) : (num / stride + 1);
    if ((out_size - 1) * stride >= in_size + padding) {
      --out_size;
    }
  } else {
    CHECK_GE(num, 0) << "Pool output size would be negative";
    out_size = num / stride + 1;
  }
  CHECK_GT(out_size, 0) << "Pool output size must be positive";
  return out_size;
}

template <typename T>
__global__ void MaxPool2dForwardKernel(
    const T *__restrict__ in_ptr, T *__restrict__ out_ptr,
    int64_t *__restrict__ idx_ptr, int64_t N, int64_t C, int64_t H_in,
    int64_t W_in, int64_t H_out, int64_t W_out, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW) {
  const int64_t HW_out = H_out * W_out;
  const int64_t total = N * C * HW_out;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t ow = idx % W_out;
    const int64_t oh = (idx / W_out) % H_out;
    const int64_t nc = idx / HW_out;
    const T *x_nc = in_ptr + nc * H_in * W_in;

    float max_val = -INFINITY;
    int64_t max_idx = -1;
    const int64_t h_start = oh * sH - pH;
    const int64_t w_start = ow * sW - pW;
    for (int64_t kh = 0; kh < kH; ++kh) {
      const int64_t ih = h_start + kh * dH;
      if (ih < 0 || ih >= H_in) {
        continue;
      }
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t iw = w_start + kw * dW;
        if (iw < 0 || iw >= W_in) {
          continue;
        }
        const int64_t flat_hw = ih * W_in + iw;
        const float val = common::cuda::Cast<float>(x_nc[flat_hw]);
        if (max_idx == -1 || val > max_val) {
          max_val = val;
          max_idx = flat_hw;
        }
      }
    }
    out_ptr[idx] = common::cuda::Cast<T>(max_val);
    idx_ptr[idx] = max_idx;
  }
}

template <typename T>
__global__ void MaxPool2dBackwardKernel(
    const T *__restrict__ dy_ptr, const int64_t *__restrict__ idx_ptr,
    T *__restrict__ dx_ptr, int64_t N, int64_t C, int64_t H_in, int64_t W_in,
    int64_t H_out, int64_t W_out, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW) {
  const int64_t HW_in = H_in * W_in;
  const int64_t HW_out = H_out * W_out;
  const int64_t total = N * C * HW_in;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t h_span = dH * (kH - 1);
  const int64_t w_span = dW * (kW - 1);

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t flat_hw = idx % HW_in;
    const int64_t iw = flat_hw % W_in;
    const int64_t ih = flat_hw / W_in;
    const int64_t nc = idx / HW_in;

    const T *dy_nc = dy_ptr + nc * HW_out;
    const int64_t *i_nc = idx_ptr + nc * HW_out;

    const int64_t oh_min =
        (ih + pH >= h_span) ? ((ih + pH - h_span + sH - 1) / sH) : 0;
    const int64_t oh_max = MinI64(H_out - 1, (ih + pH) / sH);
    const int64_t ow_min =
        (iw + pW >= w_span) ? ((iw + pW - w_span + sW - 1) / sW) : 0;
    const int64_t ow_max = MinI64(W_out - 1, (iw + pW) / sW);

    float acc = 0.0f;
    for (int64_t oh = oh_min; oh <= oh_max; ++oh) {
      for (int64_t ow = ow_min; ow <= ow_max; ++ow) {
        const int64_t out_hw = oh * W_out + ow;
        if (i_nc[out_hw] == flat_hw) {
          acc += common::cuda::Cast<float>(dy_nc[out_hw]);
        }
      }
    }
    dx_ptr[idx] = common::cuda::Cast<T>(acc);
  }
}

template <typename T>
__global__ void AvgPool2dForwardKernel(const T *__restrict__ in_ptr,
                                       T *__restrict__ out_ptr, int64_t N,
                                       int64_t C, int64_t H_in, int64_t W_in,
                                       int64_t H_out, int64_t W_out, int64_t kH,
                                       int64_t kW, int64_t sH, int64_t sW,
                                       int64_t pH, int64_t pW,
                                       bool count_include_pad) {
  const int64_t HW_out = H_out * W_out;
  const int64_t total = N * C * HW_out;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t ow = idx % W_out;
    const int64_t oh = (idx / W_out) % H_out;
    const int64_t nc = idx / HW_out;
    const T *x_nc = in_ptr + nc * H_in * W_in;

    const int64_t h0_raw = oh * sH - pH;
    const int64_t h1_raw = MinI64(h0_raw + kH, H_in + pH);
    const int64_t h0 = MaxI64(int64_t{0}, h0_raw);
    const int64_t h1 = MinI64(H_in, h1_raw);

    const int64_t w0_raw = ow * sW - pW;
    const int64_t w1_raw = MinI64(w0_raw + kW, W_in + pW);
    const int64_t w0 = MaxI64(int64_t{0}, w0_raw);
    const int64_t w1 = MinI64(W_in, w1_raw);

    const int64_t pool_size = count_include_pad
                                  ? ((h1_raw - h0_raw) * (w1_raw - w0_raw))
                                  : ((h1 - h0) * (w1 - w0));
    float sum = 0.0f;
    for (int64_t ih = h0; ih < h1; ++ih) {
      for (int64_t iw = w0; iw < w1; ++iw) {
        sum += common::cuda::Cast<float>(x_nc[ih * W_in + iw]);
      }
    }
    out_ptr[idx] = common::cuda::Cast<T>(
        pool_size > 0 ? (sum / static_cast<float>(pool_size)) : 0.0f);
  }
}

template <typename T>
__global__ void AvgPool2dBackwardKernel(const T *__restrict__ dy_ptr,
                                        T *__restrict__ dx_ptr, int64_t N,
                                        int64_t C, int64_t H_in, int64_t W_in,
                                        int64_t H_out, int64_t W_out,
                                        int64_t kH, int64_t kW, int64_t sH,
                                        int64_t sW, int64_t pH, int64_t pW,
                                        bool count_include_pad) {
  const int64_t HW_in = H_in * W_in;
  const int64_t HW_out = H_out * W_out;
  const int64_t total = N * C * HW_in;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t flat_hw = idx % HW_in;
    const int64_t iw = flat_hw % W_in;
    const int64_t ih = flat_hw / W_in;
    const int64_t nc = idx / HW_in;
    const T *dy_nc = dy_ptr + nc * HW_out;

    const int64_t oh_min =
        (ih + pH >= kH - 1) ? ((ih + pH - (kH - 1) + sH - 1) / sH) : 0;
    const int64_t oh_max = MinI64(H_out - 1, (ih + pH) / sH);
    const int64_t ow_min =
        (iw + pW >= kW - 1) ? ((iw + pW - (kW - 1) + sW - 1) / sW) : 0;
    const int64_t ow_max = MinI64(W_out - 1, (iw + pW) / sW);

    float acc = 0.0f;
    for (int64_t oh = oh_min; oh <= oh_max; ++oh) {
      const int64_t h0_raw = oh * sH - pH;
      const int64_t h1_raw = MinI64(h0_raw + kH, H_in + pH);
      const int64_t h0 = MaxI64(int64_t{0}, h0_raw);
      const int64_t h1 = MinI64(H_in, h1_raw);
      for (int64_t ow = ow_min; ow <= ow_max; ++ow) {
        const int64_t w0_raw = ow * sW - pW;
        const int64_t w1_raw = MinI64(w0_raw + kW, W_in + pW);
        const int64_t w0 = MaxI64(int64_t{0}, w0_raw);
        const int64_t w1 = MinI64(W_in, w1_raw);
        const int64_t pool_size = count_include_pad
                                      ? ((h1_raw - h0_raw) * (w1_raw - w0_raw))
                                      : ((h1 - h0) * (w1 - w0));
        if (pool_size > 0) {
          acc += common::cuda::Cast<float>(dy_nc[oh * W_out + ow]) /
                 static_cast<float>(pool_size);
        }
      }
    }
    dx_ptr[idx] = common::cuda::Cast<T>(acc);
  }
}

template <typename T>
__global__ void GlobalAvgPool2dSmallHWForwardKernel(
    const T *__restrict__ in_ptr, T *__restrict__ out_ptr, int64_t NC,
    int32_t HW_in) {
  const float inv_hw = 1.0f / static_cast<float>(HW_in);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t nc = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       nc < NC; nc += stride) {
    const T *x_nc = in_ptr + nc * HW_in;
    float sum = 0.0f;
    for (int32_t hw = 0; hw < HW_in; ++hw) {
      sum += common::cuda::Cast<float>(x_nc[hw]);
    }
    out_ptr[nc] = common::cuda::Cast<T>(sum * inv_hw);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void GlobalAvgPool2dForwardKernel(const T *__restrict__ in_ptr,
                                             T *__restrict__ out_ptr,
                                             int64_t NC, int64_t HW_in) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t nc = static_cast<int64_t>(blockIdx.x);
  if (nc >= NC) {
    return;
  }
  const T *x_nc = in_ptr + nc * HW_in;
  float thread_sum = 0.0f;
  for (int64_t hw = threadIdx.x; hw < HW_in; hw += BLOCK_SIZE) {
    thread_sum += common::cuda::Cast<float>(x_nc[hw]);
  }
  const float total_sum = BlockReduce(temp_storage).Sum(thread_sum);
  if (threadIdx.x == 0) {
    out_ptr[nc] = common::cuda::Cast<T>(total_sum / static_cast<float>(HW_in));
  }
}

template <typename T>
__global__ void AdaptiveAvgPool2dForwardKernel(const T *__restrict__ in_ptr,
                                               T *__restrict__ out_ptr,
                                               int64_t N, int64_t C,
                                               int64_t H_in, int64_t W_in,
                                               int64_t out_h, int64_t out_w) {
  const int64_t HW_out = out_h * out_w;
  const int64_t total = N * C * HW_out;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t ow = idx % out_w;
    const int64_t oh = (idx / out_w) % out_h;
    const int64_t nc = idx / HW_out;
    const T *x_nc = in_ptr + nc * H_in * W_in;

    const int64_t h0 = (oh * H_in) / out_h;
    const int64_t h1 = ((oh + 1) * H_in + out_h - 1) / out_h;
    const int64_t w0 = (ow * W_in) / out_w;
    const int64_t w1 = ((ow + 1) * W_in + out_w - 1) / out_w;
    const int64_t count = (h1 - h0) * (w1 - w0);

    float sum = 0.0f;
    for (int64_t ih = h0; ih < h1; ++ih) {
      for (int64_t iw = w0; iw < w1; ++iw) {
        sum += common::cuda::Cast<float>(x_nc[ih * W_in + iw]);
      }
    }
    out_ptr[idx] = common::cuda::Cast<T>(sum / static_cast<float>(count));
  }
}

template <typename T>
__global__ __launch_bounds__(256) void GlobalAvgPool2dBackward16Kernel(
    const T *__restrict__ dy_ptr, T *__restrict__ dx_ptr, int64_t NC) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t nc = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       nc < NC; nc += stride) {
    const T val =
        common::cuda::Cast<T>(common::cuda::Cast<float>(dy_ptr[nc]) * 0.0625f);
    T *dst = dx_ptr + nc * 16;
    if constexpr (sizeof(T) == 4) {
      struct __align__(16) Vec4 { T v[4]; };
      const Vec4 v4{{val, val, val, val}};
      Vec4 *dst4 = reinterpret_cast<Vec4 *>(dst);
      dst4[0] = v4;
      dst4[1] = v4;
      dst4[2] = v4;
      dst4[3] = v4;
    } else if constexpr (sizeof(T) == 2) {
      struct __align__(16) Vec8 { T v[8]; };
      const Vec8 v8{{val, val, val, val, val, val, val, val}};
      Vec8 *dst8 = reinterpret_cast<Vec8 *>(dst);
      dst8[0] = v8;
      dst8[1] = v8;
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        dst[i] = val;
      }
    }
  }
}

template <typename T>
__global__ void GlobalAvgPool2dBackwardKernel(const T *__restrict__ dy_ptr,
                                              T *__restrict__ dx_ptr,
                                              int64_t NC, int64_t HW_in) {
  const int64_t total = NC * HW_in;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const float inv_hw = 1.0f / static_cast<float>(HW_in);

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t nc = idx / HW_in;
    dx_ptr[idx] =
        common::cuda::Cast<T>(common::cuda::Cast<float>(dy_ptr[nc]) * inv_hw);
  }
}

template <typename T>
__global__ void AdaptiveAvgPool2dBackwardKernel(const T *__restrict__ dy_ptr,
                                                T *__restrict__ dx_ptr,
                                                int64_t N, int64_t C,
                                                int64_t H_in, int64_t W_in,
                                                int64_t out_h, int64_t out_w) {
  const int64_t HW_in = H_in * W_in;
  const int64_t HW_out = out_h * out_w;
  const int64_t total = N * C * HW_in;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t flat_hw = idx % HW_in;
    const int64_t iw = flat_hw % W_in;
    const int64_t ih = flat_hw / W_in;
    const int64_t nc = idx / HW_in;
    const T *dy_nc = dy_ptr + nc * HW_out;

    const int64_t oh_min = (ih * out_h) / H_in;
    const int64_t oh_max = ((ih + 1) * out_h - 1) / H_in;
    const int64_t ow_min = (iw * out_w) / W_in;
    const int64_t ow_max = ((iw + 1) * out_w - 1) / W_in;

    float acc = 0.0f;
    for (int64_t oh = oh_min; oh <= oh_max; ++oh) {
      const int64_t h0 = (oh * H_in) / out_h;
      const int64_t h1 = ((oh + 1) * H_in + out_h - 1) / out_h;
      for (int64_t ow = ow_min; ow <= ow_max; ++ow) {
        const int64_t w0 = (ow * W_in) / out_w;
        const int64_t w1 = ((ow + 1) * W_in + out_w - 1) / out_w;
        const int64_t count = (h1 - h0) * (w1 - w0);
        acc += common::cuda::Cast<float>(dy_nc[oh * out_w + ow]) /
               static_cast<float>(count);
      }
    }
    dx_ptr[idx] = common::cuda::Cast<T>(acc);
  }
}
}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW,
    bool ceil_mode) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H_in = dims[2];
  const int64_t W_in = dims[3];

  const int64_t H_out = ComputePoolOutputDim(H_in, kH, sH, pH, dH, ceil_mode);
  const int64_t W_out = ComputePoolOutputDim(W_in, kW, sW, pW, dW, ceil_mode);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, H_out, W_out},
                               input->Dtype(), input->GetDevice());
  auto indices =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, H_out, W_out},
                               DataType::kINT64, input->GetDevice());

  const size_t total = output->NumElements();
  if (total == 0) {
    return {output, indices};
  }

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  const size_t block_size = common::cuda::ChooseBlockSize(total);
  const dim3 block(block_size);
  const dim3 grid(std::min<size_t>(CEIL_DIV(total, block_size), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        MaxPool2dForwardKernel<<<grid, block, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<int64_t *>(indices->DataPtr()), N, C, H_in, W_in, H_out,
            W_out, kH, kW, sH, sW, pH, pW, dH, dW);
      },
      "CUDA MaxPool2dForward");

  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t H_out = grad_output->Dims()[2];
  const int64_t W_out = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const size_t total = grad_input->NumElements();
  if (total == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  const size_t block_size = common::cuda::ChooseBlockSize(total);
  const dim3 block(block_size);
  const dim3 grid(std::min<size_t>(CEIL_DIV(total, block_size), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        MaxPool2dBackwardKernel<<<grid, block, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<const int64_t *>(indices->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), N, C, H_in, W_in, H_out,
            W_out, kH, kW, sH, sW, pH, pW, dH, dW);
      },
      "CUDA MaxPool2dBackward");

  return grad_input;
}

std::shared_ptr<Tensor> AvgPool2dForward(const std::shared_ptr<Tensor> &input,
                                         int64_t kH, int64_t kW, int64_t sH,
                                         int64_t sW, int64_t pH, int64_t pW,
                                         bool ceil_mode,
                                         bool count_include_pad) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H_in = dims[2];
  const int64_t W_in = dims[3];

  const int64_t H_out = ComputePoolOutputDim(H_in, kH, sH, pH, 1, ceil_mode);
  const int64_t W_out = ComputePoolOutputDim(W_in, kW, sW, pW, 1, ceil_mode);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, H_out, W_out},
                               input->Dtype(), input->GetDevice());
  const size_t total = output->NumElements();
  if (total == 0) {
    return output;
  }

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  const size_t block_size = common::cuda::ChooseBlockSize(total);
  const dim3 block(block_size);
  const dim3 grid(std::min<size_t>(CEIL_DIV(total, block_size), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        AvgPool2dForwardKernel<<<grid, block, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), N, C, H_in, W_in, H_out, W_out,
            kH, kW, sH, sW, pH, pW, count_include_pad);
      },
      "CUDA AvgPool2dForward");

  return output;
}

std::shared_ptr<Tensor> AvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW, bool /*ceil_mode*/,
    bool count_include_pad) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t H_out = grad_output->Dims()[2];
  const int64_t W_out = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const size_t total = grad_input->NumElements();
  if (total == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  const size_t block_size = common::cuda::ChooseBlockSize(total);
  const dim3 block(block_size);
  const dim3 grid(std::min<size_t>(CEIL_DIV(total, block_size), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        AvgPool2dBackwardKernel<<<grid, block, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), N, C, H_in, W_in, H_out,
            W_out, kH, kW, sH, sW, pH, pW, count_include_pad);
      },
      "CUDA AvgPool2dBackward");

  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t out_h, int64_t out_w) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H_in = dims[2];
  const int64_t W_in = dims[3];
  CHECK_GT(out_h, 0);
  CHECK_GT(out_w, 0);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, out_h, out_w},
                               input->Dtype(), input->GetDevice());
  const size_t total = output->NumElements();
  if (total == 0) {
    return output;
  }

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (out_h == 1 && out_w == 1) {
          const int64_t NC = N * C;
          const int64_t HW_in = H_in * W_in;
          if (HW_in <= 64) {
            constexpr int kBlockSize = 256;
            const unsigned int grid_x = static_cast<unsigned int>(
                std::min<int64_t>(CEIL_DIV(NC, kBlockSize), 65535));
            GlobalAvgPool2dSmallHWForwardKernel<T>
                <<<grid_x, kBlockSize, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(output->DataPtr()), NC,
                    static_cast<int32_t>(HW_in));
          } else {
            constexpr int kBlockSize = 256;
            GlobalAvgPool2dForwardKernel<kBlockSize, T>
                <<<static_cast<unsigned int>(NC), kBlockSize, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(output->DataPtr()), NC, HW_in);
          }
        } else {
          const size_t block_size = common::cuda::ChooseBlockSize(total);
          const dim3 block(block_size);
          const dim3 grid(std::min<size_t>(CEIL_DIV(total, block_size), 65535));
          AdaptiveAvgPool2dForwardKernel<<<grid, block, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), N, C, H_in, W_in, out_h,
              out_w);
        }
      },
      "CUDA AdaptiveAvgPool2dForward");

  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t out_h = grad_output->Dims()[2];
  const int64_t out_w = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const size_t total = grad_input->NumElements();
  if (total == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  const size_t block_size = common::cuda::ChooseBlockSize(total);
  const dim3 block(block_size);
  const dim3 grid(std::min<size_t>(CEIL_DIV(total, block_size), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        if (out_h == 1 && out_w == 1) {
          const int64_t NC = N * C;
          const int64_t HW_in = H_in * W_in;
          T *dx_ptr = static_cast<T *>(grad_input->DataPtr());
          if (HW_in == 16 &&
              (reinterpret_cast<uintptr_t>(dx_ptr) & 15ULL) == 0ULL) {
            constexpr int kBlockSize = 256;
            const unsigned int grid_x = static_cast<unsigned int>(
                std::min<int64_t>(CEIL_DIV(NC, kBlockSize), 65535));
            GlobalAvgPool2dBackward16Kernel<T>
                <<<grid_x, kBlockSize, 0, cuda_stream>>>(
                    static_cast<const T *>(grad_output->DataPtr()), dx_ptr, NC);
          } else {
            GlobalAvgPool2dBackwardKernel<<<grid, block, 0, cuda_stream>>>(
                static_cast<const T *>(grad_output->DataPtr()), dx_ptr, NC,
                HW_in);
          }
        } else {
          AdaptiveAvgPool2dBackwardKernel<<<grid, block, 0, cuda_stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), N, C, H_in, W_in, out_h,
              out_w);
        }
      },
      "CUDA AdaptiveAvgPool2dBackward");

  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_POOLING_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_POOLING_KERNEL(MaxPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(MaxPool2dBackward)
REGISTER_CUDA_POOLING_KERNEL(AvgPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(AvgPool2dBackward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CUDA_POOLING_KERNEL
