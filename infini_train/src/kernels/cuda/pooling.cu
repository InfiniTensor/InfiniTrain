#include "infini_train/include/autograd/pooling.h"

#include <algorithm>
#include <cmath>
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

int64_t ComputePoolOutDimCuda(int64_t in_dim, int64_t kernel, int64_t stride,
                              int64_t pad, int64_t dilation, bool ceil_mode) {
  const int64_t numer = in_dim + 2 * pad - dilation * (kernel - 1) - 1;
  CHECK_GE(numer, 0) << "Pooling window exceeds padded input size";
  int64_t out_dim =
      ceil_mode ? ((numer + stride - 1) / stride + 1) : (numer / stride + 1);
  if (ceil_mode && (out_dim - 1) * stride >= in_dim + pad) {
    --out_dim;
  }
  CHECK_GT(out_dim, 0);
  return out_dim;
}

__host__ __device__ __forceinline__ int64_t AdaptiveStartIdx(int64_t o,
                                                             int64_t out_sz,
                                                             int64_t in_sz) {
  return (o * in_sz) / out_sz;
}

__host__ __device__ __forceinline__ int64_t AdaptiveEndIdx(int64_t o,
                                                           int64_t out_sz,
                                                           int64_t in_sz) {
  return ((o + 1) * in_sz + out_sz - 1) / out_sz;
}

template <typename T>
__global__ void MaxPool2dForwardKernel(const T *__restrict__ in_ptr,
                                       T *__restrict__ out_ptr,
                                       int64_t *__restrict__ idx_ptr,
                                       int64_t total_out, int64_t in_h,
                                       int64_t in_w, int64_t out_h,
                                       int64_t out_w, Pool2dParams params) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t linear_idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear_idx < total_out; linear_idx += grid_stride) {
    const int64_t plane = linear_idx / out_hw;
    const int64_t rem = linear_idx % out_hw;
    const int64_t oh = rem / out_w;
    const int64_t ow = rem % out_w;

    const T *in_plane = in_ptr + plane * in_hw;
    float max_val = -INFINITY;
    int64_t max_idx = -1;

    for (int64_t kh = 0; kh < params.kernel_h; ++kh) {
      const int64_t ih =
          oh * params.stride_h - params.pad_h + kh * params.dilation_h;
      if (ih < 0 || ih >= in_h) {
        continue;
      }
      for (int64_t kw = 0; kw < params.kernel_w; ++kw) {
        const int64_t iw =
            ow * params.stride_w - params.pad_w + kw * params.dilation_w;
        if (iw < 0 || iw >= in_w) {
          continue;
        }
        const int64_t cur_idx = ih * in_w + iw;
        const float val = common::cuda::Cast<float>(in_plane[cur_idx]);
        if (val > max_val || max_idx < 0) {
          max_val = val;
          max_idx = cur_idx;
        }
      }
    }
    out_ptr[linear_idx] = common::cuda::Cast<T>(max_val);
    idx_ptr[linear_idx] = max_idx;
  }
}

template <typename T>
__global__ void MaxPool2dBackwardKernel(const T *__restrict__ go_ptr,
                                        const int64_t *__restrict__ idx_ptr,
                                        T *__restrict__ gi_ptr,
                                        int64_t total_in, int64_t in_h,
                                        int64_t in_w, int64_t out_h,
                                        int64_t out_w, Pool2dParams params) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t eff_kh = (params.kernel_h - 1) * params.dilation_h + 1;
  const int64_t eff_kw = (params.kernel_w - 1) * params.dilation_w + 1;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t linear_idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear_idx < total_in; linear_idx += grid_stride) {
    const int64_t plane = linear_idx / in_hw;
    const int64_t target_idx = linear_idx % in_hw;
    const int64_t ih = target_idx / in_w;
    const int64_t iw = target_idx % in_w;

    const int64_t oh_start =
        (ih + params.pad_h < eff_kh)
            ? 0
            : ((ih + params.pad_h - eff_kh) / params.stride_h + 1);
    const int64_t oh_cand = (ih + params.pad_h) / params.stride_h + 1;
    const int64_t oh_end = oh_cand < out_h ? oh_cand : out_h;
    const int64_t ow_start =
        (iw + params.pad_w < eff_kw)
            ? 0
            : ((iw + params.pad_w - eff_kw) / params.stride_w + 1);
    const int64_t ow_cand = (iw + params.pad_w) / params.stride_w + 1;
    const int64_t ow_end = ow_cand < out_w ? ow_cand : out_w;

    const T *go_plane = go_ptr + plane * out_hw;
    const int64_t *idx_plane = idx_ptr + plane * out_hw;

    float sum = 0.0f;
    for (int64_t oh = oh_start; oh < oh_end; ++oh) {
      for (int64_t ow = ow_start; ow < ow_end; ++ow) {
        const int64_t out_offset = oh * out_w + ow;
        if (idx_plane[out_offset] == target_idx) {
          sum += common::cuda::Cast<float>(go_plane[out_offset]);
        }
      }
    }
    gi_ptr[linear_idx] = common::cuda::Cast<T>(sum);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void AdaptiveAvgPool2d1x1BlockKernel(const T *__restrict__ in_ptr,
                                                T *__restrict__ out_ptr,
                                                int64_t nc, int64_t in_hw) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const float inv_area = 1.0f / static_cast<float>(in_hw);
  for (int64_t plane = blockIdx.x; plane < nc; plane += gridDim.x) {
    const T *in_plane = in_ptr + plane * in_hw;
    float local_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < in_hw; i += BLOCK_SIZE) {
      local_sum += common::cuda::Cast<float>(in_plane[i]);
    }
    const float total = BlockReduce(temp_storage).Sum(local_sum);
    if (threadIdx.x == 0) {
      out_ptr[plane] = common::cuda::Cast<T>(total * inv_area);
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void AdaptiveAvgPool2dForwardKernel(const T *__restrict__ in_ptr,
                                               T *__restrict__ out_ptr,
                                               int64_t total_out, int64_t in_h,
                                               int64_t in_w, int64_t out_h,
                                               int64_t out_w) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t linear_idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear_idx < total_out; linear_idx += grid_stride) {
    const int64_t plane = linear_idx / out_hw;
    const int64_t rem = linear_idx % out_hw;
    const int64_t oh = rem / out_w;
    const int64_t ow = rem % out_w;

    const int64_t ih0 = AdaptiveStartIdx(oh, out_h, in_h);
    const int64_t ih1 = AdaptiveEndIdx(oh, out_h, in_h);
    const int64_t iw0 = AdaptiveStartIdx(ow, out_w, in_w);
    const int64_t iw1 = AdaptiveEndIdx(ow, out_w, in_w);

    const T *in_plane = in_ptr + plane * in_hw;
    float acc = 0.0f;
    for (int64_t ih = ih0; ih < ih1; ++ih) {
      for (int64_t iw = iw0; iw < iw1; ++iw) {
        acc += common::cuda::Cast<float>(in_plane[ih * in_w + iw]);
      }
    }
    const float inv_area = 1.0f / static_cast<float>((ih1 - ih0) * (iw1 - iw0));
    out_ptr[linear_idx] = common::cuda::Cast<T>(acc * inv_area);
  }
}

template <typename T>
__global__ void AdaptiveAvgPool2d1x1BackwardKernel(const T *__restrict__ go_ptr,
                                                   T *__restrict__ gi_ptr,
                                                   int64_t total_in,
                                                   int64_t in_hw,
                                                   float inv_area) {
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_in; idx += grid_stride) {
    const int64_t plane = idx / in_hw;
    const float dy = common::cuda::Cast<float>(go_ptr[plane]);
    gi_ptr[idx] = common::cuda::Cast<T>(dy * inv_area);
  }
}

template <typename T>
__global__ void AdaptiveAvgPool2dBackwardKernel(const T *__restrict__ go_ptr,
                                                T *__restrict__ gi_ptr,
                                                int64_t total_in, int64_t in_h,
                                                int64_t in_w, int64_t out_h,
                                                int64_t out_w) {
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t linear_idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear_idx < total_in; linear_idx += grid_stride) {
    const int64_t plane = linear_idx / in_hw;
    const int64_t rem = linear_idx % in_hw;
    const int64_t ih = rem / in_w;
    const int64_t iw = rem % in_w;

    const int64_t oh0 = AdaptiveStartIdx(ih, in_h, out_h);
    const int64_t oh1 = AdaptiveEndIdx(ih, in_h, out_h);
    const int64_t ow0 = AdaptiveStartIdx(iw, in_w, out_w);
    const int64_t ow1 = AdaptiveEndIdx(iw, in_w, out_w);

    const T *go_plane = go_ptr + plane * out_hw;
    float acc = 0.0f;
    for (int64_t oh = oh0; oh < oh1; ++oh) {
      const int64_t kh =
          AdaptiveEndIdx(oh, out_h, in_h) - AdaptiveStartIdx(oh, out_h, in_h);
      for (int64_t ow = ow0; ow < ow1; ++ow) {
        const int64_t kw =
            AdaptiveEndIdx(ow, out_w, in_w) - AdaptiveStartIdx(ow, out_w, in_w);
        const float dy = common::cuda::Cast<float>(go_plane[oh * out_w + ow]);
        acc += dy / static_cast<float>(kh * kw);
      }
    }
    gi_ptr[linear_idx] = common::cuda::Cast<T>(acc);
  }
}

}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, Pool2dParams params) {
  const auto &in_dims = input->Dims();
  CHECK_EQ(in_dims.size(), 4);
  const int64_t n_batch = in_dims[0];
  const int64_t channels = in_dims[1];
  const int64_t in_h = in_dims[2];
  const int64_t in_w = in_dims[3];

  const int64_t out_h =
      ComputePoolOutDimCuda(in_h, params.kernel_h, params.stride_h,
                            params.pad_h, params.dilation_h, params.ceil_mode);
  const int64_t out_w =
      ComputePoolOutDimCuda(in_w, params.kernel_w, params.stride_w,
                            params.pad_w, params.dilation_w, params.ceil_mode);

  const std::vector<int64_t> out_dims = {n_batch, channels, out_h, out_w};
  auto output =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());
  auto indices =
      std::make_shared<Tensor>(out_dims, DataType::kINT64, input->GetDevice());

  const int64_t total_out = static_cast<int64_t>(output->NumElements());
  if (total_out == 0) {
    return {output, indices};
  }

  auto device = input->GetDevice();
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const int block = 256;
  const int grid =
      static_cast<int>(std::min<int64_t>(CEIL_DIV(total_out, block), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        MaxPool2dForwardKernel<T><<<grid, block, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<int64_t *>(indices->DataPtr()), total_out, in_h, in_w,
            out_h, out_w, params);
      },
      "CUDA MaxPool2dForward");

  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims, Pool2dParams params) {
  CHECK_EQ(input_dims.size(), 4);
  CHECK_EQ(grad_output->Dims().size(), 4);
  CHECK_EQ(static_cast<int>(indices->Dtype()),
           static_cast<int>(DataType::kINT64));

  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];
  const int64_t out_h = grad_output->Dims()[2];
  const int64_t out_w = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const int64_t total_in = static_cast<int64_t>(grad_input->NumElements());
  if (total_in == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const int block = 256;
  const int grid =
      static_cast<int>(std::min<int64_t>(CEIL_DIV(total_in, block), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        MaxPool2dBackwardKernel<T><<<grid, block, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<const int64_t *>(indices->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), total_in, in_h, in_w,
            out_h, out_w, params);
      },
      "CUDA MaxPool2dBackward");

  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t output_h, int64_t output_w) {
  const auto &in_dims = input->Dims();
  CHECK_EQ(in_dims.size(), 4);
  const int64_t n_batch = in_dims[0];
  const int64_t channels = in_dims[1];
  const int64_t in_h = in_dims[2];
  const int64_t in_w = in_dims[3];

  const std::vector<int64_t> out_dims = {n_batch, channels, output_h, output_w};
  auto output =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());
  const int64_t total_out = static_cast<int64_t>(output->NumElements());
  if (total_out == 0) {
    return output;
  }

  auto device = input->GetDevice();
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
        const int64_t in_hw = in_h * in_w;
        if (output_h == 1 && output_w == 1 && in_hw >= 64) {
          const int64_t nc = n_batch * channels;
          const int grid = static_cast<int>(std::min<int64_t>(nc, 65535));
          AdaptiveAvgPool2d1x1BlockKernel<256, T>
              <<<grid, 256, 0, stream>>>(in_ptr, out_ptr, nc, in_hw);
        } else {
          const int block = 256;
          const int grid = static_cast<int>(
              std::min<int64_t>(CEIL_DIV(total_out, block), 65535));
          AdaptiveAvgPool2dForwardKernel<T><<<grid, block, 0, stream>>>(
              in_ptr, out_ptr, total_out, in_h, in_w, output_h, output_w);
        }
      },
      "CUDA AdaptiveAvgPool2dForward");

  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t output_h,
    int64_t output_w) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const int64_t total_in = static_cast<int64_t>(grad_input->NumElements());
  if (total_in == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const int block = 256;
  const int grid =
      static_cast<int>(std::min<int64_t>(CEIL_DIV(total_in, block), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        const T *go_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        const int64_t in_hw = in_h * in_w;
        if (output_h == 1 && output_w == 1) {
          const float inv_area = 1.0f / static_cast<float>(in_hw);
          AdaptiveAvgPool2d1x1BackwardKernel<T><<<grid, block, 0, stream>>>(
              go_ptr, gi_ptr, total_in, in_hw, inv_area);
        } else {
          AdaptiveAvgPool2dBackwardKernel<T><<<grid, block, 0, stream>>>(
              go_ptr, gi_ptr, total_in, in_h, in_w, output_h, output_w);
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
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CUDA_POOLING_KERNEL
