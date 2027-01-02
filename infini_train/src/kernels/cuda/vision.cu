// CUDA kernels for the vision MVP ops (ReLU / ReLU6 / MaxPool2d).
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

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
cudaStream_t CurrentStream(const Device &device) {
  auto *stream = dynamic_cast<core::cuda::CudaStream *>(
      core::GetDeviceGuardImpl(device.type())->GetStream(device));
  CHECK_NE(stream, nullptr);
  return stream->cuda_stream();
}

template <typename F>
__global__ void UnaryKernel(const float *__restrict__ input,
                            float *__restrict__ output, int64_t numel, F op) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) {
    return;
  }
  output[idx] = op(input[idx]);
}

template <typename T, typename F>
__global__ void UnaryKernelLowPrecision(const T *__restrict__ input,
                                        T *__restrict__ output, int64_t numel,
                                        F op) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) {
    return;
  }
  const float value = common::cuda::Cast<float>(input[idx]);
  output[idx] = common::cuda::Cast<T>(op(value));
}

// Vectorized variant: one thread handles four contiguous elements, which
// roughly halves the number of memory transactions for bandwidth-bound
// activations. Only used when both pointers are 16-byte aligned.
template <typename F>
__global__ void UnaryKernelVec4(const float *__restrict__ input,
                                float *__restrict__ output, int64_t numel,
                                F op) {
  const int64_t base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (base + 3 < numel) {
    float4 v = *reinterpret_cast<const float4 *>(input + base);
    v.x = op(v.x);
    v.y = op(v.y);
    v.z = op(v.z);
    v.w = op(v.w);
    *reinterpret_cast<float4 *>(output + base) = v;
    return;
  }
  for (int64_t idx = base; idx < numel; ++idx) {
    output[idx] = op(input[idx]);
  }
}

struct ReluOp {
  __device__ float operator()(float x) const { return x > 0.0f ? x : 0.0f; }
};
struct Relu6Op {
  __device__ float operator()(float x) const {
    return fminf(6.0f, fmaxf(0.0f, x));
  }
};

template <typename F>
__global__ void BinaryKernel(const float *__restrict__ a,
                             const float *__restrict__ b,
                             float *__restrict__ output, int64_t numel, F op) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) {
    return;
  }
  output[idx] = op(a[idx], b[idx]);
}

template <typename T, typename F>
__global__ void BinaryKernelLowPrecision(const T *__restrict__ grad_output,
                                         const T *__restrict__ input,
                                         T *__restrict__ grad_input,
                                         int64_t numel, F op) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) {
    return;
  }
  const float dy = common::cuda::Cast<float>(grad_output[idx]);
  const float x = common::cuda::Cast<float>(input[idx]);
  grad_input[idx] = common::cuda::Cast<T>(op(dy, x));
}

template <typename F>
__global__ void BinaryKernelVec4(const float *__restrict__ a,
                                 const float *__restrict__ b,
                                 float *__restrict__ output, int64_t numel,
                                 F op) {
  const int64_t base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (base + 3 < numel) {
    const float4 va = *reinterpret_cast<const float4 *>(a + base);
    const float4 vb = *reinterpret_cast<const float4 *>(b + base);
    float4 v;
    v.x = op(va.x, vb.x);
    v.y = op(va.y, vb.y);
    v.z = op(va.z, vb.z);
    v.w = op(va.w, vb.w);
    *reinterpret_cast<float4 *>(output + base) = v;
    return;
  }
  for (int64_t idx = base; idx < numel; ++idx) {
    output[idx] = op(a[idx], b[idx]);
  }
}

struct ReluBackwardOp {
  __device__ float operator()(float dy, float x) const {
    return x > 0.0f ? dy : 0.0f;
  }
};
struct Relu6BackwardOp {
  __device__ float operator()(float dy, float x) const {
    return x > 0.0f && x < 6.0f ? dy : 0.0f;
  }
};

namespace {
bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 0xF) == 0;
}
}  // namespace

template <typename F>
std::shared_ptr<Tensor> BackwardOp(const std::shared_ptr<Tensor> &grad_output,
                                   const std::shared_ptr<Tensor> &input, F op) {
  const auto dtype = input->Dtype();
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  const int64_t numel = input->NumElements();
  auto stream = CurrentStream(input->GetDevice());
  auto grad_casted = grad_output->Dtype() == dtype
                         ? grad_output
                         : std::make_shared<Tensor>(grad_output->To(dtype));
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if constexpr (std::is_same_v<T, float>) {
          const auto *dy = static_cast<const float *>(grad_casted->DataPtr());
          const auto *x = static_cast<const float *>(input->DataPtr());
          auto *dx = static_cast<float *>(grad_input->DataPtr());
          if (IsAligned16(dy) && IsAligned16(x) && IsAligned16(dx)) {
            BinaryKernelVec4<<<(numel + 1023) / 1024, 256, 0, stream>>>(
                dy, x, dx, numel, op);
          } else {
            BinaryKernel<<<(numel + 255) / 256, 256, 0, stream>>>(dy, x, dx,
                                                                  numel, op);
          }
        } else {
          BinaryKernelLowPrecision<T><<<(numel + 255) / 256, 256, 0, stream>>>(
              static_cast<const T *>(grad_casted->DataPtr()),
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), numel, op);
        }
      },
      "CUDA vision backward activation");
  return grad_input;
}

template <typename F>
std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     F op) {
  const auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  const int64_t numel = input->NumElements();
  auto stream = CurrentStream(input->GetDevice());
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if constexpr (std::is_same_v<T, float>) {
          const auto *x = static_cast<const float *>(input->DataPtr());
          auto *y = static_cast<float *>(output->DataPtr());
          if (IsAligned16(x) && IsAligned16(y)) {
            UnaryKernelVec4<<<(numel + 1023) / 1024, 256, 0, stream>>>(
                x, y, numel, op);
          } else {
            UnaryKernel<<<(numel + 255) / 256, 256, 0, stream>>>(x, y, numel,
                                                                 op);
          }
        } else {
          UnaryKernelLowPrecision<T><<<(numel + 255) / 256, 256, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel, op);
        }
      },
      "CUDA vision forward activation");
  return output;
}

__global__ void MaxPool2x2Stride2Forward(const float2 *__restrict__ input,
                                         float *__restrict__ output,
                                         int64_t *__restrict__ indices,
                                         int width, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const int half_width = width / 2;
  const int row_offset = i + (i / half_width) * half_width;
  const float2 top = input[row_offset];
  const float2 bottom = input[row_offset + half_width];
  float best = top.x;
  int index = 2 * row_offset;
  if (top.y > best) {
    best = top.y;
    ++index;
  }
  if (bottom.x > best) {
    best = bottom.x;
    index = 2 * row_offset + width;
  }
  if (bottom.y > best) {
    best = bottom.y;
    index = 2 * row_offset + width + 1;
  }
  output[i] = best;
  indices[i] = index;
}

template <typename T>
__global__ void MaxPool2dForwardKernel(const T *__restrict__ input,
                                       T *__restrict__ output,
                                       int64_t *__restrict__ indices, int64_t n,
                                       int64_t c, int64_t h, int64_t w,
                                       int64_t oh, int64_t ow, int64_t k,
                                       int64_t stride, int64_t padding) {
  const int64_t pos = blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = n * c * oh * ow;
  if (pos >= total) {
    return;
  }
  const int64_t spatial = oh * ow;
  const int64_t oh_idx = (pos % spatial) / ow;
  const int64_t ow_idx = pos % ow;
  const int64_t channel = (pos / spatial) % c;
  const int64_t batch = pos / (spatial * c);
  const T *plane = input + (batch * c + channel) * h * w;

  float best = -std::numeric_limits<float>::infinity();
  int64_t best_idx = -1;
  for (int64_t r = 0; r < k; ++r) {
    const int64_t ih = oh_idx * stride - padding + r;
    if (ih < 0 || ih >= h) {
      continue;
    }
    for (int64_t q = 0; q < k; ++q) {
      const int64_t iw = ow_idx * stride - padding + q;
      if (iw < 0 || iw >= w) {
        continue;
      }
      const float value = common::cuda::Cast<float>(plane[ih * w + iw]);
      if (best_idx < 0 || value > best) {
        best = value;
        best_idx = (batch * c + channel) * h * w + ih * w + iw;
      }
    }
  }
  output[pos] = common::cuda::Cast<T>(best);
  indices[pos] = best_idx;
}

template <typename T>
__global__ void MaxPool2dBackwardKernel(const T *__restrict__ grad_output,
                                        const int64_t *__restrict__ indices,
                                        float *__restrict__ grad_input,
                                        int64_t numel) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numel) {
    return;
  }
  const int64_t target = indices[idx];
  if (target < 0) {
    return;
  }
  atomicAdd(grad_input + target, common::cuda::Cast<float>(grad_output[idx]));
}
}  // namespace

std::shared_ptr<Tensor> ReluForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, ReluOp{});
}

std::shared_ptr<Tensor> ReluBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &input) {
  return BackwardOp(grad_output, input, ReluBackwardOp{});
}

std::shared_ptr<Tensor> Relu6Forward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, Relu6Op{});
}

std::shared_ptr<Tensor> Relu6Backward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return BackwardOp(grad_output, input, Relu6BackwardOp{});
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel, int64_t stride,
    int64_t padding) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t n = dims[0], c = dims[1], h = dims[2], w = dims[3];
  const int64_t oh = (h + 2 * padding - kernel) / stride + 1;
  const int64_t ow = (w + 2 * padding - kernel) / stride + 1;
  CHECK_GT(oh, 0);
  CHECK_GT(ow, 0);
  const auto dtype = input->Dtype();
  const std::vector<int64_t> out_dims = {n, c, oh, ow};
  auto output = std::make_shared<Tensor>(out_dims, dtype, input->GetDevice());
  auto indices =
      std::make_shared<Tensor>(out_dims, DataType::kINT64, input->GetDevice());
  const int64_t total = n * c * oh * ow;
  const auto stream = CurrentStream(input->GetDevice());
  if (dtype == DataType::kFLOAT32 && kernel == 2 && stride == 2 &&
      padding == 0 && h % 2 == 0 && w % 2 == 0 &&
      input->NumElements() <= std::numeric_limits<int>::max() &&
      reinterpret_cast<uintptr_t>(input->DataPtr()) % alignof(float2) == 0) {
    MaxPool2x2Stride2Forward<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const float2 *>(input->DataPtr()),
        static_cast<float *>(output->DataPtr()),
        static_cast<int64_t *>(indices->DataPtr()), static_cast<int>(w),
        static_cast<int>(total));
  } else {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          MaxPool2dForwardKernel<T><<<(total + 255) / 256, 256, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()),
              static_cast<int64_t *>(indices->DataPtr()), n, c, h, w, oh, ow,
              kernel, stride, padding);
        },
        "CUDA MaxPool2dForward");
  }
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims, int64_t kernel) {
  const auto dtype = grad_output->Dtype();
  auto grad_input_fp32 = std::make_shared<Tensor>(
      input_dims, DataType::kFLOAT32, grad_output->GetDevice());
  grad_input_fp32->Fill(0.0f);
  const int64_t numel = grad_output->NumElements();
  const auto stream = CurrentStream(grad_output->GetDevice());
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        MaxPool2dBackwardKernel<T><<<(numel + 255) / 256, 256, 0, stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<const int64_t *>(indices->DataPtr()),
            static_cast<float *>(grad_input_fp32->DataPtr()), numel);
      },
      "CUDA MaxPool2dBackward");
  if (dtype == DataType::kFLOAT32) {
    return grad_input_fp32;
  }
  return std::make_shared<Tensor>(grad_input_fp32->To(dtype));
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_VISION_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_VISION_KERNEL(ReluForward);
REGISTER_CUDA_VISION_KERNEL(ReluBackward);
REGISTER_CUDA_VISION_KERNEL(Relu6Forward);
REGISTER_CUDA_VISION_KERNEL(Relu6Backward);
REGISTER_CUDA_VISION_KERNEL(MaxPool2dForward);
REGISTER_CUDA_VISION_KERNEL(MaxPool2dBackward);

#undef REGISTER_CUDA_VISION_KERNEL
