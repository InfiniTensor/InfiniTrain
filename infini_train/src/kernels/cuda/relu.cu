#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

template <typename T>
struct Vec128 {
  static constexpr int kElems = 16 / sizeof(T);
  union Storage {
    uint4 raw;
    T vals[kElems];
  };
};

template <typename T>
__global__ void ReLUForwardVecKernel(const T *__restrict__ input,
                                     T *__restrict__ output, size_t numel) {
  constexpr int kElems = Vec128<T>::kElems;
  const size_t n_vec = numel / kElems;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4 *in_v = reinterpret_cast<const uint4 *>(input);
  uint4 *out_v = reinterpret_cast<uint4 *>(output);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n_vec; idx += stride) {
    typename Vec128<T>::Storage st;
    st.raw = in_v[idx];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const float x = common::cuda::Cast<float>(st.vals[i]);
      st.vals[i] = common::cuda::Cast<T>(x > 0.0f ? x : 0.0f);
    }
    out_v[idx] = st.raw;
  }
  const size_t tail_start = n_vec * kElems;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < numel; idx += stride) {
    const float x = common::cuda::Cast<float>(input[idx]);
    output[idx] = common::cuda::Cast<T>(x > 0.0f ? x : 0.0f);
  }
}

template <typename T>
__global__ void ReLUForwardKernel(const T *__restrict__ input,
                                  T *__restrict__ output, size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += stride) {
    const float x = common::cuda::Cast<float>(input[idx]);
    output[idx] = common::cuda::Cast<T>(x > 0.0f ? x : 0.0f);
  }
}

template <typename T>
__global__ void ReLUBackwardVecKernel(const T *__restrict__ input,
                                      const T *__restrict__ grad_output,
                                      T *__restrict__ grad_input,
                                      size_t numel) {
  constexpr int kElems = Vec128<T>::kElems;
  const size_t n_vec = numel / kElems;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4 *in_v = reinterpret_cast<const uint4 *>(input);
  const uint4 *go_v = reinterpret_cast<const uint4 *>(grad_output);
  uint4 *gi_v = reinterpret_cast<uint4 *>(grad_input);
  const T zero = common::cuda::Cast<T>(0.0f);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n_vec; idx += stride) {
    typename Vec128<T>::Storage in_st, go_st, gi_st;
    in_st.raw = in_v[idx];
    go_st.raw = go_v[idx];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const float x = common::cuda::Cast<float>(in_st.vals[i]);
      gi_st.vals[i] = x > 0.0f ? go_st.vals[i] : zero;
    }
    gi_v[idx] = gi_st.raw;
  }
  const size_t tail_start = n_vec * kElems;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < numel; idx += stride) {
    const float x = common::cuda::Cast<float>(input[idx]);
    grad_input[idx] = x > 0.0f ? grad_output[idx] : zero;
  }
}

template <typename T>
__global__ void ReLUBackwardKernel(const T *__restrict__ input,
                                   const T *__restrict__ grad_output,
                                   T *__restrict__ grad_input, size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += stride) {
    const float x = common::cuda::Cast<float>(input[idx]);
    grad_input[idx] = x > 0.0f ? grad_output[idx] : common::cuda::Cast<T>(0.0f);
  }
}

template <typename T>
__global__ void ReLU6ForwardVecKernel(const T *__restrict__ input,
                                      T *__restrict__ output, size_t numel) {
  constexpr int kElems = Vec128<T>::kElems;
  const size_t n_vec = numel / kElems;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4 *in_v = reinterpret_cast<const uint4 *>(input);
  uint4 *out_v = reinterpret_cast<uint4 *>(output);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n_vec; idx += stride) {
    typename Vec128<T>::Storage st;
    st.raw = in_v[idx];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const float x = common::cuda::Cast<float>(st.vals[i]);
      const float y = x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x);
      st.vals[i] = common::cuda::Cast<T>(y);
    }
    out_v[idx] = st.raw;
  }
  const size_t tail_start = n_vec * kElems;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < numel; idx += stride) {
    const float x = common::cuda::Cast<float>(input[idx]);
    const float y = x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x);
    output[idx] = common::cuda::Cast<T>(y);
  }
}

template <typename T>
__global__ void ReLU6ForwardKernel(const T *__restrict__ input,
                                   T *__restrict__ output, size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += stride) {
    const float x = common::cuda::Cast<float>(input[idx]);
    const float y = x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x);
    output[idx] = common::cuda::Cast<T>(y);
  }
}

template <typename T>
__global__ void ReLU6BackwardVecKernel(const T *__restrict__ input,
                                       const T *__restrict__ grad_output,
                                       T *__restrict__ grad_input,
                                       size_t numel) {
  constexpr int kElems = Vec128<T>::kElems;
  const size_t n_vec = numel / kElems;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4 *in_v = reinterpret_cast<const uint4 *>(input);
  const uint4 *go_v = reinterpret_cast<const uint4 *>(grad_output);
  uint4 *gi_v = reinterpret_cast<uint4 *>(grad_input);
  const T zero = common::cuda::Cast<T>(0.0f);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n_vec; idx += stride) {
    typename Vec128<T>::Storage in_st, go_st, gi_st;
    in_st.raw = in_v[idx];
    go_st.raw = go_v[idx];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const float x = common::cuda::Cast<float>(in_st.vals[i]);
      gi_st.vals[i] = (x > 0.0f && x < 6.0f) ? go_st.vals[i] : zero;
    }
    gi_v[idx] = gi_st.raw;
  }
  const size_t tail_start = n_vec * kElems;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < numel; idx += stride) {
    const float x = common::cuda::Cast<float>(input[idx]);
    grad_input[idx] = (x > 0.0f && x < 6.0f) ? grad_output[idx] : zero;
  }
}

template <typename T>
__global__ void ReLU6BackwardKernel(const T *__restrict__ input,
                                    const T *__restrict__ grad_output,
                                    T *__restrict__ grad_input, size_t numel) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += stride) {
    const float x = common::cuda::Cast<float>(input[idx]);
    grad_input[idx] =
        (x > 0.0f && x < 6.0f) ? grad_output[idx] : common::cuda::Cast<T>(0.0f);
  }
}

cudaStream_t GetCudaStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}

}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const size_t numel = input->NumElements();
  if (numel == 0) {
    return output;
  }
  constexpr int kThreads = 256;
  const auto stream = GetCudaStream(input->GetDevice());
  const bool aligned =
      (reinterpret_cast<uintptr_t>(input->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(output->DataPtr()) % 16 == 0);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (aligned && numel >= static_cast<size_t>(Vec128<T>::kElems)) {
          const size_t n_vec =
              (numel + Vec128<T>::kElems - 1) / Vec128<T>::kElems;
          const int blocks = static_cast<int>(
              std::min<size_t>((n_vec + kThreads - 1) / kThreads, 65535));
          ReLUForwardVecKernel<<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        } else {
          const int blocks = static_cast<int>(
              std::min<size_t>((numel + kThreads - 1) / kThreads, 65535));
          ReLUForwardKernel<<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        }
      },
      "CUDA ReLUForward");
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto go =
      (grad_output->Dtype() == input->Dtype())
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                             input->GetDevice());
  const size_t numel = input->NumElements();
  if (numel == 0) {
    return grad_input;
  }
  constexpr int kThreads = 256;
  const auto stream = GetCudaStream(input->GetDevice());
  const bool aligned =
      (reinterpret_cast<uintptr_t>(input->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(go->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(grad_input->DataPtr()) % 16 == 0);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (aligned && numel >= static_cast<size_t>(Vec128<T>::kElems)) {
          const size_t n_vec =
              (numel + Vec128<T>::kElems - 1) / Vec128<T>::kElems;
          const int blocks = static_cast<int>(
              std::min<size_t>((n_vec + kThreads - 1) / kThreads, 65535));
          ReLUBackwardVecKernel<<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(go->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), numel);
        } else {
          const int blocks = static_cast<int>(
              std::min<size_t>((numel + kThreads - 1) / kThreads, 65535));
          ReLUBackwardKernel<<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(go->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), numel);
        }
      },
      "CUDA ReLUBackward");
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const size_t numel = input->NumElements();
  if (numel == 0) {
    return output;
  }
  constexpr int kThreads = 256;
  const auto stream = GetCudaStream(input->GetDevice());
  const bool aligned =
      (reinterpret_cast<uintptr_t>(input->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(output->DataPtr()) % 16 == 0);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (aligned && numel >= static_cast<size_t>(Vec128<T>::kElems)) {
          const size_t n_vec =
              (numel + Vec128<T>::kElems - 1) / Vec128<T>::kElems;
          const int blocks = static_cast<int>(
              std::min<size_t>((n_vec + kThreads - 1) / kThreads, 65535));
          ReLU6ForwardVecKernel<<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        } else {
          const int blocks = static_cast<int>(
              std::min<size_t>((numel + kThreads - 1) / kThreads, 65535));
          ReLU6ForwardKernel<<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), numel);
        }
      },
      "CUDA ReLU6Forward");
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto go =
      (grad_output->Dtype() == input->Dtype())
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                             input->GetDevice());
  const size_t numel = input->NumElements();
  if (numel == 0) {
    return grad_input;
  }
  constexpr int kThreads = 256;
  const auto stream = GetCudaStream(input->GetDevice());
  const bool aligned =
      (reinterpret_cast<uintptr_t>(input->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(go->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(grad_input->DataPtr()) % 16 == 0);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (aligned && numel >= static_cast<size_t>(Vec128<T>::kElems)) {
          const size_t n_vec =
              (numel + Vec128<T>::kElems - 1) / Vec128<T>::kElems;
          const int blocks = static_cast<int>(
              std::min<size_t>((n_vec + kThreads - 1) / kThreads, 65535));
          ReLU6BackwardVecKernel<<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(go->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), numel);
        } else {
          const int blocks = static_cast<int>(
              std::min<size_t>((numel + kThreads - 1) / kThreads, 65535));
          ReLU6BackwardKernel<<<blocks, kThreads, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(go->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), numel);
        }
      },
      "CUDA ReLU6Backward");
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_RELU_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_RELU_KERNEL(ReLUForward)
REGISTER_CUDA_RELU_KERNEL(ReLUBackward)
REGISTER_CUDA_RELU_KERNEL(ReLU6Forward)
REGISTER_CUDA_RELU_KERNEL(ReLU6Backward)

#undef REGISTER_CUDA_RELU_KERNEL
