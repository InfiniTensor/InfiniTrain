#include <cstddef>
#include <cstdint>
#include <memory>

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

constexpr int kThreads = 256;

template <typename T, int kVec>
struct alignas(16) VecPack {
  T val[kVec];
};

template <typename T>
__device__ __forceinline__ T ApplyReLUForward(T v) {
  const float x = common::cuda::Cast<float>(v);
  return x > 0.0f ? v : common::cuda::Cast<T>(0.0f);
}

template <typename T>
__device__ __forceinline__ T ApplyReLUBackward(T y_v, T dy_v) {
  const float y = common::cuda::Cast<float>(y_v);
  return y > 0.0f ? dy_v : common::cuda::Cast<T>(0.0f);
}

template <typename T>
__device__ __forceinline__ T ApplyReLU6Forward(T v) {
  const float x = common::cuda::Cast<float>(v);
  const float clamped = x <= 0.0f ? 0.0f : (x >= 6.0f ? 6.0f : x);
  return common::cuda::Cast<T>(clamped);
}

template <typename T>
__device__ __forceinline__ T ApplyReLU6Backward(T x_v, T dy_v) {
  const float x = common::cuda::Cast<float>(x_v);
  return (x > 0.0f && x < 6.0f) ? dy_v : common::cuda::Cast<T>(0.0f);
}

template <typename T>
__global__ void ReLUForwardKernel(const T *__restrict__ input,
                                  T *__restrict__ output, size_t num_elements) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }
  output[idx] = ApplyReLUForward(input[idx]);
}

template <typename T, int kVec>
__global__ void ReLUForwardVecKernel(const T *__restrict__ input,
                                     T *__restrict__ output, size_t num_vecs,
                                     size_t num_elements) {
  const size_t v_idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v_idx < num_vecs) {
    const auto in_pack =
        reinterpret_cast<const VecPack<T, kVec> *>(input)[v_idx];
    VecPack<T, kVec> out_pack;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out_pack.val[i] = ApplyReLUForward(in_pack.val[i]);
    }
    reinterpret_cast<VecPack<T, kVec> *>(output)[v_idx] = out_pack;
  } else {
    const size_t tail_idx = num_vecs * kVec + (v_idx - num_vecs);
    if (tail_idx < num_elements) {
      output[tail_idx] = ApplyReLUForward(input[tail_idx]);
    }
  }
}

template <typename T>
__global__ void ReLUBackwardKernel(const T *__restrict__ output,
                                   const T *__restrict__ grad_output,
                                   T *__restrict__ grad_input,
                                   size_t num_elements) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }
  grad_input[idx] = ApplyReLUBackward(output[idx], grad_output[idx]);
}

template <typename T, int kVec>
__global__ void ReLUBackwardVecKernel(const T *__restrict__ output,
                                      const T *__restrict__ grad_output,
                                      T *__restrict__ grad_input,
                                      size_t num_vecs, size_t num_elements) {
  const size_t v_idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v_idx < num_vecs) {
    const auto y_pack =
        reinterpret_cast<const VecPack<T, kVec> *>(output)[v_idx];
    const auto dy_pack =
        reinterpret_cast<const VecPack<T, kVec> *>(grad_output)[v_idx];
    VecPack<T, kVec> dx_pack;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      dx_pack.val[i] = ApplyReLUBackward(y_pack.val[i], dy_pack.val[i]);
    }
    reinterpret_cast<VecPack<T, kVec> *>(grad_input)[v_idx] = dx_pack;
  } else {
    const size_t tail_idx = num_vecs * kVec + (v_idx - num_vecs);
    if (tail_idx < num_elements) {
      grad_input[tail_idx] =
          ApplyReLUBackward(output[tail_idx], grad_output[tail_idx]);
    }
  }
}

template <typename T>
__global__ void ReLU6ForwardKernel(const T *__restrict__ input,
                                   T *__restrict__ output,
                                   size_t num_elements) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }
  output[idx] = ApplyReLU6Forward(input[idx]);
}

template <typename T, int kVec>
__global__ void ReLU6ForwardVecKernel(const T *__restrict__ input,
                                      T *__restrict__ output, size_t num_vecs,
                                      size_t num_elements) {
  const size_t v_idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v_idx < num_vecs) {
    const auto in_pack =
        reinterpret_cast<const VecPack<T, kVec> *>(input)[v_idx];
    VecPack<T, kVec> out_pack;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      out_pack.val[i] = ApplyReLU6Forward(in_pack.val[i]);
    }
    reinterpret_cast<VecPack<T, kVec> *>(output)[v_idx] = out_pack;
  } else {
    const size_t tail_idx = num_vecs * kVec + (v_idx - num_vecs);
    if (tail_idx < num_elements) {
      output[tail_idx] = ApplyReLU6Forward(input[tail_idx]);
    }
  }
}

template <typename T>
__global__ void ReLU6BackwardKernel(const T *__restrict__ input,
                                    const T *__restrict__ grad_output,
                                    T *__restrict__ grad_input,
                                    size_t num_elements) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }
  grad_input[idx] = ApplyReLU6Backward(input[idx], grad_output[idx]);
}

template <typename T, int kVec>
__global__ void ReLU6BackwardVecKernel(const T *__restrict__ input,
                                       const T *__restrict__ grad_output,
                                       T *__restrict__ grad_input,
                                       size_t num_vecs, size_t num_elements) {
  const size_t v_idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v_idx < num_vecs) {
    const auto x_pack =
        reinterpret_cast<const VecPack<T, kVec> *>(input)[v_idx];
    const auto dy_pack =
        reinterpret_cast<const VecPack<T, kVec> *>(grad_output)[v_idx];
    VecPack<T, kVec> dx_pack;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      dx_pack.val[i] = ApplyReLU6Backward(x_pack.val[i], dy_pack.val[i]);
    }
    reinterpret_cast<VecPack<T, kVec> *>(grad_input)[v_idx] = dx_pack;
  } else {
    const size_t tail_idx = num_vecs * kVec + (v_idx - num_vecs);
    if (tail_idx < num_elements) {
      grad_input[tail_idx] =
          ApplyReLU6Backward(input[tail_idx], grad_output[tail_idx]);
    }
  }
}

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15U) == 0U;
}

}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return output;
  }

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        constexpr int kVec = static_cast<int>(16 / sizeof(T));
        if constexpr (kVec >= 4) {
          if (num_elements >= static_cast<size_t>(kVec) &&
              IsAligned16(input->DataPtr()) && IsAligned16(output->DataPtr())) {
            const size_t num_vecs = num_elements / kVec;
            const size_t tail = num_elements - num_vecs * kVec;
            const int blocks =
                static_cast<int>((num_vecs + tail + kThreads - 1) / kThreads);
            ReLUForwardVecKernel<T, kVec><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(output->DataPtr()), num_vecs, num_elements);
            return;
          }
        }
        const int blocks =
            static_cast<int>((num_elements + kThreads - 1) / kThreads);
        ReLUForwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), num_elements);
      },
      "CUDA ReLUForward");
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto device = output->GetDevice();
  const auto dtype = output->Dtype();
  auto grad_input = std::make_shared<Tensor>(output->Dims(), dtype, device);
  const size_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return grad_input;
  }

  auto grad_out_cast = grad_output->Dtype() == dtype
                           ? grad_output
                           : std::make_shared<Tensor>(grad_output->To(dtype));

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        constexpr int kVec = static_cast<int>(16 / sizeof(T));
        if constexpr (kVec >= 4) {
          if (num_elements >= static_cast<size_t>(kVec) &&
              IsAligned16(output->DataPtr()) &&
              IsAligned16(grad_out_cast->DataPtr()) &&
              IsAligned16(grad_input->DataPtr())) {
            const size_t num_vecs = num_elements / kVec;
            const size_t tail = num_elements - num_vecs * kVec;
            const int blocks =
                static_cast<int>((num_vecs + tail + kThreads - 1) / kThreads);
            ReLUBackwardVecKernel<T, kVec>
                <<<blocks, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(output->DataPtr()),
                    static_cast<const T *>(grad_out_cast->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()), num_vecs,
                    num_elements);
            return;
          }
        }
        const int blocks =
            static_cast<int>((num_elements + kThreads - 1) / kThreads);
        ReLUBackwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(output->DataPtr()),
            static_cast<const T *>(grad_out_cast->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), num_elements);
      },
      "CUDA ReLUBackward");
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return output;
  }

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        constexpr int kVec = static_cast<int>(16 / sizeof(T));
        if constexpr (kVec >= 4) {
          if (num_elements >= static_cast<size_t>(kVec) &&
              IsAligned16(input->DataPtr()) && IsAligned16(output->DataPtr())) {
            const size_t num_vecs = num_elements / kVec;
            const size_t tail = num_elements - num_vecs * kVec;
            const int blocks =
                static_cast<int>((num_vecs + tail + kThreads - 1) / kThreads);
            ReLU6ForwardVecKernel<T, kVec>
                <<<blocks, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<T *>(output->DataPtr()), num_vecs,
                    num_elements);
            return;
          }
        }
        const int blocks =
            static_cast<int>((num_elements + kThreads - 1) / kThreads);
        ReLU6ForwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), num_elements);
      },
      "CUDA ReLU6Forward");
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), dtype, device);
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return grad_input;
  }

  auto grad_out_cast = grad_output->Dtype() == dtype
                           ? grad_output
                           : std::make_shared<Tensor>(grad_output->To(dtype));

  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        constexpr int kVec = static_cast<int>(16 / sizeof(T));
        if constexpr (kVec >= 4) {
          if (num_elements >= static_cast<size_t>(kVec) &&
              IsAligned16(input->DataPtr()) &&
              IsAligned16(grad_out_cast->DataPtr()) &&
              IsAligned16(grad_input->DataPtr())) {
            const size_t num_vecs = num_elements / kVec;
            const size_t tail = num_elements - num_vecs * kVec;
            const int blocks =
                static_cast<int>((num_vecs + tail + kThreads - 1) / kThreads);
            ReLU6BackwardVecKernel<T, kVec>
                <<<blocks, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const T *>(grad_out_cast->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()), num_vecs,
                    num_elements);
            return;
          }
        }
        const int blocks =
            static_cast<int>((num_elements + kThreads - 1) / kThreads);
        ReLU6BackwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<const T *>(grad_out_cast->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), num_elements);
      },
      "CUDA ReLU6Backward");
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACTIVATIONS_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACTIVATIONS_KERNEL(ReLUForward)
REGISTER_CUDA_ACTIVATIONS_KERNEL(ReLUBackward)
REGISTER_CUDA_ACTIVATIONS_KERNEL(ReLU6Forward)
REGISTER_CUDA_ACTIVATIONS_KERNEL(ReLU6Backward)

#undef REGISTER_CUDA_ACTIVATIONS_KERNEL
