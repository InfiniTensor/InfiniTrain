#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kBlockSize = 256;

template <typename T>
__global__ void ReLUForwardKernel(const T *__restrict__ x, T *__restrict__ y,
                                  int64_t numel) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const float v = common::cuda::Cast<float>(x[idx]);
    y[idx] = common::cuda::Cast<T>(v > 0.0f ? v : 0.0f);
  }
}

template <typename T>
__global__ void ReLUBackwardKernel(const T *__restrict__ x,
                                   const T *__restrict__ dy, T *__restrict__ dx,
                                   int64_t numel) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const float v = common::cuda::Cast<float>(x[idx]);
    dx[idx] = v > 0.0f ? dy[idx] : common::cuda::Cast<T>(0.0f);
  }
}

template <typename T>
__global__ void ReLU6ForwardKernel(const T *__restrict__ x, T *__restrict__ y,
                                   int64_t numel) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const float v = common::cuda::Cast<float>(x[idx]);
    const float clamped = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
    y[idx] = common::cuda::Cast<T>(clamped);
  }
}

template <typename T>
__global__ void ReLU6BackwardKernel(const T *__restrict__ x,
                                    const T *__restrict__ dy,
                                    T *__restrict__ dx, int64_t numel) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const float v = common::cuda::Cast<float>(x[idx]);
    dx[idx] = (v > 0.0f && v < 6.0f) ? dy[idx] : common::cuda::Cast<T>(0.0f);
  }
}

cudaStream_t GetCurrentCudaStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}
}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const int64_t numel = static_cast<int64_t>(input->NumElements());
  if (numel == 0) {
    return output;
  }
  const int num_blocks = static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
  const cudaStream_t stream = GetCurrentCudaStream(device);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        ReLUForwardKernel<T><<<num_blocks, kBlockSize, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), numel);
      },
      "CUDA ReLUForward");
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto device = input->GetDevice();
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const int64_t numel = static_cast<int64_t>(input->NumElements());
  if (numel == 0) {
    return grad_input;
  }
  const int num_blocks = static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
  const cudaStream_t stream = GetCurrentCudaStream(device);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        ReLUBackwardKernel<T><<<num_blocks, kBlockSize, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), numel);
      },
      "CUDA ReLUBackward");
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const int64_t numel = static_cast<int64_t>(input->NumElements());
  if (numel == 0) {
    return output;
  }
  const int num_blocks = static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
  const cudaStream_t stream = GetCurrentCudaStream(device);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        ReLU6ForwardKernel<T><<<num_blocks, kBlockSize, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), numel);
      },
      "CUDA ReLU6Forward");
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  auto device = input->GetDevice();
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const int64_t numel = static_cast<int64_t>(input->NumElements());
  if (numel == 0) {
    return grad_input;
  }
  const int num_blocks = static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
  const cudaStream_t stream = GetCurrentCudaStream(device);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        ReLU6BackwardKernel<T><<<num_blocks, kBlockSize, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), numel);
      },
      "CUDA ReLU6Backward");
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACTIVATION_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACTIVATION_KERNEL(ReLUForward)
REGISTER_CUDA_ACTIVATION_KERNEL(ReLUBackward)
REGISTER_CUDA_ACTIVATION_KERNEL(ReLU6Forward)
REGISTER_CUDA_ACTIVATION_KERNEL(ReLU6Backward)

#undef REGISTER_CUDA_ACTIVATION_KERNEL
