#include <cstddef>
#include <cstdint>
#include <memory>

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

cudaStream_t GetCudaStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

template <typename T, bool kClip>
__global__ void ActivationForwardKernel(const T *__restrict__ x,
                                        T *__restrict__ out, int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const float val = common::cuda::Cast<float>(x[idx]);
  float result = val <= 0.0f ? 0.0f : val;
  if constexpr (kClip) {
    if (result >= 6.0f) {
      result = 6.0f;
    }
  }
  out[idx] = common::cuda::Cast<T>(result);
}

template <typename T, bool kClip>
__global__ void ActivationBackwardKernel(const T *__restrict__ y,
                                         const T *__restrict__ dy,
                                         T *__restrict__ dx, int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const float val = common::cuda::Cast<float>(y[idx]);
  const bool blocked = val <= 0.0f || (kClip && val >= 6.0f);
  dx[idx] = blocked ? common::cuda::Cast<T>(0.0f) : dy[idx];
}

template <bool kClip>
TensorPtr RunActivation(const TensorPtr &x, const TensorPtr &dy,
                        const char *context) {
  DCHECK(x != nullptr);
  const auto device = x->GetDevice();
  DCHECK(device.IsCUDA());
  DCHECK(x->IsContiguous());
  const auto dtype = x->Dtype();
  if (dy != nullptr) {
    DCHECK(dy->GetDevice() == device);
    DCHECK(dy->IsContiguous());
    CHECK(dy->Dims() == x->Dims());
    CHECK(dy->Dtype() == dtype);
  }

  core::DeviceGuard guard(device);
  auto out = std::make_shared<Tensor>(x->Dims(), dtype, device);
  const int64_t count = x->NumElements();
  if (count <= 0) {
    return out;
  }

  const size_t threads =
      common::cuda::ChooseBlockSize(static_cast<size_t>(count));
  const size_t blocks = (static_cast<size_t>(count) + threads - 1) / threads;
  const cudaStream_t stream = GetCudaStream(device);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (dy != nullptr) {
          ActivationBackwardKernel<T, kClip><<<blocks, threads, 0, stream>>>(
              static_cast<const T *>(x->DataPtr()),
              static_cast<const T *>(dy->DataPtr()),
              static_cast<T *>(out->DataPtr()), count);
        } else {
          ActivationForwardKernel<T, kClip><<<blocks, threads, 0, stream>>>(
              static_cast<const T *>(x->DataPtr()),
              static_cast<T *>(out->DataPtr()), count);
        }
        CUDA_CHECK(cudaGetLastError());
      },
      context);

  return out;
}

}  // namespace

TensorPtr ReLUForward(const TensorPtr &x) {
  return RunActivation<false>(x, nullptr, "CUDA ReLUForward");
}

TensorPtr ReLUBackward(const TensorPtr &dy, const TensorPtr &y) {
  return RunActivation<false>(y, dy, "CUDA ReLUBackward");
}

TensorPtr ReLU6Forward(const TensorPtr &x) {
  return RunActivation<true>(x, nullptr, "CUDA ReLU6Forward");
}

TensorPtr ReLU6Backward(const TensorPtr &dy, const TensorPtr &y) {
  return RunActivation<true>(y, dy, "CUDA ReLU6Backward");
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
