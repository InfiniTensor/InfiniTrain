#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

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
template <typename T, int VecSize>
struct __align__(sizeof(T) * VecSize) AlignedVec {
  T val[VecSize];
};

template <typename T>
constexpr int kActVecSize = 16 / sizeof(T);

inline bool Is16ByteAligned(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

template <typename T>
__device__ __forceinline__ T ApplyReLUFwd(T x) {
  const float val = common::cuda::Cast<float>(x);
  if (isnan(val)) {
    return x;
  }
  return val > 0.0f ? x : common::cuda::Cast<T>(0.0f);
}

template <typename T>
__device__ __forceinline__ T ApplyReLUBwd(T y_raw, T dy) {
  const float y = common::cuda::Cast<float>(y_raw);
  return (isnan(y) || y > 0.0f) ? dy : common::cuda::Cast<T>(0.0f);
}

template <typename T>
__device__ __forceinline__ T ApplyReLU6Fwd(T x) {
  const float val = common::cuda::Cast<float>(x);
  if (isnan(val)) {
    return x;
  }
  return common::cuda::Cast<T>(fminf(fmaxf(val, 0.0f), 6.0f));
}

template <typename T>
__device__ __forceinline__ T ApplyReLU6Bwd(T y_raw, T dy) {
  const float y = common::cuda::Cast<float>(y_raw);
  return (isnan(y) || (y > 0.0f && y < 6.0f)) ? dy
                                              : common::cuda::Cast<T>(0.0f);
}

template <typename T, int VecSize, bool IsReLU6>
__global__ void ActivationForwardVecKernel(const T *__restrict__ input,
                                           T *__restrict__ output,
                                           size_t num_elements) {
  using VecT = AlignedVec<T, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += stride) {
    const VecT in_v = *reinterpret_cast<const VecT *>(input + vid * VecSize);
    VecT out_v;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out_v.val[i] =
          IsReLU6 ? ApplyReLU6Fwd(in_v.val[i]) : ApplyReLUFwd(in_v.val[i]);
    }
    *reinterpret_cast<VecT *>(output + vid * VecSize) = out_v;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += stride) {
    output[idx] =
        IsReLU6 ? ApplyReLU6Fwd(input[idx]) : ApplyReLUFwd(input[idx]);
  }
}

template <typename T, bool IsReLU6>
__global__ void ActivationForwardScalarKernel(const T *__restrict__ input,
                                              T *__restrict__ output,
                                              size_t num_elements) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    output[idx] =
        IsReLU6 ? ApplyReLU6Fwd(input[idx]) : ApplyReLUFwd(input[idx]);
  }
}

template <typename T, int VecSize, bool IsReLU6>
__global__ void ActivationBackwardVecKernel(const T *__restrict__ output,
                                            const T *__restrict__ grad_output,
                                            T *__restrict__ grad_input,
                                            size_t num_elements) {
  using VecT = AlignedVec<T, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += stride) {
    const VecT y_v = *reinterpret_cast<const VecT *>(output + vid * VecSize);
    const VecT dy_v =
        *reinterpret_cast<const VecT *>(grad_output + vid * VecSize);
    VecT dx_v;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      dx_v.val[i] = IsReLU6 ? ApplyReLU6Bwd(y_v.val[i], dy_v.val[i])
                            : ApplyReLUBwd(y_v.val[i], dy_v.val[i]);
    }
    *reinterpret_cast<VecT *>(grad_input + vid * VecSize) = dx_v;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += stride) {
    grad_input[idx] = IsReLU6 ? ApplyReLU6Bwd(output[idx], grad_output[idx])
                              : ApplyReLUBwd(output[idx], grad_output[idx]);
  }
}

template <typename T, bool IsReLU6>
__global__ void ActivationBackwardScalarKernel(
    const T *__restrict__ output, const T *__restrict__ grad_output,
    T *__restrict__ grad_input, size_t num_elements) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    grad_input[idx] = IsReLU6 ? ApplyReLU6Bwd(output[idx], grad_output[idx])
                              : ApplyReLUBwd(output[idx], grad_output[idx]);
  }
}

template <typename T, int VecSize>
__global__ void AddReLUForwardVecKernel(const T *__restrict__ a,
                                        const T *__restrict__ b,
                                        T *__restrict__ out,
                                        size_t num_elements) {
  using VecT = AlignedVec<T, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += stride) {
    const VecT av = *reinterpret_cast<const VecT *>(a + vid * VecSize);
    const VecT bv = *reinterpret_cast<const VecT *>(b + vid * VecSize);
    VecT ov;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      const float s = common::cuda::Cast<float>(av.val[i]) +
                      common::cuda::Cast<float>(bv.val[i]);
      ov.val[i] = isnan(s) ? common::cuda::Cast<T>(s)
                           : common::cuda::Cast<T>(s > 0.0f ? s : 0.0f);
    }
    *reinterpret_cast<VecT *>(out + vid * VecSize) = ov;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += stride) {
    const float s =
        common::cuda::Cast<float>(a[idx]) + common::cuda::Cast<float>(b[idx]);
    out[idx] = isnan(s) ? common::cuda::Cast<T>(s)
                        : common::cuda::Cast<T>(s > 0.0f ? s : 0.0f);
  }
}

template <typename T>
__global__ void AddReLUForwardScalarKernel(const T *__restrict__ a,
                                           const T *__restrict__ b,
                                           T *__restrict__ out,
                                           size_t num_elements) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    const float s =
        common::cuda::Cast<float>(a[idx]) + common::cuda::Cast<float>(b[idx]);
    out[idx] = isnan(s) ? common::cuda::Cast<T>(s)
                        : common::cuda::Cast<T>(s > 0.0f ? s : 0.0f);
  }
}

template <typename T, int VecSize>
__global__ void AddReLUBackwardVecKernel(const T *__restrict__ output,
                                         const T *__restrict__ grad_output,
                                         T *__restrict__ grad_a,
                                         T *__restrict__ grad_b,
                                         size_t num_elements) {
  using VecT = AlignedVec<T, VecSize>;
  const size_t num_vecs = num_elements / VecSize;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += stride) {
    const VecT y_v = *reinterpret_cast<const VecT *>(output + vid * VecSize);
    const VecT dy_v =
        *reinterpret_cast<const VecT *>(grad_output + vid * VecSize);
    VecT dx_v;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      dx_v.val[i] = ApplyReLUBwd(y_v.val[i], dy_v.val[i]);
    }
    *reinterpret_cast<VecT *>(grad_a + vid * VecSize) = dx_v;
    *reinterpret_cast<VecT *>(grad_b + vid * VecSize) = dx_v;
  }
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += stride) {
    const T g = ApplyReLUBwd(output[idx], grad_output[idx]);
    grad_a[idx] = g;
    grad_b[idx] = g;
  }
}

template <typename T>
__global__ void AddReLUBackwardScalarKernel(const T *__restrict__ output,
                                            const T *__restrict__ grad_output,
                                            T *__restrict__ grad_a,
                                            T *__restrict__ grad_b,
                                            size_t num_elements) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    const T g = ApplyReLUBwd(output[idx], grad_output[idx]);
    grad_a[idx] = g;
    grad_b[idx] = g;
  }
}

template <bool IsReLU6>
std::shared_ptr<Tensor> LaunchActivationForward(
    const std::shared_ptr<Tensor> &input, const char *name) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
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
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
        constexpr int kVec = kActVecSize<T>;
        if (num_elements >= static_cast<size_t>(kVec) &&
            Is16ByteAligned(in_ptr) && Is16ByteAligned(out_ptr)) {
          const size_t num_vecs = num_elements / kVec;
          const size_t block_size = common::cuda::ChooseBlockSize(num_vecs);
          const dim3 grid(
              std::min<size_t>(CEIL_DIV(num_vecs, block_size), 65535));
          ActivationForwardVecKernel<T, kVec, IsReLU6>
              <<<grid, block_size, 0, cuda_stream>>>(in_ptr, out_ptr,
                                                     num_elements);
        } else {
          const size_t block_size = common::cuda::ChooseBlockSize(num_elements);
          const dim3 grid(
              std::min<size_t>(CEIL_DIV(num_elements, block_size), 65535));
          ActivationForwardScalarKernel<T, IsReLU6>
              <<<grid, block_size, 0, cuda_stream>>>(in_ptr, out_ptr,
                                                     num_elements);
        }
      },
      name);
  return output;
}

template <bool IsReLU6>
std::shared_ptr<Tensor> LaunchActivationBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output, const char *name) {
  CHECK_EQ(output->NumElements(), grad_output->NumElements());
  const auto dtype = output->Dtype();
  auto grad_out_casted = grad_output->Dtype() == dtype
                             ? grad_output
                             : std::make_shared<Tensor>(grad_output->To(dtype));
  auto grad_input = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                             grad_output->GetDevice());
  const size_t num_elements = grad_output->NumElements();
  if (num_elements == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *y_ptr = static_cast<const T *>(output->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_out_casted->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());
        constexpr int kVec = kActVecSize<T>;
        if (num_elements >= static_cast<size_t>(kVec) &&
            Is16ByteAligned(y_ptr) && Is16ByteAligned(dy_ptr) &&
            Is16ByteAligned(dx_ptr)) {
          const size_t num_vecs = num_elements / kVec;
          const size_t block_size = common::cuda::ChooseBlockSize(num_vecs);
          const dim3 grid(
              std::min<size_t>(CEIL_DIV(num_vecs, block_size), 65535));
          ActivationBackwardVecKernel<T, kVec, IsReLU6>
              <<<grid, block_size, 0, cuda_stream>>>(y_ptr, dy_ptr, dx_ptr,
                                                     num_elements);
        } else {
          const size_t block_size = common::cuda::ChooseBlockSize(num_elements);
          const dim3 grid(
              std::min<size_t>(CEIL_DIV(num_elements, block_size), 65535));
          ActivationBackwardScalarKernel<T, IsReLU6>
              <<<grid, block_size, 0, cuda_stream>>>(y_ptr, dy_ptr, dx_ptr,
                                                     num_elements);
        }
      },
      name);
  return grad_input;
}
}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  return LaunchActivationForward<false>(input, "CUDA ReLUForward");
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  return LaunchActivationBackward<false>(output, grad_output,
                                         "CUDA ReLUBackward");
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  return LaunchActivationForward<true>(input, "CUDA ReLU6Forward");
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  return LaunchActivationBackward<true>(output, grad_output,
                                        "CUDA ReLU6Backward");
}

std::shared_ptr<Tensor> AddReLUForward(const std::shared_ptr<Tensor> &a,
                                       const std::shared_ptr<Tensor> &b) {
  CHECK_EQ(a->NumElements(), b->NumElements());
  CHECK(a->Dtype() == b->Dtype());
  auto output = std::make_shared<Tensor>(a->Dims(), a->Dtype(), a->GetDevice());
  const size_t num_elements = a->NumElements();
  if (num_elements == 0) {
    return output;
  }

  auto device = a->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      a->Dtype(),
      [=]<typename T>() {
        const T *a_ptr = static_cast<const T *>(a->DataPtr());
        const T *b_ptr = static_cast<const T *>(b->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
        constexpr int kVec = kActVecSize<T>;
        if (num_elements >= static_cast<size_t>(kVec) &&
            Is16ByteAligned(a_ptr) && Is16ByteAligned(b_ptr) &&
            Is16ByteAligned(out_ptr)) {
          const size_t num_vecs = num_elements / kVec;
          const size_t block_size = common::cuda::ChooseBlockSize(num_vecs);
          const dim3 grid(
              std::min<size_t>(CEIL_DIV(num_vecs, block_size), 65535));
          AddReLUForwardVecKernel<T, kVec>
              <<<grid, block_size, 0, cuda_stream>>>(a_ptr, b_ptr, out_ptr,
                                                     num_elements);
        } else {
          const size_t block_size = common::cuda::ChooseBlockSize(num_elements);
          const dim3 grid(
              std::min<size_t>(CEIL_DIV(num_elements, block_size), 65535));
          AddReLUForwardScalarKernel<T><<<grid, block_size, 0, cuda_stream>>>(
              a_ptr, b_ptr, out_ptr, num_elements);
        }
      },
      "CUDA AddReLUForward");
  return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(output->NumElements(), grad_output->NumElements());
  const auto dtype = output->Dtype();
  auto grad_out_casted = grad_output->Dtype() == dtype
                             ? grad_output
                             : std::make_shared<Tensor>(grad_output->To(dtype));
  auto grad_a = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                         grad_output->GetDevice());
  auto grad_b = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                         grad_output->GetDevice());
  const size_t num_elements = grad_output->NumElements();
  if (num_elements == 0) {
    return {grad_a, grad_b};
  }

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *y_ptr = static_cast<const T *>(output->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_out_casted->DataPtr());
        T *ga_ptr = static_cast<T *>(grad_a->DataPtr());
        T *gb_ptr = static_cast<T *>(grad_b->DataPtr());
        constexpr int kVec = kActVecSize<T>;
        if (num_elements >= static_cast<size_t>(kVec) &&
            Is16ByteAligned(y_ptr) && Is16ByteAligned(dy_ptr) &&
            Is16ByteAligned(ga_ptr) && Is16ByteAligned(gb_ptr)) {
          const size_t num_vecs = num_elements / kVec;
          const size_t block_size = common::cuda::ChooseBlockSize(num_vecs);
          const dim3 grid(
              std::min<size_t>(CEIL_DIV(num_vecs, block_size), 65535));
          AddReLUBackwardVecKernel<T, kVec>
              <<<grid, block_size, 0, cuda_stream>>>(y_ptr, dy_ptr, ga_ptr,
                                                     gb_ptr, num_elements);
        } else {
          const size_t block_size = common::cuda::ChooseBlockSize(num_elements);
          const dim3 grid(
              std::min<size_t>(CEIL_DIV(num_elements, block_size), 65535));
          AddReLUBackwardScalarKernel<T><<<grid, block_size, 0, cuda_stream>>>(
              y_ptr, dy_ptr, ga_ptr, gb_ptr, num_elements);
        }
      },
      "CUDA AddReLUBackward");
  return {grad_a, grad_b};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACTIVATION_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACTIVATION_KERNEL(ReLUForward)
REGISTER_CUDA_ACTIVATION_KERNEL(ReLUBackward)
REGISTER_CUDA_ACTIVATION_KERNEL(ReLU6Forward)
REGISTER_CUDA_ACTIVATION_KERNEL(ReLU6Backward)
REGISTER_CUDA_ACTIVATION_KERNEL(AddReLUForward)
REGISTER_CUDA_ACTIVATION_KERNEL(AddReLUBackward)

#undef REGISTER_CUDA_ACTIVATION_KERNEL
