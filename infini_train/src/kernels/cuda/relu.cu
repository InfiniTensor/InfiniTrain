#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedVec {
  T val[N];
};

template <typename T>
constexpr int kActVecSize = 16 / sizeof(T);

struct ReluForwardOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T x) const {
    const float v = common::cuda::Cast<float>(x);
    return v > 0.0f ? x : common::cuda::Cast<T>(0.0f);
  }
};

struct ReluBackwardOp {
  template <typename TOut, typename TGrad>
  __device__ __forceinline__ TGrad operator()(TOut y, TGrad dy) const {
    return common::cuda::Cast<float>(y) > 0.0f
               ? dy
               : common::cuda::Cast<TGrad>(0.0f);
  }
};

struct Relu6ForwardOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T x) const {
    const float v = common::cuda::Cast<float>(x);
    const float c = fminf(fmaxf(v, 0.0f), 6.0f);
    return common::cuda::Cast<T>(c);
  }
};

struct Relu6BackwardOp {
  template <typename TIn, typename TGrad>
  __device__ __forceinline__ TGrad operator()(TIn x, TGrad dy) const {
    const float v = common::cuda::Cast<float>(x);
    return (v > 0.0f && v < 6.0f) ? dy : common::cuda::Cast<TGrad>(0.0f);
  }
};

template <typename T, typename Op>
__global__ void UnaryActKernel(const T *__restrict__ in_ptr,
                               T *__restrict__ out_ptr, size_t numel, Op op) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    out_ptr[idx] = op(in_ptr[idx]);
  }
}

template <typename T, int VecSize, typename Op>
__global__ void UnaryActVecKernel(const T *__restrict__ in_ptr,
                                  T *__restrict__ out_ptr, size_t numel,
                                  Op op) {
  using VecT = AlignedVec<T, VecSize>;
  const size_t num_vecs = numel / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;
    VecT v_in = *reinterpret_cast<const VecT *>(&in_ptr[base]);
    VecT v_out;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      v_out.val[i] = op(v_in.val[i]);
    }
    *reinterpret_cast<VecT *>(&out_ptr[base]) = v_out;
  }

  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < numel; idx += grid_stride) {
    out_ptr[idx] = op(in_ptr[idx]);
  }
}

template <typename TRef, typename TGrad, typename Op>
__global__ void BinaryActBackwardKernel(const TRef *__restrict__ ref_ptr,
                                        const TGrad *__restrict__ go_ptr,
                                        TGrad *__restrict__ gi_ptr,
                                        size_t numel, Op op) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    gi_ptr[idx] = op(ref_ptr[idx], go_ptr[idx]);
  }
}

template <typename T, typename Op>
void LaunchUnaryAct(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &output, Op op) {
  const size_t numel = input->NumElements();
  if (numel == 0) {
    return;
  }
  auto device = input->GetDevice();
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  const T *in_ptr = static_cast<const T *>(input->DataPtr());
  T *out_ptr = static_cast<T *>(output->DataPtr());
  constexpr int kVec = kActVecSize<T>;
  const bool aligned = (numel >= static_cast<size_t>(kVec)) &&
                       (reinterpret_cast<uintptr_t>(in_ptr) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(out_ptr) % 16 == 0);

  const int block = 256;
  if (aligned) {
    const size_t n_vecs = numel / kVec;
    const int grid =
        static_cast<int>(std::min<size_t>(CEIL_DIV(n_vecs, block), 65535));
    UnaryActVecKernel<T, kVec>
        <<<grid, block, 0, stream>>>(in_ptr, out_ptr, numel, op);
  } else {
    const int grid =
        static_cast<int>(std::min<size_t>(CEIL_DIV(numel, block), 65535));
    UnaryActKernel<T><<<grid, block, 0, stream>>>(in_ptr, out_ptr, numel, op);
  }
}

}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() { LaunchUnaryAct<T>(input, output, ReluForwardOp{}); },
      "CUDA ReLUForward");
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(output->NumElements(), grad_output->NumElements());
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  const size_t numel = grad_output->NumElements();
  if (numel == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const int block = 256;
  const int grid =
      static_cast<int>(std::min<size_t>(CEIL_DIV(numel, block), 65535));

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {grad_output->Dtype(), output->Dtype()},
      [&]<typename TGrad, typename TOut>() {
        BinaryActBackwardKernel<<<grid, block, 0, stream>>>(
            static_cast<const TOut *>(output->DataPtr()),
            static_cast<const TGrad *>(grad_output->DataPtr()),
            static_cast<TGrad *>(grad_input->DataPtr()), numel,
            ReluBackwardOp{});
      },
      "CUDA ReLUBackward");
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() { LaunchUnaryAct<T>(input, output, Relu6ForwardOp{}); },
      "CUDA ReLU6Forward");
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(input->NumElements(), grad_output->NumElements());
  auto grad_input = std::make_shared<Tensor>(
      grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
  const size_t numel = grad_output->NumElements();
  if (numel == 0) {
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const cudaStream_t stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const int block = 256;
  const int grid =
      static_cast<int>(std::min<size_t>(CEIL_DIV(numel, block), 65535));

  core::cuda::DispatchCudaFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                               DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {grad_output->Dtype(), input->Dtype()},
      [&]<typename TGrad, typename TIn>() {
        BinaryActBackwardKernel<<<grid, block, 0, stream>>>(
            static_cast<const TIn *>(input->DataPtr()),
            static_cast<const TGrad *>(grad_output->DataPtr()),
            static_cast<TGrad *>(grad_input->DataPtr()), numel,
            Relu6BackwardOp{});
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
