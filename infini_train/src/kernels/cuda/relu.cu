#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using infini_train::common::cuda::AlignedVector;
using infini_train::common::cuda::Cast;
using infini_train::common::cuda::ChooseBlockSize;
using infini_train::common::cuda::ComputeGrid1D;
using infini_train::common::cuda::IsAligned16;
using infini_train::common::cuda::kVecSize;
using infini_train::core::cuda::GetCudaStream;

template <typename T>
using ComputeT = std::conditional_t<std::is_same_v<T, double>, double, float>;

template <typename T>
struct ReLUForwardOp {
  __device__ __forceinline__ T operator()(T x) const {
    const ComputeT<T> xv = Cast<ComputeT<T>>(x);
    return (xv <= ComputeT<T>(0)) ? Cast<T>(0.0f) : x;
  }
};

template <typename T>
struct ReLU6ForwardOp {
  __device__ __forceinline__ T operator()(T x) const {
    const ComputeT<T> xv = Cast<ComputeT<T>>(x);
    if (xv <= ComputeT<T>(0)) {
      return Cast<T>(0.0f);
    }
    if (xv >= ComputeT<T>(6)) {
      return Cast<T>(6.0f);
    }
    return x;
  }
};

template <typename T>
struct ReLUBackwardOp {
  __device__ __forceinline__ T operator()(T y, T dy) const {
    const ComputeT<T> yv = Cast<ComputeT<T>>(y);
    // Use `<= 0` so NaN activations propagate dy (matching PyTorch
    // threshold_backward).
    return (yv <= ComputeT<T>(0)) ? Cast<T>(0.0f) : dy;
  }
};

template <typename T>
struct ReLU6BackwardOp {
  __device__ __forceinline__ T operator()(T y, T dy) const {
    const ComputeT<T> yv = Cast<ComputeT<T>>(y);
    // Matches PyTorch F.relu6 (hardtanh(0, 6)): grad is 0 at y <= 0 and y >= 6,
    // while NaN propagates dy because both comparisons evaluate to false.
    return (yv <= ComputeT<T>(0) || yv >= ComputeT<T>(6)) ? Cast<T>(0.0f) : dy;
  }
};

template <typename T, int VecSize, typename Op, typename... VecTs>
__device__ __forceinline__ AlignedVector<T, VecSize> ApplyVec(
    Op op, const VecTs &...in_vecs) {
  AlignedVector<T, VecSize> out_vec;
#pragma unroll
  for (int i = 0; i < VecSize; ++i) {
    out_vec.val[i] = op(in_vecs.val[i]...);
  }
  return out_vec;
}

template <typename T, typename Op, typename... Ins>
__global__ void ElementwiseScalarKernel(T *__restrict__ out, size_t numel,
                                        Op op, const Ins *__restrict__... ins) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    out[idx] = op(ins[idx]...);
  }
}

template <typename T, int VecSize, typename Op, typename... Ins>
__global__ void ElementwiseVectorizedKernel(T *__restrict__ out, size_t numel,
                                            Op op,
                                            const Ins *__restrict__... ins) {
  using VecT = AlignedVector<T, VecSize>;
  const size_t num_vecs = numel / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;
    *reinterpret_cast<VecT *>(&out[base]) = ApplyVec<T, VecSize>(
        op, *reinterpret_cast<const VecT *>(&ins[base])...);
  }

  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < numel; idx += grid_stride) {
    out[idx] = op(ins[idx]...);
  }
}

template <typename T, typename Op, typename... Ins>
void LaunchElementwise(T *out, size_t numel, cudaStream_t stream, Op op,
                       const Ins *...ins) {
  if (numel == 0) {
    return;
  }
  constexpr int VecSize = kVecSize<T>;
  const bool aligned = IsAligned16(out) && (IsAligned16(ins) && ...);
  if (numel >= static_cast<size_t>(VecSize) && aligned) {
    const size_t num_vecs = numel / VecSize;
    const dim3 block(ChooseBlockSize(num_vecs));
    const dim3 grid(ComputeGrid1D(num_vecs, block.x));
    ElementwiseVectorizedKernel<T, VecSize, Op, Ins...>
        <<<grid, block, 0, stream>>>(out, numel, op, ins...);
  } else {
    const dim3 block(ChooseBlockSize(numel));
    const dim3 grid(ComputeGrid1D(numel, block.x));
    ElementwiseScalarKernel<T, Op, Ins...>
        <<<grid, block, 0, stream>>>(out, numel, op, ins...);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <template <typename> class Op>
std::shared_ptr<Tensor> RunUnaryActivation(const std::shared_ptr<Tensor> &input,
                                           const char *op_name) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  const cudaStream_t stream = GetCudaStream(input->GetDevice());
  const size_t numel = input->NumElements();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        LaunchElementwise<T>(static_cast<T *>(output->DataPtr()), numel, stream,
                             Op<T>{}, static_cast<const T *>(input->DataPtr()));
      },
      op_name);

  return output;
}

template <template <typename> class Op>
std::shared_ptr<Tensor> RunBinaryActivation(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output, const char *op_name) {
  CHECK(output->Dims() == grad_output->Dims());
  CHECK(output->Dtype() == grad_output->Dtype());

  auto grad_input = std::make_shared<Tensor>(output->Dims(), output->Dtype(),
                                             output->GetDevice());
  const cudaStream_t stream = GetCudaStream(output->GetDevice());
  const size_t numel = output->NumElements();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      output->Dtype(),
      [&]<typename T>() {
        LaunchElementwise<T>(static_cast<T *>(grad_input->DataPtr()), numel,
                             stream, Op<T>{},
                             static_cast<const T *>(output->DataPtr()),
                             static_cast<const T *>(grad_output->DataPtr()));
      },
      op_name);

  return grad_input;
}

}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  return RunUnaryActivation<ReLUForwardOp>(input, "CUDA ReLUForward");
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  return RunBinaryActivation<ReLUBackwardOp>(output, grad_output,
                                             "CUDA ReLUBackward");
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  return RunUnaryActivation<ReLU6ForwardOp>(input, "CUDA ReLU6Forward");
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  return RunBinaryActivation<ReLU6BackwardOp>(output, grad_output,
                                              "CUDA ReLU6Backward");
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
