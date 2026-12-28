#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using namespace infini_train::common::cuda;

// Packed [gate, up] rows contribute one extra vector per preceding row.
// Avoid a variable integer divide for power-of-two widths.
__device__ __forceinline__ size_t SwiGLUGateOffset(size_t idx, size_t width) {
  const size_t mask = width - 1;
  const size_t row_base = (width & mask) == 0 ? idx & ~mask : idx - idx % width;
  return idx + row_base;
}

template <typename T, int N>
struct alignas(sizeof(T) * N) SwiGLUPack {
  T lane[N];
};

template <typename T, int N>
__global__ void SwiGLUForwardKernel(SwiGLUPack<T, N> *__restrict__ output,
                                    const SwiGLUPack<T, N> *__restrict__ input,
                                    size_t width, size_t count) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += stride) {
    const size_t gate_idx = SwiGLUGateOffset(idx, width);
    const auto x = input[gate_idx], y = input[gate_idx + width];
    SwiGLUPack<T, N> result;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const T gate = x.lane[i];
      result.lane[i] = Mul(y.lane[i], Mul(gate, Sigmoid(gate)));
    }
    output[idx] = result;
  }
}

template <typename T, typename Out, typename InputT, typename GradT, int N>
__global__ void SwiGLUBackwardKernel(
    SwiGLUPack<Out, N> *__restrict__ grad_input,
    const SwiGLUPack<InputT, N> *__restrict__ input,
    const SwiGLUPack<GradT, N> *__restrict__ grad_output, size_t width,
    size_t count) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < count; idx += stride) {
    const size_t gate_idx = SwiGLUGateOffset(idx, width);
    const auto x = input[gate_idx], y = input[gate_idx + width];
    const auto dy = grad_output[idx];
    SwiGLUPack<Out, N> dg, du;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const T gate = Cast<T>(x.lane[i]);
      const T up = Cast<T>(y.lane[i]);
      const T grad = Cast<T>(dy.lane[i]);
      const T sigmoid = Sigmoid(gate);
      const T dgate =
          Mul(grad,
              Mul(up, Mul(sigmoid, Add(T(1), Mul(gate, Sub(T(1), sigmoid))))));
      dg.lane[i] = Cast<Out>(dgate);
      du.lane[i] = Cast<Out>(Mul(grad, Mul(gate, sigmoid)));
    }
    grad_input[gate_idx] = dg;
    grad_input[gate_idx + width] = du;
  }
}

template <typename T>
bool PackAligned(const Tensor &tensor) {
  return reinterpret_cast<uintptr_t>(tensor.DataPtr()) %
             alignof(SwiGLUPack<T, 4>) ==
         0;
}

// Pack whole channels only. Dense views can start at an unaligned offset.
template <bool Backward, typename In, typename Grad = In, typename Out = In,
          typename Compute = Out>
void LaunchSwiGLU(Tensor &out, const Tensor &input, const Tensor *dy,
                  int64_t hidden, size_t num_elements, cudaStream_t stream) {
  auto launch = [&]<int N>() {
    const size_t count = num_elements / N;
    const dim3 block(ChooseBlockSize(count));
    const dim3 grid(
        std::min(CEIL_DIV(count, block.x), static_cast<size_t>(65535)));
    auto *dst = static_cast<SwiGLUPack<Out, N> *>(out.DataPtr());
    const auto *src = static_cast<const SwiGLUPack<In, N> *>(input.DataPtr());
    if constexpr (Backward) {
      const auto *grad =
          static_cast<const SwiGLUPack<Grad, N> *>(dy->DataPtr());
      SwiGLUBackwardKernel<Compute>
          <<<grid, block, 0, stream>>>(dst, src, grad, hidden / N, count);
    } else {
      SwiGLUForwardKernel<<<grid, block, 0, stream>>>(dst, src, hidden / N,
                                                      count);
    }
  };
  if (hidden % 4 == 0 && num_elements >= 1024 && PackAligned<In>(input) &&
      PackAligned<Out>(out) && (!Backward || PackAligned<Grad>(*dy))) {
    launch.template operator()<4>();
  } else {
    launch.template operator()<1>();
  }
}

}  // namespace

std::shared_ptr<Tensor> SwiGLUForward(const std::shared_ptr<Tensor> &input) {
  CHECK(input->IsContiguous());
  auto output_dims = input->Dims();
  CHECK_GT(output_dims.size(), 0);
  CHECK_EQ(output_dims.back() % 2, 0);
  const int64_t hidden = output_dims.back() / 2;
  CHECK_GT(hidden, 0);
  output_dims.back() = hidden;

  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());
  auto device = output->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const size_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return output;
  }
  switch (input->Dtype()) {
    case DataType::kFLOAT32:
      LaunchSwiGLU<false, float>(*output, *input, nullptr, hidden, num_elements,
                                 stream);
      break;
    case DataType::kBFLOAT16:
      LaunchSwiGLU<false, nv_bfloat16>(*output, *input, nullptr, hidden,
                                       num_elements, stream);
      break;
    default:
      LOG_LOC(FATAL, "CUDA SwiGLUForward: unsupported data type");
  }
  return output;
}

namespace {
std::shared_ptr<Tensor> SwiGLUBackwardImpl(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool fuse_cast) {
  CHECK(input->IsContiguous());
  CHECK(grad_output->IsContiguous());
  CHECK_GT(input->Dims().size(), 0);
  CHECK_EQ(input->Dims().back() % 2, 0);
  const int64_t hidden = input->Dims().back() / 2;
  CHECK_GT(hidden, 0);
  CHECK_EQ(grad_output->NumElements() * 2, input->NumElements());

  CHECK(!fuse_cast || (input->Dtype() == DataType::kBFLOAT16 &&
                       grad_output->Dtype() == DataType::kFLOAT32));
  const DataType output_dtype =
      fuse_cast ? DataType::kBFLOAT16
                : PromoteDataTypes(input->Dtype(), grad_output->Dtype());
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), output_dtype, input->GetDevice());
  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const size_t num_elements = grad_output->NumElements();
  if (num_elements == 0) {
    return grad_input;
  }
  if (fuse_cast) {
    // Both derivatives are computed in FP32 before rounding at the stores.
    LaunchSwiGLU<true, nv_bfloat16, float, nv_bfloat16, float>(
        *grad_input, *input, grad_output.get(), hidden, num_elements, stream);
  } else if (input->Dtype() == DataType::kFLOAT32 &&
             grad_output->Dtype() == DataType::kFLOAT32) {
    LaunchSwiGLU<true, float>(*grad_input, *input, grad_output.get(), hidden,
                              num_elements, stream);
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    LaunchSwiGLU<true, nv_bfloat16>(*grad_input, *input, grad_output.get(),
                                    hidden, num_elements, stream);
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kFLOAT32) {
    LaunchSwiGLU<true, nv_bfloat16, float, float>(
        *grad_input, *input, grad_output.get(), hidden, num_elements, stream);
  } else if (input->Dtype() == DataType::kFLOAT32 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    LaunchSwiGLU<true, float, nv_bfloat16>(
        *grad_input, *input, grad_output.get(), hidden, num_elements, stream);
  } else {
    LOG_LOC(FATAL, "CUDA SwiGLUBackward: unsupported data type combination");
  }
  return grad_input;
}
}  // namespace

std::shared_ptr<Tensor> SwiGLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  return SwiGLUBackwardImpl(input, grad_output, false);
}

std::shared_ptr<Tensor> SwiGLUBackwardToBfloat16(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  return SwiGLUBackwardImpl(input, grad_output, true);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SWIGLU_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUForward)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackward)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackwardToBfloat16)

#undef REGISTER_CUDA_SWIGLU_KERNEL
