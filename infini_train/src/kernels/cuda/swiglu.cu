#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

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

// Pack along the last dimension only. A misaligned view or a width not
// divisible by four uses the same elementwise arithmetic one lane at a time.
template <typename T, int N>
struct alignas(sizeof(T) * N) SwiGLUPack {
  T lane[N];
};

template <typename... T>
bool CanPack(size_t hidden, const T *...ptrs) {
  return hidden % 4 == 0 &&
         ((reinterpret_cast<uintptr_t>(ptrs) % (4 * sizeof(T)) == 0) && ...);
}

// Split rows and columns across grid axes to avoid per-element 64-bit
// division. Both axes can exceed the CUDA grid limits, hence the strides.
constexpr size_t kThreads = 128;

dim3 SwiGLUGrid(size_t rows, size_t cols) {
  constexpr size_t kGridLimit = 65535;
  return dim3(std::min(CEIL_DIV(cols, kThreads), kGridLimit),
              std::min(rows, kGridLimit));
}

template <typename T, int N>
__global__ void SwiGLUForwardKernel(SwiGLUPack<T, N> *__restrict__ output,
                                    const SwiGLUPack<T, N> *__restrict__ input,
                                    size_t rows, size_t cols) {
  for (size_t row = blockIdx.y; row < rows; row += gridDim.y) {
    for (size_t col =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < cols; col += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const size_t base = row * 2 * cols + col;
      const auto gate = input[base];
      const auto up = input[base + cols];
      SwiGLUPack<T, N> result;
#pragma unroll
      for (int i = 0; i < N; ++i) {
        const T x = gate.lane[i];
        result.lane[i] = Mul(up.lane[i], Mul(x, Sigmoid(x)));
      }
      output[row * cols + col] = result;
    }
  }
}

template <typename OutputT, typename InputT, typename GradT, int N>
__global__ void SwiGLUBackwardKernel(
    SwiGLUPack<OutputT, N> *grad_input, const SwiGLUPack<InputT, N> *input,
    const SwiGLUPack<GradT, N> *__restrict__ grad_output, size_t rows,
    size_t cols) {
  // Mixed gradients still compute in FP32 even when the next GEMM consumes
  // BF16. Both inputs are loaded before either half of a pack is overwritten.
  using T = std::conditional_t<std::is_same_v<GradT, float> ||
                                   std::is_same_v<InputT, float>,
                               float, OutputT>;
  for (size_t row = blockIdx.y; row < rows; row += gridDim.y) {
    for (size_t col =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < cols; col += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const size_t base = row * 2 * cols + col;
      const auto gates = input[base];
      const auto ups = input[base + cols];
      const auto grads = grad_output[row * cols + col];
      SwiGLUPack<OutputT, N> d_gate, d_up;
#pragma unroll
      for (int i = 0; i < N; ++i) {
        const T gate = Cast<T>(gates.lane[i]);
        const T up = Cast<T>(ups.lane[i]);
        const T grad = Cast<T>(grads.lane[i]);
        const T sigmoid = Sigmoid(gate);
        d_gate.lane[i] = Cast<OutputT>(Mul(
            grad,
            Mul(up, Mul(sigmoid, Add(T(1), Mul(gate, Sub(T(1), sigmoid)))))));
        d_up.lane[i] = Cast<OutputT>(Mul(grad, Mul(gate, sigmoid)));
      }
      grad_input[base] = d_gate;
      grad_input[base + cols] = d_up;
    }
  }
}

template <typename T>
void LaunchForward(T *output, const T *input, size_t hidden, size_t rows,
                   cudaStream_t stream) {
  const auto launch = [=]<int N>() {
    const size_t cols = hidden / N;
    SwiGLUForwardKernel<<<SwiGLUGrid(rows, cols), kThreads, 0, stream>>>(
        reinterpret_cast<SwiGLUPack<T, N> *>(output),
        reinterpret_cast<const SwiGLUPack<T, N> *>(input), rows, cols);
  };
  if (CanPack(hidden, output, input)) {
    launch.template operator()<4>();
  } else {
    launch.template operator()<1>();
  }
}

template <typename T, typename InputT, typename GradT>
void LaunchBackward(T *grad_input, const InputT *input,
                    const GradT *grad_output, size_t hidden, size_t rows,
                    cudaStream_t stream) {
  const auto launch = [=]<int N>() {
    const size_t cols = hidden / N;
    SwiGLUBackwardKernel<<<SwiGLUGrid(rows, cols), kThreads, 0, stream>>>(
        reinterpret_cast<SwiGLUPack<T, N> *>(grad_input),
        reinterpret_cast<const SwiGLUPack<InputT, N> *>(input),
        reinterpret_cast<const SwiGLUPack<GradT, N> *>(grad_output), rows,
        cols);
  };
  if (CanPack(hidden, grad_input, input, grad_output)) {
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
  const size_t rows = output->NumElements() / hidden;
  if (rows == 0) {
    return output;
  }

  switch (input->Dtype()) {
    case DataType::kFLOAT32:
      LaunchForward(static_cast<float *>(output->DataPtr()),
                    static_cast<const float *>(input->DataPtr()), hidden, rows,
                    stream);
      break;
    case DataType::kBFLOAT16:
      LaunchForward(static_cast<nv_bfloat16 *>(output->DataPtr()),
                    static_cast<const nv_bfloat16 *>(input->DataPtr()), hidden,
                    rows, stream);
      break;
    default:
      LOG_LOC(FATAL, "CUDA SwiGLUForward: unsupported data type");
  }
  return output;
}

template <bool Reuse>
std::shared_ptr<Tensor> SwiGLUBackwardImpl(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->IsContiguous());
  CHECK(grad_output->IsContiguous());
  CHECK_GT(input->Dims().size(), 0);
  CHECK_EQ(input->Dims().back() % 2, 0);
  const int64_t hidden = input->Dims().back() / 2;
  CHECK_GT(hidden, 0);
  CHECK_EQ(grad_output->NumElements() * 2, input->NumElements());

  const DataType output_dtype =
      PromoteDataTypes(input->Dtype(), grad_output->Dtype());
  auto grad_input = Reuse
                        ? input->Detach()
                        : std::make_shared<Tensor>(input->Dims(), output_dtype,
                                                   input->GetDevice());
  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const size_t rows = grad_output->NumElements() / hidden;
  if (rows == 0) {
    return grad_input;
  }

  if (input->Dtype() == DataType::kFLOAT32 &&
      grad_output->Dtype() == DataType::kFLOAT32) {
    LaunchBackward(static_cast<float *>(grad_input->DataPtr()),
                   static_cast<const float *>(input->DataPtr()),
                   static_cast<const float *>(grad_output->DataPtr()), hidden,
                   rows, stream);
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    LaunchBackward(static_cast<nv_bfloat16 *>(grad_input->DataPtr()),
                   static_cast<const nv_bfloat16 *>(input->DataPtr()),
                   static_cast<const nv_bfloat16 *>(grad_output->DataPtr()),
                   hidden, rows, stream);
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kFLOAT32) {
    using Output = std::conditional_t<Reuse, nv_bfloat16, float>;
    LaunchBackward(static_cast<Output *>(grad_input->DataPtr()),
                   static_cast<const nv_bfloat16 *>(input->DataPtr()),
                   static_cast<const float *>(grad_output->DataPtr()), hidden,
                   rows, stream);
  } else if (input->Dtype() == DataType::kFLOAT32 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    LaunchBackward(static_cast<float *>(grad_input->DataPtr()),
                   static_cast<const float *>(input->DataPtr()),
                   static_cast<const nv_bfloat16 *>(grad_output->DataPtr()),
                   hidden, rows, stream);
  } else {
    LOG_LOC(FATAL, "CUDA SwiGLUBackward: unsupported data type combination");
  }
  return grad_input;
}

std::shared_ptr<Tensor> SwiGLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  return SwiGLUBackwardImpl<false>(input, grad_output);
}

// Dispatcher::Call passes the handles by value to its type-erased entry.
std::shared_ptr<Tensor> SwiGLUBackwardReuseInput(
    std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> grad_output) {
  return SwiGLUBackwardImpl<true>(input, grad_output);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SWIGLU_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUForward)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackward)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackwardReuseInput)

#undef REGISTER_CUDA_SWIGLU_KERNEL
