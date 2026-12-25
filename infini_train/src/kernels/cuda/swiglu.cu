#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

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

struct alignas(8) Gate4 {
  nv_bfloat16 x[4];
};
struct alignas(16) Grad4 {
  float x[4];
};

// Each CTA processes 1024 channels from one row. A thread always reads
// both of its gate/up vectors before replacing either with a gradient.
template <bool Backward, bool Reuse = false>
__global__ void SwiGLU4(Gate4 *__restrict__ output,
                        const Gate4 *__restrict__ input,
                        const Grad4 *__restrict__ dy, unsigned width) {
  const unsigned row = blockIdx.y * width;
  const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned i = row + col;
  const unsigned j = row + i;
  const auto *src = Reuse ? output : input;
  const auto gate = src[j];
  const auto up = src[j + width];
  Gate4 left, right;
  if constexpr (Backward) {
    const auto grad = dy[i];
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const float g = Cast<float>(gate.x[lane]);
      const float u = Cast<float>(up.x[lane]);
      const float d = grad.x[lane];
      const float s = Sigmoid(g);
      left.x[lane] = Cast<nv_bfloat16>(
          Mul(d, Mul(u, Mul(s, Add(1.f, Mul(g, Sub(1.f, s)))))));
      right.x[lane] = Cast<nv_bfloat16>(Mul(d, Mul(g, s)));
    }
    output[j] = left;
    output[j + width] = right;
  } else {
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const auto g = gate.x[lane];
      left.x[lane] = Mul(up.x[lane], Mul(g, Sigmoid(g)));
    }
    output[i] = left;
  }
}

int SwiGLUMode() {
  static const int mode = [] {
    const char *p = std::getenv("INFINITRAIN_SWIGLU_MODE");
    return p ? std::atoi(p) : 7;
  }();
  return mode;
}

bool CanUseGate4(const Tensor &input, const Tensor *grad, int64_t hidden,
                 size_t n) {
  return n > 0 && n <= (1ull << 30) && hidden % 1024 == 0 && n % hidden == 0 &&
         n / hidden <= 65535 && input.NumElements() == n * 2 &&
         reinterpret_cast<uintptr_t>(input.DataPtr()) % 8 == 0 &&
         (!grad || reinterpret_cast<uintptr_t>(grad->DataPtr()) % 16 == 0);
}

template <typename T>
__global__ void SwiGLUForwardKernel(T *__restrict__ output,
                                    const T *__restrict__ input, int64_t hidden,
                                    size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const size_t row = idx / hidden;
    const size_t col = idx % hidden;
    const size_t input_base = row * 2 * hidden;
    const T gate = input[input_base + col];
    const T up = input[input_base + hidden + col];
    output[idx] = Mul(up, Mul(gate, Sigmoid(gate)));
  }
}

template <typename T, typename InputT, typename GradT, typename OutputT>
__global__ void SwiGLUBackwardKernel(OutputT *__restrict__ grad_input,
                                     const InputT *__restrict__ input,
                                     const GradT *__restrict__ grad_output,
                                     int64_t hidden, size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    const size_t row = idx / hidden;
    const size_t col = idx % hidden;
    const size_t input_base = row * 2 * hidden;
    const T gate = Cast<T>(input[input_base + col]);
    const T up = Cast<T>(input[input_base + hidden + col]);
    const T grad = Cast<T>(grad_output[idx]);
    const T sigmoid = Sigmoid(gate);
    grad_input[input_base + col] = Cast<OutputT>(Mul(
        grad, Mul(up, Mul(sigmoid, Add(T(1), Mul(gate, Sub(T(1), sigmoid)))))));
    grad_input[input_base + hidden + col] =
        Cast<OutputT>(Mul(grad, Mul(gate, sigmoid)));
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
  const dim3 block(ChooseBlockSize(num_elements));
  const dim3 grid(
      std::min(CEIL_DIV(num_elements, block.x), static_cast<size_t>(65535)));

  switch (input->Dtype()) {
    case DataType::kFLOAT32:
      SwiGLUForwardKernel<<<grid, block, 0, stream>>>(
          static_cast<float *>(output->DataPtr()),
          static_cast<const float *>(input->DataPtr()), hidden, num_elements);
      break;
    case DataType::kBFLOAT16:
      if ((SwiGLUMode() & 1) &&
          CanUseGate4(*input, nullptr, hidden, num_elements)) {
        const dim3 tiles(hidden / 1024, num_elements / hidden);
        SwiGLU4<false><<<tiles, 256, 0, stream>>>(
            static_cast<Gate4 *>(output->DataPtr()),
            static_cast<const Gate4 *>(input->DataPtr()), nullptr, hidden / 4);
        break;
      }
      SwiGLUForwardKernel<<<grid, block, 0, stream>>>(
          static_cast<nv_bfloat16 *>(output->DataPtr()),
          static_cast<const nv_bfloat16 *>(input->DataPtr()), hidden,
          num_elements);
      break;
    default:
      LOG_LOC(FATAL, "CUDA SwiGLUForward: unsupported data type");
  }
  return output;
}

namespace {
std::shared_ptr<Tensor> SwiGLUBackwardImpl(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool projection_grad,
    bool exclusive = false) {
  CHECK(input->IsContiguous());
  CHECK(grad_output->IsContiguous());
  CHECK_GT(input->Dims().size(), 0);
  const int64_t hidden = input->Dims().back() / 2;
  CHECK_GT(hidden, 0);
  CHECK_EQ(grad_output->NumElements() * 2, input->NumElements());

  const DataType output_dtype =
      projection_grad ? DataType::kBFLOAT16
                      : PromoteDataTypes(input->Dtype(), grad_output->Dtype());
  const bool packed = projection_grad && (SwiGLUMode() & 2) &&
                      CanUseGate4(*input, grad_output.get(), hidden,
                                  grad_output->NumElements());
  const bool reuse = packed && exclusive && (SwiGLUMode() & 4) &&
                     !input->SharesStorageWith(*grad_output);
  auto grad_input = reuse
                        ? input->Detach()
                        : std::make_shared<Tensor>(input->Dims(), output_dtype,
                                                   input->GetDevice());
  if (reuse) grad_input->MarkModified();
  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const size_t num_elements = grad_output->NumElements();
  const dim3 block(ChooseBlockSize(num_elements));
  const dim3 grid(
      std::min(CEIL_DIV(num_elements, block.x), static_cast<size_t>(65535)));

  if (projection_grad) {
    CHECK(input->Dtype() == DataType::kBFLOAT16);
    CHECK(grad_output->Dtype() == DataType::kFLOAT32);
    if (packed) {
      const dim3 tiles(hidden / 1024, num_elements / hidden);
      auto *out = static_cast<Gate4 *>(grad_input->DataPtr());
      const auto *dy = static_cast<const Grad4 *>(grad_output->DataPtr());
      if (reuse) {
        SwiGLU4<true, true>
            <<<tiles, 256, 0, stream>>>(out, nullptr, dy, hidden / 4);
      } else {
        SwiGLU4<true><<<tiles, 256, 0, stream>>>(
            out, static_cast<const Gate4 *>(input->DataPtr()), dy, hidden / 4);
      }
      return grad_input;
    }
    // Match the FP32 calculation and round once, at the GEMM input boundary.
    SwiGLUBackwardKernel<float><<<grid, block, 0, stream>>>(
        static_cast<nv_bfloat16 *>(grad_input->DataPtr()),
        static_cast<const nv_bfloat16 *>(input->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()), hidden,
        num_elements);
  } else if (input->Dtype() == DataType::kFLOAT32 &&
             grad_output->Dtype() == DataType::kFLOAT32) {
    SwiGLUBackwardKernel<float><<<grid, block, 0, stream>>>(
        static_cast<float *>(grad_input->DataPtr()),
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()), hidden,
        num_elements);
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    SwiGLUBackwardKernel<nv_bfloat16><<<grid, block, 0, stream>>>(
        static_cast<nv_bfloat16 *>(grad_input->DataPtr()),
        static_cast<const nv_bfloat16 *>(input->DataPtr()),
        static_cast<const nv_bfloat16 *>(grad_output->DataPtr()), hidden,
        num_elements);
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kFLOAT32) {
    SwiGLUBackwardKernel<float><<<grid, block, 0, stream>>>(
        static_cast<float *>(grad_input->DataPtr()),
        static_cast<const nv_bfloat16 *>(input->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()), hidden,
        num_elements);
  } else if (input->Dtype() == DataType::kFLOAT32 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    SwiGLUBackwardKernel<float><<<grid, block, 0, stream>>>(
        static_cast<float *>(grad_input->DataPtr()),
        static_cast<const float *>(input->DataPtr()),
        static_cast<const nv_bfloat16 *>(grad_output->DataPtr()), hidden,
        num_elements);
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

std::shared_ptr<Tensor> SwiGLUBackwardProjection(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  return SwiGLUBackwardImpl(input, grad_output, true);
}
std::shared_ptr<Tensor> SwiGLUBackwardExclusiveProjection(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &grad) {
  return SwiGLUBackwardImpl(input, grad, true, true);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SWIGLU_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUForward)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackward)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackwardProjection)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackwardExclusiveProjection)

#undef REGISTER_CUDA_SWIGLU_KERNEL
