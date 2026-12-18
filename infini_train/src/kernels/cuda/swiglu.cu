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

constexpr int kThreadsPerBlock = 256;

inline bool IsAligned16(const void *ptr) {
  return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;
}

template <typename T>
__device__ __forceinline__ T SwiGLUForwardElem(const T &gate, const T &up) {
  return Mul(up, Mul(gate, Sigmoid(gate)));
}

template <typename T>
__device__ __forceinline__ void SwiGLUBackwardElem(const T &gate, const T &up,
                                                   const T &grad, T &grad_gate,
                                                   T &grad_up) {
  const T sigmoid = Sigmoid(gate);
  grad_gate = Mul(
      grad, Mul(up, Mul(sigmoid, Add(T(1), Mul(gate, Sub(T(1), sigmoid))))));
  grad_up = Mul(grad, Mul(gate, sigmoid));
}

// blockIdx.y selects a row of `hidden` elements, blockIdx.x a tile of columns.
// Both dimensions are grid-strided to cover rows/columns beyond the grid
// limits.
inline dim3 MakeGrid(int64_t cols, int64_t rows) {
  const int64_t grid_x =
      std::min<int64_t>(CEIL_DIV(cols, kThreadsPerBlock), 65535);
  const int64_t grid_y = std::min<int64_t>(rows, 65535);
  return dim3(static_cast<unsigned int>(grid_x),
              static_cast<unsigned int>(grid_y));
}

template <typename T>
__global__ void SwiGLUForwardKernel(T *__restrict__ output,
                                    const T *__restrict__ input, int64_t hidden,
                                    int64_t rows) {
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const T *gate_row = input + row * 2 * hidden;
    const T *up_row = gate_row + hidden;
    T *out_row = output + row * hidden;
    for (int64_t col =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < hidden; col += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const T gate = gate_row[col];
      const T up = up_row[col];
      out_row[col] = SwiGLUForwardElem(gate, up);
    }
  }
}

template <typename T, int VecSize>
__global__ void SwiGLUForwardVectorizedKernel(T *__restrict__ output,
                                              const T *__restrict__ input,
                                              int64_t hidden, int64_t rows) {
  using VecT = aligned_vector<T, VecSize>;
  const int64_t cols_vec = hidden / VecSize;
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const T *gate_row = input + row * 2 * hidden;
    const T *up_row = gate_row + hidden;
    T *out_row = output + row * hidden;
    for (int64_t col_vec =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col_vec < cols_vec;
         col_vec += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const int64_t base = col_vec * VecSize;
      const VecT gate_vec = *reinterpret_cast<const VecT *>(gate_row + base);
      const VecT up_vec = *reinterpret_cast<const VecT *>(up_row + base);
      VecT out_vec;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        out_vec.val[i] = SwiGLUForwardElem(gate_vec.val[i], up_vec.val[i]);
      }
      *reinterpret_cast<VecT *>(out_row + base) = out_vec;
    }
  }
}

template <typename T, typename InputT, typename GradT>
__global__ void SwiGLUBackwardKernel(T *__restrict__ grad_input,
                                     const InputT *__restrict__ input,
                                     const GradT *__restrict__ grad_output,
                                     int64_t hidden, int64_t rows) {
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const InputT *gate_row = input + row * 2 * hidden;
    const InputT *up_row = gate_row + hidden;
    const GradT *grad_row = grad_output + row * hidden;
    T *grad_gate_row = grad_input + row * 2 * hidden;
    T *grad_up_row = grad_gate_row + hidden;
    for (int64_t col =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < hidden; col += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const T gate = Cast<T>(gate_row[col]);
      const T up = Cast<T>(up_row[col]);
      const T grad = Cast<T>(grad_row[col]);
      SwiGLUBackwardElem(gate, up, grad, grad_gate_row[col], grad_up_row[col]);
    }
  }
}

template <typename T, int VecSize>
__global__ void SwiGLUBackwardVectorizedKernel(
    T *__restrict__ grad_input, const T *__restrict__ input,
    const T *__restrict__ grad_output, int64_t hidden, int64_t rows) {
  using VecT = aligned_vector<T, VecSize>;
  const int64_t cols_vec = hidden / VecSize;
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const T *gate_row = input + row * 2 * hidden;
    const T *up_row = gate_row + hidden;
    const T *grad_row = grad_output + row * hidden;
    T *grad_gate_row = grad_input + row * 2 * hidden;
    T *grad_up_row = grad_gate_row + hidden;
    for (int64_t col_vec =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col_vec < cols_vec;
         col_vec += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const int64_t base = col_vec * VecSize;
      const VecT gate_vec = *reinterpret_cast<const VecT *>(gate_row + base);
      const VecT up_vec = *reinterpret_cast<const VecT *>(up_row + base);
      const VecT grad_vec = *reinterpret_cast<const VecT *>(grad_row + base);
      VecT grad_gate_vec;
      VecT grad_up_vec;
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        SwiGLUBackwardElem(gate_vec.val[i], up_vec.val[i], grad_vec.val[i],
                           grad_gate_vec.val[i], grad_up_vec.val[i]);
      }
      *reinterpret_cast<VecT *>(grad_gate_row + base) = grad_gate_vec;
      *reinterpret_cast<VecT *>(grad_up_row + base) = grad_up_vec;
    }
  }
}

template <typename T>
void LaunchSwiGLUForward(T *output, const T *input, int64_t hidden,
                         int64_t rows, cudaStream_t stream) {
  constexpr int kVec = kVecSize<T>;
  if (hidden % kVec == 0 && IsAligned16(input) && IsAligned16(output)) {
    SwiGLUForwardVectorizedKernel<T, kVec>
        <<<MakeGrid(hidden / kVec, rows), kThreadsPerBlock, 0, stream>>>(
            output, input, hidden, rows);
  } else {
    SwiGLUForwardKernel<T>
        <<<MakeGrid(hidden, rows), kThreadsPerBlock, 0, stream>>>(output, input,
                                                                  hidden, rows);
  }
}

template <typename T>
void LaunchSwiGLUBackwardSameDtype(T *grad_input, const T *input,
                                   const T *grad_output, int64_t hidden,
                                   int64_t rows, cudaStream_t stream) {
  constexpr int kVec = kVecSize<T>;
  if (hidden % kVec == 0 && IsAligned16(input) && IsAligned16(grad_output) &&
      IsAligned16(grad_input)) {
    SwiGLUBackwardVectorizedKernel<T, kVec>
        <<<MakeGrid(hidden / kVec, rows), kThreadsPerBlock, 0, stream>>>(
            grad_input, input, grad_output, hidden, rows);
  } else {
    SwiGLUBackwardKernel<T, T, T>
        <<<MakeGrid(hidden, rows), kThreadsPerBlock, 0, stream>>>(
            grad_input, input, grad_output, hidden, rows);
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
  const int64_t rows = output->NumElements() / hidden;
  if (rows == 0) {
    return output;
  }

  switch (input->Dtype()) {
    case DataType::kFLOAT32:
      LaunchSwiGLUForward(static_cast<float *>(output->DataPtr()),
                          static_cast<const float *>(input->DataPtr()), hidden,
                          rows, stream);
      break;
    case DataType::kBFLOAT16:
      LaunchSwiGLUForward(static_cast<nv_bfloat16 *>(output->DataPtr()),
                          static_cast<const nv_bfloat16 *>(input->DataPtr()),
                          hidden, rows, stream);
      break;
    default:
      LOG_LOC(FATAL, "CUDA SwiGLUForward: unsupported data type");
  }
  return output;
}

std::shared_ptr<Tensor> SwiGLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK(input->IsContiguous());
  CHECK(grad_output->IsContiguous());
  CHECK_GT(input->Dims().size(), 0);
  const int64_t hidden = input->Dims().back() / 2;
  CHECK_GT(hidden, 0);
  CHECK_EQ(grad_output->NumElements() * 2, input->NumElements());

  const DataType output_dtype =
      PromoteDataTypes(input->Dtype(), grad_output->Dtype());
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), output_dtype, input->GetDevice());
  auto device = input->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const int64_t rows = grad_output->NumElements() / hidden;
  if (rows == 0) {
    return grad_input;
  }

  if (input->Dtype() == DataType::kFLOAT32 &&
      grad_output->Dtype() == DataType::kFLOAT32) {
    LaunchSwiGLUBackwardSameDtype(
        static_cast<float *>(grad_input->DataPtr()),
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()), hidden, rows,
        stream);
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    LaunchSwiGLUBackwardSameDtype(
        static_cast<nv_bfloat16 *>(grad_input->DataPtr()),
        static_cast<const nv_bfloat16 *>(input->DataPtr()),
        static_cast<const nv_bfloat16 *>(grad_output->DataPtr()), hidden, rows,
        stream);
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kFLOAT32) {
    SwiGLUBackwardKernel<float, nv_bfloat16, float>
        <<<MakeGrid(hidden, rows), kThreadsPerBlock, 0, stream>>>(
            static_cast<float *>(grad_input->DataPtr()),
            static_cast<const nv_bfloat16 *>(input->DataPtr()),
            static_cast<const float *>(grad_output->DataPtr()), hidden, rows);
  } else if (input->Dtype() == DataType::kFLOAT32 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    SwiGLUBackwardKernel<float, float, nv_bfloat16>
        <<<MakeGrid(hidden, rows), kThreadsPerBlock, 0, stream>>>(
            static_cast<float *>(grad_input->DataPtr()),
            static_cast<const float *>(input->DataPtr()),
            static_cast<const nv_bfloat16 *>(grad_output->DataPtr()), hidden,
            rows);
  } else {
    LOG_LOC(FATAL, "CUDA SwiGLUBackward: unsupported data type combination");
  }
  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_SWIGLU_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUForward)
REGISTER_CUDA_SWIGLU_KERNEL(SwiGLUBackward)

#undef REGISTER_CUDA_SWIGLU_KERNEL
