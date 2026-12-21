#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"
#include "infini_train/src/tensor_access.h"

namespace infini_train::kernels::cuda {
namespace {
using namespace infini_train::common::cuda;

struct DenseRows {};

__device__ int64_t RowBase(DenseRows, size_t row, size_t row_size) {
  return static_cast<int64_t>(row * row_size);
}

__device__ int64_t RowBase(const CudaUnaryLayout &layout, size_t row, size_t) {
  return CudaOffset(row, layout.ndim, layout.out_strides, layout.in_strides);
}

template <typename T>
__device__ void SwiGLUBackwardLane(T gate, T up, T grad, T &dgate, T &dup) {
  const T sigmoid = Sigmoid(gate);
  dgate = Mul(grad,
              Mul(up, Mul(sigmoid, Add(T(1), Mul(gate, Sub(T(1), sigmoid))))));
  dup = Mul(grad, Mul(gate, sigmoid));
}

// One thread owns Width adjacent hidden units for both halves of a logical row.
template <bool Backward, int Width, typename T, typename InputT, typename GradT,
          typename Rows>
__global__ void SwiGLUVecKernel(
    T *output, const InputT *input, const GradT *grad, size_t hidden,
    size_t rows, const INFINITRAIN_GRID_CONSTANT Rows input_rows,
    const INFINITRAIN_GRID_CONSTANT Rows grad_rows) {
  using InputPack = CudaVector<InputT, Width>;
  using GradPack = CudaVector<GradT, Width>;
  using OutputPack = CudaVector<T, Width>;
  const size_t vectors = hidden / Width;
  for (size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       row < rows; row += static_cast<size_t>(gridDim.y) * blockDim.y) {
    const auto base = RowBase(input_rows, row, 2 * hidden);
    const auto *gates = reinterpret_cast<const InputPack *>(input + base);
    const auto *ups =
        reinterpret_cast<const InputPack *>(input + base + hidden);
    const GradPack *grad_row = nullptr;
    if constexpr (Backward) {
      grad_row = reinterpret_cast<const GradPack *>(
          grad + RowBase(grad_rows, row, hidden));
    }
    for (size_t col =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < vectors; col += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const InputPack gates_vec = gates[col];
      const InputPack ups_vec = ups[col];
      OutputPack result;
      if constexpr (Backward) {
        const GradPack grads = grad_row[col];
        OutputPack dup;
#pragma unroll
        for (int i = 0; i < Width; ++i) {
          SwiGLUBackwardLane(Cast<T>(gates_vec.lanes[i]),
                             Cast<T>(ups_vec.lanes[i]), Cast<T>(grads.lanes[i]),
                             result.lanes[i], dup.lanes[i]);
        }
        auto *out_row =
            reinterpret_cast<OutputPack *>(output + row * 2 * hidden);
        out_row[col] = result;
        out_row[vectors + col] = dup;
      } else {
#pragma unroll
        for (int i = 0; i < Width; ++i) {
          const T gate = gates_vec.lanes[i];
          result.lanes[i] = Mul(ups_vec.lanes[i], Mul(gate, Sigmoid(gate)));
        }
        reinterpret_cast<OutputPack *>(output)[row * vectors + col] = result;
      }
    }
  }
}

template <bool Backward, typename T, typename InputT, typename GradT>
__global__ void SwiGLUStridedKernel(
    T *output, const InputT *input, const GradT *grad, size_t hidden,
    size_t count, const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout in_layout,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout grad_layout) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const size_t gate_idx = i + (i / hidden) * hidden;
    const auto gate_offset = CudaOffset(
        gate_idx, in_layout.ndim, in_layout.out_strides, in_layout.in_strides);
    const auto up_offset =
        CudaOffset(gate_idx + hidden, in_layout.ndim, in_layout.out_strides,
                   in_layout.in_strides);
    const T gate = Cast<T>(input[gate_offset]);
    const T up = Cast<T>(input[up_offset]);
    if constexpr (Backward) {
      const auto grad_offset = CudaOffset(
          i, grad_layout.ndim, grad_layout.out_strides, grad_layout.in_strides);
      SwiGLUBackwardLane(gate, up, Cast<T>(grad[grad_offset]), output[gate_idx],
                         output[gate_idx + hidden]);
    } else {
      output[i] = Mul(up, Mul(gate, Sigmoid(gate)));
    }
  }
}

CudaUnaryLayout OuterRows(const Tensor &tensor) {
  const size_t outer_rank = tensor.Dims().size() - 1;
  return MakeCudaUnaryLayout(std::span(tensor.Dims()).first(outer_rank),
                             std::span(tensor.Strides()).first(outer_rank));
}

bool HasAlignedRows(const Tensor &tensor, int width, size_t bytes) {
  return reinterpret_cast<uintptr_t>(tensor.DataPtr()) % (width * bytes) == 0 &&
         (tensor.IsContiguous() ||
          std::all_of(tensor.Strides().begin(), tensor.Strides().end() - 1,
                      [width](int64_t stride) { return stride % width == 0; }));
}

template <bool Backward, int Width, typename T, typename InputT, typename GradT,
          typename Rows>
void LaunchRows(T *out, const InputT *in, const GradT *dy, size_t rows,
                size_t hidden, Rows input_rows, Rows grad_rows,
                cudaStream_t stream) {
  const unsigned int lanes = hidden / Width < 64 ? 32 : 256;
  const dim3 block(lanes, 256 / lanes);
  const dim3 grid(static_cast<unsigned int>(
                      std::min<size_t>(CEIL_DIV(hidden / Width, lanes), 65535)),
                  static_cast<unsigned int>(
                      std::min<size_t>(CEIL_DIV(rows, block.y), 65535)));
  SwiGLUVecKernel<Backward, Width><<<grid, block, 0, stream>>>(
      out, in, dy, hidden, rows, input_rows, grad_rows);
  CUDA_CHECK(cudaGetLastError());
}

template <bool Backward, typename T, typename InputT, typename GradT = T>
void LaunchSwiGLU(Tensor &output, const Tensor &input, const Tensor *grad) {
  const size_t count = input.NumElements() / 2;
  if (!count) return;
  const size_t hidden = input.Dims().back() / 2;
  const size_t rows = count / hidden;
  const auto device = input.GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  auto *out = static_cast<T *>(output.DataPtr());
  const auto *in = static_cast<const InputT *>(input.DataPtr());
  const auto *dy =
      Backward ? static_cast<const GradT *>(grad->DataPtr()) : nullptr;
  const bool dense =
      input.IsContiguous() && (!Backward || grad->IsContiguous());
  if (!dense &&
      (input.Strides().back() != 1 ||
       (Backward && (grad->Dims().empty() ||
                     grad->Dims().back() != static_cast<int64_t>(hidden) ||
                     grad->Strides().back() != 1)))) {
    const auto in_layout = MakeCudaUnaryLayout(input.Dims(), input.Strides());
    const auto grad_layout =
        Backward ? MakeCudaUnaryLayout(grad->Dims(), grad->Strides())
                 : CudaUnaryLayout{};
    const auto grid = static_cast<unsigned int>(
        std::min<size_t>(CEIL_DIV(count, 256), 65535));
    SwiGLUStridedKernel<Backward><<<grid, 256, 0, stream>>>(
        out, in, dy, hidden, count, in_layout, grad_layout);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  constexpr int width = 16 / sizeof(T);
  const bool vectorize =
      hidden % width == 0 && HasAlignedRows(input, width, sizeof(InputT)) &&
      HasAlignedRows(output, width, sizeof(T)) &&
      (!Backward || HasAlignedRows(*grad, width, sizeof(GradT)));
  auto launch = [&](auto input_rows, auto grad_rows) {
    if (vectorize) {
      LaunchRows<Backward, width>(out, in, dy, rows, hidden, input_rows,
                                  grad_rows, stream);
    } else {
      LaunchRows<Backward, 1>(out, in, dy, rows, hidden, input_rows, grad_rows,
                              stream);
    }
  };
  if (dense) {
    launch(DenseRows{}, DenseRows{});
  } else {
    launch(OuterRows(input), Backward ? OuterRows(*grad) : CudaUnaryLayout{});
  }
}

}  // namespace

std::shared_ptr<Tensor> SwiGLUForward(const std::shared_ptr<Tensor> &input) {
  if (!input) throw std::invalid_argument("SwiGLUForward requires input");
  auto dims = input->Dims();
  if (dims.empty() || dims.back() <= 0 || dims.back() % 2 != 0)
    throw std::invalid_argument(
        "SwiGLUForward requires a positive, even last input dimension");
  dims.back() /= 2;
  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  switch (input->Dtype()) {
    case DataType::kFLOAT32:
      LaunchSwiGLU<false, float, float>(*output, *input, nullptr);
      break;
    case DataType::kBFLOAT16:
      LaunchSwiGLU<false, nv_bfloat16, nv_bfloat16>(*output, *input, nullptr);
      break;
    default:
      throw std::invalid_argument("CUDA SwiGLUForward: unsupported data type");
  }
  return output;
}

template <bool InPlace>
std::shared_ptr<Tensor> SwiGLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  if (!input || !grad_output) {
    throw std::invalid_argument(
        "SwiGLUBackward requires input and grad_output");
  }
  if (input->Dims().empty() || input->Dims().back() <= 0 ||
      input->Dims().back() % 2 != 0) {
    throw std::invalid_argument(
        "SwiGLUBackward requires a positive, even last input dimension");
  }
  if (input->GetDevice() != grad_output->GetDevice()) {
    throw std::invalid_argument(
        "SwiGLUBackward requires input and grad_output on the same device");
  }
  auto expected_grad_dims = input->Dims();
  expected_grad_dims.back() /= 2;
  if (expected_grad_dims != grad_output->Dims()) {
    throw std::invalid_argument("SwiGLUBackward grad_output shape mismatch");
  }
  std::shared_ptr<Tensor> output;
  if constexpr (InPlace) {
    // Each lane reads its gate and up values before writing both gradients.
    // A dense packed input gives these two addresses a single owner.
    if (!input->IsContiguous() || input->HasInternalOverlap() ||
        input->requires_grad() || input->Dtype() != grad_output->Dtype() ||
        (input->Dtype() != DataType::kFLOAT32 &&
         input->Dtype() != DataType::kBFLOAT16) ||
        !TensorAccess::HasUniqueStorage(*input) ||
        TensorAccess::StorageRangesOverlap(*input, *grad_output)) {
      throw std::invalid_argument(
          "SwiGLUBackwardInPlace requires a contiguous, detached input with "
          "unique, non-overlapping storage and matching FP32 or BF16 "
          "gradients");
    }
    TensorAccess::BumpVersion(*input);
    output = input;
  } else {
    const auto dtype = PromoteDataTypes(input->Dtype(), grad_output->Dtype());
    output = std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  }
  if (input->Dtype() == DataType::kFLOAT32 &&
      grad_output->Dtype() == DataType::kFLOAT32) {
    LaunchSwiGLU<true, float, float, float>(*output, *input, grad_output.get());
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    LaunchSwiGLU<true, nv_bfloat16, nv_bfloat16, nv_bfloat16>(
        *output, *input, grad_output.get());
  } else if (input->Dtype() == DataType::kBFLOAT16 &&
             grad_output->Dtype() == DataType::kFLOAT32) {
    LaunchSwiGLU<true, float, nv_bfloat16, float>(*output, *input,
                                                  grad_output.get());
  } else if (input->Dtype() == DataType::kFLOAT32 &&
             grad_output->Dtype() == DataType::kBFLOAT16) {
    LaunchSwiGLU<true, float, float, nv_bfloat16>(*output, *input,
                                                  grad_output.get());
  } else {
    throw std::invalid_argument(
        "CUDA SwiGLUBackward: unsupported data type combination");
  }
  return output;
}

constexpr auto kSwiGLUDtypes =
    AllowedDtypes<DataType::kFLOAT32, DataType::kBFLOAT16>();
constexpr auto kSwiGLUCapabilities = DtypeCapabilities(true, kSwiGLUDtypes);
constexpr auto kSwiGLUInPlaceCapabilities = DtypeCapabilities(
    true, kSwiGLUDtypes, MutatedArgs<0>(), ContiguousArgs<0>());
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCUDA, SwiGLUForward,
    infini_train::kernels::cuda::SwiGLUForward,
    infini_train::kernels::cuda::kSwiGLUCapabilities)
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCUDA, SwiGLUBackward,
    infini_train::kernels::cuda::SwiGLUBackward<false>,
    infini_train::kernels::cuda::kSwiGLUCapabilities)
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCUDA, SwiGLUBackwardInPlace,
    infini_train::kernels::cuda::SwiGLUBackward<true>,
    infini_train::kernels::cuda::kSwiGLUInPlaceCapabilities)
