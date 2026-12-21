#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void TrilForwardKernel(const T *input, T *output, int64_t rows,
                                  int64_t cols, int64_t diagonal) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int64_t row = idx / cols;
  int64_t col = idx % cols;

  if (col - row <= diagonal) {
    output[idx] = input[idx];
  } else {
    output[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TrilForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);
  int64_t rows = input->Dims()[0];
  int64_t cols = input->Dims()[1];

  int threads_per_block = 256;
  int num_blocks = CheckedGridBlocks(rows * cols, threads_per_block,
                                     "CUDA TrilForward blocks");

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (output->NumElements() == 0) return output;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        TrilForwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), rows, cols, diagonal);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA TrilForward");

  return output;
}

template <typename T>
__global__ void TrilBackwardKernel(const T *grad_output, T *grad_input,
                                   int64_t rows, int64_t cols,
                                   int64_t diagonal) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int64_t row = idx / cols;
  int64_t col = idx % cols;

  if (col - row <= diagonal) {
    grad_input[idx] = grad_output[idx];
  } else {
    grad_input[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TrilBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  int64_t rows = grad_output->Dims()[0];
  int64_t cols = grad_output->Dims()[1];

  int threads_per_block = 256;
  int num_blocks = CheckedGridBlocks(rows * cols, threads_per_block,
                                     "CUDA TrilBackward blocks");

  auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                             grad_output->GetDevice());
  if (grad_input->NumElements() == 0) return grad_input;

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        TrilBackwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), rows, cols, diagonal);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA TrilBackward");

  return grad_input;
}

template <typename T>
__global__ void TriuForwardKernel(const T *input, T *output, int64_t rows,
                                  int64_t cols, int64_t diagonal) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int64_t row = idx / cols;
  int64_t col = idx % cols;

  if (col - row >= diagonal) {
    output[idx] = input[idx];
  } else {
    output[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TriuForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  CHECK_EQ(input->Dims().size(), 2);
  int64_t rows = input->Dims()[0];
  int64_t cols = input->Dims()[1];

  int threads_per_block = 256;
  int num_blocks = CheckedGridBlocks(rows * cols, threads_per_block,
                                     "CUDA TriuForward blocks");

  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (output->NumElements() == 0) return output;

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        TriuForwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), rows, cols, diagonal);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA TriuForward");

  return output;
}

template <typename T>
__global__ void TriuBackwardKernel(const T *grad_output, T *grad_input,
                                   int64_t rows, int64_t cols,
                                   int64_t diagonal) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }

  int64_t row = idx / cols;
  int64_t col = idx % cols;

  if (col - row >= diagonal) {
    grad_input[idx] = grad_output[idx];
  } else {
    grad_input[idx] = T(0);
  }
}

std::shared_ptr<Tensor> TriuBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  int64_t rows = grad_output->Dims()[0];
  int64_t cols = grad_output->Dims()[1];

  int threads_per_block = 256;
  int num_blocks = CheckedGridBlocks(rows * cols, threads_per_block,
                                     "CUDA TriuBackward blocks");

  auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(grad_output->Dims(), dtype,
                                             grad_output->GetDevice());
  if (grad_input->NumElements() == 0) return grad_input;

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [=]<typename T>() {
        TriuBackwardKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), rows, cols, diagonal);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA TriuBackward");

  return grad_input;
}

template <typename T>
__global__ void TransposeForwardKernel(
    const T *input, T *output, int64_t count,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout layout) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const auto offset =
        CudaOffset(index, layout.ndim, layout.out_strides, layout.in_strides);
    output[index] = input[offset];
  }
}

std::shared_ptr<Tensor> TransposeForward(const std::shared_ptr<Tensor> &input,
                                         int64_t dim0, int64_t dim1) {
  auto dims = input->Dims();
  dim0 = layout::NormalizeDim(dim0, dims.size());
  dim1 = layout::NormalizeDim(dim1, dims.size());
  std::swap(dims[dim0], dims[dim1]);
  const auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(dims, input->Dtype(), device);
  const int64_t count = input->NumElements();
  if (!count) return output;

  // Pass the collapsed layout as a kernel argument. Swapping source strides
  // expresses the permutation without allocating device-side metadata.
  auto strides = input->Strides();
  std::swap(strides[dim0], strides[dim1]);
  const auto mapping = MakeCudaUnaryLayout(dims, strides);
  constexpr int threads = 256;
  const int blocks =
      CheckedGridBlocks(count, threads, "CUDA TransposeForward blocks");
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        TransposeForwardKernel<<<blocks, threads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), count, mapping);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA TransposeForward");
  return output;
}

std::shared_ptr<Tensor> TransposeBackward(
    const std::shared_ptr<Tensor> &grad_output, int64_t dim0, int64_t dim1) {
  return TransposeForward(grad_output, dim1, dim0);
}

namespace {
struct DenseMask {};

template <typename T, bool strided, typename Layout>
__global__ void MaskKernel(const T *src, const T *mask, T *dst, T value,
                           int64_t count, bool lead, int64_t period,
                           const INFINITRAIN_GRID_CONSTANT Layout layout) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t src_off, mask_off;
    if constexpr (strided) {
      CudaOffsets2(i, layout.ndim, layout.out_strides, layout.a_strides,
                   layout.b_strides, src_off, mask_off);
    } else {
      src_off = i;
      mask_off = lead ? i / period : i % period;
    }
    dst[i] = mask[mask_off] == T(1) ? value : src[src_off];
  }
}

std::shared_ptr<Tensor> ApplyMask(const std::shared_ptr<Tensor> &input,
                                  const std::shared_ptr<Tensor> &mask,
                                  float value) {
  const auto &dims = input->Dims();
  const auto &mask_dims = mask->Dims();
  const bool lead =
      layout::DecideMaskMode(dims, mask_dims) == layout::MaskMode::kLead;
  const size_t start = lead ? 0 : dims.size() - mask_dims.size();
  const auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(dims, dtype, input->GetDevice());
  if (output->NumElements() == 0) return output;
  const auto cast_mask =
      mask->Dtype() == dtype ? mask : std::make_shared<Tensor>(mask->To(dtype));
  const bool dense =
      input->IsContiguous() && cast_mask->IsContiguous() &&
      std::equal(mask_dims.begin(), mask_dims.end(), dims.begin() + start);
  const int64_t count = output->NumElements();
  const int64_t period =
      lead ? count / mask->NumElements() : mask->NumElements();
  const auto device = input->GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const int blocks =
      static_cast<int>(std::min<int64_t>((count - 1) / 256 + 1, 65535));
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [&]<typename T>() {
        auto launch = [&]<bool strided>(const auto &layout) {
          MaskKernel<T, strided><<<blocks, 256, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(cast_mask->DataPtr()),
              static_cast<T *>(output->DataPtr()), common::cuda::Cast<T>(value),
              count, lead, period, layout);
          CUDA_CHECK(cudaGetLastError());
        };
        if (dense) {
          launch.template operator()<false>(DenseMask{});
        } else {
          auto shape = mask_dims;
          auto strides = cast_mask->Strides();
          if (lead) {
            shape.resize(dims.size(), 1);
            strides.resize(dims.size(), 0);
          }
          launch.template operator()<true>(MakeCudaBinaryBroadcastLayout(
              dims, {dims, input->Strides()}, {shape, strides}));
        }
      },
      "CUDA Mask");
  return output;
}
}  // namespace

std::shared_ptr<Tensor> MaskForward(const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &mask,
                                    float value) {
  return ApplyMask(input, mask, value);
}

std::shared_ptr<Tensor> MaskBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &mask) {
  return ApplyMask(grad_output, mask, 0.0f);
}

template <typename T>
__global__ void RepeatInterleaveForwardKernel(const T *input, T *output,
                                              int64_t outer, int64_t dim_size,
                                              int64_t inner, int64_t repeat) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = outer * dim_size * repeat * inner;
  if (idx >= total) {
    return;
  }

  int64_t i = idx / inner;
  int64_t j = idx % inner;

  int64_t o = i / (dim_size * repeat);
  int64_t di = (i / repeat) % dim_size;

  output[idx] = input[(o * dim_size + di) * inner + j];
}

std::shared_ptr<Tensor> RepeatInterleaveForward(
    const std::shared_ptr<Tensor> &input, int64_t repeat, int64_t dim) {
  CHECK_GT(repeat, 0);
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input->Dims().size());

  const auto &input_dims = input->Dims();
  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t{1},
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  std::vector<int64_t> output_dims = input_dims;
  output_dims[dim] =
      CheckedMulInt64(dim_size, repeat, "CUDA RepeatInterleave dimension");
  const int64_t total_elements = layout::Numel(output_dims);
  int threads_per_block = 256;
  int num_blocks = CheckedGridBlocks(total_elements, threads_per_block,
                                     "CUDA RepeatInterleaveForward blocks");
  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

  if (total_elements == 0) return output;
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        RepeatInterleaveForwardKernel<<<num_blocks, threads_per_block, 0,
                                        cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), outer, dim_size, inner,
            repeat);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA RepeatInterleaveForward");

  return output;
}

template <typename T>
__global__ void RepeatInterleaveBackwardKernel(const T *grad_output,
                                               T *grad_input, int64_t outer,
                                               int64_t dim_size, int64_t inner,
                                               int64_t repeat) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = outer * dim_size * inner;
  if (idx >= total) {
    return;
  }

  int64_t i = idx / inner;
  int64_t j = idx % inner;

  int64_t o = i / dim_size;
  int64_t di = i % dim_size;

  using Acc = std::conditional_t<
      std::is_integral_v<T>, uint64_t,
      std::conditional_t<std::is_same_v<T, double>, double, float>>;
  Acc sum = Acc(0);
  for (int64_t r = 0; r < repeat; ++r) {
    int64_t out_idx = ((o * dim_size * repeat + di * repeat + r) * inner) + j;
    sum += common::cuda::Cast<Acc>(grad_output[out_idx]);
  }
  grad_input[idx] = common::cuda::Cast<T>(sum);
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t dim) {
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());

  const int64_t total_elements = layout::Numel(input_dims);
  int threads_per_block = 256;
  int num_blocks = CheckedGridBlocks(total_elements, threads_per_block,
                                     "CUDA RepeatInterleaveBackward blocks");
  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  if (grad_input->NumElements() == 0) return grad_input;

  const int64_t outer =
      std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t{1},
                      std::multiplies<int64_t>());
  const int64_t inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const int64_t dim_size = input_dims[dim];

  int64_t repeat = grad_output->Dims()[dim] / dim_size;
  CHECK_EQ(grad_output->Dims()[dim], dim_size * repeat);

  if (repeat == 0) {
    grad_input->Fill(0.0);
    return grad_input;
  }

  auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        RepeatInterleaveBackwardKernel<<<num_blocks, threads_per_block, 0,
                                         cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), outer, dim_size, inner,
            repeat);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA RepeatInterleaveBackward");

  return grad_input;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_TRANSFORM_KERNEL(kernel_name)         \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name, false, false)

REGISTER_CUDA_TRANSFORM_KERNEL(TrilForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TrilBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(TriuForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TriuBackward)
REGISTER_CUDA_TRANSFORM_KERNEL(TransposeForward)
REGISTER_CUDA_TRANSFORM_KERNEL(TransposeBackward)
REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA,
                                  MaskForward,
                                  infini_train::kernels::cuda::MaskForward,
                                  true, false)
REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA,
                                  MaskBackward,
                                  infini_train::kernels::cuda::MaskBackward,
                                  true, false)
REGISTER_CUDA_TRANSFORM_KERNEL(RepeatInterleaveForward)
REGISTER_CUDA_TRANSFORM_KERNEL(RepeatInterleaveBackward)

#undef REGISTER_CUDA_TRANSFORM_KERNEL
