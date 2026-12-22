#include <algorithm>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {
namespace {

template <typename T>
__global__ void StridedCopyKernel(const T *input, T *output, size_t count,
                                  StrideLayout layout,
                                  StrideLayout destination) {
  for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += gridDim.x * blockDim.x) {
    output[destination.Offset(index)] = input[layout.Offset(index)];
  }
}

constexpr int kTile = 32;
constexpr int kTileRows = 8;

// Copies [batch, rows, cols] with source strides {batch_stride, 1, col_stride}
// into a dense output through a shared tile, so that both the strided reads
// and the dense writes are coalesced.
template <typename T>
__global__ void TransposeCopyKernel(const T *input, T *output, int64_t rows,
                                    int64_t cols, int64_t batch_stride,
                                    int64_t col_stride) {
  __shared__ alignas(T) unsigned char storage[kTile * (kTile + 1) * sizeof(T)];
  auto *tile = reinterpret_cast<T *>(storage);
  const int64_t row0 = static_cast<int64_t>(blockIdx.y) * kTile;
  const int64_t col0 = static_cast<int64_t>(blockIdx.x) * kTile;
  input += blockIdx.z * batch_stride;
  output += blockIdx.z * rows * cols;
  for (int k = threadIdx.y; k < kTile; k += kTileRows) {
    const int64_t row = row0 + threadIdx.x, col = col0 + k;
    if (row < rows && col < cols)
      tile[k * (kTile + 1) + threadIdx.x] = input[row + col * col_stride];
  }
  __syncthreads();
  for (int k = threadIdx.y; k < kTile; k += kTileRows) {
    const int64_t row = row0 + k, col = col0 + threadIdx.x;
    if (row < rows && col < cols)
      output[row * cols + col] = tile[threadIdx.x * (kTile + 1) + k];
  }
}

struct TransposeShape {
  int64_t batch = 1, rows = 0, cols = 0, batch_stride = 0, col_stride = 0;
};

// Recognizes a source whose unit-stride axis is the second-to-last merged axis,
// the layout left by transposing the two innermost axes of a dense tensor.
bool AsTranspose(const StrideLayout &layout, TransposeShape &shape) {
  const int rank = layout.rank;
  if (rank != 2 && rank != 3) return false;
  if (layout.strides[rank - 2] != 1 || layout.strides[rank - 1] <= 1)
    return false;
  shape.rows = layout.sizes[rank - 2];
  shape.cols = layout.sizes[rank - 1];
  shape.col_stride = layout.strides[rank - 1];
  if (rank == 3) {
    shape.batch = layout.sizes[0];
    shape.batch_stride = layout.strides[0];
  }
  return shape.batch <= 65535 && 1 + (shape.rows - 1) / kTile <= 65535 &&
         1 + (shape.cols - 1) / kTile <= INT32_MAX;
}
}  // namespace

void StridedCopyInto(const std::shared_ptr<Tensor> &input,
                     const std::shared_ptr<Tensor> &output) {
  CHECK(input->Dims() == output->Dims() && input->Dtype() == output->Dtype() &&
        input->GetDevice() == output->GetDevice());
  const auto &dims = input->Dims();
  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  const size_t count = input->NumElements();
  if (!count) return;
  const auto source = stride::PrepareCopySource(input, output);
  if (dims.size() > 8 && (!source->IsContiguous() || !output->IsContiguous())) {
    for (int64_t index = 0; index < dims.front(); ++index)
      StridedCopyInto(LeadingSlice(source, index), LeadingSlice(output, index));
    return;
  }
  StrideFeedback::Instance().RecordCopy(*source);
  auto layout = LayoutOf(source);
  auto stream = static_cast<core::cuda::CudaStream *>(
                    core::GetDeviceGuardImpl(device.type())->GetStream(device))
                    ->cuda_stream();
  const int blocks = std::min<size_t>(1 + (count - 1) / 256, 65535);
  TransposeShape transpose;
  const bool tiled = output->IsContiguous() && AsTranspose(layout, transpose);
  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        if (tiled) {
          const dim3 grid(1 + (transpose.cols - 1) / kTile,
                          1 + (transpose.rows - 1) / kTile, transpose.batch);
          TransposeCopyKernel<<<grid, dim3(kTile, kTileRows), 0, stream>>>(
              static_cast<const T *>(source->DataPtr()),
              static_cast<T *>(output->DataPtr()), transpose.rows,
              transpose.cols, transpose.batch_stride, transpose.col_stride);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
        StridedCopyKernel<<<blocks, 256, 0, stream>>>(
            static_cast<const T *>(source->DataPtr()),
            static_cast<T *>(output->DataPtr()), count, layout,
            LayoutOf(output));
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA StridedCopy");
}

std::shared_ptr<Tensor> StridedCopy(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  StridedCopyInto(input, output);
  return output;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, StridedCopy,
                infini_train::kernels::cuda::StridedCopy)
REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, StridedCopy)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, StridedCopyInto,
                infini_train::kernels::cuda::StridedCopyInto)
REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, StridedCopyInto)
