#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {

namespace {

template <typename T, int Width>
__global__ void FillVectorizedKernel(T *data, T value, size_t count) {
  CudaVector<T, Width> pack;
#pragma unroll
  for (int lane = 0; lane < Width; ++lane) pack.lanes[lane] = value;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < count / Width; i += step)
    reinterpret_cast<CudaVector<T, Width> *>(data)[i] = pack;
  if constexpr (Width > 1) {
    if (tid < count % Width) data[count - count % Width + tid] = value;
  }
}

template <typename T>
__global__ void FillStridedKernel(
    T *data, T value, size_t size,
    const INFINITRAIN_GRID_CONSTANT CudaUnaryLayout layout) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t i = idx; i < size;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    data[CudaOffset(i, layout.ndim, layout.out_strides, layout.in_strides)] =
        value;
}

}  // namespace

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  if (!tensor->NumElements()) return;
  const int threads_per_block = 256;
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        const auto count = tensor->NumElements();
        if (!tensor->IsContiguous()) {
          auto dims = tensor->Dims();
          size_t num_tokens = count;
          for (size_t i = 0; i < dims.size(); ++i) {
            if (!tensor->Strides()[i]) {
              num_tokens /= dims[i];
              dims[i] = 1;
            }
          }
          const auto layout = MakeCudaUnaryLayout(dims, tensor->Strides());
          const auto num_blocks =
              std::min<size_t>(CEIL_DIV(num_tokens, threads_per_block), 65535);
          FillStridedKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(tensor->DataPtr()), casted_value, num_tokens,
              layout);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
        const auto *bytes =
            reinterpret_cast<const unsigned char *>(&casted_value);
        if (std::all_of(bytes, bytes + sizeof(T),
                        [](unsigned char byte) { return byte == 0; })) {
          CUDA_CHECK(cudaMemsetAsync(tensor->DataPtr(), 0,
                                     tensor->SizeInBytes(), cuda_stream));
          return;
        }
        constexpr int width = 16 / sizeof(T);
        auto *data = static_cast<T *>(tensor->DataPtr());
        if (count >= width && reinterpret_cast<uintptr_t>(data) % 16 == 0) {
          const auto blocks = std::min<size_t>(
              CEIL_DIV(count / width, threads_per_block), 65535);
          FillVectorizedKernel<T, width>
              <<<blocks, threads_per_block, 0, cuda_stream>>>(
                  data, casted_value, count);
          CUDA_CHECK(cudaGetLastError());
        } else {
          const auto blocks =
              std::min<size_t>(CEIL_DIV(count, threads_per_block), 65535);
          FillVectorizedKernel<T, 1>
              <<<blocks, threads_per_block, 0, cuda_stream>>>(
                  data, casted_value, count);
          CUDA_CHECK(cudaGetLastError());
        }
      },
      "CUDA Fill");
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCUDA, Fill,
                                  infini_train::kernels::cuda::Fill, true,
                                  false, infini_train::MutatedArgs<0>())
