#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/strided_layout.cuh"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void FillVec16Kernel(T *__restrict__ data, uint4 packed, T value,
                                size_t num_elements) {
  constexpr size_t kElemsPerVec = sizeof(uint4) / sizeof(T);
  const size_t num_vecs = num_elements / kElemsPerVec;
  auto *vec_ptr = reinterpret_cast<uint4 *>(data);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vecs; i += stride) {
    vec_ptr[i] = packed;
  }
  const size_t tail_start = num_vecs * kElemsPerVec;
  const size_t idx =
      tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    data[idx] = value;
  }
}

template <typename T>
__global__ void FillKernel(T *__restrict__ data, T value, size_t size,
                           StridedLayout view) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += stride) {
    data[view.Offset(idx)] = value;
  }
}

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const size_t num_elements = tensor->NumElements();
  if (num_elements == 0) {
    return;
  }

  constexpr int kThreads = 256;
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        // Fast path for all-zero bit patterns (preserves -0.0 sign bits).
        std::array<unsigned char, sizeof(T)> value_bytes{};
        std::memcpy(value_bytes.data(), &casted_value, sizeof(T));
        const bool all_zero_bits =
            std::all_of(value_bytes.begin(), value_bytes.end(),
                        [](unsigned char b) { return b == 0; });
        const bool dense = tensor->IsContiguous();
        if (dense && all_zero_bits) {
          CUDA_CHECK(cudaMemsetAsync(tensor->DataPtr(), 0,
                                     num_elements * sizeof(T), cuda_stream));
          return;
        }

        auto *ptr = static_cast<T *>(tensor->DataPtr());
        if constexpr (sizeof(uint4) % sizeof(T) == 0) {
          constexpr size_t kElemsPerVec = sizeof(uint4) / sizeof(T);
          if (dense && num_elements >= kElemsPerVec &&
              ((reinterpret_cast<uintptr_t>(ptr) & 15) == 0)) {
            std::array<unsigned char, sizeof(uint4)> packed_bytes{};
            for (size_t k = 0; k < kElemsPerVec; ++k) {
              std::memcpy(packed_bytes.data() + k * sizeof(T),
                          value_bytes.data(), sizeof(T));
            }
            uint4 packed{};
            std::memcpy(&packed, packed_bytes.data(), sizeof(uint4));
            const size_t num_vecs = num_elements / kElemsPerVec;
            const int num_blocks = static_cast<int>(
                std::min<size_t>((num_vecs + kThreads - 1) / kThreads, 65535));
            FillVec16Kernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
                ptr, packed, casted_value, num_elements);
            return;
          }
        }

        const int num_blocks = static_cast<int>(
            std::min<size_t>((num_elements + kThreads - 1) / kThreads, 65535));
        FillKernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
            ptr, casted_value, num_elements, DescribeLayout(tensor));
      },
      "CUDA Fill");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
