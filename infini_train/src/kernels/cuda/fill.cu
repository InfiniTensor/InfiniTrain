#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {

template <typename T, int N>
struct __align__(sizeof(T) * N) FillAlignedVec {
  T val[N];
};

template <typename T, int VecSize>
__global__ void FillContiguousVecKernel(T *__restrict__ data, T value,
                                        size_t size) {
  using VecT = FillAlignedVec<T, VecSize>;
  VecT v;
#pragma unroll
  for (int i = 0; i < VecSize; ++i) {
    v.val[i] = value;
  }

  const size_t num_vecs = size / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    *reinterpret_cast<VecT *>(data + vid * VecSize) = v;
  }

  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < size; idx += grid_stride) {
    data[idx] = value;
  }
}

template <typename T>
__global__ void FillContiguousKernel(T *__restrict__ data, T value,
                                     size_t size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < size) {
    data[idx] = value;
  }
}

template <typename T>
__global__ void FillStridedInlineKernel(T *__restrict__ data, T value,
                                        StridedIndex layout, size_t size) {
  size_t remaining = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (remaining >= size) {
    return;
  }
  size_t storage_index = 0;
  for (int dim = layout.rank; dim > 0; --dim) {
    const size_t extent = static_cast<size_t>(layout.sizes[dim - 1]);
    const size_t index = remaining % extent;
    remaining /= extent;
    if (layout.strides[dim - 1] == 0 && index != 0) {
      return;
    }
    storage_index += index * static_cast<size_t>(layout.strides[dim - 1]);
  }
  data[storage_index] = value;
}

template <typename T>
__global__ void FillHighRankKernel(T *data, T value, const int64_t *dims,
                                   const int64_t *strides, int64_t rank,
                                   size_t size) {
  size_t remaining = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (remaining < size) {
    size_t storage_index = 0;
    for (int64_t dim = rank; dim > 0; --dim) {
      const size_t extent = static_cast<size_t>(dims[dim - 1]);
      const size_t index = remaining % extent;
      remaining /= extent;
      if (strides[dim - 1] == 0 && index != 0) {
        return;
      }
      storage_index += index * static_cast<size_t>(strides[dim - 1]);
    }
    data[storage_index] = value;
  }
}

template <typename T>
bool IsAllZeroBits(const T &val) {
  unsigned char bytes[sizeof(T)];
  std::memcpy(bytes, &val, sizeof(T));
  for (size_t i = 0; i < sizeof(T); ++i) {
    if (bytes[i] != 0) {
      return false;
    }
  }
  return true;
}

}  // namespace

// TODO(dcj): refactor Fill kernel with elementwise template
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const size_t num_tokens = tensor->NumElements();
  if (num_tokens == 0) {
    return;
  }
  constexpr int kThreadsPerBlock = 256;
  constexpr size_t kMaxGrid = 65535;
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  CHECK_EQ(dims.size(), strides.size());

  if (tensor->IsContiguous() || dims.empty()) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          if (IsAllZeroBits(casted_value)) {
            cudaMemsetAsync(tensor->DataPtr(), 0, tensor->SizeInBytes(),
                            cuda_stream);
            return;
          }
          auto *data = static_cast<T *>(tensor->DataPtr());
          constexpr int kVec = (sizeof(T) <= 16) ? (16 / sizeof(T)) : 1;
          if constexpr ((std::is_same_v<T, float> ||
                         std::is_same_v<T, nv_bfloat16> ||
                         std::is_same_v<T, half> ||
                         std::is_same_v<T, int64_t>)&&kVec > 1) {
            if (num_tokens >= static_cast<size_t>(kVec) &&
                reinterpret_cast<uintptr_t>(data) % 16 == 0) {
              const size_t num_vecs = num_tokens / kVec;
              const size_t grid = std::min(
                  CEIL_DIV(num_vecs, static_cast<size_t>(kThreadsPerBlock)),
                  kMaxGrid);
              FillContiguousVecKernel<T, kVec>
                  <<<grid, kThreadsPerBlock, 0, cuda_stream>>>(
                      data, casted_value, num_tokens);
              return;
            }
          }
          const int num_blocks = static_cast<int>(
              (num_tokens + kThreadsPerBlock - 1) / kThreadsPerBlock);
          FillContiguousKernel<T>
              <<<num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
                  data, casted_value, num_tokens);
        },
        "CUDA Fill");
    return;
  }

  const int num_blocks =
      static_cast<int>((num_tokens + kThreadsPerBlock - 1) / kThreadsPerBlock);

  if (dims.size() <= StridedIndex::kMaxRank) {
    StridedIndex layout;
    layout.rank = static_cast<int>(dims.size());
    for (int i = 0; i < layout.rank; ++i) {
      layout.sizes[i] = dims[i];
      layout.strides[i] = strides[i];
    }
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          FillStridedInlineKernel<T>
              <<<num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
                  static_cast<T *>(tensor->DataPtr()), casted_value, layout,
                  num_tokens);
        },
        "CUDA Fill");
    return;
  }

  int64_t *metadata = nullptr;
  cudaMallocAsync(&metadata, 2 * dims.size() * sizeof(int64_t), cuda_stream);
  cudaMemcpyAsync(metadata, dims.data(), dims.size() * sizeof(int64_t),
                  cudaMemcpyHostToDevice, cuda_stream);
  cudaMemcpyAsync(metadata + dims.size(), strides.data(),
                  strides.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
                  cuda_stream);

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        FillHighRankKernel<T><<<num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
            static_cast<T *>(tensor->DataPtr()), casted_value, metadata,
            metadata + dims.size(), static_cast<int64_t>(dims.size()),
            num_tokens);
      },
      "CUDA Fill");
  cudaFreeAsync(metadata, cuda_stream);
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
