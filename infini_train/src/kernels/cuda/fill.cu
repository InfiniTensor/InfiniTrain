#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/strided_layout.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void FillKernel(T *__restrict__ data, T value, size_t size) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += grid_stride) {
    data[idx] = value;
  }
}

template <typename T>
__global__ void FillStridedKernel(T *__restrict__ data, T value,
                                  common::StridedLayoutMeta meta, size_t size) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t dst_offset = 0;
#pragma unroll
    for (int d = 0; d < common::kMaxStridedDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.linear_strides[d];
        rem %= meta.linear_strides[d];
        dst_offset += coord * meta.strides[d];
      }
    }
    data[dst_offset] = value;
  }
}

template <typename T>
__global__ void FillHighRankKernel(T *__restrict__ data, T value,
                                   const int64_t *__restrict__ dst_strides,
                                   const int64_t *__restrict__ linear_strides,
                                   int ndim, size_t size) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t dst_offset = 0;
    for (int d = 0; d < ndim; ++d) {
      const int64_t coord = rem / linear_strides[d];
      rem %= linear_strides[d];
      dst_offset += coord * dst_strides[d];
    }
    data[dst_offset] = value;
  }
}

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const size_t num_elements = tensor->NumElements();
  if (num_elements == 0) {
    return;
  }

  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr size_t kThreads = 256;
  const unsigned int num_blocks = static_cast<unsigned int>(
      std::min<size_t>(CEIL_DIV(num_elements, kThreads), size_t{65535}));

  if (tensor->IsContiguous()) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          FillKernel<T>
              <<<num_blocks, static_cast<unsigned int>(kThreads), 0,
                 cuda_stream>>>(static_cast<T *>(tensor->DataPtr()),
                                casted_value, num_elements);
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Fill");
    return;
  }

  CHECK(!tensor->HasInternalOverlap())
      << "CUDA Fill: cannot write into tensor with internal memory overlap.";
  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  common::CollapseStridedDims(tensor->Dims(), tensor->Strides(), eff_dims,
                              eff_strides);

  if (eff_dims.size() <= static_cast<size_t>(common::kMaxStridedDims)) {
    const auto meta = common::MakeStridedLayoutMeta(eff_dims, eff_strides);
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          FillStridedKernel<T>
              <<<num_blocks, static_cast<unsigned int>(kThreads), 0,
                 cuda_stream>>>(static_cast<T *>(tensor->DataPtr()),
                                casted_value, meta, num_elements);
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Strided Fill");
  } else {
    const auto linear_strides = common::ComputeLinearStrides(eff_dims);
    const int ndim = static_cast<int>(eff_dims.size());
    std::vector<int64_t> host_meta(2 * static_cast<size_t>(ndim));
    std::copy(eff_strides.begin(), eff_strides.end(), host_meta.begin());
    std::copy(linear_strides.begin(), linear_strides.end(),
              host_meta.begin() + ndim);

    int64_t *dev_meta = nullptr;
    const size_t meta_bytes = host_meta.size() * sizeof(int64_t);
    CUDA_CHECK(cudaMallocAsync(&dev_meta, meta_bytes, cuda_stream));
    CUDA_CHECK(cudaMemcpyAsync(dev_meta, host_meta.data(), meta_bytes,
                               cudaMemcpyHostToDevice, cuda_stream));

    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
          const T casted_value = scalar.to<T>();
          FillHighRankKernel<T>
              <<<num_blocks, static_cast<unsigned int>(kThreads), 0,
                 cuda_stream>>>(static_cast<T *>(tensor->DataPtr()),
                                casted_value, dev_meta, dev_meta + ndim, ndim,
                                num_elements);
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA HighRank Fill");
    CUDA_CHECK(cudaFreeAsync(dev_meta, cuda_stream));
  }
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
