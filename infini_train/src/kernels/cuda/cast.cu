#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/common/strided_layout.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *__restrict__ dst, const Tsrc *__restrict__ src,
                           size_t num_elements, size_t offset) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastStridedKernel(Tdst *__restrict__ dst,
                                  const Tsrc *__restrict__ src,
                                  common::StridedLayoutMeta meta,
                                  size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t dst_idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       dst_idx < num_elements; dst_idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(dst_idx);
    int64_t src_offset = 0;
#pragma unroll
    for (int d = 0; d < common::kMaxStridedDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.linear_strides[d];
        rem %= meta.linear_strides[d];
        src_offset += coord * meta.strides[d];
      }
    }
    dst[dst_idx] = common::cuda::Cast<Tdst>(src[src_offset]);
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastHighRankKernel(Tdst *__restrict__ dst,
                                   const Tsrc *__restrict__ src,
                                   const int64_t *__restrict__ src_strides,
                                   const int64_t *__restrict__ linear_strides,
                                   int ndim, size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t dst_idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
       dst_idx < num_elements; dst_idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(dst_idx);
    int64_t src_offset = 0;
    for (int d = 0; d < ndim; ++d) {
      const int64_t coord = rem / linear_strides[d];
      rem %= linear_strides[d];
      src_offset += coord * src_strides[d];
    }
    dst[dst_idx] = common::cuda::Cast<Tdst>(src[src_offset]);
  }
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto dst_tensor =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return dst_tensor;
  }

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (input->IsContiguous()) {
    dim3 block_dims(256);
    dim3 grid_dims(std::min<size_t>(CEIL_DIV(num_elements, block_dims.x),
                                    size_t{65535}));
    const size_t step = static_cast<size_t>(grid_dims.x) * block_dims.x;

    core::cuda::DispatchCudaFunc<
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
        {dtype, input->Dtype()},
        [=]<typename Tdst, typename Tsrc>() {
          auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
          auto src = static_cast<const Tsrc *>(input->DataPtr());

          for (size_t offset = 0; offset < num_elements; offset += step) {
            CastKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
                dst, src, num_elements, offset);
          }
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Cast");
    return dst_tensor;
  }

  // Native strided Cast: DataPtr() already includes input's byte offset.
  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  common::CollapseStridedDims(input->Dims(), input->Strides(), eff_dims,
                              eff_strides);

  constexpr size_t kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>(
      std::min<size_t>(CEIL_DIV(num_elements, kThreads), size_t{65535}));

  if (eff_dims.size() <= static_cast<size_t>(common::kMaxStridedDims)) {
    const auto meta = common::MakeStridedLayoutMeta(eff_dims, eff_strides);
    core::cuda::DispatchCudaFunc<
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
        {dtype, input->Dtype()},
        [=]<typename Tdst, typename Tsrc>() {
          CastStridedKernel<Tdst, Tsrc>
              <<<blocks, static_cast<unsigned int>(kThreads), 0, cuda_stream>>>(
                  static_cast<Tdst *>(dst_tensor->DataPtr()),
                  static_cast<const Tsrc *>(input->DataPtr()), meta,
                  num_elements);
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Strided Cast");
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

    core::cuda::DispatchCudaFunc<
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
        {dtype, input->Dtype()},
        [=]<typename Tdst, typename Tsrc>() {
          CastHighRankKernel<Tdst, Tsrc>
              <<<blocks, static_cast<unsigned int>(kThreads), 0, cuda_stream>>>(
                  static_cast<Tdst *>(dst_tensor->DataPtr()),
                  static_cast<const Tsrc *>(input->DataPtr()), dev_meta,
                  dev_meta + ndim, ndim, num_elements);
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA HighRank Cast");
    CUDA_CHECK(cudaFreeAsync(dev_meta, cuda_stream));
  }

  return dst_tensor;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)

#undef REGISTER_CUDA_CAST_KERNEL
