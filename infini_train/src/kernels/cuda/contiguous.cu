#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/stride_meta.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/view_utils.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {

template <typename T>
__global__ void ContiguousStridedKernel(T *dst, const T *src,
                                        common::StrideMeta meta,
                                        size_t num_elements) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t linear = idx; linear < num_elements; linear += grid_stride) {
    int64_t rem = static_cast<int64_t>(linear);
    int64_t src_off = 0;
#pragma unroll
    for (int d = 0; d < common::kMaxTensorDims; ++d) {
      if (d >= meta.ndim) {
        break;
      }
      const int64_t coord = rem / meta.out_strides[d];
      rem %= meta.out_strides[d];
      src_off += coord * meta.strides[d];
    }
    dst[linear] = src[src_off];
  }
}

template <typename T>
__global__ void StridedCopyKernel(T *dst, const T *src,
                                  common::StridedCopyMeta meta,
                                  size_t num_elements) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t linear = idx; linear < num_elements; linear += grid_stride) {
    int64_t rem = static_cast<int64_t>(linear);
    int64_t dst_off = 0;
    int64_t src_off = 0;
#pragma unroll
    for (int d = 0; d < common::kMaxTensorDims; ++d) {
      if (d >= meta.ndim) {
        break;
      }
      const int64_t coord = rem / meta.linear_strides[d];
      rem %= meta.linear_strides[d];
      dst_off += coord * meta.dst_strides[d];
      src_off += coord * meta.src_strides[d];
    }
    dst[dst_off] = src[src_off];
  }
}

}  // namespace

std::shared_ptr<Tensor> Contiguous(const std::shared_ptr<Tensor> &input) {
  const Device device = input->GetDevice();
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return output;
  }

  auto *guard_impl = core::GetDeviceGuardImpl(device.type());
  if (input->IsContiguous()) {
    guard_impl->MemcpyAsync(output->DataPtr(), input->DataPtr(),
                            output->SizeInBytes(), core::MemcpyKind::kD2D,
                            guard_impl->GetStream(device));
    return output;
  }

  const auto &cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(guard_impl->GetStream(device))
          ->cuda_stream();
  const auto meta = utils::BuildStrideMeta(input->Dims(), input->Strides());
  constexpr unsigned int kBlockSize = 256;
  const unsigned int grid_size = static_cast<unsigned int>(
      std::min<size_t>(CEIL_DIV(num_elements, kBlockSize), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        ContiguousStridedKernel<T><<<grid_size, kBlockSize, 0, cuda_stream>>>(
            static_cast<T *>(output->DataPtr()),
            static_cast<const T *>(input->DataPtr()), meta, num_elements);
      },
      "CUDA Contiguous");
  return output;
}

void StridedCopy(const std::shared_ptr<Tensor> &dst,
                 const std::shared_ptr<Tensor> &src) {
  CHECK(dst->Dtype() == src->Dtype()) << "StridedCopy dtype mismatch";
  CHECK(dst->Dims() == src->Dims()) << "StridedCopy shape mismatch";
  const size_t num_elements = dst->NumElements();
  if (num_elements == 0) {
    return;
  }

  const Device device = dst->GetDevice();
  auto *guard_impl = core::GetDeviceGuardImpl(device.type());
  if (dst->IsContiguous() && src->IsContiguous()) {
    guard_impl->MemcpyAsync(dst->DataPtr(), src->DataPtr(), dst->SizeInBytes(),
                            core::MemcpyKind::kD2D,
                            guard_impl->GetStream(device));
    return;
  }

  const auto &cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(guard_impl->GetStream(device))
          ->cuda_stream();
  const auto meta = utils::BuildStridedCopyMeta(dst->Dims(), dst->Strides(),
                                                src->Strides());
  constexpr unsigned int kBlockSize = 256;
  const unsigned int grid_size = static_cast<unsigned int>(
      std::min<size_t>(CEIL_DIV(num_elements, kBlockSize), 65535));

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      dst->Dtype(),
      [&]<typename T>() {
        StridedCopyKernel<T><<<grid_size, kBlockSize, 0, cuda_stream>>>(
            static_cast<T *>(dst->DataPtr()),
            static_cast<const T *>(src->DataPtr()), meta, num_elements);
      },
      "CUDA StridedCopy");
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONTIGUOUS_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONTIGUOUS_KERNEL(Contiguous)
REGISTER_CUDA_CONTIGUOUS_KERNEL(StridedCopy)

#undef REGISTER_CUDA_CONTIGUOUS_KERNEL
