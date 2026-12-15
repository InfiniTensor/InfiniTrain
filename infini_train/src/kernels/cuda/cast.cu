#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/common/stride_meta.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"
#include "infini_train/include/utils/view_utils.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements,
                           size_t offset) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastStridedKernel(Tdst *dst, const Tsrc *src,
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
    dst[linear] = common::cuda::Cast<Tdst>(src[src_off]);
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

  const bool is_contiguous = input->IsContiguous();
  if (is_contiguous) {
    dim3 block_dims(256);
    dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
    const size_t step = grid_dims.x * block_dims.x;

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
        },
        "CUDA Cast");
  } else {
    const auto meta = utils::BuildStrideMeta(input->Dims(), input->Strides());
    constexpr unsigned int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        std::min<size_t>(CEIL_DIV(num_elements, kBlockSize), 65535));

    core::cuda::DispatchCudaFunc<
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
        {dtype, input->Dtype()},
        [=]<typename Tdst, typename Tsrc>() {
          auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
          auto src = static_cast<const Tsrc *>(input->DataPtr());
          CastStridedKernel<Tdst, Tsrc>
              <<<grid_size, kBlockSize, 0, cuda_stream>>>(dst, src, meta,
                                                          num_elements);
        },
        "CUDA Cast");
  }

  return dst_tensor;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)
REGISTER_STRIDE_CAPABILITY(infini_train::Device::DeviceType::kCUDA, Cast,
                           infini_train::utils::StrideSupportLevel::kFullStride)

#undef REGISTER_CUDA_CAST_KERNEL
