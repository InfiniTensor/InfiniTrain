#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/strided_helper.h"
#include "infini_train/src/kernels/cuda/common/strided_meta.cuh"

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
                                  size_t num_elements, size_t offset,
                                  common_strided::CudaStridedMeta meta) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    const int64_t src_off =
        common_strided::CalcStridedIndex(static_cast<int64_t>(idx), meta);
    dst[idx] = common::cuda::Cast<Tdst>(src[src_off]);
  }
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  const bool is_strided = input && !input->IsContiguous();
  const bool can_strided =
      is_strided && !utils::StridedForceFallback() &&
      input->Dims().size() <= common_strided::kMaxStridedDims;
  if (is_strided && !can_strided) {
    input = strided::EnsureContiguousWithFeedback(
        input, "CudaCast",
        utils::StridedForceFallback() ? "force_contiguous_fallback"
                                      : "rank_exceeds_limit");
  } else if (is_strided) {
    utils::StridedFeedback::Instance().RecordHit("CudaCast", input->Dims(),
                                                 input->Strides());
  }
  auto dst_tensor =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return {dst_tensor};
  }
  dim3 block_dims(256);
  dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
  const size_t step = grid_dims.x * block_dims.x;

  if (can_strided) {
    const auto meta =
        common_strided::MakeCudaStridedMeta(input->Dims(), input->Strides());
    core::cuda::DispatchCudaFunc<
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
        DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
        {dtype, input->Dtype()},
        [=]<typename Tdst, typename Tsrc>() {
          auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
          auto src = static_cast<const Tsrc *>(input->DataPtr());

          for (size_t offset = 0; offset < num_elements; offset += step) {
            CastStridedKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
                dst, src, num_elements, offset, meta);
          }
        },
        "CUDA CastStrided");
  } else {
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
  }

  return {dst_tensor};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)

#undef REGISTER_CUDA_CAST_KERNEL
