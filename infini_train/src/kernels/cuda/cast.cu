#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/common/cuda/strided_index.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using common::cuda::MakeStridedMeta;
using common::cuda::StridedMeta;
using common::cuda::StridedOffset;
}  // namespace

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements,
                           size_t offset) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

// 非连续输入：源张量按 StridedMeta 取值，目标张量仍写连续布局。
template <typename Tdst, typename Tsrc>
__global__ void CastStridedKernel(Tdst *dst, const Tsrc *src, StridedMeta meta,
                                  size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    dst[idx] = common::cuda::Cast<Tdst>(src[StridedOffset(idx, meta)]);
  }
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto dst_tensor =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const size_t num_elements = input->NumElements();
  dim3 block_dims(256);
  dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
  const size_t step = grid_dims.x * block_dims.x;

  // 非连续输入走 grid-stride 的 strided kernel，块数按 65535 上限裁剪。
  const bool strided = !input->IsContiguous() && num_elements > 0;
  dim3 strided_grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                                  static_cast<size_t>(65535)));

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());

        if (strided) {
          // 按 strides 直接读源张量，避免物化连续副本。
          const StridedMeta meta =
              MakeStridedMeta(input->Dims(), input->Strides());
          CastStridedKernel<Tdst, Tsrc>
              <<<strided_grid_dims, block_dims, 0, cuda_stream>>>(
                  dst, src, meta, num_elements);
          return;
        }

        for (size_t offset = 0; offset < num_elements; offset += step) {
          CastKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
              dst, src, num_elements, offset);
        }
      },
      "CUDA Cast");

  // Feedback 关闭时不构造布局描述，避免给热路径引入字符串分配。
  auto &stride_feedback = feedback::StrideFeedback::Instance();
  if (strided && stride_feedback.enabled()) {
    stride_feedback.Record("Cast", feedback::StrideSupport::kNative,
                           "strided cast", feedback::DescribeLayout(*input));
  }

  return {dst_tensor};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)

#undef REGISTER_CUDA_CAST_KERNEL
