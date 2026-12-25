#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"
#include "infini_train/src/tensor_view_options.h"

namespace infini_train::kernels::cuda {

namespace {
void CoalesceCastDims(StridedIndex &layout) {
  size_t rank = 0;
  for (size_t axis = 0; axis < layout.rank; ++axis) {
    const auto size = layout.sizes[axis];
    const auto stride = layout.strides[axis];
    if (size == 1) {
      continue;
    }
    // Flatten adjacent axes when traversing the inner axis also reaches
    // the next outer element with the same stride.
    if (rank > 0 && stride <= std::numeric_limits<int64_t>::max() / size &&
        layout.strides[rank - 1] == size * stride) {
      layout.sizes[rank - 1] *= size;
      layout.strides[rank - 1] = stride;
    } else {
      layout.sizes[rank] = size;
      layout.strides[rank] = stride;
      ++rank;
    }
  }
  layout.rank = rank;
}
}  // namespace

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t count,
                           StridedIndex layout) {
  const auto step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index =
           static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += step) {
    dst[index] = common::cuda::Cast<Tdst>(src[layout.Offset(index)]);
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
  if (num_elements == 0) {
    return dst_tensor;
  }
  constexpr size_t threads = 256;
  const auto blocks = std::min((num_elements - 1) / threads + 1, size_t{65535});
  const auto src_dtype = input->Dtype();
  auto layout = MakeStridedIndex(*input);
  if (layout.rank > 1 && view_options::CoalesceCastDims() &&
      ((src_dtype == DataType::kBFLOAT16 && dtype == DataType::kFLOAT32) ||
       (src_dtype == DataType::kFLOAT32 && dtype == DataType::kBFLOAT16))) {
    CoalesceCastDims(layout);
  }

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, src_dtype},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());

        CastKernel<<<blocks, threads, 0, cuda_stream>>>(dst, src, num_elements,
                                                        layout);
      },
      "CUDA Cast");

  return {dst_tensor};
}

REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, Cast, Cast,
                            OperandLayout::kStrided)

}  // namespace infini_train::kernels::cuda
