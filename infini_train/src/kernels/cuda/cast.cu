#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>

#include <cuda_bf16.h>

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

// Four elements fit in one aligned transaction on each side of an
// FP32/BF16 cast. Keep the scalar conversion, including its rounding policy.
template <typename Tdst, typename Tsrc>
__global__ void VectorCastKernel(Tdst *dst, const Tsrc *src, size_t count) {
  const auto tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto step = static_cast<size_t>(gridDim.x) * blockDim.x;
  const auto groups = count / 4;
  for (size_t group = tid; group < groups; group += step) {
    alignas(4 * sizeof(Tsrc)) Tsrc in[4];
    alignas(4 * sizeof(Tdst)) Tdst out[4];
    memcpy(in, __builtin_assume_aligned(src + group * 4, sizeof(in)),
           sizeof(in));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[i] = common::cuda::Cast<Tdst>(in[i]);
    }
    memcpy(__builtin_assume_aligned(dst + group * 4, sizeof(out)), out,
           sizeof(out));
  }
  if (tid < count % 4) {
    const auto index = groups * 4 + tid;
    dst[index] = common::cuda::Cast<Tdst>(src[index]);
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
  const bool coalesce =
      view_options::CoalesceCastDims() &&
      ((src_dtype == DataType::kBFLOAT16 && dtype == DataType::kFLOAT32) ||
       (src_dtype == DataType::kFLOAT32 && dtype == DataType::kBFLOAT16));
  const auto layout = MakeStridedIndex(*input, coalesce);

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, src_dtype},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());

        if constexpr ((std::is_same_v<Tsrc, float> &&
                       std::is_same_v<Tdst, nv_bfloat16>) ||
                      (std::is_same_v<Tdst, float> &&
                       std::is_same_v<Tsrc, nv_bfloat16>)) {
          if (layout.rank == 0 && num_elements >= 4 * threads &&
              view_options::VectorCast() && !view_options::ForceContiguous() &&
              reinterpret_cast<uintptr_t>(src) % (4 * sizeof(Tsrc)) == 0 &&
              reinterpret_cast<uintptr_t>(dst) % (4 * sizeof(Tdst)) == 0) {
            const auto grid =
                std::min((num_elements / 4 - 1) / threads + 1, size_t{65535});
            VectorCastKernel<<<grid, threads, 0, cuda_stream>>>(dst, src,
                                                                num_elements);
            return;
          }
        }
        CastKernel<<<blocks, threads, 0, cuda_stream>>>(dst, src, num_elements,
                                                        layout);
      },
      "CUDA Cast");

  return {dst_tensor};
}

REGISTER_KERNEL_WITH_LAYOUT(Device::DeviceType::kCUDA, Cast, Cast,
                            OperandLayout::kIndexed)

}  // namespace infini_train::kernels::cuda
