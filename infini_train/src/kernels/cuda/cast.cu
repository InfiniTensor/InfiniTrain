#include <algorithm>
#include <cstddef>
#include <cstdint>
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

namespace infini_train::kernels::cuda {
namespace {
template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedCastVec {
  T val[N];
};

template <typename Tdst, typename Tsrc>
__global__ void CastVec4Kernel(Tdst *__restrict__ dst,
                               const Tsrc *__restrict__ src,
                               size_t num_elements) {
  using SrcVec = AlignedCastVec<Tsrc, 4>;
  using DstVec = AlignedCastVec<Tdst, 4>;
  const size_t num_vecs = num_elements / 4;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += stride) {
    const SrcVec sv = *reinterpret_cast<const SrcVec *>(src + vid * 4);
    DstVec dv;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dv.val[i] = common::cuda::Cast<Tdst>(sv.val[i]);
    }
    *reinterpret_cast<DstVec *>(dst + vid * 4) = dv;
  }
  const size_t tail_start = num_vecs * 4;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += stride) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastScalarKernel(Tdst *__restrict__ dst,
                                 const Tsrc *__restrict__ src,
                                 size_t num_elements) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}
}  // namespace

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

  constexpr size_t kBlock = 256;
  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto *dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        const auto *src = static_cast<const Tsrc *>(input->DataPtr());
        constexpr size_t align_src = sizeof(Tsrc) * 4;
        constexpr size_t align_dst = sizeof(Tdst) * 4;
        const bool can_vec4 =
            num_elements >= 4 &&
            (reinterpret_cast<uintptr_t>(src) % align_src == 0) &&
            (reinterpret_cast<uintptr_t>(dst) % align_dst == 0);
        if (can_vec4) {
          const size_t num_vecs = num_elements / 4;
          const dim3 grid(static_cast<unsigned int>(
              std::min<size_t>(CEIL_DIV(num_vecs, kBlock), 65535)));
          CastVec4Kernel<Tdst, Tsrc>
              <<<grid, kBlock, 0, cuda_stream>>>(dst, src, num_elements);
        } else {
          const dim3 grid(static_cast<unsigned int>(
              std::min<size_t>(CEIL_DIV(num_elements, kBlock), 65535)));
          CastScalarKernel<Tdst, Tsrc>
              <<<grid, kBlock, 0, cuda_stream>>>(dst, src, num_elements);
        }
      },
      "CUDA Cast");

  return {dst_tensor};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)

#undef REGISTER_CUDA_CAST_KERNEL
