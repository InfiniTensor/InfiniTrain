#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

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

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements,
                           size_t offset) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastVec4Kernel(Tdst *__restrict__ dst,
                               const Tsrc *__restrict__ src,
                               size_t num_elements) {
  const size_t n_vec = num_elements / 4;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t v = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < n_vec; v += stride) {
    if constexpr (std::is_same_v<Tsrc, float> && sizeof(Tdst) == 2) {
      const float4 f4 = reinterpret_cast<const float4 *>(src)[v];
      union {
        uint2 raw;
        Tdst vals[4];
      } out;
      out.vals[0] = common::cuda::Cast<Tdst>(f4.x);
      out.vals[1] = common::cuda::Cast<Tdst>(f4.y);
      out.vals[2] = common::cuda::Cast<Tdst>(f4.z);
      out.vals[3] = common::cuda::Cast<Tdst>(f4.w);
      reinterpret_cast<uint2 *>(dst)[v] = out.raw;
    } else if constexpr (sizeof(Tsrc) == 2 && std::is_same_v<Tdst, float>) {
      union {
        uint2 raw;
        Tsrc vals[4];
      } in;
      in.raw = reinterpret_cast<const uint2 *>(src)[v];
      float4 f4;
      f4.x = common::cuda::Cast<float>(in.vals[0]);
      f4.y = common::cuda::Cast<float>(in.vals[1]);
      f4.z = common::cuda::Cast<float>(in.vals[2]);
      f4.w = common::cuda::Cast<float>(in.vals[3]);
      reinterpret_cast<float4 *>(dst)[v] = f4;
    }
  }
  const size_t tail = n_vec * 4;
  for (size_t idx =
           tail + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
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

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        auto src = static_cast<const Tsrc *>(input->DataPtr());

        constexpr bool kFastF32To16 = std::is_same_v<Tsrc, float> &&
                                      (std::is_same_v<Tdst, __nv_bfloat16> ||
                                       std::is_same_v<Tdst, __half>);
        constexpr bool kFast16ToF32 = std::is_same_v<Tdst, float> &&
                                      (std::is_same_v<Tsrc, __nv_bfloat16> ||
                                       std::is_same_v<Tsrc, __half>);

        if constexpr (kFastF32To16 || kFast16ToF32) {
          const bool aligned = (reinterpret_cast<uintptr_t>(dst) % 16 == 0) &&
                               (reinterpret_cast<uintptr_t>(src) % 16 == 0);
          if (aligned && num_elements >= 4) {
            constexpr int kThreads = 256;
            const size_t n_vec = (num_elements + 3) / 4;
            const int blocks = static_cast<int>(
                std::min<size_t>((n_vec + kThreads - 1) / kThreads, 65535));
            CastVec4Kernel<Tdst, Tsrc>
                <<<blocks, kThreads, 0, cuda_stream>>>(dst, src, num_elements);
            return;
          }
        }

        dim3 block_dims(256);
        dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
        const size_t step = grid_dims.x * block_dims.x;
        for (size_t offset = 0; offset < num_elements; offset += step) {
          CastKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
              dst, src, num_elements, offset);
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
