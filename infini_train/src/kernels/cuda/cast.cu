#include <cstdint>
#include <memory>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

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

template <typename T16>
__global__ void CastFp32ToLow16Vec4Kernel(T16 *__restrict__ dst,
                                          const float *__restrict__ src,
                                          size_t n) {
  const size_t n4 = n >> 2;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n4) {
    const float4 v = reinterpret_cast<const float4 *>(src)[i];
    if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
      uint2 out;
      const __nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
      const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
      out.x = *reinterpret_cast<const unsigned int *>(&a);
      out.y = *reinterpret_cast<const unsigned int *>(&b);
      reinterpret_cast<uint2 *>(dst)[i] = out;
    } else {
      uint2 out;
      const __half2 a = __float22half2_rn(make_float2(v.x, v.y));
      const __half2 b = __float22half2_rn(make_float2(v.z, v.w));
      out.x = *reinterpret_cast<const unsigned int *>(&a);
      out.y = *reinterpret_cast<const unsigned int *>(&b);
      reinterpret_cast<uint2 *>(dst)[i] = out;
    }
  }
  const size_t tail = n4 << 2;
  if (i < n - tail) {
    const size_t idx = tail + i;
    dst[idx] = common::cuda::Cast<T16>(src[idx]);
  }
}

template <typename T16>
__global__ void CastLow16ToFp32Vec4Kernel(float *__restrict__ dst,
                                          const T16 *__restrict__ src,
                                          size_t n) {
  const size_t n4 = n >> 2;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n4) {
    const uint2 in = reinterpret_cast<const uint2 *>(src)[i];
    float2 a, b;
    if constexpr (std::is_same_v<T16, __nv_bfloat16>) {
      a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&in.x));
      b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&in.y));
    } else {
      a = __half22float2(*reinterpret_cast<const __half2 *>(&in.x));
      b = __half22float2(*reinterpret_cast<const __half2 *>(&in.y));
    }
    reinterpret_cast<float4 *>(dst)[i] = make_float4(a.x, a.y, b.x, b.y);
  }
  const size_t tail = n4 << 2;
  if (i < n - tail) {
    const size_t idx = tail + i;
    dst[idx] = common::cuda::Cast<float>(src[idx]);
  }
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto dst_tensor =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  dst_tensor->set_nhwc(input->is_nhwc());
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const size_t num_elements = input->NumElements();
  const bool aligned =
      num_elements >= 4 &&
      (reinterpret_cast<uintptr_t>(input->DataPtr()) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst_tensor->DataPtr()) & 7) == 0;
  if (aligned && input->Dtype() == DataType::kFLOAT32 &&
      (dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16)) {
    const size_t n4 = num_elements >> 2;
    const dim3 block_dims(256);
    const dim3 grid_dims(CEIL_DIV(n4, block_dims.x));
    if (dtype == DataType::kBFLOAT16) {
      CastFp32ToLow16Vec4Kernel<__nv_bfloat16>
          <<<grid_dims, block_dims, 0, cuda_stream>>>(
              static_cast<__nv_bfloat16 *>(dst_tensor->DataPtr()),
              static_cast<const float *>(input->DataPtr()), num_elements);
    } else {
      CastFp32ToLow16Vec4Kernel<__half>
          <<<grid_dims, block_dims, 0, cuda_stream>>>(
              static_cast<__half *>(dst_tensor->DataPtr()),
              static_cast<const float *>(input->DataPtr()), num_elements);
    }
    return {dst_tensor};
  }
  if (num_elements >= 4 &&
      (reinterpret_cast<uintptr_t>(input->DataPtr()) & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(dst_tensor->DataPtr()) & 15) == 0 &&
      dtype == DataType::kFLOAT32 &&
      (input->Dtype() == DataType::kBFLOAT16 ||
       input->Dtype() == DataType::kFLOAT16)) {
    const size_t n4 = num_elements >> 2;
    const dim3 block_dims(256);
    const dim3 grid_dims(CEIL_DIV(n4, block_dims.x));
    if (input->Dtype() == DataType::kBFLOAT16) {
      CastLow16ToFp32Vec4Kernel<__nv_bfloat16>
          <<<grid_dims, block_dims, 0, cuda_stream>>>(
              static_cast<float *>(dst_tensor->DataPtr()),
              static_cast<const __nv_bfloat16 *>(input->DataPtr()),
              num_elements);
    } else {
      CastLow16ToFp32Vec4Kernel<__half>
          <<<grid_dims, block_dims, 0, cuda_stream>>>(
              static_cast<float *>(dst_tensor->DataPtr()),
              static_cast<const __half *>(input->DataPtr()), num_elements);
    }
    return {dst_tensor};
  }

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

  return {dst_tensor};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)

#undef REGISTER_CUDA_CAST_KERNEL
