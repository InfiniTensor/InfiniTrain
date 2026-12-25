#include <cstddef>
#include <cstdint>
#include <memory>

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

namespace infini_train::kernels::cuda {

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements,
                           size_t offset) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

__global__ void CastFloatToBf16Vec4Kernel(__nv_bfloat162 *__restrict__ dst,
                                          const float4 *__restrict__ src,
                                          size_t num_vec4) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_vec4) {
    return;
  }
  const float4 v = src[idx];
  __nv_bfloat162 lo;
  __nv_bfloat162 hi;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(USE_COREX)
  lo = __float22bfloat162_rn(make_float2(v.x, v.y));
  hi = __float22bfloat162_rn(make_float2(v.z, v.w));
#else
  lo.x = common::cuda::Cast<__nv_bfloat16>(v.x);
  lo.y = common::cuda::Cast<__nv_bfloat16>(v.y);
  hi.x = common::cuda::Cast<__nv_bfloat16>(v.z);
  hi.y = common::cuda::Cast<__nv_bfloat16>(v.w);
#endif
  dst[idx * 2] = lo;
  dst[idx * 2 + 1] = hi;
}

__global__ void CastBf16ToFloatVec4Kernel(
    float4 *__restrict__ dst, const __nv_bfloat162 *__restrict__ src,
    size_t num_vec4) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_vec4) {
    return;
  }
  const __nv_bfloat162 lo = src[idx * 2];
  const __nv_bfloat162 hi = src[idx * 2 + 1];
  float4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(USE_COREX)
  const float2 f0 = __bfloat1622float2(lo);
  const float2 f1 = __bfloat1622float2(hi);
  out = make_float4(f0.x, f0.y, f1.x, f1.y);
#else
  out.x = common::cuda::Cast<float>(lo.x);
  out.y = common::cuda::Cast<float>(lo.y);
  out.z = common::cuda::Cast<float>(hi.x);
  out.w = common::cuda::Cast<float>(hi.y);
#endif
  dst[idx] = out;
}

inline bool IsAlignedTo(const void *ptr, uintptr_t align) {
  return (reinterpret_cast<uintptr_t>(ptr) & (align - 1u)) == 0u;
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
  if (num_elements == 0) {
    return {dst_tensor};
  }
  if (dtype == DataType::kBFLOAT16 && input->Dtype() == DataType::kFLOAT32 &&
      (num_elements % 4 == 0) && IsAlignedTo(input->DataPtr(), 16u) &&
      IsAlignedTo(dst_tensor->DataPtr(), 8u)) {
    const size_t num_vec4 = num_elements / 4;
    const dim3 vec_grid(CEIL_DIV(num_vec4, block_dims.x));
    CastFloatToBf16Vec4Kernel<<<vec_grid, block_dims, 0, cuda_stream>>>(
        static_cast<__nv_bfloat162 *>(dst_tensor->DataPtr()),
        static_cast<const float4 *>(input->DataPtr()), num_vec4);
    return {dst_tensor};
  }
  if (dtype == DataType::kFLOAT32 && input->Dtype() == DataType::kBFLOAT16 &&
      (num_elements % 4 == 0) && IsAlignedTo(dst_tensor->DataPtr(), 16u) &&
      IsAlignedTo(input->DataPtr(), 8u)) {
    const size_t num_vec4 = num_elements / 4;
    const dim3 vec_grid(CEIL_DIV(num_vec4, block_dims.x));
    CastBf16ToFloatVec4Kernel<<<vec_grid, block_dims, 0, cuda_stream>>>(
        static_cast<float4 *>(dst_tensor->DataPtr()),
        static_cast<const __nv_bfloat162 *>(input->DataPtr()), num_vec4);
    return {dst_tensor};
  }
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
