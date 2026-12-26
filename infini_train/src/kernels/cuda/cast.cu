#include <algorithm>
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

namespace {
constexpr size_t kCastBlockSize = 256;

__global__ void CastFloatToBF16VecKernel(__nv_bfloat16 *__restrict__ dst,
                                         const float *__restrict__ src,
                                         size_t num_elements) {
  const size_t vec_count = num_elements >> 3;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       gid < vec_count; gid += stride) {
    const float4 s0 = reinterpret_cast<const float4 *>(src)[gid * 2];
    const float4 s1 = reinterpret_cast<const float4 *>(src)[gid * 2 + 1];
    uint4 out;
    auto *bf = reinterpret_cast<__nv_bfloat162 *>(&out);
    bf[0] = __floats2bfloat162_rn(s0.x, s0.y);
    bf[1] = __floats2bfloat162_rn(s0.z, s0.w);
    bf[2] = __floats2bfloat162_rn(s1.x, s1.y);
    bf[3] = __floats2bfloat162_rn(s1.z, s1.w);
    reinterpret_cast<uint4 *>(dst)[gid] = out;
  }
  const size_t tail = num_elements & 7U;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < tail) {
    const size_t idx = (vec_count << 3) + tid;
    dst[idx] = __float2bfloat16(src[idx]);
  }
}

__global__ void CastBF16ToFloatVecKernel(float *__restrict__ dst,
                                         const __nv_bfloat16 *__restrict__ src,
                                         size_t num_elements) {
  const size_t vec_count = num_elements >> 3;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       gid < vec_count; gid += stride) {
    const uint4 raw = reinterpret_cast<const uint4 *>(src)[gid];
    const auto *bf = reinterpret_cast<const __nv_bfloat162 *>(&raw);
    const float2 f0 = __bfloat1622float2(bf[0]);
    const float2 f1 = __bfloat1622float2(bf[1]);
    const float2 f2 = __bfloat1622float2(bf[2]);
    const float2 f3 = __bfloat1622float2(bf[3]);
    reinterpret_cast<float4 *>(dst)[gid * 2] =
        make_float4(f0.x, f0.y, f1.x, f1.y);
    reinterpret_cast<float4 *>(dst)[gid * 2 + 1] =
        make_float4(f2.x, f2.y, f3.x, f3.y);
  }
  const size_t tail = num_elements & 7U;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < tail) {
    const size_t idx = (vec_count << 3) + tid;
    dst[idx] = __bfloat162float(src[idx]);
  }
}

__global__ void CastFloatToFP16VecKernel(__half *__restrict__ dst,
                                         const float *__restrict__ src,
                                         size_t num_elements) {
  const size_t vec_count = num_elements >> 3;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       gid < vec_count; gid += stride) {
    const float4 s0 = reinterpret_cast<const float4 *>(src)[gid * 2];
    const float4 s1 = reinterpret_cast<const float4 *>(src)[gid * 2 + 1];
    uint4 out;
    auto *h = reinterpret_cast<__half2 *>(&out);
    h[0] = __floats2half2_rn(s0.x, s0.y);
    h[1] = __floats2half2_rn(s0.z, s0.w);
    h[2] = __floats2half2_rn(s1.x, s1.y);
    h[3] = __floats2half2_rn(s1.z, s1.w);
    reinterpret_cast<uint4 *>(dst)[gid] = out;
  }
  const size_t tail = num_elements & 7U;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < tail) {
    const size_t idx = (vec_count << 3) + tid;
    dst[idx] = __float2half(src[idx]);
  }
}

__global__ void CastFP16ToFloatVecKernel(float *__restrict__ dst,
                                         const __half *__restrict__ src,
                                         size_t num_elements) {
  const size_t vec_count = num_elements >> 3;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       gid < vec_count; gid += stride) {
    const uint4 raw = reinterpret_cast<const uint4 *>(src)[gid];
    const auto *h = reinterpret_cast<const __half2 *>(&raw);
    const float2 f0 = __half22float2(h[0]);
    const float2 f1 = __half22float2(h[1]);
    const float2 f2 = __half22float2(h[2]);
    const float2 f3 = __half22float2(h[3]);
    reinterpret_cast<float4 *>(dst)[gid * 2] =
        make_float4(f0.x, f0.y, f1.x, f1.y);
    reinterpret_cast<float4 *>(dst)[gid * 2 + 1] =
        make_float4(f2.x, f2.y, f3.x, f3.y);
  }
  const size_t tail = num_elements & 7U;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < tail) {
    const size_t idx = (vec_count << 3) + tid;
    dst[idx] = __half2float(src[idx]);
  }
}
}  // namespace

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements,
                           size_t offset) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto dst_tensor =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  const size_t num_elements = input->NumElements();
  if (num_elements == 0) {
    return {dst_tensor};
  }
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const DataType src_dtype = input->Dtype();
  const bool aligned =
      ((reinterpret_cast<uintptr_t>(dst_tensor->DataPtr()) & 15U) == 0U) &&
      ((reinterpret_cast<uintptr_t>(input->DataPtr()) & 15U) == 0U);
  if (aligned) {
    const size_t vec_count = num_elements >> 3;
    const size_t num_blocks = std::min<size_t>(
        vec_count > 0 ? CEIL_DIV(vec_count, kCastBlockSize) : 1, 65535);
    if (dtype == DataType::kBFLOAT16 && src_dtype == DataType::kFLOAT32) {
      CastFloatToBF16VecKernel<<<num_blocks, kCastBlockSize, 0, cuda_stream>>>(
          static_cast<__nv_bfloat16 *>(dst_tensor->DataPtr()),
          static_cast<const float *>(input->DataPtr()), num_elements);
      return {dst_tensor};
    }
    if (dtype == DataType::kFLOAT32 && src_dtype == DataType::kBFLOAT16) {
      CastBF16ToFloatVecKernel<<<num_blocks, kCastBlockSize, 0, cuda_stream>>>(
          static_cast<float *>(dst_tensor->DataPtr()),
          static_cast<const __nv_bfloat16 *>(input->DataPtr()), num_elements);
      return {dst_tensor};
    }
    if (dtype == DataType::kFLOAT16 && src_dtype == DataType::kFLOAT32) {
      CastFloatToFP16VecKernel<<<num_blocks, kCastBlockSize, 0, cuda_stream>>>(
          static_cast<__half *>(dst_tensor->DataPtr()),
          static_cast<const float *>(input->DataPtr()), num_elements);
      return {dst_tensor};
    }
    if (dtype == DataType::kFLOAT32 && src_dtype == DataType::kFLOAT16) {
      CastFP16ToFloatVecKernel<<<num_blocks, kCastBlockSize, 0, cuda_stream>>>(
          static_cast<float *>(dst_tensor->DataPtr()),
          static_cast<const __half *>(input->DataPtr()), num_elements);
      return {dst_tensor};
    }
  }

  dim3 block_dims(256);
  dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
  const size_t step = grid_dims.x * block_dims.x;

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, src_dtype},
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
