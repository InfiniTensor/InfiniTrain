#include <algorithm>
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
#include "infini_train/src/kernels/cuda/strided_layout.cuh"

namespace infini_train::kernels::cuda {

struct __align__(8) Bf16Vec4 { nv_bfloat16 v[4]; };

__global__ void CastFloatToBf16Vec4Kernel(nv_bfloat16 *__restrict__ dst,
                                          const float *__restrict__ src,
                                          size_t num_elements) {
  const size_t num_vecs = num_elements / 4;
  const auto *src4 = reinterpret_cast<const float4 *>(src);
  auto *dst4 = reinterpret_cast<Bf16Vec4 *>(dst);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vecs; i += stride) {
    const float4 v = src4[i];
    Bf16Vec4 out;
    out.v[0] = __float2bfloat16(v.x);
    out.v[1] = __float2bfloat16(v.y);
    out.v[2] = __float2bfloat16(v.z);
    out.v[3] = __float2bfloat16(v.w);
    dst4[i] = out;
  }
  const size_t tail_start = num_vecs * 4;
  const size_t idx =
      tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    dst[idx] = __float2bfloat16(src[idx]);
  }
}

__global__ void CastBf16ToFloatVec4Kernel(float *__restrict__ dst,
                                          const nv_bfloat16 *__restrict__ src,
                                          size_t num_elements) {
  const size_t num_vecs = num_elements / 4;
  const auto *src4 = reinterpret_cast<const Bf16Vec4 *>(src);
  auto *dst4 = reinterpret_cast<float4 *>(dst);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_vecs; i += stride) {
    const Bf16Vec4 in = src4[i];
    float4 out;
    out.x = __bfloat162float(in.v[0]);
    out.y = __bfloat162float(in.v[1]);
    out.z = __bfloat162float(in.v[2]);
    out.w = __bfloat162float(in.v[3]);
    dst4[i] = out;
  }
  const size_t tail_start = num_vecs * 4;
  const size_t idx =
      tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    dst[idx] = __bfloat162float(src[idx]);
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *__restrict__ dst, const Tsrc *__restrict__ src,
                           size_t num_elements, StridedLayout source) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += stride) {
    dst[idx] = common::cuda::Cast<Tdst>(src[source.Offset(idx)]);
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

  constexpr int kThreads = 256;
  const DataType src_dtype = input->Dtype();
  const bool dense = input->IsContiguous();
  if (dense && dtype == DataType::kBFLOAT16 &&
      src_dtype == DataType::kFLOAT32 && num_elements >= 4 &&
      ((reinterpret_cast<uintptr_t>(input->DataPtr()) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(dst_tensor->DataPtr()) & 7) == 0)) {
    const size_t num_vecs = num_elements / 4;
    const int num_blocks = static_cast<int>(
        std::min<size_t>((num_vecs + kThreads - 1) / kThreads, 65535));
    CastFloatToBf16Vec4Kernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
        static_cast<nv_bfloat16 *>(dst_tensor->DataPtr()),
        static_cast<const float *>(input->DataPtr()), num_elements);
    return dst_tensor;
  }
  if (dense && dtype == DataType::kFLOAT32 &&
      src_dtype == DataType::kBFLOAT16 && num_elements >= 4 &&
      ((reinterpret_cast<uintptr_t>(input->DataPtr()) & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(dst_tensor->DataPtr()) & 15) == 0)) {
    const size_t num_vecs = num_elements / 4;
    const int num_blocks = static_cast<int>(
        std::min<size_t>((num_vecs + kThreads - 1) / kThreads, 65535));
    CastBf16ToFloatVec4Kernel<<<num_blocks, kThreads, 0, cuda_stream>>>(
        static_cast<float *>(dst_tensor->DataPtr()),
        static_cast<const nv_bfloat16 *>(input->DataPtr()), num_elements);
    return dst_tensor;
  }

  const auto source = DescribeLayout(input);
  const int num_blocks = static_cast<int>(
      std::min<size_t>((num_elements + kThreads - 1) / kThreads, 65535));
  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, src_dtype},
      [=]<typename Tdst, typename Tsrc>() {
        auto *dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        const auto *src = static_cast<const Tsrc *>(input->DataPtr());
        CastKernel<Tdst, Tsrc><<<num_blocks, kThreads, 0, cuda_stream>>>(
            dst, src, num_elements, source);
      },
      "CUDA Cast");

  return dst_tensor;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)

#undef REGISTER_CUDA_CAST_KERNEL
