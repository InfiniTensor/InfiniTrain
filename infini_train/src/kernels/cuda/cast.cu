#include <algorithm>
#include <cstddef>
#include <cstdint>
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

namespace infini_train::kernels::cuda {
namespace {
template <typename T, int N>
struct __align__(sizeof(T) * N) AlignedCastVec {
  T val[N];
};

__global__ void CastFP32ToBF16Vec8Kernel(__nv_bfloat16 *__restrict__ dst,
                                         const float *__restrict__ src,
                                         size_t num_elements) {
  const size_t num_vecs = num_elements / 8;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const float4 *src4 = reinterpret_cast<const float4 *>(src);
  uint4 *dst16 = reinterpret_cast<uint4 *>(dst);
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += stride) {
    const float4 a = src4[vid * 2];
    const float4 b = src4[vid * 2 + 1];
    __nv_bfloat162 out[4];
    out[0] = __float22bfloat162_rn(make_float2(a.x, a.y));
    out[1] = __float22bfloat162_rn(make_float2(a.z, a.w));
    out[2] = __float22bfloat162_rn(make_float2(b.x, b.y));
    out[3] = __float22bfloat162_rn(make_float2(b.z, b.w));
    dst16[vid] = *reinterpret_cast<const uint4 *>(out);
  }
  const size_t tail_start = num_vecs * 8;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += stride) {
    dst[idx] = __float2bfloat16(src[idx]);
  }
}

__global__ void CastBF16ToFP32Vec8Kernel(float *__restrict__ dst,
                                         const __nv_bfloat16 *__restrict__ src,
                                         size_t num_elements) {
  const size_t num_vecs = num_elements / 8;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4 *src16 = reinterpret_cast<const uint4 *>(src);
  float4 *dst4 = reinterpret_cast<float4 *>(dst);
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += stride) {
    const uint4 raw = src16[vid];
    const __nv_bfloat162 *in2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
    const float2 p0 = __bfloat1622float2(in2[0]);
    const float2 p1 = __bfloat1622float2(in2[1]);
    const float2 p2 = __bfloat1622float2(in2[2]);
    const float2 p3 = __bfloat1622float2(in2[3]);
    dst4[vid * 2] = make_float4(p0.x, p0.y, p1.x, p1.y);
    dst4[vid * 2 + 1] = make_float4(p2.x, p2.y, p3.x, p3.y);
  }
  const size_t tail_start = num_vecs * 8;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += stride) {
    dst[idx] = __bfloat162float(src[idx]);
  }
}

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
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL);
        if constexpr (std::is_same_v<Tdst, __nv_bfloat16> &&
                      std::is_same_v<Tsrc, float>) {
          if (num_elements >= 8 && aligned16) {
            const size_t num_vecs = num_elements / 8;
            const dim3 grid(static_cast<unsigned int>(
                std::min<size_t>(CEIL_DIV(num_vecs, kBlock), 65535)));
            CastFP32ToBF16Vec8Kernel<<<grid, kBlock, 0, cuda_stream>>>(
                dst, src, num_elements);
            return;
          }
        }
        if constexpr (std::is_same_v<Tdst, float> &&
                      std::is_same_v<Tsrc, __nv_bfloat16>) {
          if (num_elements >= 8 && aligned16) {
            const size_t num_vecs = num_elements / 8;
            const dim3 grid(static_cast<unsigned int>(
                std::min<size_t>(CEIL_DIV(num_vecs, kBlock), 65535)));
            CastBF16ToFP32Vec8Kernel<<<grid, kBlock, 0, cuda_stream>>>(
                dst, src, num_elements);
            return;
          }
        }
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
