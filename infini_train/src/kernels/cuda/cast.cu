#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using infini_train::common::cuda::AlignedVector;
using infini_train::common::cuda::ChooseBlockSize;
using infini_train::common::cuda::ComputeGrid1D;
using infini_train::common::cuda::DispatchIndexType;
using infini_train::common::cuda::IsAligned16;
using infini_train::common::cuda::kVecSize;

template <typename Tdst, typename Tsrc, typename IndexT>
__global__ void CastScalarKernel(Tdst *__restrict__ dst,
                                 const Tsrc *__restrict__ src,
                                 IndexT num_elements) {
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;
  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

template <typename Tdst, typename Tsrc, typename IndexT, int VecSize>
__global__ void CastVectorizedKernel(Tdst *__restrict__ dst,
                                     const Tsrc *__restrict__ src,
                                     IndexT num_elements, IndexT num_vecs) {
  using DstVecT = AlignedVector<Tdst, VecSize>;
  using SrcVecT = AlignedVector<Tsrc, VecSize>;
  auto *dst_vecs = reinterpret_cast<DstVecT *>(dst);
  const auto *src_vecs = reinterpret_cast<const SrcVecT *>(src);
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;
  const IndexT tid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (IndexT vid = tid; vid < num_vecs; vid += grid_stride) {
    const SrcVecT s_vec = src_vecs[vid];
    DstVecT d_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      d_vec.val[i] = common::cuda::Cast<Tdst>(s_vec.val[i]);
    }
    dst_vecs[vid] = d_vec;
  }

  const IndexT tail_start = num_vecs * VecSize;
  for (IndexT idx = tail_start + tid; idx < num_elements; idx += grid_stride) {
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

  const cudaStream_t cuda_stream =
      core::cuda::GetCudaStream(input->GetDevice());

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [&]<typename Tdst, typename Tsrc>() {
        auto *dst = static_cast<Tdst *>(dst_tensor->DataPtr());
        const auto *src = static_cast<const Tsrc *>(input->DataPtr());
        constexpr int VecSize = std::min(kVecSize<Tdst>, kVecSize<Tsrc>);
        const bool can_vectorize =
            (VecSize > 1) && (num_elements >= static_cast<size_t>(VecSize)) &&
            IsAligned16(dst) && IsAligned16(src);

        if (can_vectorize) {
          const size_t num_vecs = num_elements / VecSize;
          const dim3 block(ChooseBlockSize(num_vecs));
          const dim3 grid(ComputeGrid1D(num_vecs, block.x));
          DispatchIndexType(
              static_cast<int64_t>(num_elements), [&]<typename IndexT>() {
                CastVectorizedKernel<Tdst, Tsrc, IndexT, VecSize>
                    <<<grid, block, 0, cuda_stream>>>(
                        dst, src, static_cast<IndexT>(num_elements),
                        static_cast<IndexT>(num_vecs));
              });
        } else {
          const dim3 block(ChooseBlockSize(num_elements));
          const dim3 grid(ComputeGrid1D(num_elements, block.x));
          DispatchIndexType(
              static_cast<int64_t>(num_elements), [&]<typename IndexT>() {
                CastScalarKernel<Tdst, Tsrc, IndexT>
                    <<<grid, block, 0, cuda_stream>>>(
                        dst, src, static_cast<IndexT>(num_elements));
              });
        }
        CUDA_CHECK(cudaGetLastError());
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
