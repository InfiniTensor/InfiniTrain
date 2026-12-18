#include <cstddef>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using infini_train::common::cuda::AlignedVector;
using infini_train::common::cuda::ChooseBlockSize;
using infini_train::common::cuda::ComputeGrid1D;
using infini_train::common::cuda::IsAligned16;
using infini_train::common::cuda::kVecSize;

template <typename T>
__global__ void FillScalarKernel(T *__restrict__ data, T value, size_t size) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < size; idx += grid_stride) {
    data[idx] = value;
  }
}

template <typename T, int VecSize>
__global__ void FillVectorizedKernel(T *__restrict__ data, T value,
                                     size_t size) {
  using VecT = AlignedVector<T, VecSize>;
  auto *out_vecs = reinterpret_cast<VecT *>(data);
  VecT fill_vec;
#pragma unroll
  for (int i = 0; i < VecSize; ++i) {
    fill_vec.val[i] = value;
  }

  const size_t num_vecs = size / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    out_vecs[vid] = fill_vec;
  }

  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < size; idx += grid_stride) {
    data[idx] = value;
  }
}

}  // namespace

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const size_t num_elements = tensor->NumElements();
  if (num_elements == 0) {
    return;
  }
  const cudaStream_t cuda_stream =
      core::cuda::GetCudaStream(tensor->GetDevice());

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [&]<typename T>() {
        const T casted_value = scalar.to<T>();
        auto *data_ptr = static_cast<T *>(tensor->DataPtr());
        constexpr int VecSize = kVecSize<T>;
        if (num_elements >= static_cast<size_t>(VecSize) &&
            IsAligned16(data_ptr)) {
          const size_t num_vecs = num_elements / VecSize;
          const dim3 block(ChooseBlockSize(num_vecs));
          const dim3 grid(ComputeGrid1D(num_vecs, block.x));
          FillVectorizedKernel<T, VecSize><<<grid, block, 0, cuda_stream>>>(
              data_ptr, casted_value, num_elements);
        } else {
          const dim3 block(ChooseBlockSize(num_elements));
          const dim3 grid(ComputeGrid1D(num_elements, block.x));
          FillScalarKernel<T><<<grid, block, 0, cuda_stream>>>(
              data_ptr, casted_value, num_elements);
        }
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA Fill");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
