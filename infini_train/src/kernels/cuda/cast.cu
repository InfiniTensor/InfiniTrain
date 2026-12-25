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
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
#include "infini_train/src/kernels/cuda/common/launch_trace.h"
#endif
#include "infini_train/src/kernels/cuda/common/stride.cuh"

namespace infini_train::kernels::cuda {

#if defined(INFINI_TRAIN_EXPERIMENTAL_SMALL_DENSE_CAST) && \
    INFINI_TRAIN_EXPERIMENTAL_SMALL_DENSE_CAST
using CudaBFloat16 = core::cuda::CudaTypeMap<DataType::kBFLOAT16>::type;

__global__ void SmallDenseCastKernel(CudaBFloat16 *dst, const float *src,
                                     size_t count) {
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = common::cuda::Cast<CudaBFloat16>(src[idx]);
}
#endif

template <bool strided, typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements,
                           size_t offset, StrideLayout layout = {}) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    dst[idx] =
        common::cuda::Cast<Tdst>(src[strided ? layout.Offset(idx) : idx]);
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
  dim3 block_dims(256);
  dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
  const size_t step = grid_dims.x * block_dims.x;

#if defined(INFINI_TRAIN_EXPERIMENTAL_SMALL_DENSE_CAST) && \
    INFINI_TRAIN_EXPERIMENTAL_SMALL_DENSE_CAST
  constexpr size_t kSmallDenseLimit = 16 * 1024;
  if (num_elements > 0 && num_elements <= kSmallDenseLimit &&
      dtype == DataType::kBFLOAT16 && input->Dtype() == DataType::kFLOAT32 &&
      input->IsContiguous()) {
    auto dst = static_cast<CudaBFloat16 *>(
        const_cast<void *>(static_cast<const Tensor &>(*dst_tensor).DataPtr()));
    auto src = static_cast<const float *>(
        static_cast<const Tensor &>(*input).DataPtr());
    SmallDenseCastKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
        dst, src, num_elements);
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
    last_cast = CastPath::kSmallDense;
#endif
    return dst_tensor;
  }
#endif

  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {dtype, input->Dtype()},
      [=]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(const_cast<void *>(
            static_cast<const Tensor &>(*dst_tensor).DataPtr()));
        auto src = static_cast<const Tsrc *>(
            static_cast<const Tensor &>(*input).DataPtr());

        for (size_t offset = 0; offset < num_elements; offset += step) {
          if (!input->IsContiguous()) {
            CastKernel<true><<<grid_dims, block_dims, 0, cuda_stream>>>(
                dst, src, num_elements, offset, LayoutOf(input));
          } else
            CastKernel<false><<<grid_dims, block_dims, 0, cuda_stream>>>(
                dst, src, num_elements, offset);
#ifdef INFINI_TRAIN_TEST_CUDA_LAUNCH
          last_cast = CastPath::kGeneric;
#endif
        }
      },
      "CUDA Cast");

  return {dst_tensor};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CAST_KERNEL(kernel_name)                                \
  REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, kernel_name) \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name,       \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CAST_KERNEL(Cast)

#undef REGISTER_CUDA_CAST_KERNEL
