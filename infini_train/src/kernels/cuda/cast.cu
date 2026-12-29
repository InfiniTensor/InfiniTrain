#include <memory>
#include <stdexcept>

#include <cuda_runtime.h>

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
#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cuda {

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < num_elements) {
    dst[idx] = common::cuda::Cast<Tdst>(src[idx]);
  }
}

template <typename Tdst, typename Tsrc>
__global__ void CastStridedKernel(Tdst *dst, const Tsrc *src, size_t count,
                                  StridedLayout output, StridedLayout input) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    dst[RelativeOffset(output, i)] =
        common::cuda::Cast<Tdst>(src[RelativeOffset(input, i)]);
}

void CastOut(const Tensor &input, Tensor &output) {
  const auto num_elements = input.NumElements();
  if (!num_elements) return;
  const auto device = input.GetDevice();
  const auto cuda_stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  constexpr size_t kThreads = 256;
  const auto blocks = CEIL_DIV(num_elements, kThreads);
  LayoutRead read(input);
  auto write = output.BeginWrite();
  const auto from = input.IsContiguous()
                        ? StridedLayout{}
                        : MakeLayout(input.Dims(), input.Strides());
  const auto to = output.IsContiguous() ? StridedLayout{}
                                        : MakeLayout(write.dims, write.strides);
  core::cuda::DispatchCudaFunc<
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
      DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
      {output.Dtype(), input.Dtype()},
      [&]<typename Tdst, typename Tsrc>() {
        auto dst = static_cast<Tdst *>(write.MutableDataPtr());
        auto src = static_cast<const Tsrc *>(read.Data());
        if (!from.rank && !to.rank)
          CastKernel<<<blocks, kThreads, 0, cuda_stream>>>(dst, src,
                                                           num_elements);
        else
          CastStridedKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              dst, src, num_elements, to, from);
      },
      "CUDA Cast");
  const auto status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
  auto dst = std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  CastOut(*input, *dst);
  return dst;
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Cast,
                infini_train::kernels::cuda::Cast)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, CastOut,
                infini_train::kernels::cuda::CastOut)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, CastStrided,
                infini_train::kernels::cuda::CastOut)
