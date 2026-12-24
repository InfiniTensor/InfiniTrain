#include <algorithm>
#include <cstdint>
#include <memory>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/pooling_geometry.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kThreads = 256;

template <bool Backward>
__global__ void MaxPool2dKernel(const float *input, const float *grad,
                                float *result, int64_t count, int64_t height,
                                int64_t width, pooling::Geometry geometry) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const auto index = pooling::MaxIndex(input, i, height, width, geometry);
    if constexpr (Backward) {
      atomicAdd(result + index, grad[i]);
    } else {
      result[i] = input[index];
    }
  }
}

template <bool Backward>
void Launch(const Tensor &input, const Tensor *grad, Tensor &result,
            pooling::Geometry geometry) {
  const auto device = input.GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const Tensor &pooled = Backward ? *grad : result;
  const auto &dims = pooled.Dims();
  const auto count = static_cast<int64_t>(pooled.NumElements());
  const auto blocks =
      std::min<int64_t>((count + kThreads - 1) / kThreads, 65535);
  if constexpr (Backward) {
    CUDA_CHECK(
        cudaMemsetAsync(result.DataPtr(), 0, result.SizeInBytes(), stream));
  }
  MaxPool2dKernel<Backward><<<blocks, kThreads, 0, stream>>>(
      static_cast<const float *>(input.DataPtr()),
      grad ? static_cast<const float *>(grad->DataPtr()) : nullptr,
      static_cast<float *>(result.DataPtr()), count, dims[2], dims[3],
      geometry);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::shared_ptr<Tensor> MaxPool2dForward(std::shared_ptr<Tensor> input,
                                         pooling::Geometry geometry) {
  auto output =
      std::make_shared<Tensor>(pooling::OutputDims(input->Dims(), geometry),
                               DataType::kFLOAT32, input->GetDevice());
  Launch<false>(*input, nullptr, *output, geometry);
  return output;
}

std::shared_ptr<Tensor> MaxPool2dBackward(std::shared_ptr<Tensor> input,
                                          std::shared_ptr<Tensor> grad,
                                          pooling::Geometry geometry) {
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                         input->GetDevice());
  Launch<true>(*input, grad.get(), *output, geometry);
  return output;
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, MaxPool2dForward,
                infini_train::kernels::cuda::MaxPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, MaxPool2dBackward,
                infini_train::kernels::cuda::MaxPool2dBackward)
