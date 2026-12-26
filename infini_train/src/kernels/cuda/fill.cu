#include <algorithm>
#include <cstddef>
#include <memory>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/tensor_access.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void FillKernel(T *data, T value, size_t count,
                           StridedIndex layout) {
  const auto step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index =
           static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += step) {
    data[layout.Offset(index)] = value;
  }
}

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const auto count = tensor->NumElements();
  if (count == 0) {
    return;
  }
  constexpr size_t threads = 256;
  const auto blocks = std::min((count - 1) / threads + 1, size_t{65535});
  const auto layout = MakeStridedIndex(*tensor);
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        FillKernel<T><<<blocks, threads, 0, cuda_stream>>>(
            static_cast<T *>(tensor->DataPtr()), casted_value, count, layout);
      },
      "CUDA Fill");
}

REGISTER_KERNEL_WITH_ACCESS(Device::DeviceType::kCUDA, Fill, Fill,
                            {core::TensorAccessMode::kWrite},
                            OperandLayout::kIndexed)

}  // namespace infini_train::kernels::cuda
