#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/tensor_index.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
__global__ void StridedCopyKernel(const uint8_t *source, uint8_t *destination,
                                  common::TensorIndex src,
                                  common::TensorIndex dst, size_t count,
                                  size_t bytes) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const size_t from = common::TensorIndexOffset(src, i) * bytes;
    const size_t to = common::TensorIndexOffset(dst, i) * bytes;
    for (size_t j = 0; j < bytes; ++j) destination[to + j] = source[from + j];
  }
}

void StridedCopy(const std::shared_ptr<Tensor> &source,
                 const std::shared_ptr<Tensor> &destination) {
  const size_t count = source->NumElements();
  if (count == 0) return;
  destination->BumpVersion();
  const auto device = source->GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const unsigned blocks = static_cast<unsigned>(
      (count + 255) / 256 > 65535 ? 65535 : (count + 255) / 256);
  StridedCopyKernel<<<blocks, 256, 0, stream>>>(
      static_cast<const uint8_t *>(source->DataPtr()),
      static_cast<uint8_t *>(destination->DataPtr()),
      common::MakeTensorIndex(*source), common::MakeTensorIndex(*destination),
      count, kDataTypeToSize.at(source->Dtype()));
}
}  // namespace infini_train::kernels::cuda

REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCUDA, StridedCopy,
                        infini_train::kernels::cuda::StridedCopy)
