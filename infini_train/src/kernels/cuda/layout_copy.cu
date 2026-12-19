#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <cuda_runtime.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cuda {
namespace {

// Passed by value so the launch never borrows host-side layout vectors.
struct CopyLayout {
  size_t rank;
  size_t dims[kMaxCudaLayoutRank];
  size_t strides[kMaxCudaLayoutRank];
};

template <bool Scatter>
__global__ void LayoutCopyKernel(CopyLayout layout, size_t count, size_t width,
                                 uint8_t *dst, const uint8_t *src) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    size_t index = i;
    size_t relative = 0;
    for (size_t d = layout.rank; d-- > 0;) {
      relative += (index % layout.dims[d]) * layout.strides[d];
      index /= layout.dims[d];
    }
    // Both pointers already include their respective storage offsets.
    const size_t from = (Scatter ? i : relative) * width;
    const size_t to = (Scatter ? relative : i) * width;
    for (size_t byte = 0; byte < width; ++byte) {
      dst[to + byte] = src[from + byte];
    }
  }
}

template <bool Scatter>
void LayoutCopy(const TensorAccess &access, void *dst, const void *src) {
  CopyLayout layout{};
  layout.rank = access.dims.size();
  if (layout.rank > kMaxCudaLayoutRank) {
    throw std::invalid_argument("CUDA layout copy rank exceeds limit");
  }
  // InitLayout checked the element count and byte span. The caller holds
  // both leases and has ruled out intersecting source and destination.
  size_t count = 1;
  for (size_t d = 0; d < layout.rank; ++d) {
    layout.dims[d] = access.dims[d];
    layout.strides[d] = access.strides[d];
    count *= layout.dims[d];
  }
  if (!count) return;

  auto *impl = core::GetDeviceGuardImpl(access.device.type());
  auto *stream =
      dynamic_cast<core::cuda::CudaStream *>(impl->GetStream(access.device));
  if (!stream) throw std::logic_error("layout copy requires a CUDA stream");
  constexpr size_t kThreads = 256;
  const auto blocks =
      std::min<size_t>((count + kThreads - 1) / kThreads, 65535);
  LayoutCopyKernel<Scatter><<<blocks, kThreads, 0, stream->cuda_stream()>>>(
      layout, count, kDataTypeToSize.at(access.dtype),
      static_cast<uint8_t *>(dst), static_cast<const uint8_t *>(src));
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

}  // namespace
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, LayoutGather,
                infini_train::kernels::cuda::LayoutCopy<false>)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, LayoutScatter,
                infini_train::kernels::cuda::LayoutCopy<true>)
