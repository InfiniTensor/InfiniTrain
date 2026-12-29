#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/dense_pointers.cuh"
#include "infini_train/src/kernels/cuda/strided_layout.cuh"
#include "infini_train/src/kernels/output.h"

namespace infini_train::kernels::cuda {
namespace {
// One thread per logical parent element. Pass the small partition by value
// so no device pointer table or intermediate contiguous copy is required.
__global__ void SliceMergeKernel(const float *a, const float *b, const float *c,
                                 float *dst, size_t count, size_t width,
                                 size_t first, size_t second,
                                 bool interleaved) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float value;
  if (interleaved) {
    value = (i % 2 ? b : a)[i / 2];
  } else {
    const auto row = i / width;
    const auto col = i % width;
    if (col < first)
      value = a[row * first + col];
    else if (col < first + second)
      value = b[row * second + col - first];
    else
      value = c[row * (width - first - second) + col - first - second];
  }
  // Each original slice was added to at least one zero-filled sibling.
  dst[i] = value + 0.0f;
}

void SliceMerge(const std::vector<std::shared_ptr<Tensor>> &inputs,
                Tensor &output, bool interleaved, core::Stream *current) {
  auto *stream = dynamic_cast<core::cuda::CudaStream *>(current);
  if (!stream) throw std::logic_error("slice merge requires a CUDA stream");
  auto read = ReadInputs<float>(inputs);
  const auto &p = read.pointers;
  const size_t count = output.NumElements();
  constexpr size_t kThreads = 256;
  WriteOutput(output, [&](void *dst) {
    SliceMergeKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                       stream->cuda_stream()>>>(
        p[0], p[1], p.size() == 3 ? p[2] : nullptr, static_cast<float *>(dst),
        count, output.Dims().back(), inputs[0]->Dims().back(),
        inputs[1]->Dims().back(), interleaved);
  });
  const auto status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

// A pure View preserves the flattened index within each segment. A
// singleton tail can join rows, so parity must include the row offset.
__global__ void QkvMergeKernel(const float *qe, const float *qo,
                               const float *ke, const float *ko, const float *v,
                               float *dst, size_t count, size_t width, size_t q,
                               size_t k) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto row = i / width;
  const auto col = i % width;
  float value;
  if (col < q) {
    const auto j = row * q + col;
    value = (j % 2 ? qo : qe)[j / 2] + 0.0f;
  } else if (col < q + k) {
    const auto j = row * k + col - q;
    value = (j % 2 ? ko : ke)[j / 2] + 0.0f;
  } else {
    value = v[row * (width - q - k) + col - q - k];
  }
  dst[i] = value + 0.0f;
}

void QkvMerge(const std::vector<std::shared_ptr<Tensor>> &inputs,
              Tensor &output, core::Stream *current) {
  auto *stream = dynamic_cast<core::cuda::CudaStream *>(current);
  if (!stream) throw std::logic_error("QKV merge requires a CUDA stream");
  auto read = ReadInputs<float>(inputs);
  const auto &p = read.pointers;
  const size_t count = output.NumElements();
  const size_t width = output.Dims().back();
  const size_t rows = count / width;
  constexpr size_t kThreads = 256;
  WriteOutput(output, [&](void *dst) {
    QkvMergeKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0,
                     stream->cuda_stream()>>>(
        p[0], p[1], p[2], p[3], p[4], static_cast<float *>(dst), count, width,
        2 * inputs[0]->NumElements() / rows,
        2 * inputs[2]->NumElements() / rows);
  });
  const auto status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

constexpr size_t kPackBytes = 16;

// All offsets are relative to the logical start, which can be a slice.
// Require full, aligned packs in every row, including broadcast rows.
bool CanPack(const StridedLayout &layout, size_t width, const void *dst,
             const void *src) {
  if (!layout.rank || kPackBytes % width ||
      reinterpret_cast<uintptr_t>(src) % kPackBytes ||
      reinterpret_cast<uintptr_t>(dst) % kPackBytes)
    return false;
  const size_t last = layout.rank - 1;
  const size_t pack = kPackBytes / width;
  if (layout.strides[last] != 1 || layout.dims[last] % pack) return false;
  for (size_t d = 0; d < last; ++d) {
    if (layout.strides[d] % pack) return false;
  }
  return true;
}

__global__ void GatherVectorKernel(StridedLayout layout, size_t count,
                                   uint8_t *dst, const uint8_t *src) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const auto *from = src + RelativeOffset(layout, i) * kPackBytes;
    auto *to = dst + i * kPackBytes;
    memcpy(__builtin_assume_aligned(to, kPackBytes),
           __builtin_assume_aligned(from, kPackBytes), kPackBytes);
  }
}

template <bool Scatter>
__global__ void LayoutCopyKernel(StridedLayout layout, size_t count,
                                 size_t width, uint8_t *dst,
                                 const uint8_t *src) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const size_t relative = RelativeOffset(layout, i);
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
  auto layout = MakeLayout(access.dims, access.strides);
  // InitLayout checked the element count and byte span. The caller holds
  // both leases and has ruled out intersecting source and destination.
  size_t count = 1;
  for (size_t d = 0; d < layout.rank; ++d) {
    count *= layout.dims[d];
  }
  if (!count) return;

  auto *impl = core::GetDeviceGuardImpl(access.device.type());
  auto *stream =
      dynamic_cast<core::cuda::CudaStream *>(impl->GetStream(access.device));
  if (!stream) throw std::logic_error("layout copy requires a CUDA stream");
  constexpr size_t kThreads = 256;
  const auto width = kDataTypeToSize.at(access.dtype);
  const bool packed = !Scatter && CanPack(layout, width, dst, src);
  if (packed) {
    // Express the same mapping in packs. The last stride remains one.
    const size_t pack = kPackBytes / width;
    count /= pack;
    layout.dims[layout.rank - 1] /= pack;
    for (size_t d = 0; d + 1 < layout.rank; ++d) layout.strides[d] /= pack;
  }
  const auto blocks =
      std::min<size_t>((count + kThreads - 1) / kThreads, 65535);
  auto *out = static_cast<uint8_t *>(dst);
  const auto *in = static_cast<const uint8_t *>(src);
  if (packed) {
    GatherVectorKernel<<<blocks, kThreads, 0, stream->cuda_stream()>>>(
        layout, count, out, in);
  } else {
    LayoutCopyKernel<Scatter><<<blocks, kThreads, 0, stream->cuda_stream()>>>(
        layout, count, width, out, in);
  }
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
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, SliceMerge,
                infini_train::kernels::cuda::SliceMerge)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, QkvMerge,
                infini_train::kernels::cuda::QkvMerge)
