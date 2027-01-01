#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"
#include "infini_train/src/tensor_view_options.h"

namespace infini_train::kernels::cuda {
namespace {

// A zero width selects the original runtime-sized byte loop.
template <size_t Width>
__global__ void StridedCopyKernel(uint8_t *dst, const uint8_t *src,
                                  StridedIndex dst_index,
                                  StridedIndex src_index, size_t count,
                                  size_t element_size) {
  const size_t width = Width == 0 ? element_size : Width;
  const auto step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index =
           static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < count; index += step) {
    auto *out = dst + dst_index.Offset(index) * width;
    const auto *in = src + src_index.Offset(index) * width;
    if constexpr (Width == 0) {
      for (size_t byte = 0; byte < element_size; ++byte) {
        out[byte] = in[byte];
      }
    } else {
      // A whole-element offset preserves the alignment checked at launch.
      // memcpy preserves object representations across tensor dtypes.
      memcpy(__builtin_assume_aligned(out, Width),
             __builtin_assume_aligned(in, Width), Width);
    }
  }
}

// Reinterpret the index in units of 16-byte packs. No pack may cross
// a non-contiguous boundary, and every outer stride must preserve alignment.
bool PackCopyIndex(StridedIndex &index, int64_t lanes) {
  if (!index.rank) {
    return true;
  }
  const auto last = index.rank - 1;
  if (index.strides[last] != 1 || index.sizes[last] % lanes != 0) {
    return false;
  }
  for (size_t axis = 0; axis < last; ++axis) {
    if (index.strides[axis] % lanes != 0) {
      return false;
    }
    index.strides[axis] /= lanes;
  }
  index.sizes[last] /= lanes;
  return true;
}

void StridedCopy(Tensor &dst, const Tensor &src) {
  const size_t count = dst.NumElements();
  if (count == 0) {
    return;
  }
  auto device = dst.GetDevice();
  auto *stream = core::GetDeviceGuardImpl(device.type())->GetStream(device);
  const auto cuda_stream =
      static_cast<core::cuda::CudaStream *>(stream)->cuda_stream();
  constexpr unsigned threads = 256;
  const auto blocks = std::min((count - 1) / threads + 1, size_t{65535});
  auto *out = static_cast<uint8_t *>(dst.DataPtr());
  const auto *in = static_cast<const uint8_t *>(src.DataPtr());
  const auto dst_index = MakeStridedIndex(dst);
  const auto src_index = MakeStridedIndex(src);
  const size_t width = kDataTypeToSize.at(dst.Dtype());
  const bool copy_by_width = view_options::CopyByWidth();
  const auto addresses =
      reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(in);
  if (copy_by_width && (width == 2 || width == 4) && addresses % 16 == 0 &&
      count >= threads * 8 && view_options::VectorCopy() &&
      !view_options::ForceContiguous()) {
    const auto lanes = 16 / width;
    auto packed_dst = dst_index;
    auto packed_src = src_index;
    if (count % lanes == 0 && PackCopyIndex(packed_dst, lanes) &&
        PackCopyIndex(packed_src, lanes)) {
      const auto packs = count / lanes;
      const auto grid = std::min((packs - 1) / threads + 1, size_t{65535});
      StridedCopyKernel<16><<<grid, threads, 0, cuda_stream>>>(
          out, in, packed_dst, packed_src, packs, 16);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  if (copy_by_width && width == 2 && addresses % 2 == 0) {
    StridedCopyKernel<2><<<blocks, threads, 0, cuda_stream>>>(
        out, in, dst_index, src_index, count, width);
  } else if (copy_by_width && width == 4 && addresses % 4 == 0) {
    StridedCopyKernel<4><<<blocks, threads, 0, cuda_stream>>>(
        out, in, dst_index, src_index, count, width);
  } else {
    StridedCopyKernel<0><<<blocks, threads, 0, cuda_stream>>>(
        out, in, dst_index, src_index, count, width);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

REGISTER_KERNEL(Device::DeviceType::kCUDA, StridedCopy, StridedCopy)

}  // namespace infini_train::kernels::cuda
