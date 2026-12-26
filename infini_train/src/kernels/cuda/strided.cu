#include <algorithm>
#include <cstdint>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/strided_kernel.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
// Ordinary slices and transposes have disjoint destination elements. For
// arbitrary internal aliases, prove that strides span disjoint intervals.
// Otherwise preserve the generic iterator's last-write order on one lane.
bool DisjointDestination(const layout::IndexMap &map) {
  int axes[layout::kDeviceLayoutRank];
  int n = 0;
  for (int d = 0; d < map.rank; ++d) {
    if (map.size[d] <= 1) continue;
    int i = n++;
    while (i && map.right[axes[i - 1]] > map.right[d]) {
      axes[i] = axes[i - 1];
      --i;
    }
    axes[i] = d;
  }
  int64_t last = 0;
  for (int i = 0; i < n; ++i) {
    const int d = axes[i];
    if (map.right[d] <= last) return false;
    last += (map.size[d] - 1) * map.right[d];
  }
  return true;
}

// Both pointers already include the storage offset. The source may broadcast.
// Only the coordinate divisions use a narrower type, never storage offsets.
template <class Index, class Word>
__global__ void CopyStridedKernel(const layout::IndexMap map, const Word *src,
                                  Word *dst) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < map.count; i += int64_t(gridDim.x) * blockDim.x) {
    Index rest = static_cast<Index>(i);
    int64_t in = 0, out = 0;
    for (int d = map.rank - 1; d > 0; --d) {
      const Index extent = static_cast<Index>(map.size[d]);
      const int64_t coord = rest % extent;
      rest /= extent;
      in += coord * map.left[d];
      out += coord * map.right[d];
    }
    in += int64_t(rest) * map.left[0];
    out += int64_t(rest) * map.right[0];
    dst[out] = src[in];
  }
}
}  // namespace

void CopyStrided(Device device, layout::IndexMap map, size_t width,
                 const void *src, void *dst) {
  if (!map.count) return;
  auto *stream = core::GetDeviceGuardImpl(device.type())->GetStream(device);
  const auto cu_stream =
      dynamic_cast<core::cuda::CudaStream *>(stream)->cuda_stream();
  const bool parallel = DisjointDestination(map);
  const int threads = parallel ? 256 : 1;
  const int blocks =
      !parallel ? 1 : std::min<int64_t>(1 + (map.count - 1) / threads, 65535);
  auto copy = [&]<class Word>() {
    auto *from = static_cast<const Word *>(src);
    auto *to = static_cast<Word *>(dst);
    if (map.count <= UINT32_MAX)
      CopyStridedKernel<uint32_t>
          <<<blocks, threads, 0, cu_stream>>>(map, from, to);
    else
      CopyStridedKernel<int64_t>
          <<<blocks, threads, 0, cu_stream>>>(map, from, to);
  };
  switch (width) {
    case 1:
      copy.template operator()<uint8_t>();
      break;
    case 2:
      copy.template operator()<uint16_t>();
      break;
    case 4:
      copy.template operator()<uint32_t>();
      break;
    case 8:
      copy.template operator()<uint64_t>();
      break;
    default:
      LOG(FATAL) << "unsupported element width " << width;
  }
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, CopyStrided,
                infini_train::kernels::cuda::CopyStrided)
