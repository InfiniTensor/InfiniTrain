#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"

namespace infini_train::kernels::cuda {

// Elements per vectorized load/store: 128-bit / sizeof(T).
// float → 4, bf16/half → 8, double → 2.
template <typename T>
constexpr int kVecSize = 16 / sizeof(T);

template <size_t Alignment = 16, typename... Pointers>
bool IsVectorAligned(Pointers... pointers) {
  const auto addresses = (reinterpret_cast<uintptr_t>(pointers) | ...);
  return addresses % Alignment == 0;
}

inline cudaStream_t GetCudaStream(Device device) {
  auto* stream = core::GetDeviceGuardImpl(device.type())->GetStream(device);
  return dynamic_cast<core::cuda::CudaStream*>(stream)->cuda_stream();
}

inline unsigned ElementwiseBlocks(size_t count, unsigned threads = 256) {
  return static_cast<unsigned>(
      std::min<size_t>(CEIL_DIV(count, threads), 65535));
}

inline dim3 ChooseBlockDims(size_t count) {
  return dim3(common::cuda::ChooseBlockSize(count));
}

// Kernels without a grid-stride loop need a separate launch per grid span.
template <typename Launch>
void LaunchElementwiseGrid(size_t count, Launch launch) {
  const dim3 block = ChooseBlockDims(count);
  const dim3 grid(static_cast<unsigned>(
      std::min<size_t>(CEIL_DIV(count, block.x), INT32_MAX)));
  const size_t step = static_cast<size_t>(grid.x) * block.x;
  for (size_t offset = 0; offset < count; offset += step)
    launch(grid, block, offset);
}

__device__ __forceinline__ void RowOffsets(size_t row, size_t cols,
                                           const CudaBinaryLayout& outer,
                                           int64_t& g_base, int64_t& a_base) {
  if (outer.ndim == 0) {
    g_base = static_cast<int64_t>(row * cols);
    a_base = g_base;
  } else if (outer.ndim == 1) {
    g_base = static_cast<int64_t>(row) * outer.a_strides[0];
    a_base = static_cast<int64_t>(row) * outer.b_strides[0];
  } else {
    CudaOffsets2(row, outer.ndim, outer.out_strides, outer.a_strides,
                 outer.b_strides, g_base, a_base);
  }
}

}  // namespace infini_train::kernels::cuda
