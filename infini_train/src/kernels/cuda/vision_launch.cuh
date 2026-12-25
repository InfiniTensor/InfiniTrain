#pragma once

#include <stddef.h>

#include <algorithm>

#include <cuda_runtime.h>

#include "infini_train/include/core/runtime/device_guard.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda::vision {
inline constexpr int kThreads = 256;

inline int Blocks(size_t count) {
  return static_cast<int>(std::min<size_t>((count - 1) / kThreads + 1, 65535));
}

inline cudaStream_t Stream(Device device) {
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}
}  // namespace infini_train::kernels::cuda::vision
