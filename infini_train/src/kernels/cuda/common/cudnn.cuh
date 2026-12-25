#pragma once

#include <array>
#include <memory>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/device.h"

#include <cudnn.h>  // IWYU pragma: export

namespace infini_train::kernels::cuda {
#define CUDNN_CHECK(call)                                                    \
  do {                                                                       \
    cudnnStatus_t status = (call);                                           \
    if (status != CUDNN_STATUS_SUCCESS) {                                    \
      LOG(FATAL) << "cuDNN Error: " << cudnnGetErrorString(status) << " at " \
                 << __FILE__ << ":" << __LINE__;                             \
    }                                                                        \
  } while (0)

constexpr int kMaxGpus = 16;

struct CudnnHandleEntry {
  cudnnHandle_t handle = nullptr;
};

inline cudnnHandle_t GetCudnnHandle(Device device, cudaStream_t stream) {
  struct CudnnPool {
    std::mutex mutex;
    std::array<std::vector<std::shared_ptr<CudnnHandleEntry>>, kMaxGpus> pool;
  };
  // Intentionally heap-allocated to avoid destroying handles after CUDA driver
  // shutdown during static destruction (matching CudaStream/CudaBlasHandle).
  static auto *global_pool = new CudnnPool();
  static thread_local std::array<std::shared_ptr<CudnnHandleEntry>, kMaxGpus>
      tls_handles;

  const int idx = device.index();
  CHECK(idx >= 0 && idx < kMaxGpus);
  auto &entry = tls_handles.at(idx);
  if (!entry) {
    std::lock_guard<std::mutex> lock(global_pool->mutex);
    for (const auto &candidate : global_pool->pool.at(idx)) {
      if (candidate.use_count() == 1) {
        entry = candidate;
        break;
      }
    }
    if (!entry) {
      entry = std::make_shared<CudnnHandleEntry>();
      CUDNN_CHECK(cudnnCreate(&entry->handle));
      global_pool->pool.at(idx).push_back(entry);
    }
  }
  CUDNN_CHECK(cudnnSetStream(entry->handle, stream));
  return entry->handle;
}

}  // namespace infini_train::kernels::cuda
