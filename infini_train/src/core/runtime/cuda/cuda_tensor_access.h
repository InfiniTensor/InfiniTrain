#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <cuda_runtime_api.h>

#include "infini_train/include/tensor.h"

namespace infini_train {
namespace core::cuda {
struct CudaSubmission {
  cudaStream_t stream;
  uint64_t sequence = 0;
};

struct TrackedCudaAccess {
  size_t begin;
  size_t end;
  bool write;
  std::shared_ptr<CudaSubmission> submission;
};

}  // namespace core::cuda

struct TensorBuffer::StreamUses {
  explicit StreamUses(core::Stream *stream);
  void Release(void *data);

  // The CUDA runtime owns the stream handles for the process lifetime.
  cudaStream_t allocation_stream;
  std::mutex mutex;
  std::unordered_map<cudaStream_t, cudaEvent_t> last_use;
  std::vector<core::cuda::TrackedCudaAccess> accesses;
};

}  // namespace infini_train
