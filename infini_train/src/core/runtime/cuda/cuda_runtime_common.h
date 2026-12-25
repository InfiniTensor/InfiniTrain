#pragma once

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "infini_train/include/core/runtime/runtime_common.h"

namespace infini_train::core {
class Stream;
}

namespace infini_train::core::cuda {

// The submission lock protects host-side access registration and event
// snapshots. GPU work and host waits run outside this lock.
std::mutex &CudaSubmissionMutex();
uint64_t PublishCudaSubmission(cudaStream_t stream);
bool IsCudaAccessComplete(cudaStream_t stream, uint64_t sequence);
bool IsCudaAccessOrdered(cudaStream_t producer, uint64_t sequence,
                         cudaStream_t consumer);
void SynchronizeCudaStream(cudaStream_t stream);

class CudaEvent final : public Event {
 public:
  explicit CudaEvent(EventFlag flags = EventFlag::kDefault);
  ~CudaEvent() override;

  cudaEvent_t cuda_event() const;
  void Record(cudaStream_t stream);
  void WaitOn(cudaStream_t stream, uint32_t flags);
  cudaError_t Synchronize();
  cudaError_t Query();

 private:
  cudaEvent_t event_ = nullptr;
  std::mutex mutex_;
  std::unordered_map<cudaStream_t, uint64_t> submissions_;
};

class CudaStream : public Stream {
 public:
  CudaStream();
  explicit CudaStream(int priority);

  // NOTE(dcj):
  // The CudaStream are "leaked": they are created but never destroyed because
  // the destruction of global variables could happen after the CUDA runtime has
  // already been destroyed and thus invoking cudaStreamDestroy could lead to a
  // crash. It's likely an issue in CUDA, but to be safe - let's just "forget"
  // the destruction.
  ~CudaStream() override;

  cudaStream_t cuda_stream() const;

 private:
  cudaStream_t stream_ = nullptr;
};

class CudaBlasHandle : public BlasHandle {
 public:
  explicit CudaBlasHandle(Stream *stream);

  // NOTE(dcj):
  // The CudaBlasHandle are "leaked": they are created but never destroyed
  // because the destruction of global variables could happen after the CUDA
  // runtime has already been destroyed and thus invoking ccublasDestroy could
  // lead to a crash. It's likely an issue in CUDA, but to be safe - let's just
  // "forget" the destruction.
  ~CudaBlasHandle() override;

  cublasHandle_t cublas_handle() const;

 private:
  cublasHandle_t cublas_handle_;
};

}  // namespace infini_train::core::cuda
