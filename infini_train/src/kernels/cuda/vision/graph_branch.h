#pragma once

#include <utility>

#include <cuda_runtime_api.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/device.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

// A graph owner keeps the stream and its events alive through capture and
// replay. All forks originate on one compute stream. The last completion
// event covers every earlier enqueue on this ordered side stream.
class GraphBranch {
 public:
  GraphBranch(Device device, cudaStream_t compute)
      : device_(device), compute_(compute) {
    CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
  }
  ~GraphBranch() {
    cudaStreamDestroy(stream_.cuda_stream());
    cudaEventDestroy(done_);
    cudaEventDestroy(ready_);
  }
  GraphBranch(const GraphBranch &) = delete;
  GraphBranch &operator=(const GraphBranch &) = delete;

  template <class F>
  void Enqueue(const F &operation) {
    auto side = stream_.cuda_stream();
    CUDA_CHECK(cudaEventRecord(ready_, compute_));
    CUDA_CHECK(cudaStreamWaitEvent(side, ready_, 0));
    {
      // Scratch allocations, library handles and kernels must use the
      // same stream, including the corresponding asynchronous frees.
      core::StreamGuard guard(device_, &stream_);
      operation(side);
    }
    CUDA_CHECK(cudaEventRecord(done_, side));
  }

  void Join() { CUDA_CHECK(cudaStreamWaitEvent(compute_, done_, 0)); }
  bool Matches(Device device, cudaStream_t stream) const {
    return device_ == device && compute_ == stream;
  }

 private:
  Device device_;
  cudaStream_t compute_;
  core::cuda::CudaStream stream_{0};
  cudaEvent_t ready_ = nullptr, done_ = nullptr;
};

// Opt in only during a capture that owns a separate convolution stream.
// Eager execution and unrelated graphs keep their usual ordering.
class ConvGradScope {
 public:
  explicit ConvGradScope(GraphBranch &branch)
      : previous_(std::exchange(active_, &branch)) {}
  ~ConvGradScope() { active_ = previous_; }
  ConvGradScope(const ConvGradScope &) = delete;
  ConvGradScope &operator=(const ConvGradScope &) = delete;

  static GraphBranch *Get(Device device, cudaStream_t stream) {
    return active_ && active_->Matches(device, stream) ? active_ : nullptr;
  }

 private:
  inline static thread_local GraphBranch *active_ = nullptr;
  GraphBranch *previous_;
};

}  // namespace infini_train::kernels::cuda
