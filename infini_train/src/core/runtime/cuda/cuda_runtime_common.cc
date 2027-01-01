#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <algorithm>
#include <utility>

#include "infini_train/include/common/cuda/common_cuda.h"

namespace infini_train::core::cuda {
namespace {
using Submissions = std::unordered_map<cudaStream_t, uint64_t>;

struct StreamProgress {
  uint64_t submitted = 0;
  uint64_t completed = 0;
  Submissions waits;
};

StreamProgress &Progress(cudaStream_t stream) {
  static std::unordered_map<cudaStream_t, StreamProgress> streams;
  return streams[stream];
}

void ObserveCompletion(const Submissions &submissions) {
  std::lock_guard lock(CudaSubmissionMutex());
  for (const auto &[stream, sequence] : submissions) {
    auto &completed = Progress(stream).completed;
    completed = std::max(completed, sequence);
  }
}

uint32_t ToCudaEventFlags(EventFlag flags) {
  switch (flags) {
    case EventFlag::kDefault:
      return cudaEventDefault;
    case EventFlag::kBlockingSync:
      return cudaEventBlockingSync;
    case EventFlag::kDisableTiming:
      return cudaEventDisableTiming;
    case EventFlag::kInterprocess:
      // CUDA requires cudaEventDisableTiming with interprocess events.
      return cudaEventInterprocess | cudaEventDisableTiming;
    default:
      LOG(FATAL) << "Unsupported EventFlag value: "
                 << static_cast<uint32_t>(flags);
  }
  return cudaEventDefault;
}
}  // namespace

std::mutex &CudaSubmissionMutex() {
  static std::mutex mutex;
  return mutex;
}

uint64_t PublishCudaSubmission(cudaStream_t stream) {
  return ++Progress(stream).submitted;
}

bool IsCudaAccessComplete(cudaStream_t stream, uint64_t sequence) {
  return sequence != 0 && Progress(stream).completed >= sequence;
}

bool IsCudaAccessOrdered(cudaStream_t producer, uint64_t sequence,
                         cudaStream_t consumer) {
  if (sequence == 0) {
    return false;
  }
  const auto &waits = Progress(consumer).waits;
  const auto wait = waits.find(producer);
  if (wait != waits.end() && wait->second >= sequence) {
    return true;
  }
  auto &prior = Progress(producer);
  if (prior.completed >= sequence) {
    return true;
  }
  const auto query_status = cudaStreamQuery(producer);
  if (query_status == cudaErrorNotReady) {
    return false;
  }
  CUDA_CHECK(query_status);
  prior.completed = prior.submitted;
  return true;
}

void SynchronizeCudaStream(cudaStream_t stream) {
  Submissions waits;
  uint64_t sequence;
  {
    std::lock_guard lock(CudaSubmissionMutex());
    const auto &progress = Progress(stream);
    waits = progress.waits;
    sequence = progress.submitted;
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  ObserveCompletion(waits);
  std::lock_guard lock(CudaSubmissionMutex());
  auto &completed = Progress(stream).completed;
  completed = std::max(completed, sequence);
}

CudaEvent::CudaEvent(EventFlag flags) {
  CUDA_CHECK(cudaEventCreateWithFlags(&event_, ToCudaEventFlags(flags)));
}

CudaEvent::~CudaEvent() {
  if (event_ != nullptr) {
    CUDA_CHECK(cudaEventDestroy(event_));
  }
}

cudaEvent_t CudaEvent::cuda_event() const { return event_; }

void CudaEvent::Record(cudaStream_t stream) {
  std::lock_guard event_lock(mutex_);
  std::lock_guard submission_lock(CudaSubmissionMutex());
  const auto &progress = Progress(stream);
  auto snapshot = progress.waits;
  snapshot[stream] = progress.submitted;
  CUDA_CHECK(cudaEventRecord(event_, stream));
  submissions_ = std::move(snapshot);
}

void CudaEvent::WaitOn(cudaStream_t stream, uint32_t flags) {
  std::lock_guard event_lock(mutex_);
  std::lock_guard submission_lock(CudaSubmissionMutex());
  auto &waits = Progress(stream).waits;
  CUDA_CHECK(cudaStreamWaitEvent(stream, event_, flags));
  for (const auto &[producer, sequence] : submissions_) {
    if (producer != stream) {
      auto &covered = waits[producer];
      covered = std::max(covered, sequence);
    }
  }
}

cudaError_t CudaEvent::Synchronize() {
  std::lock_guard lock(mutex_);
  const auto status = cudaEventSynchronize(event_);
  if (status == cudaSuccess) {
    ObserveCompletion(submissions_);
  }
  return status;
}

cudaError_t CudaEvent::Query() {
  std::lock_guard lock(mutex_);
  const auto status = cudaEventQuery(event_);
  if (status == cudaSuccess) {
    ObserveCompletion(submissions_);
  }
  return status;
}

CudaStream::CudaStream() { CUDA_CHECK(cudaStreamCreate(&stream_)); }

CudaStream::CudaStream(int priority) {
  CUDA_CHECK(
      cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, priority));
}

CudaStream::~CudaStream() {
  // Do nothing.
}

cudaStream_t CudaStream::cuda_stream() const { return stream_; }

CudaBlasHandle::CudaBlasHandle(Stream *stream) {
  CUBLAS_CHECK(cublasCreate(&cublas_handle_));
  CUBLAS_CHECK(cublasSetStream(
      cublas_handle_, dynamic_cast<CudaStream *>(stream)->cuda_stream()));
}

CudaBlasHandle::~CudaBlasHandle() {
  // Do nothing.
}

cublasHandle_t CudaBlasHandle::cublas_handle() const { return cublas_handle_; }

}  // namespace infini_train::core::cuda
