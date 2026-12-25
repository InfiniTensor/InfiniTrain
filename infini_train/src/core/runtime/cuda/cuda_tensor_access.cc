#include "infini_train/src/core/runtime/cuda/cuda_tensor_access.h"

#include <algorithm>
#include <iterator>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/tensor_access.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train {
using core::cuda::CudaSubmission;
using core::cuda::TrackedCudaAccess;

TensorBuffer::StreamUses::StreamUses(core::Stream *stream)
    : allocation_stream(
          static_cast<core::cuda::CudaStream *>(stream)->cuda_stream()) {}

void TensorBuffer::StreamUses::Release(void *data) {
  // Issue the free on the allocation stream only after its last foreign uses.
  for (const auto &entry : last_use) {
    CUDA_CHECK(cudaStreamWaitEvent(allocation_stream, entry.second, 0));
    CUDA_CHECK(cudaEventDestroy(entry.second));
  }
  CUDA_CHECK(cudaFreeAsync(data, allocation_stream));
}

void TensorBuffer::RecordStream(core::Stream *stream) {
  if (stream_uses_ && stream) {
    const auto cuda_stream =
        static_cast<core::cuda::CudaStream *>(stream)->cuda_stream();
    if (cuda_stream == stream_uses_->allocation_stream) {
      return;
    }
    core::DeviceGuard guard(device_);
    std::lock_guard lock(stream_uses_->mutex);
    auto &event = stream_uses_->last_use[cuda_stream];
    cudaError_t record_status = cudaSuccess;
    if (!event) {
      record_status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    }
    if (record_status == cudaSuccess) {
      record_status = cudaEventRecord(event, cuda_stream);
    }
    if (record_status != cudaSuccess) {
      // A launch can already be in flight when event recording fails.
      const auto completion = cudaStreamSynchronize(cuda_stream);
      CUDA_CHECK(completion);
      CUDA_CHECK(record_status);
    }
  }
}

bool Tensor::CanReuseAsCudaGradient() const {
  if (buffer_.use_count() != 1 || is_view_ || offset_ != 0 ||
      SizeInBytes() != buffer_->Size() || !IsContiguous() ||
      !buffer_->stream_uses_) {
    return false;
  }
  const auto device = GetDevice();
  const auto *impl = core::GetDeviceGuardImpl(device.type());
  const auto *stream =
      static_cast<core::cuda::CudaStream *>(impl->GetStream(device));
  auto &uses = *buffer_->stream_uses_;
  std::lock_guard lock(uses.mutex);
  // The allocation stream orders all recorded uses of an eligible buffer.
  return uses.allocation_stream == stream->cuda_stream() &&
         uses.last_use.empty();
}

struct core::TensorAccessGuard::State {
  struct Request {
    std::shared_ptr<TensorBuffer> buffer;
    core::Stream *stream;
    TrackedCudaAccess access;
  };

  static thread_local State *active;
  State *parent = nullptr;
  bool started = false;
  std::vector<Request> requests;
  std::vector<std::shared_ptr<CudaSubmission>> submissions;
};

thread_local core::TensorAccessGuard::State
    *core::TensorAccessGuard::State::active = nullptr;

core::TensorAccessGuard::TensorAccessGuard(std::string_view operation)
    : operation_(operation) {}

core::TensorAccessGuard::~TensorAccessGuard() { Finish(); }

void core::TensorAccessGuard::Add(const Tensor &tensor, TensorAccessMode mode,
                                  Stream *stream) {
  if (!tensor.buffer_ || !tensor.buffer_->stream_uses_ ||
      tensor.NumElements() == 0) {
    return;
  }
  if (!state_) {
    state_ = std::make_unique<State>();
  }
  CHECK(!state_->started);
  if (!stream) {
    const auto device = tensor.GetDevice();
    stream = GetDeviceGuardImpl(device.type())->GetStream(device);
  }
  const auto handle = static_cast<cuda::CudaStream *>(stream)->cuda_stream();
  auto &submissions = state_->submissions;
  auto match = std::find_if(
      submissions.begin(), submissions.end(),
      [handle](const auto &item) { return item->stream == handle; });
  if (match == submissions.end()) {
    submissions.push_back(
        std::make_shared<CudaSubmission>(CudaSubmission{handle}));
    match = std::prev(submissions.end());
  }
  state_->requests.push_back(
      {tensor.buffer_,
       stream,
       {tensor.offset_, tensor.offset_ + tensor.StorageSpanBytes(),
        mode != TensorAccessMode::kRead, *match}});
}

void core::TensorAccessGuard::Begin() {
  if (!state_) {
    return;
  }
  CHECK(!state_->started);
  std::lock_guard lock(cuda::CudaSubmissionMutex());
  const auto conflicts = [](const TrackedCudaAccess &left,
                            const TrackedCudaAccess &right) {
    return left.submission->stream != right.submission->stream &&
           (left.write || right.write) && left.begin < right.end &&
           right.begin < left.end;
  };
  const auto reject = [&](const State::Request &request,
                          const TrackedCudaAccess &prior) {
    const auto &access = request.access;
    std::ostringstream message;
    message << operation_ << ": conflicting CUDA access to shared Storage "
            << request.buffer.get() << ": stream " << access.submission->stream
            << (access.write ? " writes [" : " reads [") << access.begin << ", "
            << access.end << "), overlaps stream " << prior.submission->stream
            << (prior.write ? " write [" : " read [") << prior.begin << ", "
            << prior.end
            << "); establish a stream dependency before submitting";
    throw std::runtime_error(message.str());
  };
  for (const auto &request : state_->requests) {
    const auto &access = request.access;
    auto &previous = request.buffer->stream_uses_->accesses;
    std::erase_if(previous, [](const auto &prior) {
      return cuda::IsCudaAccessComplete(prior.submission->stream,
                                        prior.submission->sequence);
    });
    for (const auto &prior : previous) {
      if (!conflicts(prior, access)) {
        continue;
      }
      core::DeviceGuard guard(request.buffer->GetDevice());
      if (!cuda::IsCudaAccessOrdered(prior.submission->stream,
                                     prior.submission->sequence,
                                     access.submission->stream)) {
        reject(request, prior);
      }
    }
    if (state_->submissions.size() > 1) {
      for (const auto &other : state_->requests) {
        if (&other == &request) {
          break;
        }
        if (other.buffer == request.buffer && conflicts(other.access, access)) {
          reject(request, other.access);
        }
      }
    }
  }
  try {
    for (const auto &request : state_->requests) {
      request.buffer->stream_uses_->accesses.push_back(request.access);
    }
  } catch (...) {
    for (const auto &request : state_->requests) {
      std::erase_if(request.buffer->stream_uses_->accesses,
                    [&](const auto &prior) {
                      return prior.submission == request.access.submission;
                    });
    }
    throw;
  }
  state_->parent = State::active;
  State::active = state_.get();
  state_->started = true;
}

void core::TensorAccessGuard::Finish() {
  if (!state_ || !state_->started) {
    return;
  }
  CHECK_EQ(State::active, state_.get());
  for (const auto &request : state_->requests) {
    request.buffer->RecordStream(request.stream);
  }
  {
    std::lock_guard lock(cuda::CudaSubmissionMutex());
    for (const auto &submission : state_->submissions) {
      submission->sequence = cuda::PublishCudaSubmission(submission->stream);
    }
    for (const auto &request : state_->requests) {
      const auto &access = request.access;
      std::erase_if(
          request.buffer->stream_uses_->accesses, [&](const auto &prior) {
            return prior.submission->stream == access.submission->stream &&
                   prior.submission->sequence != 0 &&
                   prior.submission->sequence < access.submission->sequence &&
                   access.begin <= prior.begin && prior.end <= access.end &&
                   (access.write || !prior.write);
          });
    }
  }
  State::active = state_->parent;
  state_.reset();
}

void core::TensorAccessGuard::RecordAllocation(TensorBuffer &buffer) {
  const auto stream = buffer.stream_uses_->allocation_stream;
  std::shared_ptr<CudaSubmission> submission;
  // An enclosing kernel can write its freshly allocated output after a
  // nested helper returns. Keep that first access pending until it submits.
  for (auto *scope = State::active; scope; scope = scope->parent) {
    for (const auto &candidate : scope->submissions) {
      if (candidate->stream == stream) {
        submission = candidate;
        break;
      }
    }
  }
  if (!submission) {
    std::lock_guard lock(cuda::CudaSubmissionMutex());
    submission = std::make_shared<CudaSubmission>(
        CudaSubmission{stream, cuda::PublishCudaSubmission(stream)});
  }
  buffer.stream_uses_->accesses.push_back(
      {0, buffer.Size(), true, std::move(submission)});
}

}  // namespace infini_train
