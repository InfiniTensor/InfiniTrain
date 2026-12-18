#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <cstddef>
#include <cstdint>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"

namespace infini_train::core::cuda {
namespace {
// Match PyTorch's 32 MiB per-stream cuBLAS workspace so large-SM GPUs (e.g.
// RTX 5090 sm_120, 170 SMs) retain cublasLt Split-K kernels on backward GEMMs.
constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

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

CudaEvent::CudaEvent(EventFlag flags) {
  CUDA_CHECK(cudaEventCreateWithFlags(&event_, ToCudaEventFlags(flags)));
}

CudaEvent::~CudaEvent() {
  if (event_ != nullptr) {
    CUDA_CHECK(cudaEventDestroy(event_));
  }
}

cudaEvent_t CudaEvent::cuda_event() const { return event_; }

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
  CUDA_CHECK(cudaGetDevice(&device_index_));
  CUBLAS_CHECK(cublasCreate(&cublas_handle_));
  SetStream(dynamic_cast<CudaStream *>(stream)->cuda_stream());
}

CudaBlasHandle::~CudaBlasHandle() {
  // Do nothing.
}

cublasHandle_t CudaBlasHandle::cublas_handle() const { return cublas_handle_; }

void CudaBlasHandle::SetStream(cudaStream_t stream) {
  if (stream == current_stream_ && !stream_workspaces_.empty()) {
    return;
  }
  void *workspace = nullptr;
  for (const auto &[cached_stream, cached_workspace] : stream_workspaces_) {
    if (cached_stream == stream) {
      workspace = cached_workspace;
      break;
    }
  }
  if (workspace == nullptr) {
    int prev_device = -1;
    CUDA_CHECK(cudaGetDevice(&prev_device));
    if (prev_device != device_index_) {
      CUDA_CHECK(cudaSetDevice(device_index_));
    }
    CUDA_CHECK(cudaMalloc(&workspace, kCublasWorkspaceBytes));
    if (prev_device != device_index_) {
      CUDA_CHECK(cudaSetDevice(prev_device));
    }
    stream_workspaces_.emplace_back(stream, workspace);
  }
  CUBLAS_CHECK(cublasSetStream(cublas_handle_, stream));
  CUBLAS_CHECK(
      cublasSetWorkspace(cublas_handle_, workspace, kCublasWorkspaceBytes));
  current_stream_ = stream;
}

cudaStream_t GetCudaStream(const Device &device) {
  auto *stream = dynamic_cast<CudaStream *>(
      GetDeviceGuardImpl(device.type())->GetStream(device));
  CHECK(stream != nullptr) << "Expected CudaStream for device " << device;
  return stream->cuda_stream();
}

}  // namespace infini_train::core::cuda
