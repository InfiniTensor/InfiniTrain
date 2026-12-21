#include "infini_train/src/core/runtime/cuda/cuda_guard_impl.h"

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <system_error>
#include <vector>

#include <cuda_runtime_api.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/device.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::core::cuda {
namespace {
constexpr int kMaxGpus = 8;
constexpr size_t kBytesPerMB = 1024ULL * 1024ULL;

uint64_t MemPoolReleaseThresholdBytes() {
  constexpr char kEnv[] = "INFINITRAIN_CUDA_MEMPOOL_RELEASE_THRESHOLD_MB";
  const char *pure = std::getenv("INFINITRAIN_PURE_LAYOUT_ABLATION");
  const uint64_t default_mb = pure && std::strcmp(pure, "1") == 0 ? 0 : 512;
  if (const char *value = std::getenv(kEnv); value && *value) {
    const char *end = value + std::strlen(value);
    uint64_t mb = 0;
    const auto [ptr, ec] = std::from_chars(value, end, mb);
    if (ec == std::errc{} && ptr == end &&
        mb <= std::numeric_limits<uint64_t>::max() / kBytesPerMB) {
      return mb * kBytesPerMB;
    }
    LOG(WARNING) << "Invalid " << kEnv << ", using " << default_mb << " MiB";
  }
  return default_mb * kBytesPerMB;
}

static std::array<std::unique_ptr<CudaStream>, kMaxGpus> cuda_streams;
static thread_local std::array<Stream *, kMaxGpus> current_streams = {};
// Each thread exclusively reserves one handle per device. The pool retains
// handles after thread exit for reuse, since CudaBlasHandle deliberately does
// not destroy its CUDA resources during teardown.
struct BlasHandlePool {
  std::mutex mutex;
  std::array<std::vector<std::shared_ptr<CudaBlasHandle>>, kMaxGpus> handles;
};
static BlasHandlePool cuda_blas_handle_pool;
static thread_local std::array<std::shared_ptr<CudaBlasHandle>, kMaxGpus>
    cuda_blas_handles;

static std::array<std::once_flag, kMaxGpus> device_stream_flags;

inline void CheckCudaDevice(Device device) {
  CHECK(device.type() == Device::DeviceType::kCUDA) << std::format(
      "CudaGuardImpl expects CUDA device, but got type={} index={}",
      static_cast<int>(device.type()), device.index());
  const int idx = device.index();
  CHECK(idx >= 0 && idx < kMaxGpus) << std::format(
      "CUDA device index {} out of cache range [0, {}).", idx, kMaxGpus);
}

inline cudaEvent_t GetCudaEvent(Event *event) {
  auto *cuda_event = dynamic_cast<CudaEvent *>(event);
  CHECK_NOTNULL(cuda_event);
  return cuda_event->cuda_event();
}

inline cudaStream_t GetCudaStream(Stream *stream) {
  auto *cuda_stream = dynamic_cast<CudaStream *>(stream);
  CHECK_NOTNULL(cuda_stream);
  return cuda_stream->cuda_stream();
}
}  // namespace

void CudaGuardImpl::InitSingleStream(Device device) {
  CheckCudaDevice(device);

  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));
  CUDA_CHECK(cudaSetDevice(device.index()));

  cuda_streams[device.index()] = std::make_unique<CudaStream>();
  uint64_t threshold = MemPoolReleaseThresholdBytes();
  if (threshold > 0) {
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, device.index()) != cudaSuccess ||
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                &threshold) != cudaSuccess) {
      // Some CUDA-compatible runtimes do not support tuning the default pool.
      (void)cudaGetLastError();
    }
  }
  current_streams[device.index()] = cuda_streams[device.index()].get();

  CUDA_CHECK(cudaSetDevice(current_device));
}

void CudaGuardImpl::InitSingleHandle(Device device) {
  CheckCudaDevice(device);

  auto &handle = cuda_blas_handles.at(device.index());
  if (handle) {
    return;
  }
  std::lock_guard<std::mutex> lock(cuda_blas_handle_pool.mutex);
  auto &pooled_handles = cuda_blas_handle_pool.handles.at(device.index());
  for (const auto &pooled_handle : pooled_handles) {
    // A pool-only reference means no thread currently reserves this handle.
    if (pooled_handle.use_count() == 1) {
      handle = pooled_handle;
      return;
    }
  }

  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));
  CUDA_CHECK(cudaSetDevice(device.index()));

  std::call_once(device_stream_flags.at(device.index()), InitSingleStream,
                 device);

  handle = std::make_shared<CudaBlasHandle>(cuda_streams[device.index()].get());
  pooled_handles.push_back(handle);

  CUDA_CHECK(cudaSetDevice(current_device));
}

CudaGuardImpl::CudaGuardImpl() {}

// device
Device CudaGuardImpl::GetDevice() const {
  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));
  return Device(Device::DeviceType::kCUDA, current_device);
}

void CudaGuardImpl::SetDevice(Device device) const {
  CheckCudaDevice(device);
  CUDA_CHECK(cudaSetDevice(device.index()));
}

int CudaGuardImpl::DeviceCount() const {
  int device_count = 0;
  CUDA_DRIVER_CHECK(cuDeviceGetCount(&device_count));
  return device_count;
}

Device::DeviceType CudaGuardImpl::Type() const {
  return Device::DeviceType::kCUDA;
}

// stream
Stream *CudaGuardImpl::GetStream(Device device) const {
  CheckCudaDevice(device);
  // FIXME(dcj): call_once is process-scoped and assumes single initialization.
  // This can be problematic if the CUDA backend is initialized multiple
  // times within the same process (e.g. in unit tests).
  std::call_once(device_stream_flags.at(device.index()), InitSingleStream,
                 device);
  if (current_streams.at(device.index()) == nullptr) {
    current_streams.at(device.index()) = cuda_streams.at(device.index()).get();
  }
  return current_streams.at(device.index());
}

Stream *CudaGuardImpl::ExchangeStream(Device device, Stream *stream) const {
  CheckCudaDevice(device);
  std::call_once(device_stream_flags.at(device.index()), InitSingleStream,
                 device);
  CHECK_NOTNULL(stream);
  if (current_streams.at(device.index()) == nullptr) {
    current_streams.at(device.index()) = cuda_streams.at(device.index()).get();
  }
  auto *previous_stream = current_streams.at(device.index());
  current_streams[device.index()] = stream;
  return previous_stream;
}

Stream *CudaGuardImpl::CreateStream(Device device) const {
  CheckCudaDevice(device);
  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));
  CUDA_CHECK(cudaSetDevice(device.index()));

  Stream *stream = new CudaStream();

  CUDA_CHECK(cudaSetDevice(current_device));
  return stream;
}

Stream *CudaGuardImpl::CreateStreamWithPriority(Device device,
                                                int priority) const {
  CheckCudaDevice(device);
  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));
  CUDA_CHECK(cudaSetDevice(device.index()));

  Stream *stream = new CudaStream(priority);

  CUDA_CHECK(cudaSetDevice(current_device));
  return stream;
}

void CudaGuardImpl::DestroyStream(Stream *stream) const {
  if (stream == nullptr) {
    return;
  }
  auto *cuda_stream = dynamic_cast<CudaStream *>(stream);
  CHECK_NOTNULL(cuda_stream);
  delete cuda_stream;
}

void CudaGuardImpl::GetStreamPriorityRange(int *low, int *high) const {
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(low, high));
}

// event
void CudaGuardImpl::EventCreate(Event **event) const {
  *event = new CudaEvent();
}

void CudaGuardImpl::EventCreateWithFlags(Event **event, EventFlag flags) const {
  *event = new CudaEvent(flags);
}

void CudaGuardImpl::EventDestroy(Event *event) const {
  if (event == nullptr) {
    return;
  }
  delete event;
}

void CudaGuardImpl::EventRecord(Event *event, Stream *stream) const {
  auto cuda_event = GetCudaEvent(event);
  auto cuda_stream = GetCudaStream(stream);
  CUDA_CHECK(cudaEventRecord(cuda_event, cuda_stream));
}

void CudaGuardImpl::StreamWaitEvent(Stream *stream, Event *event,
                                    uint32_t flags) const {
  auto cuda_event = GetCudaEvent(event);
  auto cuda_stream = GetCudaStream(stream);
  CUDA_CHECK(cudaStreamWaitEvent(cuda_stream, cuda_event, flags));
}

RuntimeStatus CudaGuardImpl::EventSynchronize(Event *event) const {
  auto cuda_event = GetCudaEvent(event);
  cudaError_t status = cudaEventSynchronize(cuda_event);
  if (status == cudaSuccess) {
    return RuntimeStatus::kSuccess;
  }
  if (status == cudaErrorNotReady) {
    return RuntimeStatus::kNotReady;
  }
  LOG(ERROR) << "CudaGuardImpl::EventSynchronize failed: "
             << cudaGetErrorString(status);
  return RuntimeStatus::kError;
}

RuntimeStatus CudaGuardImpl::EventQuery(Event *event) const {
  auto cuda_event = GetCudaEvent(event);
  cudaError_t status = cudaEventQuery(cuda_event);
  if (status == cudaSuccess) {
    return RuntimeStatus::kSuccess;
  }
  if (status == cudaErrorNotReady) {
    return RuntimeStatus::kNotReady;
  }
  LOG(ERROR) << "CudaGuardImpl::EventQuery failed: "
             << cudaGetErrorString(status);
  return RuntimeStatus::kError;
}

float CudaGuardImpl::EventElapsedTime(Event *start_event,
                                      Event *stop_event) const {
  auto start_cuda_event = GetCudaEvent(start_event);
  auto stop_cuda_event = GetCudaEvent(stop_event);
  float elapsed_ms = 0.0f;
  CUDA_CHECK(
      cudaEventElapsedTime(&elapsed_ms, start_cuda_event, stop_cuda_event));
  return elapsed_ms;
}

// sync
void CudaGuardImpl::SynchronizeDevice(Device device) const {
  auto original_device = GetDevice();
  SetDevice(device);

  CUDA_CHECK(cudaDeviceSynchronize());

  SetDevice(original_device);
}

void CudaGuardImpl::SynchronizeStream(Stream *stream) const {
  auto cuda_stream = GetCudaStream(stream);
  CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
}

// blas
BlasHandle *CudaGuardImpl::GetBlasHandle(Device device) const {
  CheckCudaDevice(device);
  if (!cuda_blas_handles.at(device.index())) {
    InitSingleHandle(device);
  }
  auto *handle = cuda_blas_handles.at(device.index()).get();
  CUBLAS_CHECK(cublasSetStream(handle->cublas_handle(),
                               GetCudaStream(GetStream(device))));
  return handle;
}

// memory
void CudaGuardImpl::Malloc(void **dev_ptr, size_t size) {
  CUDA_CHECK(cudaMalloc(dev_ptr, size));
}

void CudaGuardImpl::MallocAsync(void **dev_ptr, size_t size, Stream *stream) {
  auto cuda_stream = GetCudaStream(stream);
  CUDA_CHECK(cudaMallocAsync(dev_ptr, size, cuda_stream));
}

void CudaGuardImpl::Free(void *dev_ptr) { CUDA_CHECK(cudaFree(dev_ptr)); }

void CudaGuardImpl::FreeAsync(void *dev_ptr, Stream *stream) {
  auto cuda_stream = GetCudaStream(stream);
  CUDA_CHECK(cudaFreeAsync(dev_ptr, cuda_stream));
}

void CudaGuardImpl::Memcpy(void *dst, const void *src, size_t count,
                           MemcpyKind kind) {
  if (kind == MemcpyKind::kH2D) {
    CUDA_CHECK(cudaMemcpy(dst, src, count, cudaMemcpyHostToDevice));
  } else if (kind == MemcpyKind::kD2H) {
    CUDA_CHECK(cudaMemcpy(dst, src, count, cudaMemcpyDeviceToHost));
  } else if (kind == MemcpyKind::kD2D) {
    CUDA_CHECK(cudaMemcpy(dst, src, count, cudaMemcpyDeviceToDevice));
  } else {
    LOG(FATAL) << std::format("CudaGuardImpl::Memcpy got invalid MemcpyKind={}",
                              MemcpyKindToString(kind));
  }
}

void CudaGuardImpl::MemcpyAsync(void *dst, const void *src, size_t count,
                                MemcpyKind kind, Stream *stream) {
  auto cuda_stream = GetCudaStream(stream);

  switch (kind) {
    case MemcpyKind::kH2D:
      CUDA_CHECK(cudaMemcpyAsync(dst, src, count, cudaMemcpyHostToDevice,
                                 cuda_stream));
      break;
    case MemcpyKind::kD2H:
      CUDA_CHECK(cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToHost,
                                 cuda_stream));
      break;
    case MemcpyKind::kD2D:
      CUDA_CHECK(cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice,
                                 cuda_stream));
      break;
    default:
      LOG(FATAL) << std::format(
          "CudaGuardImpl::MemcpyAsync got invalid MemcpyKind={}",
          MemcpyKindToString(kind));
  }
}

bool CudaGuardImpl::SupportsStreamOrderedMemory() const { return true; }

bool CudaGuardImpl::StagesHostCopy(const void *src) const {
  if (!src) return false;
  cudaPointerAttributes attrs{};
  const auto status = cudaPointerGetAttributes(&attrs, src);
  if (status != cudaSuccess) {
    // Clear the failed probe before another runtime call checks the last error.
    (void)cudaGetLastError();
    return false;
  }
  return attrs.type == cudaMemoryTypeUnregistered;
}

void CudaGuardImpl::ResetMemPoolHighWatermarks(Device device) const {
  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));

  SetDevice(device);
  cudaMemPool_t pool;
  CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device.index()));

  cuuint64_t zero = 0;
  // High watermark can only be reset to zero; non-zero is illegal.
  CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero));
  CUDA_CHECK(
      cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero));

  CUDA_CHECK(cudaSetDevice(current_device));
}

std::pair<size_t, size_t> CudaGuardImpl::GetMemPoolPeakMB(Device device) const {
  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));

  SetDevice(device);
  cudaMemPool_t pool;
  CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device.index()));

  cuuint64_t used = 0;
  CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used));

  cuuint64_t reserved = 0;
  CUDA_CHECK(
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &reserved));

  CUDA_CHECK(cudaSetDevice(current_device));

  return std::make_pair<size_t, size_t>(
      static_cast<size_t>(used / kBytesPerMB),
      static_cast<size_t>(reserved / kBytesPerMB));
}

INFINI_TRAIN_REGISTER_DEVICE_GUARD_IMPL(Device::DeviceType::kCUDA,
                                        CudaGuardImpl)

}  // namespace infini_train::core::cuda
