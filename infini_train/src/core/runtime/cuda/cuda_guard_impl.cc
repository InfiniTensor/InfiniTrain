#include "infini_train/src/core/runtime/cuda/cuda_guard_impl.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/device.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::core::cuda {
namespace {
constexpr int kMaxGpus = 8;
constexpr size_t kBytesPerMB = 1024ULL * 1024ULL;
constexpr size_t kMinBlockAlignment = 512;
constexpr size_t kMinBestFitWasteBytes = 4096;

inline size_t RoundUpBlockSize(size_t size) {
  if (size > std::numeric_limits<size_t>::max() - (kMinBlockAlignment - 1)) {
    return size;
  }
  return (size + kMinBlockAlignment - 1) & ~(kMinBlockAlignment - 1);
}

inline size_t MaxBestFitSize(size_t block_size) {
  const size_t slack = std::max(block_size / 4U, kMinBestFitWasteBytes);
  if (block_size > std::numeric_limits<size_t>::max() - slack) {
    return std::numeric_limits<size_t>::max();
  }
  return block_size + slack;
}

class ScopedCudaDevice {
 public:
  explicit ScopedCudaDevice(int device_index) {
    if (device_index >= 0 && cudaGetDevice(&prev_device_) == cudaSuccess &&
        prev_device_ != device_index) {
      if (cudaSetDevice(device_index) == cudaSuccess) {
        switched_ = true;
      }
    }
  }

  ~ScopedCudaDevice() {
    if (switched_) {
      (void)cudaSetDevice(prev_device_);
    }
  }

  ScopedCudaDevice(const ScopedCudaDevice &) = delete;
  ScopedCudaDevice &operator=(const ScopedCudaDevice &) = delete;

 private:
  int prev_device_ = -1;
  bool switched_ = false;
};

inline void FreeAsyncIgnoreUnloading(void *ptr, cudaStream_t stream) {
  const cudaError_t status = cudaFreeAsync(ptr, stream);
  if (status != cudaSuccess && status != cudaErrorCudartUnloading) {
    CUDA_CHECK(status);
  }
}

// Per-device, same-stream best-fit size-class cache layered over the default
// CUDA stream-ordered memory pool. Blocks are only recycled back to the exact
// same (device, cudaStream_t) where they were freed, so FIFO stream ordering
// preserves safety with zero synchronization while avoiding repeated host-side
// driver calls to cudaMallocAsync / cudaFreeAsync. CUDA Graph capture is not
// used in InfiniTrain, so cudaStreamIsCapturing is omitted from the hot path.
// Intentionally leaked at process exit (matching CudaStream / CudaBlasHandle)
// so static-teardown ordering against the CUDA runtime cannot crash.
class StreamCachingAllocator {
 public:
  void Allocate(int device_index, cudaStream_t stream, size_t size,
                void **dev_ptr, void (*ensure_pool)(int)) {
    CHECK_NOTNULL(dev_ptr);
    if (size == 0) {
      *dev_ptr = nullptr;
      return;
    }
    CHECK(device_index >= 0 && device_index < kMaxGpus)
        << "CUDA device index " << device_index << " out of range.";
    const size_t block_size = RoundUpBlockSize(size);
    const size_t max_fit = MaxBestFitSize(block_size);
    auto &cache = devices_.at(device_index);
    {
      std::lock_guard<std::mutex> lock(cache.mutex);
      auto stream_it = cache.streams.find(stream);
      if (stream_it != cache.streams.end()) {
        auto &free_blocks = stream_it->second.free_blocks;
        auto bucket_it = free_blocks.lower_bound(block_size);
        if (bucket_it != free_blocks.end() && bucket_it->first <= max_fit) {
          const size_t alloc_size = bucket_it->first;
          void *ptr = bucket_it->second.back();
          bucket_it->second.pop_back();
          if (bucket_it->second.empty()) {
            free_blocks.erase(bucket_it);
          }
          stream_it->second.cached_bytes -= alloc_size;
          if (free_blocks.empty()) {
            cache.streams.erase(stream_it);
          }
          cache.cached_bytes -= alloc_size;
          cache.live_blocks.emplace(ptr, alloc_size);
          cache.active_bytes += alloc_size;
          cache.peak_active_bytes =
              std::max(cache.peak_active_bytes, cache.active_bytes);
          *dev_ptr = ptr;
          return;
        }
      }
    }

    ScopedCudaDevice device_scope(device_index);
    ensure_pool(device_index);
    cudaError_t status = cudaMallocAsync(dev_ptr, block_size, stream);
    if (status == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      FlushDevice(device_index);
      status = cudaMallocAsync(dev_ptr, block_size, stream);
    }
    if (status == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      TrimDefaultMemPool(device_index);
      status = cudaMallocAsync(dev_ptr, block_size, stream);
    }
    CUDA_CHECK(status);

    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.live_blocks.emplace(*dev_ptr, block_size);
    cache.active_bytes += block_size;
    cache.peak_active_bytes =
        std::max(cache.peak_active_bytes, cache.active_bytes);
  }

  void Deallocate(int device_index, cudaStream_t stream, void *dev_ptr) {
    if (dev_ptr == nullptr) {
      return;
    }
    if (device_index >= 0 && device_index < kMaxGpus) {
      auto &cache = devices_.at(device_index);
      std::lock_guard<std::mutex> lock(cache.mutex);
      auto it = cache.live_blocks.find(dev_ptr);
      if (it != cache.live_blocks.end()) {
        const size_t block_size = it->second;
        cache.live_blocks.erase(it);
        cache.active_bytes -= block_size;
        auto &stream_cache = cache.streams[stream];
        stream_cache.free_blocks[block_size].push_back(dev_ptr);
        stream_cache.cached_bytes += block_size;
        cache.cached_bytes += block_size;
        return;
      }
    }
    // Cold path: if freed via a stream on a different device than the owning
    // allocation, clear the owning device's tracking entry to avoid leaking
    // active_bytes or triggering ABA mismatches on future pointer reuse.
    for (int other = 0; other < kMaxGpus; ++other) {
      if (other == device_index) {
        continue;
      }
      auto &other_cache = devices_.at(other);
      std::lock_guard<std::mutex> lock(other_cache.mutex);
      auto it = other_cache.live_blocks.find(dev_ptr);
      if (it != other_cache.live_blocks.end()) {
        other_cache.active_bytes -= it->second;
        other_cache.live_blocks.erase(it);
        break;
      }
    }
    FreeAsyncIgnoreUnloading(dev_ptr, stream);
  }

  void FlushStream(int device_index, cudaStream_t stream) {
    if (device_index < 0 || device_index >= kMaxGpus) {
      return;
    }
    // Hold cache.mutex while issuing cudaFreeAsync so a concurrent
    // FlushDevice cannot race with DestroyStream and free on a dead stream.
    auto &cache = devices_.at(device_index);
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.streams.find(stream);
    if (it == cache.streams.end()) {
      return;
    }
    const size_t freed_bytes = it->second.cached_bytes;
    StreamBlockCache to_free = std::move(it->second);
    cache.streams.erase(it);
    ScopedCudaDevice device_scope(device_index);
    if (freed_bytes > 0) {
      UpdatePeakExternalBeforeFlushLocked(device_index, cache);
    }
    for (const auto &[block_size, ptrs] : to_free.free_blocks) {
      (void)block_size;
      for (void *ptr : ptrs) {
        FreeAsyncIgnoreUnloading(ptr, stream);
      }
    }
    cache.cached_bytes -= freed_bytes;
    if (freed_bytes > 0) {
      ResetPoolUsedHigh(device_index);
    }
  }

  void FlushDevice(int device_index) {
    if (device_index < 0 || device_index >= kMaxGpus) {
      return;
    }
    auto &cache = devices_.at(device_index);
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.streams.empty()) {
      return;
    }
    const size_t freed_bytes = cache.cached_bytes;
    std::unordered_map<cudaStream_t, StreamBlockCache> to_free;
    to_free.swap(cache.streams);
    ScopedCudaDevice device_scope(device_index);
    if (freed_bytes > 0) {
      UpdatePeakExternalBeforeFlushLocked(device_index, cache);
    }
    for (const auto &[stream, stream_cache] : to_free) {
      for (const auto &[block_size, ptrs] : stream_cache.free_blocks) {
        (void)block_size;
        for (void *ptr : ptrs) {
          FreeAsyncIgnoreUnloading(ptr, stream);
        }
      }
    }
    cache.cached_bytes = 0;
    if (freed_bytes > 0) {
      ResetPoolUsedHigh(device_index);
    }
  }

  void ReclaimDeviceMemory(int device_index) {
    if (device_index < 0 || device_index >= kMaxGpus) {
      return;
    }
    FlushDevice(device_index);
    TrimDefaultMemPool(device_index);
  }

  void ResetPeak(int device_index) {
    auto &cache = devices_.at(device_index);
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.peak_active_bytes = cache.active_bytes;
    cache.peak_external_bytes = 0;
    cudaMemPool_t pool = nullptr;
    CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device_index));
    cuuint64_t zero = 0;
    // High watermark can only be reset to zero; non-zero is illegal.
    CUDA_CHECK(
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero));
    CUDA_CHECK(
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero));
  }

  std::pair<size_t, size_t> GetPeakBytes(int device_index) {
    auto &cache = devices_.at(device_index);
    std::lock_guard<std::mutex> lock(cache.mutex);
    cudaMemPool_t pool = nullptr;
    CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device_index));
    cuuint64_t pool_used_high = 0;
    CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh,
                                       &pool_used_high));
    cuuint64_t reserved = 0;
    CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh,
                                       &reserved));
    const size_t uncached_pool_used =
        pool_used_high > cache.cached_bytes
            ? static_cast<size_t>(pool_used_high - cache.cached_bytes)
            : size_t{0};
    const size_t used =
        std::min(static_cast<size_t>(reserved),
                 std::max({cache.peak_active_bytes, cache.peak_external_bytes,
                           uncached_pool_used}));
    return {used, static_cast<size_t>(reserved)};
  }

 private:
  struct StreamBlockCache {
    std::map<size_t, std::vector<void *>> free_blocks;
    size_t cached_bytes = 0;
  };

  struct DeviceBlockCache {
    std::mutex mutex;
    std::unordered_map<cudaStream_t, StreamBlockCache> streams;
    std::unordered_map<void *, size_t> live_blocks;
    size_t active_bytes = 0;
    size_t peak_active_bytes = 0;
    size_t peak_external_bytes = 0;
    size_t cached_bytes = 0;
  };

  static void UpdatePeakExternalBeforeFlushLocked(int device_index,
                                                  DeviceBlockCache &cache) {
    cudaMemPool_t pool = nullptr;
    cuuint64_t pool_used_high = 0;
    if (cudaDeviceGetDefaultMemPool(&pool, device_index) != cudaSuccess ||
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh,
                                &pool_used_high) != cudaSuccess) {
      return;
    }
    const size_t prior_uncached =
        pool_used_high > cache.cached_bytes
            ? static_cast<size_t>(pool_used_high - cache.cached_bytes)
            : size_t{0};
    cache.peak_external_bytes =
        std::max(cache.peak_external_bytes, prior_uncached);
  }

  static void ResetPoolUsedHigh(int device_index) {
    cudaMemPool_t pool = nullptr;
    cuuint64_t zero = 0;
    if (cudaDeviceGetDefaultMemPool(&pool, device_index) == cudaSuccess) {
      (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);
    }
  }

  static void TrimDefaultMemPool(int device_index) {
    ScopedCudaDevice device_scope(device_index);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaMemPool_t pool = nullptr;
    CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device_index));
    CUDA_CHECK(cudaMemPoolTrimTo(pool, 0));
  }

  std::array<DeviceBlockCache, kMaxGpus> devices_;
};

StreamCachingAllocator &GetStreamCachingAllocator() {
  static auto *kInstance = new StreamCachingAllocator();
  return *kInstance;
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
static std::array<std::once_flag, kMaxGpus> device_mempool_flags;

void ConfigureDefaultMemPool(int device_index) {
  cudaMemPool_t pool = nullptr;
  CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device_index));
  // Retain freed blocks in the default stream-ordered pool instead of
  // releasing them back to the OS on sync or when the stream drains (the
  // default threshold of 0 causes repeated driver-level alloc/release churn).
  cuuint64_t release_threshold = std::numeric_limits<cuuint64_t>::max();
  CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                     &release_threshold));
}

void EnsureDefaultMemPoolConfigured(int device_index) {
  std::call_once(device_mempool_flags.at(device_index), ConfigureDefaultMemPool,
                 device_index);
}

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

inline CudaStream *GetCudaStreamObj(Stream *stream) {
  auto *cuda_stream = dynamic_cast<CudaStream *>(stream);
  CHECK_NOTNULL(cuda_stream);
  return cuda_stream;
}

inline cudaStream_t GetCudaStream(Stream *stream) {
  return GetCudaStreamObj(stream)->cuda_stream();
}
}  // namespace

void CudaGuardImpl::InitSingleStream(Device device) {
  CheckCudaDevice(device);

  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));
  CUDA_CHECK(cudaSetDevice(device.index()));
  EnsureDefaultMemPoolConfigured(device.index());

  cuda_streams[device.index()] = std::make_unique<CudaStream>();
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
  EnsureDefaultMemPoolConfigured(device.index());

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
  EnsureDefaultMemPoolConfigured(device.index());

  Stream *stream = new CudaStream(priority);

  CUDA_CHECK(cudaSetDevice(current_device));
  return stream;
}

void CudaGuardImpl::DestroyStream(Stream *stream) const {
  if (stream == nullptr) {
    return;
  }
  auto *cuda_stream = GetCudaStreamObj(stream);
  GetStreamCachingAllocator().FlushStream(cuda_stream->device_index(),
                                          cuda_stream->cuda_stream());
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
  cudaError_t status = cudaMalloc(dev_ptr, size);
  if (status == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();
    int device_index = -1;
    if (cudaGetDevice(&device_index) == cudaSuccess) {
      GetStreamCachingAllocator().ReclaimDeviceMemory(device_index);
      status = cudaMalloc(dev_ptr, size);
    }
  }
  CUDA_CHECK(status);
}

void CudaGuardImpl::MallocAsync(void **dev_ptr, size_t size, Stream *stream) {
  auto *cuda_stream = GetCudaStreamObj(stream);
  GetStreamCachingAllocator().Allocate(cuda_stream->device_index(),
                                       cuda_stream->cuda_stream(), size,
                                       dev_ptr, EnsureDefaultMemPoolConfigured);
}

void CudaGuardImpl::Free(void *dev_ptr) { CUDA_CHECK(cudaFree(dev_ptr)); }

void CudaGuardImpl::FreeAsync(void *dev_ptr, Stream *stream) {
  auto *cuda_stream = GetCudaStreamObj(stream);
  GetStreamCachingAllocator().Deallocate(cuda_stream->device_index(),
                                         cuda_stream->cuda_stream(), dev_ptr);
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

void CudaGuardImpl::ResetMemPoolHighWatermarks(Device device) const {
  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));

  SetDevice(device);
  EnsureDefaultMemPoolConfigured(device.index());
  GetStreamCachingAllocator().ResetPeak(device.index());

  CUDA_CHECK(cudaSetDevice(current_device));
}

std::pair<size_t, size_t> CudaGuardImpl::GetMemPoolPeakMB(Device device) const {
  int current_device = -1;
  CUDA_CHECK(cudaGetDevice(&current_device));

  SetDevice(device);
  const auto [used, reserved] =
      GetStreamCachingAllocator().GetPeakBytes(device.index());

  CUDA_CHECK(cudaSetDevice(current_device));

  return std::make_pair(used / kBytesPerMB, reserved / kBytesPerMB);
}

INFINI_TRAIN_REGISTER_DEVICE_GUARD_IMPL(Device::DeviceType::kCUDA,
                                        CudaGuardImpl)

}  // namespace infini_train::core::cuda
