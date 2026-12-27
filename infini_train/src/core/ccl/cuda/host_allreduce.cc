#include "infini_train/src/core/ccl/cuda/host_allreduce.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::core::cuda {
namespace {

constexpr size_t kHeaderBytes = 64ULL * 1024ULL;
constexpr size_t kArenaBytes = HostAllReduce::kMaxTensorBytes;
constexpr size_t kAlignment = 256;
constexpr uint32_t kInitMagic = 0x48415232U;  // "HAR2"
constexpr size_t kFlagSlots = 1024;
constexpr uint64_t kTaskSlotsMask = kFlagSlots - 1;
constexpr size_t kD2HEventRing = 256;
constexpr size_t kReadyRingSize = 1024;
constexpr uint64_t kReadyRingMask = kReadyRingSize - 1;

struct alignas(128) SharedHeader {
  std::atomic<uint32_t> magic;
  std::atomic<uint32_t> init_status[2];
  std::atomic<uint64_t> d2h_ready[2][kFlagSlots];
  std::atomic<uint64_t> consumed_seq[2];
};

static_assert(std::atomic<uint64_t>::is_always_lock_free);

inline void CpuRelax() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

inline cudaEvent_t GetCudaEvent(core::Event *event) {
  auto *cuda_event = dynamic_cast<CudaEvent *>(event);
  CHECK_NOTNULL(cuda_event);
  return cuda_event->cuda_event();
}

inline size_t AlignUp(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

void ReduceSumScalar(const float *a, const float *b, float *out, size_t begin,
                     size_t end, float scale) {
  if (scale == 1.0f) {
    for (size_t i = begin; i < end; ++i) {
      out[i] = a[i] + b[i];
    }
  } else {
    for (size_t i = begin; i < end; ++i) {
      out[i] = (a[i] + b[i]) * scale;
    }
  }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2"))) void ReduceSumAVX2(const float *a,
                                                   const float *b, float *out,
                                                   size_t begin, size_t end,
                                                   float scale) {
  size_t i = begin;
  const __m256 vscale = _mm256_set1_ps(scale);
  if (scale == 1.0f) {
    for (; i + 8 <= end; i += 8) {
      const __m256 va = _mm256_loadu_ps(a + i);
      const __m256 vb = _mm256_loadu_ps(b + i);
      _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
    }
  } else {
    for (; i + 8 <= end; i += 8) {
      const __m256 va = _mm256_loadu_ps(a + i);
      const __m256 vb = _mm256_loadu_ps(b + i);
      _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_add_ps(va, vb), vscale));
    }
  }
  for (; i < end; ++i) {
    out[i] = (a[i] + b[i]) * scale;
  }
}

__attribute__((target("avx512f"))) void ReduceSumAVX512(
    const float *a, const float *b, float *out, size_t begin, size_t end,
    float scale) {
  size_t i = begin;
  const __m512 vscale = _mm512_set1_ps(scale);
  if (scale == 1.0f) {
    for (; i + 16 <= end; i += 16) {
      const __m512 va = _mm512_loadu_ps(a + i);
      const __m512 vb = _mm512_loadu_ps(b + i);
      _mm512_storeu_ps(out + i, _mm512_add_ps(va, vb));
    }
  } else {
    for (; i + 16 <= end; i += 16) {
      const __m512 va = _mm512_loadu_ps(a + i);
      const __m512 vb = _mm512_loadu_ps(b + i);
      _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_add_ps(va, vb), vscale));
    }
  }
  for (; i < end; ++i) {
    out[i] = (a[i] + b[i]) * scale;
  }
}
#endif

void ReduceRange(const float *a, const float *b, float *out, size_t begin,
                 size_t end, nn::parallel::comm::ReduceOpType op, float scale) {
  using nn::parallel::comm::ReduceOpType;
  if (op == ReduceOpType::kSum || op == ReduceOpType::kAvg) {
#if defined(__x86_64__) || defined(__i386__)
    static const bool has_avx512 = __builtin_cpu_supports("avx512f");
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx512) {
      ReduceSumAVX512(a, b, out, begin, end, scale);
      return;
    }
    if (has_avx2) {
      ReduceSumAVX2(a, b, out, begin, end, scale);
      return;
    }
#endif
    ReduceSumScalar(a, b, out, begin, end, scale);
    return;
  }
  if (op == ReduceOpType::kProd) {
    for (size_t i = begin; i < end; ++i) {
      out[i] = a[i] * b[i];
    }
    return;
  }
  if (op == ReduceOpType::kMin) {
    for (size_t i = begin; i < end; ++i) {
      out[i] = std::min(a[i], b[i]);
    }
    return;
  }
  if (op == ReduceOpType::kMax) {
    for (size_t i = begin; i < end; ++i) {
      out[i] = std::max(a[i], b[i]);
    }
  }
}

struct TaskState {
  void MarkPrepared() { prepared.store(true, std::memory_order_release); }

  bool IsPrepared() const { return prepared.load(std::memory_order_acquire); }

  void WaitPrepared() {
    while (!prepared.load(std::memory_order_acquire)) {
      CpuRelax();
    }
  }

  std::atomic<bool> prepared{false};
};

struct Task {
  std::shared_ptr<TaskState> state;
  cudaEvent_t d2h_event = nullptr;
  core::Event *done_event = nullptr;
  void *device_ptr = nullptr;
  size_t count = 0;
  size_t offset = 0;
  uint64_t sequence = 0;
  nn::parallel::comm::ReduceOpType op = nn::parallel::comm::ReduceOpType::kSum;
};

}  // namespace

struct HostAllReduce::Impl {
  Impl(Device dev, int rank, int world, std::string pg_name)
      : device(dev),
        group_rank(rank),
        world_size(world),
        process_group_name(std::move(pg_name)) {}

  Device device;
  int group_rank = 0;
  int world_size = 0;
  std::string process_group_name;

  int fd = -1;
  char *mapping = nullptr;
  SharedHeader *header = nullptr;
  float *arena = nullptr;
  float *output_arena = nullptr;
  std::string shm_path;
  bool registered = false;

  cudaStream_t d2h_stream = nullptr;
  cudaStream_t h2d_stream = nullptr;
  std::vector<cudaEvent_t> d2h_done_events;

  std::thread worker;
  std::thread summer;

  std::mutex queue_mutex;
  std::condition_variable queue_cv;
  std::deque<Task> queue;
  std::atomic<bool> stop{false};

  std::array<Task, kReadyRingSize> ready_ring;
  std::mutex ready_mutex;
  std::condition_variable ready_cv;
  uint64_t ready_head = 0;
  uint64_t ready_tail = 0;
  bool summer_stop = false;
  uint64_t ready_produced = 0;
  std::atomic<uint64_t> d2h_retired_seq{0};

  uint64_t next_sequence = 1;
  size_t next_offset = 0;
  uint64_t wrap_barrier_seq = 0;

  explicit Impl(HostAllReduce::Impl &&) = delete;

  float *Arena(size_t index) const {
    return reinterpret_cast<float *>(mapping + kHeaderBytes +
                                     index * kArenaBytes);
  }

  float *InputArena(int rank) const { return Arena(static_cast<size_t>(rank)); }

  float *OutputArena(int /*rank*/) const { return output_arena; }

  void WorkerLoop();
  void SummerLoop();
  void ProcessTask(const Task &task);
  void ProcessReadyTask(Task &task);
};

HostAllReduce::HostAllReduce(Device device, int group_rank, int world_size,
                             std::string process_group_name)
    : impl_(std::make_unique<Impl>(device, group_rank, world_size,
                                   std::move(process_group_name))) {}

HostAllReduce::~HostAllReduce() {
  if (!impl_) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(impl_->queue_mutex);
    impl_->stop.store(true, std::memory_order_release);
  }
  impl_->queue_cv.notify_all();
  if (impl_->worker.joinable()) {
    impl_->worker.join();
  }
  {
    std::lock_guard<std::mutex> lock(impl_->ready_mutex);
    impl_->summer_stop = true;
  }
  impl_->ready_cv.notify_all();
  if (impl_->summer.joinable()) {
    impl_->summer.join();
  }
  if (!impl_->shm_path.empty()) {
    std::remove(impl_->shm_path.c_str());
  }
  // Deliberately leave the pinned mapping registered: this object can be
  // destroyed during static teardown after the CUDA runtime is gone, matching
  // the existing stream/comm lifetime convention in ProcessGroup.
}

std::unique_ptr<HostAllReduce> HostAllReduce::Create(
    Device device, int group_rank, int world_size,
    const std::string &process_group_name) {
  auto engine = std::unique_ptr<HostAllReduce>(
      new HostAllReduce(device, group_rank, world_size, process_group_name));
  if (!engine->Initialize()) {
    return nullptr;
  }
  return engine;
}

bool HostAllReduce::Initialize() {
  auto &s = *impl_;
  if (s.world_size != 2 || s.group_rank < 0 || s.group_rank >= 2) {
    return false;
  }
  const char *run_id = std::getenv("INFINI_RUN_ID");
  if (run_id == nullptr || run_id[0] == '\0') {
    return false;
  }
  std::string sanitized = s.process_group_name;
  for (char &c : sanitized) {
    const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '_' || c == '-';
    if (!keep) {
      c = '_';
    }
  }
  s.shm_path =
      std::string("/dev/shm/infini_host_ar_") + run_id + "_" + sanitized + "_2";
  const size_t total_bytes = kHeaderBytes + 2 * kArenaBytes;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  if (s.group_rank == 0) {
    s.fd = open(s.shm_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (s.fd < 0) {
      LOG(WARNING) << "HostAllReduce: failed to create " << s.shm_path;
      return false;
    }
    if (ftruncate(s.fd, static_cast<off_t>(total_bytes)) != 0) {
      LOG(WARNING) << "HostAllReduce: ftruncate failed for " << s.shm_path;
      close(s.fd);
      s.fd = -1;
      std::remove(s.shm_path.c_str());
      return false;
    }
  } else {
    while (true) {
      s.fd = open(s.shm_path.c_str(), O_RDWR);
      if (s.fd >= 0) {
        struct stat st {};
        if (fstat(s.fd, &st) == 0 &&
            static_cast<size_t>(st.st_size) == total_bytes) {
          break;
        }
        close(s.fd);
        s.fd = -1;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        LOG(WARNING) << "HostAllReduce: timed out opening " << s.shm_path;
        return false;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
  }

  s.mapping = static_cast<char *>(
      mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, s.fd, 0));
  if (s.mapping == MAP_FAILED) {
    s.mapping = nullptr;
    LOG(WARNING) << "HostAllReduce: mmap failed for " << s.shm_path;
    if (s.fd >= 0) {
      close(s.fd);
      s.fd = -1;
    }
    return false;
  }
  s.header = reinterpret_cast<SharedHeader *>(s.mapping);
  s.arena = s.InputArena(s.group_rank);

  if (s.group_rank == 0) {
    s.header->magic.store(0, std::memory_order_release);
    s.header->magic.store(kInitMagic, std::memory_order_release);
  } else {
    while (s.header->magic.load(std::memory_order_acquire) != kInitMagic) {
      if (std::chrono::steady_clock::now() >= deadline) {
        LOG(WARNING) << "HostAllReduce: timed out waiting for init magic";
        return false;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }

  cudaError_t reg_status =
      cudaHostRegister(s.mapping, total_bytes, cudaHostRegisterDefault);
  if (reg_status != cudaSuccess) {
    LOG(WARNING) << "HostAllReduce: cudaHostRegister failed: "
                 << cudaGetErrorString(reg_status);
    s.header->init_status[s.group_rank].store(2, std::memory_order_release);
    return false;
  }
  s.registered = true;
  s.header->init_status[s.group_rank].store(1, std::memory_order_release);

  while (true) {
    const uint32_t local =
        s.header->init_status[0].load(std::memory_order_acquire);
    const uint32_t peer =
        s.header->init_status[1].load(std::memory_order_acquire);
    if (local != 0 && peer != 0) {
      if (local != 1 || peer != 1) {
        return false;
      }
      break;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      LOG(WARNING) << "HostAllReduce: timed out waiting for peer init";
      return false;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }

  // Both ranks have mapped the shared arena; drop the name from /dev/shm so
  // an abnormal exit cannot leave a stale 128 MiB arena behind. The mapping
  // stays valid until both processes close it.
  unlink(s.shm_path.c_str());
  s.shm_path.clear();

  CUDA_CHECK(cudaSetDevice(s.device.index()));
  CUDA_CHECK(cudaHostAlloc(&s.output_arena, kArenaBytes, cudaHostAllocDefault));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s.d2h_stream, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s.h2d_stream, cudaStreamNonBlocking));
  s.d2h_done_events.resize(kD2HEventRing);
  for (auto &event : s.d2h_done_events) {
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  }

  s.summer = std::thread([&s] { s.SummerLoop(); });
  s.worker = std::thread([&s] { s.WorkerLoop(); });
  return true;
}

void HostAllReduce::Impl::WorkerLoop() {
  CUDA_CHECK(cudaSetDevice(device.index()));
  while (true) {
    Task task;
    {
      std::unique_lock<std::mutex> lock(queue_mutex);
      queue_cv.wait(lock, [&] {
        return stop.load(std::memory_order_acquire) || !queue.empty();
      });
      if (stop.load(std::memory_order_acquire) && queue.empty()) {
        return;
      }
      task = queue.front();
      queue.pop_front();
    }
    ProcessTask(task);
    if (stop.load(std::memory_order_acquire)) {
      task.state->MarkPrepared();
      return;
    }
    {
      std::unique_lock<std::mutex> lock(ready_mutex);
      ready_cv.wait(lock, [&] {
        return summer_stop || ready_produced - ready_tail < kReadyRingSize;
      });
      if (summer_stop) {
        return;
      }
      const uint64_t idx = ready_produced;
      ready_ring[idx & kReadyRingMask] = std::move(task);
      ++ready_produced;
      ++ready_head;
      ready_cv.notify_all();
    }
  }
}

void HostAllReduce::Impl::SummerLoop() {
  CUDA_CHECK(cudaSetDevice(device.index()));
  while (true) {
    Task task;
    {
      std::unique_lock<std::mutex> lock(ready_mutex);
      ready_cv.wait(lock,
                    [&] { return summer_stop || ready_tail < ready_head; });
      if (ready_tail >= ready_head) {
        if (summer_stop) {
          return;
        }
        continue;
      }
      task = std::move(ready_ring[ready_tail & kReadyRingMask]);
      ++ready_tail;
      ready_cv.notify_all();
    }
    ProcessReadyTask(task);
    task.state->MarkPrepared();
  }
}

void HostAllReduce::Impl::ProcessTask(const Task &task) {
  const size_t slot = static_cast<size_t>(task.sequence & kTaskSlotsMask);

  // D2H was queued on d2h_stream by the caller as soon as the bucket became
  // ready; wait only for that copy so later buckets' copies are already in
  // flight instead of waiting behind this task's reduction and H2D.
  CUDA_CHECK(cudaEventSynchronize(task.d2h_event));
  d2h_retired_seq.store(task.sequence, std::memory_order_release);
  header->d2h_ready[group_rank][slot].store(task.sequence,
                                            std::memory_order_release);

  const int peer = 1 - group_rank;
  while (header->d2h_ready[peer][slot].load(std::memory_order_acquire) <
         task.sequence) {
    if (stop.load(std::memory_order_acquire)) {
      return;
    }
    CpuRelax();
  }
}

void HostAllReduce::Impl::ProcessReadyTask(Task &task) {
  const size_t bytes = task.count * sizeof(float);
  const size_t offset_elems = task.offset / sizeof(float);
  const float scale =
      task.op == nn::parallel::comm::ReduceOpType::kAvg ? 0.5f : 1.0f;

  // Both ranks read the two staged inputs and write an identical result into
  // their own pinned output slot. This removes the rank0 result handshake
  // from the critical path while keeping both H2D copies independent.
  const float *rank0_slot = InputArena(0) + offset_elems;
  const float *rank1_slot = InputArena(1) + offset_elems;
  float *local_out = OutputArena(group_rank) + offset_elems;
  ReduceRange(rank0_slot, rank1_slot, local_out, 0, task.count, task.op, scale);
  CUDA_CHECK(cudaMemcpyAsync(task.device_ptr, local_out, bytes,
                             cudaMemcpyHostToDevice, h2d_stream));
  CUDA_CHECK(cudaEventRecord(GetCudaEvent(task.done_event), h2d_stream));
  // Signal that this rank has finished reading both InputArenas and queued H2D
  // for task.sequence. Before reusing arena offsets across a wrap-around, the
  // producer waits for both ranks' consumed_seq and h2d_stream to pass.
  header->consumed_seq[group_rank].store(task.sequence,
                                         std::memory_order_release);
}

std::shared_ptr<nn::parallel::Work> HostAllReduce::AllReduce(
    const std::shared_ptr<Tensor> &tensor,
    nn::parallel::comm::ReduceOpType reduce_op, core::Stream *compute_stream,
    bool async_op) {
  auto &s = *impl_;
  const size_t count = tensor->NumElements();
  const size_t bytes = count * sizeof(float);
  CHECK_LE(bytes, kArenaBytes);
  CHECK_GT(count, 0);
  const size_t aligned_bytes = AlignUp(bytes, kAlignment);

  const auto device = tensor->GetDevice();
  auto *runtime_impl = infini_train::core::GetDeviceGuardImpl(device.type());
  auto work = std::make_shared<nn::parallel::Work>(device, nullptr);
  runtime_impl->EventRecord(work->ready_event(), compute_stream);

  auto state = std::make_shared<TaskState>();
  Task task;
  task.state = state;
  task.done_event = work->done_event();
  task.device_ptr = tensor->DataPtr();
  task.count = count;
  task.op = reduce_op;

  {
    std::lock_guard<std::mutex> lock(s.queue_mutex);
    if (s.next_offset + aligned_bytes > kArenaBytes) {
      // Wait until both ranks have finished reading the previous arena cycle
      // and local H2D copies from output_arena have drained before wrapping.
      const uint64_t wait_seq = s.next_sequence - 1;
      while (s.header->consumed_seq[0].load(std::memory_order_acquire) <
                 wait_seq ||
             s.header->consumed_seq[1].load(std::memory_order_acquire) <
                 wait_seq) {
        if (s.stop.load(std::memory_order_acquire)) {
          break;
        }
        CpuRelax();
      }
      CUDA_CHECK(cudaStreamSynchronize(s.h2d_stream));
      s.next_offset = 0;
      s.wrap_barrier_seq = wait_seq;
    }
    task.offset = s.next_offset;
    s.next_offset += aligned_bytes;
    task.sequence = s.next_sequence++;
    // Ensure the reusable d2h_done_events ring slot is no longer awaited by
    // WorkerLoop before recording a new event into it.
    if (task.sequence > s.d2h_done_events.size()) {
      const uint64_t min_retired = task.sequence - s.d2h_done_events.size();
      while (s.d2h_retired_seq.load(std::memory_order_acquire) < min_retired) {
        if (s.stop.load(std::memory_order_acquire)) {
          break;
        }
        CpuRelax();
      }
    }
    const size_t event_idx =
        static_cast<size_t>(task.sequence - 1) % s.d2h_done_events.size();
    task.d2h_event = s.d2h_done_events[event_idx];

    // Enqueue the device-to-host copy immediately, ordered after the compute
    // stream work that produced this gradient. Later buckets' copies can be
    // posted on the same stream without waiting for this bucket's CPU sum.
    const size_t offset_elems = task.offset / sizeof(float);
    float *local_slot = s.InputArena(s.group_rank) + offset_elems;
    CUDA_CHECK(cudaStreamWaitEvent(s.d2h_stream,
                                   GetCudaEvent(work->ready_event()), 0));
    CUDA_CHECK(cudaMemcpyAsync(local_slot, task.device_ptr, bytes,
                               cudaMemcpyDeviceToHost, s.d2h_stream));
    CUDA_CHECK(cudaEventRecord(task.d2h_event, s.d2h_stream));
    s.queue.push_back(std::move(task));
  }
  s.queue_cv.notify_one();

  work->SetPrepareWaitCallback([state] { state->WaitPrepared(); },
                               [state] { return state->IsPrepared(); });
  if (async_op) {
    return work;
  }
  work->WaitNonBlocking();
  return nullptr;
}

}  // namespace infini_train::core::cuda
