#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#include <cuda_runtime_api.h>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::test {
namespace {

static_assert(!std::is_default_constructible_v<core::StreamGuard>);
static_assert(!std::is_copy_constructible_v<core::StreamGuard>);
static_assert(!std::is_copy_assignable_v<core::StreamGuard>);
static_assert(!std::is_move_constructible_v<core::StreamGuard>);
static_assert(!std::is_move_assignable_v<core::StreamGuard>);

class StreamGuardTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (cudaGetDeviceCount(&device_count_) != cudaSuccess ||
        device_count_ == 0) {
      GTEST_SKIP() << "Requires CUDA";
    }
    impl_ = core::GetDeviceGuardImpl(Device::DeviceType::kCUDA);
    original_device_ = impl_->GetDevice();
    impl_->SetDevice(device0_);
    original_stream0_ = impl_->GetStream(device0_);
    if (device_count_ > 1) {
      original_stream1_ = impl_->GetStream(device1_);
    }
  }

  void TearDown() override {
    if (!impl_) {
      return;
    }
    impl_->ExchangeStream(device0_, original_stream0_);
    if (device_count_ > 1) {
      impl_->ExchangeStream(device1_, original_stream1_);
    }
    impl_->SetDevice(original_device_);
  }

  const Device device0_{Device::DeviceType::kCUDA, 0};
  const Device device1_{Device::DeviceType::kCUDA, 1};
  int device_count_ = 0;
  core::DeviceGuardImpl *impl_ = nullptr;
  Device original_device_;
  core::Stream *original_stream0_ = nullptr;
  core::Stream *original_stream1_ = nullptr;
};

TEST_F(StreamGuardTest, NestedSameDeviceRestoresPreviousStream) {
  std::unique_ptr<core::Stream> first(impl_->CreateStream(device0_));
  std::unique_ptr<core::Stream> second(impl_->CreateStream(device0_));
  {
    core::StreamGuard outer(device0_, first.get());
    EXPECT_EQ(impl_->GetDevice(), device0_);
    EXPECT_EQ(impl_->GetStream(device0_), first.get());
    {
      core::StreamGuard inner(device0_, second.get());
      EXPECT_EQ(impl_->GetStream(device0_), second.get());
    }
    EXPECT_EQ(impl_->GetStream(device0_), first.get());
  }
  EXPECT_EQ(impl_->GetStream(device0_), original_stream0_);
  EXPECT_EQ(impl_->GetDevice(), device0_);
}

TEST_F(StreamGuardTest, CrossDeviceRestoresTargetStreamBeforeOriginalDevice) {
  if (device_count_ < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }
  std::unique_ptr<core::Stream> first(impl_->CreateStream(device0_));
  std::unique_ptr<core::Stream> second(impl_->CreateStream(device1_));
  std::unique_ptr<core::Stream> third(impl_->CreateStream(device0_));
  {
    core::StreamGuard outer(device0_, first.get());
    {
      core::StreamGuard inner(device1_, second.get());
      EXPECT_EQ(impl_->GetDevice(), device1_);
      EXPECT_EQ(impl_->GetStream(device0_), first.get());
      EXPECT_EQ(impl_->GetStream(device1_), second.get());
      {
        core::StreamGuard nested(device0_, third.get());
        EXPECT_EQ(impl_->GetDevice(), device0_);
        EXPECT_EQ(impl_->GetStream(device0_), third.get());
      }
      EXPECT_EQ(impl_->GetDevice(), device1_);
      EXPECT_EQ(impl_->GetStream(device0_), first.get());
    }
    EXPECT_EQ(impl_->GetDevice(), device0_);
    EXPECT_EQ(impl_->GetStream(device0_), first.get());
    EXPECT_EQ(impl_->GetStream(device1_), original_stream1_);
  }
  EXPECT_EQ(impl_->GetStream(device0_), original_stream0_);
}

TEST_F(StreamGuardTest, RestoresAfterException) {
  if (device_count_ < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }
  std::unique_ptr<core::Stream> stream(impl_->CreateStream(device1_));
  EXPECT_THROW(
      {
        core::StreamGuard guard(device1_, stream.get());
        EXPECT_EQ(impl_->GetDevice(), device1_);
        throw std::runtime_error("leave guarded scope");
      },
      std::runtime_error);
  EXPECT_EQ(impl_->GetDevice(), device0_);
  EXPECT_EQ(impl_->GetStream(device1_), original_stream1_);
}

TEST_F(StreamGuardTest, RestoresEvenIfCurrentDeviceChangesInsideScope) {
  if (device_count_ < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }
  std::unique_ptr<core::Stream> stream(impl_->CreateStream(device1_));
  {
    core::StreamGuard guard(device1_, stream.get());
    impl_->SetDevice(device0_);
  }
  EXPECT_EQ(impl_->GetStream(device1_), original_stream1_);
  EXPECT_EQ(impl_->GetStream(device0_), original_stream0_);
  EXPECT_EQ(impl_->GetDevice(), device0_);
}

TEST_F(StreamGuardTest, ExchangeStreamAloneDoesNotSwitchDevices) {
  if (device_count_ < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }
  std::unique_ptr<core::Stream> stream(impl_->CreateStream(device1_));
  auto *previous = impl_->ExchangeStream(device1_, stream.get());
  EXPECT_EQ(previous, original_stream1_);
  EXPECT_EQ(impl_->GetDevice(), device0_);
  EXPECT_EQ(impl_->GetStream(device1_), stream.get());
  impl_->ExchangeStream(device1_, previous);
}

TEST_F(StreamGuardTest, CurrentStreamSelectionIsThreadLocal) {
  std::unique_ptr<core::Stream> stream(impl_->CreateStream(device0_));
  core::StreamGuard guard(device0_, stream.get());
  std::atomic<bool> independent{false};
  std::thread worker([&] {
    core::DeviceGuard device_guard(device0_);
    independent = impl_->GetStream(device0_) == original_stream0_;
  });
  worker.join();
  EXPECT_TRUE(independent.load());
  EXPECT_EQ(impl_->GetStream(device0_), stream.get());
}

TEST_F(StreamGuardTest, BlasHandleBindingIsThreadLocal) {
  std::unique_ptr<core::Stream> first(impl_->CreateStream(device0_));
  std::unique_ptr<core::Stream> second(impl_->CreateStream(device0_));
  core::StreamGuard guard(device0_, first.get());
  auto *handle = dynamic_cast<core::cuda::CudaBlasHandle *>(
      impl_->GetBlasHandle(device0_));
  ASSERT_NE(handle, nullptr);

  cublasHandle_t worker_handle = nullptr;
  std::thread worker([&] {
    core::StreamGuard worker_guard(device0_, second.get());
    auto *worker_blas = dynamic_cast<core::cuda::CudaBlasHandle *>(
        impl_->GetBlasHandle(device0_));
    ASSERT_NE(worker_blas, nullptr);
    worker_handle = worker_blas->cublas_handle();
    EXPECT_EQ(impl_->GetBlasHandle(device0_), worker_blas);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cublasGetStream(worker_handle, &stream), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(
        stream,
        dynamic_cast<core::cuda::CudaStream *>(second.get())->cuda_stream());
  });
  worker.join();

  EXPECT_NE(handle->cublas_handle(), worker_handle);
  // Do not refresh the main thread's handle: another thread must not change its
  // binding.
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cublasGetStream(handle->cublas_handle(), &stream),
            CUBLAS_STATUS_SUCCESS);
  EXPECT_EQ(stream,
            dynamic_cast<core::cuda::CudaStream *>(first.get())->cuda_stream());
}

TEST_F(StreamGuardTest, BlasHandleIsReusedAfterThreadExit) {
  std::unique_ptr<core::Stream> first(impl_->CreateStream(device0_));
  std::unique_ptr<core::Stream> second(impl_->CreateStream(device0_));
  auto get_handle = [&](core::Stream *selected_stream, cublasHandle_t &result) {
    core::StreamGuard guard(device0_, selected_stream);
    auto *handle = dynamic_cast<core::cuda::CudaBlasHandle *>(
        impl_->GetBlasHandle(device0_));
    ASSERT_NE(handle, nullptr);
    result = handle->cublas_handle();
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cublasGetStream(result, &stream), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(
        stream,
        dynamic_cast<core::cuda::CudaStream *>(selected_stream)->cuda_stream());
  };
  cublasHandle_t first_handle = nullptr;
  std::thread first_worker([&] { get_handle(first.get(), first_handle); });
  first_worker.join();
  cublasHandle_t second_handle = nullptr;
  std::thread second_worker([&] { get_handle(second.get(), second_handle); });
  second_worker.join();
  ASSERT_NE(first_handle, nullptr);
  EXPECT_EQ(first_handle, second_handle);
}

TEST_F(StreamGuardTest, BlasHandleFollowsNestedStreamGuards) {
  std::unique_ptr<core::Stream> first(impl_->CreateStream(device0_));
  std::unique_ptr<core::Stream> second(impl_->CreateStream(device0_));
  auto expect_blas_stream = [&](core::Stream *expected_stream) {
    auto *handle = dynamic_cast<core::cuda::CudaBlasHandle *>(
        impl_->GetBlasHandle(device0_));
    ASSERT_NE(handle, nullptr);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cublasGetStream(handle->cublas_handle(), &stream),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(
        stream,
        dynamic_cast<core::cuda::CudaStream *>(expected_stream)->cuda_stream());
  };
  {
    core::StreamGuard outer(device0_, first.get());
    expect_blas_stream(first.get());
    {
      core::StreamGuard inner(device0_, second.get());
      expect_blas_stream(second.get());
    }
    expect_blas_stream(first.get());
  }
  expect_blas_stream(original_stream0_);
}

TEST_F(StreamGuardTest, AllocationAndGemmFollowGuardedStream) {
  if (device_count_ < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }
  std::unique_ptr<core::Stream> stream(impl_->CreateStream(device1_));
  std::shared_ptr<Tensor> output;
  {
    core::StreamGuard guard(device1_, stream.get());
    EXPECT_EQ(impl_->GetDevice(), device1_);
    auto *handle = dynamic_cast<core::cuda::CudaBlasHandle *>(
        impl_->GetBlasHandle(device1_));
    ASSERT_NE(handle, nullptr);
    cudaStream_t blas_stream = nullptr;
    ASSERT_EQ(cublasGetStream(handle->cublas_handle(), &blas_stream),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(
        blas_stream,
        dynamic_cast<core::cuda::CudaStream *>(stream.get())->cuda_stream());
    auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                          DataType::kFLOAT32, device1_);
    input->Fill(2.0f);
    output = input->Matmul(input);
    // The guard does not synchronize: join explicitly before consuming output
    // on the original stream.
    impl_->SynchronizeStream(stream.get());
  }
  EXPECT_EQ(impl_->GetDevice(), device0_);
  EXPECT_EQ(impl_->GetStream(device1_), original_stream1_);
  auto cpu = output->To(Device());
  const auto *values = static_cast<const float *>(cpu.DataPtr());
  for (size_t i = 0; i < cpu.NumElements(); ++i) {
    EXPECT_FLOAT_EQ(values[i], 8.0f);
  }
}

TEST_F(StreamGuardTest, AsyncAllocatorReusesSameStreamAndRoundsAlignment) {
  core::Stream *stream = impl_->CreateStream(device0_);
  ASSERT_NE(stream, nullptr);

  void *p_zero = reinterpret_cast<void *>(0x1);
  impl_->MallocAsync(&p_zero, 0, stream);
  EXPECT_EQ(p_zero, nullptr);
  impl_->FreeAsync(nullptr, stream);

  void *p1 = nullptr;
  impl_->MallocAsync(&p1, 100, stream);
  ASSERT_NE(p1, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p1) % 256, 0U);
  impl_->FreeAsync(p1, stream);

  // 200 bytes rounds into the same 512-byte bucket as 100 bytes on this stream.
  void *p2 = nullptr;
  impl_->MallocAsync(&p2, 200, stream);
  EXPECT_EQ(p2, p1);

  // A concurrent live allocation in the same bucket gets a distinct block.
  void *p3 = nullptr;
  impl_->MallocAsync(&p3, 200, stream);
  ASSERT_NE(p3, nullptr);
  EXPECT_NE(p3, p2);

  impl_->FreeAsync(p2, stream);
  impl_->FreeAsync(p3, stream);
  impl_->SynchronizeStream(stream);
  impl_->DestroyStream(stream);
}

TEST_F(StreamGuardTest, AsyncAllocatorIsolatesCrossStreamBlocks) {
  core::Stream *stream_a = impl_->CreateStream(device0_);
  core::Stream *stream_b = impl_->CreateStream(device0_);
  ASSERT_NE(stream_a, nullptr);
  ASSERT_NE(stream_b, nullptr);

  constexpr size_t kBytes = 16384;
  void *pa = nullptr;
  impl_->MallocAsync(&pa, kBytes, stream_a);
  ASSERT_NE(pa, nullptr);
  impl_->FreeAsync(pa, stream_a);

  // stream_b must not bypass the pool to grab a block cached on stream_a.
  void *pb = nullptr;
  impl_->MallocAsync(&pb, kBytes, stream_b);
  ASSERT_NE(pb, nullptr);
  EXPECT_NE(pb, pa);

  void *pa2 = nullptr;
  impl_->MallocAsync(&pa2, kBytes, stream_a);
  EXPECT_EQ(pa2, pa);

  impl_->FreeAsync(pb, stream_b);
  impl_->FreeAsync(pa2, stream_a);
  impl_->SynchronizeStream(stream_a);
  impl_->SynchronizeStream(stream_b);
  impl_->DestroyStream(stream_a);
  impl_->DestroyStream(stream_b);
}

TEST_F(StreamGuardTest, AsyncAllocatorTracksPeakActiveMemoryAfterReset) {
  core::Stream *stream = impl_->CreateStream(device0_);
  ASSERT_NE(stream, nullptr);

  impl_->ResetMemPoolHighWatermarks(device0_);
  const auto [base_used, base_reserved] = impl_->GetMemPoolPeakMB(device0_);
  (void)base_reserved;

  constexpr size_t kChunkBytes = 32ULL * 1024ULL * 1024ULL;
  void *ptr = nullptr;
  impl_->MallocAsync(&ptr, kChunkBytes, stream);
  ASSERT_NE(ptr, nullptr);
  impl_->FreeAsync(ptr, stream);

  const auto [peak_used, peak_reserved] = impl_->GetMemPoolPeakMB(device0_);
  EXPECT_GE(peak_used, base_used + 32);
  EXPECT_GE(peak_reserved, peak_used);

  // Resetting after free should not count the cached-but-freed block as used.
  impl_->ResetMemPoolHighWatermarks(device0_);
  const auto [after_reset_used, after_reset_reserved] =
      impl_->GetMemPoolPeakMB(device0_);
  EXPECT_LE(after_reset_used, base_used);
  EXPECT_GE(after_reset_reserved, 32U);

  impl_->SynchronizeStream(stream);
  impl_->DestroyStream(stream);
}

TEST_F(StreamGuardTest, AsyncAllocatorBoundedBestFitReusesNearbySizes) {
  core::Stream *stream = impl_->CreateStream(device0_);
  ASSERT_NE(stream, nullptr);

  constexpr size_t kLargeBytes = 1024ULL * 1024ULL;
  void *p_large = nullptr;
  impl_->MallocAsync(&p_large, kLargeBytes, stream);
  ASSERT_NE(p_large, nullptr);
  impl_->FreeAsync(p_large, stream);

  // 900 KiB fits within 1 MiB (900 KiB * 1.25 = 1125 KiB >= 1024 KiB).
  void *p_near = nullptr;
  impl_->MallocAsync(&p_near, 900ULL * 1024ULL, stream);
  EXPECT_EQ(p_near, p_large);
  impl_->FreeAsync(p_near, stream);

  // 16 KiB exceeds the bounded waste slack (max_fit = 20 KiB < 1 MiB), so it
  // must not pin the 1 MiB block.
  void *p_small = nullptr;
  impl_->MallocAsync(&p_small, 16ULL * 1024ULL, stream);
  ASSERT_NE(p_small, nullptr);
  EXPECT_NE(p_small, p_large);

  // The original 1 MiB block remains reusable with its true tracked capacity.
  void *p_large_again = nullptr;
  impl_->MallocAsync(&p_large_again, kLargeBytes, stream);
  EXPECT_EQ(p_large_again, p_large);

  impl_->FreeAsync(p_small, stream);
  impl_->FreeAsync(p_large_again, stream);
  impl_->SynchronizeStream(stream);
  impl_->DestroyStream(stream);
}

TEST_F(StreamGuardTest, AsyncAllocatorPeakDoesNotSpikeAfterStreamFlush) {
  core::Stream *stream = impl_->CreateStream(device0_);
  ASSERT_NE(stream, nullptr);

  impl_->ResetMemPoolHighWatermarks(device0_);
  const auto [base_used, base_reserved] = impl_->GetMemPoolPeakMB(device0_);
  (void)base_reserved;

  constexpr size_t kChunkBytes = 32ULL * 1024ULL * 1024ULL;
  void *ptr = nullptr;
  impl_->MallocAsync(&ptr, kChunkBytes, stream);
  ASSERT_NE(ptr, nullptr);
  impl_->FreeAsync(ptr, stream);
  impl_->SynchronizeStream(stream);

  // Reset while the 32 MB block is cached on `stream`, then destroy `stream`.
  impl_->ResetMemPoolHighWatermarks(device0_);
  impl_->DestroyStream(stream);
  impl_->SynchronizeDevice(device0_);

  const auto [after_flush_used, after_flush_reserved] =
      impl_->GetMemPoolPeakMB(device0_);
  (void)after_flush_reserved;
  EXPECT_LE(after_flush_used, base_used + 1U);
}

TEST_F(StreamGuardTest, AsyncAllocatorConcurrentAllocAndStreamDestroy) {
  constexpr int kThreads = 4;
  constexpr int kIters = 16;
  std::atomic<bool> failed{false};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t] {
      for (int i = 0; i < kIters; ++i) {
        core::Stream *stream = impl_->CreateStream(device0_);
        if (stream == nullptr) {
          failed = true;
          return;
        }
        const size_t bytes = 4096ULL * static_cast<size_t>((t + i) % 17 + 1);
        void *p = nullptr;
        impl_->MallocAsync(&p, bytes, stream);
        if (p == nullptr) {
          failed = true;
          impl_->DestroyStream(stream);
          return;
        }
        impl_->FreeAsync(p, stream);
        impl_->SynchronizeStream(stream);
        impl_->DestroyStream(stream);
      }
    });
  }
  for (auto &w : workers) {
    w.join();
  }
  EXPECT_FALSE(failed.load());
}

TEST(DeviceGuardTest, SkipsRedundantSetDeviceCalls) {
  struct CountingGuardImpl final : public core::DeviceGuardImpl {
    Device GetDevice() const override { return current; }
    void SetDevice(Device device) const override {
      ++set_device_calls;
      current = device;
    }
    Device::DeviceType Type() const override {
      return Device::DeviceType::kPrivateUse1;
    }
    void Malloc(void **, size_t) override {}
    void Free(void *) override {}
    void Memcpy(void *, const void *, size_t, core::MemcpyKind) override {}

    mutable Device current{Device::DeviceType::kPrivateUse1, 0};
    mutable int set_device_calls = 0;
  };

  auto &reg = core::DeviceGuardImplRegistry::Instance();
  if (reg.Has(Device::DeviceType::kPrivateUse1)) {
    GTEST_SKIP() << "PrivateUse1 DeviceGuardImpl already registered";
  }
  auto impl = std::make_unique<CountingGuardImpl>();
  auto *raw = impl.get();
  reg.Register(Device::DeviceType::kPrivateUse1, std::move(impl));

  const Device d0{Device::DeviceType::kPrivateUse1, 0};
  const Device d1{Device::DeviceType::kPrivateUse1, 1};
  {
    core::DeviceGuard g(d0);
    EXPECT_EQ(g.original_device(), d0);
    EXPECT_EQ(g.current_device(), d0);
    EXPECT_EQ(raw->set_device_calls, 0);
    g.SetDevice(d0);
    EXPECT_EQ(raw->set_device_calls, 0);
  }
  EXPECT_EQ(raw->set_device_calls, 0);
  EXPECT_EQ(raw->current, d0);

  {
    core::DeviceGuard g(d1);
    EXPECT_EQ(g.original_device(), d0);
    EXPECT_EQ(g.current_device(), d1);
    EXPECT_EQ(raw->set_device_calls, 1);
    EXPECT_EQ(raw->current, d1);
    g.SetDevice(d1);
    EXPECT_EQ(raw->set_device_calls, 1);
  }
  EXPECT_EQ(raw->set_device_calls, 2);
  EXPECT_EQ(raw->current, d0);

  {
    core::DeviceGuard g(d0);
    EXPECT_EQ(raw->set_device_calls, 2);
    g.SetDevice(d1);
    EXPECT_EQ(raw->set_device_calls, 3);
    g.SetDevice(d0);
    EXPECT_EQ(raw->set_device_calls, 4);
  }
  EXPECT_EQ(raw->set_device_calls, 4);
  EXPECT_EQ(raw->current, d0);
}

}  // namespace
}  // namespace infini_train::test
