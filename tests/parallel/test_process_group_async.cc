#include <stddef.h>

#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "gtest/gtest.h"

#include "infini_train/include/core/ccl/ccl_common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/tensor.h"

namespace {

using namespace infini_train;
using namespace infini_train::nn::parallel;

std::vector<float> ReadTensorF32(const Tensor &tensor) {
  auto dev = tensor.GetDevice();
  core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  Tensor cpu(tensor.Dims(), DataType::kFLOAT32, Device());
  cpu.CopyFrom(tensor);
  core::GetDeviceGuardImpl(dev.type())->SynchronizeDevice(dev);
  const float *ptr = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(ptr, ptr + cpu.NumElements());
}

void StressAllocator(Device dev) {
  for (int i = 0; i < 4; ++i) {
    auto scratch = std::make_shared<Tensor>(std::vector<int64_t>{64, 32},
                                            DataType::kFLOAT32, dev);
    scratch->Fill(-999.0f);
  }
}

TEST(ProcessGroupAsyncNonContiguousTest, AsyncAllGatherAndReduceScatter) {
  int gpu_count = 0;
  if (cudaGetDeviceCount(&gpu_count) != cudaSuccess || gpu_count < 2) {
    GTEST_SKIP() << "Requires at least 2 CUDA GPUs";
  }

  auto *factory = ProcessGroupFactory::Instance(Device::DeviceType::kCUDA);
  const auto *pg = factory->GetOrCreate("test_pg_async_noncontig", {0, 1});
  ASSERT_NE(pg, nullptr);

  constexpr int64_t kRows = 64;
  constexpr int64_t kCols = 32;
  constexpr size_t kNumel = static_cast<size_t>(kRows * kCols);

  std::vector<float> host0(kNumel), host1(kNumel);
  for (size_t i = 0; i < kNumel; ++i) {
    host0[i] = static_cast<float>(i % 97) + 1.0f;
    host1[i] = static_cast<float>((i % 89) + 100);
  }

  // Expected transposed layouts: shape (kCols, kRows), strides (1, kCols).
  std::vector<float> exp0(kNumel), exp1(kNumel);
  for (int64_t r = 0; r < kCols; ++r) {
    for (int64_t c = 0; c < kRows; ++c) {
      exp0[static_cast<size_t>(r * kRows + c)] =
          host0[static_cast<size_t>(c * kCols + r)];
      exp1[static_cast<size_t>(r * kRows + c)] =
          host1[static_cast<size_t>(c * kCols + r)];
    }
  }

  Device dev0(Device::DeviceType::kCUDA, 0);
  Device dev1(Device::DeviceType::kCUDA, 1);

  auto base0 =
      std::make_shared<Tensor>(host0.data(), std::vector<int64_t>{kRows, kCols},
                               DataType::kFLOAT32, dev0);
  auto base1 =
      std::make_shared<Tensor>(host1.data(), std::vector<int64_t>{kRows, kCols},
                               DataType::kFLOAT32, dev1);
  auto noncontig0 = base0->AsStrided({kCols, kRows}, {1, kCols}, 0);
  auto noncontig1 = base1->AsStrided({kCols, kRows}, {1, kCols}, 0);
  ASSERT_FALSE(noncontig0->IsContiguous());
  ASSERT_FALSE(noncontig1->IsContiguous());

  // 1. Async AllGather with non-contiguous inputs + allocator churn before wait
  auto ag_out0 = std::make_shared<Tensor>(
      std::vector<int64_t>{2 * kCols, kRows}, DataType::kFLOAT32, dev0);
  auto ag_out1 = std::make_shared<Tensor>(
      std::vector<int64_t>{2 * kCols, kRows}, DataType::kFLOAT32, dev1);

  std::shared_ptr<Work> w0, w1;
  std::thread t0([&] {
    w0 = pg->AllGather(ag_out0, noncontig0, /*async_op=*/true);
    StressAllocator(dev0);
  });
  std::thread t1([&] {
    w1 = pg->AllGather(ag_out1, noncontig1, /*async_op=*/true);
    StressAllocator(dev1);
  });
  t0.join();
  t1.join();
  ASSERT_NE(w0, nullptr);
  ASSERT_NE(w1, nullptr);
  EXPECT_TRUE(w0->WaitBlocking());
  EXPECT_TRUE(w1->WaitBlocking());

  const auto got_ag0 = ReadTensorF32(*ag_out0);
  const auto got_ag1 = ReadTensorF32(*ag_out1);
  ASSERT_EQ(got_ag0.size(), 2 * kNumel);
  for (size_t i = 0; i < kNumel; ++i) {
    EXPECT_FLOAT_EQ(got_ag0[i], exp0[i]);
    EXPECT_FLOAT_EQ(got_ag0[kNumel + i], exp1[i]);
    EXPECT_FLOAT_EQ(got_ag1[i], exp0[i]);
    EXPECT_FLOAT_EQ(got_ag1[kNumel + i], exp1[i]);
  }

  // 2. Async ReduceScatter with non-contiguous inputs
  auto rs_out0 = std::make_shared<Tensor>(
      std::vector<int64_t>{kCols / 2, kRows}, DataType::kFLOAT32, dev0);
  auto rs_out1 = std::make_shared<Tensor>(
      std::vector<int64_t>{kCols / 2, kRows}, DataType::kFLOAT32, dev1);

  std::thread t2([&] {
    w0 = pg->ReduceScatter(rs_out0, noncontig0, comm::ReduceOpType::kSum,
                           /*async_op=*/true);
    StressAllocator(dev0);
  });
  std::thread t3([&] {
    w1 = pg->ReduceScatter(rs_out1, noncontig1, comm::ReduceOpType::kSum,
                           /*async_op=*/true);
    StressAllocator(dev1);
  });
  t2.join();
  t3.join();
  EXPECT_TRUE(w0->WaitBlocking());
  EXPECT_TRUE(w1->WaitBlocking());

  const auto got_rs0 = ReadTensorF32(*rs_out0);
  const auto got_rs1 = ReadTensorF32(*rs_out1);
  const size_t half = kNumel / 2;
  ASSERT_EQ(got_rs0.size(), half);
  ASSERT_EQ(got_rs1.size(), half);
  for (size_t i = 0; i < half; ++i) {
    EXPECT_FLOAT_EQ(got_rs0[i], exp0[i] + exp1[i]);
    EXPECT_FLOAT_EQ(got_rs1[i], exp0[half + i] + exp1[half + i]);
  }

  // 3. Async BatchSendRecv with non-contiguous send tensor
  auto recv0 = std::make_shared<Tensor>(std::vector<int64_t>{kCols, kRows},
                                        DataType::kFLOAT32, dev0);
  auto recv1 = std::make_shared<Tensor>(std::vector<int64_t>{kCols, kRows},
                                        DataType::kFLOAT32, dev1);
  std::thread t4([&] {
    w0 = pg->BatchSendRecv(
        {{P2POpType::kSend, noncontig0, 1}, {P2POpType::kRecv, recv0, 1}},
        /*async_op=*/true);
    StressAllocator(dev0);
  });
  std::thread t5([&] {
    w1 = pg->BatchSendRecv(
        {{P2POpType::kSend, noncontig1, 0}, {P2POpType::kRecv, recv1, 0}},
        /*async_op=*/true);
    StressAllocator(dev1);
  });
  t4.join();
  t5.join();
  EXPECT_TRUE(w0->WaitBlocking());
  EXPECT_TRUE(w1->WaitBlocking());

  EXPECT_EQ(ReadTensorF32(*recv0), exp1);
  EXPECT_EQ(ReadTensorF32(*recv1), exp0);
}

}  // namespace
