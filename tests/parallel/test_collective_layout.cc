#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#if defined(USE_CUDA) && defined(USE_NCCL)
#include <cuda_runtime_api.h>
#endif

#include "gtest/gtest.h"

#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/ddp/reducer.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/nn/parallel/cp/cp_common.h"
#include "tests/common/test_utils.h"

namespace infini_train::core {
class CclComm;
class Stream;
}  // namespace infini_train::core

namespace infini_train::test {
namespace {
namespace parallel = nn::parallel;
using Ptr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
using Op = parallel::comm::ReduceOpType;
using Kind = parallel::P2POpType;
using core::CclComm;
using core::Stream;

Ptr Range(const Shape &shape, Device device = Device()) {
  std::vector<float> data(layout::Numel(shape));
  std::iota(data.begin(), data.end(), 1.0f);
  return std::make_shared<Tensor>(data.data(), shape, DataType::kFLOAT32,
                                  device);
}

// One local CPU endpoint with deterministic peer data. Exercise the real
// ProcessGroup pointer/count API, not the Tensor implementation in the stub.
class Loopback final : public core::CclImpl {
 public:
  Device::DeviceType Type() const override { return Device::DeviceType::kCPU; }
  void GroupStart() const override {}
  void GroupEnd() const override {}

  void AllGather(const void *input, void *output, size_t n, DataType dtype,
                 const CclComm *, Stream *) const override {
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    auto *out = static_cast<float *>(output);
    const auto *in = static_cast<const float *>(input);
    for (size_t i = 0; i < n; ++i) {
      out[i] = in[i];
      out[n + i] = in[i] + 100;
    }
  }

  void ReduceScatter(const void *input, void *output, size_t n, DataType dtype,
                     Op op, const CclComm *, Stream *) const override {
    ASSERT_EQ(op, Op::kSum);
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    auto *out = static_cast<float *>(output);
    const auto *in = static_cast<const float *>(input);
    // Report the second shard, as if both ranks supplied identical inputs.
    for (size_t i = 0; i < n; ++i) {
      out[i] = 2 * in[n + i];
    }
  }

  void AllReduce(const void *input, void *output, size_t n, DataType dtype,
                 Op op, const CclComm *, Stream *) const override {
    ASSERT_EQ(op, Op::kSum);
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    const auto *in = static_cast<const float *>(input);
    auto *out = static_cast<float *>(output);
    for (size_t i = 0; i < n; ++i) {
      out[i] = 2 * in[i];
    }
  }

  void Reduce(const void *input, void *output, size_t n, DataType dtype, Op op,
              int root, const CclComm *comm, Stream *stream) const override {
    if (root == 0) {
      AllReduce(input, output, n, dtype, op, comm, stream);
    }
  }

  void AlltoAll(const void *input, void *output, size_t n, DataType dtype,
                const CclComm *, Stream *) const override {
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    const auto *in = static_cast<const float *>(input);
    auto *out = static_cast<float *>(output);
    std::copy_n(in + n, n, out);
    std::copy_n(in, n, out + n);
  }

  void Broadcast(const void *input, void *output, size_t n, DataType dtype,
                 int root, const CclComm *, Stream *) const override {
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    if (root == 0) {
      ASSERT_EQ(input, output);
    } else {
      ASSERT_EQ(input, nullptr);
      std::iota(static_cast<float *>(output), static_cast<float *>(output) + n,
                10.0f);
    }
  }

  void Send(const void *input, size_t n, DataType dtype, int, const CclComm *,
            Stream *) const override {
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    const auto *in = static_cast<const float *>(input);
    queue_.emplace_back(in, in + n);
  }

  void Recv(void *output, size_t n, DataType dtype, int, const CclComm *,
            Stream *) const override {
    ASSERT_EQ(dtype, DataType::kFLOAT32);
    ASSERT_FALSE(queue_.empty());
    ASSERT_EQ(queue_.front().size(), n);
    std::copy_n(queue_.front().data(), n, static_cast<float *>(output));
    queue_.pop_front();
  }

 private:
  mutable std::deque<std::vector<float>> queue_;
};

INFINI_TRAIN_REGISTER_CCL_IMPL(Device::DeviceType::kCPU, Loopback)

// Use a single physical CPU device. Peer values are synthesized by Loopback.
class TwoShards final : public parallel::ProcessGroup {
 public:
  TwoShards() : ProcessGroup(2, "layout") {
    backend_ = Device::DeviceType::kCPU;
    runtime_impl_ = core::GetDeviceGuardImpl(backend_);
    ccl_impl_ = core::GetCclImpl(backend_);
    global_group_rank_map_[0] = 0;
    device_comm_map_[0] = nullptr;
    device_stream_map_[0] = nullptr;
  }
};

TEST(CollectiveLayout, GatherTransposedCPInputAndReduceSecondShard) {
  TwoShards group;
  auto x = Range({2, 1, 3, 2});
  auto sequence_major = x->Transpose(0, 2);
  auto full = parallel::detail::GatherAlongFirstDim(sequence_major, &group);
  EXPECT_EQ(full->Dims(), (Shape{6, 1, 2, 2}));
  ExpectTensorFloatEqual(
      full, {1,   2,   7,   8,   3,   4,   9,   10,  5,   6,   11,  12,
             101, 102, 107, 108, 103, 104, 109, 110, 105, 106, 111, 112});
  auto parent = Range({2, 3});
  auto dst = parent->Narrow(1, 1, 2);
  group.ReduceScatter(dst, Range({2, 4})->Transpose(0, 1), Op::kSum, false);
  ExpectTensorFloatEqual(parent, {1, 6, 14, 4, 8, 16});
}

TEST(CollectiveLayout, StridedOutputsKeepUntouchedElementsAndUpdateVersions) {
  TwoShards group;
  auto base = Range({2, 5});
  auto gap = base->Slice(1, 1, 5, 2);
  auto version = base->StorageVersion();
  auto work = group.AllReduce(gap, Op::kSum, true);
  ASSERT_NE(work, nullptr);
  ASSERT_TRUE(work->WaitNonBlocking());
  ExpectTensorFloatEqual(base, {1, 4, 3, 8, 5, 6, 14, 8, 18, 10});
  EXPECT_GT(base->StorageVersion(), version);
  group.Broadcast({gap}, 1);
  ExpectTensorFloatEqual(base, {1, 10, 3, 11, 5, 6, 12, 8, 13, 10});
  group.Reduce(gap, Range({2, 2})->Transpose(0, 1), 1);
  ExpectTensorFloatEqual(gap, {10, 11, 12, 13});
  group.Reduce(gap, Range({2, 2})->Transpose(0, 1), 0);
  ExpectTensorFloatEqual(base, {1, 2, 3, 6, 5, 6, 4, 8, 8, 10});
  group.AlltoAll(gap, Range({2, 2})->Transpose(0, 1));
  ExpectTensorFloatEqual(base, {1, 2, 3, 4, 5, 6, 1, 8, 3, 10});
}

TEST(CollectiveLayout, SplitAndGatherUseLogicalInnerAxis) {
  TwoShards group;
  const std::vector<Device> devices{Device(), Device()};
  auto input = Range({2, 8})->Narrow(1, 1, 6);
  auto split = group.Scatter_(input, devices, 1);
  ASSERT_EQ(split.size(), 2u);
  ExpectTensorFloatEqual(split[0], {2, 3, 4, 10, 11, 12});
  ExpectTensorFloatEqual(split[1], {5, 6, 7, 13, 14, 15});
  auto joined = group.Gather({input->Narrow(1, 0, 2), input->Narrow(1, 2, 4)},
                             Device(), 1);
  ExpectTensorFloatEqual(joined, {2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15});
}

TEST(CollectiveLayout, RankMajorScatterAndPointToPointRespectHoles) {
  TwoShards group;
  auto x = Range({2, 6});
  auto left = x->Narrow(1, 0, 3);
  auto right = x->Narrow(1, 3, 3);
  auto base = Range({2, 8});
  auto a = base->Narrow(1, 1, 3);
  auto b = base->Narrow(1, 5, 3);
  group.Scatter({a}, {left, right}, 0);
  group.Recv({b}, 1);
  ExpectTensorFloatEqual(base,
                         {1, 1, 2, 3, 5, 4, 5, 6, 9, 7, 8, 9, 13, 10, 11, 12});
  group.Send({right}, 1);
  group.Recv({a}, 1);
  auto work =
      group.BatchSendRecv({{Kind::kSend, left, 1}, {Kind::kRecv, b, 1}}, true);
  ASSERT_NE(work, nullptr);
  ASSERT_TRUE(work->WaitNonBlocking());
  ExpectTensorFloatEqual(base,
                         {1, 4, 5, 6, 5, 1, 2, 3, 9, 10, 11, 12, 13, 7, 8, 9});
}

TEST(CollectiveLayout, DenseOffsetAvoidsStagingAndRejectsOverlappingOutput) {
  TwoShards group;
  auto input = Range({4, 2})->Narrow(0, 1, 2);
  auto output = Range({5, 2})->Narrow(0, 1, 4);
  std::vector<layout::Event> log;
  layout::Scope scope(
      {.feedback = [&](const layout::Event &e) { log.push_back(e); }});
  group.AllGather(output, input);
  ExpectTensorFloatEqual(output, {3, 4, 5, 6, 103, 104, 105, 106});
  EXPECT_TRUE(log.empty());
  auto expanded = Range({4, 2})->Narrow(0, 0, 1)->Expand({4, 2});
  EXPECT_THROW(group.AllGather(expanded, input), std::invalid_argument);
}

TEST(CollectiveLayout, BroadcastSourceAndStrictPolicy) {
  TwoShards group;
  auto x = Range({2, 3})->Narrow(0, 0, 1)->Expand({2, 3});
  auto y = Range({4, 3});
  group.AllGather(y, x);
  ExpectTensorFloatEqual(y, {1, 2, 3, 1, 2, 3, 101, 102, 103, 101, 102, 103});
  layout::Scope scope({.reject_fallback = true});
  EXPECT_THROW(group.AllGather(y, x), std::runtime_error);
  EXPECT_THROW(group.AllGather(y->Transpose(0, 1), Range({2, 3})),
               std::runtime_error);
}

TEST(CollectiveLayout, StrictFailureDoesNotInvalidateEarlierDenseOutputs) {
  TwoShards group;
  auto dense = Range({2, 3});
  const auto version = dense->StorageVersion();
  auto gap = Range({2, 5})->Narrow(1, 1, 3);
  {
    layout::Scope scope({.reject_fallback = true});
    EXPECT_THROW(group.Broadcast({dense, gap}, 1), std::runtime_error);
  }
  EXPECT_EQ(dense->StorageVersion(), version);
  ExpectTensorFloatEqual(dense, {1, 2, 3, 4, 5, 6});
  group.Broadcast({dense, gap}, 1);
  EXPECT_GT(dense->StorageVersion(), version);
  ExpectTensorFloatEqual(dense, {10, 11, 12, 13, 14, 15});
  ExpectTensorFloatEqual(gap, {10, 11, 12, 13, 14, 15});
}

TEST(CollectiveLayout, EmptyInnerAxisSplitsAndGathersWithoutTransfer) {
  TwoShards group;
  auto empty = Range({2, 0, 3});
  auto shards = group.Scatter_(empty, {Device(), Device()}, -2);
  ASSERT_EQ(shards.size(), 2u);
  EXPECT_EQ(shards[0]->Dims(), (Shape{2, 0, 3}));
  EXPECT_EQ(shards[1]->Dims(), (Shape{2, 0, 3}));
  auto joined = group.Gather(shards, Device(), -2);
  EXPECT_EQ(joined->Dims(), empty->Dims());
  EXPECT_EQ(joined->NumElements(), 0u);
  auto values = Range({2, 1, 3});
  ExpectTensorFloatEqual(group.Gather({empty, values}, Device(), 1),
                         {1, 2, 3, 4, 5, 6});
}

TEST(CollectiveLayout, ScatterRootDoesNotOverwritePendingSource) {
  TwoShards group;
  auto local = Range({2, 3});
  auto peer = Range({2, 3});
  peer->Fill(9.0f);
  auto received = Range({2, 3});
  group.Scatter({peer}, {local, peer}, 0);
  group.Recv({received}, 1);
  ExpectTensorFloatEqual(peer, {1, 2, 3, 4, 5, 6});
  ExpectTensorFloatEqual(received, {9, 9, 9, 9, 9, 9});
}

TEST(CollectiveLayout, InPlaceAllToAllPreservesOtherHalf) {
  TwoShards group;
  auto data = Range({2, 3});
  group.AlltoAll(data, data);
  ExpectTensorFloatEqual(data, {4, 5, 6, 1, 2, 3});
}

TEST(CollectiveLayout, DdpPreservesGradLayoutWhenCopyingToAndFromBuckets) {
  TwoShards group;
  auto param = Range({2, 3});
  param->set_requires_grad(true);
  parallel::DistributedDataParallelConfig config;
  config.gradient_as_bucket_view = false;
  config.average_in_collective = false;
  auto reducer = std::make_shared<parallel::Reducer>(
      std::vector<Ptr>{param}, std::vector<std::vector<size_t>>{{0}}, config,
      &group, 1.0f);
  reducer->AttachHooksToParameters();
  reducer->PrepareForBackward();
  reducer->SetIsLastMicrobatch(true);
  auto base = Range({2, 5});
  auto grad = base->Narrow(1, 1, 3);
  param->set_grad(grad);
  param->Mul(2.0f)->Backward(Range({2, 3}));
  EXPECT_EQ(param->grad().get(), grad.get());
  ExpectTensorFloatEqual(base, {1, 8, 14, 20, 5, 6, 30, 36, 42, 10});
}

#if defined(USE_CUDA) && defined(USE_NCCL)
TEST(CollectiveGPU, SingleRankStagesInputsAndOutputsBeforeCompletion) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    GTEST_SKIP() << "Requires a CUDA device";
  }
  const Device device(Device::DeviceType::kCUDA, 0);
  parallel::ProcessGroup group(device.type(), "layout_gpu", {0});
  auto src = Range({2, 5}, device)->Narrow(1, 1, 3)->Transpose(0, 1);
  auto dst = Range({3, 4}, device);
  auto gap = dst->Narrow(1, 1, 2);
  auto work = group.AllGather(gap, src, true);
  ASSERT_NE(work, nullptr);
  ASSERT_TRUE(work->WaitBlocking());
  ExpectTensorFloatEqual(dst, {1, 2, 7, 4, 5, 3, 8, 8, 9, 4, 9, 12});
  gap->Fill(-1);
  group.ReduceScatter(gap, src);
  ExpectTensorFloatEqual(dst, {1, 2, 7, 4, 5, 3, 8, 8, 9, 4, 9, 12});
  gap->Fill(-1);
  group.AlltoAll(gap, src);
  ExpectTensorFloatEqual(dst, {1, 2, 7, 4, 5, 3, 8, 8, 9, 4, 9, 12});
  group.AllReduce(gap);
  ExpectTensorFloatEqual(dst, {1, 2, 7, 4, 5, 3, 8, 8, 9, 4, 9, 12});
  gap->Fill(-1);
  group.Scatter({gap}, {src}, 0);
  ExpectTensorFloatEqual(dst, {1, 2, 7, 4, 5, 3, 8, 8, 9, 4, 9, 12});
  gap->Fill(-1);
  auto pair =
      group.BatchSendRecv({{Kind::kSend, src, 0}, {Kind::kRecv, gap, 0}}, true);
  ASSERT_NE(pair, nullptr);
  ASSERT_TRUE(pair->WaitNonBlocking());
  ExpectTensorFloatEqual(dst, {1, 2, 7, 4, 5, 3, 8, 8, 9, 4, 9, 12});
}

TEST(CollectiveGPU, MultiplePendingTransfersSurviveTemporaryReuse) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    GTEST_SKIP() << "Requires a CUDA device";
  }
  const Device device(Device::DeviceType::kCUDA, 0);
  parallel::ProcessGroup group(device.type(), "layout_async", {0});
  auto src = Range({32, 9, 37}, device);
  auto dst = Range({32, 37, 11}, device);
  std::vector<std::shared_ptr<parallel::Work>> pending;
  std::vector<Ptr> from, to;
  for (int i = 0; i < 32; ++i) {
    from.push_back(src->Narrow(0, i, 1)->Transpose(1, 2));
    to.push_back(dst->Narrow(0, i, 1)->Narrow(2, 1, 9));
    pending.push_back(group.AllGather(to.back(), from.back(), true));
    Range({37, 9}, device)->Fill(-100);
  }
  for (const auto &work : pending) {
    ASSERT_TRUE(work->WaitNonBlocking());
  }
  std::vector<float> expected(dst->NumElements());
  std::iota(expected.begin(), expected.end(), 1.0f);
  for (int i = 0; i < 32; ++i) {
    for (int j = 0; j < 37; ++j) {
      for (int k = 0; k < 9; ++k) {
        expected[(i * 37 + j) * 11 + k + 1] =
            static_cast<float>((i * 9 + k) * 37 + j + 1);
      }
    }
  }
  ExpectTensorFloatEqual(dst, expected);
}
#endif

}  // namespace
}  // namespace infini_train::test
