#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/comm.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/parallel/process_group.h"
#ifdef USE_NCCL
#include "infini_train/include/nn/parallel/work.h"
#endif
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/launch_trace.h"
#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
using Shape = std::vector<int64_t>;
using TensorPtr = std::shared_ptr<Tensor>;

class TensorStrideTest : public InfiniTrainTest {};

class TwoRankGroup : public nn::parallel::ProcessGroup {
 public:
  TwoRankGroup() : ProcessGroup(2, "size-check") {}
};

TEST(CollectiveLayout, RejectOverflowBeforeDeviceAccess) {
  const TwoRankGroup group;
  auto part =
      std::make_shared<Tensor>(Shape{int64_t{1} << 62, 0}, DataType::kFLOAT32);
  EXPECT_DEATH(autograd::comm::AllGather(&group).Forward({part}),
               "AllGather row overflow");
  EXPECT_DEATH(group.Gather({part, part}, Device(), 0), "Gather row overflow");
}

TEST(CollectiveLayout, ValidateBackwardBeforeCommunication) {
  const TwoRankGroup group;
  const std::vector<Device> devices(2);
  auto first = std::make_shared<Tensor>(Shape{1, 4}, DataType::kFLOAT32);
  auto second = std::make_shared<Tensor>(Shape{2, 4}, DataType::kFLOAT32);
  autograd::comm::Scatter scatter(devices, 1, &group);
  autograd::comm::Gather gather(Device(), 0, &group);
  second->set_requires_grad(true);
  EXPECT_DEATH(scatter.Forward({second}), "Scatter backward requires dim=0");
  EXPECT_DEATH(gather.Forward({first, second}), "equal splits");
  autograd::NoGradGuard guard;
  EXPECT_DEATH(gather.Forward({first, second}), "not implemented for CPU");
  second->set_requires_grad(false);
  EXPECT_DEATH(gather.Forward({first, second}), "not implemented for CPU");
}

TEST(CollectiveLayout, InversesKeepExplicitGroup) {
  const TwoRankGroup group;
  auto part = std::make_shared<Tensor>(Shape{1, 2}, DataType::kFLOAT32);
  autograd::comm::Scatter scatter({Device(), Device()}, 0, &group);
  autograd::comm::Gather gather(Device(), 0, &group);
  scatter.SetupContext({part}, {});
  gather.SetupContext({part, part}, {});
  EXPECT_DEATH(scatter.Backward({part, part}), "not implemented for CPU");
  EXPECT_DEATH(gather.Backward({part}), "devices.size");
}

TEST(CollectiveLayout, RejectInvalidSplitAndGather) {
  const TwoRankGroup group;
  const std::vector<Device> devices(2);
  auto make = [](Shape dims, DataType dtype = DataType::kFLOAT32) {
    return std::make_shared<Tensor>(dims, dtype);
  };
  auto part = make({1, 2});
  EXPECT_DEATH(group.Scatter_(part, {}, 0), "devices.empty");
  EXPECT_DEATH(group.Scatter_(part, devices, -1), "dim");
  EXPECT_DEATH(group.Scatter_(part, devices, 2), "dim");
  EXPECT_DEATH(group.Scatter_(make({0, 2}), devices, 0), "Dims");
  EXPECT_DEATH(group.Scatter_(make({5, 2}), devices, 0), "devices.size");
  EXPECT_DEATH(group.Gather({}, Device(), 0), "tensors.empty");
  EXPECT_DEATH(group.Gather({make({})}, Device(), 0), "Unsqueeze scalars");
  EXPECT_DEATH(group.Gather({part, part}, Device(), 1), "dim=0");
  EXPECT_DEATH(group.Gather({part, make({2})}, Device(), 0), "first_dims");
  EXPECT_DEATH(group.Gather({part, make({1, 3})}, Device(), 0), "first_dims");
  EXPECT_DEATH(
      group.Gather({part, make({1, 2}, DataType::kBFLOAT16)}, Device(), 0),
      "Dtype");
}

TEST(CollectiveLayout, RejectInvalidCollectiveBuffers) {
  const TwoRankGroup group;
  auto part = std::make_shared<Tensor>(Shape{4}, DataType::kFLOAT32);
  Tensor storage({10}, DataType::kFLOAT32);
  for (int64_t count : {6, 7, 9}) {
    auto whole = storage.AsStrided({count}, {1}, 1);
    EXPECT_DEATH(group.AllGather(whole, part), "NumElements");
    EXPECT_DEATH(group.ReduceScatter(part, whole), "NumElements");
  }
  auto other = std::make_shared<Tensor>(Shape{8}, DataType::kBFLOAT16);
  EXPECT_DEATH(group.AllGather(other, part), "Dtype");
  EXPECT_DEATH(group.ReduceScatter(part, other), "Dtype");
  EXPECT_DEATH(group.AllGather(storage.AsStrided({4, 2}, {1, 4}, 1), part),
               "IsContiguous");
  EXPECT_DEATH(group.ReduceScatter(storage.AsStrided({2, 2}, {3, 1}, 1),
                                   storage.AsStrided({8}, {1}, 1)),
               "IsContiguous");
}

TEST_P(TensorStrideTest, RejectMisalignedStorage) {
  Tensor storage({4}, DataType::kFLOAT32, GetDevice());
  Tensor destination({1}, DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH(Tensor(storage, 1, {1}), "offset_");
  EXPECT_DEATH(destination.SetData(storage, 1), "offset");
}

TEST_P(TensorStrideTest, EmptyFlattenOverflow) {
  auto input = std::make_shared<Tensor>(Shape{int64_t{1} << 62, 4, 0},
                                        DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH(input->Flatten(0, 1), "overflow");
  EXPECT_EQ(input->Flatten()->Dims(), Shape{0});
}

TEST_P(TensorStrideTest, StridedWriteSafety) {
  if (!HasStridedCopyInto(GetDevice()))
    GTEST_SKIP() << "Backend registers no StridedCopyInto";
  const float values[] = {1, 2, 3, 4, 5};
  Tensor storage(values, {5}, DataType::kFLOAT32, GetDevice());
  auto source = storage.AsStrided({4}, {1}, 0);
  auto target = storage.AsStrided({4}, {1}, 1);
  auto copy = [&](const TensorPtr &src, const TensorPtr &dst) {
    Dispatcher::Instance()
        .GetKernel({GetDevice().type(), "StridedCopyInto"})
        .Call<void>(src, dst);
  };
  Tensor other({4}, DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH_ON_CPU(copy(source, other.AsStrided({4}, {0}, 0)), "overlap");
  EXPECT_DEATH_ON_CPU(copy(storage.AsStrided({2, 2}, {2, 1}, 0),
                           other.AsStrided({2, 2}, {1, 1}, 0)),
                      "overlap");
  copy(source, target);
  ExpectTensorFloatEqual(target, {1, 2, 3, 4});
}

TEST_P(TensorStrideTest, InterleavedCopyDestination) {
  if (!HasStridedCopyInto(GetDevice()))
    GTEST_SKIP() << "Backend registers no StridedCopyInto";
  const float values[] = {1, 2, 3, 4, 5, 6};
  Tensor source(values, {3, 2}, DataType::kFLOAT32, GetDevice());
  Tensor storage({8}, DataType::kFLOAT32, GetDevice());
  storage.Detach()->Fill(-1);
  auto copy = [&](const Shape &dims, const Shape &strides) {
    Dispatcher::Instance()
        .GetKernel({GetDevice().type(), "StridedCopyInto"})
        .Call<void>(source.AsStrided(dims, Shape(dims.size(), 0), 0),
                    storage.AsStrided(dims, strides, 0));
  };
  EXPECT_DEATH_ON_CPU(copy({3, 2}, {2, 2}), "overlap");
  Dispatcher::Instance()
      .GetKernel({GetDevice().type(), "StridedCopyInto"})
      .Call<void>(source.Detach(), storage.AsStrided({3, 2}, {2, 3}, 0));
  ExpectTensorFloatEqual(storage.Detach(), {1, -1, 3, 2, 5, 4, -1, 6});
  EXPECT_DEATH_ON_CPU(copy({2, 2, 2}, {1, 2, 3}), "overlap");
  Tensor larger({11}, DataType::kFLOAT32, GetDevice());
  larger.Detach()->Fill(-1);
  Dispatcher::Instance()
      .GetKernel({GetDevice().type(), "StridedCopyInto"})
      .Call<void>(source.AsStrided({2, 2, 2}, {0, 0, 0}, 0),
                  larger.AsStrided({2, 2, 2}, {2, 3, 4}, 0));
  ExpectTensorFloatEqual(larger.Detach(), {1, -1, 1, 1, 1, 1, 1, 1, -1, 1, -1});
}

TEST_P(TensorStrideTest, TwoAxisSeparation) {
  if (!HasStridedCopyInto(GetDevice()))
    GTEST_SKIP() << "Backend registers no StridedCopyInto";
  const float values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto check = [&](const Shape &dims, const std::vector<float> &expected) {
    Tensor source(values, dims, DataType::kFLOAT32, GetDevice());
    Tensor storage({static_cast<int64_t>(expected.size())}, DataType::kFLOAT32,
                   GetDevice());
    storage.Detach()->Fill(-1);
    Dispatcher::Instance()
        .GetKernel({GetDevice().type(), "StridedCopyInto"})
        .Call<void>(source.Detach(), storage.AsStrided(dims, {2, 3}, 0));
    ExpectTensorFloatEqual(storage.Detach(), expected);
  };
  check({4, 2}, {1, -1, 3, 2, 5, 4, 7, 6, -1, 8});
  check({3, 3}, {1, -1, 4, 2, 7, 5, 3, 8, 6, -1, 9});
}

TEST_P(TensorStrideTest, CudaCopyOverlap) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) GTEST_SKIP();
  const float values[] = {1, 2, 3, 4, 5};
  Tensor storage(values, {5}, DataType::kFLOAT32, GetDevice());
  storage.AsStrided({4}, {1}, 1)->CopyFrom(*storage.AsStrided({4}, {1}, 0));
  ExpectTensorFloatEqual(storage.Detach(), {1, 1, 2, 3, 4});
}

TEST_P(TensorStrideTest, CudaFillWriters) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  // A forced contiguous run rejects every strided write, so the strided
  // kernel under test is unreachable there.
  if (StrideFeedback::ForceContiguous()) GTEST_SKIP();
  const float values[] = {-1, -1, -1, -1};
  Tensor storage(values, {4}, DataType::kFLOAT32, GetDevice());
  auto run = [&](const Shape &strides, int threads) {
    kernels::cuda::last_fill = {};
    storage.AsStrided({2, 2}, strides, 0)->Fill(7);
    EXPECT_TRUE(kernels::cuda::last_fill.strided);
    EXPECT_EQ(kernels::cuda::last_fill.blocks, 1);
    EXPECT_EQ(kernels::cuda::last_fill.threads, threads);
  };
  run({1, 1}, 1);
  ExpectTensorFloatEqual(storage.Detach(), {7, 7, 7, -1});
  run({1, 2}, 256);
  ExpectTensorFloatEqual(storage.Detach(), {7, 7, 7, 7});
}

TEST_P(TensorStrideTest, CudaFillGridStride) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) GTEST_SKIP();
  constexpr int64_t count = 65535 * 256 + 1;
  Tensor initial({count}, DataType::kUINT8);
  std::memset(initial.DataPtr(), 0, count);
  auto tensor = initial.To(GetDevice());
  tensor.Detach()->Fill(37);
  EXPECT_EQ(kernels::cuda::last_fill.blocks, 65535);
  EXPECT_EQ(kernels::cuda::last_fill.threads, 256);
  EXPECT_FALSE(kernels::cuda::last_fill.strided);
  const auto result = tensor.To(Device());
  const auto *bytes = static_cast<const uint8_t *>(result.DataPtr());
  EXPECT_TRUE(std::all_of(bytes, bytes + count,
                          [](uint8_t value) { return value == 37; }));
  Tensor padded({2 * count}, DataType::kUINT8);
  std::memset(padded.DataPtr(), 91, 2 * count);
  auto backing = padded.To(GetDevice());
  if (StrideFeedback::ForceContiguous()) return;
  kernels::cuda::last_fill = {};
  backing.AsStrided({count}, {2}, 1)->Fill(7);
  EXPECT_EQ(kernels::cuda::last_fill.blocks, 65535);
  EXPECT_EQ(kernels::cuda::last_fill.threads, 256);
  EXPECT_TRUE(kernels::cuda::last_fill.strided);
  const auto host = backing.To(Device());
  const auto *data = static_cast<const uint8_t *>(host.DataPtr());
  for (int64_t index = 0; index < count; ++index) {
    if (data[2 * index] != 91 || data[2 * index + 1] != 7)
      FAIL() << "Unexpected pair at " << index;
  }
}

TEST_P(TensorStrideTest, CudaHighRank) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) GTEST_SKIP();
  const float values[] = {1, 2, 3, 4, 5};
  Tensor storage(values, {5}, DataType::kFLOAT32, GetDevice());
  auto view = storage.AsStrided({2, 1, 1, 1, 1, 1, 1, 1, 2},
                                {1, 0, 0, 0, 0, 0, 0, 0, 2}, 1);
  ExpectTensorFloatEqual(view->Contiguous(), {2, 4, 3, 5});
  ExpectTensorFloatEqual(
      std::make_shared<Tensor>(
          view->To(DataType::kBFLOAT16).Detach()->To(DataType::kFLOAT32)),
      {2, 4, 3, 5});
  if (!view->UseViewPath()) return;
  view->Fill(7);
  ExpectTensorFloatEqual(storage.Detach(), {1, 7, 7, 7, 7});
  Tensor source(values, view->Dims(), DataType::kFLOAT32, GetDevice());
  Dispatcher::Instance()
      .GetKernel({GetDevice().type(), "StridedCopyInto"})
      .Call<void>(source.Detach(), view);
  ExpectTensorFloatEqual(storage.Detach(), {1, 1, 3, 2, 4});
  auto overlap = storage.AsStrided({1, 1, 1, 1, 1, 1, 1, 2, 2},
                                   {0, 0, 0, 0, 0, 0, 0, 1, 1}, 1);
  overlap->Fill(8);
  ExpectTensorFloatEqual(storage.Detach(), {1, 8, 8, 8, 4});
}

TEST_P(TensorStrideTest, CudaMatmulRejectsMixedDevices) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) GTEST_SKIP();
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const auto local =
      std::make_shared<Tensor>(Shape{1, 1}, DataType::kFLOAT32, device);
  const auto host = std::make_shared<Tensor>(Shape{1, 1}, DataType::kFLOAT32);
  auto &dispatcher = Dispatcher::Instance();
  EXPECT_DEATH(
      dispatcher.Call<TensorPtr>({device.type(), "MatmulForward"}, local, host),
      "GetDevice");
  for (auto name : {"MatmulBackwardInput", "MatmulBackwardOther"})
    EXPECT_DEATH(dispatcher.Call<TensorPtr>({device.type(), name}, host, local,
                                            local->Dims()),
                 "GetDevice");
}

TEST_P(TensorStrideTest, CudaPointerBatchedAlignment) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) GTEST_SKIP();
  auto check = [&](float expected, const char *name, const auto &...args) {
    auto result =
        Dispatcher::Instance().Call<TensorPtr>({device.type(), name}, args...);
    ExpectTensorFloatEqual(
        std::make_shared<Tensor>(result->To(DataType::kFLOAT32)), expected);
  };
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto storage = std::make_shared<Tensor>(Shape{64}, dtype, device);
    storage->Fill(1);
    const Shape dims{2, 2, 2, 2};
    auto dense = storage->AsStrided(dims, {8, 4, 2, 1}, 0);
    auto shifted = storage->AsStrided(dims, {8, 4, 2, 1}, 1);
    auto gapped = storage->AsStrided(dims, {10, 5, 2, 1}, 0);
    check(2, "AttentionMatmulForward", shifted, dense);
    check(2, "AttentionMatmulForward", dense, shifted);
    check(2, "AttentionMatmulForward", gapped, dense);
    // The contraction in dY is odd, but the transposed input is still
    // misaligned.
    auto x = storage->AsStrided({2, 2, 3, 8}, {0, 0, 10, 1}, 5);
    auto g = storage->AsStrided({2, 2, 3, 2}, {12, 6, 2, 1}, 0);
    check(3, "AttentionMatmulBackwardOther", x, g, Shape{2, 2, 8, 2});
    const Shape groups{2, 2, 2, 2, 2};
    auto y = storage->AsStrided(groups, {8, 4, 0, 2, 1}, 1);
    auto grad = storage->AsStrided(groups, {16, 8, 4, 2, 1}, 0);
    check(2, "MatmulBackwardInput", y, grad, groups);
  }
}

TEST_P(TensorStrideTest, CudaGroupedGemmBroadcast) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) GTEST_SKIP();
  float data[25];
  for (int i = 0; i < 25; ++i) data[i] = static_cast<float>(i);
  auto storage =
      std::make_shared<Tensor>(data, Shape{25}, DataType::kFLOAT32, device);
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto half = storage->To(dtype);
    auto x = half.AsStrided({1, 2, 3, 2, 2}, {24, 12, 4, 2, 1}, 1);
    auto y = half.AsStrided({1, 2, 3, 2, 1}, {4, 2, 0, 1, 1}, 1);
    // The zero repeat stride leaves only the two heads eligible for grouping.
    kernels::cuda::last_gemm_group_size = 0;
    auto out = Dispatcher::Instance().Call<TensorPtr>(
        {device.type(), "AttentionMatmulForward"}, x, y);
    EXPECT_EQ(kernels::cuda::last_gemm_group_size,
              StrideFeedback::ForceContiguous() ? 0 : 2);
    ExpectTensorFloatEqual(
        std::make_shared<Tensor>(out->To(DataType::kFLOAT32)),
        {5, 11, 17, 23, 29, 35, 95, 109, 123, 137, 151, 165});
  }
}

TEST_P(TensorStrideTest, CudaMatmulEmptyAndMixedGradients) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) GTEST_SKIP();
  auto make = [&](Shape dims, DataType dtype) {
    auto t = std::make_shared<Tensor>(dims, dtype, device);
    t->Fill(1);
    return t;
  };
  auto call = [&](const char *name, const auto &...args) {
    return Dispatcher::Instance().Call<TensorPtr>({device.type(), name},
                                                  args...);
  };
  auto check = [](const TensorPtr &result, const Shape &dims, DataType type,
                  float expected) {
    ASSERT_EQ(result->Dims(), dims);
    ASSERT_EQ(result->Dtype(), type);
    if (result->NumElements())
      ExpectTensorFloatEqual(
          std::make_shared<Tensor>(result->To(DataType::kFLOAT32)), expected);
  };
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (int empty : {-1, 0, 1, 2, 3}) {
      const int b = empty == 0 ? 0 : 1, m = empty == 1 ? 0 : 2,
                k = empty == 2 ? 0 : 3, n = empty == 3 ? 0 : 4;
      auto x = make({b, 2, m, k}, dtype);
      auto y = make({b, 2, k, n}, dtype);
      auto grad = make({b, 2, m, n}, DataType::kFLOAT32);
      for (auto name : {"MatmulForward", "AttentionMatmulForward"})
        check(call(name, x, y), grad->Dims(), dtype, k);
      check(call("MatmulBackwardInput", y, grad, x->Dims()), x->Dims(),
            DataType::kFLOAT32, n);
      for (auto name : {"MatmulBackwardOther", "AttentionMatmulBackwardOther"})
        check(call(name, x, grad, y->Dims()), y->Dims(), DataType::kFLOAT32, m);
    }
  }
}

template <class... Args>
TensorPtr CallCpu(const char *name, const Args &...args) {
  return Dispatcher::Instance().Call<TensorPtr>(
      {Device::DeviceType::kCPU, name}, args...);
}

TEST(CpuStridedMatmul, RejectInvalidArguments) {
  auto make = [](Shape dims, DataType dtype = DataType::kFLOAT32) {
    return std::make_shared<Tensor>(dims, dtype);
  };
  const auto left = make({2, 1, 2});
  const auto right = make({2, 2, 3});
  const auto grad = make({2, 1, 3});
  const auto bad_grad = make({2, 1, 2});
  const auto bf16 = make(grad->Dims(), DataType::kBFLOAT16);
  EXPECT_DEATH(CallCpu("MatmulForward", make(left->Dims(), DataType::kINT32),
                       make(right->Dims(), DataType::kINT32)),
               "Dtype");
  const auto bad_left = make(left->Dims(), DataType::kBFLOAT16);
  const auto bad_right = make(right->Dims(), DataType::kBFLOAT16);
  EXPECT_DEATH(CallCpu("MatmulForward", bad_left, right), "Dtype");
  EXPECT_DEATH(CallCpu("MatmulForward", left, bad_right), "Dtype");
  EXPECT_DEATH(CallCpu("MatmulBackwardInput", bad_right, grad, left->Dims()),
               "Dtype");
  EXPECT_DEATH(CallCpu("MatmulBackwardOther", bad_left, grad, right->Dims()),
               "Dtype");
  EXPECT_DEATH(CallCpu("MatmulBackwardInput", right, bf16, left->Dims()),
               "Dtype");
  EXPECT_DEATH(CallCpu("MatmulBackwardOther", left, bf16, right->Dims()),
               "Dtype");
  EXPECT_DEATH(CallCpu("MatmulBackwardInput", right, bad_grad, left->Dims()),
               "other_dims");
  EXPECT_DEATH(CallCpu("MatmulBackwardOther", left, bad_grad, right->Dims()),
               "other_dims");
  for (const Shape &invalid :
       {Shape{2}, Shape{1, 1, 2}, Shape{2, 2, 2}, Shape{2, 1, 3}}) {
    EXPECT_DEATH(CallCpu("MatmulBackwardInput", right, grad, invalid),
                 "input_dims");
  }
  for (const Shape &invalid :
       {Shape{3}, Shape{1, 2, 3}, Shape{2, 1, 3}, Shape{2, 2, 2}}) {
    EXPECT_DEATH(CallCpu("MatmulBackwardOther", left, grad, invalid),
                 "other_dims");
  }
}

TEST(CpuStridedMatmul, EmptyBatchAndContractions) {
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
    auto make = [dtype](Shape dims) {
      auto tensor = std::make_shared<Tensor>(dims, dtype);
      tensor->Fill(1);
      return tensor;
    };
    auto check = [dtype](const Shape &dims, float value, const char *name,
                         const auto &...args) {
      auto result = CallCpu(name, args...);
      ASSERT_EQ(result->Dims(), dims);
      ASSERT_EQ(result->Dtype(), dtype);
      const auto values = result->To(DataType::kFLOAT32);
      for (size_t index = 0; index < result->NumElements(); ++index)
        EXPECT_EQ(static_cast<const float *>(values.DataPtr())[index], value);
    };
    for (int batch : {0, 2})
      for (int rows : {0, 1, 3})
        for (int inner : {0, 1, 3})
          for (int cols : {0, 1, 3}) {
            auto left = make({batch, rows, inner});
            auto right = make({batch, inner, cols});
            auto grad = make({batch, rows, cols});
            check(grad->Dims(), inner, "MatmulForward", left, right);
            check(left->Dims(), cols, "MatmulBackwardInput", right, grad,
                  left->Dims());
            check(right->Dims(), rows, "MatmulBackwardOther", left, grad,
                  right->Dims());
          }
  }
}

TEST(CpuStridedMatmul, ForwardAndBothGradients) {
  std::vector<float> values(512);
  for (int index = 0; index < 512; ++index)
    values[index] = (index % 37 - 18) / 11.0f;
  Tensor storage(values.data(), {512}, DataType::kFLOAT32);
  auto view = [&](const Shape &dims, const Shape &strides) {
    return storage.AsStrided(dims, strides, 3);
  };
  auto run = [](const TensorPtr &left, const TensorPtr &right,
                const TensorPtr &grad) {
    return std::vector<TensorPtr>{
        CallCpu("MatmulForward", left, right),
        CallCpu("MatmulBackwardInput", right, grad, left->Dims()),
        CallCpu("MatmulBackwardOther", left, grad, right->Dims())};
  };
  auto check = [&](TensorPtr left, TensorPtr right, TensorPtr grad) {
    const auto expected =
        run(left->Contiguous(), right->Contiguous(), grad->Contiguous());
    const auto before = StrideFeedback::Instance().Copies();
    const auto actual = run(left, right, grad);
    if (!StrideFeedback::ForceContiguous())
      EXPECT_EQ(before, StrideFeedback::Instance().Copies());
    for (size_t index = 0; index < expected.size(); ++index) {
      ASSERT_EQ(actual[index]->Dims(), expected[index]->Dims());
      if (expected[index]->NumElements())
        EXPECT_EQ(
            std::memcmp(actual[index]->DataPtr(), expected[index]->DataPtr(),
                        expected[index]->SizeInBytes()),
            0);
    }
  };
  check(view({2, 17}, {2, 5}), view({17, 3}, {1, 19}), view({2, 3}, {0, 2}));
  check(view({2, 3, 2, 4}, {0, 22, 1, 4}), view({2, 3, 4, 3}, {17, 0, 4, 1}),
        view({2, 3, 2, 3}, {50, 14, 6, 2}));
  check(view({2, 0}, {5, 1}), view({0, 3}, {1, 5}), view({2, 3}, {9, 2}));
  Shape dims(12, 1), strides(12, 0);
  dims.front() = dims.back() = dims[10] = 2;
  strides[10] = 1;
  strides.back() = 3;
  check(view(dims, strides), view(dims, strides), view(dims, strides));
}

TEST_P(TensorStrideTest, ConstructorsAndSetData) {
  const float values[6] = {};
  Tensor empty;
  EXPECT_TRUE(empty.IsContiguous());
  EXPECT_TRUE(empty.Strides().empty());
  EXPECT_EQ(empty.StorageOffset(), 0);
  Tensor storage(values, {2, 3}, DataType::kFLOAT32, GetDevice());
  Tensor slice(storage, sizeof(float), {2, 2});
  Tensor destination({2, 2}, DataType::kFLOAT32, GetDevice());
  EXPECT_TRUE(storage.IsContiguous());
  EXPECT_EQ(storage.Strides(), (Shape{3, 1}));
  EXPECT_EQ(storage.StorageOffset(), 0);
  EXPECT_TRUE(slice.IsContiguous());
  EXPECT_EQ(slice.Strides(), (Shape{2, 1}));
  EXPECT_EQ(slice.StorageOffset(), 1);
  destination.SetData(slice, sizeof(float));
  EXPECT_TRUE(destination.IsContiguous());
  EXPECT_EQ(destination.Strides(), slice.Strides());
  EXPECT_EQ(destination.StorageOffset(), 2);
  auto transposed = storage.AsStrided({3, 2}, {1, 3}, 0);
  ASSERT_FALSE(transposed->IsContiguous());
  transposed->SetData(storage, 0);
  EXPECT_TRUE(transposed->IsContiguous());
  Tensor scalar({}, DataType::kINT64, GetDevice());
  EXPECT_TRUE(scalar.IsContiguous());
  EXPECT_TRUE(scalar.Strides().empty());
  EXPECT_EQ(scalar.StorageOffset(), 0);
  EXPECT_DEATH(Tensor(storage, 1, {1}).StorageOffset(), "offset_");
}

TEST_P(TensorStrideTest, SharedStorageAndBounds) {
  Tensor storage({6}, DataType::kINT64, GetDevice());
  storage.set_requires_grad(true);
  auto view = storage.AsStrided({3}, {2}, 1);
  auto *data = static_cast<int64_t *>(storage.DataPtr());
  EXPECT_EQ(view->DataPtr(), data + 1);
  storage.Detach()->Fill(42);
  EXPECT_EQ(*static_cast<int64_t *>(view->To(Device()).DataPtr()), 42);
  EXPECT_EQ(view->AsStrided({1}, {1}, 0)->DataPtr(), data);
  EXPECT_FALSE(view->requires_grad());
  EXPECT_DEATH(storage.AsStrided({3}, {3}, 0), "Check failed");
  EXPECT_DEATH(storage.AsStrided({1}, {-1}, 0), "Check failed");
  EXPECT_DEATH(storage.AsStrided({2}, {}, 0), "Check failed");
  EXPECT_DEATH(storage.AsStrided({1}, {1}, -1), "Check failed");
  EXPECT_DEATH(storage.AsStrided({-1}, {1}, 0), "Check failed");
  EXPECT_DEATH(storage.AsStrided({4}, {std::numeric_limits<int64_t>::max()}, 1),
               "Check failed");
  EXPECT_DEATH(Tensor(*view, 0, {1}), "IsContiguous");
}

TEST_P(TensorStrideTest, LeafGradientDoesNotAdoptSharedStorage) {
  auto leaf =
      std::make_shared<Tensor>(Shape{2}, DataType::kFLOAT32, GetDevice());
  Tensor storage({2}, DataType::kFLOAT32, GetDevice());
  storage.Detach()->Fill(3);
  autograd::AccumulateGrad accumulate(leaf);
  accumulate.Backward({storage.AsStrided({2}, {1}, 0)});
  ASSERT_NE(leaf->grad(), nullptr);
  EXPECT_FALSE(leaf->grad()->SharesStorage(storage));
  accumulate.Backward({storage.AsStrided({2}, {1}, 0)});
  ExpectTensorFloatEqual(leaf->grad(), {6, 6});
  ExpectTensorFloatEqual(storage.Detach(), {3, 3});
  leaf->ZeroGrad(true);
  accumulate.Backward({storage.AsStrided({2}, {0}, 1)});
  ASSERT_TRUE(leaf->grad()->IsContiguous());
  EXPECT_FALSE(leaf->grad()->SharesStorage(storage));
  ExpectTensorFloatEqual(leaf->grad(), {3, 3});
}

TEST_P(TensorStrideTest, Layouts) {
  Tensor storage({2, 3}, DataType::kFLOAT32, GetDevice());
  EXPECT_FALSE(storage.AsStrided({3, 2}, {1, 3}, 0)->IsContiguous());
  EXPECT_FALSE(storage.AsStrided({3}, {2}, 0)->IsContiguous());
  EXPECT_TRUE(storage.AsStrided({2, 1, 3}, {3, 99, 1}, 0)->IsContiguous());
  EXPECT_FALSE(storage.AsStrided({4}, {0}, 0)->IsContiguous());
  EXPECT_TRUE(storage.AsStrided({0, 2}, {0, 8}, 6)->IsContiguous());
}

template <typename Value>
void CheckCopies(DataType dtype, Device device) {
  Tensor host({16}, dtype);
  auto *data = static_cast<Value *>(host.DataPtr());
  for (int index = 0; index < 16; ++index) data[index] = Value(index);
  auto storage = host.To(device);
  auto check = [&](Shape sizes, Shape strides, int64_t offset, Shape expected) {
    auto view = storage.AsStrided(sizes, strides, offset);
    auto direct = stride::Copy(*view);
    for (const auto &result : {direct, view->Contiguous()}) {
      EXPECT_EQ(result->Dims(), sizes);
      ASSERT_EQ(result->Dtype(), dtype);
      ASSERT_EQ(result->NumElements(), expected.size());
      ASSERT_TRUE(result->IsContiguous());
      EXPECT_NE(result->DataPtr(), view->DataPtr());
      auto copied = result->To(Device());
      const auto *packed = static_cast<const Value *>(copied.DataPtr());
      for (size_t index = 0; index < expected.size(); ++index) {
        EXPECT_EQ(static_cast<double>(packed[index]), expected[index]);
      }
    }
  };
  check({1, 1, 1, 1, 1, 1, 2, 2}, {0, 0, 0, 0, 0, 0, 1, 2}, 1, {1, 3, 2, 4});
  check({3, 2}, {1, 3}, 0, {0, 3, 1, 4, 2, 5});
  check({2, 2}, {4, 2}, 1, {1, 3, 5, 7});
  check({2, 3}, {0, 1}, 2, {2, 3, 4, 2, 3, 4});
  check({2, 2, 2, 2}, {8, 2, 4, 1}, 0,
        {0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15});
  check({2, 1, 2, 2}, {8, 8, 4, 2}, 1, {1, 3, 5, 7, 9, 11, 13, 15});
  check({2, 2, 1, 2}, {0, 2, 0, 1}, 0, {0, 1, 2, 3, 0, 1, 2, 3});
}

TEST_P(TensorStrideTest, Materialize) {
  CheckCopies<float>(DataType::kFLOAT32, GetDevice());
  CheckCopies<BF16>(DataType::kBFLOAT16, GetDevice());
  CheckCopies<int64_t>(DataType::kINT64, GetDevice());
}

TEST_P(TensorStrideTest, CopyPreservesEveryDtype) {
  for (const auto &[dtype, bytes] : kDataTypeToSize) {
    Tensor host({3}, dtype);
    auto *source = static_cast<unsigned char *>(host.DataPtr());
    for (size_t index = 0; index < 3 * bytes; ++index)
      source[index] = dtype == DataType::kBOOL ? index % 2 : 173 + index;
    auto storage = host.To(GetDevice());
    auto view = storage.AsStrided({2, 2}, {0, 1}, 1);
    auto copy = stride::Copy(*view)->To(Device());
    const auto *result = static_cast<const unsigned char *>(copy.DataPtr());
    EXPECT_EQ(copy.Dtype(), dtype);
    for (size_t index = 0; index < 4; ++index)
      EXPECT_EQ(std::memcmp(result + index * bytes,
                            source + (1 + index % 2) * bytes, bytes),
                0);
    EXPECT_EQ(stride::Copy(*storage.AsStrided({0}, {0}, 3))->NumElements(), 0);
    auto scalar = stride::Copy(*storage.AsStrided({}, {}, 2))->To(Device());
    EXPECT_EQ(std::memcmp(scalar.DataPtr(), source + 2 * bytes, bytes), 0);
  }
}

TEST_P(TensorStrideTest, FallbackAndRawMemoryBoundaries) {
  if (IsAccelerator()) GTEST_FLAG_SET(death_test_style, "threadsafe");
  const float value = 7;
  Tensor base(&value, {1}, DataType::kFLOAT32, GetDevice());
  auto view = base.AsStrided({4}, {0}, 0);
  auto packed =
      std::make_shared<Tensor>(Shape{4}, DataType::kFLOAT32, GetDevice());
  packed->CopyFrom(view);
  ExpectTensorFloatEqual(packed, {7, 7, 7, 7});
  EXPECT_DEATH(view->CopyFrom(packed), "CopyFrom destination dims=.*strides=");
  const bool direct = GetDevice().type() == Device::DeviceType::kCUDA &&
                      !StrideFeedback::ForceContiguous();
  if (direct) {
    view->Fill(3);
    ExpectTensorFloatEqual(base.Detach(), 3.f);
    view->Fill(7);
  } else {
    EXPECT_DEATH(view->Fill(3), "Fill.*dims=.*strides=");
  }
  std::ostringstream actual, expected;
  view->Print(actual);
  packed->Print(expected);
  EXPECT_EQ(actual.str(), expected.str());

  auto &feedback = StrideFeedback::Instance();
  feedback.Reset();
  auto &dispatcher = Dispatcher::Instance();
  auto device = GetDevice().type();
  auto sum = dispatcher.Call<TensorPtr>({device, "AddForward"}, packed, view);
  ExpectTensorFloatEqual(sum, {14, 14, 14, 14});
  const bool native = dispatcher.HasKernel({device, "StridedCopy"});
  EXPECT_EQ(feedback.Summary(),
            direct   ? ""
            : native ? "AddForward: 1 (non-contiguous input)\n"
                     : "AddForward: 1 (non-contiguous input)\nHostStridedCopy: "
                       "1 (missing device kernel)\n");
  auto stacked = dispatcher.Call<TensorPtr>(
      {device, "StackForward"}, std::vector<TensorPtr>{packed, view},
      int64_t{0});
  ExpectTensorFloatEqual(stacked, {7, 7, 7, 7, 7, 7, 7, 7});
  EXPECT_NE(feedback.Summary().find("StackForward: 1"), std::string::npos);
  feedback.Reset();
}

TEST_P(TensorStrideTest, ContiguousBackward) {
  const float values[] = {1, 2, 3, 4, 5, 6};
  Tensor storage(values, {2, 3}, DataType::kFLOAT32, GetDevice());
  auto input = storage.AsStrided({3, 2}, {1, 3}, 0);
  input->set_requires_grad(true);
  input->Contiguous()->Sum(1)->Sum(0)->Backward();
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dims(), input->Dims());
  ExpectTensorFloatEqual(input->grad(), {1, 1, 1, 1, 1, 1});
  EXPECT_EQ(storage.grad(), nullptr);
}

#ifdef USE_NCCL
TEST_P(TensorStrideTest, SingleRankAllGatherFromView) {
  SKIP_CPU();
  auto device = GetDevice();
  const float data[] = {1, 2, 3, 4};
  Tensor storage(data, {2, 2}, DataType::kFLOAT32, device);
  auto view = storage.AsStrided({2, 2}, {1, 2}, 0);
  auto output = std::make_shared<Tensor>(view->Dims(), view->Dtype(), device);
  nn::parallel::ProcessGroup group(device.type(), "stride-single",
                                   {device.index()});
  auto &feedback = StrideFeedback::Instance();
  feedback.Reset();
  auto work = group.AllGather(output, view, true);
  ASSERT_TRUE(work->WaitBlocking());
  ExpectTensorFloatEqual(output, {1, 3, 2, 4});
  EXPECT_EQ(feedback.Summary(), "AllGather: 1 (non-contiguous input)\n");
  feedback.Reset();
}
#endif

TEST_P(TensorStrideTest, CudaCrossEntropyRowOffset) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
#ifdef USE_CUDA
  EXPECT_EQ(kernels::cuda::ProbeCrossEntropyOffset(32768, 65536),
            size_t{1} << 31);
#endif
}

TEST_P(TensorStrideTest, CudaOperandLayouts) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) GTEST_SKIP();
  const auto device = GetDevice();
  std::vector<float> values(96);
  for (size_t index = 0; index < values.size(); ++index)
    values[index] = (int(index % 17) - 7) * 0.25f;
  Tensor base(values.data(), {96}, DataType::kFLOAT32, device);
  auto view = [&](Shape dims, Shape strides) {
    return base.AsStrided(dims, strides, 1);
  };
  using Outputs = std::vector<TensorPtr>;
  auto &feedback = StrideFeedback::Instance();
  auto check = [&](const char *label, auto run,
                   std::string expected_feedback = "") {
    SCOPED_TRACE(label);
    const char *key = "INFINI_TRAIN_FORCE_CONTIGUOUS";
    const char *previous = std::getenv(key);
    std::string saved = previous ? previous : "";
    bool present = previous != nullptr;
    setenv(key, "1", 1);
    auto reference = run();
    setenv(key, "0", 1);
    feedback.Reset();
    auto actual = run();
    auto report = feedback.Summary();
    if (present)
      setenv(key, saved.c_str(), 1);
    else
      unsetenv(key);
    feedback.Reset();
    EXPECT_EQ(report, expected_feedback);
    ASSERT_EQ(actual.size(), reference.size());
    for (size_t item = 0; item < actual.size(); ++item) {
      ASSERT_NE(actual[item], nullptr);
      ASSERT_NE(reference[item], nullptr);
      EXPECT_EQ(actual[item]->Dims(), reference[item]->Dims());
      EXPECT_TRUE(actual[item]->IsContiguous());
      auto left = actual[item]->To(DataType::kFLOAT32).To(Device());
      auto right = reference[item]->To(DataType::kFLOAT32).To(Device());
      ASSERT_EQ(left.NumElements(), right.NumElements());
      for (size_t index = 0; index < left.NumElements(); ++index) {
        float expected = static_cast<float *>(right.DataPtr())[index];
        EXPECT_NEAR(static_cast<float *>(left.DataPtr())[index], expected,
                    1e-5f * std::max(1.f, std::abs(expected)));
      }
    }
  };
  auto &dispatcher = Dispatcher::Instance();
  auto call = [&](const char *kernel, const auto &...args) {
    return dispatcher.Call<TensorPtr>({device.type(), kernel}, args...);
  };
  std::vector<float> samples(16386);
  for (size_t index = 0; index < samples.size(); ++index) {
    samples[index] = (static_cast<int>(index % 521) - 260) * 0.00390625f;
  }
  samples[1] = -0.0f;
  samples[2] = 1.00390625f;
  samples[3] = 1.01171875f;
  samples[4] = std::numeric_limits<float>::infinity();
  samples[5] = -std::numeric_limits<float>::infinity();
  samples[6] = std::numeric_limits<float>::quiet_NaN();
  samples[7] = std::numeric_limits<float>::denorm_min();
  Tensor cast_storage(samples.data(), {16386}, DataType::kFLOAT32, device);
  using kernels::cuda::CastPath;
  using kernels::cuda::last_cast;
  auto cast_prefix = [&](int64_t count) {
    last_cast = CastPath::kNone;
    auto result = call("Cast", cast_storage.AsStrided({count}, {1}, 1),
                       DataType::kBFLOAT16);
#if defined(INFINI_TRAIN_EXPERIMENTAL_SMALL_DENSE_CAST) && \
    INFINI_TRAIN_EXPERIMENTAL_SMALL_DENSE_CAST
    EXPECT_EQ(last_cast,
              count <= 16384 ? CastPath::kSmallDense : CastPath::kGeneric);
#else
    EXPECT_EQ(last_cast, CastPath::kGeneric);
#endif
    auto host = result->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    return host;
  };
  const auto reference = cast_prefix(16385);
  last_cast = CastPath::kNone;
  auto broadcast = cast_storage.AsStrided({16384}, {0}, 1);
  auto strided_cast = dispatcher.GetKernel({device.type(), "Cast"})
                          .Call<TensorPtr>(broadcast, DataType::kBFLOAT16);
  EXPECT_EQ(last_cast, CastPath::kGeneric);
  EXPECT_EQ(strided_cast->NumElements(), 16384);
  ASSERT_EQ(reference.SizeInBytes(), 16385 * 2);
  for (int64_t count : {1, 255, 256, 257, 16383, 16384}) {
    SCOPED_TRACE(count);
    const auto actual = cast_prefix(count);
    ASSERT_EQ(actual.SizeInBytes(), static_cast<size_t>(count) * 2);
    EXPECT_EQ(std::memcmp(actual.DataPtr(), reference.DataPtr(),
                          actual.SizeInBytes()),
              0);
  }
  EXPECT_EQ(
      call("Cast", cast_storage.AsStrided({0}, {1}, 0), DataType::kBFLOAT16)
          ->NumElements(),
      0);
  for (const auto &strides : {Shape{0, 1}, Shape{1, 2}}) {
    auto operand = view({2, 3}, strides);
    auto reduced = call("Cast", operand, DataType::kBFLOAT16);
    auto restored = call("Cast", reduced, DataType::kFLOAT32)->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    ASSERT_EQ(restored.Dims(), operand->Dims());
    const auto *data = static_cast<const float *>(restored.DataPtr());
    for (int row = 0; row < 2; ++row) {
      for (int col = 0; col < 3; ++col) {
        EXPECT_EQ(data[3 * row + col],
                  values[1 + row * strides[0] + col * strides[1]]);
      }
    }
  }
  check("fill column slice", [&] {
    Tensor storage(values.data(), {96}, DataType::kFLOAT32, device);
    auto slice = storage.AsStrided({2, 3}, {5, 1}, 1);
    if (StrideFeedback::ForceContiguous()) {
      storage.AsStrided({3}, {1}, 1)->Fill(9);
      storage.AsStrided({3}, {1}, 6)->Fill(9);
    } else
      slice->Fill(9);
    return Outputs{storage.Detach()};
  });
  auto matrices = [&](TensorPtr left, TensorPtr right, TensorPtr grad,
                      std::string expected = "") {
    check(
        "matmul",
        [&] {
          return Outputs{
              call("MatmulForward", left, right),
              call("MatmulBackwardInput", right, grad, left->Dims()),
              call("MatmulBackwardOther", left, grad, right->Dims())};
        },
        expected);
  };
  matrices(view({2, 3}, {1, 2}), view({3, 4}, {1, 3}), view({2, 4}, {5, 1}));
  matrices(view({2, 2, 3}, {0, 1, 2}), view({2, 3, 4}, {15, 1, 3}),
           view({2, 2, 4}, {12, 6, 1}));
  matrices(view({2, 2, 2, 3}, {0, 6, 3, 1}), view({2, 2, 3, 4}, {24, 12, 4, 1}),
           view({2, 2, 2, 4}, {16, 8, 4, 1}),
           "MatmulBackwardOther: 1 (non-affine GEMM layout)\nMatmulForward: 1 "
           "(non-affine GEMM layout)\n");
  auto input = view({2, 3}, {5, 1});
  auto grad = view({2, 4}, {6, 1});
  auto bias = view({4}, {2});
  for (bool transpose : {false, true}) {
    auto weight = transpose ? view({4, 3}, {1, 4}) : view({3, 4}, {1, 3});
    check("linear", [&] {
      return Outputs{call("LinearForward", input, weight, transpose, bias),
                     call("LinearBackwardInput", weight, grad, transpose,
                          int64_t{3}, int64_t{4}, input->Dims()),
                     call("LinearBackwardWeight", input, grad, transpose,
                          int64_t{3}, int64_t{4}),
                     call("LinearBackwardBias", grad, int64_t{4})};
    });
  }
  for (auto operand : {view({2, 3}, {3, 1}), input}) {
    auto expanded = view({2, 3}, {0, 1});
    check("elementwise and cast", [&] {
      auto grads = dispatcher.Call<std::pair<TensorPtr, TensorPtr>>(
          {device.type(), "MulBackward"}, input, operand, expanded);
      return Outputs{call("MulForward", operand, expanded),
                     grads.first,
                     grads.second,
                     call("NegForward", operand),
                     call("NegBackward", input),
                     call("Cast", operand, DataType::kBFLOAT16)};
    });
  }
  for (Shape strides : {Shape{12, 4, 1}, Shape{3, 9, 1}, Shape{12, 1, 3}}) {
    auto rows = view({2, 3, 3}, strides);
    bool direct = strides.front() == 12 && strides.back() == 1;
    auto weight = view({3}, {2});
    using Triple = std::tuple<TensorPtr, TensorPtr, TensorPtr>;
    check(
        "layernorm",
        [&] {
          auto [output, mean, rstd] = dispatcher.Call<Triple>(
              {device.type(), "LayerNormForward"}, rows, weight, weight, 1e-5f);
          auto [dx, dw, db] =
              dispatcher.Call<Triple>({device.type(), "LayerNormBackward"},
                                      rows, weight, weight, mean, rstd, rows);
          return Outputs{output, mean, rstd, dx, dw, db};
        },
        direct
            ? ""
            : "LayerNormBackward: 2 (non-affine normalization "
              "rows)\nLayerNormForward: 1 (non-affine normalization rows)\n");
    check(
        "rmsnorm",
        [&] {
          auto leaf = rows->Detach()->RequiresGrad();
          nn::RMSNorm module(3, 1e-5f, device);
          auto output = module.Forward({leaf})[0];
          output->Backward(stride::Copy(*rows));
          return Outputs{
              output, leaf->grad(),
              module.parameter(nn::RMSNorm::kParamWeightName)->grad()};
        },
        direct ? "" : "RMSNorm: 1 (non-affine normalization rows)\n");
  }
}

TEST_P(TensorStrideTest, ForceContiguous) {
  auto &feedback = StrideFeedback::Instance();
  const char *name = "INFINI_TRAIN_FORCE_CONTIGUOUS";
  const char *original = std::getenv(name);
  const bool present = original != nullptr;
  const std::string previous = present ? original : "";
  unsetenv(name);
  const bool native =
      Dispatcher::Instance().HasKernel({GetDevice().type(), "StridedCopy"});
  EXPECT_EQ(feedback.IsStrideAware({GetDevice().type(), "StridedCopy"}),
            native);
  setenv(name, "1", 1);
  EXPECT_FALSE(feedback.IsStrideAware({GetDevice().type(), "StridedCopy"}));
  feedback.Reset();
  const float value = 3;
  Tensor base(&value, {1}, DataType::kFLOAT32, GetDevice());
  auto output = base.AsStrided({3}, {0}, 0)->Contiguous();
  ExpectTensorFloatEqual(output, {3, 3, 3});
  EXPECT_EQ(feedback.Summary(),
            native ? "StridedCopy: 1 (non-contiguous input)\n"
                   : "HostStridedCopy: 1 (missing device kernel)\n");
  feedback.Reset();
  if (present) {
    setenv(name, previous.c_str(), 1);
  } else {
    unsetenv(name);
  }
}

TEST_P(TensorStrideTest, CudaTransposeCopyMatchesHost) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) GTEST_SKIP();
  // Partial tiles, a batch axis, a padded column stride and merged axes all
  // take the tiled transpose; the host copy is the reference.
  const auto check = [&](DataType dtype, const Shape &dims, auto view) {
    Tensor host(dims, dtype);
    auto *bytes = static_cast<unsigned char *>(host.DataPtr());
    for (size_t index = 0; index < host.SizeInBytes(); ++index)
      bytes[index] = static_cast<unsigned char>(index * 131 + 7);
    auto source = std::make_shared<Tensor>(host);
    auto device = std::make_shared<Tensor>(host.To(GetDevice()));
    auto expected = view(source)->Contiguous();
    auto actual = view(device)->Contiguous()->To(Device());
    ASSERT_EQ(actual.Dims(), expected->Dims());
    EXPECT_EQ(std::memcmp(actual.DataPtr(), expected->DataPtr(),
                          expected->SizeInBytes()),
              0)
        << "dims " << dims.size() << " dtype " << static_cast<int>(dtype);
  };
  for (const auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kINT64}) {
    check(dtype, {37, 70},
          [](const TensorPtr &t) { return t->Transpose(0, 1); });
    check(dtype, {3, 37, 70},
          [](const TensorPtr &t) { return t->Transpose(1, 2); });
    check(dtype, {37, 70}, [](const TensorPtr &t) {
      return t->Slice(1, 5, 69, 1)->Transpose(0, 1);
    });
    check(dtype, {2, 33, 3, 31}, [](const TensorPtr &t) {
      return t->Permute({0, 2, 3, 1});
    });
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorStrideTest);
}  // namespace
}  // namespace infini_train::test
