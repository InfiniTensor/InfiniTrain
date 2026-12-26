#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef PROFILE_MODE
#include <sstream>
#endif

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

#include "infini_train/src/tensor_access.h"
#include "infini_train/src/view_geometry.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/cpu_only/layout_test_utils.h"

namespace infini_train {
namespace {
using test::ExpectLayoutFlags;
using test::Sequence;
using test::SumAll;
using test::TensorViewModeTest;
using test::Values;

TEST(TensorLayout, LayoutConfigDefaultsFollowEnvironment) {
  const char *env = std::getenv("INFINITRAIN_STRIDE_VIEW");
  ExpectLayoutFlags(false, env && std::string_view(env) == "0");
  EXPECT_TRUE(detail::ParseLegacyViewsEnv("0"));
  for (const char *value : {"", "1", "00", "0 ", "false"})
    EXPECT_FALSE(detail::ParseLegacyViewsEnv(value));
}

TEST_F(TensorViewModeTest, DispatcherChecksStorageAndDtypesInBothPaths) {
  constexpr auto mask = AllowedDtypes<DataType::kBOOL, DataType::kINT64>();
  constexpr KernelCapabilities caps = DtypeCapabilities(true, mask);
  static_assert(caps.SupportsDtype(DataType::kBOOL));
  static_assert(!caps.SupportsDtype(DataType::kFLOAT32));
  KernelFunction kernel(
      +[](std::shared_ptr<Tensor>) {}, "Probe", Device::DeviceType::kCPU, caps);
  auto valid =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kINT64);
  for (bool feedback : {false, true}) {
    StrideFeedback::Enable(feedback);
    EXPECT_THROW(kernel.Call<void>(std::make_shared<Tensor>()),
                 std::runtime_error);
    EXPECT_THROW(kernel.Call<void>(Sequence({1})), std::invalid_argument);
    EXPECT_NO_THROW(kernel.Call<void>(valid));
  }
}

TEST(TensorLayout, SetDataRebindsWithoutAdvancingEitherCounter) {
  Tensor target({2}, DataType::kFLOAT32);
  target.Fill(7.f);
  auto old = target.Detach();
  auto source = Sequence({4});
  const auto previous = old->Version();
  const auto version = source->Version();
  auto rebound = target.Detach();
  rebound->SetData(*source, sizeof(float), false);
  EXPECT_EQ(old->Version(), previous);
  EXPECT_EQ(source->Version(), version);
  EXPECT_EQ(rebound->Version(), version);
  Values(source, {0, 1, 2, 3});

  Tensor empty({0}, DataType::kFLOAT32);
  auto old_empty = empty.Detach();
  const auto empty_version = old_empty->Version();
  empty.SetData(*source, 0, true);
  EXPECT_EQ(old_empty->Version(), empty_version);
  EXPECT_EQ(source->Version(), version);

  target.SetData(*source, sizeof(float), true);
  EXPECT_EQ(old->Version(), previous);
  EXPECT_EQ(source->Version(), version + 1);
  EXPECT_EQ(target.Version(), source->Version());
  Values(source, {0, 7, 7, 3});
  target.Fill(9.f);
  EXPECT_EQ(source->Version(), version + 2);
  EXPECT_EQ(old->Version(), previous);
  Tensor wrong({2}, DataType::kINT64);
  EXPECT_THROW(target.SetData(wrong, 0), std::invalid_argument);
  EXPECT_THROW(wrong.EigenVector(), std::invalid_argument);
  Tensor scalar({}, DataType::kFLOAT32);
  EXPECT_THROW(scalar.EigenMatrix(), std::invalid_argument);
  LegacyViewsGuard views(false);
  auto strided = Sequence({2, 2})->Transpose(0, 1);
  EXPECT_THROW(target.SetData(*strided, 0), std::invalid_argument);
  EXPECT_THROW(Tensor(*strided, 0, {2}), std::invalid_argument);
}

TEST(TensorLayout, SetDataPreservingDataInvalidatesSavedDestination) {
  auto x = Sequence({2})->RequiresGrad();
  x->Fill(1.f);
  auto loss = x->Pow(2)->Sum(0);
  Tensor other({2}, DataType::kFLOAT32);
  other.Fill(7.f);
  other.SetData(*x, 0, true);
  EXPECT_THROW(loss->Backward(), std::runtime_error);
}

TEST(TensorLayout, BuiltinKernelCapabilitiesMatchTheirRoles) {
  const auto &dispatcher = Dispatcher::Instance();
  constexpr auto cpu = Device::DeviceType::kCPU;
  for (const char *op :
       {"Broadcast", "Scatter", "Gather", "ReduceAddCoalesced"}) {
    EXPECT_TRUE(
        dispatcher.GetKernel({cpu, op}).Capabilities().allow_cross_device);
  }
  const auto &copy = dispatcher.GetKernel({cpu, "StridedCopy"}).Capabilities();
  EXPECT_TRUE(copy.is_materialization_kernel);
  EXPECT_TRUE(copy.MutatesArgument(0));
  EXPECT_FALSE(copy.allow_cross_device);
  const auto &expand =
      dispatcher.GetKernel({cpu, "ExpandBackward"}).Capabilities();
  EXPECT_FALSE(expand.SupportsDtype(DataType::kINT64));
  EXPECT_TRUE(dispatcher.SupportsLayoutViews(cpu, DataType::kINT64));
  EXPECT_TRUE(dispatcher.SupportsLayoutViews(cpu, DataType::kBOOL));
}

TEST(TensorLayout, DispatcherScatterAndGatherPreserveUnequalShardsAndAxes) {
  using Tensors = std::vector<std::shared_ptr<Tensor>>;
  const auto &dispatcher = Dispatcher::Instance();
  constexpr auto cpu = Device::DeviceType::kCPU;
  const std::vector<Device> devices{Device(), Device()};
  const auto &scatter = dispatcher.GetKernel({cpu, "Scatter"});
  const auto &gather = dispatcher.GetKernel({cpu, "Gather"});
  auto input = Sequence({5})->RequiresGrad();
  auto shards = scatter.Call<Tensors>(input, devices, int64_t{-1});
  ASSERT_EQ(shards.size(), 2u);
  EXPECT_EQ(shards[0]->Dims(), (std::vector<int64_t>{3}));
  EXPECT_EQ(shards[1]->Dims(), (std::vector<int64_t>{2}));
  EXPECT_FALSE(shards[0]->requires_grad());
  EXPECT_FALSE(shards[1]->requires_grad());
  Values(shards[0], {0, 1, 2});
  Values(shards[1], {3, 4});

  {
    autograd::NoGradGuard no_grad;
    autograd::PropagateRequiresGradGuard propagate(true);
    LegacyViewsGuard legacy(true);
    auto detached = scatter.Call<Tensors>(input, devices, int64_t{0});
    ASSERT_EQ(detached.size(), 2u);
    for (const auto &shard : detached) {
      EXPECT_FALSE(shard->requires_grad());
      EXPECT_EQ(shard->grad_fn(), nullptr);
    }
  }

  const Tensors inputs{Sequence({2, 3}), Sequence({2, 3}, 6)};
  for (int64_t dim : {1, -1}) {
    auto joined = gather.Call<std::shared_ptr<Tensor>>(inputs, Device(), dim);
    EXPECT_EQ(joined->Dims(), (std::vector<int64_t>{2, 6}));
    Values(joined, {0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11});
  }

  auto rows = scatter.Call<Tensors>(Sequence({5, 2}), devices, int64_t{0});
  ASSERT_EQ(rows.size(), 2u);
  EXPECT_EQ(rows[0]->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(rows[1]->Dims(), (std::vector<int64_t>{2, 2}));
  auto joined =
      gather.Call<std::shared_ptr<Tensor>>(rows, Device(), int64_t{0});
  EXPECT_EQ(joined->Dims(), (std::vector<int64_t>{5, 2}));
  Values(joined, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

  EXPECT_THROW(
      scatter.Call<Tensors>(std::shared_ptr<Tensor>{}, devices, int64_t{0}),
      std::invalid_argument);
  EXPECT_THROW(
      gather.Call<std::shared_ptr<Tensor>>(Tensors{}, Device(), int64_t{0}),
      std::invalid_argument);
  EXPECT_THROW(gather.Call<std::shared_ptr<Tensor>>(Tensors{input, nullptr},
                                                    Device(), int64_t{0}),
               std::invalid_argument);

  const auto &broadcast = dispatcher.GetKernel({cpu, "Broadcast"});
  EXPECT_THROW(broadcast.Call<Tensors>(Tensors{input, nullptr}, devices),
               std::invalid_argument);
  EXPECT_THROW(broadcast.Call<Tensors>(Tensors{nullptr}, std::vector<Device>{}),
               std::invalid_argument);
  const auto &reduce = dispatcher.GetKernel({cpu, "ReduceAddCoalesced"});
  using Grads = std::vector<Tensors>;
  EXPECT_TRUE(reduce.Call<Tensors>(Grads{}, Device()).empty());
  EXPECT_TRUE(reduce.Call<Tensors>(Grads{{}, {}}, Device()).empty());
  EXPECT_THROW(reduce.Call<Tensors>(Grads{{}, {input}}, Device()),
               std::invalid_argument);
  EXPECT_THROW(reduce.Call<Tensors>(Grads{{input}, {}}, Device()),
               std::invalid_argument);
  EXPECT_THROW(reduce.Call<Tensors>(Grads{{input}, {nullptr}}, Device()),
               std::invalid_argument);
  EXPECT_THROW(reduce.Call<Tensors>(Grads{{input}, {shards[0]}}, Device()),
               std::invalid_argument);
  auto integer = std::make_shared<Tensor>(input->Dims(), DataType::kINT64);
  EXPECT_THROW(reduce.Call<Tensors>(Grads{{input}, {integer}}, Device()),
               std::invalid_argument);
  auto sums = reduce.Call<Tensors>(Grads{shards, shards}, Device());
  ASSERT_EQ(sums.size(), 2u);
  Values(sums[0], {0, 2, 4});
  Values(sums[1], {6, 8});

  const Tensors empty_inputs{Sequence({0, std::numeric_limits<int64_t>::max()}),
                             Sequence({0, 1})};
  const auto &concat = dispatcher.GetKernel({cpu, "ConcatForward"});
  const auto allocations = TensorBuffer::AllocationCount();
  EXPECT_THROW(concat.Call<std::shared_ptr<Tensor>>(empty_inputs, int64_t{1}),
               std::overflow_error);
  EXPECT_EQ(TensorBuffer::AllocationCount(), allocations);
}

TEST(TensorLayout, DispatcherChecksErasedSignature) {
  auto sum = +[](const std::vector<int64_t> &values, int64_t extra) {
    for (auto value : values) extra += value;
    return extra;
  };
  KernelFunction kernel(sum, "test_sum");
  EXPECT_EQ(kernel.Call<int64_t>(std::vector<int64_t>{2, 3}, int64_t{4}), 9);
  EXPECT_THROW(kernel.Call<int64_t>(std::vector<int64_t>{2, 3}, 4),
               std::invalid_argument);
}
#ifdef PROFILE_MODE
TEST(TensorLayout, ProfilingUsesInvokedKernelAcrossLookupsAndNestedCalls) {
  const auto &dispatcher = Dispatcher::Instance();
  const auto &neg =
      dispatcher.GetKernel({Device::DeviceType::kCPU, "NegForward"});
  const auto &other = dispatcher.GetKernel({Device::DeviceType::kCPU, "Fill"});
  const auto input = Sequence({2}, 1);
  auto &profiler = Profiler::Instance();
  profiler.Reset();
  const auto output = neg.Call<std::shared_ptr<Tensor>>(input);
  std::ostringstream first;
  profiler.Report(first);
  EXPECT_NE(first.str().find(neg.Name()), std::string::npos);
  EXPECT_EQ(first.str().find(other.Name()), std::string::npos);
  EXPECT_EQ(g_profiling_depth, 0);
  Values(output, {-1, -2});

  KernelFunction outer(
      +[](const std::shared_ptr<Tensor> &x) { return x->Neg(); }, "OuterProbe");
  profiler.Reset();
  outer.Call<std::shared_ptr<Tensor>>(input);
  std::ostringstream second;
  profiler.Report(second);
  EXPECT_NE(second.str().find(outer.Name()), std::string::npos);
  EXPECT_EQ(second.str().find(neg.Name()), std::string::npos);
  EXPECT_EQ(g_profiling_depth, 0);
}

TEST(TensorLayout, ProfilingRestoresDepthAfterRejectedArgument) {
  Profiler::Instance().Reset();
  EXPECT_EQ(g_profiling_depth, 0);
  auto integer =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kINT64);
  EXPECT_THROW(integer->Neg(), std::invalid_argument);
  EXPECT_EQ(g_profiling_depth, 0);
  Values(Sequence({2}, 1)->Neg(), {-1, -2});
  EXPECT_EQ(g_profiling_depth, 0);
  std::ostringstream report;
  Profiler::Instance().Report(report);
  EXPECT_NE(report.str().find("NegForward"), std::string::npos);
}
#endif

TEST(TensorLayout, ViewsAllocateNoStorage) {
  test::StrideFeedbackGuard feedback_guard;
  auto x = Sequence({2, 3, 4});
  StrideFeedback::Enable(true);
  StrideFeedback::Reset();
  const auto before = TensorBuffer::AllocationCount();
  auto a = x->Permute({2, 0, 1});
  auto b = a->Narrow(0, 1, 2)->Slice(2, 0, 3, 2);
  auto c = x->View({6, 4});
  auto d = x->Split(1);
  auto e = x->Narrow(0, 0, 1)->Expand({3, 3, 4});
  EXPECT_EQ(StrideFeedback::KernelCalls(), 0);
  StrideFeedback::Enable(false);
  EXPECT_EQ(TensorBuffer::AllocationCount(), before);
  EXPECT_EQ(b->Storage(), x->Storage());
  EXPECT_EQ(c->Storage(), e->Storage());
  EXPECT_EQ(d[0]->Storage(), x->Storage());
}
TEST(TensorLayout, ExpandedFillUpdatesOnlyDistinctSelectedElements) {
  auto base = Sequence({3, 4});
  auto expanded = base->Slice(1, 0, 4, 2)->Unsqueeze(0)->Expand({4096, 3, 2});
  const auto allocations = TensorBuffer::AllocationCount();
  nn::init::Ones(expanded);
  Values(base, {1, 1, 1, 3, 1, 5, 1, 7, 1, 9, 1, 11});
  EXPECT_EQ(TensorBuffer::AllocationCount(), allocations);
}

TEST(TensorLayout, EmptyDataConstructionAvoidsNullMemcpy) {
  auto empty = std::make_shared<Tensor>(nullptr, std::vector<int64_t>{0, 3},
                                        DataType::kFLOAT32);
  EXPECT_EQ(empty->NumElements(), 0);
  EXPECT_THROW((Tensor(nullptr, std::vector<int64_t>{1}, DataType::kFLOAT32)),
               std::invalid_argument);
}
TEST(TensorLayout, InitializersPreserveAliasesAndVersion) {
  auto x = Sequence({2, 4});
  auto view = x->Slice(1, 0, 4, 2);
  const auto before = x->Version();
  nn::init::Ones(view);
  EXPECT_GT(x->Version(), before);
  Values(x, {1, 1, 1, 3, 1, 5, 1, 7});
  nn::init::Uniform(view, 0.2f, 0.3f);
  const auto *p = static_cast<float *>(x->DataPtr());
  for (size_t i : {0, 2, 4, 6}) {
    EXPECT_GE(p[i], 0.2f);
    EXPECT_LE(p[i], 0.3f);
  }
  EXPECT_FLOAT_EQ(p[7], 7);
}
TEST(TensorLayout, DiscardedViewGraphReleasesLeaf) {
  std::weak_ptr<Tensor> weak;
  {
    auto x = Sequence({2, 3})->RequiresGrad();
    weak = x;
    auto y = x->Transpose(0, 1)->Pow(2);
    x.reset();
    EXPECT_FALSE(weak.expired());
    y.reset();
  }
  EXPECT_TRUE(weak.expired());
}
TEST(TensorLayout, SavedTensorDetectsDomainChangeAtSameStorageAndOffset) {
  auto root = Sequence({2}, 1);
  auto bucket = root->Detach();
  TensorAccess::ForkVersionDomain(*bucket);
  auto input = bucket->Detach()->RequiresGrad();
  auto loss = input->Pow(2)->Sum(0);
  const auto version = input->Version();
  input->SetData(*root, 0);
  ASSERT_EQ(input->Version(), version);
  ASSERT_EQ(input->Storage(), bucket->Storage());
  ASSERT_EQ(input->StorageOffset(), bucket->StorageOffset());
  EXPECT_THROW(loss->Backward(), std::runtime_error);
}

TEST(TensorLayout, SavedTensorDetectsStorageRebind) {
  auto x = Sequence({2, 3}, 1)->RequiresGrad();
  x->Fill(1.0f);
  auto loss = SumAll(x->Pow(2));
  auto replacement = Sequence({2, 3}, 2);
  x->SetData(*replacement, 0);
  EXPECT_THROW(loss->Backward(), std::runtime_error);
}
TEST(TensorLayout, SavedTensorDetectsReusedStorageAddress) {
  auto x = Sequence({2, 3}, 1)->RequiresGrad();
  x->Fill(1.0f);
  auto loss = SumAll(x->Pow(2));
  const auto *original_storage = x->Storage();
  const auto original_version = x->Version();
  // A reused allocation can have both the old address and the old version.
  // The backward must reject rebinding regardless of allocator reuse policy.
  for (int i = 0; i < 64; ++i) {
    auto replacement = Sequence({2, 3}, 2);
    x->SetData(*replacement, 0);
    if (x->Storage() == original_storage && x->Version() == original_version)
      break;
  }
  EXPECT_THROW(loss->Backward(), std::runtime_error);
}
TEST(TensorLayout, TransposeSharesStorageAndLifetime) {
  auto x = Sequence({2, 3});
  auto view = x->Transpose(0, 1);
  EXPECT_EQ(view->Storage(), x->Storage());
  EXPECT_EQ(view->DataPtr(), x->DataPtr());
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_FALSE(view->IsContiguous());
  EXPECT_TRUE(view->Transpose(0, 1)->IsContiguous());
  x.reset();
  Values(view, {0, 3, 1, 4, 2, 5});
}
TEST(TensorLayout, SliceOffsetStepAndNestedView) {
  auto x = Sequence({3, 4});
  auto view = x->Narrow(0, 1, 2)->Slice(1, 1, 4, 2)->Transpose(0, 1);
  EXPECT_EQ(view->Storage(), x->Storage());
  EXPECT_EQ(view->StorageOffset(), 5);
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{2, 4}));
  Values(view, {5, 9, 7, 11});
  view->Fill(-2);
  Values(x, {0, 1, 2, 3, 4, -2, 6, -2, 8, -2, 10, -2});
}
TEST(TensorLayout, ContiguousAndReshapeBoundaries) {
  auto x = Sequence({2, 3});
  EXPECT_EQ(x->Contiguous().get(), x.get());
  auto t = x->Transpose(0, 1);
  EXPECT_THROW(t->View({6}), std::invalid_argument);
  auto reshape = t->Reshape({6});
  EXPECT_NE(reshape->Storage(), x->Storage());
  Values(reshape, {0, 3, 1, 4, 2, 5});
  auto step = Sequence({12})->Slice(0, 0, 12, 2);
  auto split = step->View({2, 3});
  EXPECT_EQ(split->Storage(), step->Storage());
  EXPECT_EQ(split->Strides(), (std::vector<int64_t>{6, 2}));
  Values(split, {0, 2, 4, 6, 8, 10});
}
TEST(TensorLayout, ScalarEmptyAndInferredShapes) {
  auto scalar = Sequence({});
  EXPECT_EQ(scalar->View({1, 1})->NumElements(), 1);
  auto empty = Sequence({0, 3})->Transpose(0, 1);
  EXPECT_TRUE(empty->IsContiguous());
  EXPECT_EQ(empty->Reshape({0, 2})->NumElements(), 0);
  EXPECT_THROW(empty->View({0, -1}), std::invalid_argument);
  EXPECT_EQ(Sequence({2, 3})->View({-1})->Dims(), (std::vector<int64_t>{6}));
  EXPECT_THROW(Sequence({2})->View({-1, -1}), std::invalid_argument);
  EXPECT_THROW(Sequence({2})->View({3}), std::invalid_argument);
}
TEST(TensorLayout, FlattenScalarAndDimensionBounds) {
  auto scalar = Sequence({});
  EXPECT_EQ(scalar->Flatten()->Dims(), (std::vector<int64_t>{1}));
  auto x = Sequence({2, 3});
  EXPECT_THROW(x->Flatten(0, 2), std::out_of_range);
  EXPECT_THROW(x->Flatten(1, 0), std::invalid_argument);
  auto single = x->Narrow(0, 0, 1);
  auto flat = single->Flatten(0, 0);
  EXPECT_NE(flat.get(), single.get());
  EXPECT_EQ(flat->Storage(), single->Storage());
  EXPECT_EQ(flat->Dims(), single->Dims());
  EXPECT_EQ(flat->Strides(), single->Strides());

  auto leaf = Sequence({2, 3})->RequiresGrad();
  auto leaf_flat = leaf->Flatten(0, 0);
  EXPECT_NE(leaf_flat.get(), leaf.get());
  EXPECT_EQ(leaf_flat->Storage(), leaf->Storage());
  EXPECT_FALSE(leaf_flat->is_leaf());
}
TEST(TensorLayout, DefaultTensorRejectsStorageOperations) {
  Tensor uninit;
  EXPECT_THROW(TensorAccess::BumpVersion(uninit), std::runtime_error);
  EXPECT_THROW(TensorAccess::Alias(uninit, {0}, {1}), std::runtime_error);
}
TEST(TensorLayout, ScalarExpandUsesBroadcastStrides) {
  auto scalar = Sequence({});
  EXPECT_EQ(scalar->Expand({1})->Strides(), (std::vector<int64_t>{0}));
  EXPECT_EQ(scalar->Expand({1, 1})->Strides(), (std::vector<int64_t>{0, 0}));
}
TEST(TensorLayout, ChunkKeeps64BitSplitSize) {
  constexpr int64_t size = int64_t{1} << 31;
  auto base = Sequence({1});
  auto expanded = base->Expand({size});
  const auto allocations = TensorBuffer::AllocationCount();
  auto one = expanded->Chunk(1);
  ASSERT_EQ(one.size(), 1);
  EXPECT_EQ(one[0]->Dims(), (std::vector<int64_t>{size}));
  EXPECT_EQ(one[0]->Storage(), base->Storage());
  EXPECT_EQ(TensorBuffer::AllocationCount(), allocations);
}
TEST_F(TensorViewModeTest, NestedOffsetsAndReshapeBackward) {
  LayoutConfig::SetLegacyViews(false);
  LayoutConfig::SetForceContiguous(false);
  StrideFeedback::SetMode(StrideFeedback::Mode::kFallbacks);

  // The view visits rows 1..4 of column 3, then rows 1..4 of column 7.
  const std::array<size_t, 8> indices{13, 23, 33, 43, 17, 27, 37, 47};
  const std::vector<float> values(indices.begin(), indices.end());
  std::vector<float> expected_grad(50, 0);
  for (size_t i = 0; i < indices.size(); ++i) expected_grad[indices[i]] = i + 1;

  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT32}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    const size_t item_bytes = dtype == DataType::kBFLOAT16 ? 2 : 4;
    for (bool copy : {false, true}) {
      SCOPED_TRACE(copy ? "materialized" : "zero-copy");
      auto root = std::make_shared<Tensor>(Sequence({5, 10})->To(dtype));
      root->RequiresGrad();
      auto nested = root->Slice(1, 1, 10, 2)
                        ->Narrow(0, 1, 4)
                        ->Transpose(0, 1)
                        ->Slice(0, 1, 5, 2);
      ASSERT_EQ(nested->Storage(), root->Storage());
      ASSERT_EQ(nested->StorageOffset(), 13u);
      EXPECT_EQ(nested->Strides(), (std::vector<int64_t>{4, 10}));
      const auto *base = static_cast<const uint8_t *>(root->DataPtr());
      EXPECT_EQ(nested->DataPtr(), base + nested->StorageOffset() * item_bytes);

      StrideFeedback::Reset();
      const auto before = TensorBuffer::AllocationCount();
      std::shared_ptr<Tensor> result;
      if (copy) {
        EXPECT_THROW(nested->View({-1}), std::invalid_argument);
        EXPECT_EQ(TensorBuffer::AllocationCount(), before);
        result = nested->Reshape({-1});
        EXPECT_EQ(TensorBuffer::AllocationCount(), before + 1);
        EXPECT_NE(result->Storage(), root->Storage());
        EXPECT_EQ(result->StorageOffset(), 0u);
        EXPECT_EQ(result->Dims(), (std::vector<int64_t>{8}));
        EXPECT_EQ(result->Strides(), (std::vector<int64_t>{1}));
        const auto events = StrideFeedback::Events();
        ASSERT_EQ(events.size(), 1u);
        EXPECT_EQ(events[0].op, "Contiguous");
        EXPECT_EQ(events[0].reason, "requested_contiguous");
        EXPECT_EQ(events[0].offset, 13u);
        EXPECT_EQ(events[0].materialized_bytes, indices.size() * item_bytes);
      } else {
        auto view = nested->View({2, -1, 2});
        result = nested->Reshape({2, -1, 2});
        EXPECT_EQ(TensorBuffer::AllocationCount(), before);
        EXPECT_TRUE(StrideFeedback::Events().empty());
        for (const auto &alias : {view, result}) {
          EXPECT_EQ(alias->Storage(), root->Storage());
          EXPECT_EQ(alias->StorageOffset(), 13u);
          EXPECT_EQ(alias->DataPtr(), nested->DataPtr());
          EXPECT_EQ(alias->Dims(), (std::vector<int64_t>{2, 2, 2}));
          EXPECT_EQ(alias->Strides(), (std::vector<int64_t>{4, 20, 10}));
        }
      }
      ASSERT_EQ(result->Dtype(), dtype);
      auto actual = std::make_shared<Tensor>(result->To(DataType::kFLOAT32));
      Values(actual, values, 0);
      result->Backward(
          std::make_shared<Tensor>(Sequence(result->Dims(), 1)->To(dtype)));
      ASSERT_NE(root->grad(), nullptr);
      EXPECT_EQ(root->grad()->Dims(), root->Dims());
      EXPECT_EQ(root->grad()->Dtype(), dtype);
      Values(std::make_shared<Tensor>(root->grad()->To(DataType::kFLOAT32)),
             expected_grad, 0);
    }
  }
}

TEST_F(TensorViewModeTest, LegacySliceValidatesAndClipsBeforeDispatch) {
  LayoutConfig::SetLegacyViews(true);
  auto x = Sequence({2, 5})->RequiresGrad();
  EXPECT_THROW(x->Slice(std::vector<int64_t>{0}, {2}, {1}),
               std::invalid_argument);
  EXPECT_THROW(x->Slice(1, 0, 4, 0), std::invalid_argument);
  EXPECT_THROW(x->Slice(1, 0, 4, -1), std::invalid_argument);
  auto clipped = x->Slice({-20, -4}, {20, -1}, {1, 2});
  Values(clipped, {1, 3, 6, 8});
  Values(x->Slice(1, 1, 5, std::numeric_limits<int64_t>::max()), {1, 6});
  auto empty = x->Slice(1, 8, -20);
  ASSERT_EQ(empty->Dims(), (std::vector<int64_t>{2, 0}));
  EXPECT_EQ(empty->Transpose(0, 1)->Dims(), (std::vector<int64_t>{0, 2}));
  empty->Backward(Sequence(empty->Dims()));
  Values(x->grad(), std::vector<float>(10, 0));
}

TEST_F(TensorViewModeTest, LegacyChunkPreservesBFloat16Gradients) {
  LayoutConfig::SetLegacyViews(true);
  auto x = std::make_shared<Tensor>(Sequence({2, 5})->To(DataType::kBFLOAT16));
  x->RequiresGrad();
  auto chunks = x->Chunk(2, 1);
  ASSERT_EQ(chunks.size(), 2u);
  ASSERT_EQ(chunks[0]->Dtype(), DataType::kBFLOAT16);
  ASSERT_EQ(chunks[1]->Dtype(), DataType::kBFLOAT16);
  Values(std::make_shared<Tensor>(chunks[0]->To(DataType::kFLOAT32)),
         {0, 1, 2, 5, 6, 7});
  Values(std::make_shared<Tensor>(chunks[1]->To(DataType::kFLOAT32)),
         {3, 4, 8, 9});
  chunks[1]->Backward(chunks[1]->Detach());
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
  Values(std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)),
         {0, 0, 0, 3, 4, 0, 0, 0, 8, 9});
}

TEST_F(TensorViewModeTest, LegacySplitPreservesUInt8) {
  LayoutConfig::SetLegacyViews(true);
  auto x =
      std::make_shared<Tensor>(Sequence({2, 3}, 250)->To(DataType::kUINT8));
  auto shards = x->Split(2, 1);
  ASSERT_EQ(shards.size(), 2u);
  ASSERT_EQ(shards[0]->Dtype(), DataType::kUINT8);
  ASSERT_EQ(shards[1]->Dtype(), DataType::kUINT8);
  Values(std::make_shared<Tensor>(shards[0]->To(DataType::kFLOAT32)),
         {250, 251, 253, 254});
  Values(std::make_shared<Tensor>(shards[1]->To(DataType::kFLOAT32)),
         {252, 255});
}

TEST_F(TensorViewModeTest, LegacyExpandAccumulatesBFloat16Gradients) {
  LayoutConfig::SetLegacyViews(true);
  auto x =
      std::make_shared<Tensor>(Sequence({2, 1, 2}, 1)->To(DataType::kBFLOAT16));
  x->RequiresGrad();
  auto expanded = x->Expand({2, 3, 2});
  ASSERT_EQ(expanded->Dtype(), DataType::kBFLOAT16);
  Values(std::make_shared<Tensor>(expanded->To(DataType::kFLOAT32)),
         {1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4});
  expanded->Backward(std::make_shared<Tensor>(
      Sequence({2, 3, 2}, 1)->To(DataType::kBFLOAT16)));
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
  Values(std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)),
         {9, 12, 27, 30});
}

TEST_F(TensorViewModeTest, LegacySliceAndTransposePreserveDtype) {
  LayoutConfig::SetLegacyViews(true);
  auto check = []<typename T>(DataType dtype, T first) {
    SCOPED_TRACE(static_cast<int>(dtype));
    std::array<T, 10> values;
    std::iota(values.begin(), values.end(), first);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 5}, dtype,
                                      Device(), /*requires_grad=*/true);
    std::memcpy(x->DataPtr(), values.data(), x->SizeInBytes());
    auto transposed = x->Slice(1, 0, 5, 2)->Transpose(0, 1);
    ASSERT_EQ(transposed->Dtype(), dtype);
    ASSERT_EQ(transposed->Dims(), (std::vector<int64_t>{3, 2}));
    const std::array<T, 6> expected{values[0], values[5], values[2],
                                    values[7], values[4], values[9]};
    EXPECT_EQ(std::memcmp(transposed->DataPtr(), expected.data(),
                          transposed->SizeInBytes()),
              0);

    transposed->Backward(transposed->Detach());
    ASSERT_NE(x->grad(), nullptr);
    ASSERT_EQ(x->grad()->Dtype(), dtype);
    ASSERT_EQ(x->grad()->Dims(), x->Dims());
    const std::array<T, 10> scattered{values[0], 0, values[2], 0, values[4],
                                      values[5], 0, values[7], 0, values[9]};
    EXPECT_EQ(
        std::memcmp(x->grad()->DataPtr(), scattered.data(), x->SizeInBytes()),
        0);
  };
  // Adjacent BF16 bit patterns and integers outside float's exact range.
  check(DataType::kBFLOAT16, uint16_t{0x3f80});
  check(DataType::kINT64, (int64_t{1} << 40) + 1);
}

TEST_F(TensorViewModeTest,
       SingletonAxisBackwardAliasesGradientWithoutAllocation) {
  LayoutConfig::SetLegacyViews(false);
  auto x = Sequence({2, 3, 4})->RequiresGrad();
  for (const auto &view : {x->Unsqueeze(2), x->Expand({1, 1, 2, 3, 4})}) {
    auto upstream = Sequence(view->Dims());
    const auto allocations = TensorBuffer::AllocationCount();
    ASSERT_NE(view->grad_fn(), nullptr);
    auto gradients = view->grad_fn()->Backward({upstream});
    ASSERT_EQ(gradients.size(), 1u);
    ASSERT_NE(gradients[0], nullptr);
    EXPECT_EQ(TensorBuffer::AllocationCount(), allocations);
    EXPECT_EQ(gradients[0]->Storage(), upstream->Storage());
    EXPECT_EQ(gradients[0]->StorageOffset(), upstream->StorageOffset());
    EXPECT_EQ(gradients[0]->Dims(), x->Dims());
    EXPECT_EQ(gradients[0]->Strides(), x->Strides());
  }
}
TEST(TensorLayout, InvalidLayouts) {
  auto x = Sequence({2, 3});
  EXPECT_THROW(x->Slice(0, 0, 2, 0), std::invalid_argument);
  EXPECT_THROW(x->Slice(0, 0, 2, -1), std::invalid_argument);
  EXPECT_THROW(x->Permute({0, 0}), std::invalid_argument);
  EXPECT_THROW(x->Permute({0, 2}), std::out_of_range);
  EXPECT_THROW(x->Narrow(0, 1, 2), std::out_of_range);
  EXPECT_THROW(x->Expand({2, 4}), std::invalid_argument);
  EXPECT_THROW(
      TensorAccess::Alias(*x, {2, 3}, {3, 1}, RelativeElementOffset{1}),
      std::out_of_range);
  EXPECT_THROW(TensorAccess::Alias(*x, {2, 2}, {1, 1}), std::invalid_argument);
  EXPECT_THROW(Sequence({std::numeric_limits<int64_t>::max(), 2}),
               std::overflow_error);
}
TEST(TensorLayout, ByteOffsetChecksAlignmentAndOverflow) {
  auto x = Sequence({2, 3});
  EXPECT_THROW(Tensor(*x, 1, std::vector<int64_t>{1}), std::out_of_range);
  EXPECT_THROW(Tensor(*x, std::numeric_limits<size_t>::max() - 3,
                      std::vector<int64_t>{1}),
               std::out_of_range);
  EXPECT_THROW(x->SetData(*x, std::numeric_limits<size_t>::max() - 3),
               std::out_of_range);
  auto broadcast = Sequence({1})->Expand({std::numeric_limits<int64_t>::max()});
  EXPECT_THROW(broadcast->SizeInBytes(), std::overflow_error);
}
TEST(TensorLayout, ByteOffsetsRespectForkedVersionDomains) {
  LegacyViewsGuard views(false);
  auto root = Sequence({8});
  Tensor view(*root, sizeof(float), {2});
  auto forked = view.Detach();
  TensorAccess::ForkVersionDomain(*forked);
  Tensor target({2}, DataType::kFLOAT32);
  const auto beyond = forked->SizeInBytes() + sizeof(float);
  EXPECT_THROW(Tensor(*forked, beyond, {2}), std::out_of_range);
  EXPECT_THROW(target.SetData(*forked, beyond), std::out_of_range);
  EXPECT_THROW(Tensor(*forked, sizeof(float), {2}), std::out_of_range);
  EXPECT_THROW(target.SetData(*forked, sizeof(float)), std::out_of_range);
  EXPECT_NO_THROW(Tensor(*forked, sizeof(float), {1}));
  EXPECT_NO_THROW(target.SetData(*forked, 0));

  EXPECT_THROW(TensorAccess::Alias(*forked, {2}, {1}, RelativeElementOffset{1}),
               std::out_of_range);
  EXPECT_THROW(TensorAccess::Alias(*forked, {2}, {3}), std::out_of_range);
  auto empty_alias =
      TensorAccess::Alias(*forked, {0}, {1}, RelativeElementOffset{3});
  EXPECT_EQ(empty_alias->DataPtr(), nullptr);
  EXPECT_THROW(TensorAccess::Alias(*empty_alias, {1}, {1}), std::out_of_range);
  auto sub = TensorAccess::Alias(*forked, {1}, {1}, RelativeElementOffset{1});
  EXPECT_EQ(sub->Storage(), root->Storage());
  Values(sub, {2});
  auto end = forked->Narrow(0, forked->Dims()[0], 0);
  EXPECT_EQ(end->NumElements(), 0u);
  EXPECT_EQ(end->StorageOffset(), 3u);
  EXPECT_THROW(TensorAccess::Alias(*end, {1}, {1}), std::out_of_range);
  Tensor view4(*root, sizeof(float), {4});
  auto forked4 = view4.Detach();
  TensorAccess::ForkVersionDomain(*forked4);
  auto stepped = forked4->Slice(0, 0, 4, 2);
  auto tail = stepped->Narrow(0, 2, 0);
  EXPECT_EQ(tail->NumElements(), 0u);
  EXPECT_EQ(tail->StorageOffset(), forked4->StorageOffset() + 4u);
  EXPECT_THROW(TensorAccess::Alias(*tail, {1}, {1}), std::out_of_range);
  auto parts = stepped->Split({2, 0}, 0);
  ASSERT_EQ(parts.size(), 2u);
  Values(parts[0], {1, 3});
  EXPECT_EQ(parts[1]->NumElements(), 0u);
  auto strided = TensorAccess::Alias(*root, {2}, {2});
  EXPECT_THROW(TensorAccess::ForkVersionDomain(*strided),
               std::invalid_argument);

  Tensor alias(view, beyond, {2});
  target.SetData(view, beyond);
  EXPECT_EQ(alias.StorageOffset(), 4u);
  EXPECT_EQ(target.StorageOffset(), 4u);
  EXPECT_EQ(target.Storage(), root->Storage());
}

TEST(TensorLayout, EmptyViewsPreserveLogicalOffsetsWithoutAddressingStorage) {
  auto x = Sequence({2, 3})->RequiresGrad();
  // torch.arange(6).reshape(2,3)[2:,1:] has no elements at offset 7.
  auto empty = x->Slice(0, 2, 2)->Narrow(1, 1, 2);
  ASSERT_EQ(empty->NumElements(), 0);
  EXPECT_EQ(empty->StorageOffset(), 7u);
  EXPECT_EQ(empty->Storage(), x->Storage());
  EXPECT_EQ(empty->DataPtr(), nullptr);
  EXPECT_EQ(static_cast<const Tensor &>(*empty).DataPtr(), nullptr);
  EXPECT_EQ(empty->Detach()->StorageOffset(), 7u);
  EXPECT_EQ(empty->Contiguous()->StorageOffset(), 7u);
  auto pieces = empty->Split({1, 1}, 1);
  ASSERT_EQ(pieces.size(), 2u);
  EXPECT_EQ(pieces[1]->StorageOffset(), 8u);
  EXPECT_EQ(pieces[1]->Storage(), x->Storage());
  EXPECT_THROW(TensorAccess::Alias(*empty, {1}, {1}), std::out_of_range);
  EXPECT_THROW(Tensor(*empty, 0, {1}), std::out_of_range);
  EXPECT_THROW(x->SetData(*empty, 0), std::out_of_range);
  auto seed = std::make_shared<Tensor>(empty->Dims(), x->Dtype());
  empty->Backward(seed);
  Values(x->grad(), {0, 0, 0, 0, 0, 0});
  auto zero = Sequence({0, 2})->Narrow(1, 1, 1);
  EXPECT_EQ(zero->StorageOffset(), 1u);
  EXPECT_EQ(zero->DataPtr(), nullptr);
  const auto &dispatcher = Dispatcher::Instance();
  auto reshaped = dispatcher.Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "NoOpForward"}, zero,
      std::vector<int64_t>{2, 0});
  EXPECT_EQ(reshaped->Storage(), zero->Storage());
  EXPECT_EQ(reshaped->StorageOffset(), 1u);
  EXPECT_EQ(reshaped->Strides(), (std::vector<int64_t>{1, 1}));
  auto restored = dispatcher.Call<std::shared_ptr<Tensor>>(
      {Device::DeviceType::kCPU, "NoOpBackward"}, zero->Dims(), reshaped);
  EXPECT_EQ(restored->Dims(), zero->Dims());
  EXPECT_EQ(restored->StorageOffset(), 1u);
}

TEST(TensorLayout, EmptySliceClampsOffsetsWithoutSignedOverflow) {
  auto empty = TensorAccess::Alias(*Sequence({0, 2}), {0, 2},
                                   {0, std::numeric_limits<int64_t>::max()});
  auto view = empty->Slice(1, 2, 2);
  EXPECT_EQ(view->NumElements(), 0);
  EXPECT_EQ(view->StorageOffset(), 0);
  EXPECT_EQ(view->Storage(), empty->Storage());

  auto expanded = Sequence({0, 1, 4})->Expand({0, 1LL << 62, 4});
  auto slice = expanded->Slice(1, 1, 3);
  EXPECT_EQ(slice->Dims(), (std::vector<int64_t>{0, 2, 4}));
  EXPECT_EQ(slice->Storage(), expanded->Storage());
  EXPECT_EQ(slice->DataPtr(), nullptr);
}
TEST(TensorLayout, DetachAndIdentityToPreserveLayout) {
  auto x = Sequence({3, 4})->Narrow(1, 1, 2)->Transpose(0, 1);
  auto detached = x->Detach();
  EXPECT_EQ(detached->Storage(), x->Storage());
  EXPECT_EQ(detached->Strides(), x->Strides());
  EXPECT_EQ(detached->StorageOffset(), 1);
  auto same = x->To(x->GetDevice());
  EXPECT_EQ(same.Strides(), x->Strides());
  EXPECT_EQ(same.Storage(), x->Storage());
  Values(detached, {1, 5, 9, 2, 6, 10});
}
TEST(TensorLayout, OverlappingCopyUsesSnapshot) {
  auto x = Sequence({6});
  x->Narrow(0, 1, 5)->CopyFrom(*x->Narrow(0, 0, 5));
  Values(x, {0, 0, 1, 2, 3, 4});
  auto square = Sequence({3, 3});
  square->CopyFrom(*square->Transpose(0, 1));
  Values(square, {0, 3, 6, 1, 4, 7, 2, 5, 8});
}
TEST(TensorLayout, ExpandBroadcastAndSafeFill) {
  auto x = Sequence({1, 3}, 1);
  auto expanded = x->Expand({4, 3});
  EXPECT_EQ(expanded->Strides(), (std::vector<int64_t>{0, 1}));
  EXPECT_TRUE(expanded->HasInternalOverlap());
  EXPECT_THROW(expanded->CopyFrom(*Sequence({4, 3})), std::runtime_error);
  expanded->Fill(2);
  Values(x, {2, 2, 2});
  Values(expanded->Mul(expanded), std::vector<float>(12, 4));
}
TEST(TensorLayout, ExpandGradientAccumulates) {
  auto x = Sequence({1, 3}, 1)->RequiresGrad();
  SumAll(x->Expand({4, 3})->Pow(2))->Backward();
  Values(x->grad(), {8, 16, 24});
}
TEST(TensorLayout, ContiguousLeafBackwardAccumulatesIndependentGradient) {
  auto scalar = Sequence({}, 3)->RequiresGrad();
  scalar->Contiguous()->Backward();
  Values(scalar->grad(), {1});
  scalar->Backward();
  Values(scalar->grad(), {2});
  auto leaf = Sequence({2, 3})->RequiresGrad();
  auto upstream = Sequence({1, 3}, 1)->Expand({2, 3});
  leaf->Contiguous()->Backward(upstream);
  ASSERT_NE(leaf->grad(), nullptr);
  EXPECT_NE(leaf->grad()->Storage(), upstream->Storage());
  EXPECT_TRUE(leaf->grad()->IsContiguous());
  upstream->Fill(10);
  Values(leaf->grad(), {1, 2, 3, 1, 2, 3});
  leaf->Backward(upstream);
  Values(leaf->grad(), {11, 12, 13, 11, 12, 13});
}
TEST(TensorLayout, NonDifferentiableOutputCanBecomeIndependentLeaf) {
  auto x = Sequence({2, 3, 4})->RequiresGrad();
  auto outputs = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {x, Sequence({4}, 1), Sequence({4})});
  auto mean = outputs[1]->RequiresGrad();
  ASSERT_TRUE(mean->is_leaf());
  ASSERT_EQ(mean->output_idx(), 1);
  mean->Backward(Sequence({2, 3}, 1));
  Values(mean->grad(), {1, 2, 3, 4, 5, 6});
  mean->ZeroGrad();
  SumAll(mean->Mul(2))->Backward();
  Values(mean->grad(), {2, 2, 2, 2, 2, 2});
  EXPECT_EQ(x->grad(), nullptr);
}
TEST(TensorLayout, NestedViewsBackwardAndCopyBackward) {
  auto x = Sequence({3, 4})->RequiresGrad();
  auto y = x->Slice(1, 0, 4, 2)->Transpose(0, 1)->Reshape({6})->Pow(2);
  SumAll(y)->Backward();
  Values(x->grad(), {0, 0, 4, 0, 8, 0, 12, 0, 16, 0, 20, 0});
}
TEST(TensorLayout, UnusedSplitOutputsDoNotBlockBackward) {
  auto x = Sequence({6}, 1)->RequiresGrad();
  auto intermediate = x->Mul(2);
  auto pieces = intermediate->Split(2);
  SumAll(pieces[1])->Backward();
  Values(x->grad(), {0, 0, 2, 2, 0, 0});
}
TEST(TensorLayout, IntegerSplitAndChunkShareOneBackwardAllocation) {
  auto input = Sequence({2, 13})->RequiresGrad();
  for (bool chunk : {false, true}) {
    const auto before = TensorBuffer::AllocationCount();
    auto parts = chunk ? input->Chunk(5, -1) : input->Split(3, -1);
    ASSERT_EQ(parts.size(), 5u);
    EXPECT_EQ(TensorBuffer::AllocationCount(), before);
    ASSERT_TRUE(parts[0]->grad_fn());
    EXPECT_EQ(parts[0]->grad_fn()->type(), "LayoutSplit");
    std::vector<std::shared_ptr<Tensor>> upstream;
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto &part = parts[i];
      EXPECT_EQ(part->Storage(), input->Storage());
      EXPECT_EQ(part->Dims()[1], i == 4 ? 1 : 3);
      EXPECT_EQ(part->grad_fn(), parts[0]->grad_fn());
      auto grad = Sequence(part->Dims());
      grad->Fill(static_cast<float>(i + 1));
      upstream.push_back(i == 2 ? nullptr : grad);
    }
    const auto before_backward = TensorBuffer::AllocationCount();
    auto grads = parts[0]->grad_fn()->Backward(upstream);
    EXPECT_EQ(TensorBuffer::AllocationCount(), before_backward + 1);
    ASSERT_EQ(grads.size(), 1u);
    Values(grads[0], {1, 1, 1, 2, 2, 2, 0, 0, 0, 4, 4, 4, 5,
                      1, 1, 1, 2, 2, 2, 0, 0, 0, 4, 4, 4, 5});
  }
  auto parts = input->Chunk(20, 1);
  ASSERT_EQ(parts.size(), 13u);
  for (const auto &part : parts) EXPECT_EQ(part->Dims()[1], 1);
}

TEST(TensorLayout, EmptySplitAndChunkPreserveArityAndBackwardShape) {
  auto input = Sequence({3, 0})->RequiresGrad();
  for (bool chunk : {false, true}) {
    auto parts = chunk ? input->Chunk(5, 1) : input->Split(2, 1);
    ASSERT_EQ(parts.size(), chunk ? 5u : 1u);
    std::vector<std::shared_ptr<Tensor>> upstream(parts.size());
    upstream.back() = Sequence({3, 0});
    for (const auto &part : parts) {
      EXPECT_EQ(part->Storage(), input->Storage());
      EXPECT_EQ(part->grad_fn(), parts[0]->grad_fn());
    }
    const auto allocations = TensorBuffer::AllocationCount();
    auto grads = parts.back()->grad_fn()->Backward(upstream);
    EXPECT_EQ(TensorBuffer::AllocationCount(), allocations + 1);
    ASSERT_EQ(grads.size(), 1u);
    EXPECT_EQ(grads[0]->Dims(), input->Dims());
  }
}

TEST(TensorLayout, SplitBranchesAccumulateOnce) {
  auto x = Sequence({6}, 1)->RequiresGrad();
  auto pieces = x->Mul(2)->Chunk(3);
  SumAll(pieces[0]->Add(pieces[2]))->Backward();
  Values(x->grad(), {2, 2, 0, 0, 2, 2});
}
TEST(TensorLayout, SavedAliasVersionDetectsMutation) {
  auto x = Sequence({2, 3}, 1)->RequiresGrad();
  auto loss = SumAll(x->Transpose(0, 1)->Pow(2));
  {
    autograd::NoGradGuard no_grad;
    x->Narrow(0, 0, 1)->Fill(0);
  }
  EXPECT_THROW(loss->Backward(), std::runtime_error);
}
TEST(TensorLayout, GradModeRejectsInPlaceFillAndCopyFromOnNonLeafView) {
  test::StrideFeedbackGuard guard;
  LayoutConfig::SetLegacyViews(false);
  auto x = Sequence({2}, 1)->RequiresGrad();
  auto y = x->Mul(2.f);
  ASSERT_TRUE(x->is_leaf());
  ASSERT_TRUE(y->requires_grad());
  ASSERT_FALSE(y->is_leaf());
  const auto x_version = x->Version();
  const auto y_version = y->Version();
  auto replacement = Sequence({1}, 5);
  auto full_replacement = Sequence({2}, 5);
  auto leaf_view = x->Narrow(0, 0, 1);
  auto empty = y->Narrow(0, 0, 0);
  ASSERT_TRUE(leaf_view->requires_grad());
  ASSERT_FALSE(leaf_view->is_leaf());
  ASSERT_TRUE(empty->requires_grad());
  ASSERT_FALSE(empty->is_leaf());

  EXPECT_THROW(y->Narrow(0, 0, 1)->Fill(0.f), std::runtime_error);
  EXPECT_THROW(y->Fill(0.f), std::runtime_error);
  EXPECT_THROW(y->Narrow(0, 0, 1)->CopyFrom(*replacement), std::runtime_error);
  EXPECT_THROW(y->CopyFrom(*full_replacement), std::runtime_error);
  EXPECT_THROW(leaf_view->Fill(0.f), std::runtime_error);
  EXPECT_THROW(leaf_view->CopyFrom(*replacement), std::runtime_error);
  EXPECT_THROW(y->CopyFrom(*y), std::runtime_error);
  EXPECT_THROW(empty->Fill(0.f), std::runtime_error);
  EXPECT_THROW(empty->CopyFrom(*Sequence({0})), std::runtime_error);

  // A missing guard may already have changed both tensors.
  if (HasFailure()) return;
  EXPECT_EQ(x->Version(), x_version);
  EXPECT_EQ(y->Version(), y_version);
  Values(x, {1, 2});
  Values(y, {2, 4});
  y->Sum(0)->Backward();
  Values(x->grad(), {2, 2});
  optimizers::SGD({x}, 0.1f).Step();
  Values(x, {0.8f, 1.8f});
}
}  // namespace
}  // namespace infini_train
