#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
using Shape = std::vector<int64_t>;
using Ptr = std::shared_ptr<Tensor>;

class StridedViewTest : public InfiniTrainTest {
 protected:
  Ptr Make(const Shape &dims, const std::vector<float> &values,
           bool grad = false) {
    auto out =
        std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice(), grad);
    EXPECT_EQ(out->NumElements(), values.size());
    if (out->NumElements() == values.size() && !values.empty()) {
      Tensor host(values.data(), dims, DataType::kFLOAT32);
      out->CopyFrom(host);
    }
    return out;
  }

  Ptr Range(const Shape &dims, bool grad = false) {
    std::vector<float> data(layout::Numel(dims));
    std::iota(data.begin(), data.end(), 1.0f);
    return Make(dims, data, grad);
  }

  Ptr Ones(const Shape &dims) {
    auto out = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
    out->Fill(1.0f);
    return out;
  }
};

TEST_P(StridedViewTest, SlicePermuteAndDetachPreserveStorage) {
  auto base = Range({2, 3, 4});
  auto view = base->Slice(-1, 1, 4, 2)->Permute({1, 0, -1});
  EXPECT_EQ(view->Dims(), (Shape{3, 2, 2}));
  EXPECT_EQ(view->Strides(), (Shape{4, 12, 2}));
  EXPECT_EQ(view->StorageOffset(), 1u);
  EXPECT_EQ(view->StorageSizeInBytes(), base->SizeInBytes());
  EXPECT_TRUE(view->SharesStorage(*base));
  EXPECT_FALSE(view->IsContiguous());
  auto same_device = view->To(GetDevice());
  EXPECT_TRUE(same_device.SharesStorage(*base));
  EXPECT_EQ(same_device.Strides(), view->Strides());
  auto detached = view->Detach();
  EXPECT_TRUE(detached->SharesStorage(*base));
  EXPECT_EQ(detached->Strides(), view->Strides());
  EXPECT_EQ(detached->DataPtr(), view->DataPtr());
  EXPECT_FALSE(detached->requires_grad());
  base.reset();
  ExpectTensorFloatEqual(detached,
                         {2, 4, 14, 16, 6, 8, 18, 20, 10, 12, 22, 24});
}

TEST_P(StridedViewTest, ViewNeverSilentlyCopies) {
  auto input = Range({2, 6});
  auto gap = input->Narrow(1, 1, 4);
  auto split = gap->View({2, 2, -1});
  EXPECT_EQ(split->Strides(), (Shape{6, 2, 1}));
  EXPECT_TRUE(split->SharesStorage(*input));
  EXPECT_THROW(gap->View({8}), std::invalid_argument);
  auto packed = gap->Reshape({8});
  EXPECT_FALSE(packed->SharesStorage(*input));
  EXPECT_TRUE(packed->IsContiguous());
  ExpectTensorFloatEqual(packed, {2, 3, 4, 5, 8, 9, 10, 11});
  auto stepped = input->Slice(-1, 0, 6, 2)->View({6});
  EXPECT_EQ(stepped->Strides(), (Shape{2}));
  EXPECT_TRUE(stepped->SharesStorage(*input));
  EXPECT_EQ(input->Contiguous().get(), input.get());
  auto dense = stepped->Contiguous();
  EXPECT_FALSE(dense->SharesStorage(*input));
  ExpectTensorFloatEqual(dense, {1, 3, 5, 7, 9, 11});
}

TEST_P(StridedViewTest, ViewKeepsThePitchOfTrailingSingletons) {
  auto x = Range({6, 6}, true);
  auto y = x->Narrow(0, 5, 1)->Slice(1, 0, 6, 2)->Transpose(0, 1);
  ASSERT_EQ(y->Strides(), (Shape{2, 6}));
  auto z = y->View({3, 1, 1});
  EXPECT_EQ(z->Strides(), (Shape{2, 6, 6}));
  EXPECT_EQ(z->StorageOffset(), 30u);
  EXPECT_TRUE(z->SharesStorage(*x));
  ExpectTensorFloatEqual(z, {31, 33, 35});
  EXPECT_EQ(y->Reshape({1, 3, 1})->Strides(), (Shape{6, 2, 6}));
  EXPECT_EQ(y->View({3})->Strides(), (Shape{2}));
  z->Backward(Range({3, 1, 1}));
  std::vector<float> expected(36);
  expected[30] = 1;
  expected[32] = 2;
  expected[34] = 3;
  ExpectTensorFloatEqual(x->grad(), expected);
}

TEST_P(StridedViewTest, ViewCanonicalizesUnusedPitchAndKeepsEmptyIdentity) {
  auto x = Range({3, 6});
  auto y = x->Slice(1, 0, 1, 4)->Narrow(0, 1, 1);
  ASSERT_EQ(y->Strides(), (Shape{6, 4}));
  EXPECT_EQ(y->View({1, 1})->Strides(), (Shape{4, 4}));
  EXPECT_EQ(y->View({1, 1, 1})->Strides(), (Shape{4, 4, 4}));
  EXPECT_TRUE(y->View({})->Strides().empty());
  EXPECT_EQ(y->View({})->View({1})->Strides(), (Shape{1}));
  auto empty = x->Narrow(0, 2, 0)->Transpose(0, 1);
  EXPECT_EQ(empty->View({6, 0})->Strides(), empty->Strides());
  EXPECT_EQ(empty->View({2, 0, 3})->Strides(), (Shape{3, 3, 1}));
}

TEST_P(StridedViewTest, SingletonAxesAndOffsetDenseSubranges) {
  auto x = Range({2, 3, 4});
  auto row = x->Narrow(0, -1, 1)->Transpose(0, 1);
  EXPECT_TRUE(row->IsContiguous());
  EXPECT_EQ(row->StorageOffset(), 12u);
  EXPECT_TRUE(row->Flatten()->SharesStorage(*x));
  auto y = x->Transpose(-1, -2)->Unsqueeze(-2)->Squeeze(-2);
  EXPECT_EQ(y->Strides(), (Shape{12, 1, 4}));
  EXPECT_TRUE(y->SharesStorage(*x));
  EXPECT_FALSE(y->Flatten(1)->SharesStorage(*x));
}

TEST_P(StridedViewTest, WriteThroughGapsAndOverlappingSource) {
  auto base = Range({2, 4});
  auto even = base->Slice(-1, 0, 4, 2);
  even->Fill(-1.0f);
  ExpectTensorFloatEqual(base, {-1, 2, -1, 4, -1, 6, -1, 8});
  even->CopyFrom(base->Slice(-1, 1, 4, 2)->Transpose(0, 1));
  ExpectTensorFloatEqual(base, {2, 2, 6, 4, 4, 6, 8, 8});
  auto line = Range({6});
  line->Narrow(0, 1, 5)->CopyFrom(line->Narrow(0, 0, 5));
  ExpectTensorFloatEqual(line, {1, 1, 2, 3, 4, 5});
}

TEST_P(StridedViewTest, InitConstantsRespectStorageLayout) {
  auto single = Make({1}, {7.0f});
  auto broadcast = single->Expand({4});
  ASSERT_TRUE(broadcast->HasInternalOverlap());
  EXPECT_EQ(nn::init::Zeros(broadcast).get(), broadcast.get());
  ExpectTensorFloatEqual(single, 0.0f);
  EXPECT_EQ(nn::init::Ones(broadcast).get(), broadcast.get());
  ExpectTensorFloatEqual(single, 1.0f);

  auto base = Range({2, 5});
  auto view = base->Slice(1, 1, 5, 2)->Transpose(0, 1);
  auto version = base->StorageVersion();
  EXPECT_EQ(nn::init::Zeros(view).get(), view.get());
  EXPECT_GT(base->StorageVersion(), version);
  ExpectTensorFloatEqual(base, {1, 0, 3, 0, 5, 6, 0, 8, 0, 10});

  auto expanded = view->Unsqueeze(0)->Expand({3, 2, 2});
  ASSERT_TRUE(expanded->HasInternalOverlap());
  version = base->StorageVersion();
  EXPECT_EQ(nn::init::Ones(expanded).get(), expanded.get());
  EXPECT_GT(base->StorageVersion(), version);
  ExpectTensorFloatEqual(base, {1, 1, 3, 1, 5, 6, 1, 8, 1, 10});
}

TEST_P(StridedViewTest, InitRandomRespectsLogicalOrder) {
  auto base = Range({2, 5});
  auto view = base->Slice(1, 1, 5, 2)->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());
  ASSERT_FALSE(view->HasInternalOverlap());
  const auto version = base->StorageVersion();
  const std::mt19937 seed(123);
  auto expected_engine = seed;
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const float n0 = normal(expected_engine), n1 = normal(expected_engine);
  const float n2 = normal(expected_engine), n3 = normal(expected_engine);
  EXPECT_EQ(nn::init::Normal(view, 0.0f, 1.0f, seed).get(), view.get());
  EXPECT_GT(base->StorageVersion(), version);
  ExpectTensorFloatEqual(base, {1, n0, 3, n2, 5, 6, n1, 8, n3, 10});

  auto contiguous = base->Narrow(0, 1, 1);
  ASSERT_TRUE(contiguous->IsContiguous());
  std::uniform_real_distribution<float> uniform(-2.0f, 3.0f);
  std::vector<float> expected{1, n0, 3, n2, 5};
  expected_engine = seed;
  for (int i = 0; i < 5; ++i) {
    expected.push_back(uniform(expected_engine));
  }
  EXPECT_EQ(nn::init::Uniform(contiguous, -2.0f, 3.0f, seed).get(),
            contiguous.get());
  ExpectTensorFloatEqual(base, expected);
}

TEST_P(StridedViewTest, InitRandomHonorsStrictFallback) {
  auto base = Range({2, 3});
  auto view = base->Transpose(0, 1);
  const auto version = base->StorageVersion();
  std::vector<layout::Event> events;
  {
    layout::Scope strict(
        {.feedback = [&](const auto &event) { events.push_back(event); },
         .reject_fallback = true});
    EXPECT_THROW(view->Uniform(0.0f, 1.0f), std::runtime_error);
    EXPECT_THROW(nn::init::Normal(view), std::runtime_error);
  }
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0].op, "Uniform");
  EXPECT_EQ(events[1].op, "Normal");
  for (const auto &event : events) {
    EXPECT_EQ(event.path, layout::Path::kFallback);
    EXPECT_EQ(event.strides, view->Strides());
  }
  EXPECT_EQ(base->StorageVersion(), version);
  ExpectTensorFloatEqual(base, {1, 2, 3, 4, 5, 6});
}

TEST_P(StridedViewTest, InitUniformWritesOnceOnCurrentStream) {
  const auto device = GetDevice();
  auto *impl = core::GetDeviceGuardImpl(device.type());
  std::unique_ptr<core::Stream> stream;
  std::optional<core::StreamGuard> guard;
  if (device.IsCUDA()) {
    stream.reset(impl->CreateStream(device));
    ASSERT_NE(stream, nullptr);
    guard.emplace(device, stream.get());
  }

  auto base = std::make_shared<Tensor>(Shape{2, 5}, DataType::kFLOAT32, device);
  base->Fill(-7.0f);
  auto view = base->Slice(1, 1, 5, 2)->Transpose(0, 1);
  const auto version = base->StorageVersion();
  std::mt19937 seed(123);
  EXPECT_EQ(view->Uniform(-2.0f, 3.0f, seed).get(), view.get());
  EXPECT_EQ(base->StorageVersion(), version + 1);
  auto host = base->To(Device());
  if (stream) {
    impl->SynchronizeStream(stream.get());
  }
  std::uniform_real_distribution<float> uniform(-2.0f, 3.0f);
  const float n0 = uniform(seed), n1 = uniform(seed);
  const float n2 = uniform(seed), n3 = uniform(seed);
  const std::vector<float> expected{-7, n0, -7, n2, -7, -7, n1, -7, n3, -7};
  ASSERT_EQ(host.NumElements(), expected.size());
  const auto *actual = static_cast<const float *>(host.DataPtr());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(actual[i], expected[i]) << "index " << i;
  }
}

TEST_P(StridedViewTest, InitRandomRejectsInvalidWrites) {
  auto backing = Range({1, 3});
  auto expanded = backing->Expand({2, 3});
  const auto version = backing->StorageVersion();
  EXPECT_THROW(nn::init::Normal(expanded), std::invalid_argument);
  EXPECT_THROW(nn::init::Uniform(expanded), std::invalid_argument);
  EXPECT_EQ(backing->StorageVersion(), version);
  ExpectTensorFloatEqual(backing, {1, 2, 3});

  auto bf16 =
      std::make_shared<Tensor>(Shape{2, 3}, DataType::kBFLOAT16, GetDevice());
  const auto bf16_version = bf16->StorageVersion();
  EXPECT_THROW(nn::init::Normal(bf16), std::invalid_argument);
  EXPECT_THROW(nn::init::Uniform(bf16), std::invalid_argument);
  EXPECT_THROW(bf16->Uniform(0.0f, 1.0f), std::invalid_argument);
  EXPECT_EQ(bf16->StorageVersion(), bf16_version);

  auto empty = backing->Narrow(0, 0, 0);
  EXPECT_EQ(nn::init::Normal(empty).get(), empty.get());
  EXPECT_EQ(nn::init::Uniform(empty).get(), empty.get());
  EXPECT_EQ(backing->StorageVersion(), version);
}

TEST_P(StridedViewTest, BroadcastOverlapAndGradientReduction) {
  auto source = Range({1, 3}, true);
  auto expanded = source->Expand({2, 4, -1});
  EXPECT_TRUE(expanded->SharesStorage(*source));
  EXPECT_TRUE(expanded->HasInternalOverlap());
  EXPECT_EQ(expanded->Strides(), (Shape{0, 0, 1}));
  EXPECT_THROW(expanded->CopyFrom(Ones({2, 4, 3})), std::invalid_argument);
  auto y = expanded->Mul(expanded);
  y->Backward(Ones(y->Dims()));
  ExpectTensorFloatEqual(source->grad(), {16, 32, 48});
  expanded->Fill(9.0f);
  ExpectTensorFloatEqual(source, 9.0f);
}

TEST_P(StridedViewTest, BackpropThroughCopyAndSteppedSlice) {
  auto x = Range({2, 5}, true);
  auto y = x->Slice(1, 1, 5, 2)->Transpose(0, 1)->Reshape({4});
  ExpectTensorFloatEqual(y, {2, 7, 4, 9});
  auto seed = Range({4});
  y->Backward(seed);
  ExpectTensorFloatEqual(x->grad(), {0, 1, 0, 3, 0, 0, 2, 0, 4, 0});
  ExpectTensorFloatEqual(seed, {1, 2, 3, 4});
}

TEST_P(StridedViewTest, ChunkRemainderAndUnusedOutputs) {
  auto x = Range({2, 5}, true);
  auto parts = x->Chunk(3, -1);
  ASSERT_EQ(parts.size(), 3u);
  EXPECT_EQ(parts.back()->Dims(), (Shape{2, 1}));
  for (const auto &part : parts) {
    EXPECT_TRUE(part->SharesStorage(*x));
  }
  parts[1]->Backward(Ones({2, 2}));
  ExpectTensorFloatEqual(x->grad(), {0, 0, 1, 1, 0, 0, 0, 1, 1, 0});
}

TEST_P(StridedViewTest, SplitBranchesAccumulateOnce) {
  auto x = Range({2, 6}, true);
  auto parts = x->Transpose(0, 1)->Split(2, 0);
  ASSERT_EQ(parts.size(), 3u);
  auto y = parts[0]->Mul(2.0f)->Add(parts[2]);
  y->Backward(Ones(y->Dims()));
  ExpectTensorFloatEqual(x->grad(), {2, 2, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1});
}

TEST_P(StridedViewTest, NonContiguousUnaryBinaryAndCast) {
  auto base = Range({2, 4}, true);
  auto x = base->Slice(-1, 0, 4, 2)->Transpose(0, 1);
  auto y = x->Pow(2)->Add(x->Mul(-1.0f));
  ExpectTensorFloatEqual(y, {0, 20, 6, 42});
  y->Backward(Ones({2, 2}));
  ExpectTensorFloatEqual(base->grad(), {1, 0, 5, 0, 9, 0, 13, 0});
  auto as_int = std::make_shared<Tensor>(x->To(DataType::kINT64));
  auto as_float = std::make_shared<Tensor>(as_int->To(DataType::kFLOAT32));
  ExpectTensorFloatEqual(as_float, {1, 5, 3, 7});
}

TEST_P(StridedViewTest, BothOperandsBroadcastFromViews) {
  auto a = Range({2, 2}, true);
  auto b = Range({1, 6}, true);
  auto y = a->Narrow(1, 1, 1)->Mul(b->Slice(1, 0, 6, 2));
  EXPECT_EQ(y->Dims(), (Shape{2, 3}));
  ExpectTensorFloatEqual(y, {2, 6, 10, 4, 12, 20});
  y->Backward(Ones({2, 3}));
  ExpectTensorFloatEqual(a->grad(), {0, 9, 0, 9});
  ExpectTensorFloatEqual(b->grad(), {6, 0, 6, 0, 6, 0});
}

TEST_P(StridedViewTest, PitchedMatmulTransposeAndBackward) {
  auto lhs = Range({2, 4}, true);
  auto rhs = Range({2, 3}, true);
  auto y = lhs->Narrow(1, 1, 3)->Matmul(rhs->Transpose(-1, -2));
  ExpectTensorFloatEqual(y, {20, 47, 44, 107});
  y->Backward(Ones({2, 2}));
  ExpectTensorFloatEqual(lhs->grad(), {0, 5, 7, 9, 0, 5, 7, 9});
  ExpectTensorFloatEqual(rhs->grad(), {8, 10, 12, 8, 10, 12});
}

TEST_P(StridedViewTest, InterleavedHeadBatchesWithExpandedKey) {
  auto x = Range({2, 2, 2, 2}, true);
  auto key = Range({2, 1, 1, 2}, true);
  auto q = x->Transpose(1, 2);
  auto k = key->Expand({2, 2, 1, 2})->Transpose(-1, -2);
  std::vector<layout::Event> events;
  layout::Scope scope(
      {.feedback = [&](const auto &e) { events.push_back(e); }});
  auto y = q->Matmul(k);
  ExpectTensorFloatEqual(y, {5, 17, 11, 23, 67, 95, 81, 109});
  for (const auto &event : events) {
    EXPECT_NE(event.path, layout::Path::kFallback);
  }
  y->Backward(Ones(y->Dims()));
  ExpectTensorFloatEqual(key->grad(), {16, 20, 48, 52});
  ExpectTensorFloatEqual(x->grad(),
                         {1, 2, 1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4, 3, 4});
}

TEST_P(StridedViewTest,
       GroupedProjectionWritesDisjointChannelsAndBackpropagates) {
  // Use odd dimensions, a nonzero V storage offset, gaps between KV blocks
  // and a different upstream weight at every position.
  using Product = autograd::Matmul;
  constexpr int kBatch = 2, kKV = 2, kGroups = 3, kTokens = 3, kWidth = 5,
                kInner = 4, kHeads = kKV * kGroups;
  auto a = Range({kBatch, kKV, kGroups, kTokens, kInner}, true);
  auto original = Range({kBatch, kInner, kKV + 2, kWidth}, true);
  auto v = original->Narrow(2, 1, kKV)->Transpose(1, 2)->Unsqueeze(2)->Expand(
      {kBatch, kKV, kGroups, kInner, kWidth});
  std::vector<layout::Event> events;
  layout::Scope scope(
      {.feedback = [&](const auto &e) { events.push_back(e); }});
  auto out = std::make_shared<Product>(Product::OutputLayout::kTokenMajor)
                 ->Apply({a, v})[0];
  ASSERT_EQ(out->Dims(), (Shape{kBatch, kKV, kGroups, kTokens, kWidth}));
  auto by_token = out->View({kBatch, kHeads, kTokens, kWidth})->Transpose(1, 2);
  auto dense = by_token->Contiguous()->View({kBatch, kTokens, kHeads * kWidth});
  if (IsAccelerator()) {
    EXPECT_TRUE(by_token->IsContiguous());
    EXPECT_TRUE(dense->SharesStorage(*out));
    EXPECT_FALSE(out->HasInternalOverlap());
    bool token_major = false;
    for (const auto &e : events) {
      EXPECT_EQ(e.bytes_copied, 0u);
      if (e.op == "TokenMajorMatmulForward" &&
          e.path == layout::Path::kNative) {
        token_major = true;
      }
    }
    EXPECT_TRUE(token_major);
  } else {
    EXPECT_TRUE(out->IsContiguous());
  }
  std::vector<float> y(dense->NumElements()), da(a->NumElements()),
      dv(original->NumElements());
  for (int b = 0; b < kBatch; ++b) {
    for (int t = 0; t < kTokens; ++t) {
      for (int h = 0; h < kHeads; ++h) {
        for (int j = 0; j < kWidth; ++j) {
          const int dst = ((b * kTokens + t) * kHeads + h) * kWidth + j;
          for (int k = 0; k < kInner; ++k) {
            const int left = ((b * kHeads + h) * kTokens + t) * kInner + k;
            const int right =
                ((b * kInner + k) * (kKV + 2) + h / kGroups + 1) * kWidth + j;
            y[dst] += (left + 1) * (right + 1);
            da[left] += (dst + 1) * (right + 1);
            dv[right] += (dst + 1) * (left + 1);
          }
        }
      }
    }
  }
  ExpectTensorFloatEqual(dense, y);
  dense->Backward(Range(dense->Dims()));
  ExpectTensorFloatEqual(a->grad(), da);
  ExpectTensorFloatEqual(original->grad(), dv);
}

TEST_P(StridedViewTest, GroupedOutputHintKeepsOrdinaryMatmulDense) {
  using Product = autograd::Matmul;
  auto a = Range({1, 1, 2, 2, 2});
  auto v = Range({1, 1, 1, 2, 2})->Expand({1, 1, 2, 2, 2});
  auto ordinary = a->Matmul(v);
  EXPECT_TRUE(ordinary->IsContiguous());
  const std::vector<float> expected{7, 10, 15, 22, 23, 34, 31, 46};
  ExpectTensorFloatEqual(ordinary, expected);
  for (bool force_dense : {false, true}) {
    layout::Scope scope({.force_dense = force_dense});
    auto hinted = std::make_shared<Product>(Product::OutputLayout::kTokenMajor)
                      ->Apply({a, v})[0];
    EXPECT_EQ(hinted->IsContiguous(), force_dense || !IsAccelerator());
    ExpectTensorFloatEqual(hinted, expected);
  }
  auto packed = std::make_shared<Product>(Product::OutputLayout::kTokenMajor)
                    ->Apply({a, v->Contiguous()})[0];
  EXPECT_TRUE(packed->IsContiguous());
  ExpectTensorFloatEqual(packed, expected);
}

TEST_P(StridedViewTest, FeedbackReferenceStrictAndNestedScopes) {
  auto x = Range({2, 3})->Transpose(0, 1);
  std::vector<layout::Event> events;
  auto collect = [&](const auto &e) { events.push_back(e); };
  layout::Scope normal({.feedback = collect});
  ExpectTensorFloatEqual(x->Neg(), {-1, -4, -2, -5, -3, -6});
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.back().path, layout::Path::kNative);
  {
    layout::Scope dense({.feedback = collect, .force_dense = true});
    ExpectTensorFloatEqual(x->Neg(), {-1, -4, -2, -5, -3, -6});
    const auto &event = events.back();
    EXPECT_EQ(event.path, layout::Path::kFallback);
    EXPECT_EQ(event.op, "NegFunction");
    EXPECT_EQ(event.bytes_copied, x->SizeInBytes());
    EXPECT_EQ(event.strides, x->Strides());
    EXPECT_FALSE(event.reason.empty());
  }
  {
    layout::Scope strict({.reject_fallback = true});
    EXPECT_THROW(x->Reshape({6}), std::runtime_error);
  }
  x->Neg();
  EXPECT_EQ(events.back().path, layout::Path::kNative);
}

TEST_P(StridedViewTest, LinearThroughViewAndOptimizer) {
  auto param = Range({2, 3}, true);
  auto weight = Make({1, 2}, {1, 2}, true);
  optimizers::SGD optimizer(std::vector<Ptr>{param, weight}, 0.25f);
  auto view = param->Transpose(0, 1);
  auto output = std::make_shared<autograd::Linear>()->Apply({view, weight})[0];
  ExpectTensorFloatEqual(output, {9, 12, 15});
  output->Backward(Ones(output->Dims()));
  ExpectTensorFloatEqual(param->grad(), {1, 1, 1, 2, 2, 2});
  ExpectTensorFloatEqual(weight->grad(), {6, 15});
  optimizer.Step();
  ExpectTensorFloatEqual(view, {0.75f, 3.5f, 1.75f, 4.5f, 2.75f, 5.5f});
  optimizer.ZeroGrad();
  EXPECT_EQ(param->grad(), nullptr);
}

TEST_P(StridedViewTest, NormalizationOnPitchedRows) {
  auto base = Range({2, 4}, true);
  auto x = base->Narrow(1, 1, 2);
  nn::LayerNorm norm({2}, 1e-5f, GetDevice());
  auto y = norm.Forward({x})[0];
  ExpectTensorNear(y, {-1, 1, -1, 1}, 1e-4f);
  y->Backward(Ones(y->Dims()));
  ExpectTensorNear(base->grad(), {0, 0, 0, 0, 0, 0, 0, 0}, 1e-4f);
  nn::RMSNorm rms(2, 1e-5f, GetDevice());
  auto r = rms.Forward({x->Detach()})[0];
  ExpectTensorNear(r, {0.784464f, 1.176697f, 0.920358f, 1.073751f}, 1e-4f);
}

TEST_P(StridedViewTest, ReductionsOnNonTrailingAxisRespectPitch) {
  auto base = Range({2, 3, 4}, true);
  auto x = base->Slice(2, 1, 4, 2);
  auto reduced = x->Sum(1);
  ExpectTensorFloatEqual(reduced, {18, 24, 54, 60});
  ExpectTensorFloatEqual(x->Mean(0), {8, 10, 12, 14, 16, 18});
  ExpectTensorFloatEqual(x->Max(1), {10, 12, 22, 24});
  ExpectTensorFloatEqual(x->Min(1), {2, 4, 14, 16});
  reduced->Backward(Ones(reduced->Dims()));
  ExpectTensorFloatEqual(base->grad(), {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
                                        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1});
}

TEST_P(StridedViewTest, ModifiedSavedAliasFailsBeforeUsingStaleValues) {
  auto x = Range({2, 3}, true);
  auto y = x->Transpose(0, 1)->Pow(2.0f);
  x->Narrow(0, 1, 1)->Fill(5.0f);
  EXPECT_THROW(y->Backward(Ones(y->Dims())), std::runtime_error);
}

TEST_P(StridedViewTest, OptimizerUpdatesOnlyDetachedPitchedLeaf) {
  auto owner = Range({2, 4});
  auto param = owner->Slice(-1, 1, 4, 2)->Detach()->RequiresGrad();
  optimizers::SGD optimizer(std::vector<Ptr>{param}, 0.5f);
  auto loss = param->Mul(2.0f);
  loss->Backward(Ones(loss->Dims()));
  optimizer.Step();
  ExpectTensorFloatEqual(owner, {1, 1, 3, 3, 5, 5, 7, 7});
}

TEST_P(StridedViewTest, EmptyScalarAndInvalidLayouts) {
  auto x = Range({2, 3});
  auto empty = x->Slice(0, 2, 1);
  EXPECT_TRUE(empty->IsContiguous());
  EXPECT_TRUE(empty->SharesStorage(*x));
  EXPECT_EQ(empty->StorageOffset(), 6u);
  auto corner = x->Slice({2, 3}, {2, 3}, {1, 1});
  EXPECT_EQ(corner->StorageOffset(), 9u);
  EXPECT_EQ(corner->DataPtr(), nullptr);
  EXPECT_THROW(Tensor(*corner, Shape{1}, Shape{1}, 0), std::out_of_range);
  EXPECT_EQ(empty->View({-1, 3})->NumElements(), 0u);
  EXPECT_EQ(empty->Chunk(3).size(), 3u);
  auto scalar = Range({});
  ExpectTensorFloatEqual(scalar->Expand({2, 2})->Contiguous(), 1.0f);
  EXPECT_THROW(empty->View({0, -1}), std::invalid_argument);
  EXPECT_THROW(x->View({-1, -1}), std::invalid_argument);
  EXPECT_THROW(x->View({5}), std::invalid_argument);
  EXPECT_THROW(x->Slice(0, 0, 1, 0), std::invalid_argument);
  EXPECT_THROW(x->Slice(0, 0, 1, -1), std::invalid_argument);
  EXPECT_THROW(x->Narrow(1, 2, 2), std::out_of_range);
  EXPECT_THROW(x->Permute({1, -1}), std::invalid_argument);
  EXPECT_THROW(x->Transpose(2, 0), std::out_of_range);
  EXPECT_THROW(x->Expand({2, 6}), std::invalid_argument);
  EXPECT_THROW(x->Split(0), std::invalid_argument);
  EXPECT_THROW(x->Chunk(-1), std::invalid_argument);
  EXPECT_THROW(Tensor(*x, Shape{2, 3}, Shape{4, 1}, 0), std::out_of_range);
  EXPECT_THROW(Tensor(*x, Shape{1}, Shape{-1}, 0), std::invalid_argument);
  EXPECT_THROW(Tensor(*x, Shape{1}, Shape{1}, 7), std::out_of_range);
  EXPECT_THROW(layout::CheckedProduct(std::numeric_limits<int64_t>::max(), 2),
               std::overflow_error);
}

TEST_P(StridedViewTest, EqualShapeGradientsWithTwoStridedReads) {
  auto base = Range({2, 6});
  auto x = base->Slice(-1, 1, 6, 2)->Detach()->RequiresGrad();
  auto grad = Range({2, 3});
  for (int i = 0; i < 4; ++i) {
    x->ZeroGrad();
    x->Mul(x)->Backward(grad);
    ExpectTensorFloatEqual(x->grad(), {4, 16, 36, 64, 100, 144});
  }
  auto cast = x->To(DataType::kINT64).To(DataType::kFLOAT32);
  ExpectTensorFloatEqual(std::make_shared<Tensor>(cast), {2, 4, 6, 8, 10, 12});
}

TEST_P(StridedViewTest, UnequalSplitJoinsStridedAndMissingGradients) {
  auto x = Range({2, 4, 2}, true);
  auto parts = x->Split({2, 1, 1}, 1);
  ASSERT_EQ(parts.size(), 3u);
  EXPECT_TRUE(parts[2]->SharesStorage(*x));
  EXPECT_EQ(parts[2]->StorageOffset(), 6u);
  auto y = parts[0]->Transpose(1, 2)->Add(parts[1])->Mul(parts[2]);
  y->Backward(Ones(y->Dims()));
  ExpectTensorFloatEqual(
      x->grad(), {7, 7, 8, 8, 14, 16, 13, 19, 15, 15, 16, 16, 30, 32, 45, 51});
  auto other = Range({2, 4, 2}, true);
  auto unused = other->Split({1, 0, 3}, 1);
  unused.back()->Backward(Ones({2, 3, 2}));
  ExpectTensorFloatEqual(other->grad(),
                         {0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1});
  EXPECT_THROW(x->Split({1, 2}, 1), std::invalid_argument);
  EXPECT_THROW(x->Split({2, -1, 3}, 1), std::invalid_argument);
}

TEST_P(StridedViewTest, RotaryForwardAndInverseReadStridedPairs) {
  for (bool reference : {false, true}) {
    layout::Scope options({.reference_attention = reference});
    for (bool interleaved : {false, true}) {
      auto x = Range({1, 2, 1, 8}, true);
      auto q = x->Slice(-1, 1, 8, 2);
      auto freqs = Make({2, 2, 2}, {0, 1, 0, 1, 0, 1, 0, 1});
      auto rotated = ApplyRotaryEmbedding(q, q->Detach(), freqs, interleaved);
      auto y = std::get<0>(rotated);
      ExpectTensorFloatEqual(
          y, interleaved ? std::vector<float>{-4, 2, -8, 6, -12, 10, -16, 14}
                         : std::vector<float>{-6, -8, 2, 4, -14, -16, 10, 12});
      y->Backward(Ones(y->Dims()));
      ExpectTensorFloatEqual(
          x->grad(), interleaved
                         ? std::vector<float>{0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0,
                                              -1, 0, 1, 0, -1}
                         : std::vector<float>{0, 1, 0, 1, 0, -1, 0, -1, 0, 1, 0,
                                              1, 0, -1, 0, -1});
    }
  }
}

TEST_P(StridedViewTest, TransposedGradientAtMatmulBoundary) {
  auto a = Range({2, 2}, true);
  auto b = Range({2, 3}, true);
  auto grad = Range({3, 2})->Transpose(0, 1);
  layout::Scope strict({.reject_fallback = true});
  a->Matmul(b)->Backward(grad);
  ExpectTensorFloatEqual(a->grad(), {22, 49, 28, 64});
  ExpectTensorFloatEqual(b->grad(), {7, 15, 23, 10, 22, 34});
}

TEST_P(StridedViewTest, ShortMiddleAxisHasIndependentColumns) {
  auto x = Range({2, 1, 37}, true);
  auto y = x->Expand({2, 4, 37});
  y->Backward(Range({2, 4, 37}));
  std::vector<float> expected;
  for (int b = 0; b < 2; ++b) {
    for (int i = 0; i < 37; ++i) {
      expected.push_back(static_cast<float>(4 * (b * 148 + i + 1) + 6 * 37));
    }
  }
  ExpectTensorFloatEqual(x->grad(), expected);
  ExpectTensorFloatEqual(Range({2, 4, 37})->Sum(1), expected);
}

TEST_P(StridedViewTest, ShortAxisReadsPitchedZeroStrideAndTail) {
  // 3 x 87 output columns leave a partial block; the input also has gaps.
  auto base = Range({3, 87, 11}, true);
  auto rows = base->Slice(-1, 1, 10, 3)->Permute({0, 2, 1});
  ASSERT_EQ(rows->Strides(), (Shape{957, 3, 11}));
  std::vector<float> expected;
  for (int i = 0; i < 3 * 87; ++i) {
    expected.push_back(static_cast<float>(3 * (i * 11 + 5)));
  }
  auto y = rows->Sum(1);
  ExpectTensorFloatEqual(y, expected);
  ExpectTensorFloatEqual(rows->Narrow(1, 1, 1)->Expand({3, 3, 87})->Sum(1),
                         expected);
  y->Backward(Ones({3, 87}));
  std::vector<float> grad(base->NumElements(), 0.0f);
  for (int i = 0; i < 3 * 87; ++i) {
    for (int j : {1, 4, 7}) {
      grad[i * 11 + j] = 1;
    }
  }
  ExpectTensorFloatEqual(base->grad(), grad);
}

TEST_P(StridedViewTest, ZeroFeaturesRetainBiasAndPropagateEmptyGradients) {
  auto x = Range({2, 0}, true);
  auto w = Range({3, 0}, true);
  auto b = Range({3}, true);
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];
  ExpectTensorFloatEqual(y, {1, 2, 3, 1, 2, 3});
  y->Backward(Ones({2, 3}));
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_NE(w->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  EXPECT_EQ(w->grad()->Dims(), w->Dims());
  ExpectTensorFloatEqual(b->grad(), {2, 2, 2});
  auto empty = Range({0, 4}, true);
  auto weight = Range({3, 4}, true);
  auto result = std::make_shared<autograd::Linear>()->Apply({empty, weight})[0];
  EXPECT_EQ(result->Dims(), (Shape{0, 3}));
  result->Backward(Ones({0, 3}));
  ExpectTensorFloatEqual(weight->grad(), 0.0f);
}

TEST_P(StridedViewTest, StackOwnedValuesRetainStorageAndVersionOnFill) {
  Tensor host({2, 3}, DataType::kFLOAT32, GetDevice());
  auto before = host.StorageVersion();
  host.Fill(8.0f);
  auto dense = host.Contiguous();
  EXPECT_TRUE(host.SharesStorage(*dense));
  EXPECT_GT(dense->StorageVersion(), before);
  Tensor view(host, Shape{2, 2}, Shape{3, 1}, 1);
  auto first = view.Contiguous();
  EXPECT_FALSE(first->SharesStorage(host));
  std::vector<layout::Event> events;
  layout::Scope capture(
      {.feedback = [&](const auto &e) { events.push_back(e); }});
  view.Fill(1.0f);
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.front().op, "Fill");
  EXPECT_EQ(events.front().path, layout::Path::kNative);
  EXPECT_EQ(events.front().bytes_copied, 0u);
  ExpectTensorFloatEqual(first, 8.0f);
  ExpectTensorFloatEqual(dense, {8, 1, 1, 8, 1, 1});
}

TEST_P(StridedViewTest, VersionGuardRejectsSavedAliasAfterOptimizerUpdate) {
  auto x = Range({2, 4}, true);
  auto y = x->Narrow(-1, 0, 3)->Pow(2);
  optimizers::SGD optimizer(std::vector<Ptr>{x}, 0.5f);
  x->Mul(2.0f)->Backward(Ones({2, 4}));
  optimizer.Step();
  EXPECT_THROW(y->Backward(Ones(y->Dims())), std::runtime_error);
}

TEST_P(StridedViewTest, SingletonStrideIsNotAlwaysAReshapeStride) {
  auto x = Range({3, 8}, true);
  auto v = x->Slice(-1, 0, 8, 2);
  EXPECT_EQ(v->View({3, 4, 1})->Strides(), (Shape{8, 2, 2}));
  EXPECT_EQ(v->Unsqueeze(-1)->Strides(), (Shape{8, 2, 1}));
  auto y = v->Transpose(0, 1)->Unsqueeze(1);
  EXPECT_EQ(y->Strides(), (Shape{2, 24, 8}));
  EXPECT_EQ(y->Squeeze(0)->Dims(), y->Dims());
  EXPECT_EQ(Range({2, 0, 3})->Unsqueeze(1)->Strides(), (Shape{3, 0, 3, 1}));
  auto scalar = Range({});
  EXPECT_EQ(scalar->Expand({1, 1})->Strides(), (Shape{0, 0}));
  EXPECT_TRUE(scalar->Squeeze(0)->Transpose(0, -1)->SharesStorage(*scalar));
  EXPECT_THROW(v->Unsqueeze(3), std::out_of_range);
  y->Squeeze(1)->Backward(Ones({4, 3}));
  ExpectTensorFloatEqual(x->grad(), {1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                                     1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0});
}

TEST_P(StridedViewTest, AccumulateIntoGradientViewKeepsPadding) {
  auto input = Range({2, 3}, true);
  auto backing = Range({2, 5});
  auto slice = backing->Narrow(1, 1, 3);
  input->set_grad(slice);
  auto version = backing->StorageVersion();
  input->Mul(2.0f)->Backward(Range({2, 3}));
  EXPECT_EQ(input->grad().get(), slice.get());
  EXPECT_GT(backing->StorageVersion(), version);
  ExpectTensorFloatEqual(backing, {1, 4, 7, 10, 5, 6, 15, 18, 21, 10});
  input->Mul(-1.0f)->Backward(Range({2, 3}));
  ExpectTensorFloatEqual(backing, {1, 3, 5, 7, 5, 6, 11, 13, 15, 10});
}

TEST_P(StridedViewTest, AccumulationRejectsAliasedExpandedDestination) {
  auto input = Range({2, 3}, true);
  auto backing = Range({1, 3});
  input->set_grad(backing->Expand({2, 3}));
  EXPECT_THROW(input->Mul(2.0f)->Backward(Range({2, 3})),
               std::invalid_argument);
  ExpectTensorFloatEqual(backing, {1, 2, 3});
}

INFINI_TRAIN_REGISTER_TEST(StridedViewTest);
}  // namespace
}  // namespace infini_train::test
