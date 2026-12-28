#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/view_mode.h"

#include "tests/common/test_utils.h"
#include "tests/view/view_test_utils.h"

using namespace infini_train;
using infini_train::test::ExpectValues;
using infini_train::test::Iota;
using infini_train::test::MakeTensor;
using infini_train::test::ReferenceGather;

namespace {
using Shape = std::vector<int64_t>;
}

class TensorViewsTest : public infini_train::test::InfiniTrainTest {
 protected:
  void SetUp() override { LayoutFeedback::Instance().Reset(); }
  ViewModeGuard mode_{ViewMode::kStrided};
};

TEST_P(TensorViewsTest, TransposeIsZeroCopy) {
  auto x = MakeTensor(Iota(6), {2, 3}, GetDevice());
  auto y = x->Transpose(0, 1);
  EXPECT_EQ(y->Dims(), (Shape{3, 2}));
  EXPECT_EQ(y->Strides(), (Shape{1, 3}));
  EXPECT_EQ(y->DataPtr(), x->DataPtr());
  EXPECT_TRUE(y->SharesStorage(*x));
  EXPECT_FALSE(y->IsContiguous());
  ExpectValues(y, {0, 3, 1, 4, 2, 5});

  auto c = y->Contiguous();
  EXPECT_TRUE(c->IsContiguous());
  EXPECT_FALSE(c->SharesStorage(*x));
  ExpectValues(c, {0, 3, 1, 4, 2, 5});
  // A contiguous tensor is returned as-is (identity short-circuit).
  EXPECT_EQ(c->Contiguous(), c);
}

TEST_P(TensorViewsTest, NegativeDimsAndDoubleTransposeRoundTrip) {
  auto x = MakeTensor(Iota(24), {2, 3, 4}, GetDevice());
  auto y = x->Transpose(-1, 0)->Transpose(2, 0);
  EXPECT_EQ(y->Strides(), x->Strides());
  EXPECT_TRUE(y->IsContiguous());
  EXPECT_EQ(y->DataPtr(), x->DataPtr());
}

TEST_P(TensorViewsTest, SliceUsesPythonSemantics) {
  auto x = MakeTensor(Iota(7), {7}, GetDevice());
  auto y = x->Slice(0, -5, -1, 2);
  EXPECT_EQ(y->Dims(), (Shape{2}));
  EXPECT_EQ(y->StorageOffset(), 2);
  EXPECT_EQ(y->Strides(), (Shape{2}));
  ExpectValues(y, {2, 4});

  auto all = x->Slice(0, -100, 100, 3);
  ExpectValues(all, {0, 3, 6});

  auto empty = x->Slice(0, 5, 2, 2);
  EXPECT_EQ(empty->Dims(), (Shape{0}));
  EXPECT_EQ(empty->NumElements(), 0u);
}

TEST_P(TensorViewsTest, MultiAxisSliceOfMatrix) {
  auto x = MakeTensor(Iota(24), {4, 6}, GetDevice());
  auto y = x->Slice({1, 1}, {4, 6}, {2, 2});  // rows 1,3 ; cols 1,3,5
  EXPECT_EQ(y->Dims(), (Shape{2, 3}));
  EXPECT_EQ(y->Strides(), (Shape{12, 2}));
  EXPECT_EQ(y->StorageOffset(), 7);
  ExpectValues(y, {7, 9, 11, 19, 21, 23});
}

TEST_P(TensorViewsTest, NarrowSelectsAContiguousRange) {
  auto x = MakeTensor(Iota(12), {3, 4}, GetDevice());
  auto y = x->Narrow(1, -2, 2);
  EXPECT_EQ(y->Dims(), (Shape{3, 2}));
  EXPECT_EQ(y->StorageOffset(), 2);
  ExpectValues(y, {2, 3, 6, 7, 10, 11});
  auto rows = x->Narrow(0, 1, 2);
  EXPECT_TRUE(rows->IsContiguous());
  EXPECT_EQ(rows->StorageOffset(), 4);
}

TEST_P(TensorViewsTest, PermuteReordersStrides) {
  const auto data = Iota(24);
  auto x = MakeTensor(data, {2, 3, 4}, GetDevice());
  auto y = x->Permute({2, 0, 1});
  EXPECT_EQ(y->Dims(), (Shape{4, 2, 3}));
  EXPECT_EQ(y->Strides(), (Shape{1, 12, 4}));
  ExpectValues(y, ReferenceGather(data, {4, 2, 3}, {1, 12, 4}, 0));
}

TEST_P(TensorViewsTest, ViewAndReshapeFollowComputeStride) {
  const auto data = Iota(24);
  auto x = MakeTensor(data, {4, 6}, GetDevice());

  auto v = x->View({2, -1, 3});
  EXPECT_EQ(v->Dims(), (Shape{2, 4, 3}));
  EXPECT_TRUE(v->SharesStorage(*x));

  // Row-sliced input: splitting the inner dimension is still a view.
  auto rows = x->Slice(0, 0, 4, 2);  // [2,6] strides [12,1]
  auto split = rows->Reshape({2, 2, 3});
  EXPECT_TRUE(split->SharesStorage(*x));
  EXPECT_EQ(split->Strides(), (Shape{12, 3, 1}));
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kReshapeCopy), 0);

  // Merging the two non-adjacent rows needs a copy.
  auto merged = rows->Reshape({12});
  EXPECT_FALSE(merged->SharesStorage(*x));
  EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kReshapeCopy), 1);
  ExpectValues(merged, {0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17});

  // Flatten of a transposed tensor copies; flatten of a contiguous one views.
  auto t = x->Transpose(0, 1);
  auto flat_t = t->Flatten();
  EXPECT_FALSE(flat_t->SharesStorage(*x));
  ExpectValues(flat_t, ReferenceGather(data, {6, 4}, {1, 6}, 0));
  EXPECT_TRUE(x->Flatten()->SharesStorage(*x));
}

TEST_P(TensorViewsTest, SqueezeAndUnsqueezeAreViews) {
  auto x = MakeTensor(Iota(6), {2, 1, 3}, GetDevice());
  auto s = x->Squeeze(1);
  EXPECT_EQ(s->Dims(), (Shape{2, 3}));
  EXPECT_TRUE(s->SharesStorage(*x));
  // Squeezing a non-singleton dimension is a no-op (PyTorch semantics).
  EXPECT_EQ(x->Squeeze(0)->Dims(), (Shape{2, 1, 3}));
  auto t = s->Transpose(0, 1);  // [3,2] strides [1,3]
  auto u = t->Unsqueeze(1);
  EXPECT_EQ(u->Dims(), (Shape{3, 1, 2}));
  EXPECT_TRUE(u->SharesStorage(*x));
  ExpectValues(u, {0, 3, 1, 4, 2, 5});
}

TEST_P(TensorViewsTest, BroadcastRunsUseOneDispatchForADenseBase) {
  const auto data = Iota(12);
  auto x = MakeTensor(data, {4, 3}, GetDevice());
  auto rows = x->Narrow(0, 1, 2);
  const bool previous = layout::ForceKernelDecomposition();
  if (GetDevice().IsCPU()) layout::SetForceKernelDecomposition(true);
  for (const auto &view :
       {rows->Expand({8, 2, 3}), rows->View({2, 1, 1, 3})->Expand({2, 4, 5, 3}),
        rows->Unsqueeze(2)->Expand({2, 3, 7}),
        rows->Narrow(0, 0, 1)->Narrow(1, 1, 1)->Expand({4, 7})}) {
    LayoutFeedback::Instance().Reset();
    auto copy = layout::CloneContiguous(view);
    EXPECT_TRUE(copy->IsContiguous());
    EXPECT_FALSE(copy->SharesStorage(*x));
    EXPECT_EQ(copy->Dims(), view->Dims());
    EXPECT_EQ(
        LayoutFeedback::Instance().Dispatches(LayoutEvent::kContiguousCopy), 1);
    EXPECT_EQ(LayoutFeedback::Instance().Count(LayoutEvent::kSpanCopyFallback),
              0);
    ExpectValues(copy, ReferenceGather(data, view->Dims(), view->Strides(),
                                       view->StorageOffset()));
  }
  for (const auto &view : {rows->Unsqueeze(2)->Expand({3, 2, 3, 2}),
                           rows->Narrow(1, 1, 2)->Expand({6, 2, 2}),
                           rows->Transpose(0, 1)->Expand({7, 3, 2})}) {
    LayoutFeedback::Instance().Reset();
    auto copy = layout::CloneContiguous(view);
    if (GetDevice().IsCPU()) {
      EXPECT_EQ(
          LayoutFeedback::Instance().Dispatches(LayoutEvent::kContiguousCopy),
          0);
    }
    ExpectValues(copy, ReferenceGather(data, view->Dims(), view->Strides(),
                                       view->StorageOffset()));
  }
  layout::SetForceKernelDecomposition(previous);
}

TEST_P(TensorViewsTest, ExpandUsesZeroStrides) {
  auto x = MakeTensor({1, 2, 3}, {3, 1}, GetDevice());
  auto y = x->Expand({2, 3, 4});
  EXPECT_EQ(y->Dims(), (Shape{2, 3, 4}));
  EXPECT_EQ(y->Strides(), (Shape{0, 1, 0}));
  EXPECT_TRUE(y->SharesStorage(*x));
  std::vector<float> expected;
  for (int b = 0; b < 2; ++b) {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 4; ++c) {
        expected.push_back(static_cast<float>(r + 1));
      }
    }
  }
  ExpectValues(y, expected);
  // -1 keeps an existing dimension.
  EXPECT_EQ(x->Expand({-1, 5})->Dims(), (Shape{3, 5}));
}

TEST_P(TensorViewsTest, ChunkSplitAndUnbindReturnViews) {
  auto x = MakeTensor(Iota(10), {10}, GetDevice());
  auto chunks = x->Chunk(3);
  ASSERT_EQ(chunks.size(), 3u);
  EXPECT_EQ(chunks[0]->Dims(), (Shape{4}));
  EXPECT_EQ(chunks[2]->Dims(), (Shape{2}));
  EXPECT_EQ(chunks[2]->StorageOffset(), 8);
  for (const auto &c : chunks) {
    EXPECT_TRUE(c->SharesStorage(*x));
  }
  ExpectValues(chunks[1], {4, 5, 6, 7});

  auto y = MakeTensor(Iota(13), {13}, GetDevice());
  auto pieces = y->Chunk(6);  // PyTorch: [3,3,3,3,1] -> only 5 chunks
  ASSERT_EQ(pieces.size(), 5u);
  EXPECT_EQ(pieces[4]->Dims(), (Shape{1}));

  auto splits = x->Split(4);
  ASSERT_EQ(splits.size(), 3u);
  EXPECT_EQ(splits[2]->Dims(), (Shape{2}));

  auto m = MakeTensor(Iota(6), {2, 3}, GetDevice());
  auto cols = m->Unbind(1);
  ASSERT_EQ(cols.size(), 3u);
  EXPECT_EQ(cols[1]->Dims(), (Shape{2}));
  EXPECT_EQ(cols[1]->Strides(), (Shape{3}));
  ExpectValues(cols[1], {1, 4});
}

TEST_P(TensorViewsTest, LegacyModeKeepsCopySemantics) {
  ViewModeGuard legacy(ViewMode::kLegacy);
  auto x = MakeTensor(Iota(6), {2, 3}, GetDevice());
  EXPECT_TRUE(x->View({3, 2})->SharesStorage(*x));
  EXPECT_TRUE(x->Contiguous()->SharesStorage(*x));
  auto y = x->Transpose(0, 1);
  EXPECT_TRUE(y->IsContiguous());
  EXPECT_FALSE(y->SharesStorage(*x));
  ExpectValues(y, {0, 3, 1, 4, 2, 5});
  auto s = x->Slice(1, 1, 3, 1);
  EXPECT_FALSE(s->SharesStorage(*x));
  ExpectValues(s, {1, 2, 4, 5});
}

TEST_P(TensorViewsTest, ScalarEmptyAndOverflowEdgesAreSafe) {
  // Scalar Transpose(0,0), Squeeze(0)/Squeeze(-1) and Flatten() are
  // safe PyTorch-compatible views.
  auto scalar = MakeTensor({42.0f}, {}, GetDevice());
  auto st = scalar->Transpose(0, 0);
  EXPECT_EQ(st->Dims(), (Shape{}));
  ExpectValues(st, {42.0f});
  auto sq0 = scalar->Squeeze(0);
  auto sq1 = scalar->Squeeze(-1);
  EXPECT_EQ(sq0->Dims(), (Shape{}));
  EXPECT_EQ(sq1->Dims(), (Shape{}));
  ExpectValues(sq0, {42.0f});
  auto sf = scalar->Flatten();
  EXPECT_EQ(sf->Dims(), (Shape{1}));
  ExpectValues(sf, {42.0f});

  // Chunk with INT64_MAX must not overflow (n + chunks - 1).
  auto x = MakeTensor(Iota(4), {4}, GetDevice());
  auto many = x->Chunk(std::numeric_limits<int64_t>::max(), 0);
  ASSERT_EQ(many.size(), 4u);
  ExpectValues(many[3], {3.0f});

  // Empty narrow binary op and empty one-way broadcast must not divide
  // or modulo by zero; empty Split/Unbind must keep valid zero-byte offsets.
  auto empty = x->Narrow(0, 2, 0);
  auto sum = empty->Add(empty);
  EXPECT_EQ(sum->Dims(), (Shape{0}));
  EXPECT_EQ(sum->NumElements(), 0u);
  auto empty_2x0 = MakeTensor({}, {2, 0}, GetDevice());
  auto bcast_rhs = MakeTensor({}, {1, 0}, GetDevice());
  EXPECT_EQ(empty_2x0->Add(bcast_rhs)->Dims(), (Shape{2, 0}));
  auto empty_0x3 = MakeTensor({}, {0, 3}, GetDevice());
  auto row_1x3 = MakeTensor({1.0f, 2.0f, 3.0f}, {1, 3}, GetDevice());
  EXPECT_EQ(empty_0x3->Add(row_1x3)->Dims(), (Shape{0, 3}));
  auto esplit = empty_2x0->Split(1, 0);
  ASSERT_EQ(esplit.size(), 2u);
  EXPECT_EQ(esplit[1]->Dims(), (Shape{1, 0}));
  EXPECT_EQ(esplit[1]->StorageOffset(), 0);
  auto eunbind = empty_2x0->Unbind(0);
  ASSERT_EQ(eunbind.size(), 2u);
  EXPECT_EQ(eunbind[1]->Dims(), (Shape{0}));
  EXPECT_EQ(eunbind[1]->StorageOffset(), 0);
  if (GetDevice().IsCPU()) {
    // Native INT64 comparison precision (16777216 != 16777217).
    auto i1 = std::make_shared<Tensor>(Shape{1}, DataType::kINT64, GetDevice());
    auto i2 = std::make_shared<Tensor>(Shape{1}, DataType::kINT64, GetDevice());
    *static_cast<int64_t *>(i1->DataPtr()) = 16777216LL;
    *static_cast<int64_t *>(i2->DataPtr()) = 16777217LL;
    auto eq = i1->Equals(i2);
    EXPECT_FLOAT_EQ(*static_cast<float *>(eq->DataPtr()), 0.0f);
  }
}

TEST_P(TensorViewsTest, InvalidRankAndFlattenEndpointsAreRejected) {
  ONLY_CPU();
  auto scalar = MakeTensor({1.0f}, {}, GetDevice());
  EXPECT_DEATH(scalar->Chunk(2), "0-dim tensor");
  EXPECT_DEATH(scalar->Split(1, 0), "0-dim tensor");
  auto x = MakeTensor(Iota(6), {2, 3}, GetDevice());
  EXPECT_DEATH(x->Flatten(0, 2), "out of range");
  EXPECT_DEATH(x->Split(1, 5), "out of range");
}

TEST_P(TensorViewsTest, EmptyBinaryResultsMatchBackendDtype) {
  for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto a = std::make_shared<Tensor>(Shape{2, 0}, dtype, GetDevice());
    auto b = std::make_shared<Tensor>(Shape{1, 0}, dtype, GetDevice());
    const auto expected = GetDevice().IsCPU() ? DataType::kFLOAT32 : dtype;
    for (const auto &out :
         {a->Add(b), a->Sub(b), a->Mul(b), a->Div(b), a->Equals(a), a->Lt(b),
          a->Le(b), a->Gt(b), a->Ge(b), a->Or(b), a->And(b)}) {
      EXPECT_EQ(out->Dims(), a->Dims());
      EXPECT_EQ(out->NumElements(), 0u);
      EXPECT_EQ(out->Dtype(), expected);
      EXPECT_EQ(out->GetDevice(), GetDevice());
    }
    auto empty = std::make_shared<Tensor>(Shape{0, 3}, dtype, GetDevice());
    auto row = std::make_shared<Tensor>(Shape{1, 3}, dtype, GetDevice());
    auto product = empty->Mul(row);
    EXPECT_EQ(product->Dims(), (Shape{0, 3}));
    EXPECT_EQ(product->Dtype(), expected);
  }
}

TEST_P(TensorViewsTest, InvalidBroadcastRejectedBeforeIndexing) {
  ONLY_CPU();
  auto a = MakeTensor(Iota(6), {3, 2}, GetDevice());
  auto b = MakeTensor(Iota(6), {2, 3}, GetDevice());
  auto empty = MakeTensor({}, {3, 0}, GetDevice());
  EXPECT_DEATH(a->Add(b), "cannot broadcast");
  EXPECT_DEATH(empty->Equals(b), "cannot broadcast");
  EXPECT_DEATH(a->Mul(empty), "cannot broadcast");

  // Direct kernel calls bypass the autograd checks.
  const auto &dispatcher = Dispatcher::Instance();
  const auto type = GetDevice().type();
  using Grads = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  for (const auto &rhs : {b, b->View({1, 3, 2})}) {
    EXPECT_DEATH(
        dispatcher.Call<std::shared_ptr<Tensor>>({type, "AddForward"}, a, rhs),
        "cannot broadcast");
    EXPECT_DEATH(dispatcher.Call<Grads>({type, "AddBackward"}, a, a->Dims(),
                                        rhs->Dims()),
                 "cannot broadcast");
    EXPECT_DEATH(dispatcher.Call<Grads>({type, "MulBackward"}, a, a, rhs),
                 "cannot broadcast");
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorViewsTest);
