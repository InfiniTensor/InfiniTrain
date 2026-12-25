#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class SplitViewsTest : public test::InfiniTrainTest {
 protected:
  using Shape = std::vector<int64_t>;
  using Ptr = std::shared_ptr<Tensor>;
  static constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

  struct Part {
    Shape dims;
    int64_t offset;
    std::vector<float> values;
    bool contiguous = true;
  };

  Ptr Range(const Shape &dims, float start = 0.f) {
    auto x = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
    std::vector<float> data(x->NumElements());
    std::iota(data.begin(), data.end(), start);
    if (!data.empty()) x->CopyFromHost(data.data(), x->SizeInBytes());
    return x;
  }

  static void CheckParts(const Ptr &input, const std::vector<Ptr> &parts,
                         const std::vector<Part> &expected) {
    ASSERT_EQ(parts.size(), expected.size());
    for (size_t i = 0; i < parts.size(); ++i) {
      SCOPED_TRACE(i);
      const auto &part = parts[i];
      ASSERT_TRUE(part);
      EXPECT_NE(part.get(), input.get());
      EXPECT_TRUE(part->SharesStorageWith(*input));
      EXPECT_EQ(part->GetDevice(), input->GetDevice());
      EXPECT_EQ(part->Dtype(), input->Dtype());
      EXPECT_EQ(part->Dims(), expected[i].dims);
      EXPECT_EQ(part->Strides(), input->Strides());
      EXPECT_EQ(part->StorageOffset(), expected[i].offset);
      EXPECT_EQ(part->IsContiguous(), expected[i].contiguous);
      if (expected[i].values.empty()) {
        EXPECT_EQ(part->NumElements(), 0);
        EXPECT_EQ(part->ReadLayout().data, nullptr);
      } else {
        test::ExpectTensorNear(part, expected[i].values, 0.f);
      }
    }
  }
};

TEST_P(SplitViewsTest, SharedSplitUsesParentLayout) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({2, 5});
  const auto before = CurrentLayoutCounts();
  auto parts = x->Split(2, -1);
  auto chunks = x->Chunk(4, 1);
  auto sizes = x->Split(Shape{2, 2, 1}, -1);
  auto direct = std::make_shared<autograd::Split>(2, -1)->Apply({x});
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  EXPECT_EQ(CurrentLayoutCounts().bytes, before.bytes);
  const std::vector<Part> expected{{{2, 2}, 0, {0, 1, 5, 6}, false},
                                   {{2, 2}, 2, {2, 3, 7, 8}, false},
                                   {{2, 1}, 4, {4, 9}, false}};
  CheckParts(x, parts, expected);
  CheckParts(x, chunks, expected);
  CheckParts(x, sizes, expected);
  CheckParts(x, direct, expected);
}

TEST_P(SplitViewsTest, EvenOversizedAndSingleParts) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({4});
  const std::vector<Part> halves{{{2}, 0, {0, 1}}, {{2}, 2, {2, 3}}};
  CheckParts(x, x->Chunk(2), halves);
  CheckParts(x, x->Split(2), halves);
  const std::vector<Part> singletons{
      {{1}, 0, {0}}, {{1}, 1, {1}}, {{1}, 2, {2}}, {{1}, 3, {3}}};
  CheckParts(x, x->Chunk(5), singletons);
  CheckParts(x, x->Chunk(kMax), singletons);
  const std::vector<Part> whole{{{4}, 0, {0, 1, 2, 3}}};
  CheckParts(x, x->Split(kMax), whole);
  CheckParts(x, x->Split({4}), whole);
  CheckParts(x, x->Chunk(1), whole);
}

TEST_P(SplitViewsTest, TransposedSegmentsWriteThroughBothWays) {
  LayoutGuard guard({true, true, nullptr, true});
  auto base = Range({6, 2});
  auto t = base->Narrow(0, 1, 5)->Transpose(0, 1);
  ASSERT_EQ(t->Strides(), (Shape{1, 2}));
  const std::vector<Part> expected{{{2, 2}, 2, {2, 4, 3, 5}, false},
                                   {{2, 2}, 6, {6, 8, 7, 9}, false},
                                   {{2, 1}, 10, {10, 11}}};
  auto parts = t->Split(2, -1);
  CheckParts(t, parts, expected);
  CheckParts(t, t->Chunk(3, 1), expected);
  CheckParts(t, t->Split({1, 0, 4, 0}, -1),
             {{{2, 1}, 2, {2, 3}},
              {{2, 0}, 4, {}},
              {{2, 4}, 4, {4, 6, 8, 10, 5, 7, 9, 11}, false},
              {{2, 0}, 12, {}}});
  const auto version = base->StorageVersion();
  parts.at(1)->CopyFrom(Range({2, 2}, 20));
  test::ExpectTensorNear(base, {0, 1, 2, 3, 4, 5, 20, 22, 21, 23, 10, 11}, 0.f);
  base->Narrow(0, 4, 1)->Fill(-1.f);
  EXPECT_EQ(parts.at(1)->StorageVersion(), version + 2);
  test::ExpectTensorNear(parts.at(1), {20, -1, 22, -1}, 0.f);
}

TEST_P(SplitViewsTest, EmptyAxisAndEmptyList) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({0, 3})->RequiresGrad();
  const Part empty{{0, 3}, 0, {}};
  CheckParts(x, x->Split(2), {empty});
  auto chunks = x->Chunk(3, -2);
  CheckParts(x, chunks, {empty, empty, empty});
  CheckParts(x, x->Split({0, 0}), {empty, empty});
  CheckParts(x, x->Split({}), {});
  CheckParts(x, x->Split(2, 1), {{{0, 2}, 0, {}}, {{0, 1}, 0, {}}});
  chunks.at(2)->Backward(Range({0, 3}));
  ASSERT_TRUE(x->grad());
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  EXPECT_EQ(x->grad()->NumElements(), 0);
}

TEST_P(SplitViewsTest, SteppedEmptyTailClampsAndScattersZeros) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({10})->RequiresGrad();
  auto odd = x->Slice(0, 1, 10, 2);
  auto parts = odd->Split({0, 2, 3, 0});
  CheckParts(odd, parts,
             {{{0}, 1, {}},
              {{2}, 1, {1, 3}, false},
              {{3}, 5, {5, 7, 9}, false},
              {{0}, 10, {}}});
  parts.at(3)->Backward(Range({0}));
  test::ExpectTensorNear(x->grad(), std::vector<float>(10, 0.f), 0.f);
}

TEST_P(SplitViewsTest, OnlyMiddle) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({5})->RequiresGrad();
  auto parts = x->Split(2, -1);
  auto unused = parts.at(0)->Sum(-1);
  parts.at(1)->Sum(-1)->Backward();
  test::ExpectTensorNear(x->grad(), {0, 0, 1, 1, 0}, 0.f);
  EXPECT_FALSE(unused->grad());
  EXPECT_THROW(parts.at(2)->Backward(Range({1}, 7)), std::logic_error);
  test::ExpectTensorNear(x->grad(), {0, 0, 1, 1, 0}, 0.f);
}

TEST_P(SplitViewsTest, TransposedChunkWithStridedSeedAndMissingSiblings) {
  auto x = Range({6, 2})->RequiresGrad();
  Ptr middle, seed;
  {
    LayoutGuard guard({true, false, nullptr, true});
    auto t = x->Narrow(0, 1, 5)->Transpose(0, 1);
    middle = t->Chunk(4, -1).at(1);
    seed = Range({3, 2})->Narrow(0, 1, 2)->Transpose(0, 1);
  }
  middle->Backward(seed);
  test::ExpectTensorNear(x->grad(), {0, 0, 0, 0, 0, 0, 2, 3, 4, 5, 0, 0}, 0.f);
  test::ExpectTensorNear(seed, {2, 4, 3, 5}, 0.f);
}

TEST_P(SplitViewsTest, UnequalListAccumulatesRepeatedAndDistinctOutputs) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({6, 2})->RequiresGrad();
  auto t = x->Narrow(0, 1, 5)->Transpose(0, 1);
  auto parts = t->Split({1, 0, 2, 2}, -1);
  ASSERT_EQ(parts.size(), 4);
  auto sum = parts[3]->Add(parts[3])->Add(parts[2]);
  sum->Backward(Range({2, 2}, 1));
  test::ExpectTensorNear(x->grad(), {0, 0, 0, 0, 1, 3, 2, 4, 2, 6, 4, 8}, 0.f);
}

TEST_P(SplitViewsTest, AllChunksAccumulateIntoSameLeaf) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({6})->RequiresGrad();
  auto parts = x->Chunk(3);
  ASSERT_EQ(parts.size(), 3);
  auto scaled = parts[2]->Mul(Range({2}, 3));
  parts[1]->Add(scaled)->Add(parts[0])->Backward(Range({2}, 1));
  test::ExpectTensorNear(x->grad(), {1, 2, 1, 2, 3, 8}, 0.f);
}

TEST_P(SplitViewsTest, ZeroStrideSegmentsShareAndReduce) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({1, 2}, 1)->RequiresGrad();
  auto expanded = x->Expand({5, 2});
  auto parts = expanded->Split(2);
  CheckParts(expanded, parts,
             {{{2, 2}, 0, {1, 2, 1, 2}, false},
              {{2, 2}, 0, {1, 2, 1, 2}, false},
              {{1, 2}, 0, {1, 2}}});
  const auto version = x->StorageVersion();
  EXPECT_THROW(parts.at(1)->Detach()->Fill(7.f), std::logic_error);
  EXPECT_EQ(x->StorageVersion(), version);
  parts.at(1)->Add(parts.at(0))->Backward(Range({2, 2}, 1));
  test::ExpectTensorNear(x->grad(), {8, 12}, 0.f);
}

TEST_P(SplitViewsTest, RejectInvalidArgumentsBeforeDispatch) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({5});
  const auto before = CurrentLayoutCounts();
  EXPECT_THROW(x->Chunk(0), std::invalid_argument);
  EXPECT_THROW(x->Chunk(-1), std::invalid_argument);
  EXPECT_THROW(x->Split(0), std::invalid_argument);
  EXPECT_THROW(x->Split(-1), std::invalid_argument);
  EXPECT_THROW(x->Split({-1, 6}), std::invalid_argument);
  EXPECT_THROW(x->Split({}), std::invalid_argument);
  EXPECT_THROW(x->Split({1}), std::invalid_argument);
  EXPECT_THROW(x->Split({3, 3}), std::invalid_argument);
  EXPECT_THROW(x->Split({1, kMax}), std::invalid_argument);
  EXPECT_THROW(x->Split(2, -2), std::out_of_range);
  EXPECT_THROW(x->Split({2, 3}, 1), std::out_of_range);
  EXPECT_THROW(x->Chunk(2, kMax), std::out_of_range);
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  auto scalar = Range({});
  EXPECT_THROW(scalar->Split(1), std::out_of_range);
  EXPECT_THROW(scalar->Split({1}), std::out_of_range);
  EXPECT_THROW(scalar->Chunk(1), std::out_of_range);
  auto empty = Range({0});
  EXPECT_THROW(empty->Split(0), std::invalid_argument);
  EXPECT_THROW(empty->Chunk(0), std::invalid_argument);
  EXPECT_THROW(empty->Split({1}), std::invalid_argument);
}

TEST_P(SplitViewsTest, RejectUnrepresentableOutputCountBeforeAllocation) {
  LayoutGuard guard({true, false, nullptr, true});
  // The input has no data, but each output needs a distinct int slot.
  auto x = Range({kMax, 0});
  EXPECT_THROW(x->Split(1), std::overflow_error);
  EXPECT_THROW(x->Chunk(kMax), std::overflow_error);
  EXPECT_THROW(x->Chunk(kMax, 1), std::overflow_error);
}

TEST_P(SplitViewsTest, RejectUnsupportedSharedLayouts) {
  LayoutGuard guard({true, false, nullptr, true});
  auto integer =
      std::make_shared<Tensor>(Shape{2}, DataType::kINT64, GetDevice());
  EXPECT_THROW(integer->Split(1), std::invalid_argument);
  EXPECT_THROW(integer->Chunk(2), std::invalid_argument);
  EXPECT_THROW(integer->Split({1, 1}), std::invalid_argument);
  auto empty_integer =
      std::make_shared<Tensor>(Shape{0}, DataType::kINT64, GetDevice());
  EXPECT_THROW(empty_integer->Split({}), std::invalid_argument);
  if (IsAccelerator()) {
    auto wide = Range(Shape(9, 1));
    EXPECT_THROW(wide->Split(1), std::invalid_argument);
    EXPECT_THROW(wide->Chunk(1), std::invalid_argument);
    EXPECT_THROW(wide->Split({1}), std::invalid_argument);
  }
}

TEST_P(SplitViewsTest, LegacyFixedWidthStillCopies) {
  LayoutGuard legacy({.shared_views = false});
  auto x = Range({2, 3});
  EXPECT_THROW(x->Chunk(2), std::logic_error);
  EXPECT_THROW(x->Split({1, 1}), std::logic_error);
  EXPECT_THROW(x->Split(0), std::invalid_argument);
  EXPECT_THROW(x->Split(1, -3), std::out_of_range);
  auto parts = x->Split(2, -1);
  ASSERT_EQ(parts.size(), 2);
  for (const auto &part : parts) {
    EXPECT_FALSE(part->SharesStorageWith(*x));
    EXPECT_TRUE(part->IsContiguous());
    EXPECT_EQ(part->StorageOffset(), 0);
  }
  EXPECT_EQ(parts[0]->Dims(), (Shape{2, 2}));
  EXPECT_EQ(parts[0]->Strides(), (Shape{2, 1}));
  test::ExpectTensorNear(parts[0], {0, 1, 3, 4}, 0.f);
  EXPECT_EQ(parts[1]->Dims(), (Shape{2, 1}));
  EXPECT_EQ(parts[1]->Strides(), (Shape{1, 1}));
  test::ExpectTensorNear(parts[1], {2, 5}, 0.f);
  auto empty = Range({0, 3});
  auto result = empty->Split(1);
  ASSERT_EQ(result.size(), 1);
  EXPECT_FALSE(result[0]->SharesStorageWith(*empty));
  EXPECT_EQ(result[0]->Dims(), empty->Dims());
  EXPECT_EQ(result[0]->Strides(), empty->Strides());
  EXPECT_EQ(result[0]->StorageOffset(), 0);
  EXPECT_EQ(result[0]->ReadLayout().data, nullptr);
}

TEST_P(SplitViewsTest, LaterSegmentBecomesIndependentLeaf) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({6});
  auto p = x->Split(2).at(1)->RequiresGrad();
  p->Sum(-1)->Backward();
  test::ExpectTensorNear(p->grad(), {1, 1}, 0.f);
  EXPECT_FALSE(x->grad());
}

TEST_P(SplitViewsTest, PreboundGradientCannotCorruptSiblingSeed) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({2})->RequiresGrad();
  auto p = Range({4})->RequiresGrad();
  auto seed = Range({2}, 1);
  x->set_grad(seed);
  auto z = x->Mul(Range({2}, 2))->Add(p->Split(2).at(1));
  EXPECT_THROW(z->Backward(seed), std::logic_error);
  test::ExpectTensorNear(seed, {1, 2}, 0.f);
  EXPECT_FALSE(p->grad());
}

TEST_P(SplitViewsTest, StridedAndEmptyLastAxisSums) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({2, 3})->RequiresGrad();
  auto p = x->Split({1, 0, 2}, -1);
  auto s = p.at(2)->Sum(-1, true);
  EXPECT_FALSE(s->HasExternalWriter());
  test::ExpectTensorNear(s, {3, 9}, 0.f);
  auto empty_sum = p.at(1)->Sum(-1, true);
  test::ExpectTensorNear(empty_sum, {0, 0}, 0.f);
  auto y = s->Add(empty_sum)->Mul(Range({2, 1}, 1));
  y->Backward(Range({2, 1}, 1));
  test::ExpectTensorNear(x->grad(), {0, 1, 1, 0, 4, 4}, 0.f);
}

INFINI_TRAIN_REGISTER_TEST(SplitViewsTest);
}  // namespace infini_train
