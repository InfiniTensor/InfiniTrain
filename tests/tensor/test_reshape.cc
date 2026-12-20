#include <stdint.h>

#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class ReshapeTest : public test::InfiniTrainTest {
 protected:
  using Shape = std::vector<int64_t>;
  using Ptr = std::shared_ptr<Tensor>;

  Ptr Range(const Shape &dims, float start = 0) {
    std::vector<float> data(std::accumulate(
        dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>()));
    std::iota(data.begin(), data.end(), start);
    return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }

  static void CheckAlias(const Ptr &result, const Ptr &base, const Shape &dims,
                         const Shape &strides, int64_t offset = 0) {
    EXPECT_NE(result.get(), base.get());
    EXPECT_TRUE(result->SharesStorageWith(*base));
    EXPECT_EQ(result->StorageOffset(), offset);
    EXPECT_EQ(result->Dims(), dims);
    EXPECT_EQ(result->Strides(), strides);
  }

  static void CheckValues(const Ptr &tensor, const std::vector<float> &values) {
    ASSERT_TRUE(tensor);
    test::ExpectTensorNear(tensor, values, 0.f);
  }
};

TEST_P(ReshapeTest, StridedFlattenWritesThrough) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({4, 8});
  auto s = x->Slice(1, 0, 8, 2);
  ASSERT_FALSE(s->IsContiguous());
  const auto before = CurrentLayoutCounts();
  auto flat = s->View({-1});
  CheckAlias(flat, x, {16}, {2});
  CheckAlias(s->Reshape({-1}), x, {16}, {2});
  CheckAlias(s->Flatten(), x, {16}, {2});
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  CheckValues(flat,
              {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30});
  flat->Narrow(0, 1, 1)->Fill(-1.f);
  std::vector<float> expected(32);
  std::iota(expected.begin(), expected.end(), 0.f);
  expected[2] = -1;
  CheckValues(x, expected);
}

TEST_P(ReshapeTest, InferDenseAndOffsetWindow) {
  auto x = Range({4, 3});
  CheckAlias(x->View({2, -1}), x, {2, 6}, {6, 1});
  CheckAlias(x->Reshape({-1, 2}), x, {6, 2}, {2, 1});
  LayoutGuard guard({true, false, nullptr, true});
  auto window = x->Narrow(0, 1, 2);
  const auto before = CurrentLayoutCounts();
  auto flat = window->View({-1});
  CheckAlias(flat, x, {6}, {1}, 3);
  CheckAlias(window->Reshape({3, -1}), x, {3, 2}, {2, 1}, 3);
  EXPECT_EQ(flat->Contiguous().get(), flat.get());
  EXPECT_EQ(window->contiguous().get(), window.get());
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  CheckValues(flat, {3, 4, 5, 6, 7, 8});
}

TEST_P(ReshapeTest, TransposedViewRejectsWithoutCopy) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({4, 3});
  auto v = x->Slice(0, 1, 3)->Transpose(0, 1);
  const auto before = CurrentLayoutCounts();
  EXPECT_THROW(v->View({6}), std::invalid_argument);
  try {
    v->View({-1});
    FAIL() << "View crossed a stride boundary";
  } catch (const std::invalid_argument &error) {
    const std::string message(error.what());
    EXPECT_NE(message.find("incompatible"), std::string::npos);
    EXPECT_NE(message.find("strides [1, 3]"), std::string::npos);
  }
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  CheckAlias(v, x, {3, 2}, {1, 3}, 3);
}

TEST_P(ReshapeTest, EmptyPreservesSameShapeAndInfersZero) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({4, 3})->RequiresGrad();
  auto empty = x->Narrow(0, 4, 0)->Transpose(0, 1);
  CheckAlias(empty->View({3, 0}), x, {3, 0}, {1, 3}, 12);
  auto inferred = empty->View({-1, 3});
  CheckAlias(inferred, x, {0, 3}, {3, 1}, 12);
  EXPECT_THROW(empty->View({-1, 0}), std::invalid_argument);
  inferred->Backward(Range({0, 3}));
  CheckValues(x->grad(), std::vector<float>(12, 0));
}

TEST_P(ReshapeTest, SplitAndMergeWithinRunsOnly) {
  LayoutGuard guard({true, false, nullptr, true});
  auto base = Range({2, 3, 8});
  auto rows = base->Narrow(2, 1, 4);
  // The six rows can be repartitioned. Each row still ends in a gap.
  const auto before = CurrentLayoutCounts();
  auto result = rows->View({3, -1, 1, 2, 2});
  CheckAlias(result, base, {3, 2, 1, 2, 2}, {16, 8, 4, 2, 1}, 1);
  CheckAlias(result->Reshape({6, 4}), base, {6, 4}, {8, 1}, 1);
  CheckAlias(rows->Flatten(-3, -2), base, {6, 4}, {8, 1}, 1);
  EXPECT_THROW(rows->View({2, 12}), std::invalid_argument);
  EXPECT_THROW(rows->View({4, 6}), std::invalid_argument);
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  CheckValues(result, {1,  2,  3,  4,  9,  10, 11, 12, 17, 18, 19, 20,
                       25, 26, 27, 28, 33, 34, 35, 36, 41, 42, 43, 44});
}

TEST_P(ReshapeTest, SingletonStridesDoNotSplitRuns) {
  LayoutGuard guard({true, false, nullptr, true});
  auto base = Range({2, 3, 2})->RequiresGrad();
  auto x = base->Slice(2, 1, 2, INT64_MAX)->Permute({0, 2, 1});
  const auto before = CurrentLayoutCounts();
  CheckAlias(x->View({2, -1, 3}), base, {2, 1, 3}, {6, INT64_MAX, 2}, 1);
  auto flat = x->View({1, 6, 1});
  CheckAlias(flat, base, {1, 6, 1}, {12, 2, 1}, 1);
  auto y = flat->Squeeze(0)->Unsqueeze(-2);
  CheckAlias(y, base, {6, 1, 1}, {2, 1, 1}, 1);
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  y->Backward(Range({6, 1, 1}, 1));
  CheckValues(base->grad(), {0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6});
}

TEST_P(ReshapeTest, ScalarAndSameShapeKeepGraphEdges) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({}, 7)->RequiresGrad();
  auto one = x->View({1, -1, 1});
  CheckAlias(one, x, {1, 1, 1}, {1, 1, 1});
  CheckAlias(x->Flatten(), x, {1}, {1});
  auto y = one->Reshape({})->View({});
  CheckAlias(y, x, {}, {});
  EXPECT_TRUE(x->is_leaf());
  EXPECT_FALSE(y->is_leaf());
  y->Backward();
  CheckValues(x->grad(), {1});
}

TEST_P(ReshapeTest, TransposePacksOnceInLogicalOrder) {
  auto log = std::make_shared<Feedback>(8);
  LayoutGuard guard({true, true, log, true});
  auto x = Range({4, 3});
  auto v = x->Slice(0, 1, 3)->Transpose(0, 1);
  const auto before = CurrentLayoutCounts();
  auto packed = v->Reshape({-1});
  EXPECT_FALSE(packed->SharesStorageWith(*x));
  EXPECT_EQ(packed->StorageOffset(), 0);
  EXPECT_EQ(packed->Strides(), Shape{1});
  EXPECT_EQ(packed->contiguous().get(), packed.get());
  CheckAlias(packed->Reshape({2, 3}), packed, {2, 3}, {3, 1});
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies + 1);
  EXPECT_EQ(CurrentLayoutCounts().bytes, before.bytes + 6 * sizeof(float));
  ASSERT_FALSE(log->records.empty());
  const auto &event = log->records.back();
  EXPECT_EQ(event.op, "Reshape");
  EXPECT_FALSE(event.backward);
  EXPECT_EQ(event.reason, "incompatible_strides");
  EXPECT_EQ(event.path, LayoutPath::kMaterialize);
  ASSERT_EQ(event.copies.size(), 1);
  EXPECT_EQ(event.copies.front().kind, CopyKind::kGather);
  CheckValues(packed, {3, 6, 4, 7, 5, 8});
  packed->Fill(-1.f);
  CheckValues(x, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
}

TEST_P(ReshapeTest, SharedAndExplicitlyPackedGradients) {
  LayoutGuard guard({true, false, nullptr, true});
  for (int branch = 0; branch < 3; ++branch) {
    auto x = Range({4, 8})->RequiresGrad();
    auto s = x->Slice(1, 0, 8, 2);
    const auto before = CurrentLayoutCounts();
    auto dense = s->Contiguous();
    EXPECT_FALSE(dense->SharesStorageWith(*s));
    EXPECT_EQ(dense->Contiguous().get(), dense.get());
    // Leave the explicit copy unused on both sharing paths.
    auto flat = branch == 0   ? s->View({-1})
                : branch == 1 ? s->Reshape({16})
                              : dense->View({16});
    EXPECT_EQ(flat->SharesStorageWith(*x), branch != 2);
    EXPECT_EQ(CurrentLayoutCounts().copies, before.copies + 1);
    EXPECT_EQ(CurrentLayoutCounts().bytes, before.bytes + 16 * sizeof(float));
    auto loss = flat->Mul(Range({16}, 1))->Sum(-1);
    CheckValues(loss, {2720});
    loss->Backward();
    std::vector<float> expected(32, 0);
    for (int k = 0; k < 16; ++k) expected[2 * k] = k + 1;
    CheckValues(x->grad(), expected);
  }
}

TEST_P(ReshapeTest, CopiedReshapeBackpropagatesToOriginalBase) {
  auto x = Range({4, 3})->RequiresGrad();
  Ptr loss;
  {
    LayoutGuard guard({true, false, nullptr, true});
    auto v = x->Narrow(0, 1, 2)->Transpose(0, 1);
    auto unused = v->Contiguous();
    auto y = v->Reshape({-1});
    EXPECT_FALSE(y->SharesStorageWith(*unused));
    loss = y->Mul(Range({6}, 1))->Sum(-1);
  }
  CheckValues(loss, {128});
  loss->Backward();
  CheckValues(x->grad(), {0, 0, 0, 1, 3, 5, 2, 4, 6, 0, 0, 0});
}

TEST_P(ReshapeTest, BackwardPacksIncompatibleSeed) {
  auto log = std::make_shared<Feedback>(8);
  LayoutGuard guard({true, false, log, true});
  auto x = Range({6})->RequiresGrad();
  auto seed = Range({3, 2}, 1)->Transpose(0, 1);
  x->View({2, 3})->Backward(seed);
  ASSERT_TRUE(x->grad());
  EXPECT_FALSE(x->grad()->SharesStorageWith(*seed));
  int gathers = 0;
  for (const auto &event : log->records) {
    if (event.op != "Reshape") continue;
    EXPECT_TRUE(event.backward);
    ASSERT_EQ(event.copies.size(), 1);
    EXPECT_EQ(event.copies.front().kind, CopyKind::kGather);
    ++gathers;
  }
  EXPECT_EQ(gathers, 1);
  CheckValues(x->grad(), {1, 3, 5, 2, 4, 6});
  CheckValues(seed, {1, 3, 5, 2, 4, 6});
}

TEST_P(ReshapeTest, RejectShapeErrorsBeforeCopying) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range({2, 3})->Transpose(0, 1);
  auto empty = Range({0, 3});
  const auto before = CurrentLayoutCounts();
  for (auto op : {&Tensor::View, &Tensor::Reshape}) {
    auto reject = [&](const Ptr &t, const Shape &dims, const char *reason) {
      try {
        ((*t).*op)(dims);
        FAIL() << "Expected " << reason;
      } catch (const std::invalid_argument &error) {
        EXPECT_NE(std::string(error.what()).find(reason), std::string::npos)
            << error.what();
      }
    };
    reject(x, {-1, -1}, "only one");
    reject(x, {INT64_MIN, 3}, "negative");
    reject(x, {4, 2}, "element count");
    reject(x, {-1, 4}, "divisible");
    reject(x, {}, "element count");
    reject(x, {-1, 0}, "element count");
    reject(empty, {-1, 0}, "ambiguous");
    EXPECT_THROW(((*x).*op)({INT64_MAX, 2, -1}), std::overflow_error);
    EXPECT_THROW(((*empty).*op)({0, INT64_MAX, 2}), std::overflow_error);
  }
  EXPECT_THROW(x->Flatten(0, 2), std::out_of_range);
  EXPECT_THROW(x->Flatten(1, 0), std::invalid_argument);
  EXPECT_THROW(x->Squeeze(0), std::invalid_argument);
  EXPECT_THROW(x->Unsqueeze(-4), std::out_of_range);
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
}

TEST_P(ReshapeTest, InferAgainForEveryInput) {
  LayoutGuard guard({true, false, nullptr, true});
  auto op = std::make_shared<autograd::NoOp>(Shape{-1, 2});
  auto x = Range({3, 4})->Slice(1, 0, 4, 2);
  auto y = Range({8});
  CheckAlias(op->Apply({x})[0], x, {3, 2}, {4, 2});
  CheckAlias(op->Apply({y})[0], y, {4, 2}, {2, 1});
  if (IsAccelerator()) {
    Shape wide{1, 1, 1, 1, 1, 1, 1, 1, 6};
    EXPECT_THROW(x->View(wide), std::invalid_argument);
    EXPECT_THROW(x->Reshape(wide), std::invalid_argument);
  }
}

INFINI_TRAIN_REGISTER_TEST(ReshapeTest);
}  // namespace infini_train
