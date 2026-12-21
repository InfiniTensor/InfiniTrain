#include <stdint.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class ExpandTest : public test::InfiniTrainTest {
 protected:
  using Ptr = std::shared_ptr<Tensor>;
  using Shape = std::vector<int64_t>;

  Ptr Make(const Shape &dims, const std::vector<float> &values) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }

  static void Check(const Ptr &tensor, const Shape &dims,
                    const std::vector<float> &values) {
    ASSERT_TRUE(tensor);
    ASSERT_EQ(tensor->Dims(), dims);
    test::ExpectTensorNear(tensor, values, 0.f);
  }
};

TEST_P(ExpandTest, BroadcastTrainingStep) {
  auto p = Make({4, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})->RequiresGrad();
  auto b = Make({1, 2}, {0, 0})->RequiresGrad();
  auto w = Make({3, 2}, {1, 2, 3, 4, 5, 6});
  optimizers::SGD optimizer(NamedParameterList{{"p", p}, {"b", b}}, 0.125f);
  auto log = std::make_shared<Feedback>(64);
  Ptr loss, v, e;
  const auto pv = p->StorageVersion();
  const auto bv = b->StorageVersion();
  {
    LayoutGuard guard({true, false, log, true});
    const auto before = CurrentLayoutCounts();
    auto u = p->Narrow(0, 1, 2);
    v = u->Transpose(0, 1);
    e = b->Expand({3, 2});
    EXPECT_EQ(before.copies, CurrentLayoutCounts().copies);
    EXPECT_TRUE(u->SharesStorageWith(*p));
    EXPECT_TRUE(u->IsContiguous());
    EXPECT_EQ(u->StorageOffset(), 3);
    EXPECT_TRUE(v->SharesStorageWith(*p));
    EXPECT_EQ(v->StorageOffset(), 3);
    EXPECT_EQ(v->Strides(), (Shape{1, 3}));
    EXPECT_TRUE(e->SharesStorageWith(*b));
    EXPECT_EQ(e->StorageOffset(), 0);
    EXPECT_EQ(e->Strides(), (Shape{0, 1}));
    Check(v, {3, 2}, {3, 6, 4, 7, 5, 8});
    Check(e, {3, 2}, {0, 0, 0, 0, 0, 0});
    auto y = v->Add(e);
    EXPECT_FALSE(y->HasExternalWriter());
    EXPECT_FALSE(y->SharesStorageWith(*p));
    EXPECT_FALSE(y->SharesStorageWith(*b));
    Check(y, {3, 2}, {3, 6, 4, 7, 5, 8});
    loss = y->Mul(w)->Sum(-1)->Sum(-1);
  }
  Check(loss, {}, {128});
  loss->Backward();
  Check(p->grad(), {4, 3}, {0, 0, 0, 1, 3, 5, 2, 4, 6, 0, 0, 0});
  Check(b->grad(), {1, 2}, {9, 12});
  EXPECT_FALSE(w->grad());
  EXPECT_EQ(p->StorageVersion(), pv);
  EXPECT_EQ(b->StorageVersion(), bv);
  optimizer.Step();
  EXPECT_EQ(p->StorageVersion(), pv + 1);
  EXPECT_EQ(b->StorageVersion(), bv + 1);
  Check(p, {4, 3},
        {0, 1, 2, 2.875f, 3.625f, 4.375f, 5.75f, 6.5f, 7.25f, 9, 10, 11});
  Check(b, {1, 2}, {-1.125f, -1.5f});
  Check(v, {3, 2}, {2.875f, 5.75f, 3.625f, 6.5f, 4.375f, 7.25f});
  Check(e, {3, 2}, {-1.125f, -1.5f, -1.125f, -1.5f, -1.125f, -1.5f});
  bool add = false;
  for (const auto &r : log->records) {
    if (r.op == "Add" && !r.backward) {
      add = true;
      EXPECT_EQ(r.path, LayoutPath::kDirect);
      EXPECT_EQ(r.kernel, "AddForward");
      EXPECT_EQ(r.reason, "stride_supported");
      EXPECT_TRUE(r.copies.empty());
      ASSERT_GE(r.arguments.size(), 2);
      EXPECT_TRUE(r.arguments[1].overlapping);
    }
  }
  EXPECT_TRUE(add);
}

TEST_P(ExpandTest, OffsetLeadingAndUnchangedAxes) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({2, 4}, {0, 1, 2, 3, 4, 5, 6, 7})->RequiresGrad();
  auto s = p->Slice(1, 1, 2);
  auto same = s->Expand({1, -1, -1});
  EXPECT_EQ(same->Strides(), (Shape{8, 4, 1}));
  auto e = same->Expand({2, 3, -1, 2});
  EXPECT_TRUE(e->SharesStorageWith(*p));
  EXPECT_EQ(e->StorageOffset(), 1);
  EXPECT_EQ(e->Strides(), (Shape{0, 0, 4, 0}));
  Check(e, {2, 3, 2, 2}, {1, 1, 5, 5, 1, 1, 5, 5, 1, 1, 5, 5,
                          1, 1, 5, 5, 1, 1, 5, 5, 1, 1, 5, 5});
  auto seed =
      Make({2, 1, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8})->Expand({-1, 3, -1, -1});
  e->Backward(seed);
  Check(p->grad(), {2, 4}, {0, 42, 0, 0, 0, 66, 0, 0});
}

TEST_P(ExpandTest, ReducesOnlyAxesIntroducedByEachNode) {
  LayoutGuard guard({true, false, nullptr, true});
  auto b = Make({1, 2, 1}, {2, -1})->RequiresGrad();
  auto e = b->Expand({2, -1, 1})->Expand({-1, -1, 3});
  EXPECT_EQ(e->Strides(), (Shape{0, 1, 0}));
  Check(e, {2, 2, 3}, {2, 2, 2, -1, -1, -1, 2, 2, 2, -1, -1, -1});
  auto w = Make({2, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  auto loss = e->Mul(w)->Sum(-1)->Sum(-1)->Sum(-1);
  Check(loss, {}, {12});
  loss->Backward();
  Check(b->grad(), {1, 2, 1}, {30, 48});
}

TEST_P(ExpandTest, ScalarAndTransposedSeed) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Make({}, {2})->RequiresGrad();
  auto e = x->Expand({})->Expand({1, 2, 3});
  EXPECT_TRUE(e->SharesStorageWith(*x));
  EXPECT_EQ(e->Strides(), (Shape{0, 0, 0}));
  Check(e, {1, 2, 3}, {2, 2, 2, 2, 2, 2});
  auto seed = Make({1, 3, 2}, {1, 2, 3, 4, 5, 6})->Transpose(1, 2);
  e->Backward(seed);
  Check(x->grad(), {}, {21});
  Check(seed, {1, 2, 3}, {1, 3, 5, 2, 4, 6});
}

TEST_P(ExpandTest, NoWriteThroughOverlappingDestination) {
  auto log = std::make_shared<Feedback>(32);
  LayoutGuard guard({true, true, log, true});
  auto b = Make({1, 2}, {2, -1});
  auto e = b->Expand({3, -1});
  auto src = Make({3, 2}, {1, 2, 3, 4, 5, 6});
  auto version = b->StorageVersion();
  EXPECT_THROW(e->BeginWrite(), std::logic_error);
  EXPECT_THROW(e->Fill(9.f), std::logic_error);
  EXPECT_THROW(e->CopyFrom(src), std::logic_error);
  EXPECT_THROW(e->Detach()->Transpose(0, 1)->Fill(3.f), std::logic_error);
  EXPECT_THROW(e->View({3, 1, 2})->Fill(3.f), std::logic_error);
  EXPECT_THROW(e->DataPtr(), std::logic_error);
  const float host[6] = {};
  EXPECT_THROW(e->CopyFromHost(host, sizeof(host)), std::invalid_argument);
  e->CopyFrom(e);
  EXPECT_EQ(b->StorageVersion(), version);
  Check(b, {1, 2}, {2, -1});
  auto copy = e->Reshape({6});
  EXPECT_FALSE(copy->SharesStorageWith(*b));
  Check(copy, {6}, {2, -1, 2, -1, 2, -1});
  e->Narrow(0, 1, 1)->Fill(7.f);
  EXPECT_EQ(b->StorageVersion(), version + 1);
  Check(e, {3, 2}, {7, 7, 7, 7, 7, 7});
}

TEST_P(ExpandTest, EmptyExpansionAndZeroReduction) {
  LayoutGuard guard({true, false, nullptr, true});
  auto b = Make({1, 2}, {4, 5})->RequiresGrad();
  auto e = b->Expand({0, -1});
  EXPECT_TRUE(e->SharesStorageWith(*b));
  EXPECT_EQ(e->Strides(), (Shape{0, 1}));
  EXPECT_EQ(e->Dims(), (Shape{0, 2}));
  EXPECT_TRUE(e->IsContiguous());
  EXPECT_EQ(e->ReadLayout().data, nullptr);
  e->Fill(8.f);
  EXPECT_EQ(b->StorageVersion(), 0);
  auto empty = Make({0, 2}, {});
  EXPECT_THROW(empty->Expand({1, 2}), std::invalid_argument);
  EXPECT_EQ(empty->Expand({2, -1, -1})->Strides(), (Shape{0, 2, 1}));
  e->Backward(empty);
  Check(b->grad(), {1, 2}, {0, 0});
}

TEST_P(ExpandTest, RejectsBadShapeOrPolicy) {
  auto x = Make({1, 2}, {1, 2});
  EXPECT_THROW(x->Expand({3, 2}), std::logic_error);
  LayoutGuard guard({true, false, nullptr, true});
  const auto before = CurrentLayoutCounts();
  EXPECT_THROW(x->Expand({2}), std::invalid_argument);
  EXPECT_THROW(x->Expand({-1, 1, 2}), std::invalid_argument);
  EXPECT_THROW(x->Expand({-2, -1}), std::invalid_argument);
  EXPECT_THROW(x->Expand({2, 3}), std::invalid_argument);
  EXPECT_THROW(x->Expand({INT64_MAX, -1}), std::overflow_error);
  auto integer =
      std::make_shared<Tensor>(Shape{1}, DataType::kINT64, GetDevice());
  EXPECT_THROW(integer->Expand({2}), std::invalid_argument);
  if (IsAccelerator())
    EXPECT_THROW(x->Expand(Shape(9, 2)), std::invalid_argument);
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  EXPECT_EQ(x->StorageVersion(), 0);
}
INFINI_TRAIN_REGISTER_TEST(ExpandTest);
}  // namespace infini_train
