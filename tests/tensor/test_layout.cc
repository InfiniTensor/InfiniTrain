#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
using test::ExpectTensorFloatEqual;
using Shape = std::vector<int64_t>;

class LayoutTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Sequence(Shape dims, float start = 0.f) {
    std::vector<float> data(TensorLayout::Count(dims));
    std::iota(data.begin(), data.end(), start);
    return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }
};

TEST_P(LayoutTest, NestedOffsetLifetimeAndWrite) {
  auto a = Sequence({3, 4});
  auto v = a->Narrow(0, 1, 2)->Slice(-1, 1, 4, 2)->Transpose(0, -1);
  EXPECT_TRUE(a->SharesStorage(*v));
  EXPECT_EQ(v->StorageOffset(), 5u);
  EXPECT_EQ(v->Strides(), (Shape{2, 4}));
  EXPECT_FALSE(v->IsContiguous());
  EXPECT_EQ(v->Detach()->Strides(), v->Strides());
  auto packed = v->Contiguous();
  EXPECT_FALSE(a->SharesStorage(*packed));
  EXPECT_EQ(packed.get(), packed->Contiguous().get());
  v->Fill(-2.f);
  ExpectTensorFloatEqual(a, {0, 1, 2, 3, 4, -2, 6, -2, 8, -2, 10, -2});
  a.reset();
  ExpectTensorFloatEqual(v, -2.f);
  ExpectTensorFloatEqual(packed, {5, 9, 7, 11});
}

TEST_P(LayoutTest, CompatibleAndCopy) {
  auto a = Sequence({2, 3, 4});
  auto t = a->Permute({1, 0, -1});
  auto r = t->Reshape({-1, 4});
  EXPECT_FALSE(r->SharesStorage(*a));
  ExpectTensorFloatEqual(r, {0,  1,  2,  3,  12, 13, 14, 15, 4,  5,  6,  7,
                             16, 17, 18, 19, 8,  9,  10, 11, 20, 21, 22, 23});
  auto stepped = a->Slice(-1, 0, 4, 2)->View({3, -1});
  EXPECT_TRUE(stepped->SharesStorage(*a));
  EXPECT_EQ(stepped->Strides(), (Shape{8, 2}));
  auto q = a->Narrow(-1, 0, 2)->View({6, 1, 2});
  EXPECT_EQ(q->Strides(), (Shape{4, 2, 1}));
  EXPECT_TRUE(t->Transpose(0, 1)->IsContiguous());
  EXPECT_TRUE(
      a->Unsqueeze(0)->Transpose(0, 2)->Transpose(0, 2)->IsContiguous());
}
TEST_P(LayoutTest, ScalarEmptyNegativeBounds) {
  auto a = Sequence({2, 3});
  EXPECT_EQ(a->Slice(1, -2, 99)->StorageOffset(), 1u);
  auto empty = a->Narrow(0, 2, 0);
  EXPECT_TRUE(empty->IsContiguous());
  EXPECT_EQ(empty->View({-1})->NumElements(), 0u);
  EXPECT_EQ(empty->Chunk(4).size(), 4u);
  auto scalar = a->Slice(0, 0, 1)->Slice(1, 0, 1)->View({});
  EXPECT_EQ(scalar->NumElements(), 1u);
  EXPECT_EQ(scalar->Expand({2, 3})->Strides(), (Shape{0, 0}));
}
TEST_P(LayoutTest, StridedDestinationAndOverlap) {
  auto a = Sequence({2, 3});
  a->Transpose(0, 1)->CopyFrom(Sequence({3, 2}, 10));
  ExpectTensorFloatEqual(a, {10, 12, 14, 11, 13, 15});
  a->Slice(1, 1, 3)->CopyFrom(a->Slice(1, 0, 2));
  ExpectTensorFloatEqual(a, {10, 10, 12, 11, 11, 13});
  a->Slice(1, 0, 1)->Expand({-1, 3})->Fill(7.f);
  ExpectTensorFloatEqual(a, {7, 10, 12, 7, 11, 13});
}

TEST_P(LayoutTest, ExpandSliceGradientAndSgd) {
  auto p = Sequence({2, 3}, 1)->RequiresGrad();
  auto alias = p->Transpose(0, 1);
  auto y = alias->Narrow(0, 1, 1)->Expand({3, 4, -1});
  y->Backward(Sequence({3, 4, 2}, 1));
  ASSERT_NE(p->grad(), nullptr);
  ExpectTensorFloatEqual(p->grad(), {0, 144, 0, 0, 156, 0});
  optimizers::SGD opt(std::vector<std::shared_ptr<Tensor>>{p}, 0.25f);
  opt.Step();
  ExpectTensorFloatEqual(alias, {1, 4, -34, -34, 3, 6});
}
TEST_P(LayoutTest, PermuteReshapeBackward) {
  auto x = Sequence({2, 2, 3})->RequiresGrad();
  x->Permute({2, 0, 1})->Reshape({3, 4})->Backward(Sequence({3, 4}));
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), {0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11});
}

TEST_P(LayoutTest, SplitWithUnusedOutputs) {
  auto x = Sequence({2, 5})->RequiresGrad();
  auto parts = x->Chunk(3, -1);
  ASSERT_EQ(parts.size(), 3u);
  EXPECT_EQ(parts[2]->Dims(), (Shape{2, 1}));
  EXPECT_TRUE(parts[1]->SharesStorage(*x));
  parts[1]->Backward(Sequence({2, 2}, 1));
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), {0, 0, 1, 2, 0, 0, 0, 3, 4, 0});
}

TEST_P(LayoutTest, UnusedViewDoesNotBlockGradient) {
  auto x = Sequence({2, 3})->RequiresGrad();
  auto t = x->Transpose(0, 1);
  auto unused = t->Reshape({6});
  EXPECT_FALSE(unused->SharesStorage(*t));
  t->Mul(2.f)->Backward(Sequence({3, 2}, 1));
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), {2, 6, 10, 4, 8, 12});
}
TEST_P(LayoutTest, AliasBranchGradient) {
  auto x = Sequence({2, 3}, 1)->RequiresGrad();
  auto a = x->Narrow(1, 0, 2);
  auto b = x->Narrow(1, 1, 2);
  a->Mul(b)->Backward(Sequence({2, 2}, 1));
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), {2, 7, 4, 15, 36, 20});
}
TEST_P(LayoutTest, GemmAndLinear) {
  auto a = Sequence({3, 2}, 1)->Transpose(0, 1);
  auto b = Sequence({2, 4}, 1)->Narrow(1, 0, 3);
  StrideFeedback::Drain();
  StrideFeedback::Enable(true);
  auto m = a->Matmul(b->Transpose(0, 1));
  auto y = std::make_shared<autograd::Linear>()->Apply({a, b})[0];
  auto events = StrideFeedback::Drain();
  StrideFeedback::Enable(false);
  EXPECT_GE(events.size(), 4u);
  if (GetDevice().type() == Device::DeviceType::kCUDA)
    for (const auto &event : events) EXPECT_FALSE(event.copied);
  ExpectTensorFloatEqual(m, {22, 58, 28, 76});
  ExpectTensorFloatEqual(y, {22, 58, 28, 76});
}

TEST_P(LayoutTest, CastAndFeedback) {
  auto x = Sequence({2, 3})->Transpose(0, 1);
  auto cast = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
  ExpectTensorFloatEqual(std::make_shared<Tensor>(cast->To(DataType::kFLOAT32)),
                         {0, 3, 1, 4, 2, 5});
  StrideFeedback::Drain();
  StrideFeedback::Enable(true);
  StrideFeedback::ForceDense(true);
  auto y = x->Neg();
  StrideFeedback::ForceDense(false);
  StrideFeedback::Enable(false);
  auto events = StrideFeedback::Drain();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_TRUE(events[0].copied);
  EXPECT_EQ(events[0].reason, "forced dense");
  ExpectTensorFloatEqual(y, {0, -3, -1, -4, -2, -5});
}

TEST_P(LayoutTest, PackedRotaryStridedAndUnusedGradients) {
  // Two query heads share one key and value head. Rotate each pair by 90
  // degrees.
  auto x = Sequence({1, 2, 8}, 1)->RequiresGrad();
  auto f =
      std::make_shared<Tensor>(std::vector<float>{0, 1, 0, 1}.data(),
                               Shape{2, 1, 2}, DataType::kFLOAT32, GetDevice());
  StrideFeedback::ForceDense(true);
  EXPECT_TRUE(TryPackedRotary(x, f, 2, 1).empty());
  StrideFeedback::ForceDense(false);
  EXPECT_TRUE(TryPackedRotary(x, f, 3, 1).empty());
  auto result = TryPackedRotary(x, f, 2, 1);
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    EXPECT_TRUE(result.empty());
    return;
  }
  ASSERT_EQ(result.size(), 3u);
  ExpectTensorFloatEqual(result[0], {-2, 1, -10, 9, -4, 3, -12, 11});
  ExpectTensorFloatEqual(result[1], {-6, 5, -14, 13, -6, 5, -14, 13});
  ExpectTensorFloatEqual(result[2], {7, 8, 15, 16, 7, 8, 15, 16});
  result[1]->Transpose(-2, -1)->Backward(Sequence({1, 2, 2, 2}, 1));
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(),
                         {0, 0, 0, 0, 10, -6, 0, 0, 0, 0, 0, 0, 12, -8, 0, 0});
}

TEST_P(LayoutTest, PackedRotaryBranchReduction) {
  auto x = Sequence({1, 1, 8}, 1)->RequiresGrad();
  auto f = Sequence({1, 1, 2});
  auto result = TryPackedRotary(x, f, 2, 1);
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    EXPECT_TRUE(result.empty());
    return;
  }
  ASSERT_EQ(result.size(), 3u);
  auto y = result[0]->Add(result[1])->Add(result[2])->Add(result[1]);
  y->Backward(Sequence({1, 2, 1, 2}, 1));
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), {2, -1, 4, -3, 12, -8, 4, 6});
}

TEST_P(LayoutTest, InvalidViewsAndMutation) {
  ONLY_CPU();
  auto x = Sequence({2, 3});
  EXPECT_DEATH(x->Transpose(0, 1)->View({6}), "incompatible");
  EXPECT_DEATH(x->Permute({1, -1}), "Duplicate");
  EXPECT_DEATH(x->Expand({2, 4}), "singleton");
  EXPECT_DEATH(x->Slice(0, 0, 2, 0), "positive");
  EXPECT_DEATH(x->View({-1, -1}), "inferred");
  EXPECT_DEATH(x->Narrow(0, 1, 2), "Check failed");
  EXPECT_DEATH(x->Narrow(0, 0, 1)->Expand({2, 3})->CopyFrom(x), "overlapping");
  x->RequiresGrad();
  auto y = x->Mul(x);
  x->Detach()->Fill(1.f);
  EXPECT_DEATH(y->Backward(Sequence({2, 3})), "modified in-place");
}
INFINI_TRAIN_REGISTER_TEST(LayoutTest);
