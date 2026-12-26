#include <stdint.h>

#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class TensorViewTest : public InfiniTrainTest {};

TEST_P(TensorViewTest, ValueTensorsCanBeFilledAndCastWithoutAnOwningPointer) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(-1.f);
  auto value = base->Narrow(0, 1, 2)->To(GetDevice());
  ASSERT_TRUE(value.SharesStorage(*base));
  ASSERT_EQ(value.StorageOffset(), 1);
  value.Fill(2.5f);
  auto rounded = value.To(DataType::kBFLOAT16);
  EXPECT_FALSE(rounded.SharesStorage(*base));
  value.Fill(0.f);
  ExpectTensorFloatEqual(base, {-1, 0, 0, -1});
  auto restored = std::make_shared<Tensor>(rounded.To(DataType::kFLOAT32));
  ExpectTensorFloatEqual(restored, {2.5f, 2.5f});
}

TEST_P(TensorViewTest, StridedViewSharesStorageAndPreservesLogicalOrder) {
  float data[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto odd = x->Slice(-1, 1, 4, 2);
  EXPECT_TRUE(odd->SharesStorage(*x));
  EXPECT_EQ(odd->StorageOffset(), 1);
  EXPECT_EQ(odd->Strides(), (std::vector<int64_t>{4, 2}));
  EXPECT_FALSE(odd->IsContiguous());
  auto flat = odd->View({-1});
  EXPECT_TRUE(flat->SharesStorage(*x));
  ExpectTensorFloatEqual(flat->Contiguous(), {1, 3, 5, 7, 9, 11});
  auto transposed = odd->Permute({1, 0});
  EXPECT_THROW(transposed->View({6}), std::invalid_argument);
  auto packed = transposed->Reshape({6});
  EXPECT_FALSE(packed->SharesStorage(*x));
  ExpectTensorFloatEqual(packed, {1, 5, 9, 3, 7, 11});
  auto parts = transposed->Chunk(2, 1);
  ASSERT_EQ(parts.size(), 2);
  parts.back()->Fill(17.f);
  ExpectTensorFloatEqual(x, {0, 1, 2, 3, 4, 5, 6, 7, 8, 17, 10, 17});
  EXPECT_EQ(odd->Split(2, 0).size(), 2);
  auto empty = x->Narrow(0, 3, 0);
  EXPECT_EQ(empty->NumElements(), 0);
  EXPECT_TRUE(empty->IsContiguous());
  EXPECT_THROW(x->Permute({0, 0}), std::invalid_argument);
  EXPECT_THROW(x->Slice(1, 0, 3, 0), std::invalid_argument);
}

TEST_P(TensorViewTest, EmptySlicesPreserveRepresentableStorageOffsets) {
  const float data[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto middle = x->Transpose(0, 1)->Narrow(1, 2, 0);
  EXPECT_TRUE(middle->SharesStorage(*x));
  EXPECT_TRUE(middle->IsContiguous());
  EXPECT_EQ(middle->StorageOffset(), 8);
  EXPECT_EQ(middle->Strides(), (std::vector<int64_t>{1, 4}));
  EXPECT_EQ(middle->NumElements(), 0);
  auto odd = x->Slice(1, 1, 4, 2);
  EXPECT_EQ(odd->StorageSize(), 12);
  EXPECT_EQ(odd->Narrow(0, 1, 0)->StorageOffset(), 5);
  EXPECT_EQ(odd->Narrow(1, 1, 0)->StorageOffset(), 3);
  EXPECT_EQ(x->Narrow(0, 3, 0)->StorageOffset(), 12);
  EXPECT_EQ(odd->Narrow(0, 3, 0)->StorageOffset(), 12);
  EXPECT_THROW(odd->Alias({0}, {1}, 12), std::out_of_range);
  EXPECT_THROW(odd->Alias({1}, {1}, 11), std::out_of_range);
  ExpectTensorFloatEqual(x, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
}

TEST_P(TensorViewTest, CopyOverlappingSlicesAndKeepParentStorageAlive) {
  const float raw[]{0, 1, 2, 3, 4, 5};
  auto base = std::make_shared<Tensor>(raw, std::vector<int64_t>{6},
                                       DataType::kFLOAT32, GetDevice());
  auto src = base->Narrow(0, 0, 4);
  auto dst = base->Narrow(0, 1, 4);
  dst->CopyFrom(src);
  ExpectTensorFloatEqual(base, {0, 0, 1, 2, 3, 5});
  src->CopyFrom(dst);
  ExpectTensorFloatEqual(base, {0, 1, 2, 3, 3, 5});

  auto broadcast = base->Narrow(0, 1, 1)->Expand({4});
  EXPECT_THROW(broadcast->CopyFrom(src), std::invalid_argument);
  EXPECT_THROW(base->Alias({3}, {3}), std::out_of_range);
  EXPECT_THROW(base->Alias({2}, {-1}), std::invalid_argument);
  EXPECT_THROW(base->Alias({2, 2}, {1}), std::out_of_range);
  EXPECT_THROW(base->Narrow(0, 6, 1), std::out_of_range);
  auto child = base->Slice(0, 1, 6, 2)->Detach();
  src.reset();
  dst.reset();
  broadcast.reset();
  base.reset();
  ExpectTensorFloatEqual(child->Contiguous(), {1, 3, 5});
}

TEST_P(TensorViewTest, ExpandReducesSeparateLeadingAndTrailingAxes) {
  const float data[]{1, 2};
  const float grad[]{2, 1, -5, 3, -2, 4, 0, 8, 6, -4, 7, 5};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{1, 2, 1},
                                    DataType::kFLOAT32, GetDevice());
  x->RequiresGrad();
  auto y = x->Expand({2, 2, 3});
  EXPECT_TRUE(y->SharesStorage(*x));
  EXPECT_EQ(y->Strides(), (std::vector<int64_t>{0, 1, 0}));
  y->Backward(std::make_shared<Tensor>(grad, y->Dims(), DataType::kFLOAT32,
                                       GetDevice()));
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  ExpectTensorFloatEqual(x->grad(), {12, 13});
}

TEST_P(TensorViewTest, BroadcastViewAccumulatesGradientsAndUpdatesParameter) {
  float values[]{2, 7, 3, 11};
  auto param = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice());
  param->RequiresGrad();
  auto e = param->Slice(1, 0, 1)->Expand({2, 3});
  EXPECT_EQ(e->Strides(), (std::vector<int64_t>{2, 0}));
  ExpectTensorFloatEqual(e->Mul(2.f), {4, 4, 4, 6, 6, 6});
  auto g = std::make_shared<Tensor>(e->Dims(), e->Dtype(), GetDevice());
  g->Fill(1.f);
  e->Backward(g);
  ASSERT_NE(param->grad(), nullptr);
  ExpectTensorFloatEqual(param->grad()->Contiguous(), {3, 0, 3, 0});
  optimizers::SGD optimizer(std::vector<std::shared_ptr<Tensor>>{param}, 0.5f);
  optimizer.Step();
  ExpectTensorFloatEqual(param, {0.5f, 7, 1.5f, 11});
}

TEST_P(TensorViewTest, OptimizerUpdatesOnlyViewFootprint) {
  float v[]{1, 11, 3, 13, 5, 15};
  auto base = std::make_shared<Tensor>(v, std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice());
  auto p = base->Slice(1, 0, 1)->Detach()->RequiresGrad();
  auto g = std::make_shared<Tensor>(p->Dims(), p->Dtype(), GetDevice());
  g->Fill(2.f);
  p->set_grad(g);
  optimizers::SGD sgd(std::vector<std::shared_ptr<Tensor>>{p}, .5f);
  sgd.Step();
  ExpectTensorFloatEqual(base, {0, 11, 2, 13, 4, 15});
  optimizers::Adam adam(std::vector<std::shared_ptr<Tensor>>{p}, .25f);
  adam.Step();
  ExpectTensorNear(base, {-.25, 11, 1.75, 13, 3.75, 15}, 1e-5f);
}

TEST_P(TensorViewTest, UnusedChunkAndSharedConsumerGradients) {
  float values[] = {1, 2, 3, 4, 5, 6};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  x->RequiresGrad();
  auto chunks = x->Chunk(3, 1);
  auto y = chunks[1]->Add(chunks[1]);
  auto g = std::make_shared<Tensor>(y->Dims(), y->Dtype(), GetDevice());
  g->Fill(1.f);
  y->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), {0, 2, 0, 0, 2, 0});
  ExpectTensorFloatEqual(g, {1, 1});
}

INFINI_TRAIN_REGISTER_TEST(TensorViewTest);
}  // namespace
}  // namespace infini_train::test
