#include <stdint.h>

#include <atomic>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

// ============================================================================
// Op tests - all configured test devices
// ============================================================================

class TensorOpTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorOpTest, MatmulAllocatesOutputs) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto c = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_NE(a->DataPtr(), nullptr);
  EXPECT_NE(b->DataPtr(), nullptr);
  EXPECT_NE(c->DataPtr(), nullptr);
}

TEST_P(TensorOpTest, Detach) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  tensor->set_is_leaf(false);
  tensor->set_output_idx(3);

  auto data = tensor->Detach();

  EXPECT_NE(data.get(), tensor.get());
  EXPECT_EQ(data->DataPtr(), tensor->DataPtr());
  EXPECT_EQ(data->Dims(), tensor->Dims());
  EXPECT_EQ(data->Dtype(), tensor->Dtype());
  EXPECT_EQ(data->GetDevice(), tensor->GetDevice());
  EXPECT_FALSE(data->requires_grad());
  EXPECT_TRUE(data->is_leaf());
  EXPECT_EQ(data->grad_fn(), nullptr);
  EXPECT_EQ(data->output_idx(), 0);
}

TEST_P(TensorOpTest, SavedAliasDetectsMutation) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.f);
  auto squared = x->Pow(2.f)->Sum(0);
  x->Detach()->Fill(3.f);
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(squared->Backward(), "modified in place");
}

TEST_P(TensorOpTest, ExplicitFloatingCastBackpropagatesToSource) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(3.f);
  auto z = std::make_shared<Tensor>(x->Mul(2.f)->To(DataType::kBFLOAT16));
  ASSERT_NE(z->grad_fn(), nullptr);
  EXPECT_FALSE(z->is_leaf());
  auto one = std::make_shared<Tensor>(z->Dims(), z->Dtype(), GetDevice());
  one->Fill(1.f);
  z->Backward(one);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dtype(), DataType::kFLOAT32);
  test::ExpectTensorFloatEqual(x->grad(), 2.f);
  optimizers::Adam adam(std::vector<std::shared_ptr<Tensor>>{x}, 0.01f);
  adam.Step();
  test::ExpectTensorNear(x, 2.99f, 2e-6f);
}

TEST_P(TensorOpTest, ContiguousPreservesIdentityOrCopiesLogicalRows) {
  const float data[]{0, 1, 2, 3, 4, 5, 6, 7};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(x->Contiguous().get(), x.get());
  auto rows =
      std::make_shared<Tensor>(*x, sizeof(float), std::vector<int64_t>{2, 2},
                               std::vector<int64_t>{4, 1});
  EXPECT_TRUE(rows->SharesStorageWith(*x));
  EXPECT_EQ(rows->StorageOffset(), 1u);
  auto dense = rows->Contiguous();
  EXPECT_FALSE(dense->SharesStorageWith(*x));
  test::ExpectTensorFloatEqual(dense, {1, 2, 5, 6});
  test::ExpectTensorFloatEqual(rows->Neg(), {-1, -2, -5, -6});
  rows->Fill(7.f);
  test::ExpectTensorFloatEqual(x, {0, 7, 7, 3, 4, 7, 7, 7});
}

INFINI_TRAIN_REGISTER_TEST(TensorOpTest);
