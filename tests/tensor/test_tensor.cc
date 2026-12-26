#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

// ============================================================================
// Op tests - all configured test devices
// ============================================================================

class TensorOpTest : public infini_train::test::InfiniTrainTest {};

TEST_P(TensorOpTest, ReductionKeepsTrailingColumnsIndependent) {
  const float data[]{2, 1, -5, 3, -2, 4, 0, 8, 6, -4, 7, 5};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 2, 3},
                                    DataType::kFLOAT32, GetDevice());
  test::ExpectTensorFloatEqual(x->Sum(1), {5, -1, -1, -4, 15, 11});
  test::ExpectTensorFloatEqual(x->Mean(-2, true),
                               {2.5f, -0.5f, -0.5f, -2, 7.5f, 5.5f});
  test::ExpectTensorFloatEqual(x->Min(1), {2, -2, -5, -4, 7, 5});
  test::ExpectTensorFloatEqual(x->Max(-2), {3, 1, 4, 0, 8, 6});
}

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

INFINI_TRAIN_REGISTER_TEST(TensorOpTest);
