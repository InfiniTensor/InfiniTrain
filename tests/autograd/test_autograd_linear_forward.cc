#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradLinearForwardTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradLinearForwardTest, LinearForward) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(2.0f);
  auto linear_fn = std::make_shared<autograd::Linear>();
  auto result = linear_fn->Apply({input, weight, bias});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 4}));
  test::ExpectTensorFloatEqual(result[0], 5.0f);
}

TEST_P(AutogradLinearForwardTest, LinearNoBias) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{1, 3},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto linear_fn = std::make_shared<autograd::Linear>();
  auto result = linear_fn->Apply({input, weight});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{1, 4}));
  test::ExpectTensorFloatEqual(result[0], 3.0f);
}

TEST_P(AutogradLinearForwardTest, LinearBatch) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{32, 128},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{64, 128},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto linear_fn = std::make_shared<autograd::Linear>();
  auto result = linear_fn->Apply({input, weight});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{32, 64}));
  test::ExpectTensorFloatEqual(result[0], 128.0f);
}

TEST_P(AutogradLinearForwardTest, PacksUnsupportedStrideLayout) {
  const float values[]{1, 2, 3, 4, 5, 6};
  auto input = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 2},
                                        DataType::kFLOAT32, GetDevice());
  input = input->Permute({1, 0});
  ASSERT_FALSE(input->IsContiguous());
  const float weights[]{1, 0, 0, 0, 0, 1};
  auto weight = std::make_shared<Tensor>(weights, std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice());
  auto result = std::make_shared<autograd::Linear>()->Apply({input, weight});
  test::ExpectTensorFloatEqual(result[0], {1, 5, 2, 6});
}

TEST_P(AutogradLinearForwardTest, PaddedRowsForwardAndBackward) {
  const float values[]{99, 1, 2, 99, 99, 3, 4, 99};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice());
  base->set_requires_grad(true);
  const float w[]{2, -3};
  auto weight = std::make_shared<Tensor>(w, std::vector<int64_t>{1, 2},
                                         DataType::kFLOAT32, GetDevice());
  weight->set_requires_grad(true);
  auto input = base->Narrow(1, 1, 2);
  auto result = std::make_shared<autograd::Linear>()->Apply({input, weight})[0];
  test::ExpectTensorFloatEqual(result, {-4, -6});
  result->Sum(1)->Sum(0)->Backward();
  test::ExpectTensorFloatEqual(weight->grad(), {4, 6});
  test::ExpectTensorFloatEqual(base->grad(), {0, 2, -3, 0, 0, 2, -3, 0});
}

INFINI_TRAIN_REGISTER_TEST(AutogradLinearForwardTest);
