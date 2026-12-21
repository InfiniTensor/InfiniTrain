#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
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

TEST_P(AutogradLinearForwardTest, BatchedBF16BiasRounding) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "Fill", "LinearForward"},
                         DataType::kBFLOAT16);
  test::StrideFeedbackGuard feedback_guard;
  auto make = [&](const std::vector<int64_t> &shape, float value) {
    auto tensor =
        std::make_shared<Tensor>(shape, DataType::kBFLOAT16, GetDevice());
    tensor->Fill(value);
    return tensor;
  };
  auto input = make({2, 2, 1}, 1.0078125f);
  auto weight = make({2, 1}, 1.125f);
  auto bias = make({2}, -1.125f);
  auto transposed = input->Transpose(0, 1);
  auto sliced_bias = make({4}, -1.125f)->Slice(0, 0, 4, 2);
  ASSERT_FALSE(transposed->IsContiguous());
  ASSERT_FALSE(sliced_bias->IsContiguous());

  auto check = [&](const std::shared_ptr<Tensor> &operand,
                   const std::shared_ptr<Tensor> &offset, float expected) {
    auto result = autograd::linear::Forward(operand, weight, true, offset);
    EXPECT_EQ(result->Dims(), (std::vector<int64_t>{2, 2, 2}));
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(result->To(DataType::kFLOAT32)), expected);
  };
  for (bool force : {false, true}) {
    StrideFeedback::ForceContiguous(force);
    // Contiguous and strided 3D Linear use cuBLAS beta = 1.0f for the same
    // BF16 bias rounding.
    check(input, bias, 0.0087890625f);
    check(transposed, bias, 0.0087890625f);
    check(input, sliced_bias, 0.0087890625f);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradLinearForwardTest);
