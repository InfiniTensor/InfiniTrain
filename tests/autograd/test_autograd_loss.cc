#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradLossTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradLossTest, CrossEntropyForwardAndBackwardValues) {
  std::vector<float> logits_values{1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 0.0f};
  auto logits =
      std::make_shared<Tensor>(logits_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kINT64, GetDevice());
  target->Fill(0);

  auto cross_entropy = std::make_shared<autograd::CrossEntropy>();
  auto result = cross_entropy->Apply({logits, target});
  ASSERT_EQ(result.size(), 1);
  ASSERT_TRUE(result[0]->Dims().empty());

  const float row0_sum = std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f);
  const float row1_sum = std::exp(2.0f) + std::exp(1.0f) + std::exp(0.0f);
  const float expected_loss =
      0.5f * ((std::log(row0_sum) - 1.0f) + (std::log(row1_sum) - 2.0f));
  test::ExpectTensorNear(result[0], expected_loss, 1e-5f);

  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(1.0f);
  auto grad_inputs = cross_entropy->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  ASSERT_NE(grad_inputs[0], nullptr);
  EXPECT_EQ(grad_inputs[1], nullptr);

  std::vector<float> expected_grad(logits_values.size());
  for (int row = 0; row < 2; ++row) {
    const float sum = row == 0 ? row0_sum : row1_sum;
    for (int col = 0; col < 3; ++col) {
      const float probability = std::exp(logits_values[row * 3 + col]) / sum;
      expected_grad[row * 3 + col] =
          0.5f * (probability - (col == 0 ? 1.0f : 0.0f));
    }
  }
  test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-5f);
}

TEST_P(AutogradLossTest, CrossEntropyLargeLogitGap) {
  const std::vector<float> values{-1000.0f, 1000.0f, 1000.0f, -1000.0f};
  auto logits =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 2},
                               DataType::kFLOAT32, GetDevice());
  for (auto dtype : {DataType::kUINT8, DataType::kINT64}) {
    auto target =
        std::make_shared<Tensor>(std::vector<int64_t>{2}, dtype, GetDevice());
    target->Fill(0);
    auto loss = std::make_shared<autograd::CrossEntropy>();
    auto result = loss->Apply({logits, target});
    test::ExpectTensorNear(result.at(0), 1000.0f, 0.0f);
    auto dy = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, GetDevice());
    dy->Fill(1.0f);
    test::ExpectTensorNear(loss->Backward({dy}).at(0),
                           {-0.5f, 0.5f, 0.0f, 0.0f}, 0.0f);
  }
}

TEST_P(AutogradLossTest, CrossEntropyWarpBoundaryAndPartialBatch) {
  constexpr int kBatch = 9;
  for (int classes : {1, 7, 8, 9, 10, 15, 16, 17, 31, 32, 33}) {
    auto logits = std::make_shared<Tensor>(
        std::vector<int64_t>{kBatch, classes}, DataType::kFLOAT32, GetDevice());
    logits->Fill(1000.0f);
    auto labels = std::make_shared<Tensor>(std::vector<int64_t>{kBatch},
                                           DataType::kINT64, GetDevice());
    labels->Fill(classes - 1);
    auto loss = std::make_shared<autograd::CrossEntropy>();
    test::ExpectTensorNear(loss->Apply({logits, labels})[0],
                           std::log(static_cast<float>(classes)), 1e-5f);
    auto dy = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, GetDevice());
    dy->Fill(-2.0f);
    std::vector<float> expected(kBatch * classes, -2.0f / (kBatch * classes));
    for (int row = 0; row < kBatch; ++row) {
      expected[(row + 1) * classes - 1] += 2.0f / kBatch;
    }
    test::ExpectTensorNear(loss->Backward({dy})[0], expected, 1e-6f);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradLossTest);
