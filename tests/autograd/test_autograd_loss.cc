#include <stdint.h>

#include <cmath>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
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

TEST_P(AutogradLossTest, ProjectionLossMatchesRoundedGradient) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  std::vector<float> values(3 * 513);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = static_cast<float>(static_cast<int>(i % 43) - 21) / 4;
  auto x = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{3, 513},
                                    DataType::kFLOAT32, GetDevice());
  auto bf =
      std::make_shared<Tensor>(x->ToData(DataType::kBFLOAT16))->RequiresGrad();
  auto fp =
      std::make_shared<Tensor>(bf->ToData(DataType::kFLOAT32))->RequiresGrad();
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(-0.375f);
  for (auto dt : {DataType::kINT64, DataType::kUINT8}) {
    auto target =
        std::make_shared<Tensor>(std::vector<int64_t>{3}, dt, GetDevice());
    target->Fill(13);
    auto ref = std::make_shared<autograd::CrossEntropy>();
    auto fused = std::make_shared<autograd::BFloat16ProjectionLoss>();
    auto a = ref->Apply({fp, target})[0];
    auto b = fused->Apply({bf, target})[0];
    EXPECT_EQ(*static_cast<const float *>(a->To(Device()).DataPtr()),
              *static_cast<const float *>(b->To(Device()).DataPtr()));
    auto expected =
        ref->Backward({grad})[0]->ToData(DataType::kBFLOAT16).To(Device());
    auto result = fused->Backward({grad})[0];
    ASSERT_EQ(result->Dtype(), DataType::kBFLOAT16);
    auto actual = result->To(Device());
    ASSERT_EQ(actual.SizeInBytes(), expected.SizeInBytes());
    EXPECT_EQ(
        std::memcmp(actual.DataPtr(), expected.DataPtr(), actual.SizeInBytes()),
        0);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradLossTest);
