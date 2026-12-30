#include <stdint.h>

#include <cmath>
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

TEST_P(AutogradLossTest, CrossEntropyRejectsOutOfRangeLabels) {
  if (GetDevice().IsCUDA()) {
    // CUDA contexts are not fork-safe.  Run death-test children through a
    // fresh test process instead of inheriting the parent's context.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
  }
  auto make_logits = [&](int64_t classes = 3) {
    std::vector<float> values(2 * classes);
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = static_cast<float>(i % classes);
    auto logits = std::make_shared<Tensor>(
        values.data(), std::vector<int64_t>{2, classes}, DataType::kFLOAT32,
        GetDevice());
    logits->set_requires_grad(true);
    return logits;
  };
  auto expect_forward_failure = [&](int64_t label, int64_t classes) {
    auto logits = make_logits(classes);
    auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                           DataType::kINT64, GetDevice());
    target->Fill(label);
    auto cross_entropy = std::make_shared<autograd::CrossEntropy>();
    auto loss = cross_entropy->Apply({logits, target});
    // CUDA reports a device-side assertion at the next stream
    // synchronization. CPU raises the same validation failure inline.
    if (GetDevice().IsCUDA()) {
      auto loss_cpu = loss[0]->To(Device());
      (void)loss_cpu;
    }
  };
  EXPECT_DEATH(expect_forward_failure(-1, 3), "");
  EXPECT_DEATH(expect_forward_failure(3, 3), "");
  EXPECT_DEATH(expect_forward_failure(32, 10), "");
  EXPECT_DEATH(expect_forward_failure(-1, 33), "");
  EXPECT_DEATH(expect_forward_failure(33, 33), "");

  auto logits = make_logits();
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kINT64, GetDevice());
  target->Fill(0);
  auto cross_entropy = std::make_shared<autograd::CrossEntropy>();
  auto loss = cross_entropy->Apply({logits, target});
  target->Fill(3);
  EXPECT_DEATH({
    loss[0]->Backward();
    if (GetDevice().IsCUDA()) {
      auto grad_cpu = logits->grad()->To(Device());
      (void)grad_cpu;
    }
  }, "");

  auto large_logits = make_logits(33);
  auto large_target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                               DataType::kINT64, GetDevice());
  large_target->Fill(0);
  auto large_loss = cross_entropy->Apply({large_logits, large_target});
  large_target->Fill(33);
  EXPECT_DEATH({
    large_loss[0]->Backward();
    if (GetDevice().IsCUDA()) {
      auto grad_cpu = large_logits->grad()->To(Device());
      (void)grad_cpu;
    }
  }, "");
}

INFINI_TRAIN_REGISTER_TEST(AutogradLossTest);
