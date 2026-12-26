#include <stdint.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/loss.h"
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

TEST_P(AutogradLossTest, CompactLossPreservesLogitsAcrossAliasWrites) {
  const auto dev = GetDevice();
  if (!Dispatcher::Instance().HasKernel(
          {dev.type(), "CrossEntropyBackwardBF16ToFP32"}))
    GTEST_SKIP();
  std::vector<float> data{0.31f, 1.75f, 2.25f, -1.5f, 0.1f, 3.125f};
  auto fp = std::make_shared<Tensor>(data.data(), std::vector<int64_t>{3, 2},
                                     DataType::kFLOAT32, dev);
  auto parent = std::make_shared<Tensor>(fp->To(DataType::kBFLOAT16));
  auto input = parent->Transpose(0, 1)->RequiresGrad();
  auto targets =
      std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kINT64, dev);
  targets->Fill(1);
  auto scale =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32, dev);
  scale->Fill(0.375f);
  auto ref = std::make_shared<autograd::CrossEntropy>();
  AutocastGuard amp(dev.type(), DataType::kBFLOAT16);
  auto baseline = ref->Apply({input, targets}).at(0);
  nn::CrossEntropyLoss module;
  auto result = module.Forward({input, targets}).at(0);
  ASSERT_EQ(result->Dtype(), DataType::kFLOAT32);
  ASSERT_NE(result->grad_fn(), nullptr);
  ASSERT_EQ(result->grad_fn()->type(), "CompactCrossEntropyFunction");
  amp.Disable();
  parent->Fill(-8);
  auto ref_loss = baseline->To(Device()), got_loss = result->To(Device());
  EXPECT_EQ(std::memcmp(ref_loss.DataPtr(), got_loss.DataPtr(), sizeof(float)),
            0);
  auto dx = result->grad_fn()->Backward({scale}).at(0);
  auto expected = ref->Backward({scale}).at(0);
  ASSERT_EQ(dx->Dims(), expected->Dims());
  ASSERT_EQ(dx->Dtype(), DataType::kFLOAT32);
  auto reference = expected->To(Device()), actual = dx->To(Device());
  EXPECT_EQ(
      std::memcmp(reference.DataPtr(), actual.DataPtr(), dx->SizeInBytes()), 0);
}

TEST_P(AutogradLossTest, CrossEntropySavedHooksRetainAutocastDtype) {
  const auto dev = GetDevice();
  if (!Dispatcher::Instance().HasKernel(
          {dev.type(), "CrossEntropyBackwardBF16ToFP32"}))
    GTEST_SKIP();
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kBFLOAT16, dev)
                   ->RequiresGrad();
  input->Fill(0.5f);
  auto target =
      std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kINT64, dev);
  target->Fill(1);
  std::vector<DataType> saved;
  autograd::FunctionCtx::SavedTensorHooksGuard guard(
      {[&](const std::shared_ptr<Tensor>& t) -> std::shared_ptr<void> {
         saved.push_back(t->Dtype());
         return t;
       },
       [](const std::shared_ptr<void>& state) {
         return std::static_pointer_cast<Tensor>(state);
       }});
  AutocastGuard amp(dev.type(), DataType::kBFLOAT16);
  nn::CrossEntropyLoss module;
  auto result = module.Forward({input, target}).at(0);
  EXPECT_EQ(result->grad_fn()->type(), autograd::CrossEntropy::kType);
  EXPECT_EQ(saved,
            (std::vector<DataType>{DataType::kFLOAT32, DataType::kINT64}));
}

INFINI_TRAIN_REGISTER_TEST(AutogradLossTest);
