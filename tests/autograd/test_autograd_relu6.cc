#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class ReLU6Test : public infini_train::test::InfiniTrainTest {};

TEST_P(ReLU6Test, ModuleForwardClampsValuesToRange) {
  const std::vector<float> input_values{-1.0f, 0.0f, 2.5f, 6.0f, 8.0f};
  auto input =
      std::make_shared<Tensor>(input_values.data(), std::vector<int64_t>{5},
                               DataType::kFLOAT32, GetDevice());
  nn::ReLU6 module;
  auto output = module({input});

  ASSERT_EQ(output.size(), 1);
  EXPECT_EQ(output[0]->Dims(), (std::vector<int64_t>{5}));
  EXPECT_EQ(output[0]->GetDevice(), GetDevice());
  test::ExpectTensorFloatEqual(
      output[0], std::vector<float>{0.0f, 0.0f, 2.5f, 6.0f, 6.0f});
}

TEST_P(ReLU6Test, BackwardPassesGradientOnlyInsideOpenInterval) {
  const std::vector<float> input_values{-1.0f, 0.0f, 1.0f, 5.9f, 6.0f, 7.0f};
  const std::vector<float> grad_values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto input =
      std::make_shared<Tensor>(input_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto grad_output =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto relu6 = std::make_shared<autograd::ReLU6>();
  relu6->Apply({input});
  auto grad_input = relu6->Backward({grad_output});

  ASSERT_EQ(grad_input.size(), 1);
  EXPECT_EQ(grad_input[0]->Dims(), (std::vector<int64_t>{2, 3}));
  test::ExpectTensorFloatEqual(
      grad_input[0], std::vector<float>{0.0f, 0.0f, 3.0f, 4.0f, 0.0f, 0.0f});
}

TEST_P(ReLU6Test, ModuleBackwardAccumulatesIntoLeaf) {
  const std::vector<float> input_values{-1.0f, 0.0f, 1.0f, 5.0f, 6.0f, 7.0f};
  const std::vector<float> grad_values{1.0f, 2.0f, -3.0f, 4.0f, 5.0f, 6.0f};
  auto input =
      std::make_shared<Tensor>(input_values.data(), std::vector<int64_t>{6},
                               DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  auto grad_output =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{6},
                               DataType::kFLOAT32, GetDevice());
  nn::ReLU6 module;
  auto output = module({input});
  ASSERT_EQ(output.size(), 1);
  ASSERT_TRUE(output[0]->requires_grad());
  output[0]->Backward(grad_output);

  test::ExpectTensorFloatEqual(
      input->grad(), std::vector<float>{0.0f, 0.0f, -3.0f, 4.0f, 0.0f, 0.0f});
}

TEST_P(ReLU6Test, ReLUPreservesValuesAboveSixAndBackpropagates) {
  const std::vector<float> values{-2.0f, 0.0f, 1.0f, 6.0f, 12.0f};
  auto input = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{5},
                                        DataType::kFLOAT32, GetDevice())
                   ->RequiresGrad();
  nn::ReLU module;
  const auto output = module({input})[0];
  test::ExpectTensorFloatEqual(output, {0.0f, 0.0f, 1.0f, 6.0f, 12.0f});
  auto gradient = std::make_shared<Tensor>(std::vector<int64_t>{5},
                                           DataType::kFLOAT32, GetDevice());
  gradient->Fill(1.0f);
  output->Backward(gradient);
  test::ExpectTensorFloatEqual(input->grad(), {0.0f, 0.0f, 1.0f, 1.0f, 1.0f});
}

TEST_P(ReLU6Test, ReLUMatchesThresholdBackwardForNaNAndInfinity) {
  const float infinity = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> values{-infinity, -0.0f, 0.0f, infinity, nan};
  auto input = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{5},
                                        DataType::kFLOAT32, GetDevice())
                   ->RequiresGrad();
  nn::ReLU module;
  const auto output = module({input})[0];
  const auto host = output->To(Device());
  const auto *actual = static_cast<const float *>(host.DataPtr());
  EXPECT_EQ(actual[0], 0.0f);
  EXPECT_EQ(actual[1], 0.0f);
  EXPECT_EQ(actual[2], 0.0f);
  EXPECT_EQ(actual[3], infinity);
  EXPECT_TRUE(std::isnan(actual[4]));
  auto gradient = std::make_shared<Tensor>(std::vector<int64_t>{5},
                                           DataType::kFLOAT32, GetDevice());
  gradient->Fill(1.0f);
  output->Backward(gradient);
  test::ExpectTensorFloatEqual(input->grad(), {0.0f, 0.0f, 0.0f, 1.0f, 1.0f});
}

INFINI_TRAIN_REGISTER_TEST(ReLU6Test);
