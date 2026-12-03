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

class AutogradReLUTest : public test::InfiniTrainTest {};

TEST_P(AutogradReLUTest, RectifiesAndUsesZeroGradientAtZero) {
  ONLY_CPU();
  const std::vector<int64_t> dims{2, 2};
  const std::vector<float> x{-std::numeric_limits<float>::infinity(), -1, 0, 2};
  const std::vector<float> dy{3, 4, 5, -2};
  auto input =
      std::make_shared<Tensor>(x.data(), dims, DataType::kFLOAT32, Device())
          ->RequiresGrad();
  auto y = std::make_shared<autograd::ReLU>()->Apply({input})[0];
  test::ExpectTensorNear(y, {0, 0, 0, 2}, 0.0f);
  y->Backward(
      std::make_shared<Tensor>(dy.data(), dims, DataType::kFLOAT32, Device()));
  test::ExpectTensorNear(input->grad(), {0, 0, 0, -2}, 0.0f);
}

TEST_P(AutogradReLUTest, ReLU6BoundariesAndNaN) {
  ONLY_CPU();
  const std::vector<float> x{-1, 0, 2,
                             6,  7, std::numeric_limits<float>::quiet_NaN()};
  const std::vector<int64_t> dims{6};
  auto input =
      std::make_shared<Tensor>(x.data(), dims, DataType::kFLOAT32, Device())
          ->RequiresGrad();
  nn::ReLU6 activation;
  auto output = activation({input})[0];
  const auto *y = static_cast<const float *>(output->DataPtr());
  EXPECT_EQ(std::vector<float>(y, y + 5), (std::vector<float>{0, 0, 2, 6, 6}));
  EXPECT_TRUE(std::isnan(y[5]));
  const std::vector<float> dy{1, 2, 3, 4, 5, 6};
  output->Backward(
      std::make_shared<Tensor>(dy.data(), dims, DataType::kFLOAT32, Device()));
  test::ExpectTensorNear(input->grad(), {0, 0, 3, 0, 0, 6}, 0.0f);
}

INFINI_TRAIN_REGISTER_TEST(AutogradReLUTest);
