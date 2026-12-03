#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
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

INFINI_TRAIN_REGISTER_TEST(AutogradReLUTest);
