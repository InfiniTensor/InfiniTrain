#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/nn/modules/activations.h"

#include "tests/common/test_utils.h"

namespace infini_train {

class VisionActivationsTest : public test::InfiniTrainTest {};

TEST_P(VisionActivationsTest, ReLUClampsNegativesAndMasksTheirGradients) {
  REQUIRE_MIN_DEVICES(1);
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> values{-inf, -2, -0.0f, 0, 2, 6, 7, inf};
  auto input = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{8},
                                        DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  nn::ReLU relu;
  const auto output = relu({input}).front();
  EXPECT_NE(output->DataPtr(), input->DataPtr());
  test::ExpectTensorFloatEqual(output, {0, 0, 0, 0, 2, 6, 7, inf});

  const std::vector<float> upstream{nan, 2, 3, 4, 5, 6, 7, 8};
  output->Backward(std::make_shared<Tensor>(upstream.data(), output->Dims(),
                                            DataType::kFLOAT32, GetDevice()));
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 0, 0, 5, 6, 7, 8});
}

TEST_P(VisionActivationsTest, ReLU6ClampsAtSixAndMasksBothEndpoints) {
  REQUIRE_MIN_DEVICES(1);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> values{-2, 0, 1, 5, 6, 7, nan};
  auto input = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{7},
                                        DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  nn::ReLU6 relu;
  const auto output = relu({input}).front();
  const auto cpu_output = output->To(Device());
  const auto *data = static_cast<const float *>(cpu_output.DataPtr());
  const std::vector<float> expected{0, 0, 1, 5, 6, 6};
  for (size_t idx = 0; idx < expected.size(); ++idx) {
    EXPECT_FLOAT_EQ(data[idx], expected[idx]);
  }
  EXPECT_TRUE(std::isnan(data[expected.size()]));

  const std::vector<float> upstream{1, 2, 3, 4, 5, 6, 7};
  output->Backward(std::make_shared<Tensor>(upstream.data(), output->Dims(),
                                            DataType::kFLOAT32, GetDevice()));
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 3, 4, 0, 0, 7});
}

INFINI_TRAIN_REGISTER_TEST(VisionActivationsTest);
}  // namespace infini_train
