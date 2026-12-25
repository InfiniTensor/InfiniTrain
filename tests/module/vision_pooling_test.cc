#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/nn/modules/pooling.h"

#include "tests/common/test_utils.h"

namespace infini_train {

class VisionPoolingTest : public test::InfiniTrainTest {};

TEST_P(VisionPoolingTest, AveragesEachSpatialPlaneAndDistributesGradients) {
  REQUIRE_MIN_DEVICES(1);
  const std::vector<int64_t> shape{2, 2, 1, 3};
  const std::vector<float> values{1, 2, 3, 3, 6, 9, -3, -4, -5, 0, 0, 3};
  auto input = std::make_shared<Tensor>(values.data(), shape,
                                        DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);

  nn::AdaptiveAvgPool2d pool;
  const auto output = pool({input}).front();
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{2, 2, 1, 1}));
  test::ExpectTensorFloatEqual(output, {2, 6, -4, 1});

  const std::vector<float> upstream{3, 6, -3, 0};
  output->Backward(std::make_shared<Tensor>(upstream.data(), output->Dims(),
                                            DataType::kFLOAT32, GetDevice()));
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dims(), shape);
  test::ExpectTensorFloatEqual(input->grad(),
                               {1, 1, 1, 2, 2, 2, -1, -1, -1, 0, 0, 0});
}

TEST_P(VisionPoolingTest, MaxPoolHandlesPaddingTiesAndOverlap) {
  REQUIRE_MIN_DEVICES(1);
  const std::vector<float> values{-5, -2, -2, -4};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 1, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  nn::MaxPool2d pool(2, 1, 1);
  const auto output = pool({input}).front();
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{1, 1, 3, 3}));
  test::ExpectTensorFloatEqual(output, {-5, -2, -2, -2, -2, -2, -2, -2, -4});
  auto gradient =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(1.0f);
  output->Backward(gradient);
  test::ExpectTensorFloatEqual(input->grad(), {1, 4, 3, 1});
}

TEST_P(VisionPoolingTest, MaxPoolRoutesGradientToLastNaN) {
  REQUIRE_MIN_DEVICES(1);
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> values{nan, 2, nan, 3};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 1, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  nn::MaxPool2d pool(2);
  const auto output = pool({input}).front();
  ASSERT_EQ(output->NumElements(), 1);
  const auto cpu = output->To(Device());
  EXPECT_TRUE(std::isnan(*static_cast<const float *>(cpu.DataPtr())));
  auto gradient =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(2.0f);
  output->Backward(gradient);
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 2, 0});
}

INFINI_TRAIN_REGISTER_TEST(VisionPoolingTest);
}  // namespace infini_train
