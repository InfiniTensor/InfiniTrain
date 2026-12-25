#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class VisionConvTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values,
                                     const std::vector<int64_t> &shape) {
    return std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32,
                                    GetDevice());
  }
};

TEST_P(VisionConvTest, DepthwiseStrideAndPaddingWithBias) {
  REQUIRE_MIN_DEVICES(1);
  auto layer =
      std::make_shared<nn::Conv2d>(2, 2, 2, 2, 1, 2, true, GetDevice());
  const auto &weight = layer->parameter("weight");
  const auto &bias = layer->parameter("bias");
  weight->CopyFrom(MakeTensor({1, 2, 3, 4, -1, -2, -3, -4}, weight->Dims()));
  bias->CopyFrom(MakeTensor({1, 2}, bias->Dims()));
  auto input = MakeTensor({1, 2, 3, 4, 2, 4, 6, 8}, {1, 2, 2, 2});
  input->set_requires_grad(true);

  const auto output = (*layer)({input}).front();
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{1, 2, 2, 2}));
  test::ExpectTensorFloatEqual(output, {5, 7, 7, 5, -6, -10, -10, -6});
  output->Backward(MakeTensor({1, 2, 3, 4, 4, 3, 2, 1}, output->Dims()));
  test::ExpectTensorFloatEqual(input->grad(), {4, 6, 6, 4, -16, -9, -4, -1});
  test::ExpectTensorFloatEqual(weight->grad(), {16, 9, 4, 1, 8, 12, 12, 8});
  test::ExpectTensorFloatEqual(bias->grad(), {10, 10});
}

TEST_P(VisionConvTest, PointwiseMixesChannelsWithoutBiasOrInputGradient) {
  REQUIRE_MIN_DEVICES(1);
  auto layer =
      std::make_shared<nn::Conv2d>(2, 1, 1, 1, 0, 1, false, GetDevice());
  const auto &weight = layer->parameter("weight");
  weight->CopyFrom(MakeTensor({2, -1}, weight->Dims()));
  auto input = MakeTensor({1, 2, 3, 4, 3, 4, 5, 6}, {2, 2, 1, 2});
  const auto output = (*layer)({input}).front();
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{2, 1, 1, 2}));
  test::ExpectTensorFloatEqual(output, {-1, 0, 1, 2});
  output->Backward(MakeTensor({1, 2, 3, 4}, output->Dims()));
  EXPECT_FALSE(layer->has_parameter("bias"));
  EXPECT_EQ(input->grad(), nullptr);
  test::ExpectTensorFloatEqual(weight->grad(), {30, 50});
}

TEST_P(VisionConvTest, OverlappingWindowsAccumulateInputGradient) {
  REQUIRE_MIN_DEVICES(1);
  nn::Conv2d layer(1, 1, 2, 1, 0, 1, false, GetDevice());
  const auto &weight = layer.parameter("weight");
  weight->Fill(1.0f);
  auto input = MakeTensor({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3});
  input->set_requires_grad(true);
  const auto output = layer({input}).front();
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  test::ExpectTensorFloatEqual(output, {12, 16, 24, 28});
  output->Backward(MakeTensor({1, 1, 1, 1}, output->Dims()));
  test::ExpectTensorFloatEqual(input->grad(), {1, 2, 1, 2, 4, 2, 1, 2, 1});
  test::ExpectTensorFloatEqual(weight->grad(), {12, 16, 24, 28});
}

TEST_P(VisionConvTest, MultipleChannelsPerGroupDoNotMixAcrossGroups) {
  REQUIRE_MIN_DEVICES(1);
  nn::Conv2d layer(4, 4, 1, 1, 0, 2, false, GetDevice());
  const auto &weight = layer.parameter("weight");
  weight->CopyFrom(MakeTensor({1, 0, 0, 1, 1, 1, 2, -1}, weight->Dims()));
  auto input = MakeTensor({1, 2, 3, 4}, {1, 4, 1, 1});
  input->set_requires_grad(true);
  const auto output = layer({input}).front();
  test::ExpectTensorFloatEqual(output, {1, 2, 7, 2});
  output->Backward(MakeTensor({1, 2, 3, 4}, output->Dims()));
  test::ExpectTensorFloatEqual(input->grad(), {1, 2, 11, -1});
  test::ExpectTensorFloatEqual(weight->grad(), {1, 2, 2, 4, 9, 12, 12, 16});
}

TEST_P(VisionConvTest, BiasOnlyBackwardDoesNotNeedInputOrWeight) {
  REQUIRE_MIN_DEVICES(1);
  nn::Conv2d layer(1, 1, 1, 1, 0, 1, true, GetDevice());
  layer.parameter("weight")->set_requires_grad(false);
  auto input = MakeTensor({2, 3}, {1, 1, 1, 2});
  const auto output = layer({input}).front();
  output->Backward(MakeTensor({3, -4}, output->Dims()));
  EXPECT_EQ(input->grad(), nullptr);
  EXPECT_EQ(layer.parameter("weight")->grad(), nullptr);
  test::ExpectTensorFloatEqual(layer.parameter("bias")->grad(), -1.0f);
}

INFINI_TRAIN_REGISTER_TEST(VisionConvTest);
}  // namespace infini_train
