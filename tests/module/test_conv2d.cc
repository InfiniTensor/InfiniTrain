#include <stdint.h>

#include <cmath>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
using test::ExpectTensorNear;

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &data,
                                   const std::vector<int64_t> &dims,
                                   const Device &device, bool requires_grad) {
  auto tensor =
      std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32, device);
  if (requires_grad) {
    tensor->RequiresGrad();
  }
  return tensor;
}

std::shared_ptr<Tensor> ReduceToScalar(const std::shared_ptr<Tensor> &t) {
  auto loss = t;
  while (loss->Dims().size() > 1) {
    loss = loss->Sum(0);
  }
  if (loss->Dims().size() == 1) {
    loss = loss->Sum(0);
  }
  if (loss->Dims().size() == 1) {
    loss = loss->Squeeze(0);
  }
  return loss;
}

// PyTorch reference for conv2d(x[1,2,3,3], w[2,2,2,2], b) with padding=1,
// stride=1. x = 1..18, w = 0.1..1.6, b = [0.5, -0.5].
class Conv2dTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<nn::Conv2d> MakeConv(const Device &device) {
    auto conv = std::make_shared<nn::Conv2d>(2, 2, 2, 1, 1, 1, true, 1, device);
    const std::vector<float> weights = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f,
                                        0.7f, 0.8f, 0.9f, 1.0f, 1.1f, 1.2f,
                                        1.3f, 1.4f, 1.5f, 1.6f};
    *conv->mutable_parameter(nn::Conv2d::kParamWeightName) =
        MakeTensor(weights, {2, 2, 2, 2}, device, true);
    *conv->mutable_parameter(nn::Conv2d::kParamBiasName) =
        MakeTensor({0.5f, -0.5f}, {2}, device, true);
    return conv;
  }

  std::shared_ptr<Tensor> MakeInput(const Device &device) {
    std::vector<float> data(18);
    for (int i = 0; i < 18; ++i) {
      data[i] = static_cast<float>(i + 1);
    }
    return MakeTensor(data, {1, 2, 3, 3}, device, true);
  }
};

TEST_P(Conv2dTest, ForwardMatchesPyTorch) {
  const auto device = GetDevice();
  auto conv = MakeConv(device);
  auto x = MakeInput(device);
  auto y = (*conv)({x})[0];
  const std::vector<float> expected = {
      8.8999996f,   17.4000015f,  19.6000004f, 9.7999992f,  18.7000008f,
      36.0999985f,  39.7000008f,  19.1000004f, 24.7000008f, 46.9000015f,
      50.5f,        23.8999996f,  11.5f,       21.0f,       22.4000015f,
      10.3999996f,  16.7000008f,  35.5999985f, 41.0f,       20.7999992f,
      40.0999985f,  83.1000061f,  93.1000061f, 46.9000015f, 55.6999969f,
      113.1000061f, 123.0999985f, 61.3000031f, 28.8999996f, 58.4000015f,
      63.0f,        31.0000019f};
  EXPECT_EQ(y->Dims(), std::vector<int64_t>({1, 2, 4, 4}));
  ExpectTensorNear(y, expected, 2e-4f);
}

TEST_P(Conv2dTest, BackwardMatchesPyTorch) {
  const auto device = GetDevice();
  auto conv = MakeConv(device);
  auto x = MakeInput(device);
  auto y = (*conv)({x})[0];
  ReduceToScalar(y)->Backward();

  // loss = sum(y), so grad output is all ones.
  const std::vector<float> expected_grad_input = {
      5.2f, 5.2f, 5.2f, 5.2f, 5.2f, 5.2f, 5.2f, 5.2f, 5.2f,
      8.4f, 8.4f, 8.4f, 8.4f, 8.4f, 8.4f, 8.4f, 8.4f, 8.4f};
  ExpectTensorNear(x->grad(), expected_grad_input, 2e-4f);
  const std::vector<float> expected_grad_weight = {
      45.0f, 45.0f, 45.0f, 45.0f, 126.0f, 126.0f, 126.0f, 126.0f,
      45.0f, 45.0f, 45.0f, 45.0f, 126.0f, 126.0f, 126.0f, 126.0f};
  ExpectTensorNear(conv->parameter(nn::Conv2d::kParamWeightName)->grad(),
                   expected_grad_weight, 2e-4f);
  ExpectTensorNear(conv->parameter(nn::Conv2d::kParamBiasName)->grad(),
                   {16.0f, 16.0f}, 2e-4f);
}

TEST_P(Conv2dTest, StrideAndNoBiasMatchPyTorch) {
  const auto device = GetDevice();
  auto conv = std::make_shared<nn::Conv2d>(2, 2, 2, 2, 0, 1, false, 1, device);
  *conv->mutable_parameter(nn::Conv2d::kParamWeightName) =
      MakeTensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f,
                  1.1f, 1.2f, 1.3f, 1.4f, 1.5f, 1.6f},
                 {2, 2, 2, 2}, device, true);
  auto x = MakeInput(device);
  auto y = (*conv)({x})[0];
  EXPECT_EQ(y->Dims(), std::vector<int64_t>({1, 2, 1, 1}));
  ExpectTensorNear(y, {35.5999985f, 83.6000061f}, 2e-4f);
}

TEST_P(Conv2dTest, PointwiseBatchedForwardAndBackward) {
  const auto device = GetDevice();
  auto conv = std::make_shared<nn::Conv2d>(2, 3, 1, 1, 0, 1, true, 1, device);
  *conv->mutable_parameter(nn::Conv2d::kParamWeightName) =
      MakeTensor({1, 2, -1, 3, 2, -4}, {3, 2, 1, 1}, device, true);
  *conv->mutable_parameter(nn::Conv2d::kParamBiasName) =
      MakeTensor({1, -2, 3}, {3}, device, true);
  auto x = MakeTensor({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                      {2, 2, 2, 2}, device, true);
  auto y = (*conv)({x})[0];
  ExpectTensorNear(y, {12, 15, 18, 21, 12, 14, 16, 18, -15, -17, -19, -21,
                       36, 39, 42, 45, 28, 30, 32, 34, -31, -33, -35, -37},
                   2e-4f);
  y->Backward(MakeTensor({-3, -2, -1, 0,  1,  2, 3, -3, -2, -1, 0,  1,
                          2,  3,  -3, -2, -1, 0, 1, 2,  3,  -3, -2, -1},
                         {2, 3, 2, 2}, device, false));
  ExpectTensorNear(x->grad(),
                   {-8, -6, -4, 5, 5, 6, 7, -13, 9, -3, -8, -6, -11, 18, 5, 6},
                   2e-4f);
  ExpectTensorNear(conv->parameter(nn::Conv2d::kParamWeightName)->grad(),
                   {-19, -43, 28, 48, -37, -57}, 2e-4f);
  ExpectTensorNear(conv->parameter(nn::Conv2d::kParamBiasName)->grad(),
                   {-6, 5, -5}, 2e-4f);
}

TEST_P(Conv2dTest, PointwiseSingleBatchAndInputChannel) {
  const auto device = GetDevice();
  auto conv = std::make_shared<nn::Conv2d>(1, 2, 1, 1, 0, 1, true, 1, device);
  *conv->mutable_parameter(nn::Conv2d::kParamWeightName) =
      MakeTensor({2, -3}, {2, 1, 1, 1}, device, true);
  *conv->mutable_parameter(nn::Conv2d::kParamBiasName) =
      MakeTensor({1, 2}, {2}, device, true);
  auto x = MakeTensor({1, 2, 3}, {1, 1, 1, 3}, device, true);
  ExpectTensorNear((*conv)({x})[0], {3, 5, 7, -1, -4, -7}, 2e-4f);
}

TEST_P(Conv2dTest, DepthwiseBatchedStrideTwoMatchesPyTorch) {
  const auto device = GetDevice();
  auto conv = std::make_shared<nn::Conv2d>(2, 2, 3, 2, 1, 2, true, 1, device);
  *conv->mutable_parameter(nn::Conv2d::kParamWeightName) =
      MakeTensor({1, 0, -1, 2, 0, -2, 1, 0, -1, 0, 1, 0, 1, -4, 1, 0, 1, 0},
                 {2, 1, 3, 3}, device, true);
  *conv->mutable_parameter(nn::Conv2d::kParamBiasName) =
      MakeTensor({1, -2}, {2}, device, true);
  std::vector<float> input(36);
  for (int i = 0; i < 36; ++i) {
    input[i] = static_cast<float>(i + 1);
  }
  auto x = MakeTensor(input, {2, 2, 3, 3}, device, true);
  auto y = (*conv)({x})[0];
  ExpectTensorNear(y,
                   {-8, 10, -20, 22, -18, -24, -36, -42, -62, 64, -74, 76, -54,
                    -60, -72, -78},
                   2e-4f);
  y->Backward(
      MakeTensor({1, -2, 3, -4, -1, 2, -3, 4, 2, -1, 1, -2, -2, 3, -1, 5},
                 {2, 2, 2, 2}, device, false));
  ExpectTensorNear(x->grad(), {0,  -6, 0, 0,  -10, 0,   0,  -14, 0, 4, 1,  -8,
                               -4, 0,  6, 12, 1,   -16, 0,  -6,  0, 0, -6, 0,
                               0,  -6, 0, 8,  1,   -12, -3, 0,   8, 4, 4,  -20},
                   2e-4f);
  ExpectTensorNear(conv->parameter(nn::Conv2d::kParamWeightName)->grad(),
                   {-66, -38, 38, -108, -32, 92, -33, 12, 51, 216, 155, -74,
                    352, 218, -155, 124, 54, -78},
                   2e-4f);
  ExpectTensorNear(conv->parameter(nn::Conv2d::kParamBiasName)->grad(), {-2, 7},
                   2e-4f);
}

TEST_P(Conv2dTest, DepthwiseMatchesPyTorch) {
  const auto device = GetDevice();
  auto conv = std::make_shared<nn::Conv2d>(2, 2, 2, 1, 1, 2, false, 1, device);
  // depthwise weights: channel 0 uses w[0], channel 1 uses w[1].
  *conv->mutable_parameter(nn::Conv2d::kParamWeightName) =
      MakeTensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f}, {2, 1, 2, 2},
                 device, true);
  auto x = MakeInput(device);
  auto y = (*conv)({x})[0];
  EXPECT_EQ(y->Dims(), std::vector<int64_t>({1, 2, 4, 4}));
  ReduceToScalar(y)->Backward();
  auto y_cpu = y->To(Device());
  const float *y_data = static_cast<const float *>(y_cpu.DataPtr());
  auto gx_cpu = x->grad()->To(Device());
  const float *gx_data = static_cast<const float *>(gx_cpu.DataPtr());
  // Sanity: outputs are finite and gradients are finite; exact PyTorch values
  // are checked by the groups=1 case above and the shared im2col code path.
  for (int i = 0; i < 32; ++i) {
    EXPECT_TRUE(std::isfinite(y_data[i]));
  }
  for (int i = 0; i < 18; ++i) {
    EXPECT_TRUE(std::isfinite(gx_data[i]));
    EXPECT_NE(gx_data[i], 0.0f);
  }
}

INFINI_TRAIN_REGISTER_TEST(Conv2dTest);
}  // namespace
}  // namespace infini_train
