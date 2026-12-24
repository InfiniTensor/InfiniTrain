#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class Device;
}  // namespace infini_train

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

std::shared_ptr<Tensor> ReduceToScalar(std::shared_ptr<Tensor> t) {
  while (t->Dims().size() > 1) {
    t = t->Sum(0);
  }
  if (t->Dims().size() == 1) {
    t = t->Sum(0);
  }
  if (t->Dims().size() == 1) {
    t = t->Squeeze(0);
  }
  return t;
}

class VisionTest : public test::InfiniTrainTest {};

TEST_P(VisionTest, ReluMatchesPyTorch) {
  const auto device = GetDevice();
  nn::ReLU relu;
  auto x =
      MakeTensor({-2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 7.0f}, {2, 3}, device, true);
  auto y = relu({x})[0];
  ExpectTensorNear(y, {0.0f, 0.0f, 0.0f, 0.5f, 2.0f, 7.0f}, 1e-6f);
  ReduceToScalar(y)->Backward();
  ExpectTensorNear(x->grad(), {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f}, 1e-6f);
}

TEST_P(VisionTest, Relu6MatchesPyTorch) {
  const auto device = GetDevice();
  nn::ReLU6 relu6;
  auto x =
      MakeTensor({-2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 7.0f}, {2, 3}, device, true);
  auto y = relu6({x})[0];
  ExpectTensorNear(y, {0.0f, 0.0f, 0.0f, 0.5f, 2.0f, 6.0f}, 1e-6f);
  ReduceToScalar(y)->Backward();
  ExpectTensorNear(x->grad(), {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f}, 1e-6f);
}

TEST_P(VisionTest, MaxPool2dMatchesPyTorch) {
  const auto device = GetDevice();
  nn::MaxPool2d pool(2, 2, 1);
  std::vector<float> data(32);
  for (int i = 0; i < 32; ++i) {
    data[i] = static_cast<float>(i + 1);
  }
  auto x = MakeTensor(data, {1, 2, 4, 4}, device, true);
  auto y = pool({x})[0];
  EXPECT_EQ(y->Dims(), std::vector<int64_t>({1, 2, 3, 3}));
  const std::vector<float> expected = {
      1.0f,  3.0f,  4.0f,  9.0f,  11.0f, 12.0f, 13.0f, 15.0f, 16.0f,
      17.0f, 19.0f, 20.0f, 25.0f, 27.0f, 28.0f, 29.0f, 31.0f, 32.0f};
  ExpectTensorNear(y, expected, 1e-6f);
  ReduceToScalar(y)->Backward();
  const std::vector<float> expected_grad = {1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1,
                                            1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0,
                                            0, 0, 1, 0, 1, 1, 1, 0, 1, 1};
  ExpectTensorNear(x->grad(), expected_grad, 1e-6f);
}

TEST_P(VisionTest, MaxPoolTwoByTwoPreservesFirstMaximum) {
  const auto device = GetDevice();
  nn::MaxPool2d pool(2, 2, 0);
  auto x = MakeTensor({5, 5, 0, 9, 5, 1, 9, 2, 1, 2, 3, 4, 8, 7, 6, 5},
                      {2, 1, 2, 4}, device, true);
  auto y = pool({x})[0];
  ExpectTensorNear(y, {5, 9, 8, 6}, 1e-6f);
  y->Backward(MakeTensor({1, 2, 3, 4}, {2, 1, 1, 2}, device, false));
  ExpectTensorNear(x->grad(), {1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 4, 0},
                   1e-6f);
}

TEST_P(VisionTest, AdaptiveAvgPool2dMatchesPyTorch) {
  const auto device = GetDevice();
  nn::AdaptiveAvgPool2d gap;
  std::vector<float> data(18);
  for (int i = 0; i < 18; ++i) {
    data[i] = static_cast<float>(i + 1);
  }
  auto x = MakeTensor(data, {1, 2, 3, 3}, device, true);
  auto y = gap({x})[0];
  EXPECT_EQ(y->Dims(), std::vector<int64_t>({1, 2, 1, 1}));
  ExpectTensorNear(y, {5.0f, 14.0f}, 1e-5f);
  ReduceToScalar(y)->Backward();
  std::vector<float> expected_grad(18, 1.0f / 9.0f);
  ExpectTensorNear(x->grad(), expected_grad, 1e-6f);
}

TEST_P(VisionTest, FlattenAndResidualAdd) {
  const auto device = GetDevice();
  nn::Flatten flatten;
  std::vector<float> data(12);
  for (int i = 0; i < 12; ++i) {
    data[i] = static_cast<float>(i + 1);
  }
  auto x = MakeTensor(data, {2, 3, 2}, device, true);
  auto flat = flatten({x})[0];
  EXPECT_EQ(flat->Dims(), std::vector<int64_t>({2, 6}));
  ExpectTensorNear(flat, data, 1e-6f);

  auto residual =
      MakeTensor(std::vector<float>(12, 2.0f), {2, 6}, device, true);
  auto sum = flat->Add(residual);
  std::vector<float> expected_sum(data);
  for (auto &v : expected_sum) {
    v += 2.0f;
  }
  ExpectTensorNear(sum, expected_sum, 1e-6f);
  ReduceToScalar(sum)->Backward();
  std::vector<float> ones(12, 1.0f);
  ExpectTensorNear(x->grad(), ones, 1e-6f);
  ExpectTensorNear(residual->grad(), ones, 1e-6f);
}

INFINI_TRAIN_REGISTER_TEST(VisionTest);
}  // namespace
}  // namespace infini_train
