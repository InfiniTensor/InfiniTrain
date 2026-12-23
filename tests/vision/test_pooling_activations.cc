#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class VisionPoolingActivationsTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values,
                                     const std::vector<int64_t> &dims,
                                     bool requires_grad = false) {
    const auto device = GetDevice();
    auto tensor = std::make_shared<Tensor>(values.data(), dims,
                                           DataType::kFLOAT32, device);
    if (!device.IsCPU()) {
      core::DeviceGuard guard(device);
      auto *impl = core::GetDeviceGuardImpl(device.type());
      impl->SynchronizeStream(impl->GetStream(device));
    }
    tensor->set_requires_grad(requires_grad);
    return tensor;
  }
};

TEST_P(VisionPoolingActivationsTest, ReluBoundaryAndBackward) {
  auto input = MakeTensor({-1, 0, 1, 6, 7}, {5}, true);
  auto output = nn::ReLU()({input})[0];
  test::ExpectTensorFloatEqual(output, {0, 0, 1, 6, 7});
  output->Backward(MakeTensor({1, 2, 3, 4, 5}, {5}));
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 3, 4, 5});
}

TEST_P(VisionPoolingActivationsTest, Relu6BoundaryAndBackward) {
  auto input = MakeTensor({-1, 0, 1, 6, 7}, {5}, true);
  auto output = nn::ReLU6()({input})[0];
  test::ExpectTensorFloatEqual(output, {0, 0, 1, 6, 6});
  output->Backward(MakeTensor({1, 2, 3, 4, 5}, {5}));
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 3, 0, 0});
}

TEST_P(VisionPoolingActivationsTest, MaxPoolOverlapAndFirstTie) {
  auto input = MakeTensor({1, 2, 2, 4, 4, 0, 1, 3, 5}, {1, 1, 3, 3}, true);
  auto output = nn::MaxPool2d(2, 1)({input})[0];
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  test::ExpectTensorFloatEqual(output, {4, 4, 4, 5});
  output->Backward(MakeTensor({1, 2, 3, 4}, {1, 1, 2, 2}));
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 0, 4, 2, 0, 0, 0, 4});
}

TEST_P(VisionPoolingActivationsTest, MaxPoolPaddingDoesNotSelectZero) {
  auto input = MakeTensor({-1, -2, -3, -4}, {1, 1, 2, 2}, true);
  auto output = nn::MaxPool2d(2, 1, 1)({input})[0];
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{1, 1, 3, 3}));
  test::ExpectTensorFloatEqual(output, {-1, -1, -2, -1, -1, -2, -3, -3, -4});
  output->Backward(MakeTensor({1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 3, 3}));
  test::ExpectTensorFloatEqual(input->grad(), {4, 2, 2, 1});
}

TEST_P(VisionPoolingActivationsTest, MaxPoolDefaultStrideIsKernelSize) {
  auto input = MakeTensor({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3});
  auto output = nn::MaxPool2d(2)({input})[0];
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{1, 1, 1, 1}));
  test::ExpectTensorFloatEqual(output, 5);
}

TEST_P(VisionPoolingActivationsTest, AdaptiveAverageOverlapAndBackward) {
  auto input = MakeTensor({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3}, true);
  auto output = nn::AdaptiveAvgPool2d(2)({input})[0];
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  test::ExpectTensorFloatEqual(output, {3, 4, 6, 7});
  output->Backward(MakeTensor({1, 2, 3, 4}, {1, 1, 2, 2}));
  test::ExpectTensorFloatEqual(
      input->grad(), {0.25f, 0.75f, 0.5f, 1, 2.5f, 1.5f, 0.75f, 1.75f, 1});
}

TEST_P(VisionPoolingActivationsTest, AdaptiveAverageGlobal) {
  auto input = MakeTensor({1, 2, 3, 4, 5, 6}, {1, 1, 2, 3}, true);
  auto output = nn::AdaptiveAvgPool2d()({input})[0];
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{1, 1, 1, 1}));
  test::ExpectTensorFloatEqual(output, 3.5f);
  output->Backward(MakeTensor({6}, {1, 1, 1, 1}));
  test::ExpectTensorFloatEqual(input->grad(), {1, 1, 1, 1, 1, 1});
}

TEST_P(VisionPoolingActivationsTest, AddAndFlattenAutograd) {
  auto a = MakeTensor({1, 2, 3, 4}, {1, 1, 2, 2}, true);
  auto b = MakeTensor({4, 3, 2, 1}, {1, 1, 2, 2}, true);
  auto result = a->Add(b)->Flatten(1);
  EXPECT_EQ(result->Dims(), (std::vector<int64_t>{1, 4}));
  test::ExpectTensorFloatEqual(result, {5, 5, 5, 5});
  result->Backward(MakeTensor({1, 2, 3, 4}, {1, 4}));
  test::ExpectTensorFloatEqual(a->grad(), {1, 2, 3, 4});
  test::ExpectTensorFloatEqual(b->grad(), {1, 2, 3, 4});
}

INFINI_TRAIN_REGISTER_TEST(VisionPoolingActivationsTest);
