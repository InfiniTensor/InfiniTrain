#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

class PoolingTest : public test::InfiniTrainTest {
 protected:
  void SetUp() override {
    const auto type = GetDevice().type();
    if (type != Device::DeviceType::kCPU && type != Device::DeviceType::kCUDA) {
      GTEST_SKIP() << "MaxPool2d is registered for CPU and CUDA";
    }
  }
};

TEST_P(PoolingTest, MaxRoutesTiesToFirstAndAccumulatesOverlappingWindows) {
  const auto device = GetDevice();
  const std::vector<int64_t> input_shape{1, 1, 3, 3};
  const std::vector<int64_t> output_shape{1, 1, 2, 2};
  const float values[] = {1, 9, 2, 3, 9, 4, 5, 6, 7};
  const float upstream[] = {1, 2, 3, 4};
  auto x =
      std::make_shared<Tensor>(values, input_shape, DataType::kFLOAT32, device)
          ->RequiresGrad();
  auto dy = std::make_shared<Tensor>(upstream, output_shape, DataType::kFLOAT32,
                                     device);
  nn::MaxPool2d pool(2, 1);
  auto y = pool({x})[0];
  EXPECT_EQ(y->Dims(), output_shape);
  test::ExpectTensorFloatEqual(y, {9, 9, 9, 9});
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), input_shape);
  test::ExpectTensorFloatEqual(x->grad(), {0, 3, 0, 0, 7, 0, 0, 0, 0});
}

TEST_P(PoolingTest, MaxExcludesPaddingFromNegativeInputs) {
  const auto device = GetDevice();
  const float values[] = {-1, -2, -3, -4, -5, -6, -7, -8, -9};
  auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{1, 1, 3, 3},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  nn::MaxPool2d pool(3, 2, 1);
  autograd::NoGradGuard no_grad;
  auto y = pool({x})[0];
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  EXPECT_FALSE(y->requires_grad());
  test::ExpectTensorFloatEqual(y, {-1, -2, -4, -5});
}

TEST_P(PoolingTest, GlobalAveragePreservesBatchAndChannels) {
  const auto device = GetDevice();
  const std::vector<int64_t> input_shape{2, 2, 2, 3};
  const std::vector<int64_t> output_shape{2, 2, 1, 1};
  const float values[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                          13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
  const float upstream[] = {6, 12, 18, 24};
  auto x =
      std::make_shared<Tensor>(values, input_shape, DataType::kFLOAT32, device)
          ->RequiresGrad();
  auto dy = std::make_shared<Tensor>(upstream, output_shape, DataType::kFLOAT32,
                                     device);
  nn::AdaptiveAvgPool2d pool(1);
  auto y = pool({x})[0];
  EXPECT_EQ(y->Dims(), output_shape);
  test::ExpectTensorFloatEqual(y, {3.5f, 9.5f, 15.5f, 21.5f});
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), input_shape);
  test::ExpectTensorFloatEqual(x->grad(), {1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2,
                                           3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4});
}

INFINI_TRAIN_REGISTER_TEST(PoolingTest);

}  // namespace
}  // namespace infini_train
