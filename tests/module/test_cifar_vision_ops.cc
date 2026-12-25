#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/nn/modules/relu.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class CifarVisionOpsTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> OnDevice(const std::vector<float> &values,
                                   const std::vector<int64_t> &dims) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }
};

TEST_P(CifarVisionOpsTest, ReLU6ValuesAndBoundaryGradients) {
  auto op = std::make_shared<nn::ReLU6>();
  const auto x = OnDevice({-1, 0, 3, 6, 7}, {5})->RequiresGrad();
  const auto y = (*op)({x}).at(0);
  test::ExpectTensorFloatEqual(y, {0, 0, 3, 6, 6});
  y->Backward(OnDevice({2, 3, -4, 5, 6}, {5}));
  test::ExpectTensorFloatEqual(x->grad(), {0, 0, -4, 0, 0});
}

TEST_P(CifarVisionOpsTest, MaxPoolOverlappingWindowsAndFirstTie) {
  auto op = std::make_shared<nn::MaxPool2d>(2, 1);
  const auto x =
      OnDevice({1, 5, 2, 5, 5, 3, 0, 4, 6}, {1, 1, 3, 3})->RequiresGrad();
  const auto y = (*op)({x}).at(0);
  ASSERT_EQ(y->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  test::ExpectTensorFloatEqual(y, {5, 5, 5, 6});
  y->Backward(OnDevice({1, 2, 3, 4}, y->Dims()));
  test::ExpectTensorFloatEqual(x->grad(), {0, 3, 0, 3, 0, 0, 0, 0, 4});
}

TEST_P(CifarVisionOpsTest, MaxPoolNegativePaddingStrideAndPlanes) {
  auto op = std::make_shared<nn::MaxPool2d>(3, 2, 1);
  const auto x = OnDevice({-1,  -2,  -3,  -4, -5, -6, -7, -8, -9, -10, -11, -12,
                           -12, -11, -10, -9, -8, -7, -6, -5, -4, -3,  -2,  -1},
                          {1, 2, 3, 4})
                     ->RequiresGrad();
  const auto y = (*op)({x}).at(0);
  ASSERT_EQ(y->Dims(), (std::vector<int64_t>{1, 2, 2, 2}));
  test::ExpectTensorFloatEqual(y, {-1, -2, -5, -6, -7, -5, -3, -1});
  y->Backward(OnDevice({1, 2, 3, 4, 5, 6, 7, 8}, y->Dims()));
  test::ExpectTensorFloatEqual(x->grad(), {1, 2, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0,
                                           0, 0, 0, 0, 0, 5, 0, 6, 0, 7, 0, 8});
}

TEST_P(CifarVisionOpsTest, GlobalAveragePoolRectanglesAndGradientScaling) {
  auto op = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  const auto x =
      OnDevice({1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6}, {2, 1, 2, 3})
          ->RequiresGrad();
  const auto y = (*op)({x}).at(0);
  ASSERT_EQ(y->Dims(), (std::vector<int64_t>{2, 1, 1, 1}));
  test::ExpectTensorFloatEqual(y, {3.5, -3.5});
  y->Backward(OnDevice({3, -6}, y->Dims()));
  test::ExpectTensorFloatEqual(
      x->grad(), {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -1, -1, -1, -1, -1, -1});
}
INFINI_TRAIN_REGISTER_TEST(CifarVisionOpsTest);
}  // namespace infini_train
