#include <stddef.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
using Spatial = std::pair<int64_t, int64_t>;
std::shared_ptr<Tensor> Input(const std::vector<float> &v, int64_t h,
                              int64_t w) {
  return std::make_shared<Tensor>(v.data(), std::vector<int64_t>{1, 1, h, w},
                                  DataType::kFLOAT32, Device())
      ->RequiresGrad();
}
TEST(CpuPooling, NonDivisibleAdaptiveWindowsOverlap) {
  auto x = Input({1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3);
  nn::AdaptiveAvgPool2d pool({2, 2});
  auto y = pool({x})[0];
  test::ExpectTensorNear(y, {3, 4, 6, 7}, 0);
  y->Backward(Input({1, 2, 3, 4}, 2, 2));
  test::ExpectTensorNear(x->grad(), {.25, .75, .5, 1, 2.5, 1.5, .75, 1.75, 1},
                         0);
}
TEST(CpuPooling, AdaptiveExpandsSingleton) {
  auto x = Input({3}, 1, 1);
  nn::AdaptiveAvgPool2d pool({2, 3});
  auto y = pool({x})[0];
  test::ExpectTensorNear(y, {3, 3, 3, 3, 3, 3}, 0);
  y->Backward(Input({1, 2, 3, 4, 5, 6}, 2, 3));
  test::ExpectTensorNear(x->grad(), std::vector<float>{21}, 0);
}
TEST(CpuPooling, MaxPaddingFirstTieAndOverlappingGradients) {
  auto x = Input({-1, -1, -3, -4}, 2, 2);
  nn::MaxPool2d pool({2, 2}, {1, 1}, {1, 1});
  auto y = pool({x})[0];
  test::ExpectTensorNear(y, {-1, -1, -1, -1, -1, -1, -3, -3, -4}, 0);
  y->Backward(Input({1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3));
  test::ExpectTensorNear(x->grad(), {12, 9, 15, 9}, 0);
}
TEST(CpuPooling, MaxPropagatesNaNAndSendsGradientToLastNaN) {
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  auto x = Input({nan, 1, nan, -std::numeric_limits<float>::infinity()}, 1, 4);
  nn::MaxPool2d pool({1, 4});
  auto y = pool({x})[0];
  EXPECT_TRUE(std::isnan(*static_cast<const float *>(y->DataPtr())));
  y->Backward(Input({2}, 1, 1));
  test::ExpectTensorNear(x->grad(), {0, 0, 2, 0}, 0);
}
TEST(CpuPooling, InvalidConfiguration) {
  auto x = Input({1, 2, 3, 4}, 2, 2);
  EXPECT_DEATH(nn::AdaptiveAvgPool2d(Spatial(0, 1))({x}), "output");
  EXPECT_DEATH(
      nn::AdaptiveAvgPool2d(Spatial(std::numeric_limits<int>::max(), 2))({x}),
      "max_elements");
  EXPECT_DEATH(nn::MaxPool2d(Spatial(3, 3))({x}), "kernel");
  EXPECT_DEATH(nn::MaxPool2d(Spatial(2, 2), Spatial(0, 1))({x}), "stride");
  EXPECT_DEATH(nn::MaxPool2d(Spatial(1, 1), Spatial(1, 1), Spatial(1, 1))({x}),
               "padding");
  EXPECT_DEATH(nn::MaxPool2d(Spatial(1, 1))({x->View({1, 4})}), "size");
}
TEST(CpuPooling, PoolingMetadataAndFlattenForwardBackward) {
  nn::MaxPool2d max_pool({3, 3}, {2, 2}, {1, 1});
  EXPECT_EQ(max_pool.type(), nn::MaxPool2d::kType);
  EXPECT_EQ(max_pool.kernel_size(), Spatial(3, 3));
  EXPECT_EQ(max_pool.stride(), Spatial(2, 2));
  EXPECT_EQ(max_pool.padding(), Spatial(1, 1));

  nn::AdaptiveAvgPool2d avg_pool({1, 1});
  EXPECT_EQ(avg_pool.type(), nn::AdaptiveAvgPool2d::kType);
  EXPECT_EQ(avg_pool.output_size(), Spatial(1, 1));

  nn::Flatten flatten;
  EXPECT_EQ(flatten.type(), nn::Flatten::kType);
  EXPECT_EQ(flatten.start_dim(), 1);
  EXPECT_EQ(flatten.end_dim(), -1);

  std::vector<float> values(2 * 3 * 2 * 2);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i + 1);
  }
  auto x =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 3, 2, 2},
                               DataType::kFLOAT32, Device())
          ->RequiresGrad();
  auto pooled = avg_pool({x})[0];
  EXPECT_EQ(pooled->Dims(), (std::vector<int64_t>{2, 3, 1, 1}));
  auto flat = flatten({pooled})[0];
  EXPECT_EQ(flat->Dims(), (std::vector<int64_t>{2, 3}));
  test::ExpectTensorNear(flat, {2.5f, 6.5f, 10.5f, 14.5f, 18.5f, 22.5f}, 1e-6f);

  std::vector<float> upstream{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto dy =
      std::make_shared<Tensor>(upstream.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, Device());
  flat->Backward(dy);
  std::vector<float> expected_grad;
  for (float g : upstream) {
    for (int k = 0; k < 4; ++k) {
      expected_grad.push_back(g / 4.0f);
    }
  }
  test::ExpectTensorNear(x->grad(), expected_grad, 1e-6f);
}
}  // namespace
}  // namespace infini_train
