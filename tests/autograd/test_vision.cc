#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/vision.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class VisionTest : public InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Floats(const std::vector<float> &data,
                                 const std::vector<int64_t> &dims) {
    return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }
};

// Values are from an independent FP32 torch.nn.functional.conv2d run. Two
// samples exercise batch reduction in dW and two groups verify isolation.
TEST_P(VisionTest, GroupedPointwiseAllGradients) {
  auto layer =
      std::make_shared<nn::Conv2d>(4, 4, 1, 1, 0, 2, true, GetDevice());
  layer->parameter("weight")->CopyFrom(
      Floats({1, 2, 3, 4, 5, 6, 7, 8}, {4, 2, 1, 1}));
  layer->parameter("bias")->CopyFrom(Floats({0, 1, 2, 3}, {4}));
  auto x = Floats({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                  {2, 4, 1, 2})
               ->RequiresGrad();
  const auto y = (*layer)({x})[0];
  ExpectTensorNear(
      y, {7, 10, 16, 23, 69, 80, 94, 109, 31, 34, 72, 79, 157, 168, 214, 229},
      1e-5f);
  y->Backward(Floats({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {2, 4, 1, 2}));
  ExpectTensorNear(
      x->grad(),
      {10, 14, 14, 20, 74, 86, 86, 100, 42, 46, 62, 68, 170, 182, 198, 212},
      1e-5f);
  ExpectTensorNear(layer->parameter("weight")->grad(),
                   {186, 230, 230, 290, 426, 502, 502, 594}, 1e-5f);
  ExpectTensorNear(layer->parameter("bias")->grad(), {22, 30, 38, 46}, 1e-5f);
}

TEST_P(VisionTest, NormStatisticsTrainEvalAndGradient) {
  auto norm = std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.1f, GetDevice());
  auto x = Floats({1, 3, 5, 7}, {1, 1, 2, 2})->RequiresGrad();
  const auto y = (*norm)({x})[0];
  ExpectTensorNear(y, {-1.3416394f, -0.4472132f, 0.4472131f, 1.3416394f},
                   2e-6f);
  y->Backward(Floats({1, 2, 3, 5}, {1, 1, 2, 2}));
  ExpectTensorNear(
      x->grad(), {0.08944084f, -0.04472191f, -0.17888466f, 0.13416573f}, 2e-6f);
  ExpectTensorNear(norm->parameter("weight")->grad(), {5.813771f}, 2e-6f);
  ExpectTensorNear(norm->parameter("bias")->grad(), {11}, 1e-6f);
  auto state = norm->StateDict();
  ExpectTensorNear(state.at("running_mean"), {0.4f}, 1e-6f);
  ExpectTensorNear(state.at("running_var"), {1.5666667f}, 1e-6f);
  auto counter = state.at("num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<int64_t *>(counter.DataPtr()), 1);
  norm->Eval();
  auto test_x = Floats({0.4f}, {1, 1, 1, 1})->RequiresGrad();
  auto test_y = (*norm)({test_x})[0];
  ExpectTensorNear(test_y, {0}, 1e-6f);
  test_y->Backward(Floats({1}, {1, 1, 1, 1}));
  ExpectTensorNear(test_x->grad(), {0.7989336f}, 1e-5f);
  state = norm->StateDict();
  ExpectTensorNear(state.at("running_var"), {1.5666667f}, 1e-6f);
  EXPECT_EQ(*static_cast<int64_t *>(
                state.at("num_batches_tracked")->To(Device()).DataPtr()),
            1);
}

TEST_P(VisionTest, ReluAndClippedBoundaries) {
  auto a = Floats({-1, 0, 1, 6, 8}, {5})->RequiresGrad();
  auto clipped = std::make_shared<nn::ReLU6>();
  const auto y = (*clipped)({a})[0];
  ExpectTensorNear(y, {0, 0, 1, 6, 6}, 0);
  y->Backward(Floats({2, 2, 2, 2, 2}, {5}));
  ExpectTensorNear(a->grad(), {0, 0, 2, 0, 0}, 0);
  auto b = Floats({-1, 0, 1, 6, 8}, {5})->RequiresGrad();
  const auto y2 = (*std::make_shared<nn::ReLU>())({b})[0];
  ExpectTensorNear(y2, {0, 0, 1, 6, 8}, 0);
  y2->Backward(Floats({2, 2, 2, 2, 2}, {5}));
  ExpectTensorNear(b->grad(), {0, 0, 2, 2, 2}, 0);
}

TEST_P(VisionTest, OverlappingMaxPoolAndAdaptiveAverage) {
  auto x = Floats({0, 1, 5, 7, 20, 7, 1, 0, 3}, {1, 1, 3, 3})->RequiresGrad();
  auto maxpool = std::make_shared<nn::MaxPool2d>(2, 1);
  const auto y = (*maxpool)({x})[0];
  ExpectTensorNear(y, {20, 20, 20, 20}, 0);
  y->Backward(Floats({1, 2, 3, 4}, {1, 1, 2, 2}));
  ExpectTensorNear(x->grad(), {0, 0, 0, 0, 10, 0, 0, 0, 0}, 0);

  auto u = Floats({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3})->RequiresGrad();
  auto avgpool = std::make_shared<nn::AdaptiveAvgPool2d>(2);
  const auto v = (*avgpool)({u})[0];
  ExpectTensorNear(v, {3, 4, 6, 7}, 0);
  v->Backward(Floats({1, 2, 3, 4}, {1, 1, 2, 2}));
  ExpectTensorNear(u->grad(),
                   {0.25f, 0.75f, 0.5f, 1.f, 2.5f, 1.5f, 0.75f, 1.75f, 1.f}, 0);
}
TEST_P(VisionTest, StridedDepthwiseMultiplierWithoutBias) {
  auto layer =
      std::make_shared<nn::Conv2d>(2, 4, 1, 2, 0, 2, false, GetDevice());
  layer->parameter("weight")->CopyFrom(Floats({1, 2, 3, 4}, {4, 1, 1, 1}));
  auto x = Floats({1, 2, 3, 4, 5, 6, 7, 8}, {1, 2, 2, 2})->RequiresGrad();
  const auto y = (*layer)({x})[0];
  ExpectTensorNear(y, {1, 2, 15, 20}, 0);
  y->Backward(Floats({1, 2, 3, 4}, {1, 4, 1, 1}));
  ExpectTensorNear(x->grad(), {5, 0, 0, 0, 25, 0, 0, 0}, 0);
  ExpectTensorNear(layer->parameter("weight")->grad(), {1, 2, 15, 20}, 0);
  EXPECT_FALSE(layer->has_parameter("bias"));
}

TEST_P(VisionTest, NegativePaddingAndTiedMaxima) {
  auto x = Floats({-4, -2, -2, -5}, {1, 1, 2, 2})->RequiresGrad();
  auto pool = std::make_shared<nn::MaxPool2d>(2, 1, 1);
  const auto y = (*pool)({x})[0];
  ExpectTensorNear(y, {-4, -2, -2, -2, -2, -2, -2, -2, -5}, 0);
  y->Backward(Floats({1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 3, 3}));
  ExpectTensorNear(x->grad(), {1, 4, 3, 1}, 0);
}
INFINI_TRAIN_REGISTER_TEST(VisionTest);
}  // namespace
}  // namespace infini_train::test
