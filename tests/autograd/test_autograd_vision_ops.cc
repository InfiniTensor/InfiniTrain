#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

std::vector<float> ToHostVector(const std::shared_ptr<Tensor> &tensor) {
  Tensor cpu = tensor->To(Device());
  core::GetDeviceGuardImpl(tensor->GetDevice().type())
      ->SynchronizeDevice(tensor->GetDevice());
  const float *ptr = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(ptr, ptr + cpu.NumElements());
}

float DotProduct(const std::vector<float> &a, const std::vector<float> &b) {
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return static_cast<float>(sum);
}

int64_t AdaptiveStart(int64_t idx, int64_t in_size, int64_t out_size) {
  return (idx * in_size) / out_size;
}

int64_t AdaptiveEnd(int64_t idx, int64_t in_size, int64_t out_size) {
  return ((idx + 1) * in_size + out_size - 1) / out_size;
}

}  // namespace

class AutogradVisionOpsTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradVisionOpsTest, ReLUForwardAndBackward) {
  const std::vector<int64_t> dims{2, 3};
  const std::vector<float> x_vals{-2.5f, -0.0f, 0.0f, 0.25f, 3.5f, -1.0f};
  const std::vector<float> dy_vals{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice())
               ->RequiresGrad();
  auto dy = std::make_shared<Tensor>(dy_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());

  nn::ReLU relu;
  auto y = relu({x})[0];
  test::ExpectTensorFloatEqual(y, {0.0f, 0.0f, 0.0f, 0.25f, 3.5f, 0.0f});

  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  test::ExpectTensorFloatEqual(x->grad(), {0.0f, 0.0f, 0.0f, 4.0f, 5.0f, 0.0f});

  // Functional helper parity.
  auto y_fn = nn::function::ReLU(x);
  test::ExpectTensorFloatEqual(y_fn, {0.0f, 0.0f, 0.0f, 0.25f, 3.5f, 0.0f});
}

TEST_P(AutogradVisionOpsTest, ReLU6ForwardAndBackward) {
  const std::vector<int64_t> dims{1, 6};
  const std::vector<float> x_vals{-1.5f, 0.0f, 0.5f, 5.99f, 6.0f, 8.5f};
  const std::vector<float> dy_vals{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice())
               ->RequiresGrad();
  auto dy = std::make_shared<Tensor>(dy_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());

  nn::ReLU6 relu6;
  auto y = relu6({x})[0];
  test::ExpectTensorFloatEqual(y, {0.0f, 0.0f, 0.5f, 5.99f, 6.0f, 6.0f});

  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  // Boundaries x == 0.0 and x == 6.0 must have zero subgradient matching
  // PyTorch.
  test::ExpectTensorFloatEqual(x->grad(), {0.0f, 0.0f, 3.0f, 4.0f, 0.0f, 0.0f});

  auto y_fn = nn::function::ReLU6(x);
  test::ExpectTensorFloatEqual(y_fn, {0.0f, 0.0f, 0.5f, 5.99f, 6.0f, 6.0f});
}

TEST_P(AutogradVisionOpsTest, MaxPool2dOverlappingPaddingAndTieBreak) {
  // All-negative input verifies padding acts as -inf (not 0.0).
  const std::vector<int64_t> in_dims{1, 1, 3, 3};
  const std::vector<float> x_vals{
      -5.0f, -2.0f, -4.0f, -3.0f, -1.0f, -6.0f, -7.0f, -8.0f, -2.0f,
  };
  auto x = std::make_shared<Tensor>(x_vals.data(), in_dims, DataType::kFLOAT32,
                                    GetDevice())
               ->RequiresGrad();

  nn::MaxPool2d pool(/*kernel_size=*/2, /*stride=*/1, /*padding=*/1);
  auto y = pool({x})[0];
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{1, 1, 4, 4}));
  test::ExpectTensorFloatEqual(
      y, {-5.0f, -2.0f, -2.0f, -4.0f, -3.0f, -1.0f, -1.0f, -4.0f, -3.0f, -1.0f,
          -1.0f, -2.0f, -7.0f, -7.0f, -2.0f, -2.0f});

  const std::vector<float> dy_vals{
      1.0f, 2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,
      9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f,
  };
  auto dy = std::make_shared<Tensor>(dy_vals.data(), y->Dims(),
                                     DataType::kFLOAT32, GetDevice());
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  // Overlapping windows must accumulate gradients into shared argmax slots.
  test::ExpectTensorNear(
      x->grad(), {1.0f, 5.0f, 12.0f, 14.0f, 34.0f, 0.0f, 27.0f, 0.0f, 43.0f},
      1e-5f);

  // Tie-breaking must route gradient to the first maximum index.
  const std::vector<float> tie_vals{3.0f, 3.0f, 1.0f, 3.0f};
  auto x_tie = std::make_shared<Tensor>(tie_vals.data(),
                                        std::vector<int64_t>{1, 1, 2, 2},
                                        DataType::kFLOAT32, GetDevice())
                   ->RequiresGrad();
  nn::MaxPool2d pool2(/*kernel_size=*/2, /*stride=*/2, /*padding=*/0);
  auto y_tie = pool2({x_tie})[0];
  test::ExpectTensorFloatEqual(y_tie, std::vector<float>{3.0f});
  const std::vector<float> dy_tie_vals{2.5f};
  auto dy_tie = std::make_shared<Tensor>(dy_tie_vals.data(), y_tie->Dims(),
                                         DataType::kFLOAT32, GetDevice());
  y_tie->Backward(dy_tie);
  test::ExpectTensorFloatEqual(x_tie->grad(), {2.5f, 0.0f, 0.0f, 0.0f});
}

TEST_P(AutogradVisionOpsTest, AdaptiveAvgPool2dGlobalAndGeneral) {
  // Global Average Pooling fast path: output_size = (1, 1).
  const std::vector<int64_t> gap_dims{2, 2, 2, 3};
  std::vector<float> gap_x(24);
  for (size_t i = 0; i < gap_x.size(); ++i) {
    gap_x[i] = static_cast<float>(i + 1);
  }
  auto x_gap = std::make_shared<Tensor>(gap_x.data(), gap_dims,
                                        DataType::kFLOAT32, GetDevice())
                   ->RequiresGrad();
  nn::AdaptiveAvgPool2d gap(1);
  auto y_gap = gap({x_gap})[0];
  EXPECT_EQ(y_gap->Dims(), (std::vector<int64_t>{2, 2, 1, 1}));
  test::ExpectTensorNear(y_gap, {3.5f, 9.5f, 15.5f, 21.5f}, 1e-5f);

  const std::vector<float> dy_gap_vals{6.0f, -12.0f, 3.0f, 18.0f};
  auto dy_gap = std::make_shared<Tensor>(dy_gap_vals.data(), y_gap->Dims(),
                                         DataType::kFLOAT32, GetDevice());
  y_gap->Backward(dy_gap);
  ASSERT_NE(x_gap->grad(), nullptr);
  std::vector<float> expected_dx_gap(24);
  for (int p = 0; p < 4; ++p) {
    for (int k = 0; k < 6; ++k) {
      expected_dx_gap[p * 6 + k] = dy_gap_vals[p] / 6.0f;
    }
  }
  test::ExpectTensorNear(x_gap->grad(), expected_dx_gap, 1e-5f);

  // General non-divisible adaptive pooling: 7x5 -> 3x2.
  const int64_t n = 1;
  const int64_t c = 2;
  const int64_t in_h = 7;
  const int64_t in_w = 5;
  const int64_t out_h = 3;
  const int64_t out_w = 2;
  std::mt19937 gen(101);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  std::vector<float> x_vals(static_cast<size_t>(n * c * in_h * in_w));
  for (float &v : x_vals) {
    v = dist(gen);
  }
  std::vector<float> dy_vals(static_cast<size_t>(n * c * out_h * out_w));
  for (float &v : dy_vals) {
    v = dist(gen);
  }

  // Exact forward reference.
  std::vector<float> expected_y(dy_vals.size(), 0.0f);
  for (int64_t ch = 0; ch < c; ++ch) {
    for (int64_t oh = 0; oh < out_h; ++oh) {
      const int64_t hs = AdaptiveStart(oh, in_h, out_h);
      const int64_t he = AdaptiveEnd(oh, in_h, out_h);
      for (int64_t ow = 0; ow < out_w; ++ow) {
        const int64_t ws = AdaptiveStart(ow, in_w, out_w);
        const int64_t we = AdaptiveEnd(ow, in_w, out_w);
        double sum = 0.0;
        for (int64_t ih = hs; ih < he; ++ih) {
          for (int64_t iw = ws; iw < we; ++iw) {
            sum += x_vals[(ch * in_h + ih) * in_w + iw];
          }
        }
        expected_y[(ch * out_h + oh) * out_w + ow] = static_cast<float>(
            sum / static_cast<double>((he - hs) * (we - ws)));
      }
    }
  }

  auto x = std::make_shared<Tensor>(x_vals.data(),
                                    std::vector<int64_t>{n, c, in_h, in_w},
                                    DataType::kFLOAT32, GetDevice())
               ->RequiresGrad();
  nn::AdaptiveAvgPool2d pool(out_h, out_w);
  auto y = pool({x})[0];
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{n, c, out_h, out_w}));
  test::ExpectTensorNear(y, expected_y, 1e-5f);

  auto dy = std::make_shared<Tensor>(dy_vals.data(), y->Dims(),
                                     DataType::kFLOAT32, GetDevice());
  y->Backward(dy);
  const auto analytic_dx = ToHostVector(x->grad());

  // Central finite-difference verification of AdaptiveAvgPool2d backward.
  constexpr float kEps = 1e-3f;
  for (size_t i = 0; i < x_vals.size(); ++i) {
    std::vector<float> x_pos = x_vals;
    std::vector<float> x_neg = x_vals;
    x_pos[i] += kEps;
    x_neg[i] -= kEps;
    auto y_pos = pool({std::make_shared<Tensor>(
        x_pos.data(), std::vector<int64_t>{n, c, in_h, in_w},
        DataType::kFLOAT32, GetDevice())})[0];
    auto y_neg = pool({std::make_shared<Tensor>(
        x_neg.data(), std::vector<int64_t>{n, c, in_h, in_w},
        DataType::kFLOAT32, GetDevice())})[0];
    const float num_grad = (DotProduct(ToHostVector(y_pos), dy_vals) -
                            DotProduct(ToHostVector(y_neg), dy_vals)) /
                           (2.0f * kEps);
    EXPECT_NEAR(analytic_dx[i], num_grad, 2e-3f) << "index " << i;
  }
}

TEST_P(AutogradVisionOpsTest, FlattenForwardAndBackward) {
  const std::vector<int64_t> in_dims{2, 3, 2, 2};
  std::vector<float> x_vals(24);
  std::vector<float> dy_vals(24);
  for (size_t i = 0; i < 24; ++i) {
    x_vals[i] = static_cast<float>(i) * 0.5f - 4.0f;
    dy_vals[i] = static_cast<float>(24 - i) * 0.25f;
  }
  auto x = std::make_shared<Tensor>(x_vals.data(), in_dims, DataType::kFLOAT32,
                                    GetDevice())
               ->RequiresGrad();
  nn::Flatten flatten(/*start_dim=*/1, /*end_dim=*/-1);
  auto y = flatten({x})[0];
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{2, 12}));
  test::ExpectTensorFloatEqual(y, x_vals);

  auto dy = std::make_shared<Tensor>(dy_vals.data(), y->Dims(),
                                     DataType::kFLOAT32, GetDevice());
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), in_dims);
  test::ExpectTensorFloatEqual(x->grad(), dy_vals);
}

INFINI_TRAIN_REGISTER_TEST(AutogradVisionOpsTest);
