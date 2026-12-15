#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/autograd/dropout.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/pooling.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradVisionTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradVisionTest, ReLUAndReLU6ForwardBackward) {
  const std::vector<int64_t> dims{1, 5};
  std::vector<float> in_vals{-2.0f, 0.0f, 1.5f, 6.0f, 8.0f};
  std::vector<float> dy_vals{1.0f, 2.0f, 3.0f, 4.0f, 5.0f};

  auto x1 = std::make_shared<Tensor>(in_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  x1->set_requires_grad(true);
  auto dy = std::make_shared<Tensor>(dy_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());

  auto relu_fn = std::make_shared<autograd::ReLU>();
  auto y1 = relu_fn->Apply({x1});
  ASSERT_EQ(y1.size(), 1);
  test::ExpectTensorNear(y1[0], {0.0f, 0.0f, 1.5f, 6.0f, 8.0f}, 1e-6f);
  y1[0]->Backward(dy);
  ASSERT_NE(x1->grad(), nullptr);
  test::ExpectTensorNear(x1->grad(), {0.0f, 0.0f, 3.0f, 4.0f, 5.0f}, 1e-6f);

  auto x2 = std::make_shared<Tensor>(in_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  x2->set_requires_grad(true);
  auto relu6_fn = std::make_shared<autograd::ReLU6>();
  auto y2 = relu6_fn->Apply({x2});
  ASSERT_EQ(y2.size(), 1);
  test::ExpectTensorNear(y2[0], {0.0f, 0.0f, 1.5f, 6.0f, 6.0f}, 1e-6f);
  y2[0]->Backward(dy);
  ASSERT_NE(x2->grad(), nullptr);
  test::ExpectTensorNear(x2->grad(), {0.0f, 0.0f, 3.0f, 0.0f, 0.0f}, 1e-6f);
}

TEST_P(AutogradVisionTest, Conv2dStandardForwardBackward) {
  std::vector<float> x_vals{1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<float> w_vals{1, 0, 0, -1};
  std::vector<float> b_vals{0.5f};
  std::vector<float> dy_vals{1, 2, 3, 4};

  auto x =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{1, 1, 3, 3},
                               DataType::kFLOAT32, GetDevice());
  x->set_requires_grad(true);
  auto w =
      std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{1, 1, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  w->set_requires_grad(true);
  auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{1},
                                    DataType::kFLOAT32, GetDevice());
  b->set_requires_grad(true);
  auto dy =
      std::make_shared<Tensor>(dy_vals.data(), std::vector<int64_t>{1, 1, 2, 2},
                               DataType::kFLOAT32, GetDevice());

  auto fn = std::make_shared<autograd::Conv2d>(
      std::pair<int64_t, int64_t>{1, 1}, std::pair<int64_t, int64_t>{0, 0},
      std::pair<int64_t, int64_t>{1, 1}, 1);
  auto out = fn->Apply({x, w, b});
  ASSERT_EQ(out.size(), 1);
  EXPECT_EQ(out[0]->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  test::ExpectTensorNear(out[0], {-3.5f, -3.5f, -3.5f, -3.5f}, 1e-5f);

  out[0]->Backward(dy);
  test::ExpectTensorNear(
      x->grad(), {1.0f, 2.0f, 0.0f, 3.0f, 3.0f, -2.0f, 0.0f, -3.0f, -4.0f},
      1e-5f);
  test::ExpectTensorNear(w->grad(), {37.0f, 47.0f, 67.0f, 77.0f}, 1e-4f);
  test::ExpectTensorNear(b->grad(), std::vector<float>{10.0f}, 1e-5f);
}

TEST_P(AutogradVisionTest, Conv2dPointwise1x1ForwardBackward) {
  std::vector<float> x_vals{1, 2,  3,  4,  5,  6,  7,  8,
                            9, 10, 11, 12, 13, 14, 15, 16};
  std::vector<float> w_vals{1.0f, -1.0f, 0.5f, 2.0f};
  std::vector<float> b_vals{1.0f, -1.0f};

  auto x =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{2, 2, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  x->set_requires_grad(true);
  auto w =
      std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{2, 2, 1, 1},
                               DataType::kFLOAT32, GetDevice());
  w->set_requires_grad(true);
  auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{2},
                                    DataType::kFLOAT32, GetDevice());
  b->set_requires_grad(true);

  auto fn = std::make_shared<autograd::Conv2d>(
      std::pair<int64_t, int64_t>{1, 1}, std::pair<int64_t, int64_t>{0, 0},
      std::pair<int64_t, int64_t>{1, 1}, 1);
  auto out = fn->Apply({x, w, b});
  test::ExpectTensorNear(
      out[0],
      {-3.0f, -3.0f, -3.0f, -3.0f, 9.5f, 12.0f, 14.5f, 17.0f, -3.0f, -3.0f,
       -3.0f, -3.0f, 29.5f, 32.0f, 34.5f, 37.0f},
      1e-4f);

  auto dy = std::make_shared<Tensor>(std::vector<int64_t>{2, 2, 2, 2},
                                     DataType::kFLOAT32, GetDevice());
  dy->Fill(1.0f);
  out[0]->Backward(dy);
  test::ExpectTensorNear(x->grad(),
                         {1.5f, 1.5f, 1.5f, 1.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1.5f,
                          1.5f, 1.5f, 1.5f, 1.0f, 1.0f, 1.0f, 1.0f},
                         1e-4f);
  test::ExpectTensorNear(w->grad(), {52.0f, 84.0f, 52.0f, 84.0f}, 1e-4f);
  test::ExpectTensorNear(b->grad(), {8.0f, 8.0f}, 1e-5f);
}

TEST_P(AutogradVisionTest, Conv2dDepthwiseForwardBackward) {
  std::vector<float> x_vals{1, 2, 3, 4, 2, 4, 6, 8};
  std::vector<float> w_vals{1.0f, -1.0f, 2.0f, 0.5f, -1.0f, 0.0f, 1.0f, 3.0f};
  std::vector<float> dy_vals{
      1, 0, 0, 0, 2, 0, 0, 0, 3,  // ch0
      0, 0, 0, 0, 1, 0, 0, 0, 0,  // ch1
  };

  auto x =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{1, 2, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  x->set_requires_grad(true);
  auto w =
      std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{2, 1, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  w->set_requires_grad(true);
  auto dy =
      std::make_shared<Tensor>(dy_vals.data(), std::vector<int64_t>{1, 2, 3, 3},
                               DataType::kFLOAT32, GetDevice());

  auto fn = std::make_shared<autograd::Conv2d>(
      std::pair<int64_t, int64_t>{1, 1}, std::pair<int64_t, int64_t>{1, 1},
      std::pair<int64_t, int64_t>{1, 1}, 2);
  auto out = fn->Apply({x, w});
  test::ExpectTensorNear(
      out[0],
      {0.5f, 3.0f, 4.0f, 0.5f, 7.0f, 10.0f, -3.0f, -1.0f, 4.0f, 6.0f, 14.0f,
       4.0f, 18.0f, 28.0f, 4.0f, 0.0f, -6.0f, -8.0f},
      1e-5f);

  out[0]->Backward(dy);
  test::ExpectTensorNear(
      x->grad(), {2.5f, -2.0f, 4.0f, 4.0f, -1.0f, 0.0f, 1.0f, 3.0f}, 1e-5f);
  test::ExpectTensorNear(
      w->grad(), {14.0f, 4.0f, 6.0f, 9.0f, 2.0f, 4.0f, 6.0f, 8.0f}, 1e-5f);
}

TEST_P(AutogradVisionTest, Conv2dStridedDilatedGrouped) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 5, 5},
                                    DataType::kFLOAT32, GetDevice(), true);
  x->Fill(1.0f);
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{4, 2, 2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  w->Fill(0.5f);

  // dilation=2, kernel=2 -> effective kernel=3; (5 + 0 - 3)/2 + 1 = 2x2 output
  auto fn = std::make_shared<autograd::Conv2d>(
      std::pair<int64_t, int64_t>{2, 2}, std::pair<int64_t, int64_t>{0, 0},
      std::pair<int64_t, int64_t>{2, 2}, 2);
  auto out = fn->Apply({x, w});
  EXPECT_EQ(out[0]->Dims(), (std::vector<int64_t>{2, 4, 2, 2}));
  // Each output sums 2 channels * 4 kernel taps * 0.5 = 4.0
  test::ExpectTensorNear(out[0], std::vector<float>(32, 4.0f), 1e-5f);

  auto dy = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 2, 2},
                                     DataType::kFLOAT32, GetDevice());
  dy->Fill(1.0f);
  out[0]->Backward(dy);
  // 2 images * 4 outputs per image = 8 hits per weight tap
  test::ExpectTensorNear(w->grad(), std::vector<float>(32, 8.0f), 1e-4f);
  EXPECT_EQ(x->grad()->Dims(), (std::vector<int64_t>{2, 4, 5, 5}));
}

TEST_P(AutogradVisionTest, BatchNorm2dTrainEvalBackward) {
  std::vector<float> x_vals{1, 3, 2, 4, 5, 7, 6, 8};  // [N=2, C=2, H=1, W=2]
  std::vector<float> w_vals{2.0f, 1.0f};
  std::vector<float> b_vals{0.5f, -1.0f};

  auto x =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{2, 2, 1, 2},
                               DataType::kFLOAT32, GetDevice());
  x->set_requires_grad(true);
  auto w = std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{2},
                                    DataType::kFLOAT32, GetDevice());
  w->set_requires_grad(true);
  auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{2},
                                    DataType::kFLOAT32, GetDevice());
  b->set_requires_grad(true);
  auto running_mean = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                               DataType::kFLOAT32, GetDevice());
  running_mean->Fill(0.0f);
  auto running_var = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                              DataType::kFLOAT32, GetDevice());
  running_var->Fill(1.0f);

  auto fn = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f,
                                                    running_mean, running_var);
  auto y = fn->Apply({x, w, b})[0];
  // Channel 0: {1, 3, 5, 7} -> mean=4, std=sqrt(5.00001)=2.2360702
  // y0 = 2 * (x - 4) / 2.2360702 + 0.5
  test::ExpectTensorNear(y,
                         {-2.1832789f, -0.3944263f, -2.3416395f, -1.4472132f,
                          1.3944263f, 3.1832789f, -0.5527868f, 0.3416395f},
                         1e-4f);
  test::ExpectTensorNear(running_mean, {0.4f, 0.5f}, 1e-5f);
  test::ExpectTensorNear(running_var, {1.5666667f, 1.5666667f}, 1e-4f);

  std::vector<float> dy_vals{1, 2, 1, 1, 3, 4, 1, 1};
  auto dy =
      std::make_shared<Tensor>(dy_vals.data(), std::vector<int64_t>{2, 2, 1, 2},
                               DataType::kFLOAT32, GetDevice());
  y->Backward(dy);
  test::ExpectTensorNear(b->grad(), {10.0f, 4.0f}, 1e-5f);
  test::ExpectTensorNear(w->grad(), {4.4721315f, 0.0f}, 1e-4f);

  // Verify zero-sum grad_input per channel in training mode.
  auto dx_cpu = x->grad()->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const float *dxp = static_cast<const float *>(dx_cpu.DataPtr());
  EXPECT_NEAR(dxp[0] + dxp[1] + dxp[4] + dxp[5], 0.0f, 1e-5f);
  EXPECT_NEAR(dxp[2] + dxp[3] + dxp[6] + dxp[7], 0.0f, 1e-5f);

  // Eval mode leaves running stats untouched.
  auto eval_fn = std::make_shared<autograd::BatchNorm2d>(
      false, 0.1f, 1e-5f, running_mean, running_var);
  auto y_eval = eval_fn->Apply({x, w, b})[0];
  EXPECT_EQ(y_eval->Dims(), (std::vector<int64_t>{2, 2, 1, 2}));
  test::ExpectTensorNear(running_mean, {0.4f, 0.5f}, 1e-5f);
}

TEST_P(AutogradVisionTest, PoolingForwardBackward) {
  std::vector<float> x_vals{1, 4, 2, 3, 0, 2, 6, 1, 5};  // 1x1x3x3
  auto x_max =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{1, 1, 3, 3},
                               DataType::kFLOAT32, GetDevice());
  x_max->set_requires_grad(true);
  auto maxpool = std::make_shared<autograd::MaxPool2d>(
      std::pair<int64_t, int64_t>{2, 2}, std::pair<int64_t, int64_t>{1, 1},
      std::pair<int64_t, int64_t>{0, 0}, std::pair<int64_t, int64_t>{1, 1},
      false);
  auto max_out = maxpool->Apply({x_max})[0];
  test::ExpectTensorNear(max_out, {4.0f, 4.0f, 6.0f, 5.0f}, 1e-6f);
  auto dy = std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 2, 2},
                                     DataType::kFLOAT32, GetDevice());
  dy->Fill(1.0f);
  max_out->Backward(dy);
  test::ExpectTensorNear(x_max->grad(),
                         {0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f},
                         1e-6f);

  auto x_avg =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{1, 1, 3, 3},
                               DataType::kFLOAT32, GetDevice());
  x_avg->set_requires_grad(true);
  auto avgpool = std::make_shared<autograd::AvgPool2d>(
      std::pair<int64_t, int64_t>{2, 2}, std::pair<int64_t, int64_t>{1, 1},
      std::pair<int64_t, int64_t>{0, 0}, false, true);
  auto avg_out = avgpool->Apply({x_avg})[0];
  test::ExpectTensorNear(avg_out, {2.0f, 2.0f, 2.5f, 2.0f}, 1e-5f);
  avg_out->Backward(dy);
  test::ExpectTensorNear(
      x_avg->grad(), {0.25f, 0.5f, 0.25f, 0.5f, 1.0f, 0.5f, 0.25f, 0.5f, 0.25f},
      1e-5f);

  std::vector<float> ada_vals{1, 2, 3, 4, 5, 6, 7, 8};  // 1x2x2x2
  auto x_ada = std::make_shared<Tensor>(ada_vals.data(),
                                        std::vector<int64_t>{1, 2, 2, 2},
                                        DataType::kFLOAT32, GetDevice());
  x_ada->set_requires_grad(true);
  auto adapool = std::make_shared<autograd::AdaptiveAvgPool2d>(
      std::pair<int64_t, int64_t>{1, 1});
  auto ada_out = adapool->Apply({x_ada})[0];
  test::ExpectTensorNear(ada_out, {2.5f, 6.5f}, 1e-5f);
  auto dy_ada = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 1, 1},
                                         DataType::kFLOAT32, GetDevice());
  dy_ada->Fill(2.0f);
  ada_out->Backward(dy_ada);
  test::ExpectTensorNear(x_ada->grad(), std::vector<float>(8, 0.5f), 1e-5f);
}

TEST_P(AutogradVisionTest, DropoutScaleAndAutocastBF16) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{4, 64},
                                    DataType::kFLOAT32, GetDevice(), true);
  x->Fill(2.0f);
  auto drop = std::make_shared<autograd::Dropout>(0.5f);
  auto y = drop->Apply({x})[0];
  auto dy = std::make_shared<Tensor>(std::vector<int64_t>{4, 64},
                                     DataType::kFLOAT32, GetDevice());
  dy->Fill(1.0f);
  y->Backward(dy);

  auto y_cpu = y->To(Device());
  auto dx_cpu = x->grad()->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const float *yp = static_cast<const float *>(y_cpu.DataPtr());
  const float *dxp = static_cast<const float *>(dx_cpu.DataPtr());
  int kept = 0;
  for (int i = 0; i < 256; ++i) {
    if (yp[i] > 0.0f) {
      EXPECT_NEAR(yp[i], 4.0f, 1e-5f);
      EXPECT_NEAR(dxp[i], 2.0f, 1e-5f);
      ++kept;
    } else {
      EXPECT_NEAR(dxp[i], 0.0f, 1e-5f);
    }
  }
  EXPECT_GT(kept, 70);
  EXPECT_LT(kept, 186);

  // Verify AutocastGuard BF16 works for Conv2d + BatchNorm2d without crashing.
  if (GetDevice().IsCUDA()) {
    auto cx = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4, 4},
                                       DataType::kFLOAT32, GetDevice(), true);
    cx->Fill(1.0f);
    auto cw = std::make_shared<Tensor>(std::vector<int64_t>{4, 3, 3, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
    cw->Fill(0.1f);
    auto rm = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
    rm->Fill(0.0f);
    auto rv = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
    rv->Fill(1.0f);

    AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
    auto cy =
        std::make_shared<autograd::Conv2d>(std::pair<int64_t, int64_t>{1, 1},
                                           std::pair<int64_t, int64_t>{1, 1},
                                           std::pair<int64_t, int64_t>{1, 1}, 1)
            ->Apply({cx, cw})[0];
    EXPECT_EQ(cy->Dtype(), DataType::kBFLOAT16);
    auto bn_out =
        std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm, rv)
            ->Apply({cy})[0];
    EXPECT_EQ(bn_out->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(rm->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(rv->Dtype(), DataType::kFLOAT32);
    auto bn_dy = std::make_shared<Tensor>(bn_out->Dims(), DataType::kBFLOAT16,
                                          GetDevice());
    bn_dy->Fill(1.0f);
    bn_out->Backward(bn_dy);
    EXPECT_NE(cw->grad(), nullptr);
    EXPECT_EQ(cw->grad()->Dtype(), DataType::kFLOAT32);
    EXPECT_NE(cx->grad(), nullptr);
  }
}

TEST_P(AutogradVisionTest, WinogradAndDepthwiseSharedExactVsCPU) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA-vs-CPU numerical verification";
  }

  // 1) Winograd F(2x2, 3x3) on both even (8x8) and odd (7x5) spatial sizes,
  //    C_in=32, C_out=32 (triggers Winograd path on CUDA).
  for (const auto [H, W] :
       std::vector<std::pair<int64_t, int64_t>>{{8, 8}, {7, 5}}) {
    const int64_t N = 2, C_in = 32, C_out = 32;
    std::vector<float> x_vals(N * C_in * H * W);
    std::vector<float> w_vals(C_out * C_in * 9);
    std::vector<float> b_vals(C_out);
    std::vector<float> dy_vals(N * C_out * H * W);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 29) - 14) * 0.05f;
    }
    for (size_t i = 0; i < w_vals.size(); ++i) {
      w_vals[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < b_vals.size(); ++i) {
      b_vals[i] = static_cast<float>(static_cast<int>(i) - 16) * 0.02f;
    }
    for (size_t i = 0; i < dy_vals.size(); ++i) {
      dy_vals[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 19) - 9) * 0.04f;
    }

    auto run_conv = [&](Device dev) {
      auto x = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{N, C_in, H, W},
                                        DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(w_vals.data(),
                                        std::vector<int64_t>{C_out, C_in, 3, 3},
                                        DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto b = std::make_shared<Tensor>(
          b_vals.data(), std::vector<int64_t>{C_out}, DataType::kFLOAT32, dev);
      b->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(dy_vals.data(),
                                         std::vector<int64_t>{N, C_out, H, W},
                                         DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w, b})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad(), b->grad()};
    };

    auto [y_cpu, dx_cpu, dw_cpu, db_cpu] = run_conv(Device());
    auto [y_gpu, dx_gpu, dw_gpu, db_gpu] = run_conv(GetDevice());
    auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                            const std::shared_ptr<Tensor> &b, float tol) {
      auto bc = b->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const float *pa = static_cast<const float *>(a->DataPtr());
      const float *pb = static_cast<const float *>(bc.DataPtr());
      for (size_t i = 0; i < a->NumElements(); ++i) {
        ASSERT_NEAR(pa[i], pb[i], tol)
            << "idx=" << i << " H=" << H << " W=" << W;
      }
    };
    expect_close(y_cpu, y_gpu, 1e-4f);
    expect_close(dx_cpu, dx_gpu, 1e-4f);
    expect_close(dw_cpu, dw_gpu, 5e-4f);
    expect_close(db_cpu, db_gpu, 1e-4f);
  }

  // 2) Shared-memory Depthwise 3x3 s=1,p=1 + split-M BackwardWeight (32x32 &
  // 16x16).
  for (const int64_t side : {int64_t{32}, int64_t{16}}) {
    const int64_t N = 4, C = 32, H = side, W = side;
    std::vector<float> x_vals(N * C * H * W);
    std::vector<float> w_vals(C * 9);
    std::vector<float> dy_vals(N * C * H * W);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] =
          static_cast<float>((static_cast<int>(i * 7 + 1) % 23) - 11) * 0.05f;
    }
    for (size_t i = 0; i < w_vals.size(); ++i) {
      w_vals[i] =
          static_cast<float>((static_cast<int>(i * 5 + 3) % 17) - 8) * 0.1f;
    }
    for (size_t i = 0; i < dy_vals.size(); ++i) {
      dy_vals[i] =
          static_cast<float>((static_cast<int>(i * 11 + 2) % 19) - 9) * 0.04f;
    }

    auto run_dw = [&](Device dev) {
      auto x = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{N, C, H, W},
                                        DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(w_vals.data(),
                                        std::vector<int64_t>{C, 1, 3, 3},
                                        DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(dy_vals.data(),
                                         std::vector<int64_t>{N, C, H, W},
                                         DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, C)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [y_cpu, dx_cpu, dw_cpu] = run_dw(Device());
    auto [y_gpu, dx_gpu, dw_gpu] = run_dw(GetDevice());
    auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                            const std::shared_ptr<Tensor> &b, float tol) {
      auto bc = b->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const float *pa = static_cast<const float *>(a->DataPtr());
      const float *pb = static_cast<const float *>(bc.DataPtr());
      for (size_t i = 0; i < a->NumElements(); ++i) {
        ASSERT_NEAR(pa[i], pb[i], tol) << "dw idx=" << i;
      }
    };
    expect_close(y_cpu, y_gpu, 1e-5f);
    expect_close(dx_cpu, dx_gpu, 1e-5f);
    expect_close(dw_cpu, dw_gpu, 5e-4f);
  }

  // Test Winograd F(4x4, 3x3) single-tile (4x4), small-HW shared depthwise
  // (8x8 with N=6, 4x4 with N=19), and Zero-Permute 1x1 batched BackwardWeight
  // (both scalar and float4 Vec4 reduction paths).
  {
    const int64_t N = 2, Cin = 32, Cout = 32, H = 4, W = 4;
    std::vector<float> x_vals(N * Cin * H * W);
    std::vector<float> w_vals(Cout * Cin * 9);
    std::vector<float> dy_vals(N * Cout * H * W);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 19) - 9) * 0.05f;
    }
    for (size_t i = 0; i < w_vals.size(); ++i) {
      w_vals[i] =
          static_cast<float>((static_cast<int>(i * 7 + 5) % 17) - 8) * 0.04f;
    }
    for (size_t i = 0; i < dy_vals.size(); ++i) {
      dy_vals[i] =
          static_cast<float>((static_cast<int>(i * 13 + 1) % 23) - 11) * 0.05f;
    }
    auto run_4x4 = [&](Device dev) {
      auto x = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{N, Cin, H, W},
                                        DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(w_vals.data(),
                                        std::vector<int64_t>{Cout, Cin, 3, 3},
                                        DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(dy_vals.data(),
                                         std::vector<int64_t>{N, Cout, H, W},
                                         DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };
    auto [y_c, dx_c, dw_c] = run_4x4(Device());
    auto [y_g, dx_g, dw_g] = run_4x4(GetDevice());
    auto check_t = [&](const std::shared_ptr<Tensor> &a,
                       const std::shared_ptr<Tensor> &b, float tol) {
      auto bc = b->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const float *pa = static_cast<const float *>(a->DataPtr());
      const float *pb = static_cast<const float *>(bc.DataPtr());
      for (size_t i = 0; i < a->NumElements(); ++i) {
        ASSERT_NEAR(pa[i], pb[i], tol) << "f4x3_4x4 idx=" << i;
      }
    };
    check_t(y_c, y_g, 2e-4f);
    check_t(dx_c, dx_g, 2e-4f);
    check_t(dw_c, dw_g, 5e-4f);
  }

  for (auto [N, C, H, W] :
       std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>>{
           {6, 32, 8, 8}, {19, 32, 4, 4}}) {
    std::vector<float> x_vals(N * C * H * W);
    std::vector<float> w_vals(C * 9);
    std::vector<float> dy_vals(N * C * H * W);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] =
          static_cast<float>((static_cast<int>(i * 17 + 1) % 29) - 14) * 0.05f;
      dy_vals[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 31) - 15) * 0.05f;
    }
    for (size_t i = 0; i < w_vals.size(); ++i) {
      w_vals[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 19) - 9) * 0.05f;
    }
    auto run_small_dw = [&](Device dev) {
      auto x = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{N, C, H, W},
                                        DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(w_vals.data(),
                                        std::vector<int64_t>{C, 1, 3, 3},
                                        DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(dy_vals.data(),
                                         std::vector<int64_t>{N, C, H, W},
                                         DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, C)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };
    auto [y_c, dx_c, dw_c] = run_small_dw(Device());
    auto [y_g, dx_g, dw_g] = run_small_dw(GetDevice());
    auto check_t = [&](const std::shared_ptr<Tensor> &a,
                       const std::shared_ptr<Tensor> &b, float tol) {
      auto bc = b->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const float *pa = static_cast<const float *>(a->DataPtr());
      const float *pb = static_cast<const float *>(bc.DataPtr());
      for (size_t i = 0; i < a->NumElements(); ++i) {
        ASSERT_NEAR(pa[i], pb[i], tol) << "small_dw H=" << H << " idx=" << i;
      }
    };
    check_t(y_c, y_g, 1e-5f);
    check_t(dx_c, dx_g, 1e-5f);
    check_t(dw_c, dw_g, 5e-4f);
  }

  // Zero-permute 1x1 pointwise batched BackwardWeight (scalar & Vec4 reduce)
  for (auto [Cin, Cout] :
       std::vector<std::pair<int64_t, int64_t>>{{32, 48}, {64, 64}}) {
    const int64_t N = 4, H = 16, W = 16;
    std::vector<float> x_vals(N * Cin * H * W);
    std::vector<float> w_vals(Cout * Cin);
    std::vector<float> dy_vals(N * Cout * H * W);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] =
          static_cast<float>((static_cast<int>(i * 7 + 1) % 23) - 11) * 0.05f;
    }
    for (size_t i = 0; i < w_vals.size(); ++i) {
      w_vals[i] =
          static_cast<float>((static_cast<int>(i * 11 + 2) % 19) - 9) * 0.05f;
    }
    for (size_t i = 0; i < dy_vals.size(); ++i) {
      dy_vals[i] =
          static_cast<float>((static_cast<int>(i * 13 + 3) % 29) - 14) * 0.05f;
    }
    auto run_pw = [&](Device dev) {
      auto x = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{N, Cin, H, W},
                                        DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(w_vals.data(),
                                        std::vector<int64_t>{Cout, Cin, 1, 1},
                                        DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(dy_vals.data(),
                                         std::vector<int64_t>{N, Cout, H, W},
                                         DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{0, 0},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };
    auto [y_c, dx_c, dw_c] = run_pw(Device());
    auto [y_g, dx_g, dw_g] = run_pw(GetDevice());
    auto check_t = [&](const std::shared_ptr<Tensor> &a,
                       const std::shared_ptr<Tensor> &b, float tol) {
      auto bc = b->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const float *pa = static_cast<const float *>(a->DataPtr());
      const float *pb = static_cast<const float *>(bc.DataPtr());
      for (size_t i = 0; i < a->NumElements(); ++i) {
        ASSERT_NEAR(pa[i], pb[i], tol) << "pw1x1 Cout=" << Cout << " idx=" << i;
      }
    };
    check_t(y_c, y_g, 1e-4f);
    check_t(dx_c, dx_g, 1e-4f);
    check_t(dw_c, dw_g, 5e-4f);
  }

  // Parallel Split-K Winograd F(4x4, 3x3) BackwardWeight (N=64, 16x16 ->
  // P=1024, split_k=4) + coalesced FlipTranspose dX vs CPU reference.
  {
    const int64_t N = 64, C_in = 32, C_out = 32, H = 16, W = 16;
    std::vector<float> x_vals(N * C_in * H * W);
    std::vector<float> w_vals(C_out * C_in * 9);
    std::vector<float> dy_vals(N * C_out * H * W);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] =
          static_cast<float>((static_cast<int>(i * 7 + 1) % 19) - 9) * 0.02f;
    }
    for (size_t i = 0; i < w_vals.size(); ++i) {
      w_vals[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 17) - 8) * 0.03f;
    }
    for (size_t i = 0; i < dy_vals.size(); ++i) {
      dy_vals[i] =
          static_cast<float>((static_cast<int>(i * 13 + 5) % 23) - 11) * 0.02f;
    }
    auto run_splitk = [&](Device dev) {
      auto x = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{N, C_in, H, W},
                                        DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(w_vals.data(),
                                        std::vector<int64_t>{C_out, C_in, 3, 3},
                                        DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(dy_vals.data(),
                                         std::vector<int64_t>{N, C_out, H, W},
                                         DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };
    auto [y_c, dx_c, dw_c] = run_splitk(Device());
    auto [y_g, dx_g, dw_g] = run_splitk(GetDevice());
    auto check_t = [&](const std::shared_ptr<Tensor> &a,
                       const std::shared_ptr<Tensor> &b, float tol) {
      auto bc = b->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const float *pa = static_cast<const float *>(a->DataPtr());
      const float *pb = static_cast<const float *>(bc.DataPtr());
      for (size_t i = 0; i < a->NumElements(); ++i) {
        ASSERT_NEAR(pa[i], pb[i], tol) << "splitk idx=" << i;
      }
    };
    check_t(y_c, y_g, 2e-4f);
    check_t(dx_c, dx_g, 2e-4f);
    check_t(dw_c, dw_g, 2e-3f);
  }

  // Multi-block & single-pass shifted-FP32 BatchNorm2d stability vs CPU
  // (large +1000.0 channel offset verifies zero catastrophic cancellation).
  {
    const int64_t N = 64, C = 8, H = 16, W = 16;
    std::vector<float> x_vals(N * C * H * W);
    std::vector<float> dy_vals(N * C * H * W);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] =
          1000.0f +
          static_cast<float>((static_cast<int>(i * 17 + 3) % 31) - 15) * 0.1f;
      dy_vals[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 23) - 11) * 0.05f;
    }
    auto run_bn = [&](Device dev) {
      auto x = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{N, C, H, W},
                                        DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                        DataType::kFLOAT32, dev, true);
      w->Fill(1.25f);
      auto b = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                        DataType::kFLOAT32, dev, true);
      b->Fill(-0.25f);
      auto rm = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                         DataType::kFLOAT32, dev);
      rm->Fill(0.0f);
      auto rv = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                         DataType::kFLOAT32, dev);
      rv->Fill(1.0f);
      auto dy = std::make_shared<Tensor>(dy_vals.data(),
                                         std::vector<int64_t>{N, C, H, W},
                                         DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm,
                                                       rv, nullptr, 1)
                   ->Apply({x, w, b})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad(), b->grad(), rm, rv};
    };
    auto [yc, dxc, dwc, dbc, rmc, rvc] = run_bn(Device());
    auto [yg, dxg, dwg, dbg, rmg, rvg] = run_bn(GetDevice());
    auto check_t = [&](const std::shared_ptr<Tensor> &a,
                       const std::shared_ptr<Tensor> &b, float tol) {
      auto bc = b->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const float *pa = static_cast<const float *>(a->DataPtr());
      const float *pb = static_cast<const float *>(bc.DataPtr());
      for (size_t i = 0; i < a->NumElements(); ++i) {
        ASSERT_NEAR(pa[i], pb[i], tol) << "bn_shifted idx=" << i;
      }
    };
    check_t(yc, yg, 1e-4f);
    check_t(dxc, dxg, 1e-4f);
    check_t(dwc, dwg, 2e-3f);
    check_t(dbc, dbg, 2e-3f);
    check_t(rmc, rmg, 1e-3f);
    check_t(rvc, rvg, 1e-4f);
  }

  // V13-5 & V13-6 CUDA-vs-CPU coverage:
  // (a) Depthwise 3x3 stride-2 (32x32->16x16 & 8x8->4x4)
  // (b) Standard 3x3 s=2 p=1 & 1x1 s=2 p=0 (Im2Col3x3S2SharedVec,
  //     Im2Col1x1S2Vec4, Col2Im3x3S2Vec4, Col2Im1x1S2Vec4)
  // (c) Pointwise 1x1 4x4 PermuteTiled (N=16) & 8x8 ReduceBatchSum 8x32 (N=32)
  {
    auto check_close = [&](const std::shared_ptr<Tensor> &a,
                           const std::shared_ptr<Tensor> &b, float tol,
                           const char *tag) {
      auto bc = b->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const float *pa = static_cast<const float *>(a->DataPtr());
      const float *pb = static_cast<const float *>(bc.DataPtr());
      for (size_t i = 0; i < a->NumElements(); ++i) {
        ASSERT_NEAR(pa[i], pb[i], tol) << tag << " idx=" << i;
      }
    };

    struct ConvCase {
      int64_t N, Cin, Cout, H, W, K, S, P, G;
      const char *name;
    };
    const std::vector<ConvCase> cases = {
        {8, 16, 16, 32, 32, 3, 2, 1, 16, "dw_s2_32"},
        {32, 16, 16, 8, 8, 3, 2, 1, 16, "dw_s2_8"},
        {4, 16, 16, 16, 16, 3, 2, 1, 1, "std_3x3_s2_16"},
        {4, 16, 16, 16, 16, 1, 2, 0, 1, "std_1x1_s2_16"},
        {16, 16, 16, 4, 4, 1, 1, 0, 1, "pw_1x1_4x4_tiled"},
        {32, 32, 32, 8, 8, 1, 1, 0, 1, "pw_1x1_8x8_red8x32"},
    };
    for (const auto &cs : cases) {
      const int64_t Hout = (cs.H + 2 * cs.P - cs.K) / cs.S + 1;
      const int64_t Wout = (cs.W + 2 * cs.P - cs.K) / cs.S + 1;
      const int64_t Cin_g = cs.Cin / cs.G;
      std::vector<float> xv(cs.N * cs.Cin * cs.H * cs.W);
      std::vector<float> wv(cs.Cout * Cin_g * cs.K * cs.K);
      std::vector<float> dyv(cs.N * cs.Cout * Hout * Wout);
      for (size_t i = 0; i < xv.size(); ++i) {
        xv[i] = static_cast<float>((static_cast<int>(i * 17 + 3) % 29) - 14) *
                0.04f;
      }
      for (size_t i = 0; i < wv.size(); ++i) {
        wv[i] = static_cast<float>((static_cast<int>(i * 11 + 5) % 23) - 11) *
                0.05f;
      }
      for (size_t i = 0; i < dyv.size(); ++i) {
        dyv[i] = static_cast<float>((static_cast<int>(i * 13 + 7) % 31) - 15) *
                 0.04f;
      }
      auto run_case = [&](Device dev) {
        auto x = std::make_shared<Tensor>(
            xv.data(), std::vector<int64_t>{cs.N, cs.Cin, cs.H, cs.W},
            DataType::kFLOAT32, dev);
        x->set_requires_grad(true);
        auto w = std::make_shared<Tensor>(
            wv.data(), std::vector<int64_t>{cs.Cout, Cin_g, cs.K, cs.K},
            DataType::kFLOAT32, dev);
        w->set_requires_grad(true);
        auto dy = std::make_shared<Tensor>(
            dyv.data(), std::vector<int64_t>{cs.N, cs.Cout, Hout, Wout},
            DataType::kFLOAT32, dev);
        auto y = std::make_shared<autograd::Conv2d>(
                     std::pair<int64_t, int64_t>{cs.S, cs.S},
                     std::pair<int64_t, int64_t>{cs.P, cs.P},
                     std::pair<int64_t, int64_t>{1, 1}, cs.G)
                     ->Apply({x, w})[0];
        y->Backward(dy);
        return std::tuple{y, x->grad(), w->grad()};
      };
      auto [yc, dxc, dwc] = run_case(Device());
      auto [yg, dxg, dwg] = run_case(GetDevice());
      check_close(yc, yg, 1e-4f, cs.name);
      check_close(dxc, dxg, 1e-4f, cs.name);
      check_close(dwc, dwg, 1e-3f, cs.name);
    }
  }
}

TEST_P(AutogradVisionTest, SGDBF16ShadowWeightsBitExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "BF16 shadow weights test requires CUDA";
  }

  const int64_t N = 2, Cin = 8, Cout = 8, H = 4, W = 4;
  std::vector<float> xv(N * Cin * H * W);
  std::vector<float> wv(Cout * Cin * 9);
  std::vector<float> dyv(N * Cout * H * W);
  for (size_t i = 0; i < xv.size(); ++i) {
    xv[i] =
        static_cast<float>((static_cast<int>(i * 19 + 5) % 29) - 14) * 0.05f;
  }
  for (size_t i = 0; i < wv.size(); ++i) {
    wv[i] =
        static_cast<float>((static_cast<int>(i * 13 + 3) % 23) - 11) * 0.04f;
  }
  for (size_t i = 0; i < dyv.size(); ++i) {
    dyv[i] =
        static_cast<float>((static_cast<int>(i * 7 + 11) % 31) - 15) * 0.03f;
  }

  auto make_pair = [&]() {
    auto x =
        std::make_shared<Tensor>(xv.data(), std::vector<int64_t>{N, Cin, H, W},
                                 DataType::kFLOAT32, GetDevice());
    auto w = std::make_shared<Tensor>(wv.data(),
                                      std::vector<int64_t>{Cout, Cin, 3, 3},
                                      DataType::kFLOAT32, GetDevice());
    w->set_requires_grad(true);
    auto dy_f32 = std::make_shared<Tensor>(dyv.data(),
                                           std::vector<int64_t>{N, Cout, H, W},
                                           DataType::kFLOAT32, GetDevice());
    auto dy = std::make_shared<Tensor>(dy_f32->To(DataType::kBFLOAT16));
    return std::tuple{x, w, dy};
  };

  auto [x_ref, w_ref, dy_ref] = make_pair();
  auto [x_sh, w_sh, dy_sh] = make_pair();
  optimizers::SGD opt_ref(NamedParameterList{{"w", w_ref}}, 0.1f, 0.9f, 5e-4f);
  optimizers::SGD opt_sh(NamedParameterList{{"w", w_sh}}, 0.1f, 0.9f, 5e-4f);
  opt_sh.EnableBF16ShadowWeights();

  for (int step = 0; step < 3; ++step) {
    opt_ref.ZeroGrad(false);
    opt_sh.ZeroGrad(false);
    {
      AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x_ref, w_ref})[0];
      y->Backward(dy_ref);
    }
    opt_ref.Step();

    {
      AutocastGuard guard(AutocastContext{true, GetDevice().type(),
                                          DataType::kBFLOAT16,
                                          opt_sh.bf16_shadow_map()});
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x_sh, w_sh})[0];
      y->Backward(dy_sh);
    }
    opt_sh.Step();
  }

  auto w_ref_cpu = w_ref->To(Device());
  auto w_sh_cpu = w_sh->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  EXPECT_EQ(std::memcmp(w_ref_cpu.DataPtr(), w_sh_cpu.DataPtr(),
                        w_ref_cpu.SizeInBytes()),
            0);

  // Verify LoadStateDict refreshes BF16 shadow weights bit-exactly.
  auto saved = opt_ref.StateDict();
  w_sh->Fill(0.25f);
  w_ref->Fill(0.25f);
  opt_sh.LoadStateDict(saved);
  ASSERT_NE(opt_sh.bf16_shadow_map(), nullptr);
  auto it = opt_sh.bf16_shadow_map()->find(w_sh.get());
  ASSERT_NE(it, opt_sh.bf16_shadow_map()->end());
  auto expected_bf16 = w_ref->To(DataType::kBFLOAT16).To(Device());
  auto actual_bf16 = it->second->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  EXPECT_EQ(std::memcmp(expected_bf16.DataPtr(), actual_bf16.DataPtr(),
                        expected_bf16.SizeInBytes()),
            0);
}

TEST_P(AutogradVisionTest, FusedBatchNormActivationAndAddReLU) {
  const int64_t N = 2, C = 4, H = 4, W = 4;
  std::vector<float> x_vals(N * C * H * W);
  std::vector<float> dy_vals(N * C * H * W);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] =
        static_cast<float>((static_cast<int>(i * 19 + 5) % 41) - 20) * 0.25f;
    dy_vals[i] =
        static_cast<float>((static_cast<int>(i * 13 + 3) % 29) - 14) * 0.1f;
  }

  for (int32_t act_type : {1, 2}) {
    auto make_bn_inputs = [&]() {
      auto x = std::make_shared<Tensor>(x_vals.data(),
                                        std::vector<int64_t>{N, C, H, W},
                                        DataType::kFLOAT32, GetDevice());
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                        DataType::kFLOAT32, GetDevice(), true);
      w->Fill(1.5f);
      auto b = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                        DataType::kFLOAT32, GetDevice(), true);
      b->Fill(0.5f);
      auto rm = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                         DataType::kFLOAT32, GetDevice());
      rm->Fill(0.0f);
      auto rv = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                         DataType::kFLOAT32, GetDevice());
      rv->Fill(1.0f);
      return std::tuple{x, w, b, rm, rv};
    };

    auto dy = std::make_shared<Tensor>(dy_vals.data(),
                                       std::vector<int64_t>{N, C, H, W},
                                       DataType::kFLOAT32, GetDevice());
    auto [x1, w1, b1, rm1, rv1] = make_bn_inputs();
    auto h1 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm1,
                                                      rv1, nullptr, 0)
                  ->Apply({x1, w1, b1})[0];
    auto y1 = (act_type == 1)
                  ? std::make_shared<autograd::ReLU>()->Apply({h1})[0]
                  : std::make_shared<autograd::ReLU6>()->Apply({h1})[0];
    y1->Backward(dy);

    auto [x2, w2, b2, rm2, rv2] = make_bn_inputs();
    auto y2 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm2,
                                                      rv2, nullptr, act_type)
                  ->Apply({x2, w2, b2})[0];
    y2->Backward(dy);

    auto expect_same = [&](const std::shared_ptr<Tensor> &a,
                           const std::shared_ptr<Tensor> &b) {
      auto ac = a->To(Device());
      auto bc = b->To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const float *pa = static_cast<const float *>(ac.DataPtr());
      const float *pb = static_cast<const float *>(bc.DataPtr());
      for (size_t i = 0; i < ac.NumElements(); ++i) {
        EXPECT_NEAR(pa[i], pb[i], 1e-5f) << "act=" << act_type << " idx=" << i;
      }
    };
    expect_same(y1, y2);
    expect_same(x1->grad(), x2->grad());
    expect_same(w1->grad(), w2->grad());
    expect_same(b1->grad(), b2->grad());
    expect_same(rm1, rm2);
    expect_same(rv1, rv2);
  }

  // Fused AddReLU check
  auto a =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{N, C, H, W},
                               DataType::kFLOAT32, GetDevice());
  a->set_requires_grad(true);
  auto b =
      std::make_shared<Tensor>(dy_vals.data(), std::vector<int64_t>{N, C, H, W},
                               DataType::kFLOAT32, GetDevice());
  b->set_requires_grad(true);
  auto out = std::make_shared<autograd::AddReLU>()->Apply({a, b})[0];
  auto ones =
      std::make_shared<Tensor>(out->Dims(), DataType::kFLOAT32, GetDevice());
  ones->Fill(1.0f);
  out->Backward(ones);
  auto out_c = out->To(Device());
  auto ga_c = a->grad()->To(Device());
  auto gb_c = b->grad()->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const float *op = static_cast<const float *>(out_c.DataPtr());
  const float *gap = static_cast<const float *>(ga_c.DataPtr());
  const float *gbp = static_cast<const float *>(gb_c.DataPtr());
  for (size_t i = 0; i < x_vals.size(); ++i) {
    const float s = x_vals[i] + dy_vals[i];
    EXPECT_NEAR(op[i], s > 0.0f ? s : 0.0f, 1e-6f);
    EXPECT_NEAR(gap[i], s > 0.0f ? 1.0f : 0.0f, 1e-6f);
    EXPECT_NEAR(gbp[i], s > 0.0f ? 1.0f : 0.0f, 1e-6f);
  }
}

TEST_P(AutogradVisionTest, FusedBatchNorm2dAddAndAddReLUExact) {
  struct Shape {
    int64_t N, C, H, W;
  };
  // Covers RegCached (2x8x8x8), Two-Pass (32x8x16x16), and Scalar (2x4x5x5).
  const std::vector<Shape> shapes = {
      {2, 8, 8, 8},
      {32, 8, 16, 16},
      {2, 4, 5, 5},
  };
  for (const auto &sh : shapes) {
    const size_t total = static_cast<size_t>(sh.N * sh.C * sh.H * sh.W);
    std::vector<float> x_vals(total), add_vals(total), dy_vals(total);
    std::vector<float> w_vals(sh.C), b_vals(sh.C);
    for (size_t i = 0; i < total; ++i) {
      x_vals[i] =
          static_cast<float>((static_cast<int>(i * 19 + 5) % 29) - 14) * 0.13f;
      add_vals[i] =
          static_cast<float>((static_cast<int>(i * 23 + 7) % 31) - 15) * 0.11f;
      dy_vals[i] =
          static_cast<float>((static_cast<int>(i * 13 + 3) % 23) - 11) * 0.07f;
    }
    for (int64_t c = 0; c < sh.C; ++c) {
      w_vals[c] = 0.7f + 0.08f * static_cast<float>(c);
      b_vals[c] = -0.25f + 0.05f * static_cast<float>(c);
    }

    for (const int32_t act_type : {0, 1}) {
      auto make_t = [&](const std::vector<float> &v,
                        const std::vector<int64_t> &dims, bool req_grad) {
        auto t = std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32,
                                          GetDevice());
        t->set_requires_grad(req_grad);
        return t;
      };
      const std::vector<int64_t> d4 = {sh.N, sh.C, sh.H, sh.W};
      const std::vector<int64_t> d1 = {sh.C};

      // Reference unfused: BN(x) + add_in (-> ReLU)
      auto x1 = make_t(x_vals, d4, true);
      auto a1 = make_t(add_vals, d4, true);
      auto w1 = make_t(w_vals, d1, true);
      auto b1 = make_t(b_vals, d1, true);
      auto rm1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm1->Fill(0.0f);
      rv1->Fill(1.0f);
      auto bn1 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm1,
                                                         rv1, nullptr, 0)
                     ->Apply({x1, w1, b1})[0];
      auto y1 = (act_type == 1)
                    ? std::make_shared<autograd::AddReLU>()->Apply({bn1, a1})[0]
                    : std::make_shared<autograd::Add>()->Apply({bn1, a1})[0];
      y1->Backward(make_t(dy_vals, d4, false));

      // Fused BatchNorm2dAdd / BatchNorm2dAddReLU
      auto x2 = make_t(x_vals, d4, true);
      auto a2 = make_t(add_vals, d4, true);
      auto w2 = make_t(w_vals, d1, true);
      auto b2 = make_t(b_vals, d1, true);
      auto rm2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm2->Fill(0.0f);
      rv2->Fill(1.0f);
      auto y2 = std::make_shared<autograd::BatchNorm2d>(
                    true, 0.1f, 1e-5f, rm2, rv2, nullptr, act_type, true)
                    ->Apply({x2, a2, w2, b2})[0];
      y2->Backward(make_t(dy_vals, d4, false));

      auto expect_same = [&](const std::shared_ptr<Tensor> &t1,
                             const std::shared_ptr<Tensor> &t2, float tol) {
        auto c1 = t1->To(Device());
        auto c2 = t2->To(Device());
        core::GetDeviceGuardImpl(GetDevice().type())
            ->SynchronizeDevice(GetDevice());
        const float *p1 = static_cast<const float *>(c1.DataPtr());
        const float *p2 = static_cast<const float *>(c2.DataPtr());
        for (size_t i = 0; i < c1.NumElements(); ++i) {
          ASSERT_NEAR(p1[i], p2[i], tol) << "N=" << sh.N << " H=" << sh.H
                                         << " act=" << act_type << " idx=" << i;
        }
      };
      expect_same(y1, y2, 1e-5f);
      expect_same(x1->grad(), x2->grad(), 1e-4f);
      expect_same(a1->grad(), a2->grad(), 1e-5f);
      expect_same(w1->grad(), w2->grad(), 1e-4f);
      expect_same(b1->grad(), b2->grad(), 1e-4f);
      expect_same(rm1, rm2, 1e-6f);
      expect_same(rv1, rv2, 1e-6f);
    }
  }
}

TEST_P(AutogradVisionTest, V14FusedGradAccumDualDyAndHybridSmemBnExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V14 CUDA kernel verification requires CUDA";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    auto ac = a->To(Device());
    auto bc = b->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *pa = static_cast<const float *>(ac.DataPtr());
    const float *pb = static_cast<const float *>(bc.DataPtr());
    ASSERT_EQ(ac.NumElements(), bc.NumElements()) << tag;
    for (size_t i = 0; i < ac.NumElements(); ++i) {
      ASSERT_NEAR(pa[i], pb[i], tol) << tag << " idx=" << i;
    }
  };

  // 1) V14-1 + V14-2: Residual blocks covering Winograd 3x3 s=1 (Dual dY +
  //    In-Place Accum), 1x1 s=1 (Gemm beta=1.0), and stride-2 3x3 + 1x1
  //    (Col2Im3x3S2/1x1S2 Accum), compared directly against CPU reference.
  struct ResCase {
    int64_t N, Cin, Cout, H, W, K1, S1, P1, K2, S2, P2;
    const char *name;
  };
  const std::vector<ResCase> res_cases = {
      {4, 32, 32, 8, 8, 3, 1, 1, 3, 1, 1, "res_wino_8x8"},
      {4, 32, 32, 4, 4, 3, 1, 1, 3, 1, 1, "res_wino_4x4"},
      {4, 32, 32, 8, 8, 1, 1, 0, 1, 1, 0, "res_pw1x1_8x8"},
      {4, 16, 32, 16, 16, 3, 2, 1, 1, 2, 0, "res_s2_3x3_1x1"},
  };
  for (const auto &rc : res_cases) {
    const int64_t Hout = (rc.H + 2 * rc.P1 - rc.K1) / rc.S1 + 1;
    const int64_t Wout = (rc.W + 2 * rc.P1 - rc.K1) / rc.S1 + 1;
    std::vector<float> xv(rc.N * rc.Cin * rc.H * rc.W);
    std::vector<float> w1v(rc.Cout * rc.Cin * rc.K1 * rc.K1);
    std::vector<float> w2v(rc.Cout * rc.Cin * rc.K2 * rc.K2);
    std::vector<float> dyv(rc.N * rc.Cout * Hout * Wout);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 29) - 14) * 0.04f;
    }
    for (size_t i = 0; i < w1v.size(); ++i) {
      w1v[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 23) - 11) * 0.05f;
    }
    for (size_t i = 0; i < w2v.size(); ++i) {
      w2v[i] =
          static_cast<float>((static_cast<int>(i * 13 + 1) % 19) - 9) * 0.05f;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 9) % 31) - 15) * 0.03f;
    }

    auto run_res = [&](Device dev) {
      auto x = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{rc.N, rc.Cin, rc.H, rc.W},
          DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w1 = std::make_shared<Tensor>(
          w1v.data(), std::vector<int64_t>{rc.Cout, rc.Cin, rc.K1, rc.K1},
          DataType::kFLOAT32, dev);
      w1->set_requires_grad(true);
      auto w2 = std::make_shared<Tensor>(
          w2v.data(), std::vector<int64_t>{rc.Cout, rc.Cin, rc.K2, rc.K2},
          DataType::kFLOAT32, dev);
      w2->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{rc.N, rc.Cout, Hout, Wout},
          DataType::kFLOAT32, dev);
      // Pre-ReLU ensures x is an interior autograd node so V14-1 fuses into
      // the non-leaf Conv2d backward input accum path!
      auto x_act = std::make_shared<autograd::ReLU>()->Apply({x})[0];
      auto b1 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{rc.S1, rc.S1},
                    std::pair<int64_t, int64_t>{rc.P1, rc.P1},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x_act, w1})[0];
      auto b2 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{rc.S2, rc.S2},
                    std::pair<int64_t, int64_t>{rc.P2, rc.P2},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x_act, w2})[0];
      auto y = std::make_shared<autograd::Add>()->Apply({b1, b2})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w1->grad(), w2->grad()};
    };

    auto [yc, dxc, dw1c, dw2c] = run_res(Device());
    auto [yg, dxg, dw1g, dw2g] = run_res(GetDevice());
    expect_close(yc, yg, 2e-4f, rc.name);
    expect_close(dxc, dxg, 3e-4f, rc.name);
    expect_close(dw1c, dw1g, 1e-3f, rc.name);
    expect_close(dw2c, dw2g, 1e-3f, rc.name);
  }

  // 2) V14-3: Hybrid Reg + 64 KB Dynamic SMEM Single-Pass BN Backward at
  //    M_v = 4096 (N=64, C=128, H=16, W=16 FP32 -> M=16384, blocks_per_c=1,
  //    M_v=4096), verifying fused vs unfused for ActType {1, 2} and AddReLU.
  {
    const int64_t N = 64, C = 128, H = 16, W = 16;  // M=16384, FP32 M_v=4096
    const size_t total = static_cast<size_t>(N * C * H * W);
    std::vector<float> xv(total), av(total), dyv(total);
    std::vector<float> wv(C), bv(C);
    for (size_t i = 0; i < total; ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 19 + 5) % 29) - 14) * 0.11f;
      av[i] =
          static_cast<float>((static_cast<int>(i * 23 + 7) % 31) - 15) * 0.09f;
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 3) % 23) - 11) * 0.05f;
    }
    for (int64_t c = 0; c < C; ++c) {
      wv[c] = 0.8f + 0.003f * static_cast<float>(c);
      bv[c] = -0.2f + 0.002f * static_cast<float>(c);
    }
    const std::vector<int64_t> d4 = {N, C, H, W};
    const std::vector<int64_t> d1 = {C};

    // Standard BN + ReLU/ReLU6 (ActType 1, 2) vs unfused on CUDA
    for (const int32_t act_type : {1, 2}) {
      auto x1 = std::make_shared<Tensor>(xv.data(), d4, DataType::kFLOAT32,
                                         GetDevice());
      x1->set_requires_grad(true);
      auto w1 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      w1->set_requires_grad(true);
      auto b1 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      b1->set_requires_grad(true);
      auto rm1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm1->Fill(0.0f);
      rv1->Fill(1.0f);
      auto dy = std::make_shared<Tensor>(dyv.data(), d4, DataType::kFLOAT32,
                                         GetDevice());
      auto h1 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm1,
                                                        rv1, nullptr, 0)
                    ->Apply({x1, w1, b1})[0];
      auto y1 = (act_type == 1)
                    ? std::make_shared<autograd::ReLU>()->Apply({h1})[0]
                    : std::make_shared<autograd::ReLU6>()->Apply({h1})[0];
      y1->Backward(dy);

      auto x2 = std::make_shared<Tensor>(xv.data(), d4, DataType::kFLOAT32,
                                         GetDevice());
      x2->set_requires_grad(true);
      auto w2 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      w2->set_requires_grad(true);
      auto b2 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      b2->set_requires_grad(true);
      auto rm2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm2->Fill(0.0f);
      rv2->Fill(1.0f);
      auto y2 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm2,
                                                        rv2, nullptr, act_type)
                    ->Apply({x2, w2, b2})[0];
      y2->Backward(dy);

      expect_close(y1, y2, 1e-5f, "v14_3_bn_y");
      expect_close(x1->grad(), x2->grad(), 1e-4f, "v14_3_bn_dx");
      expect_close(w1->grad(), w2->grad(), 5e-3f, "v14_3_bn_dw");
      expect_close(b1->grad(), b2->grad(), 5e-3f, "v14_3_bn_db");
    }

    // BatchNorm2dAddReLU (ActType 1, HasAdd=true) at M_v = 4096
    {
      auto x1 = std::make_shared<Tensor>(xv.data(), d4, DataType::kFLOAT32,
                                         GetDevice());
      x1->set_requires_grad(true);
      auto a1 = std::make_shared<Tensor>(av.data(), d4, DataType::kFLOAT32,
                                         GetDevice());
      a1->set_requires_grad(true);
      auto w1 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      w1->set_requires_grad(true);
      auto b1 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      b1->set_requires_grad(true);
      auto rm1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm1->Fill(0.0f);
      rv1->Fill(1.0f);
      auto dy = std::make_shared<Tensor>(dyv.data(), d4, DataType::kFLOAT32,
                                         GetDevice());
      auto bn1 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm1,
                                                         rv1, nullptr, 0)
                     ->Apply({x1, w1, b1})[0];
      auto y1 = std::make_shared<autograd::AddReLU>()->Apply({bn1, a1})[0];
      y1->Backward(dy);

      auto x2 = std::make_shared<Tensor>(xv.data(), d4, DataType::kFLOAT32,
                                         GetDevice());
      x2->set_requires_grad(true);
      auto a2 = std::make_shared<Tensor>(av.data(), d4, DataType::kFLOAT32,
                                         GetDevice());
      a2->set_requires_grad(true);
      auto w2 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      w2->set_requires_grad(true);
      auto b2 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      b2->set_requires_grad(true);
      auto rm2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm2->Fill(0.0f);
      rv2->Fill(1.0f);
      auto y2 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm2,
                                                        rv2, nullptr, 1, true)
                    ->Apply({x2, a2, w2, b2})[0];
      y2->Backward(dy);

      expect_close(y1, y2, 1e-5f, "v14_3_addact_y");
      expect_close(x1->grad(), x2->grad(), 1e-4f, "v14_3_addact_dx");
      expect_close(a1->grad(), a2->grad(), 1e-5f, "v14_3_addact_da");
      expect_close(w1->grad(), w2->grad(), 5e-3f, "v14_3_addact_dw");
      expect_close(b1->grad(), b2->grad(), 5e-3f, "v14_3_addact_db");
    }
  }
}

TEST_P(AutogradVisionTest, V15Wave512HalfRegBnAndFusedFlatDyConvExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V15 CUDA kernel verification requires CUDA";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    auto af = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto bf = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *pa = static_cast<const float *>(af.DataPtr());
    const float *pb = static_cast<const float *>(bf.DataPtr());
    ASSERT_EQ(af.NumElements(), bf.NumElements()) << tag;
    for (size_t i = 0; i < af.NumElements(); ++i) {
      ASSERT_NEAR(pa[i], pb[i], tol) << tag << " idx=" << i;
    }
  };

  // 1) V15-1/2A/3A: C=192 (>170 SMs on RTX 5090), N=128, H=16, W=16 BF16
  //    (M_v = 4096) exercises zero-spill uint4 RegCachedForward<512, 8, 2> and
  //    HalfRegBackward<512, 8, 2> for ActType {1, 2} against unfused CUDA BN.
  {
    const int64_t N = 128, C = 192, H = 16, W = 16;
    const size_t total = static_cast<size_t>(N * C * H * W);
    std::vector<float> xv(total), dyv(total);
    std::vector<float> wv(C), bv(C);
    for (size_t i = 0; i < total; ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 7) % 29) - 14) * 0.12f;
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 23) - 11) * 0.04f;
    }
    for (int64_t c = 0; c < C; ++c) {
      wv[c] = 0.75f + 0.002f * static_cast<float>(c);
      bv[c] = -0.15f + 0.0015f * static_cast<float>(c);
    }
    const std::vector<int64_t> d4 = {N, C, H, W};
    const std::vector<int64_t> d1 = {C};
    auto x_base =
        std::make_shared<Tensor>(xv.data(), d4, DataType::kFLOAT32, GetDevice())
            ->To(DataType::kBFLOAT16);
    auto dy_base = std::make_shared<Tensor>(dyv.data(), d4, DataType::kFLOAT32,
                                            GetDevice())
                       ->To(DataType::kBFLOAT16);

    for (const int32_t act_type : {1, 2}) {
      auto x1 = std::make_shared<Tensor>(x_base);
      x1->set_requires_grad(true);
      auto w1 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      w1->set_requires_grad(true);
      auto b1 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      b1->set_requires_grad(true);
      auto rm1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm1->Fill(0.0f);
      rv1->Fill(1.0f);
      auto dy1 = std::make_shared<Tensor>(dy_base);
      auto h1 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm1,
                                                        rv1, nullptr, 0)
                    ->Apply({x1, w1, b1})[0];
      auto y1 = (act_type == 1)
                    ? std::make_shared<autograd::ReLU>()->Apply({h1})[0]
                    : std::make_shared<autograd::ReLU6>()->Apply({h1})[0];
      y1->Backward(dy1);

      auto x2 = std::make_shared<Tensor>(x_base);
      x2->set_requires_grad(true);
      auto w2 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      w2->set_requires_grad(true);
      auto b2 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      b2->set_requires_grad(true);
      auto rm2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm2->Fill(0.0f);
      rv2->Fill(1.0f);
      auto dy2 = std::make_shared<Tensor>(dy_base);
      auto y2 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm2,
                                                        rv2, nullptr, act_type)
                    ->Apply({x2, w2, b2})[0];
      y2->Backward(dy2);

      expect_close(y1, y2, 1e-3f, "v15_wave512_bn_y");
      expect_close(x1->grad(), x2->grad(), 2e-3f, "v15_halfreg_bn_dx");
      expect_close(w1->grad(), w2->grad(), 5e-2f, "v15_halfreg_bn_dw");
      expect_close(b1->grad(), b2->grad(), 5e-2f, "v15_halfreg_bn_db");
    }
  }

  // 2) V15-4B: Conv2dBackwardInputAndWeightFlat single-pass dY permute reuse
  //    for 1x1 flat (4x4, HW=16 < 64) and stride-2 3x3/1x1 residuals vs CPU.
  struct FlatCase {
    int64_t N, Cin, Cout, H, W, K1, S1, P1, K2, S2, P2;
    const char *name;
  };
  const std::vector<FlatCase> flat_cases = {
      {4, 64, 64, 4, 4, 1, 1, 0, 1, 1, 0, "v15_flat_1x1_4x4_accum"},
      {4, 32, 64, 16, 16, 3, 2, 1, 1, 2, 0, "v15_flat_s2_3x3_1x1_accum"},
  };
  for (const auto &fc : flat_cases) {
    const int64_t Hout = (fc.H + 2 * fc.P1 - fc.K1) / fc.S1 + 1;
    const int64_t Wout = (fc.W + 2 * fc.P1 - fc.K1) / fc.S1 + 1;
    std::vector<float> xv(fc.N * fc.Cin * fc.H * fc.W);
    std::vector<float> w1v(fc.Cout * fc.Cin * fc.K1 * fc.K1);
    std::vector<float> w2v(fc.Cout * fc.Cin * fc.K2 * fc.K2);
    std::vector<float> dyv(fc.N * fc.Cout * Hout * Wout);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.04f;
    }
    for (size_t i = 0; i < w1v.size(); ++i) {
      w1v[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 23) - 11) * 0.05f;
    }
    for (size_t i = 0; i < w2v.size(); ++i) {
      w2v[i] =
          static_cast<float>((static_cast<int>(i * 19 + 1) % 19) - 9) * 0.05f;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 31) - 15) * 0.03f;
    }

    auto run_flat = [&](Device dev) {
      auto x = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{fc.N, fc.Cin, fc.H, fc.W},
          DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w1 = std::make_shared<Tensor>(
          w1v.data(), std::vector<int64_t>{fc.Cout, fc.Cin, fc.K1, fc.K1},
          DataType::kFLOAT32, dev);
      w1->set_requires_grad(true);
      auto w2 = std::make_shared<Tensor>(
          w2v.data(), std::vector<int64_t>{fc.Cout, fc.Cin, fc.K2, fc.K2},
          DataType::kFLOAT32, dev);
      w2->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{fc.N, fc.Cout, Hout, Wout},
          DataType::kFLOAT32, dev);
      auto x_act = std::make_shared<autograd::ReLU>()->Apply({x})[0];
      auto b1 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{fc.S1, fc.S1},
                    std::pair<int64_t, int64_t>{fc.P1, fc.P1},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x_act, w1})[0];
      auto b2 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{fc.S2, fc.S2},
                    std::pair<int64_t, int64_t>{fc.P2, fc.P2},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x_act, w2})[0];
      auto y = std::make_shared<autograd::Add>()->Apply({b1, b2})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w1->grad(), w2->grad()};
    };

    auto [yc, dxc, dw1c, dw2c] = run_flat(Device());
    auto [yg, dxg, dw1g, dw2g] = run_flat(GetDevice());
    expect_close(yc, yg, 2e-4f, fc.name);
    expect_close(dxc, dxg, 3e-4f, fc.name);
    expect_close(dw1c, dw1g, 1e-3f, fc.name);
    expect_close(dw2c, dw2g, 1e-3f, fc.name);
  }
}

TEST_P(AutogradVisionTest, V16WaveAlignedBnPlaneDwAndBetaTuneExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V16 CUDA kernel verification requires CUDA";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    auto af = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto bf = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *pa = static_cast<const float *>(af.DataPtr());
    const float *pb = static_cast<const float *>(bf.DataPtr());
    ASSERT_EQ(af.NumElements(), bf.NumElements()) << tag;
    for (size_t i = 0; i < af.NumElements(); ++i) {
      ASSERT_NEAR(pa[i], pb[i], tol) << tag << " idx=" << i;
    }
  };

  // 1) V16-1: Residual 1x1 Conv2d (HW >= 64) triggers Conv2dBackwardInputAccum
  //    with beta=1.0f cuBLASLt autotuning; verify exact parity vs CPU.
  {
    const int64_t N = 16, Cin = 24, Cout = 144, H = 16, W = 16;
    std::vector<float> xv(N * Cin * H * W);
    std::vector<float> w1v(Cout * Cin), w2v(Cout * Cin);
    std::vector<float> dyv(N * Cout * H * W);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 5) % 29) - 14) * 0.04f;
    }
    for (size_t i = 0; i < w1v.size(); ++i) {
      w1v[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 23) - 11) * 0.05f;
      w2v[i] =
          static_cast<float>((static_cast<int>(i * 19 + 7) % 19) - 9) * 0.05f;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 1) % 31) - 15) * 0.03f;
    }

    auto run_res1x1 = [&](Device dev) {
      auto x = std::make_shared<Tensor>(xv.data(),
                                        std::vector<int64_t>{N, Cin, H, W},
                                        DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w1 = std::make_shared<Tensor>(w1v.data(),
                                         std::vector<int64_t>{Cout, Cin, 1, 1},
                                         DataType::kFLOAT32, dev);
      w1->set_requires_grad(true);
      auto w2 = std::make_shared<Tensor>(w2v.data(),
                                         std::vector<int64_t>{Cout, Cin, 1, 1},
                                         DataType::kFLOAT32, dev);
      w2->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(dyv.data(),
                                         std::vector<int64_t>{N, Cout, H, W},
                                         DataType::kFLOAT32, dev);
      auto b1 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{1, 1},
                    std::pair<int64_t, int64_t>{0, 0},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w1})[0];
      auto b2 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{1, 1},
                    std::pair<int64_t, int64_t>{0, 0},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w2})[0];
      auto y = std::make_shared<autograd::Add>()->Apply({b1, b2})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w1->grad(), w2->grad()};
    };

    auto [yc, dxc, dw1c, dw2c] = run_res1x1(Device());
    auto [yg, dxg, dw1g, dw2g] = run_res1x1(GetDevice());
    expect_close(yc, yg, 2e-4f, "v16_1_beta_tune_y");
    expect_close(dxc, dxg, 3e-4f, "v16_1_beta_tune_dx");
    expect_close(dw1c, dw1g, 1e-3f, "v16_1_beta_tune_dw1");
    expect_close(dw2c, dw2g, 1e-3f, "v16_1_beta_tune_dw2");
  }

  // 2) V16-3/4: Two-pass Wave-128 Partial + self-resetting FusedFinalize +
  //    2D Plane-Contiguous Apply/BackwardInput across 2 consecutive calls
  //    (verifies counter reset for CUDA Graph replay) for BF16 (HW_v=128) &
  //    FP32 (HW_v=256), including BatchNorm2dAddAct.
  for (const DataType dt : {DataType::kBFLOAT16, DataType::kFLOAT32}) {
    const int64_t N = 64, C = 96, H = 32, W = 32;
    const size_t total = static_cast<size_t>(N * C * H * W);
    std::vector<float> xv(total), addv(total), dyv(total);
    std::vector<float> wv(C), bv(C);
    for (size_t i = 0; i < total; ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 7) % 29) - 14) * 0.11f;
      addv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 3) % 19) - 9) * 0.08f;
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 23) - 11) * 0.03f;
    }
    for (int64_t c = 0; c < C; ++c) {
      wv[c] = 0.7f + 0.003f * static_cast<float>(c);
      bv[c] = -0.1f + 0.002f * static_cast<float>(c);
    }
    const std::vector<int64_t> d4 = {N, C, H, W};
    const std::vector<int64_t> d1 = {C};
    auto make_dev_t = [&](const std::vector<float> &v) {
      auto t = std::make_shared<Tensor>(v.data(), d4, DataType::kFLOAT32,
                                        GetDevice());
      return (dt == DataType::kFLOAT32) ? t
                                        : std::make_shared<Tensor>(t->To(dt));
    };
    auto x_base = make_dev_t(xv);
    auto add_base = make_dev_t(addv);
    auto dy_base = make_dev_t(dyv);
    const float y_tol = (dt == DataType::kFLOAT32) ? 2e-5f : 2e-3f;
    const float dx_tol = (dt == DataType::kFLOAT32) ? 5e-5f : 3e-3f;
    const float dw_tol = (dt == DataType::kFLOAT32) ? 2e-3f : 8e-2f;

    // 2A) Fused ReLU6 BN vs unfused BN + ReLU6 across 2 back-to-back calls.
    for (int rep = 0; rep < 2; ++rep) {
      auto x1 = std::make_shared<Tensor>(*x_base);
      x1->set_requires_grad(true);
      auto w1 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      w1->set_requires_grad(true);
      auto b1 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      b1->set_requires_grad(true);
      auto rm1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv1 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm1->Fill(0.0f);
      rv1->Fill(1.0f);
      auto h1 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm1,
                                                        rv1, nullptr, 0)
                    ->Apply({x1, w1, b1})[0];
      auto y1 = std::make_shared<autograd::ReLU6>()->Apply({h1})[0];
      y1->Backward(std::make_shared<Tensor>(*dy_base));

      auto x2 = std::make_shared<Tensor>(*x_base);
      x2->set_requires_grad(true);
      auto w2 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      w2->set_requires_grad(true);
      auto b2 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                         GetDevice());
      b2->set_requires_grad(true);
      auto rm2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      auto rv2 = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
      rm2->Fill(0.0f);
      rv2->Fill(1.0f);
      auto y2 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm2,
                                                        rv2, nullptr, 2)
                    ->Apply({x2, w2, b2})[0];
      y2->Backward(std::make_shared<Tensor>(*dy_base));

      expect_close(y1, y2, y_tol, "v16_wave128_plane_bn_y");
      expect_close(rm1, rm2, 1e-5f, "v16_wave128_plane_bn_rm");
      expect_close(rv1, rv2, 1e-5f, "v16_wave128_plane_bn_rv");
      expect_close(x1->grad(), x2->grad(), dx_tol, "v16_wave128_plane_bn_dx");
      expect_close(w1->grad(), w2->grad(), dw_tol, "v16_wave128_plane_bn_dw");
      expect_close(b1->grad(), b2->grad(), dw_tol, "v16_wave128_plane_bn_db");
    }

    // 2B) Fused BatchNorm2dAddAct (ReLU): FP32 matches unfused BN+Add+ReLU
    //     across 2 consecutive calls; BF16 verifies bit-exact 2-call replay
    //     determinism (self-resetting arrival counters) and agreement with
    //     FP32 fused BatchNorm2dAddAct on the same BF16-rounded inputs.
    if (dt == DataType::kFLOAT32) {
      for (int rep = 0; rep < 2; ++rep) {
        auto x1 = std::make_shared<Tensor>(*x_base);
        x1->set_requires_grad(true);
        auto a1 = std::make_shared<Tensor>(*add_base);
        a1->set_requires_grad(true);
        auto w1 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                           GetDevice());
        w1->set_requires_grad(true);
        auto b1 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                           GetDevice());
        b1->set_requires_grad(true);
        auto rm1 =
            std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
        auto rv1 =
            std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
        rm1->Fill(0.0f);
        rv1->Fill(1.0f);
        auto bn1 = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f,
                                                           rm1, rv1, nullptr, 0)
                       ->Apply({x1, w1, b1})[0];
        auto s1 = std::make_shared<autograd::Add>()->Apply({bn1, a1})[0];
        auto y1 = std::make_shared<autograd::ReLU>()->Apply({s1})[0];
        y1->Backward(std::make_shared<Tensor>(*dy_base));

        auto x2 = std::make_shared<Tensor>(*x_base);
        x2->set_requires_grad(true);
        auto a2 = std::make_shared<Tensor>(*add_base);
        a2->set_requires_grad(true);
        auto w2 = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                           GetDevice());
        w2->set_requires_grad(true);
        auto b2 = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                           GetDevice());
        b2->set_requires_grad(true);
        auto rm2 =
            std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
        auto rv2 =
            std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
        rm2->Fill(0.0f);
        rv2->Fill(1.0f);
        auto y2 = std::make_shared<autograd::BatchNorm2d>(
                      true, 0.1f, 1e-5f, rm2, rv2, nullptr, 1, true)
                      ->Apply({x2, a2, w2, b2})[0];
        y2->Backward(std::make_shared<Tensor>(*dy_base));

        expect_close(y1, y2, y_tol, "v16_wave128_plane_addact_fp32_y");
        expect_close(x1->grad(), x2->grad(), dx_tol,
                     "v16_wave128_plane_addact_fp32_dx");
        expect_close(a1->grad(), a2->grad(), dx_tol,
                     "v16_wave128_plane_addact_fp32_da");
        expect_close(w1->grad(), w2->grad(), dw_tol,
                     "v16_wave128_plane_addact_fp32_dw");
        expect_close(b1->grad(), b2->grad(), dw_tol,
                     "v16_wave128_plane_addact_fp32_db");
      }
    } else {
      auto run_bf16_addact = [&]() {
        auto x = std::make_shared<Tensor>(*x_base);
        x->set_requires_grad(true);
        auto a = std::make_shared<Tensor>(*add_base);
        a->set_requires_grad(true);
        auto w = std::make_shared<Tensor>(wv.data(), d1, DataType::kFLOAT32,
                                          GetDevice());
        w->set_requires_grad(true);
        auto b = std::make_shared<Tensor>(bv.data(), d1, DataType::kFLOAT32,
                                          GetDevice());
        b->set_requires_grad(true);
        auto rm = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
        auto rv = std::make_shared<Tensor>(d1, DataType::kFLOAT32, GetDevice());
        rm->Fill(0.0f);
        rv->Fill(1.0f);
        auto y = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm,
                                                         rv, nullptr, 1, true)
                     ->Apply({x, a, w, b})[0];
        y->Backward(std::make_shared<Tensor>(*dy_base));
        return std::tuple{y,         rm,        rv,       x->grad(),
                          a->grad(), w->grad(), b->grad()};
      };
      auto [y0, rm0, rv0, dx0, da0, dw0, db0] = run_bf16_addact();
      auto [y1, rm1, rv1, dx1, da1, dw1, db1] = run_bf16_addact();
      expect_close(y0, y1, 0.0f, "v16_bf16_addact_replay_y");
      expect_close(rm0, rm1, 0.0f, "v16_bf16_addact_replay_rm");
      expect_close(rv0, rv1, 0.0f, "v16_bf16_addact_replay_rv");
      expect_close(dx0, dx1, 0.0f, "v16_bf16_addact_replay_dx");
      expect_close(da0, da1, 0.0f, "v16_bf16_addact_replay_da");
      expect_close(dw0, dw1, 0.0f, "v16_bf16_addact_replay_dw");
      expect_close(db0, db1, 0.0f, "v16_bf16_addact_replay_db");
    }
  }

  // 3) V16-5: Wave-1 power-of-2 DW 3x3 BackwardWeight (C=144 32x32 blocks=4 &
  //    C=384 8x8 blocks=1 direct write) exact parity vs CPU.
  struct DwCase {
    int64_t N, C, H, W;
    const char *name;
  };
  const std::vector<DwCase> dw_cases = {
      {32, 144, 32, 32, "v16_5_dw_c144_32x32"},
      {128, 384, 8, 8, "v16_5_dw_c384_8x8_direct"},
  };
  for (const auto &dc : dw_cases) {
    std::vector<float> xv(dc.N * dc.C * dc.H * dc.W);
    std::vector<float> wv(dc.C * 9);
    std::vector<float> dyv(dc.N * dc.C * dc.H * dc.W);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.04f;
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 5) % 19) - 9) * 0.06f;
    }

    auto run_dw = [&](Device dev) {
      auto x = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{dc.N, dc.C, dc.H, dc.W},
          DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(wv.data(),
                                        std::vector<int64_t>{dc.C, 1, 3, 3},
                                        DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{dc.N, dc.C, dc.H, dc.W},
          DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, dc.C)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [yc, dxc, dwc] = run_dw(Device());
    auto [yg, dxg, dwg] = run_dw(GetDevice());
    expect_close(yc, yg, 1e-4f, dc.name);
    expect_close(dxc, dxg, 1e-4f, dc.name);
    expect_close(dwc, dwg, 2e-3f, dc.name);
  }
}

TEST_P(AutogradVisionTest, V17BlackwellL2StreamingAndFp32GemmExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V17 CUDA kernel verification requires CUDA";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    auto af = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto bf = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *pa = static_cast<const float *>(af.DataPtr());
    const float *pb = static_cast<const float *>(bf.DataPtr());
    ASSERT_EQ(af.NumElements(), bf.NumElements()) << tag;
    for (size_t i = 0; i < af.NumElements(); ++i) {
      ASSERT_NEAR(pa[i], pb[i], tol) << tag << " idx=" << i;
    }
  };

  // 1) V17-2A: FP32 Winograd F(4x4, 3x3) L2-streaming (__ldcs) across
  //    32x32 / 16x16 / 8x8 (InputTransformShared,
  //    DualGradOutputTransformShared, OutputTransformFast) exact parity vs CPU.
  struct WinoCase {
    int64_t N, Cin, Cout, H, W;
    const char *name;
  };
  const std::vector<WinoCase> wino_cases = {
      {4, 16, 16, 32, 32, "v17_wino_ldcs_32x32"},
      {8, 32, 32, 16, 16, "v17_wino_ldcs_16x16"},
      {16, 32, 32, 8, 8, "v17_wino_ldcs_8x8"},
  };
  for (const auto &wc : wino_cases) {
    std::vector<float> xv(wc.N * wc.Cin * wc.H * wc.W);
    std::vector<float> wv(wc.Cout * wc.Cin * 9);
    std::vector<float> dyv(wc.N * wc.Cout * wc.H * wc.W);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.04f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 23) - 11) * 0.05f;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 31) - 15) * 0.03f;
    }

    auto run_wino = [&](Device dev) {
      auto x = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{wc.N, wc.Cin, wc.H, wc.W},
          DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{wc.Cout, wc.Cin, 3, 3},
          DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{wc.N, wc.Cout, wc.H, wc.W},
          DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [yc, dxc, dwc] = run_wino(Device());
    auto [yg, dxg, dwg] = run_wino(GetDevice());
    expect_close(yc, yg, 4e-4f, wc.name);
    expect_close(dxc, dxg, 5e-4f, wc.name);
    expect_close(dwc, dwg, 3e-3f, wc.name);
  }

  // 2) V17-2B: FP32 Depthwise 3x3 stride-2 L2-streaming (__ldcs) forward &
  //    backward-weight (S2P1SharedForwardVec + S2P1SharedBackwardWeightVec)
  //    exact parity vs CPU.
  struct DwS2Case {
    int64_t N, C, H, W;
    const char *name;
  };
  const std::vector<DwS2Case> dws2_cases = {
      {16, 48, 32, 32, "v17_dw_s2_ldcs_32x32"},
      {32, 64, 16, 16, "v17_dw_s2_ldcs_16x16"},
  };
  for (const auto &dc : dws2_cases) {
    const int64_t Ho = dc.H / 2;
    const int64_t Wo = dc.W / 2;
    std::vector<float> xv(dc.N * dc.C * dc.H * dc.W);
    std::vector<float> wv(dc.C * 9);
    std::vector<float> dyv(dc.N * dc.C * Ho * Wo);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 19 + 5) % 29) - 14) * 0.04f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 1) % 19) - 9) * 0.06f;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 23) - 11) * 0.03f;
    }

    auto run_dws2 = [&](Device dev) {
      auto x = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{dc.N, dc.C, dc.H, dc.W},
          DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(wv.data(),
                                        std::vector<int64_t>{dc.C, 1, 3, 3},
                                        DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{dc.N, dc.C, Ho, Wo},
          DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{2, 2},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, dc.C)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [yc, dxc, dwc] = run_dws2(Device());
    auto [yg, dxg, dwg] = run_dws2(GetDevice());
    expect_close(yc, yg, 1e-4f, dc.name);
    expect_close(dxc, dxg, 1e-4f, dc.name);
    expect_close(dwc, dwg, 2e-3f, dc.name);
  }

  // 3) V17-3: Pure-FP32 cuBLASLt CTA swizzling + extended/inplace Split-K on
  //    tall-K 1x1 pointwise Conv2d (K = N*H*W = 4096) exact parity vs CPU.
  {
    const int64_t N = 16, Cin = 64, Cout = 192, H = 16, W = 16;
    std::vector<float> xv(N * Cin * H * W);
    std::vector<float> wv(Cout * Cin);
    std::vector<float> dyv(N * Cout * H * W);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 3) % 29) - 14) * 0.03f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 7) % 23) - 11) * 0.04f;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 31) - 15) * 0.02f;
    }

    auto run_pw = [&](Device dev) {
      auto x = std::make_shared<Tensor>(xv.data(),
                                        std::vector<int64_t>{N, Cin, H, W},
                                        DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(wv.data(),
                                        std::vector<int64_t>{Cout, Cin, 1, 1},
                                        DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(dyv.data(),
                                         std::vector<int64_t>{N, Cout, H, W},
                                         DataType::kFLOAT32, dev);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{0, 0},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [yc, dxc, dwc] = run_pw(Device());
    auto [yg, dxg, dwg] = run_pw(GetDevice());
    expect_close(yc, yg, 2e-4f, "v17_fp32_splitk_inplace_y");
    expect_close(dxc, dxg, 3e-4f, "v17_fp32_splitk_inplace_dx");
    expect_close(dwc, dwg, 1e-3f, "v17_fp32_splitk_inplace_dw");
  }
}

TEST_P(AutogradVisionTest, V18FusedDwConv3x3BNAndWinoExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V18 CUDA kernel verification requires CUDA";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    auto af = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto bf = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *pa = static_cast<const float *>(af.DataPtr());
    const float *pb = static_cast<const float *>(bf.DataPtr());
    ASSERT_EQ(af.NumElements(), bf.NumElements()) << tag;
    for (size_t i = 0; i < af.NumElements(); ++i) {
      ASSERT_NEAR(pa[i], pb[i], tol) << tag << " idx=" << i;
    }
  };

  // 1) V18-8: Fused DepthwiseConv3x3 + BatchNorm2d + ReLU6/None across all 7
  //    MobileNetV2 geometries (s=1: 4, 8, 16 single/split, 32 split; s=2: 8->4,
  //    16->8 single, 32->16 split), Train & Eval, FP32 & BF16, 2-call replay.
  struct FusedDwBnCase {
    int64_t N, C, H, stride;
    int32_t act_type;
    bool training;
    const char *name;
  };
  const std::vector<FusedDwBnCase> cases = {
      {16, 32, 4, 1, 2, true, "v18_dwbn_s1_4x4_train"},
      {16, 32, 4, 1, 2, false, "v18_dwbn_s1_4x4_eval"},
      {64, 32, 8, 1, 2, true, "v18_dwbn_s1_8x8_train"},
      {16, 192, 16, 1, 2, true, "v18_dwbn_s1_16x16_single"},
      {32, 32, 16, 1, 0, true, "v18_dwbn_s1_16x16_split_noact"},
      {16, 32, 32, 1, 2, true, "v18_dwbn_s1_32x32_split_train"},
      {16, 32, 32, 1, 2, false, "v18_dwbn_s1_32x32_eval"},
      {64, 64, 8, 2, 2, true, "v18_dwbn_s2_8to4_train"},
      {32, 192, 16, 2, 2, true, "v18_dwbn_s2_16to8_single"},
      {16, 32, 32, 2, 2, true, "v18_dwbn_s2_32to16_split_train"},
      {16, 32, 32, 2, 2, false, "v18_dwbn_s2_32to16_eval"},
  };

  for (const auto &tc : cases) {
    const int64_t Ho = (tc.stride == 1) ? tc.H : (tc.H / 2);
    std::vector<float> xv(tc.N * tc.C * tc.H * tc.H);
    std::vector<float> dwv(tc.C * 9);
    std::vector<float> bnwv(tc.C), bnbv(tc.C), rmv(tc.C), rvv(tc.C);
    std::vector<float> dyv(tc.N * tc.C * Ho * Ho);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.09f;
    }
    for (size_t i = 0; i < dwv.size(); ++i) {
      dwv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 23) - 11) * 0.05f;
    }
    for (int64_t c = 0; c < tc.C; ++c) {
      bnwv[c] = 0.8f + 0.002f * static_cast<float>(c);
      bnbv[c] = 1.5f + 0.003f * static_cast<float>(c % 17);
      rmv[c] = 0.1f * static_cast<float>((c % 7) - 3);
      rvv[c] = 0.7f + 0.05f * static_cast<float>(c % 9);
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 23) - 11) * 0.03f;
    }

    auto run_fused = [&](Device dev, DataType in_dt) {
      auto x_f32 = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{tc.N, tc.C, tc.H, tc.H},
          DataType::kFLOAT32, dev);
      auto x = (in_dt == DataType::kFLOAT32)
                   ? x_f32
                   : std::make_shared<Tensor>(x_f32->To(in_dt));
      x->set_requires_grad(true);
      auto dw = std::make_shared<Tensor>(dwv.data(),
                                         std::vector<int64_t>{tc.C, 1, 3, 3},
                                         DataType::kFLOAT32, dev);
      dw->set_requires_grad(true);
      auto bnw = std::make_shared<Tensor>(
          bnwv.data(), std::vector<int64_t>{tc.C}, DataType::kFLOAT32, dev);
      bnw->set_requires_grad(true);
      auto bnb = std::make_shared<Tensor>(
          bnbv.data(), std::vector<int64_t>{tc.C}, DataType::kFLOAT32, dev);
      bnb->set_requires_grad(true);
      auto rm = std::make_shared<Tensor>(rmv.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, dev);
      auto rv = std::make_shared<Tensor>(rvv.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, dev);
      auto nbt = std::make_shared<Tensor>(std::vector<int64_t>{},
                                          DataType::kINT64, dev);
      nbt->Fill(static_cast<int64_t>(5));
      auto dy_f32 = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{tc.N, tc.C, Ho, Ho},
          DataType::kFLOAT32, dev);
      auto dy = (in_dt == DataType::kFLOAT32)
                    ? dy_f32
                    : std::make_shared<Tensor>(dy_f32->To(in_dt));
      auto y = std::make_shared<autograd::FusedDepthwiseConv3x3BatchNorm2d>(
                   tc.stride, tc.training, 0.1f, 1e-5f, rm, rv,
                   tc.training ? nbt : nullptr, tc.act_type)
                   ->Apply({x, dw, bnw, bnb})[0];
      y->Backward(dy);
      return std::tuple{y,         rm,         rv,          nbt,
                        x->grad(), dw->grad(), bnw->grad(), bnb->grad()};
    };

    auto [yc, rmc, rvc, nbtc, dxc, ddwc, dbnwc, dbnbc] =
        run_fused(Device(), DataType::kFLOAT32);
    // Run twice on CUDA to prove arrival counters self-reset cleanly.
    for (int rep = 0; rep < 2; ++rep) {
      auto [yg, rmg, rvg, nbtg, dxg, ddwg, dbnwg, dbnbg] =
          run_fused(GetDevice(), DataType::kFLOAT32);
      expect_close(yc, yg, 3e-5f, tc.name);
      expect_close(rmc, rmg, 2e-5f, tc.name);
      expect_close(rvc, rvg, 2e-5f, tc.name);
      const Tensor nbt_host = nbtg->To(Device());
      ASSERT_EQ(*static_cast<const int64_t *>(nbt_host.DataPtr()),
                tc.training ? 6 : 5)
          << tc.name;
      expect_close(dxc, dxg, 1e-4f, tc.name);
      expect_close(ddwc, ddwg, 2e-3f, tc.name);
      expect_close(dbnwc, dbnwg, 2e-3f, tc.name);
      expect_close(dbnbc, dbnbg, 2e-3f, tc.name);
    }

    // BF16 activation + FP32 master weights: verify bit-exact 2-call replay.
    auto [yb0, rmb0, rvb0, nbtb0, dxb0, ddwb0, dbnwb0, dbnbb0] =
        run_fused(GetDevice(), DataType::kBFLOAT16);
    auto [yb1, rmb1, rvb1, nbtb1, dxb1, ddwb1, dbnwb1, dbnbb1] =
        run_fused(GetDevice(), DataType::kBFLOAT16);
    expect_close(yb0, yb1, 0.0f, tc.name);
    expect_close(rmb0, rmb1, 0.0f, tc.name);
    expect_close(rvb0, rvb1, 0.0f, tc.name);
    expect_close(dxb0, dxb1, 0.0f, tc.name);
    expect_close(ddwb0, ddwb1, 0.0f, tc.name);
    expect_close(dbnwb0, dbnwb1, 0.0f, tc.name);
    expect_close(dbnbb0, dbnbb1, 0.0f, tc.name);
    expect_close(yc, yb0, 8e-2f, tc.name);
    expect_close(rmc, rmb0, 2e-2f, tc.name);
    expect_close(rvc, rvb0, 3e-2f, tc.name);
  }
}

TEST_P(AutogradVisionTest, V18FusedBnReluConv3x3AndCachedColExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V18-9B/10 CUDA fused kernels require CUDA device";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &ref,
                          const std::shared_ptr<Tensor> &got, float tol,
                          const char *tag) {
    ASSERT_NE(ref, nullptr) << tag;
    ASSERT_NE(got, nullptr) << tag;
    ASSERT_EQ(ref->Dims(), got->Dims()) << tag;
    auto rc = ref->Dtype() == DataType::kFLOAT32
                  ? ref->To(Device())
                  : ref->To(DataType::kFLOAT32).To(Device());
    auto gc = got->Dtype() == DataType::kFLOAT32
                  ? got->To(Device())
                  : got->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *pr = static_cast<const float *>(rc.DataPtr());
    const float *pg = static_cast<const float *>(gc.DataPtr());
    float max_err = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; i < rc.NumElements(); ++i) {
      const float e = std::fabs(pr[i] - pg[i]);
      if (e > max_err) {
        max_err = e;
        worst_i = i;
      }
    }
    EXPECT_LE(max_err, tol) << tag << " worst_i=" << worst_i
                            << " ref=" << pr[worst_i] << " got=" << pg[worst_i];
  };

  // Part 1: V18-10 FusedBatchNorm2dReLUConv3x3 across all 4 ResNet-18 shapes
  // (including multi-chunk 32x32, single-pass 4x4, eval mode, and 2-call
  // counter-reset determinism).
  struct BnConvCase {
    int64_t N;
    int64_t C;
    int64_t H;
    bool training;
    bool req_grad_x;
    const char *name;
  };
  const std::vector<BnConvCase> cases = {
      {8, 64, 32, true, true, "s32_train_c64"},
      {40, 64, 32, true, true, "s32_multichunk_c64"},
      {8, 128, 16, true, true, "s16_train_c128"},
      {8, 128, 16, false, true, "s16_eval_c128"},
      {8, 256, 8, true, true, "s8_train_c256"},
      {16, 512, 4, true, true, "s4_train_c512"},
      {8, 64, 16, true, false, "s16_nogradx"},
  };
  for (const auto &tc : cases) {
    std::vector<float> xv(tc.N * tc.C * tc.H * tc.H);
    std::vector<float> wv(tc.C * tc.C * 9);
    std::vector<float> bnwv(tc.C), bnbv(tc.C), rmv(tc.C), rvv(tc.C);
    std::vector<float> dyv(tc.N * tc.C * tc.H * tc.H);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 19 + 5) % 29) - 14) * 0.11f;
    }
    const float w_scale = 0.08f / std::sqrt(static_cast<float>(tc.C));
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 3) % 23) - 11) *
              w_scale;
    }
    for (int64_t c = 0; c < tc.C; ++c) {
      bnwv[c] = 0.75f + 0.001f * static_cast<float>(c % 19);
      bnbv[c] = 0.25f + 0.004f * static_cast<float>(c % 13);
      rmv[c] = 0.05f * static_cast<float>((c % 7) - 3);
      rvv[c] = 0.8f + 0.04f * static_cast<float>(c % 9);
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 7) % 23) - 11) * 0.02f;
    }

    auto run_fused = [&](Device dev, DataType dt) {
      auto x_f32 = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{tc.N, tc.C, tc.H, tc.H},
          DataType::kFLOAT32, dev);
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f32
                   : std::make_shared<Tensor>(x_f32->To(dt));
      x->set_requires_grad(tc.req_grad_x);
      auto w_f32 = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{tc.C, tc.C, 3, 3}, DataType::kFLOAT32,
          dev);
      auto w = (dt == DataType::kFLOAT32)
                   ? w_f32
                   : std::make_shared<Tensor>(w_f32->To(dt));
      w->set_requires_grad(true);
      auto bnw = std::make_shared<Tensor>(
          bnwv.data(), std::vector<int64_t>{tc.C}, DataType::kFLOAT32, dev);
      bnw->set_requires_grad(true);
      auto bnb = std::make_shared<Tensor>(
          bnbv.data(), std::vector<int64_t>{tc.C}, DataType::kFLOAT32, dev);
      bnb->set_requires_grad(true);
      auto rm = std::make_shared<Tensor>(rmv.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, dev);
      auto rv = std::make_shared<Tensor>(rvv.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, dev);
      auto nbt = std::make_shared<Tensor>(std::vector<int64_t>{},
                                          DataType::kINT64, dev);
      nbt->Fill(static_cast<int64_t>(7));
      auto dy_f32 = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{tc.N, tc.C, tc.H, tc.H},
          DataType::kFLOAT32, dev);
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f32
                    : std::make_shared<Tensor>(dy_f32->To(dt));
      auto y =
          std::make_shared<autograd::FusedBatchNorm2dReLUConv3x3>(
              tc.training, 0.1f, 1e-5f, rm, rv, tc.training ? nbt : nullptr)
              ->Apply({x, w, bnw, bnb})[0];
      y->Backward(dy);
      return std::tuple{y,         rm,        rv,          nbt,
                        x->grad(), w->grad(), bnw->grad(), bnb->grad()};
    };

    // Compare against CPU reference on non-huge shapes (skip CPU on N=40 32x32
    // to keep test fast; compare N=40 CUDA against unfused CUDA instead).
    if (tc.N <= 16 && tc.C <= 256) {
      auto [yc, rmc, rvc, nbtc, dxc, dwc, dbnwc, dbnbc] =
          run_fused(Device(), DataType::kFLOAT32);
      for (int rep = 0; rep < 2; ++rep) {
        auto [yg, rmg, rvg, nbtg, dxg, dwg, dbnwg, dbnbg] =
            run_fused(GetDevice(), DataType::kFLOAT32);
        expect_close(yc, yg, 2e-4f, tc.name);
        expect_close(rmc, rmg, 2e-5f, tc.name);
        expect_close(rvc, rvg, 2e-5f, tc.name);
        const Tensor nbt_host = nbtg->To(Device());
        ASSERT_EQ(*static_cast<const int64_t *>(nbt_host.DataPtr()),
                  tc.training ? 8 : 7)
            << tc.name;
        if (tc.req_grad_x) {
          expect_close(dxc, dxg, 2e-3f, tc.name);
        }
        expect_close(dwc, dwg, 5e-3f, tc.name);
        expect_close(dbnwc, dbnwg, 5e-3f, tc.name);
        expect_close(dbnbc, dbnbg, 5e-3f, tc.name);
      }
    } else {
      // Compare against unfused CUDA BN+ReLU -> Conv2d
      auto run_unfused_cuda = [&]() {
        auto x = std::make_shared<Tensor>(
            xv.data(), std::vector<int64_t>{tc.N, tc.C, tc.H, tc.H},
            DataType::kFLOAT32, GetDevice());
        x->set_requires_grad(tc.req_grad_x);
        auto w = std::make_shared<Tensor>(
            wv.data(), std::vector<int64_t>{tc.C, tc.C, 3, 3},
            DataType::kFLOAT32, GetDevice());
        w->set_requires_grad(true);
        auto bnw =
            std::make_shared<Tensor>(bnwv.data(), std::vector<int64_t>{tc.C},
                                     DataType::kFLOAT32, GetDevice());
        bnw->set_requires_grad(true);
        auto bnb =
            std::make_shared<Tensor>(bnbv.data(), std::vector<int64_t>{tc.C},
                                     DataType::kFLOAT32, GetDevice());
        bnb->set_requires_grad(true);
        auto rm =
            std::make_shared<Tensor>(rmv.data(), std::vector<int64_t>{tc.C},
                                     DataType::kFLOAT32, GetDevice());
        auto rv =
            std::make_shared<Tensor>(rvv.data(), std::vector<int64_t>{tc.C},
                                     DataType::kFLOAT32, GetDevice());
        auto dy = std::make_shared<Tensor>(
            dyv.data(), std::vector<int64_t>{tc.N, tc.C, tc.H, tc.H},
            DataType::kFLOAT32, GetDevice());
        auto h = std::make_shared<autograd::BatchNorm2d>(
                     tc.training, 0.1f, 1e-5f, rm, rv, nullptr, 1)
                     ->Apply({x, bnw, bnb})[0];
        auto y = std::make_shared<autograd::Conv2d>(
                     std::pair<int64_t, int64_t>{1, 1},
                     std::pair<int64_t, int64_t>{1, 1},
                     std::pair<int64_t, int64_t>{1, 1}, 1)
                     ->Apply({h, w})[0];
        y->Backward(dy);
        return std::tuple{y,         rm,          rv,         x->grad(),
                          w->grad(), bnw->grad(), bnb->grad()};
      };
      auto [yu, rmu, rvu, dxu, dwu, dbnwu, dbnbu] = run_unfused_cuda();
      for (int rep = 0; rep < 2; ++rep) {
        auto [yg, rmg, rvg, nbtg, dxg, dwg, dbnwg, dbnbg] =
            run_fused(GetDevice(), DataType::kFLOAT32);
        expect_close(yu, yg, 2e-4f, tc.name);
        expect_close(rmu, rmg, 2e-5f, tc.name);
        expect_close(rvu, rvg, 2e-5f, tc.name);
        if (tc.req_grad_x) {
          expect_close(dxu, dxg, 2e-3f, tc.name);
        }
        expect_close(dwu, dwg, 5e-3f, tc.name);
        expect_close(dbnwu, dbnwg, 5e-3f, tc.name);
        expect_close(dbnbu, dbnbg, 5e-3f, tc.name);
      }
    }

    // BF16 2-call bit-exact replay (proves self-resetting counters + lock-free
    // deterministic partials).
    auto [yb0, rmb0, rvb0, nbtb0, dxb0, dwb0, dbnwb0, dbnbb0] =
        run_fused(GetDevice(), DataType::kBFLOAT16);
    auto [yb1, rmb1, rvb1, nbtb1, dxb1, dwb1, dbnwb1, dbnbb1] =
        run_fused(GetDevice(), DataType::kBFLOAT16);
    expect_close(yb0, yb1, 0.0f, tc.name);
    expect_close(rmb0, rmb1, 0.0f, tc.name);
    expect_close(rvb0, rvb1, 0.0f, tc.name);
    if (tc.req_grad_x) {
      expect_close(dxb0, dxb1, 0.0f, tc.name);
    }
    expect_close(dwb0, dwb1, 0.0f, tc.name);
    expect_close(dbnwb0, dbnwb1, 0.0f, tc.name);
    expect_close(dbnbb0, dbnbb1, 0.0f, tc.name);
  }

  // Part 2: V18-9B Cached 2D Col Conv2d (3x3 s=2 p=1, 1x1 s=2 p=0, 1x1 s=1 p=0
  // at 4x4) with residual grad-input accumulation vs CPU ground truth.
  struct CachedColCase {
    int64_t N, Ci, Co, H, K, S, P;
    const char *name;
  };
  const std::vector<CachedColCase> col_cases = {
      {8, 32, 64, 16, 3, 2, 1, "s2_3x3_p1"},
      {8, 32, 64, 16, 1, 2, 0, "s2_1x1_p0"},
      {8, 64, 96, 4, 1, 1, 0, "pw1x1_4x4"},
  };
  for (const auto &cc : col_cases) {
    const int64_t Ho = (cc.H + 2 * cc.P - cc.K) / cc.S + 1;
    std::vector<float> xv(cc.N * cc.Ci * cc.H * cc.H);
    std::vector<float> wv(cc.Co * cc.Ci * cc.K * cc.K);
    std::vector<float> dyv(cc.N * cc.Co * Ho * Ho);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 3) % 29) - 14) * 0.07f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 1) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 19) - 9) * 0.04f;
    }
    auto run_col = [&](Device dev) {
      auto x = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{cc.N, cc.Ci, cc.H, cc.H},
          DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      auto w = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{cc.Co, cc.Ci, cc.K, cc.K},
          DataType::kFLOAT32, dev);
      w->set_requires_grad(true);
      auto dy = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{cc.N, cc.Co, Ho, Ho},
          DataType::kFLOAT32, dev);
      // Two branches sharing x to also exercise BackwardWithAccum!
      auto y1 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{cc.S, cc.S},
                    std::pair<int64_t, int64_t>{cc.P, cc.P},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w})[0];
      auto y2 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{cc.S, cc.S},
                    std::pair<int64_t, int64_t>{cc.P, cc.P},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w})[0];
      auto y = std::make_shared<autograd::Add>()->Apply({y1, y2})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };
    auto [yc, dxc, dwc] = run_col(Device());
    auto [yg, dxg, dwg] = run_col(GetDevice());
    expect_close(yc, yg, 1e-4f, cc.name);
    expect_close(dxc, dxg, 2e-4f, cc.name);
    expect_close(dwc, dwg, 5e-4f, cc.name);
  }
}

TEST_P(AutogradVisionTest, V19Direct1x1TcWino8x8BwdAndDwBnReg8x8Exact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V19 CUDA TensorCore/Winograd/DwBn kernels require CUDA";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &ref,
                          const std::shared_ptr<Tensor> &got, float tol,
                          const char *tag) {
    ASSERT_NE(ref, nullptr) << tag;
    ASSERT_NE(got, nullptr) << tag;
    ASSERT_EQ(ref->Dims(), got->Dims()) << tag;
    auto rc = ref->Dtype() == DataType::kFLOAT32
                  ? ref->To(Device())
                  : ref->To(DataType::kFLOAT32).To(Device());
    auto gc = got->Dtype() == DataType::kFLOAT32
                  ? got->To(Device())
                  : got->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *pr = static_cast<const float *>(rc.DataPtr());
    const float *pg = static_cast<const float *>(gc.DataPtr());
    float max_err = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; i < rc.NumElements(); ++i) {
      const float e = std::fabs(pr[i] - pg[i]);
      if (e > max_err) {
        max_err = e;
        worst_i = i;
      }
    }
    EXPECT_LE(max_err, tol) << tag << " worst_i=" << worst_i
                            << " ref=" << pr[worst_i] << " got=" << pg[worst_i];
  };

  // Part 1: V19-7A/8A/9A Direct 1x1 BF16 TensorCore (Strided-N dW + Multi-Img
  // Fwd/dX with BN=64 & BN=128, 4x4 zero-permute, 8x8, 16x16, and Accum=true).
  struct Pw1x1Case {
    int64_t N;
    int64_t Ci;
    int64_t Co;
    int64_t H;
    const char *name;
  };
  const std::vector<Pw1x1Case> pw_cases = {
      {16, 64, 96, 4, "pw1x1_4x4_zero_perm_bn64"},
      {16, 64, 64, 8, "pw1x1_8x8_bn64"},
      {16, 96, 576, 8, "pw1x1_8x8_bn128_dw64"},
      {4, 24, 144, 16, "pw1x1_16x16_dw32"},
  };
  for (const auto &pc : pw_cases) {
    std::vector<float> xv(pc.N * pc.Ci * pc.H * pc.H);
    std::vector<float> wv(pc.Co * pc.Ci);
    std::vector<float> dyv(pc.N * pc.Co * pc.H * pc.H);
    const float w_scale = 0.25f / std::sqrt(static_cast<float>(pc.Ci));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.05f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 3) % 23) - 11) *
              w_scale;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 19) - 9) * 0.04f;
    }

    auto run_pw = [&](Device dev, DataType dt) {
      auto x_f = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{pc.N, pc.Ci, pc.H, pc.H},
          DataType::kFLOAT32, dev);
      auto w_f = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{pc.Co, pc.Ci, 1, 1},
          DataType::kFLOAT32, dev);
      auto dy_f = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{pc.N, pc.Co, pc.H, pc.H},
          DataType::kFLOAT32, dev);
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f
                   : std::make_shared<Tensor>(x_f->To(dt));
      auto w = (dt == DataType::kFLOAT32)
                   ? w_f
                   : std::make_shared<Tensor>(w_f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f
                    : std::make_shared<Tensor>(dy_f->To(dt));
      x->set_requires_grad(true);
      w->set_requires_grad(true);
      // Two branches sharing x/w exercise both Accum=false and Accum=true dX!
      auto y1 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{1, 1},
                    std::pair<int64_t, int64_t>{0, 0},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w})[0];
      auto y2 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{1, 1},
                    std::pair<int64_t, int64_t>{0, 0},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w})[0];
      auto y = std::make_shared<autograd::Add>()->Apply({y1, y2})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [yc, dxc, dwc] = run_pw(Device(), DataType::kFLOAT32);
    auto [yg, dxg, dwg] = run_pw(GetDevice(), DataType::kFLOAT32);
    expect_close(yc, yg, 1e-4f, pc.name);
    expect_close(dxc, dxg, 2e-4f, pc.name);
    expect_close(dwc, dwg, 1e-3f, pc.name);

    auto [yb0, dxb0, dwb0] = run_pw(GetDevice(), DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1] = run_pw(GetDevice(), DataType::kBFLOAT16);
    // Bit-exact 2-call BF16 replay
    expect_close(yb0, yb1, 0.0f, pc.name);
    expect_close(dxb0, dxb1, 0.0f, pc.name);
    expect_close(dwb0, dwb1, 0.0f, pc.name);
    // Numerical alignment vs FP32 CPU reference
    expect_close(yc, yb0, 5e-2f, pc.name);
    expect_close(dxc, dxb0, 8e-2f, pc.name);
    expect_close(dwc, dwb0, 3e-1f, pc.name);
  }

  // Part 2: V19-7B Fused Winograd 8x8 BN+ReLU Backward (single-chunk N<=128)
  {
    const int64_t N = 16;
    const int64_t C = 256;
    const int64_t H = 8;
    std::vector<float> xv(N * C * H * H);
    std::vector<float> wv(C * C * 9);
    std::vector<float> bnwv(C), bnbv(C), rmv(C), rvv(C);
    std::vector<float> dyv(N * C * H * H);
    const float w_scale = 0.08f / std::sqrt(static_cast<float>(C));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 19 + 5) % 29) - 14) * 0.11f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 23 + 7) % 31) - 15) *
              w_scale;
    }
    for (int64_t c = 0; c < C; ++c) {
      bnwv[c] = 0.8f + 0.02f * static_cast<float>(c % 17);
      bnbv[c] = -0.15f + 0.03f * static_cast<float>(c % 11);
      rmv[c] = 0.05f * static_cast<float>((c % 7) - 3);
      rvv[c] = 0.9f + 0.05f * static_cast<float>(c % 5);
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 3) % 23) - 11) * 0.05f;
    }
    auto run_wino8 = [&](DataType dt) {
      auto x_f =
          std::make_shared<Tensor>(xv.data(), std::vector<int64_t>{N, C, H, H},
                                   DataType::kFLOAT32, GetDevice());
      auto w_f =
          std::make_shared<Tensor>(wv.data(), std::vector<int64_t>{C, C, 3, 3},
                                   DataType::kFLOAT32, GetDevice());
      auto dy_f =
          std::make_shared<Tensor>(dyv.data(), std::vector<int64_t>{N, C, H, H},
                                   DataType::kFLOAT32, GetDevice());
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f
                   : std::make_shared<Tensor>(x_f->To(dt));
      auto w = (dt == DataType::kFLOAT32)
                   ? w_f
                   : std::make_shared<Tensor>(w_f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f
                    : std::make_shared<Tensor>(dy_f->To(dt));
      x->set_requires_grad(true);
      w->set_requires_grad(true);
      auto bnw = std::make_shared<Tensor>(bnwv.data(), std::vector<int64_t>{C},
                                          DataType::kFLOAT32, GetDevice());
      bnw->set_requires_grad(true);
      auto bnb = std::make_shared<Tensor>(bnbv.data(), std::vector<int64_t>{C},
                                          DataType::kFLOAT32, GetDevice());
      bnb->set_requires_grad(true);
      auto rm = std::make_shared<Tensor>(rmv.data(), std::vector<int64_t>{C},
                                         DataType::kFLOAT32, GetDevice());
      auto rv = std::make_shared<Tensor>(rvv.data(), std::vector<int64_t>{C},
                                         DataType::kFLOAT32, GetDevice());
      auto nbt = std::make_shared<Tensor>(std::vector<int64_t>{},
                                          DataType::kINT64, GetDevice());
      nbt->Fill(static_cast<int64_t>(0));
      auto y = std::make_shared<autograd::FusedBatchNorm2dReLUConv3x3>(
                   true, 0.1f, 1e-5f, rm, rv, nbt)
                   ->Apply({x, w, bnw, bnb})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad(), bnw->grad(), bnb->grad()};
    };
    auto [yb0, dxb0, dwb0, dbnwb0, dbnbb0] = run_wino8(DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1, dbnwb1, dbnbb1] = run_wino8(DataType::kBFLOAT16);
    expect_close(yb0, yb1, 0.0f, "v19_7b_wino8x8_bf16");
    expect_close(dxb0, dxb1, 0.0f, "v19_7b_wino8x8_bf16");
    expect_close(dwb0, dwb1, 0.0f, "v19_7b_wino8x8_bf16");
    expect_close(dbnwb0, dbnwb1, 0.0f, "v19_7b_wino8x8_bf16");
    expect_close(dbnbb0, dbnbb1, 0.0f, "v19_7b_wino8x8_bf16");
  }

  // Part 3: V19-1 + V19-6A FusedDwBnS1P1Reg8x8Backward (FP32) & SplitApply
  // (BF16) on 8x8 stride=1 depthwise+BN+ReLU6.
  for (int64_t C : {64, 96}) {
    const int64_t N = 16;
    const int64_t H = 8;
    std::vector<float> xv(N * C * H * H);
    std::vector<float> dwv(C * 9);
    std::vector<float> bnwv(C), bnbv(C), rmv(C), rvv(C);
    std::vector<float> dyv(N * C * H * H);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 29) - 14) * 0.13f;
    }
    for (size_t i = 0; i < dwv.size(); ++i) {
      dwv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 21) - 10) * 0.09f;
    }
    for (int64_t c = 0; c < C; ++c) {
      bnwv[c] = 0.75f + 0.03f * static_cast<float>(c % 13);
      bnbv[c] = -0.2f + 0.04f * static_cast<float>(c % 9);
      rmv[c] = 0.02f * static_cast<float>((c % 7) - 3);
      rvv[c] = 1.0f + 0.04f * static_cast<float>(c % 5);
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 19 + 7) % 23) - 11) * 0.06f;
    }
    auto run_dwbn = [&](Device dev, DataType dt) {
      auto x_f = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{N, C, H, H}, DataType::kFLOAT32, dev);
      auto dw_f =
          std::make_shared<Tensor>(dwv.data(), std::vector<int64_t>{C, 1, 3, 3},
                                   DataType::kFLOAT32, dev);
      auto dy_f =
          std::make_shared<Tensor>(dyv.data(), std::vector<int64_t>{N, C, H, H},
                                   DataType::kFLOAT32, dev);
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f
                   : std::make_shared<Tensor>(x_f->To(dt));
      auto dw = (dt == DataType::kFLOAT32)
                    ? dw_f
                    : std::make_shared<Tensor>(dw_f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f
                    : std::make_shared<Tensor>(dy_f->To(dt));
      x->set_requires_grad(true);
      dw->set_requires_grad(true);
      auto bnw = std::make_shared<Tensor>(bnwv.data(), std::vector<int64_t>{C},
                                          DataType::kFLOAT32, dev);
      bnw->set_requires_grad(true);
      auto bnb = std::make_shared<Tensor>(bnbv.data(), std::vector<int64_t>{C},
                                          DataType::kFLOAT32, dev);
      bnb->set_requires_grad(true);
      auto rm = std::make_shared<Tensor>(rmv.data(), std::vector<int64_t>{C},
                                         DataType::kFLOAT32, dev);
      auto rv = std::make_shared<Tensor>(rvv.data(), std::vector<int64_t>{C},
                                         DataType::kFLOAT32, dev);
      auto nbt = std::make_shared<Tensor>(std::vector<int64_t>{},
                                          DataType::kINT64, dev);
      nbt->Fill(static_cast<int64_t>(0));
      auto y = std::make_shared<autograd::FusedDepthwiseConv3x3BatchNorm2d>(
                   1, true, 0.1f, 1e-5f, rm, rv, nbt, 2)
                   ->Apply({x, dw, bnw, bnb})[0];
      y->Backward(dy);
      return std::tuple{y,          rm,          rv,         x->grad(),
                        dw->grad(), bnw->grad(), bnb->grad()};
    };
    auto [yc, rmc, rvc, dxc, dwc, dbnwc, dbnbc] =
        run_dwbn(Device(), DataType::kFLOAT32);
    auto [yg, rmg, rvg, dxg, dwg, dbnwg, dbnbg] =
        run_dwbn(GetDevice(), DataType::kFLOAT32);
    expect_close(yc, yg, 1e-4f, "v19_6a_dwbn_reg8x8_fp32");
    expect_close(rmc, rmg, 1e-5f, "v19_6a_dwbn_reg8x8_fp32");
    expect_close(rvc, rvg, 1e-5f, "v19_6a_dwbn_reg8x8_fp32");
    expect_close(dxc, dxg, 5e-4f, "v19_6a_dwbn_reg8x8_fp32");
    expect_close(dwc, dwg, 2e-3f, "v19_6a_dwbn_reg8x8_fp32");
    expect_close(dbnwc, dbnwg, 2e-3f, "v19_6a_dwbn_reg8x8_fp32");
    expect_close(dbnbc, dbnbg, 2e-3f, "v19_6a_dwbn_reg8x8_fp32");

    auto [yb0, rmb0, rvb0, dxb0, dwb0, dbnwb0, dbnbb0] =
        run_dwbn(GetDevice(), DataType::kBFLOAT16);
    auto [yb1, rmb1, rvb1, dxb1, dwb1, dbnwb1, dbnbb1] =
        run_dwbn(GetDevice(), DataType::kBFLOAT16);
    expect_close(yb0, yb1, 0.0f, "v19_1_dwbn_8x8_bf16");
    expect_close(dxb0, dxb1, 0.0f, "v19_1_dwbn_8x8_bf16");
    expect_close(dwb0, dwb1, 0.0f, "v19_1_dwbn_8x8_bf16");
    expect_close(dbnwb0, dbnwb1, 0.0f, "v19_1_dwbn_8x8_bf16");
    expect_close(dbnbb0, dbnbb1, 0.0f, "v19_1_dwbn_8x8_bf16");
  }
}

TEST_P(AutogradVisionTest, V20WinogradBatchedTcAndSingleImgExpandExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V20 PTX TensorCore Winograd/1x1 test runs on CUDA only.";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    auto ha = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto hb = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    ASSERT_EQ(ha.NumElements(), hb.NumElements()) << tag;
    const float *pa = static_cast<const float *>(ha.DataPtr());
    const float *pb = static_cast<const float *>(hb.DataPtr());
    float max_diff = 0.0f;
    float max_abs = 0.0f;
    double sum_diff = 0.0;
    int64_t worst_i = 0;
    for (int64_t i = 0; i < ha.NumElements(); ++i) {
      const float d = std::fabs(pa[i] - pb[i]);
      sum_diff += d;
      max_abs = std::max(max_abs, std::fabs(pa[i]));
      if (d > max_diff) {
        max_diff = d;
        worst_i = i;
      }
    }
    const double mean_diff =
        sum_diff / static_cast<double>(std::max<int64_t>(1, ha.NumElements()));
    EXPECT_LE(max_diff, tol)
        << tag << " max_diff=" << max_diff << " mean_diff=" << mean_diff
        << " max_abs=" << max_abs << " worst_i=" << worst_i
        << " a=" << pa[worst_i] << " b=" << pb[worst_i];
  };

  // Part 1: V20-4 Pure-CUDA PTX Winograd36 Batched Fwd/dX & dW BF16 across
  // all 4 ResNet-18 stages (L1 Persist-A + 32x64 dW, L2/L3 BK=64 2-stage +
  // 64x64 dW, L4 BK=64 2-stage + 64x128x64 dW).
  struct WinoStageCase {
    int64_t N, C, H;
    const char *name;
  };
  const std::vector<WinoStageCase> wino_cases = {
      {16, 64, 32, "v20_4_wino_l1_32x32"},
      {16, 128, 16, "v20_4_wino_l2_16x16"},
      {32, 256, 8, "v20_4_wino_l3_8x8"},
      {128, 512, 4, "v20_4_wino_l4_4x4"},
  };
  for (const auto &sc : wino_cases) {
    const int64_t x_elems = sc.N * sc.C * sc.H * sc.H;
    const int64_t w_elems = sc.C * sc.C * 9;
    std::vector<float> xv(x_elems), wv(w_elems), dyv(x_elems);
    for (int64_t i = 0; i < x_elems; ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 5) % 23) - 11) * 0.015f;
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 3) % 19) - 9) * 0.012f;
    }
    for (int64_t i = 0; i < w_elems; ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 11) % 29) - 14) *
              0.008f;
    }

    auto run_wino = [&](DataType dt) {
      auto x_f = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{sc.N, sc.C, sc.H, sc.H},
          DataType::kFLOAT32, GetDevice());
      auto w_f = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{sc.C, sc.C, 3, 3}, DataType::kFLOAT32,
          GetDevice());
      auto dy_f = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{sc.N, sc.C, sc.H, sc.H},
          DataType::kFLOAT32, GetDevice());
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f
                   : std::make_shared<Tensor>(x_f->To(dt));
      auto w = (dt == DataType::kFLOAT32)
                   ? w_f
                   : std::make_shared<Tensor>(w_f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f
                    : std::make_shared<Tensor>(dy_f->To(dt));
      x->set_requires_grad(true);
      w->set_requires_grad(true);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [yf, dxf, dwf] = run_wino(DataType::kFLOAT32);
    auto [yb0, dxb0, dwb0] = run_wino(DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1] = run_wino(DataType::kBFLOAT16);
    expect_close(yf, yb0, 0.08f, sc.name);
    expect_close(dxf, dxb0, 0.08f, sc.name);
    expect_close(dwf, dwb0, 0.35f, sc.name);
    expect_close(yb0, yb1, 0.0f, sc.name);
    expect_close(dxb0, dxb1, 0.0f, sc.name);
    expect_close(dwb0, dwb1, 0.0f, sc.name);
  }

  // Part 2: V20-2 + V20-3b/c + V20-5A + V20-6A Direct1x1 SingleImg Expand-B,
  // SingleImg Project, MultiImg BM=32 BN=64 (with dual-branch Accum), and
  // wave-aligned Split-K dW.
  struct PwCase {
    int64_t N, C_in, C_out, H;
    bool dual_branch;
    const char *name;
  };
  const std::vector<PwCase> pw_cases = {
      {32, 24, 144, 32, false, "v20_6a_32x32_expand_24_144"},
      {32, 144, 24, 32, true, "v20_3b_32x32_proj_144_24_accum"},
      {128, 32, 192, 16, false, "v20_6a_16x16_expand_32_192"},
      {128, 192, 32, 16, true, "v20_3b_16x16_proj_192_32_accum"},
      {64, 960, 160, 4, true, "v20_5a_4x4_bm32_960_160_accum"},
  };
  for (const auto &pc : pw_cases) {
    const int64_t x_elems = pc.N * pc.C_in * pc.H * pc.H;
    const int64_t w_elems = pc.C_out * pc.C_in;
    const int64_t y_elems = pc.N * pc.C_out * pc.H * pc.H;
    std::vector<float> xv(x_elems), w1v(w_elems), dyv(y_elems);
    for (int64_t i = 0; i < x_elems; ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 23) - 11) * 0.03f;
    }
    for (int64_t i = 0; i < w_elems; ++i) {
      w1v[i] =
          static_cast<float>((static_cast<int>(i * 19 + 7) % 29) - 14) * 0.02f;
    }
    for (int64_t i = 0; i < y_elems; ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 5) % 19) - 9) * 0.025f;
    }

    auto run_pw = [&](DataType dt) {
      auto x_f = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{pc.N, pc.C_in, pc.H, pc.H},
          DataType::kFLOAT32, GetDevice());
      auto w1_f = std::make_shared<Tensor>(
          w1v.data(), std::vector<int64_t>{pc.C_out, pc.C_in, 1, 1},
          DataType::kFLOAT32, GetDevice());
      auto dy_f = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{pc.N, pc.C_out, pc.H, pc.H},
          DataType::kFLOAT32, GetDevice());
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f
                   : std::make_shared<Tensor>(x_f->To(dt));
      auto w1 = (dt == DataType::kFLOAT32)
                    ? w1_f
                    : std::make_shared<Tensor>(w1_f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f
                    : std::make_shared<Tensor>(dy_f->To(dt));
      x->set_requires_grad(true);
      w1->set_requires_grad(true);
      auto x_in = pc.dual_branch
                      ? std::make_shared<autograd::ReLU>()->Apply({x})[0]
                      : x;
      auto y1 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{1, 1},
                    std::pair<int64_t, int64_t>{0, 0},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x_in, w1})[0];
      std::shared_ptr<Tensor> out = y1;
      if (pc.dual_branch) {
        auto w2_f = std::make_shared<Tensor>(
            w1v.data(), std::vector<int64_t>{pc.C_out, pc.C_in, 1, 1},
            DataType::kFLOAT32, GetDevice());
        auto w2 = (dt == DataType::kFLOAT32)
                      ? w2_f
                      : std::make_shared<Tensor>(w2_f->To(dt));
        w2->set_requires_grad(true);
        auto y2 = std::make_shared<autograd::Conv2d>(
                      std::pair<int64_t, int64_t>{1, 1},
                      std::pair<int64_t, int64_t>{0, 0},
                      std::pair<int64_t, int64_t>{1, 1}, 1)
                      ->Apply({x_in, w2})[0];
        out = std::make_shared<autograd::Add>()->Apply({y1, y2})[0];
      }
      out->Backward(dy);
      return std::tuple{out, x->grad(), w1->grad()};
    };

    auto [yf, dxf, dwf] = run_pw(DataType::kFLOAT32);
    auto [yb0, dxb0, dwb0] = run_pw(DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1] = run_pw(DataType::kBFLOAT16);
    expect_close(yf, yb0, 0.08f, pc.name);
    expect_close(dxf, dxb0, 0.08f, pc.name);
    expect_close(dwf, dwb0, 0.35f, pc.name);
    expect_close(yb0, yb1, 0.0f, pc.name);
    expect_close(dxb0, dxb1, 0.0f, pc.name);
    expect_close(dwb0, dwb1, 0.0f, pc.name);
  }
}

TEST_P(AutogradVisionTest, V21DirectStemStride2AndTf32TcExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP()
        << "V21 pure-CUDA PTX stem/stride-2/TF32-1x1 tests run on CUDA only.";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    ASSERT_NE(a, nullptr) << tag;
    ASSERT_NE(b, nullptr) << tag;
    auto ha = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto hb = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    ASSERT_EQ(ha.NumElements(), hb.NumElements()) << tag;
    const float *pa = static_cast<const float *>(ha.DataPtr());
    const float *pb = static_cast<const float *>(hb.DataPtr());
    float max_diff = 0.0f;
    float max_abs = 0.0f;
    double sum_diff = 0.0;
    int64_t worst_i = 0;
    for (int64_t i = 0; i < ha.NumElements(); ++i) {
      const float d = std::fabs(pa[i] - pb[i]);
      sum_diff += d;
      max_abs = std::max(max_abs, std::fabs(pa[i]));
      if (d > max_diff) {
        max_diff = d;
        worst_i = i;
      }
    }
    const double mean_diff =
        sum_diff / static_cast<double>(std::max<int64_t>(1, ha.NumElements()));
    EXPECT_LE(max_diff, tol)
        << tag << " max_diff=" << max_diff << " mean_diff=" << mean_diff
        << " max_abs=" << max_abs << " worst_i=" << worst_i
        << " a=" << pa[worst_i] << " b=" << pb[worst_i];
  };

  // Part 1: V21-3 Direct C_in=3 3x3 s=1 p=1 BF16 CIFAR Stem (Fwd + dW) fo
  // both MobileNetV2 (3->32) and ResNet-18 (3->64), plus 2-call bit-exactness.
  for (int64_t C_out : {32, 64}) {
    const int64_t N = 16;
    const int64_t H = 32;
    std::vector<float> xv(N * 3 * H * H);
    std::vector<float> wv(C_out * 3 * 9);
    std::vector<float> dyv(N * C_out * H * H);
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.04f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 5) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 19) - 9) * 0.03f;
    }

    auto run_stem = [&](Device dev, DataType dt) {
      auto x_f = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{N, 3, H, H}, DataType::kFLOAT32, dev);
      auto w_f = std::make_shared<Tensor>(wv.data(),
                                          std::vector<int64_t>{C_out, 3, 3, 3},
                                          DataType::kFLOAT32, dev);
      auto dy_f = std::make_shared<Tensor>(dyv.data(),
                                           std::vector<int64_t>{N, C_out, H, H},
                                           DataType::kFLOAT32, dev);
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f
                   : std::make_shared<Tensor>(x_f->To(dt));
      auto w = (dt == DataType::kFLOAT32)
                   ? w_f
                   : std::make_shared<Tensor>(w_f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f
                    : std::make_shared<Tensor>(dy_f->To(dt));
      x->set_requires_grad(false);
      w->set_requires_grad(true);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::pair{y, w->grad()};
    };

    const char *tag =
        (C_out == 32) ? "v21_3_stem_cin3_cout32" : "v21_3_stem_cin3_cout64";
    auto [yf, dwf] = run_stem(Device(), DataType::kFLOAT32);
    auto [yb0, dwb0] = run_stem(GetDevice(), DataType::kBFLOAT16);
    auto [yb1, dwb1] = run_stem(GetDevice(), DataType::kBFLOAT16);
    expect_close(yf, yb0, 0.04f, tag);
    expect_close(dwf, dwb0, 0.25f, tag);
    expect_close(yb0, yb1, 0.0f, tag);
    expect_close(dwb0, dwb1, 0.0f, tag);
  }

  // Part 2 & Part 3: V21-4 Direct 1x1 s=2 p=0 (Fwd/dX/dW) and V21-5B Direct
  // 3x3 s=2 p=1 BwdInput across all 3 ResNet-18 downsample shapes (32->16,
  // 16->8, 8->4), using a dual-branch residual graph to cover both Accum=false
  // and Accum=true dX paths!
  struct Stride2Case {
    int64_t N, C_in, C_out, H_in, K, P;
    const char *name;
  };
  const std::vector<Stride2Case> s2_cases = {
      {16, 64, 128, 32, 1, 0, "v21_4_direct_1x1_s2_16x16_accum"},
      {16, 128, 256, 16, 1, 0, "v21_4_direct_1x1_s2_8x8_accum"},
      {16, 256, 512, 8, 1, 0, "v21_4_direct_1x1_s2_4x4_accum"},
      {16, 64, 128, 32, 3, 1, "v21_5b_direct_3x3_s2_bwdin_16x16_accum"},
      {16, 128, 256, 16, 3, 1, "v21_5b_direct_3x3_s2_bwdin_8x8_accum"},
      {16, 256, 512, 8, 3, 1, "v21_5b_direct_3x3_s2_bwdin_4x4_accum"},
  };
  for (const auto &sc : s2_cases) {
    const int64_t H_out = sc.H_in / 2;
    std::vector<float> xv(sc.N * sc.C_in * sc.H_in * sc.H_in);
    std::vector<float> wv(sc.C_out * sc.C_in * sc.K * sc.K);
    std::vector<float> dyv(sc.N * sc.C_out * H_out * H_out);
    const float w_scale =
        0.18f / std::sqrt(static_cast<float>(sc.C_in * sc.K * sc.K));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 5) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 11) % 29) - 14) *
              w_scale;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 3) % 19) - 9) * 0.025f;
    }

    auto run_s2 = [&](DataType dt) {
      auto x_f = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{sc.N, sc.C_in, sc.H_in, sc.H_in},
          DataType::kFLOAT32, GetDevice());
      auto w1_f = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{sc.C_out, sc.C_in, sc.K, sc.K},
          DataType::kFLOAT32, GetDevice());
      auto w2_f = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{sc.C_out, sc.C_in, sc.K, sc.K},
          DataType::kFLOAT32, GetDevice());
      auto dy_f = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{sc.N, sc.C_out, H_out, H_out},
          DataType::kFLOAT32, GetDevice());
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f
                   : std::make_shared<Tensor>(x_f->To(dt));
      auto w1 = (dt == DataType::kFLOAT32)
                    ? w1_f
                    : std::make_shared<Tensor>(w1_f->To(dt));
      auto w2 = (dt == DataType::kFLOAT32)
                    ? w2_f
                    : std::make_shared<Tensor>(w2_f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f
                    : std::make_shared<Tensor>(dy_f->To(dt));
      x->set_requires_grad(true);
      w1->set_requires_grad(true);
      w2->set_requires_grad(true);
      auto x_in = std::make_shared<autograd::ReLU>()->Apply({x})[0];
      auto y1 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{2, 2},
                    std::pair<int64_t, int64_t>{sc.P, sc.P},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x_in, w1})[0];
      auto y2 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{2, 2},
                    std::pair<int64_t, int64_t>{sc.P, sc.P},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x_in, w2})[0];
      auto out = std::make_shared<autograd::Add>()->Apply({y1, y2})[0];
      out->Backward(dy);
      return std::tuple{out, x->grad(), w1->grad()};
    };

    auto [yf, dxf, dwf] = run_s2(DataType::kFLOAT32);
    auto [yb0, dxb0, dwb0] = run_s2(DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1] = run_s2(DataType::kBFLOAT16);
    expect_close(yf, yb0, 0.06f, sc.name);
    expect_close(dxf, dxb0, 0.08f, sc.name);
    expect_close(dwf, dwb0, 0.35f, sc.name);
    expect_close(yb0, yb1, 0.0f, sc.name);
    expect_close(dxb0, dxb1, 0.0f, sc.name);
    expect_close(dwb0, dwb1, 0.0f, sc.name);
  }

  // Part 4: V21-6C Direct 1x1 Pointwise TF32 full-HW coverage (4x4, 8x8,
  // 16x16, 32x32, including BM=32 narrow projections M<=32 & dual-branch
  // Accum=true) and strict FP32 zero-regression vs CPU reference.
  const char *tf32_env = std::getenv("INFINITRAIN_ALLOW_TF32");
  const bool allow_tf32 =
      tf32_env != nullptr &&
      (std::strcmp(tf32_env, "1") == 0 || std::strcmp(tf32_env, "true") == 0);
  struct PwTf32Case {
    int64_t N, C_in, C_out, H;
    const char *name;
  };
  const std::vector<PwTf32Case> tf32_cases = {
      {16, 160, 320, 4, "v21_6c_pw1x1_4x4_160_320"},
      {16, 64, 192, 8, "v21_6c_pw1x1_8x8_64_192"},
      {8, 144, 32, 16, "v21_6c_pw1x1_16x16_bm32_144_32"},
      {4, 24, 144, 32, "v21_6c_pw1x1_32x32_bm32_dx_24_144"},
  };
  for (const auto &tc : tf32_cases) {
    std::vector<float> xv(tc.N * tc.C_in * tc.H * tc.H);
    std::vector<float> wv(tc.C_out * tc.C_in);
    std::vector<float> dyv(tc.N * tc.C_out * tc.H * tc.H);
    const float w_scale = 0.2f / std::sqrt(static_cast<float>(tc.C_in));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 23) - 11) * 0.04f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 19 + 3) % 29) - 14) *
              w_scale;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 1) % 19) - 9) * 0.03f;
    }

    auto run_pw_f32 = [&](Device dev) {
      auto x = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{tc.N, tc.C_in, tc.H, tc.H},
          DataType::kFLOAT32, dev);
      auto w1 = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{tc.C_out, tc.C_in, 1, 1},
          DataType::kFLOAT32, dev);
      auto w2 = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{tc.C_out, tc.C_in, 1, 1},
          DataType::kFLOAT32, dev);
      auto dy = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{tc.N, tc.C_out, tc.H, tc.H},
          DataType::kFLOAT32, dev);
      x->set_requires_grad(true);
      w1->set_requires_grad(true);
      w2->set_requires_grad(true);
      auto y1 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{1, 1},
                    std::pair<int64_t, int64_t>{0, 0},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w1})[0];
      auto y2 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{1, 1},
                    std::pair<int64_t, int64_t>{0, 0},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w2})[0];
      auto out = std::make_shared<autograd::Add>()->Apply({y1, y2})[0];
      out->Backward(dy);
      return std::tuple{out, x->grad(), w1->grad()};
    };

    auto [yc, dxc, dwc] = run_pw_f32(Device());
    auto [yg0, dxg0, dwg0] = run_pw_f32(GetDevice());
    auto [yg1, dxg1, dwg1] = run_pw_f32(GetDevice());
    expect_close(yc, yg0, allow_tf32 ? 2e-2f : 1e-4f, tc.name);
    expect_close(dxc, dxg0, allow_tf32 ? 3e-2f : 2e-4f, tc.name);
    expect_close(dwc, dwg0, allow_tf32 ? 8e-2f : 1e-3f, tc.name);
    expect_close(yg0, yg1, 0.0f, tc.name);
    expect_close(dxg0, dxg1, 0.0f, tc.name);
    expect_close(dwg0, dwg1, 0.0f, tc.name);
  }
}

TEST_P(AutogradVisionTest, V22FusedBnRelu6DwBnAndKernelSuiteExact) {
  auto expect_close = [&](const std::shared_ptr<Tensor> &ref,
                          const std::shared_ptr<Tensor> &got, float tol,
                          const char *tag) {
    ASSERT_NE(ref, nullptr) << tag;
    ASSERT_NE(got, nullptr) << tag;
    ASSERT_EQ(ref->Dims(), got->Dims()) << tag;
    auto rc = ref->Dtype() == DataType::kFLOAT32
                  ? ref->To(Device())
                  : ref->To(DataType::kFLOAT32).To(Device());
    auto gc = got->Dtype() == DataType::kFLOAT32
                  ? got->To(Device())
                  : got->To(DataType::kFLOAT32).To(Device());
    if (GetDevice().IsCUDA()) {
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
    }
    const float *pr = static_cast<const float *>(rc.DataPtr());
    const float *pg = static_cast<const float *>(gc.DataPtr());
    float max_err = 0.0f;
    size_t worst_i = 0;
    for (size_t i = 0; i < rc.NumElements(); ++i) {
      const float e = std::fabs(pr[i] - pg[i]);
      if (e > max_err) {
        max_err = e;
        worst_i = i;
      }
    }
    EXPECT_LE(max_err, tol) << tag << " worst_i=" << worst_i
                            << " ref=" << pr[worst_i] << " got=" << pg[worst_i];
  };

  // Part 1: V22-2 FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d across all 7
  // fast CUDA shapes (4x4, 8x8, 16x16, 32x32 s=1; 8->4, 16->8, 32->16 s=2),
  // eval mode, ReLU & ReLU6, and general fallback (6x6), verified against CPU
  // unfused reference and 2-call bit-exact BF16 replay.
  struct BnDwBnCase {
    int64_t N;
    int64_t C;
    int64_t H;
    int64_t stride;
    int32_t act1;
    int32_t act2;
    bool training;
    const char *name;
  };
  const std::vector<BnDwBnCase> cases = {
      {16, 32, 4, 1, 2, 2, true, "v22_bndwbn_s1_4x4_train"},
      {16, 32, 4, 1, 2, 2, false, "v22_bndwbn_s1_4x4_eval"},
      {32, 32, 8, 1, 2, 2, true, "v22_bndwbn_s1_8x8_reg_train"},
      {16, 192, 16, 1, 2, 2, true, "v22_bndwbn_s1_16x16_single"},
      {16, 32, 16, 1, 1, 1, true, "v22_bndwbn_s1_16x16_split_relu"},
      {16, 32, 32, 1, 2, 2, true, "v22_bndwbn_s1_32x32_split"},
      {16, 32, 32, 1, 2, 2, false, "v22_bndwbn_s1_32x32_eval"},
      {32, 64, 8, 2, 2, 2, true, "v22_bndwbn_s2_8to4_reg"},
      {16, 192, 16, 2, 2, 2, true, "v22_bndwbn_s2_16to8_single"},
      {16, 32, 32, 2, 2, 2, true, "v22_bndwbn_s2_32to16_split"},
      {8, 16, 6, 1, 2, 2, true, "v22_bndwbn_fallback_6x6"},
  };

  for (const auto &tc : cases) {
    // Keep CPU-only test runtime fast by running representative subset on CPU.
    if (!GetDevice().IsCUDA() && tc.C > 32) {
      continue;
    }
    const int64_t Ho = (tc.stride == 1) ? tc.H : (tc.H / 2);
    std::vector<float> xv(tc.N * tc.C * tc.H * tc.H);
    std::vector<float> dwv(tc.C * 9);
    std::vector<float> w1v(tc.C), b1v(tc.C), rm1v(tc.C), rv1v(tc.C);
    std::vector<float> w2v(tc.C), b2v(tc.C), rm2v(tc.C), rv2v(tc.C);
    std::vector<float> dyv(tc.N * tc.C * Ho * Ho);
    for (size_t i = 0; i < xv.size(); ++i) {
      // Avoid exact 0/6 ReLU6 boundaries by offsetting slightly.
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.09f +
          0.013f;
    }
    for (size_t i = 0; i < dwv.size(); ++i) {
      dwv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 23) - 11) * 0.05f;
    }
    for (int64_t c = 0; c < tc.C; ++c) {
      w1v[c] = 0.85f + 0.002f * static_cast<float>(c % 23);
      b1v[c] = 1.75f + 0.004f * static_cast<float>(c % 17);
      rm1v[c] = 0.08f * static_cast<float>((c % 7) - 3);
      rv1v[c] = 0.75f + 0.04f * static_cast<float>(c % 9);
      w2v[c] = 0.90f + 0.0015f * static_cast<float>(c % 19);
      b2v[c] = 1.65f + 0.003f * static_cast<float>(c % 13);
      rm2v[c] = -0.05f * static_cast<float>((c % 5) - 2);
      rv2v[c] = 0.80f + 0.05f * static_cast<float>(c % 7);
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 23) - 11) * 0.025f;
    }

    auto run_fused = [&](Device dev, DataType dt) {
      auto x_f32 = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{tc.N, tc.C, tc.H, tc.H},
          DataType::kFLOAT32, dev);
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f32
                   : std::make_shared<Tensor>(x_f32->To(dt));
      x->set_requires_grad(true);
      auto dw = std::make_shared<Tensor>(dwv.data(),
                                         std::vector<int64_t>{tc.C, 1, 3, 3},
                                         DataType::kFLOAT32, dev);
      dw->set_requires_grad(true);
      auto w1 = std::make_shared<Tensor>(w1v.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, dev);
      w1->set_requires_grad(true);
      auto b1 = std::make_shared<Tensor>(b1v.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, dev);
      b1->set_requires_grad(true);
      auto w2 = std::make_shared<Tensor>(w2v.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, dev);
      w2->set_requires_grad(true);
      auto b2 = std::make_shared<Tensor>(b2v.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, dev);
      b2->set_requires_grad(true);
      auto rm1 = std::make_shared<Tensor>(
          rm1v.data(), std::vector<int64_t>{tc.C}, DataType::kFLOAT32, dev);
      auto rv1 = std::make_shared<Tensor>(
          rv1v.data(), std::vector<int64_t>{tc.C}, DataType::kFLOAT32, dev);
      auto rm2 = std::make_shared<Tensor>(
          rm2v.data(), std::vector<int64_t>{tc.C}, DataType::kFLOAT32, dev);
      auto rv2 = std::make_shared<Tensor>(
          rv2v.data(), std::vector<int64_t>{tc.C}, DataType::kFLOAT32, dev);
      auto nbt1 = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kINT64, dev);
      nbt1->Fill(static_cast<int64_t>(3));
      auto nbt2 = std::make_shared<Tensor>(std::vector<int64_t>{},
                                           DataType::kINT64, dev);
      nbt2->Fill(static_cast<int64_t>(9));
      auto dy_f32 = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{tc.N, tc.C, Ho, Ho},
          DataType::kFLOAT32, dev);
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f32
                    : std::make_shared<Tensor>(dy_f32->To(dt));
      auto y = std::make_shared<
                   autograd::FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d>(
                   tc.stride, tc.training, 0.1f, 1e-5f, rm1, rv1,
                   tc.training ? nbt1 : nullptr, tc.act1, true, 0.1f, 1e-5f,
                   rm2, rv2, tc.training ? nbt2 : nullptr, tc.act2, true)
                   ->Apply({x, dw, w1, b1, w2, b2})[0];
      y->Backward(dy);
      return std::tuple{y,          rm1,        rv1,        rm2,
                        rv2,        nbt1,       nbt2,       x->grad(),
                        dw->grad(), w1->grad(), b1->grad(), w2->grad(),
                        b2->grad()};
    };

    auto [yc, rm1c, rv1c, rm2c, rv2c, nbt1c, nbt2c, dxc, ddwc, dw1c, db1c, dw2c,
          db2c] = run_fused(Device(), DataType::kFLOAT32);

    // Verify CPU fused matches unfused BN1+Act -> DwConv -> BN2+Act on first
    // representative shape.
    if (tc.H == 4 && tc.training) {
      auto x = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{tc.N, tc.C, tc.H, tc.H},
          DataType::kFLOAT32, Device());
      x->set_requires_grad(true);
      auto dw = std::make_shared<Tensor>(dwv.data(),
                                         std::vector<int64_t>{tc.C, 1, 3, 3},
                                         DataType::kFLOAT32, Device());
      dw->set_requires_grad(true);
      auto w1 = std::make_shared<Tensor>(w1v.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, Device());
      w1->set_requires_grad(true);
      auto b1 = std::make_shared<Tensor>(b1v.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, Device());
      b1->set_requires_grad(true);
      auto w2 = std::make_shared<Tensor>(w2v.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, Device());
      w2->set_requires_grad(true);
      auto b2 = std::make_shared<Tensor>(b2v.data(), std::vector<int64_t>{tc.C},
                                         DataType::kFLOAT32, Device());
      b2->set_requires_grad(true);
      auto rm1 =
          std::make_shared<Tensor>(rm1v.data(), std::vector<int64_t>{tc.C},
                                   DataType::kFLOAT32, Device());
      auto rv1 =
          std::make_shared<Tensor>(rv1v.data(), std::vector<int64_t>{tc.C},
                                   DataType::kFLOAT32, Device());
      auto rm2 =
          std::make_shared<Tensor>(rm2v.data(), std::vector<int64_t>{tc.C},
                                   DataType::kFLOAT32, Device());
      auto rv2 =
          std::make_shared<Tensor>(rv2v.data(), std::vector<int64_t>{tc.C},
                                   DataType::kFLOAT32, Device());
      auto dy = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{tc.N, tc.C, Ho, Ho},
          DataType::kFLOAT32, Device());
      auto h1 = std::make_shared<autograd::BatchNorm2d>(
                    tc.training, 0.1f, 1e-5f, rm1, rv1, nullptr, tc.act1)
                    ->Apply({x, w1, b1})[0];
      auto h2 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{tc.stride, tc.stride},
                    std::pair<int64_t, int64_t>{1, 1},
                    std::pair<int64_t, int64_t>{1, 1}, tc.C)
                    ->Apply({h1, dw})[0];
      auto yu = std::make_shared<autograd::BatchNorm2d>(
                    tc.training, 0.1f, 1e-5f, rm2, rv2, nullptr, tc.act2)
                    ->Apply({h2, w2, b2})[0];
      yu->Backward(dy);
      expect_close(yu, yc, 1e-5f, "v22_cpu_unfused_y");
      expect_close(rm1, rm1c, 1e-5f, "v22_cpu_unfused_rm1");
      expect_close(rv1, rv1c, 1e-5f, "v22_cpu_unfused_rv1");
      expect_close(rm2, rm2c, 1e-5f, "v22_cpu_unfused_rm2");
      expect_close(rv2, rv2c, 1e-5f, "v22_cpu_unfused_rv2");
      expect_close(x->grad(), dxc, 2e-5f, "v22_cpu_unfused_dx");
      expect_close(dw->grad(), ddwc, 1e-4f, "v22_cpu_unfused_ddw");
      expect_close(w1->grad(), dw1c, 1e-4f, "v22_cpu_unfused_dw1");
      expect_close(b1->grad(), db1c, 1e-4f, "v22_cpu_unfused_db1");
      expect_close(w2->grad(), dw2c, 1e-4f, "v22_cpu_unfused_dw2");
      expect_close(b2->grad(), db2c, 1e-4f, "v22_cpu_unfused_db2");
    }

    if (!GetDevice().IsCUDA()) {
      continue;
    }

    // Run twice on CUDA to prove arrival counters & scratch self-reset cleanly.
    for (int rep = 0; rep < 2; ++rep) {
      auto [yg, rm1g, rv1g, rm2g, rv2g, nbt1g, nbt2g, dxg, ddwg, dw1g, db1g,
            dw2g, db2g] = run_fused(GetDevice(), DataType::kFLOAT32);
      expect_close(yc, yg, 1e-4f, tc.name);
      expect_close(rm1c, rm1g, 3e-5f, tc.name);
      expect_close(rv1c, rv1g, 3e-5f, tc.name);
      expect_close(rm2c, rm2g, 3e-5f, tc.name);
      expect_close(rv2c, rv2g, 5e-5f, tc.name);
      const Tensor n1h = nbt1g->To(Device());
      const Tensor n2h = nbt2g->To(Device());
      ASSERT_EQ(*static_cast<const int64_t *>(n1h.DataPtr()),
                tc.training ? 4 : 3)
          << tc.name;
      ASSERT_EQ(*static_cast<const int64_t *>(n2h.DataPtr()),
                tc.training ? 10 : 9)
          << tc.name;
      expect_close(dxc, dxg, 5e-4f, tc.name);
      expect_close(ddwc, ddwg, 5e-3f, tc.name);
      expect_close(dw1c, dw1g, 5e-3f, tc.name);
      expect_close(db1c, db1g, 5e-3f, tc.name);
      expect_close(dw2c, dw2g, 5e-3f, tc.name);
      expect_close(db2c, db2g, 5e-3f, tc.name);
    }

    // BF16 activation + FP32 master weights: verify bit-exact 2-call replay.
    auto [yb0, rm1b0, rv1b0, rm2b0, rv2b0, nbt1b0, nbt2b0, dxb0, ddwb0, dw1b0,
          db1b0, dw2b0, db2b0] = run_fused(GetDevice(), DataType::kBFLOAT16);
    auto [yb1, rm1b1, rv1b1, rm2b1, rv2b1, nbt1b1, nbt2b1, dxb1, ddwb1, dw1b1,
          db1b1, dw2b1, db2b1] = run_fused(GetDevice(), DataType::kBFLOAT16);
    expect_close(yb0, yb1, 0.0f, tc.name);
    expect_close(rm1b0, rm1b1, 0.0f, tc.name);
    expect_close(rv1b0, rv1b1, 0.0f, tc.name);
    expect_close(rm2b0, rm2b1, 0.0f, tc.name);
    expect_close(rv2b0, rv2b1, 0.0f, tc.name);
    expect_close(dxb0, dxb1, 0.0f, tc.name);
    expect_close(ddwb0, ddwb1, 0.0f, tc.name);
    expect_close(dw1b0, dw1b1, 0.0f, tc.name);
    expect_close(db1b0, db1b1, 0.0f, tc.name);
    expect_close(dw2b0, dw2b1, 0.0f, tc.name);
    expect_close(db2b0, db2b1, 0.0f, tc.name);
    expect_close(yc, yb0, 1.5e-1f, tc.name);
  }

  if (!GetDevice().IsCUDA()) {
    return;
  }

  // Part 2: V22-3b (4x4 Pack2Img wave-aligned Split-N dW at N=128) & V22-3c
  // (WinogradBatchedFwdDxK64PersistBf16Kernel<4> register-persistent A + 40KB
  // SMEM) accuracy vs CPU FP32 + 2-call bit-exact BF16 replay.
  {
    const int64_t N = 128, Ci = 160, Co = 320, H = 4;
    std::vector<float> xv(N * Ci * H * H);
    std::vector<float> wv(Co * Ci);
    std::vector<float> dyv(N * Co * H * H);
    const float ws = 0.15f / std::sqrt(static_cast<float>(Ci));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 23) - 11) * 0.04f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 5) % 29) - 14) * ws;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 1) % 19) - 9) * 0.03f;
    }
    auto run_pw = [&](Device dev, DataType dt) {
      auto x_f =
          std::make_shared<Tensor>(xv.data(), std::vector<int64_t>{N, Ci, H, H},
                                   DataType::kFLOAT32, dev);
      auto w_f = std::make_shared<Tensor>(wv.data(),
                                          std::vector<int64_t>{Co, Ci, 1, 1},
                                          DataType::kFLOAT32, dev);
      auto dy_f = std::make_shared<Tensor>(dyv.data(),
                                           std::vector<int64_t>{N, Co, H, H},
                                           DataType::kFLOAT32, dev);
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f
                   : std::make_shared<Tensor>(x_f->To(dt));
      auto w = (dt == DataType::kFLOAT32)
                   ? w_f
                   : std::make_shared<Tensor>(w_f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f
                    : std::make_shared<Tensor>(dy_f->To(dt));
      x->set_requires_grad(true);
      w->set_requires_grad(true);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{0, 0},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };
    auto [yc, dxc, dwc] = run_pw(Device(), DataType::kFLOAT32);
    auto [yb0, dxb0, dwb0] = run_pw(GetDevice(), DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1] = run_pw(GetDevice(), DataType::kBFLOAT16);
    expect_close(yc, yb0, 8e-2f, "v22_3b_4x4_wave_y");
    expect_close(dxc, dxb0, 8e-2f, "v22_3b_4x4_wave_dx");
    expect_close(dwc, dwb0, 3e-1f, "v22_3b_4x4_wave_dw");
    expect_close(yb0, yb1, 0.0f, "v22_3b_4x4_wave_y_rep");
    expect_close(dxb0, dxb1, 0.0f, "v22_3b_4x4_wave_dx_rep");
    expect_close(dwb0, dwb1, 0.0f, "v22_3b_4x4_wave_dw_rep");
  }
  {
    const int64_t N = 16, C = 64,
                  H = 32;  // P = 16 * 64 = 1024 (divisible by 512)
    std::vector<float> xv(N * C * H * H);
    std::vector<float> wv(C * C * 9);
    std::vector<float> dyv(N * C * H * H);
    const float ws = 0.06f / std::sqrt(static_cast<float>(C));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 25) - 12) * 0.04f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 19 + 3) % 23) - 11) * ws;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 5) % 19) - 9) * 0.02f;
    }
    auto run_wino = [&](Device dev, DataType dt) {
      auto x_f = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{N, C, H, H}, DataType::kFLOAT32, dev);
      auto w_f = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{C, C, 3, 3}, DataType::kFLOAT32, dev);
      auto dy_f =
          std::make_shared<Tensor>(dyv.data(), std::vector<int64_t>{N, C, H, H},
                                   DataType::kFLOAT32, dev);
      auto x = (dt == DataType::kFLOAT32)
                   ? x_f
                   : std::make_shared<Tensor>(x_f->To(dt));
      auto w = (dt == DataType::kFLOAT32)
                   ? w_f
                   : std::make_shared<Tensor>(w_f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dy_f
                    : std::make_shared<Tensor>(dy_f->To(dt));
      x->set_requires_grad(true);
      w->set_requires_grad(true);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };
    auto [yc, dxc, dwc] = run_wino(GetDevice(), DataType::kFLOAT32);
    auto [yb0, dxb0, dwb0] = run_wino(GetDevice(), DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1] = run_wino(GetDevice(), DataType::kBFLOAT16);
    expect_close(yc, yb0, 8e-2f, "v22_3c_k64persist_y");
    expect_close(dxc, dxb0, 8e-2f, "v22_3c_k64persist_dx");
    expect_close(dwc, dwb0, 4e-1f, "v22_3c_k64persist_dw");
    expect_close(yb0, yb1, 0.0f, "v22_3c_k64persist_y_rep");
    expect_close(dxb0, dxb1, 0.0f, "v22_3c_k64persist_dx_rep");
    expect_close(dwb0, dwb1, 0.0f, "v22_3c_k64persist_dw_rep");
  }
}

TEST_P(AutogradVisionTest, V23Smem8x8S2BwdInBn32S2DwAndWino16x16Exact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V23 CUDA kernel verification requires CUDA";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    auto af = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto bf = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const float *pa = static_cast<const float *>(af.DataPtr());
    const float *pb = static_cast<const float *>(bf.DataPtr());
    ASSERT_EQ(af.NumElements(), bf.NumElements()) << tag;
    for (size_t i = 0; i < af.NumElements(); ++i) {
      ASSERT_NEAR(pa[i], pb[i], tol) << tag << " idx=" << i;
    }
  };

  // 1) V23-1A: FusedBnDwBnS1P1Smem8x8BackwardBf16Kernel (N=128, H=8, W=8,
  //    30KB SMEM s_x[128][8][8], 3 CTAs/SM, x reads 4x->1x).
  {
    const int64_t N = 128, C = 32, H = 8;
    const size_t total = static_cast<size_t>(N * C * H * H);
    std::vector<float> xv(total), dyv(total), dwv(C * 9);
    std::vector<float> w1v(C), b1v(C), w2v(C), b2v(C);
    for (size_t i = 0; i < total; ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.08f;
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < dwv.size(); ++i) {
      dwv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 5) % 19) - 9) * 0.05f;
    }
    for (int64_t c = 0; c < C; ++c) {
      w1v[c] = 0.8f + 0.01f * static_cast<float>(c % 7);
      b1v[c] = -0.1f + 0.02f * static_cast<float>(c % 5);
      w2v[c] = 0.7f + 0.015f * static_cast<float>(c % 6);
      b2v[c] = 0.05f - 0.01f * static_cast<float>(c % 4);
    }
    for (const int32_t act_type : {0, 2}) {
      auto run_smem8 = [&](DataType dt) {
        auto xf = std::make_shared<Tensor>(xv.data(),
                                           std::vector<int64_t>{N, C, H, H},
                                           DataType::kFLOAT32, GetDevice());
        auto x = (dt == DataType::kFLOAT32)
                     ? xf
                     : std::make_shared<Tensor>(xf->To(dt));
        x->set_requires_grad(true);
        auto dw = std::make_shared<Tensor>(dwv.data(),
                                           std::vector<int64_t>{C, 1, 3, 3},
                                           DataType::kFLOAT32, GetDevice());
        dw->set_requires_grad(true);
        auto w1 = std::make_shared<Tensor>(w1v.data(), std::vector<int64_t>{C},
                                           DataType::kFLOAT32, GetDevice());
        w1->set_requires_grad(true);
        auto b1 = std::make_shared<Tensor>(b1v.data(), std::vector<int64_t>{C},
                                           DataType::kFLOAT32, GetDevice());
        b1->set_requires_grad(true);
        auto w2 = std::make_shared<Tensor>(w2v.data(), std::vector<int64_t>{C},
                                           DataType::kFLOAT32, GetDevice());
        w2->set_requires_grad(true);
        auto b2 = std::make_shared<Tensor>(b2v.data(), std::vector<int64_t>{C},
                                           DataType::kFLOAT32, GetDevice());
        b2->set_requires_grad(true);
        auto rm1 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, GetDevice());
        auto rv1 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, GetDevice());
        auto rm2 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, GetDevice());
        auto rv2 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, GetDevice());
        rm1->Fill(0.0f);
        rv1->Fill(1.0f);
        rm2->Fill(0.0f);
        rv2->Fill(1.0f);
        auto dyf = std::make_shared<Tensor>(dyv.data(),
                                            std::vector<int64_t>{N, C, H, H},
                                            DataType::kFLOAT32, GetDevice());
        auto dy = (dt == DataType::kFLOAT32)
                      ? dyf
                      : std::make_shared<Tensor>(dyf->To(dt));
        auto y = std::make_shared<
                     autograd::FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d>(
                     1, true, 0.1f, 1e-5f, rm1, rv1, nullptr, act_type, true,
                     0.1f, 1e-5f, rm2, rv2, nullptr, act_type, true)
                     ->Apply({x, dw, w1, b1, w2, b2})[0];
        y->Backward(dy);
        return std::tuple{y,          x->grad(),  dw->grad(), w1->grad(),
                          b1->grad(), w2->grad(), b2->grad()};
      };
      auto [yf, dxf, ddwf, dw1f, db1f, dw2f, db2f] =
          run_smem8(DataType::kFLOAT32);
      auto [yb0, dxb0, ddwb0, dw1b0, db1b0, dw2b0, db2b0] =
          run_smem8(DataType::kBFLOAT16);
      auto [yb1, dxb1, ddwb1, dw1b1, db1b1, dw2b1, db2b1] =
          run_smem8(DataType::kBFLOAT16);
      expect_close(yf, yb0, 1.5e-1f, "v23_1a_smem8_y");
      if (act_type == 0) {
        expect_close(dxf, dxb0, 8e-2f, "v23_1a_smem8_lin_dx");
        expect_close(ddwf, ddwb0, 5e-1f, "v23_1a_smem8_lin_ddw");
        expect_close(dw1f, dw1b0, 5e-1f, "v23_1a_smem8_lin_dw1");
        expect_close(db1f, db1b0, 5e-1f, "v23_1a_smem8_lin_db1");
        expect_close(dw2f, dw2b0, 5e-1f, "v23_1a_smem8_lin_dw2");
        expect_close(db2f, db2b0, 5e-1f, "v23_1a_smem8_lin_db2");
      }
      expect_close(yb0, yb1, 0.0f, "v23_1a_smem8_y_rep");
      expect_close(dxb0, dxb1, 0.0f, "v23_1a_smem8_dx_rep");
      expect_close(ddwb0, ddwb1, 0.0f, "v23_1a_smem8_ddw_rep");
      expect_close(dw1b0, dw1b1, 0.0f, "v23_1a_smem8_dw1_rep");
      expect_close(db1b0, db1b1, 0.0f, "v23_1a_smem8_db1_rep");
      expect_close(dw2b0, dw2b1, 0.0f, "v23_1a_smem8_dw2_rep");
      expect_close(db2b0, db2b1, 0.0f, "v23_1a_smem8_db2_rep");
    }
  }

  // 2) V23-3A (DirectConv3x3S2P1BwdInputBN32Bf16Kernel, Accum=false & true on
  //    M_flat=1024 <= 2048) & V23-3E (Direct1x1S2DwBf16Kernel<32, false> on
  //    16x16 -> 8x8 + 4x4 wave-aligned Split-N).
  for (const int64_t H : {8, 16}) {
    const int64_t N = (H == 8) ? 64 : 32;
    const int64_t Ci = 64, Co = 128, Ho = H / 2;
    std::vector<float> xv(N * Ci * H * H);
    std::vector<float> w3v(Co * Ci * 9), w1v(Co * Ci);
    std::vector<float> dyv(N * Co * Ho * Ho);
    const float ws = 0.1f / std::sqrt(static_cast<float>(Ci));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 23) - 11) * 0.04f;
    }
    for (size_t i = 0; i < w3v.size(); ++i) {
      w3v[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 25) - 12) * ws;
    }
    for (size_t i = 0; i < w1v.size(); ++i) {
      w1v[i] =
          static_cast<float>((static_cast<int>(i * 19 + 1) % 21) - 10) * ws;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 3) % 19) - 9) * 0.03f;
    }
    auto run_s2 = [&](DataType dt) {
      auto xf =
          std::make_shared<Tensor>(xv.data(), std::vector<int64_t>{N, Ci, H, H},
                                   DataType::kFLOAT32, GetDevice());
      auto w3f = std::make_shared<Tensor>(w3v.data(),
                                          std::vector<int64_t>{Co, Ci, 3, 3},
                                          DataType::kFLOAT32, GetDevice());
      auto w1f = std::make_shared<Tensor>(w1v.data(),
                                          std::vector<int64_t>{Co, Ci, 1, 1},
                                          DataType::kFLOAT32, GetDevice());
      auto dyf = std::make_shared<Tensor>(dyv.data(),
                                          std::vector<int64_t>{N, Co, Ho, Ho},
                                          DataType::kFLOAT32, GetDevice());
      auto x = (dt == DataType::kFLOAT32)
                   ? xf
                   : std::make_shared<Tensor>(xf->To(dt));
      auto w3 = (dt == DataType::kFLOAT32)
                    ? w3f
                    : std::make_shared<Tensor>(w3f->To(dt));
      auto w1 = (dt == DataType::kFLOAT32)
                    ? w1f
                    : std::make_shared<Tensor>(w1f->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dyf
                    : std::make_shared<Tensor>(dyf->To(dt));
      x->set_requires_grad(true);
      w3->set_requires_grad(true);
      w1->set_requires_grad(true);
      auto b1 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{2, 2},
                    std::pair<int64_t, int64_t>{1, 1},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w3})[0];
      auto b2 = std::make_shared<autograd::Conv2d>(
                    std::pair<int64_t, int64_t>{2, 2},
                    std::pair<int64_t, int64_t>{0, 0},
                    std::pair<int64_t, int64_t>{1, 1}, 1)
                    ->Apply({x, w1})[0];
      auto y = std::make_shared<autograd::Add>()->Apply({b1, b2})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w3->grad(), w1->grad()};
    };
    auto [yf, dxf, dw3f, dw1f] = run_s2(DataType::kFLOAT32);
    auto [yb0, dxb0, dw3b0, dw1b0] = run_s2(DataType::kBFLOAT16);
    auto [yb1, dxb1, dw3b1, dw1b1] = run_s2(DataType::kBFLOAT16);
    expect_close(yf, yb0, 1.5e-1f, "v23_s2_y");
    expect_close(dxf, dxb0, 1.5e-1f, "v23_s2_dx");
    expect_close(dw3f, dw3b0, 3.0e-1f, "v23_s2_dw3");
    expect_close(dw1f, dw1b0, 3.0e-1f, "v23_s2_dw1");
    expect_close(yb0, yb1, 0.0f, "v23_s2_y_rep");
    expect_close(dxb0, dxb1, 0.0f, "v23_s2_dx_rep");
    expect_close(dw3b0, dw3b1, 0.0f, "v23_s2_dw3_rep");
    expect_close(dw1b0, dw1b1, 0.0f, "v23_s2_dw1_rep");
  }

  // 3) V23-3C: WinogradF4x3OutputTransform16x16BnReluBwdRegBf16Kernel
  //    (zero-dx2 pure-register fused 16x16 BF16 backward for ResNet-18 layer2).
  {
    const int64_t N = 16, C = 128, H = 16;
    const size_t total = static_cast<size_t>(N * C * H * H);
    std::vector<float> xv(total), dyv(total), wv(C * C * 9);
    std::vector<float> gv(C), bv(C);
    const float ws = 0.05f / std::sqrt(static_cast<float>(C));
    for (size_t i = 0; i < total; ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.06f;
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 23) - 11) * 0.02f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 3) % 21) - 10) * ws;
    }
    for (int64_t c = 0; c < C; ++c) {
      gv[c] = 0.8f + 0.004f * static_cast<float>(c % 11);
      bv[c] = -0.1f + 0.005f * static_cast<float>(c % 9);
    }
    auto run_wino16 = [&](DataType dt) {
      auto xf =
          std::make_shared<Tensor>(xv.data(), std::vector<int64_t>{N, C, H, H},
                                   DataType::kFLOAT32, GetDevice());
      auto wf =
          std::make_shared<Tensor>(wv.data(), std::vector<int64_t>{C, C, 3, 3},
                                   DataType::kFLOAT32, GetDevice());
      auto dyf =
          std::make_shared<Tensor>(dyv.data(), std::vector<int64_t>{N, C, H, H},
                                   DataType::kFLOAT32, GetDevice());
      auto x = (dt == DataType::kFLOAT32)
                   ? xf
                   : std::make_shared<Tensor>(xf->To(dt));
      auto w = (dt == DataType::kFLOAT32)
                   ? wf
                   : std::make_shared<Tensor>(wf->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dyf
                    : std::make_shared<Tensor>(dyf->To(dt));
      x->set_requires_grad(true);
      w->set_requires_grad(true);
      auto g = std::make_shared<Tensor>(gv.data(), std::vector<int64_t>{C},
                                        DataType::kFLOAT32, GetDevice());
      g->set_requires_grad(true);
      auto b = std::make_shared<Tensor>(bv.data(), std::vector<int64_t>{C},
                                        DataType::kFLOAT32, GetDevice());
      b->set_requires_grad(true);
      auto rm = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                         DataType::kFLOAT32, GetDevice());
      auto rv = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                         DataType::kFLOAT32, GetDevice());
      rm->Fill(0.0f);
      rv->Fill(1.0f);
      auto y = std::make_shared<autograd::FusedBatchNorm2dReLUConv3x3>(
                   true, 0.1f, 1e-5f, rm, rv, nullptr)
                   ->Apply({x, w, g, b})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad(), g->grad(), b->grad()};
    };
    auto [yf, dxf, dwf, dgf, dbf] = run_wino16(DataType::kFLOAT32);
    auto [yb0, dxb0, dwb0, dgb0, dbb0] = run_wino16(DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1, dgb1, dbb1] = run_wino16(DataType::kBFLOAT16);
    expect_close(yf, yb0, 1.0e-1f, "v23_3c_wino16_y");
    // Check mean abs diff on dx (immune to single-element ReLU boundary flips
    // between FP32 and BF16) plus tight grad & 0.0f bit-exact 2-call replay.
    {
      auto dxf_h = dxf->To(Device());
      auto dxb_h = dxb0->To(DataType::kFLOAT32).To(Device());
      const float *pa = static_cast<const float *>(dxf_h.DataPtr());
      const float *pb = static_cast<const float *>(dxb_h.DataPtr());
      double sum_abs = 0.0;
      for (size_t i = 0; i < dxf_h.NumElements(); ++i) {
        sum_abs += std::abs(pa[i] - pb[i]);
      }
      ASSERT_LT(sum_abs / static_cast<double>(dxf_h.NumElements()), 1e-2)
          << "v23_3c_wino16_dx_mean";
    }
    expect_close(dwf, dwb0, 3.0e-1f, "v23_3c_wino16_dw");
    expect_close(dgf, dgb0, 5.0e-1f, "v23_3c_wino16_dg");
    expect_close(dbf, dbb0, 5.0e-1f, "v23_3c_wino16_db");
    expect_close(yb0, yb1, 0.0f, "v23_3c_wino16_y_rep");
    expect_close(dxb0, dxb1, 0.0f, "v23_3c_wino16_dx_rep");
    expect_close(dwb0, dwb1, 0.0f, "v23_3c_wino16_dw_rep");
    expect_close(dgb0, dgb1, 0.0f, "v23_3c_wino16_dg_rep");
    expect_close(dbb0, dbb1, 0.0f, "v23_3c_wino16_db_rep");
  }
}

TEST_P(AutogradVisionTest, V24ConvBnStatsAndDirectS2Exact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V24 CUDA kernels run on CUDA only.";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    ASSERT_NE(a, nullptr) << tag;
    ASSERT_NE(b, nullptr) << tag;
    auto ha = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto hb = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    ASSERT_EQ(ha.NumElements(), hb.NumElements()) << tag;
    const float *pa = static_cast<const float *>(ha.DataPtr());
    const float *pb = static_cast<const float *>(hb.DataPtr());
    float max_diff = 0.0f;
    float max_abs = 0.0f;
    double sum_diff = 0.0;
    int64_t worst_i = 0;
    for (int64_t i = 0; i < ha.NumElements(); ++i) {
      const float d = std::fabs(pa[i] - pb[i]);
      sum_diff += d;
      max_abs = std::max(max_abs, std::fabs(pa[i]));
      if (d > max_diff) {
        max_diff = d;
        worst_i = i;
      }
    }
    const double mean_diff =
        sum_diff / static_cast<double>(std::max<int64_t>(1, ha.NumElements()));
    EXPECT_LE(max_diff, tol)
        << tag << " max_diff=" << max_diff << " mean_diff=" << mean_diff
        << " max_abs=" << max_abs << " worst_i=" << worst_i
        << " a=" << pa[worst_i] << " b=" << pb[worst_i];
  };

  // 1) V24-4C/4D: Conv2dForwardWithBnStats +
  // FusedBNReLUConv3x3ForwardWithPreStats
  //    + BatchNorm2dAddForwardWithPreStats exact parity (FP32 & BF16) + 2-call
  //    replay.
  for (DataType dt : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    const int64_t N = 16, C = 64, H = 16;
    const size_t total = static_cast<size_t>(N * C * H * H);
    std::vector<float> xv(total), idv(total), dyv(total);
    std::vector<float> w1v(C * C * 9), w2v(C * C * 9);
    std::vector<float> g1v(C), b1v(C), g2v(C), b2v(C);
    const float ws = 0.06f / std::sqrt(static_cast<float>(C));
    for (size_t i = 0; i < total; ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.05f;
      idv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 11) % 23) - 11) * 0.04f;
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 19) - 9) * 0.03f;
    }
    for (size_t i = 0; i < w1v.size(); ++i) {
      w1v[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 21) - 10) * ws;
      w2v[i] =
          static_cast<float>((static_cast<int>(i * 19 + 5) % 23) - 11) * ws;
    }
    for (int64_t c = 0; c < C; ++c) {
      g1v[c] = 0.85f + 0.005f * static_cast<float>(c % 11);
      b1v[c] = -0.08f + 0.004f * static_cast<float>(c % 9);
      g2v[c] = 0.90f + 0.004f * static_cast<float>(c % 13);
      b2v[c] = 0.05f - 0.003f * static_cast<float>(c % 7);
    }

    auto run_block = [&](bool fused_stats) {
      auto make_t = [&](const std::vector<float> &v,
                        const std::vector<int64_t> &dims, DataType t_dt,
                        bool req_grad) {
        auto tf = std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32,
                                           GetDevice());
        auto t = (t_dt == DataType::kFLOAT32)
                     ? tf
                     : std::make_shared<Tensor>(tf->To(t_dt));
        t->set_requires_grad(req_grad);
        return t;
      };
      auto x = make_t(xv, {N, C, H, H}, dt, true);
      auto id = make_t(idv, {N, C, H, H}, dt, true);
      auto dy = make_t(dyv, {N, C, H, H}, dt, false);
      auto w1 = make_t(w1v, {C, C, 3, 3}, dt, true);
      auto w2 = make_t(w2v, {C, C, 3, 3}, dt, true);
      auto g1 = make_t(g1v, {C}, DataType::kFLOAT32, true);
      auto b1 = make_t(b1v, {C}, DataType::kFLOAT32, true);
      auto g2 = make_t(g2v, {C}, DataType::kFLOAT32, true);
      auto b2 = make_t(b2v, {C}, DataType::kFLOAT32, true);
      auto rm1 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                          DataType::kFLOAT32, GetDevice());
      auto rv1 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                          DataType::kFLOAT32, GetDevice());
      auto rm2 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                          DataType::kFLOAT32, GetDevice());
      auto rv2 = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                          DataType::kFLOAT32, GetDevice());
      rm1->Fill(0.0f);
      rv1->Fill(1.0f);
      rm2->Fill(0.0f);
      rv2->Fill(1.0f);

      std::shared_ptr<Tensor> h, pm1, pi1, pm2, pi2;
      if (fused_stats) {
        auto c1 = std::make_shared<autograd::Conv2d>(
            std::pair<int64_t, int64_t>{1, 1},
            std::pair<int64_t, int64_t>{1, 1},
            std::pair<int64_t, int64_t>{1, 1}, 1, rm1, rv1, nullptr, 0.1f,
            1e-5f, true);
        h = c1->Apply({x, w1})[0];
        std::tie(pm1, pi1) = c1->TakeFusedBnStats();
        auto f = std::make_shared<autograd::FusedBatchNorm2dReLUConv3x3>(
            true, 0.1f, 1e-5f, rm1, rv1, nullptr, pm1, pi1, rm2, rv2, nullptr,
            0.1f, 1e-5f, true);
        h = f->Apply({h, w2, g1, b1})[0];
        std::tie(pm2, pi2) = f->TakePostBnStats();
        h = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm2, rv2,
                                                    nullptr, 1, true, pm2, pi2)
                ->Apply({h, id, g2, b2})[0];
      } else {
        h = std::make_shared<autograd::Conv2d>(
                std::pair<int64_t, int64_t>{1, 1},
                std::pair<int64_t, int64_t>{1, 1},
                std::pair<int64_t, int64_t>{1, 1}, 1)
                ->Apply({x, w1})[0];
        h = std::make_shared<autograd::FusedBatchNorm2dReLUConv3x3>(
                true, 0.1f, 1e-5f, rm1, rv1, nullptr)
                ->Apply({h, w2, g1, b1})[0];
        h = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm2, rv2,
                                                    nullptr, 1, true)
                ->Apply({h, id, g2, b2})[0];
      }
      h->Backward(dy);
      return std::tuple{h, rm1, rv1, rm2, rv2, w1->grad(), w2->grad()};
    };

    auto [y_ref, rm1_r, rv1_r, rm2_r, rv2_r, dw1_r, dw2_r] = run_block(false);
    auto [y_f0, rm1_0, rv1_0, rm2_0, rv2_0, dw1_0, dw2_0] = run_block(true);
    auto [y_f1, rm1_1, rv1_1, rm2_1, rv2_1, dw1_1, dw2_1] = run_block(true);
    const char *tf32_env = std::getenv("INFINITRAIN_ALLOW_TF32");
    const bool allow_tf32 =
        tf32_env != nullptr &&
        (std::strcmp(tf32_env, "1") == 0 || std::strcmp(tf32_env, "true") == 0);
    const float tol_y =
        (dt == DataType::kFLOAT32) ? (allow_tf32 ? 2e-2f : 1e-5f) : 5e-2f;
    const float tol_st =
        (dt == DataType::kFLOAT32) ? (allow_tf32 ? 1e-4f : 1e-5f) : 1e-4f;
    const float tol_dw =
        (dt == DataType::kFLOAT32) ? (allow_tf32 ? 0.5f : 1e-4f) : 1.0f;
    const char *tag =
        (dt == DataType::kFLOAT32) ? "v24_conv_bn_fp32" : "v24_conv_bn_bf16";
    expect_close(y_ref, y_f0, tol_y, tag);
    expect_close(rm1_r, rm1_0, tol_st, tag);
    expect_close(rv1_r, rv1_0, tol_st, tag);
    expect_close(rm2_r, rm2_0, tol_st, tag);
    expect_close(rv2_r, rv2_0, tol_st, tag);
    expect_close(dw1_r, dw1_0, tol_dw, tag);
    expect_close(dw2_r, dw2_0, tol_dw, tag);
    if (dt == DataType::kBFLOAT16) {
      auto check_mean = [&](const std::shared_ptr<Tensor> &a,
                            const std::shared_ptr<Tensor> &b, double mtol,
                            const char *mtag) {
        auto ha = a->To(DataType::kFLOAT32).To(Device());
        auto hb = b->To(DataType::kFLOAT32).To(Device());
        core::GetDeviceGuardImpl(GetDevice().type())
            ->SynchronizeDevice(GetDevice());
        const float *pa = static_cast<const float *>(ha.DataPtr());
        const float *pb = static_cast<const float *>(hb.DataPtr());
        double s = 0.0;
        for (int64_t i = 0; i < ha.NumElements(); ++i) {
          s += std::fabs(pa[i] - pb[i]);
        }
        EXPECT_LE(s / static_cast<double>(ha.NumElements()), mtol) << mtag;
      };
      check_mean(y_ref, y_f0, 1e-3, "v24_conv_bn_bf16_y_mean");
      check_mean(dw1_r, dw1_0, 0.15, "v24_conv_bn_bf16_dw1_mean");
      check_mean(dw2_r, dw2_0, 0.02, "v24_conv_bn_bf16_dw2_mean");
    }
    expect_close(y_f0, y_f1, 0.0f, tag);
    expect_close(dw1_0, dw1_1, 0.0f, tag);
    expect_close(dw2_0, dw2_1, 0.0f, tag);
  }

  // 2) V24-5A/5C: Pure-CUDA PTX Direct 3x3 Stride-2 Pad-1 Fwd + dW (BF16) on
  //    both W_out=16 (M_flat=16384) and W_out=8 (M_flat=16384) vs FP32 ref.
  struct DirectS2Case {
    int64_t N, C_in, C_out, H_in;
    const char *name;
  };
  const std::vector<DirectS2Case> s2_cases = {
      {64, 64, 128, 32, "v24_5a_direct_3x3_s2_w16"},
      {256, 64, 64, 16, "v24_5c_direct_3x3_s2_w8"},
  };
  for (const auto &sc : s2_cases) {
    const int64_t H_out = sc.H_in / 2;
    std::vector<float> xv(
        static_cast<size_t>(sc.N * sc.C_in * sc.H_in * sc.H_in));
    std::vector<float> wv(static_cast<size_t>(sc.C_out * sc.C_in * 9));
    std::vector<float> dyv(
        static_cast<size_t>(sc.N * sc.C_out * H_out * H_out));
    const float ws = 0.12f / std::sqrt(static_cast<float>(sc.C_in * 9));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 5) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 7) % 29) - 14) * ws;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 3) % 19) - 9) * 0.02f;
    }

    auto run_s2 = [&](DataType dt) {
      auto xf = std::make_shared<Tensor>(
          xv.data(), std::vector<int64_t>{sc.N, sc.C_in, sc.H_in, sc.H_in},
          DataType::kFLOAT32, GetDevice());
      auto wf = std::make_shared<Tensor>(
          wv.data(), std::vector<int64_t>{sc.C_out, sc.C_in, 3, 3},
          DataType::kFLOAT32, GetDevice());
      auto dyf = std::make_shared<Tensor>(
          dyv.data(), std::vector<int64_t>{sc.N, sc.C_out, H_out, H_out},
          DataType::kFLOAT32, GetDevice());
      auto x = (dt == DataType::kFLOAT32)
                   ? xf
                   : std::make_shared<Tensor>(xf->To(dt));
      auto w = (dt == DataType::kFLOAT32)
                   ? wf
                   : std::make_shared<Tensor>(wf->To(dt));
      auto dy = (dt == DataType::kFLOAT32)
                    ? dyf
                    : std::make_shared<Tensor>(dyf->To(dt));
      x->set_requires_grad(true);
      w->set_requires_grad(true);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{2, 2},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [yf, dxf, dwf] = run_s2(DataType::kFLOAT32);
    auto [yb0, dxb0, dwb0] = run_s2(DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1] = run_s2(DataType::kBFLOAT16);
    expect_close(yf, yb0, 0.05f, sc.name);
    expect_close(dxf, dxb0, 0.05f, sc.name);
    expect_close(dwf, dwb0, 0.35f, sc.name);
    expect_close(yb0, yb1, 0.0f, sc.name);
    expect_close(dxb0, dxb1, 0.0f, sc.name);
    expect_close(dwb0, dwb1, 0.0f, sc.name);
  }
}

TEST_P(AutogradVisionTest, V25FusedWinogradS2AndPointwiseExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V25 CUDA kernels run on CUDA only.";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    ASSERT_NE(a, nullptr) << tag;
    ASSERT_NE(b, nullptr) << tag;
    auto ha = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto hb = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    ASSERT_EQ(ha.NumElements(), hb.NumElements()) << tag;
    const float *pa = static_cast<const float *>(ha.DataPtr());
    const float *pb = static_cast<const float *>(hb.DataPtr());
    float max_diff = 0.0f;
    double sum_diff = 0.0;
    int64_t worst_i = 0;
    for (int64_t i = 0; i < ha.NumElements(); ++i) {
      const float d = std::fabs(pa[i] - pb[i]);
      sum_diff += d;
      if (d > max_diff) {
        max_diff = d;
        worst_i = i;
      }
    }
    const double mean_diff =
        sum_diff / static_cast<double>(std::max<int64_t>(1, ha.NumElements()));
    EXPECT_LE(max_diff, tol)
        << tag << " max_diff=" << max_diff << " mean_diff=" << mean_diff
        << " worst_i=" << worst_i << " a=" << pa[worst_i]
        << " b=" << pb[worst_i];
  };

  auto check_mean = [&](const std::shared_ptr<Tensor> &a,
                        const std::shared_ptr<Tensor> &b, double mtol,
                        const char *tag) {
    ASSERT_NE(a, nullptr) << tag;
    ASSERT_NE(b, nullptr) << tag;
    auto ha = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto hb = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    ASSERT_EQ(ha.NumElements(), hb.NumElements()) << tag;
    const float *pa = static_cast<const float *>(ha.DataPtr());
    const float *pb = static_cast<const float *>(hb.DataPtr());
    double s = 0.0;
    for (int64_t i = 0; i < ha.NumElements(); ++i) {
      s += std::fabs(pa[i] - pb[i]);
    }
    EXPECT_LE(s / static_cast<double>(ha.NumElements()), mtol) << tag;
  };

  // 1) V25-2 (chunked 32x32 zero-slot-3 Winograd+BN_bwd) &
  //    V25-3 (single-pass pure-reg 8x8 N=192 Winograd+BN_bwd) vs FP32 ref.
  struct FusedBnConvCase {
    int64_t N, C, H;
    const char *name;
  };
  const std::vector<FusedBnConvCase> fused_cases = {
      {64, 64, 32, "v25_2_chunked_wino_bn_bwd_32x32"},
      {192, 64, 8, "v25_3_reg_wino_bn_bwd_8x8_n192"},
  };
  for (const auto &fc : fused_cases) {
    const size_t total = static_cast<size_t>(fc.N * fc.C * fc.H * fc.H);
    std::vector<float> xv(total), dyv(total),
        wv(static_cast<size_t>(fc.C * fc.C * 9));
    std::vector<float> gv(static_cast<size_t>(fc.C)),
        bv(static_cast<size_t>(fc.C));
    const float ws = 0.06f / std::sqrt(static_cast<float>(fc.C));
    for (size_t i = 0; i < total; ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.04f;
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 19) - 9) * 0.02f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 3) % 23) - 11) * ws;
    }
    for (int64_t c = 0; c < fc.C; ++c) {
      gv[c] = 0.85f + 0.005f * static_cast<float>(c % 11);
      bv[c] = -0.06f + 0.004f * static_cast<float>(c % 9);
    }

    auto run_fused = [&](bool use_fused) {
      auto make_t = [&](const std::vector<float> &v,
                        const std::vector<int64_t> &dims, DataType t_dt,
                        bool req_grad) {
        auto tf = std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32,
                                           GetDevice());
        auto t = (t_dt == DataType::kFLOAT32)
                     ? tf
                     : std::make_shared<Tensor>(tf->To(t_dt));
        t->set_requires_grad(req_grad);
        return t;
      };
      auto x = make_t(xv, {fc.N, fc.C, fc.H, fc.H}, DataType::kBFLOAT16, true);
      auto w = make_t(wv, {fc.C, fc.C, 3, 3}, DataType::kBFLOAT16, true);
      auto g = make_t(gv, {fc.C}, DataType::kFLOAT32, true);
      auto b = make_t(bv, {fc.C}, DataType::kFLOAT32, true);
      auto dy =
          make_t(dyv, {fc.N, fc.C, fc.H, fc.H}, DataType::kBFLOAT16, false);
      auto rm = std::make_shared<Tensor>(std::vector<int64_t>{fc.C},
                                         DataType::kFLOAT32, GetDevice());
      auto rv = std::make_shared<Tensor>(std::vector<int64_t>{fc.C},
                                         DataType::kFLOAT32, GetDevice());
      rm->Fill(0.0f);
      rv->Fill(1.0f);
      std::shared_ptr<Tensor> y;
      if (use_fused) {
        y = std::make_shared<autograd::FusedBatchNorm2dReLUConv3x3>(
                true, 0.1f, 1e-5f, rm, rv, nullptr)
                ->Apply({x, w, g, b})[0];
      } else {
        auto h = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm,
                                                         rv, nullptr, 1, false)
                     ->Apply({x, g, b})[0];
        y = std::make_shared<autograd::Conv2d>(
                std::pair<int64_t, int64_t>{1, 1},
                std::pair<int64_t, int64_t>{1, 1},
                std::pair<int64_t, int64_t>{1, 1}, 1)
                ->Apply({h, w})[0];
      }
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad(), g->grad(), b->grad()};
    };

    auto [yr, dxr, dwr, dgr, dbr] = run_fused(false);
    auto [yb0, dxb0, dwb0, dgb0, dbb0] = run_fused(true);
    auto [yb1, dxb1, dwb1, dgb1, dbb1] = run_fused(true);
    check_mean(yr, yb0, 2e-3, fc.name);
    check_mean(dxr, dxb0, 2e-3, fc.name);
    check_mean(dwr, dwb0, 5e-2, fc.name);
    check_mean(dgr, dgb0, 5e-2, fc.name);
    check_mean(dbr, dbb0, 5e-2, fc.name);
    expect_close(yb0, yb1, 0.0f, fc.name);
    expect_close(dxb0, dxb1, 0.0f, fc.name);
    expect_close(dwb0, dwb1, 0.0f, fc.name);
    expect_close(dgb0, dgb1, 0.0f, fc.name);
    expect_close(dbb0, dbb1, 0.0f, fc.name);
  }

  // 2) V25-4: Direct 3x3 Stride-2 Pad-1 deterministic ConvBnStats (H_out>=16).
  {
    const int64_t N = 64, C_in = 64, C_out = 128, H_in = 32, H_out = 16;
    std::vector<float> xv(static_cast<size_t>(N * C_in * H_in * H_in));
    std::vector<float> wv(static_cast<size_t>(C_out * C_in * 9));
    std::vector<float> dyv(static_cast<size_t>(N * C_out * H_out * H_out));
    std::vector<float> gv(static_cast<size_t>(C_out)),
        bv(static_cast<size_t>(C_out));
    const float ws = 0.08f / std::sqrt(static_cast<float>(C_in * 9));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 5) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 7) % 29) - 14) * ws;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 3) % 19) - 9) * 0.02f;
    }
    for (int64_t c = 0; c < C_out; ++c) {
      gv[c] = 0.9f + 0.003f * static_cast<float>(c % 13);
      bv[c] = -0.04f + 0.002f * static_cast<float>(c % 11);
    }

    auto run_s2_bn = [&](bool fused_stats) {
      auto make_bf = [&](const std::vector<float> &v,
                         const std::vector<int64_t> &dims, DataType dt,
                         bool req_grad) {
        auto tf = std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32,
                                           GetDevice());
        auto t = (dt == DataType::kFLOAT32)
                     ? tf
                     : std::make_shared<Tensor>(tf->To(dt));
        t->set_requires_grad(req_grad);
        return t;
      };
      auto x = make_bf(xv, {N, C_in, H_in, H_in}, DataType::kBFLOAT16, true);
      auto w = make_bf(wv, {C_out, C_in, 3, 3}, DataType::kBFLOAT16, true);
      auto g = make_bf(gv, {C_out}, DataType::kFLOAT32, true);
      auto b = make_bf(bv, {C_out}, DataType::kFLOAT32, true);
      auto dy =
          make_bf(dyv, {N, C_out, H_out, H_out}, DataType::kBFLOAT16, false);
      auto rm = std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                         DataType::kFLOAT32, GetDevice());
      auto rv = std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                         DataType::kFLOAT32, GetDevice());
      rm->Fill(0.0f);
      rv->Fill(1.0f);
      std::shared_ptr<Tensor> h, pm, pi;
      if (fused_stats) {
        auto c = std::make_shared<autograd::Conv2d>(
            std::pair<int64_t, int64_t>{2, 2},
            std::pair<int64_t, int64_t>{1, 1},
            std::pair<int64_t, int64_t>{1, 1}, 1, rm, rv, nullptr, 0.1f, 1e-5f,
            true);
        h = c->Apply({x, w})[0];
        std::tie(pm, pi) = c->TakeFusedBnStats();
        h = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm, rv,
                                                    nullptr, 0, false, pm, pi)
                ->Apply({h, g, b})[0];
      } else {
        h = std::make_shared<autograd::Conv2d>(
                std::pair<int64_t, int64_t>{2, 2},
                std::pair<int64_t, int64_t>{1, 1},
                std::pair<int64_t, int64_t>{1, 1}, 1)
                ->Apply({x, w})[0];
        h = std::make_shared<autograd::BatchNorm2d>(true, 0.1f, 1e-5f, rm, rv,
                                                    nullptr, 0, false)
                ->Apply({h, g, b})[0];
      }
      h->Backward(dy);
      return std::tuple{h, rm, rv, x->grad(), w->grad()};
    };

    auto [yr, rmr, rvr, dxr, dwr] = run_s2_bn(false);
    auto [y0, rm0, rv0, dx0, dw0] = run_s2_bn(true);
    auto [y1, rm1, rv1, dx1, dw1] = run_s2_bn(true);
    expect_close(rmr, rm0, 1e-4f, "v25_4_s2_bn_rm");
    expect_close(rvr, rv0, 1e-4f, "v25_4_s2_bn_rv");
    check_mean(yr, y0, 1e-3, "v25_4_s2_bn_y");
    check_mean(dxr, dx0, 1e-3, "v25_4_s2_bn_dx");
    check_mean(dwr, dw0, 5e-2, "v25_4_s2_bn_dw");
    expect_close(y0, y1, 0.0f, "v25_4_s2_bn_det_y");
    expect_close(dx0, dx1, 0.0f, "v25_4_s2_bn_det_dx");
    expect_close(dw0, dw1, 0.0f, "v25_4_s2_bn_det_dw");
  }

  // 3) V25-1 (layer2 128x128 Winograd <32,2>) & V25-5 (MultiImg<64,128>
  //    STAGES=2 N<=128 low-CTA) exact parity.
  struct ConvExactCase {
    int64_t N, C_in, C_out, H, k, pad;
    const char *name;
  };
  const std::vector<ConvExactCase> conv_cases = {
      {32, 128, 128, 16, 3, 1, "v25_1_wino_l2_bk32_s2"},
      {128, 64, 384, 8, 1, 0, "v25_5_mv2_mult64x128_s2"},
  };
  for (const auto &cc : conv_cases) {
    std::vector<float> xv(static_cast<size_t>(cc.N * cc.C_in * cc.H * cc.H));
    std::vector<float> wv(
        static_cast<size_t>(cc.C_out * cc.C_in * cc.k * cc.k));
    std::vector<float> dyv(static_cast<size_t>(cc.N * cc.C_out * cc.H * cc.H));
    const float ws =
        0.08f / std::sqrt(static_cast<float>(cc.C_in * cc.k * cc.k));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 5) % 27) - 13) * ws;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 9) % 19) - 9) * 0.02f;
    }

    auto run_conv = [&](DataType dt) {
      auto make_t = [&](const std::vector<float> &v,
                        const std::vector<int64_t> &dims, bool req_grad) {
        auto tf = std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32,
                                           GetDevice());
        auto t = (dt == DataType::kFLOAT32)
                     ? tf
                     : std::make_shared<Tensor>(tf->To(dt));
        t->set_requires_grad(req_grad);
        return t;
      };
      auto x = make_t(xv, {cc.N, cc.C_in, cc.H, cc.H}, true);
      auto w = make_t(wv, {cc.C_out, cc.C_in, cc.k, cc.k}, true);
      auto dy = make_t(dyv, {cc.N, cc.C_out, cc.H, cc.H}, false);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{cc.pad, cc.pad},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [yf, dxf, dwf] = run_conv(DataType::kFLOAT32);
    auto [yb0, dxb0, dwb0] = run_conv(DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1] = run_conv(DataType::kBFLOAT16);
    check_mean(yf, yb0, 5e-3, cc.name);
    check_mean(dxf, dxb0, 5e-3, cc.name);
    check_mean(dwf, dwb0, 0.25, cc.name);
    expect_close(yb0, yb1, 0.0f, cc.name);
    expect_close(dxb0, dxb1, 0.0f, cc.name);
    expect_close(dwb0, dwb1, 0.0f, cc.name);
  }
}

TEST_P(AutogradVisionTest, V26PackedReg4x4Reg8x8AndWinogradExact) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "V26 CUDA kernels run on CUDA only.";
  }

  auto expect_close = [&](const std::shared_ptr<Tensor> &a,
                          const std::shared_ptr<Tensor> &b, float tol,
                          const char *tag) {
    ASSERT_NE(a, nullptr) << tag;
    ASSERT_NE(b, nullptr) << tag;
    auto ha = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto hb = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    ASSERT_EQ(ha.NumElements(), hb.NumElements()) << tag;
    const float *pa = static_cast<const float *>(ha.DataPtr());
    const float *pb = static_cast<const float *>(hb.DataPtr());
    float max_diff = 0.0f;
    double sum_diff = 0.0;
    int64_t worst_i = 0;
    for (int64_t i = 0; i < ha.NumElements(); ++i) {
      const float d = std::fabs(pa[i] - pb[i]);
      sum_diff += d;
      if (d > max_diff) {
        max_diff = d;
        worst_i = i;
      }
    }
    const double mean_diff =
        sum_diff / static_cast<double>(std::max<int64_t>(1, ha.NumElements()));
    EXPECT_LE(max_diff, tol)
        << tag << " max_diff=" << max_diff << " mean_diff=" << mean_diff
        << " worst_i=" << worst_i << " a=" << pa[worst_i]
        << " b=" << pb[worst_i];
  };

  auto check_mean = [&](const std::shared_ptr<Tensor> &a,
                        const std::shared_ptr<Tensor> &b, double mtol,
                        const char *tag) {
    ASSERT_NE(a, nullptr) << tag;
    ASSERT_NE(b, nullptr) << tag;
    auto ha = (a->Dtype() == DataType::kFLOAT32)
                  ? a->To(Device())
                  : a->To(DataType::kFLOAT32).To(Device());
    auto hb = (b->Dtype() == DataType::kFLOAT32)
                  ? b->To(Device())
                  : b->To(DataType::kFLOAT32).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    ASSERT_EQ(ha.NumElements(), hb.NumElements()) << tag;
    const float *pa = static_cast<const float *>(ha.DataPtr());
    const float *pb = static_cast<const float *>(hb.DataPtr());
    double s = 0.0;
    for (int64_t i = 0; i < ha.NumElements(); ++i) {
      s += std::fabs(pa[i] - pb[i]);
    }
    EXPECT_LE(s / static_cast<double>(ha.NumElements()), mtol) << tag;
  };

  // 1) V26-1 (Reg4x4BackwardPackBf16 N=128 & N=256),
  //    V26-2 (S2P1SinglePassForward<16, MinBlocks=4> C=144 N=64),
  //    V26-3 (512-thread Reg8x8Forward512 S1 & S2 N=256) vs CPU FP32 ref
  //    plus 2-run bit-exact determinism.
  struct DwBnV26Case {
    int64_t N;
    int64_t C;
    int64_t H;
    int64_t stride;
    DataType w_dt;
    const char *name;
  };
  const std::vector<DwBnV26Case> dw_cases = {
      {128, 32, 4, 1, DataType::kBFLOAT16, "v26_1_reg4x4_pack_n128_wbf16"},
      {256, 32, 4, 1, DataType::kBFLOAT16, "v26_1_reg4x4_pack_n256_wbf16"},
      {256, 32, 4, 1, DataType::kFLOAT32, "v26_1_reg4x4_pack_n256_wfp32"},
      {64, 144, 16, 2, DataType::kBFLOAT16, "v26_2_s2_16x16_lb4_wbf16"},
      {256, 32, 8, 1, DataType::kBFLOAT16, "v26_3_reg8x8_s1_fwd512_n256"},
      {256, 32, 8, 2, DataType::kBFLOAT16, "v26_3_reg8x8_s2_fwd512_n256"},
  };
  for (const auto &tc : dw_cases) {
    const int64_t Ho = (tc.stride == 1) ? tc.H : (tc.H / 2);
    std::vector<float> xv(static_cast<size_t>(tc.N * tc.C * tc.H * tc.H));
    std::vector<float> dyv(static_cast<size_t>(tc.N * tc.C * Ho * Ho));
    std::vector<float> dwv(static_cast<size_t>(tc.C * 9));
    std::vector<float> w1v(static_cast<size_t>(tc.C)),
        b1v(static_cast<size_t>(tc.C)), w2v(static_cast<size_t>(tc.C)),
        b2v(static_cast<size_t>(tc.C)), rm1v(static_cast<size_t>(tc.C)),
        rv1v(static_cast<size_t>(tc.C)), rm2v(static_cast<size_t>(tc.C)),
        rv2v(static_cast<size_t>(tc.C));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 13 + 7) % 29) - 14) * 0.04f;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 5) % 19) - 9) * 0.02f;
    }
    for (size_t i = 0; i < dwv.size(); ++i) {
      dwv[i] =
          static_cast<float>((static_cast<int>(i * 17 + 3) % 23) - 11) * 0.05f;
    }
    for (int64_t c = 0; c < tc.C; ++c) {
      w1v[c] = 0.85f + 0.004f * static_cast<float>(c % 11);
      b1v[c] = -0.05f + 0.003f * static_cast<float>(c % 9);
      w2v[c] = 0.90f + 0.003f * static_cast<float>(c % 13);
      b2v[c] = 0.03f - 0.002f * static_cast<float>(c % 7);
      rm1v[c] = 0.02f * static_cast<float>((c % 5) - 2);
      rv1v[c] = 0.9f + 0.02f * static_cast<float>(c % 7);
      rm2v[c] = -0.01f * static_cast<float>((c % 5) - 2);
      rv2v[c] = 1.0f + 0.02f * static_cast<float>(c % 5);
    }

    auto run_dwb = [&](Device dev, DataType x_dt, DataType w_dt) {
      auto make_t = [&](const std::vector<float> &v,
                        const std::vector<int64_t> &dims, DataType dt,
                        bool req_grad) {
        auto tf =
            std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32, dev);
        auto t = (dt == DataType::kFLOAT32)
                     ? tf
                     : std::make_shared<Tensor>(tf->To(dt));
        t->set_requires_grad(req_grad);
        return t;
      };
      auto x = make_t(xv, {tc.N, tc.C, tc.H, tc.H}, x_dt, true);
      auto dw = make_t(dwv, {tc.C, 1, 3, 3}, w_dt, true);
      auto w1 = make_t(w1v, {tc.C}, w_dt, true);
      auto b1 = make_t(b1v, {tc.C}, w_dt, true);
      auto w2 = make_t(w2v, {tc.C}, w_dt, true);
      auto b2 = make_t(b2v, {tc.C}, w_dt, true);
      auto rm1 = make_t(rm1v, {tc.C}, DataType::kFLOAT32, false);
      auto rv1 = make_t(rv1v, {tc.C}, DataType::kFLOAT32, false);
      auto rm2 = make_t(rm2v, {tc.C}, DataType::kFLOAT32, false);
      auto rv2 = make_t(rv2v, {tc.C}, DataType::kFLOAT32, false);
      auto dy = make_t(dyv, {tc.N, tc.C, Ho, Ho}, x_dt, false);
      auto y = std::make_shared<
                   autograd::FusedBatchNorm2dActDepthwiseConv3x3BatchNorm2d>(
                   tc.stride, true, 0.1f, 1e-5f, rm1, rv1, nullptr, 2, true,
                   0.1f, 1e-5f, rm2, rv2, nullptr, 2, true)
                   ->Apply({x, dw, w1, b1, w2, b2})[0];
      y->Backward(dy);
      return std::tuple{y,          rm1,        rv1,        rm2,
                        rv2,        x->grad(),  dw->grad(), w1->grad(),
                        b1->grad(), w2->grad(), b2->grad()};
    };

    auto [yc, rm1c, rv1c, rm2c, rv2c, dxc, ddwc, dw1c, db1c, dw2c, db2c] =
        run_dwb(Device(), DataType::kFLOAT32, DataType::kFLOAT32);
    auto [y0, rm10, rv10, rm20, rv20, dx0, ddw0, dw10, db10, dw20, db20] =
        run_dwb(GetDevice(), DataType::kBFLOAT16, tc.w_dt);
    auto [y1, rm11, rv11, rm21, rv21, dx1, ddw1, dw11, db11, dw21, db21] =
        run_dwb(GetDevice(), DataType::kBFLOAT16, tc.w_dt);

    check_mean(yc, y0, 1e-2, tc.name);
    check_mean(rm1c, rm10, 2e-3, tc.name);
    check_mean(rv1c, rv10, 5e-3, tc.name);
    check_mean(rm2c, rm20, 5e-3, tc.name);
    check_mean(rv2c, rv20, 1e-2, tc.name);
    check_mean(dxc, dx0, 1e-2, tc.name);
    check_mean(ddwc, ddw0, 5e-1, tc.name);
    check_mean(dw1c, dw10, 5e-1, tc.name);
    check_mean(db1c, db10, 5e-1, tc.name);
    check_mean(dw2c, dw20, 5e-1, tc.name);
    check_mean(db2c, db20, 5e-1, tc.name);

    expect_close(y0, y1, 0.0f, tc.name);
    expect_close(rm10, rm11, 0.0f, tc.name);
    expect_close(rv10, rv11, 0.0f, tc.name);
    expect_close(rm20, rm21, 0.0f, tc.name);
    expect_close(rv20, rv21, 0.0f, tc.name);
    expect_close(dx0, dx1, 0.0f, tc.name);
    expect_close(ddw0, ddw1, 0.0f, tc.name);
    expect_close(dw10, dw11, 0.0f, tc.name);
    expect_close(db10, db11, 0.0f, tc.name);
    expect_close(dw20, dw21, 0.0f, tc.name);
    expect_close(db20, db21, 0.0f, tc.name);
  }

  // 2) V26-4 (WinogradBatchedFwdDx64x64<3> M=512 K=512 N>=256),
  //    V26-5 (WinogradBatchedDw<32,32,64,3> layer1) +
  //    V26-6A (WinogradF4x3DualGradOutputTransformSharedLb4Bf16),
  //    V26-6B (DirectConv3x3S2P1BwdInput<3>),
  //    V26-7 (WinogradBatchedFwdDxLb3Bf16<32,2> on sm_120).
  struct ConvV26Case {
    int64_t N;
    int64_t C_in;
    int64_t C_out;
    int64_t H;
    int64_t stride;
    const char *name;
  };
  const std::vector<ConvV26Case> conv_cases = {
      {16, 64, 64, 32, 1, "v26_5_6a_wino_l1_dw32x32_dualdy_lb4"},
      {256, 512, 512, 4, 1, "v26_4_wino_l4_fwddx_64x64_s3"},
      {32, 128, 128, 16, 1, "v26_7_wino_l2_fwddx_lb3"},
      {32, 64, 128, 32, 2, "v26_6b_direct_s2_bwd_input_lb3"},
  };
  for (const auto &cc : conv_cases) {
    const int64_t Ho = (cc.stride == 1) ? cc.H : (cc.H / 2);
    std::vector<float> xv(static_cast<size_t>(cc.N * cc.C_in * cc.H * cc.H));
    std::vector<float> wv(static_cast<size_t>(cc.C_out * cc.C_in * 9));
    std::vector<float> dyv(static_cast<size_t>(cc.N * cc.C_out * Ho * Ho));
    const float ws = 0.08f / std::sqrt(static_cast<float>(cc.C_in * 9));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] =
          static_cast<float>((static_cast<int>(i * 11 + 3) % 23) - 11) * 0.03f;
    }
    for (size_t i = 0; i < wv.size(); ++i) {
      wv[i] = static_cast<float>((static_cast<int>(i * 17 + 5) % 27) - 13) * ws;
    }
    for (size_t i = 0; i < dyv.size(); ++i) {
      dyv[i] =
          static_cast<float>((static_cast<int>(i * 7 + 9) % 19) - 9) * 0.02f;
    }

    auto run_conv = [&](DataType dt) {
      auto make_t = [&](const std::vector<float> &v,
                        const std::vector<int64_t> &dims, bool req_grad) {
        auto tf = std::make_shared<Tensor>(v.data(), dims, DataType::kFLOAT32,
                                           GetDevice());
        auto t = (dt == DataType::kFLOAT32)
                     ? tf
                     : std::make_shared<Tensor>(tf->To(dt));
        t->set_requires_grad(req_grad);
        return t;
      };
      auto x = make_t(xv, {cc.N, cc.C_in, cc.H, cc.H}, true);
      auto w = make_t(wv, {cc.C_out, cc.C_in, 3, 3}, true);
      auto dy = make_t(dyv, {cc.N, cc.C_out, Ho, Ho}, false);
      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{cc.stride, cc.stride},
                   std::pair<int64_t, int64_t>{1, 1},
                   std::pair<int64_t, int64_t>{1, 1}, 1)
                   ->Apply({x, w})[0];
      y->Backward(dy);
      return std::tuple{y, x->grad(), w->grad()};
    };

    auto [yf, dxf, dwf] = run_conv(DataType::kFLOAT32);
    auto [yb0, dxb0, dwb0] = run_conv(DataType::kBFLOAT16);
    auto [yb1, dxb1, dwb1] = run_conv(DataType::kBFLOAT16);
    check_mean(yf, yb0, 5e-3, cc.name);
    check_mean(dxf, dxb0, 5e-3, cc.name);
    check_mean(dwf, dwb0, 0.25, cc.name);
    expect_close(yb0, yb1, 0.0f, cc.name);
    expect_close(dxb0, dxb1, 0.0f, cc.name);
    expect_close(dwb0, dwb1, 0.0f, cc.name);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradVisionTest);
