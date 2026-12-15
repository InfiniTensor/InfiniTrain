#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/optimizer.h"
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

int64_t ReadScalarInt64(const std::shared_ptr<Tensor> &tensor) {
  Tensor cpu = tensor->To(Device());
  core::GetDeviceGuardImpl(tensor->GetDevice().type())
      ->SynchronizeDevice(tensor->GetDevice());
  return *static_cast<const int64_t *>(cpu.DataPtr());
}

float DotProduct(const std::vector<float> &a, const std::vector<float> &b) {
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return static_cast<float>(sum);
}

}  // namespace

class AutogradBatchNorm2dTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradBatchNorm2dTest, TrainEvalForwardRunningStatsAndTracker) {
  // Shape [N=2, C=2, H=2, W=2], M = N * H * W = 8 per channel.
  // Ch0: {1..8} -> mean = 4.5, biased var = 5.25, unbiased var = 6.0
  // Ch1: {-2,-2,0,0,2,2,4,4} -> mean = 1.0, biased var = 5.0,
  //                             unbiased var = 40/7
  const std::vector<int64_t> dims{2, 2, 2, 2};
  const std::vector<float> x_vals{
      1.0f, 2.0f, 3.0f, 4.0f, -2.0f, -2.0f, 0.0f, 0.0f,
      5.0f, 6.0f, 7.0f, 8.0f, 2.0f,  2.0f,  4.0f, 4.0f,
  };
  constexpr float kEps = 1e-5f;
  constexpr float kMomentum = 0.1f;

  nn::BatchNorm2d bn(/*num_features=*/2, kEps, kMomentum, /*affine=*/true,
                     /*track_running_stats=*/true, GetDevice());
  EXPECT_TRUE(bn.is_training());
  EXPECT_EQ(ReadScalarInt64(bn.buffer("num_batches_tracked")), 0);

  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  auto y_train = bn({x})[0];

  std::vector<float> expected_train(16);
  const float mean[2] = {4.5f, 1.0f};
  const float invstd[2] = {1.0f / std::sqrt(5.25f + kEps),
                           1.0f / std::sqrt(5.0f + kEps)};
  for (int ni = 0; ni < 2; ++ni) {
    for (int ch = 0; ch < 2; ++ch) {
      for (int s = 0; s < 4; ++s) {
        const int idx = (ni * 2 + ch) * 4 + s;
        expected_train[idx] = (x_vals[idx] - mean[ch]) * invstd[ch];
      }
    }
  }
  test::ExpectTensorNear(y_train, expected_train, 1e-5f);

  const float exp_rm0 = 0.1f * 4.5f;
  const float exp_rm1 = 0.1f * 1.0f;
  const float exp_rv0 = 0.9f * 1.0f + 0.1f * 6.0f;
  const float exp_rv1 = 0.9f * 1.0f + 0.1f * (40.0f / 7.0f);
  test::ExpectTensorNear(bn.buffer("running_mean"), {exp_rm0, exp_rm1}, 1e-5f);
  test::ExpectTensorNear(bn.buffer("running_var"), {exp_rv0, exp_rv1}, 1e-5f);
  EXPECT_EQ(ReadScalarInt64(bn.buffer("num_batches_tracked")), 1);

  // Switch to eval mode: must use running stats and never mutate buffers.
  bn.Eval();
  EXPECT_FALSE(bn.is_training());
  auto y_eval = bn({x})[0];

  std::vector<float> expected_eval(16);
  const float eval_mean[2] = {exp_rm0, exp_rm1};
  const float eval_invstd[2] = {1.0f / std::sqrt(exp_rv0 + kEps),
                                1.0f / std::sqrt(exp_rv1 + kEps)};
  for (int ni = 0; ni < 2; ++ni) {
    for (int ch = 0; ch < 2; ++ch) {
      for (int s = 0; s < 4; ++s) {
        const int idx = (ni * 2 + ch) * 4 + s;
        expected_eval[idx] = (x_vals[idx] - eval_mean[ch]) * eval_invstd[ch];
      }
    }
  }
  test::ExpectTensorNear(y_eval, expected_eval, 1e-5f);
  test::ExpectTensorNear(bn.buffer("running_mean"), {exp_rm0, exp_rm1}, 1e-6f);
  test::ExpectTensorNear(bn.buffer("running_var"), {exp_rv0, exp_rv1}, 1e-6f);
  EXPECT_EQ(ReadScalarInt64(bn.buffer("num_batches_tracked")), 1);
}

TEST_P(AutogradBatchNorm2dTest, CpuPreservesEpsilonUntilInverseStdDev) {
  if (!GetDevice().IsCPU()) {
    GTEST_SKIP() << "CPU inverse standard deviation";
  }
  constexpr float kValue = 5e-6f;
  const std::vector<float> values{-kValue, kValue};
  const std::vector<int64_t> dims{1, 1, 1, 2};
  auto x = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  for (double eps : {1e-5, static_cast<double>(1e-5f), 0.125}) {
    nn::BatchNorm2d bn(1, eps, 0.1f, true, true, GetDevice());
    const float inv =
        static_cast<float>(1.0 / std::sqrt(kValue * kValue + eps));
    const auto y = ToHostVector(bn({x})[0]);
    ASSERT_EQ(y.size(), 2U);
    EXPECT_EQ(y[0], -kValue * inv);
    EXPECT_EQ(y[1], kValue * inv);
  }
}

TEST_P(AutogradBatchNorm2dTest, CpuCentersAdjacentFloatsBeforeRounding) {
  if (!GetDevice().IsCPU()) {
    GTEST_SKIP() << "CPU statistics precision";
  }
  // The midpoint is exactly halfway between adjacent FP32 values.
  const std::vector<int64_t> dims{1, 1, 1, 2};
  const std::vector<float> values{1048576.0f, 1048576.125f};
  const std::vector<float> upstream{-1.0f, 1.0f};
  constexpr float kEps = 1e-5f;
  constexpr double kHalfGap = 0.0625;
  const double inv = 1.0 / std::sqrt(kHalfGap * kHalfGap + kEps);
  const float magnitude = static_cast<float>(kHalfGap * inv);
  const float grad = static_cast<float>(kEps * inv * inv * inv);
  for (int act :
       {nn::BatchNorm2d::kActivationNone, nn::BatchNorm2d::kActivationReLU6}) {
    nn::BatchNorm2d bn(1, kEps, 0.1f, true, true, GetDevice(), act);
    auto x = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                      GetDevice())
                 ->RequiresGrad();
    auto y = bn({x})[0];
    const bool fused = act != nn::BatchNorm2d::kActivationNone;
    test::ExpectTensorNear(y, {fused ? 0.0f : -magnitude, magnitude}, 1e-6f);
    auto dy = std::make_shared<Tensor>(upstream.data(), dims,
                                       DataType::kFLOAT32, GetDevice());
    y->Backward(dy);
    const float dx = fused ? grad * 0.5f : grad;
    test::ExpectTensorNear(x->grad(), {-dx, dx}, 1e-6f);
  }
}

TEST_P(AutogradBatchNorm2dTest, TrainAndEvalBackwardFiniteDifference) {
  const std::vector<int64_t> dims{2, 3, 2, 2};
  std::mt19937 gen(2026);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  std::vector<float> x_vals(24);
  std::vector<float> dy_vals(24);
  for (size_t i = 0; i < 24; ++i) {
    x_vals[i] = dist(gen);
    dy_vals[i] = dist(gen);
  }
  const std::vector<float> w_vals{1.2f, -0.7f, 0.5f};
  const std::vector<float> b_vals{0.3f, -0.2f, 0.8f};
  constexpr float kEps = 1e-5f;

  // Train-mode backward check.
  {
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice())
                 ->RequiresGrad();
    auto w = std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{3},
                                      DataType::kFLOAT32, GetDevice())
                 ->RequiresGrad();
    auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{3},
                                      DataType::kFLOAT32, GetDevice())
                 ->RequiresGrad();
    auto dy = std::make_shared<Tensor>(dy_vals.data(), dims, DataType::kFLOAT32,
                                       GetDevice());

    auto fn = std::make_shared<autograd::BatchNorm2d>(
        /*running_mean=*/nullptr, /*running_var=*/nullptr,
        /*num_batches_tracked=*/nullptr, /*training=*/true,
        /*track_running_stats=*/false, /*momentum=*/0.1f, kEps);
    auto outs = fn->Apply({x, w, b});
    ASSERT_EQ(outs.size(), 3U);
    EXPECT_FALSE(outs[1]->requires_grad());
    EXPECT_FALSE(outs[2]->requires_grad());

    outs[0]->Backward(dy);
    const auto dx_analytic = ToHostVector(x->grad());
    const auto dw_analytic = ToHostVector(w->grad());
    const auto db_analytic = ToHostVector(b->grad());

    auto eval_loss = [&](const std::vector<float> &xv,
                         const std::vector<float> &wv,
                         const std::vector<float> &bv) {
      auto xt = std::make_shared<Tensor>(xv.data(), dims, DataType::kFLOAT32,
                                         GetDevice());
      auto wt = std::make_shared<Tensor>(wv.data(), std::vector<int64_t>{3},
                                         DataType::kFLOAT32, GetDevice());
      auto bt = std::make_shared<Tensor>(bv.data(), std::vector<int64_t>{3},
                                         DataType::kFLOAT32, GetDevice());
      auto probe = std::make_shared<autograd::BatchNorm2d>(
          nullptr, nullptr, nullptr, true, false, 0.1f, kEps);
      return DotProduct(ToHostVector(probe->Apply({xt, wt, bt})[0]), dy_vals);
    };

    constexpr float kDelta = 1e-3f;
    for (size_t i = 0; i < x_vals.size(); ++i) {
      auto xp = x_vals;
      auto xm = x_vals;
      xp[i] += kDelta;
      xm[i] -= kDelta;
      const float num_dx =
          (eval_loss(xp, w_vals, b_vals) - eval_loss(xm, w_vals, b_vals)) /
          (2.0f * kDelta);
      EXPECT_NEAR(dx_analytic[i], num_dx, 3e-3f) << "train dx index " << i;
    }
    for (size_t c = 0; c < w_vals.size(); ++c) {
      auto wp = w_vals;
      auto wm = w_vals;
      wp[c] += kDelta;
      wm[c] -= kDelta;
      const float num_dw =
          (eval_loss(x_vals, wp, b_vals) - eval_loss(x_vals, wm, b_vals)) /
          (2.0f * kDelta);
      EXPECT_NEAR(dw_analytic[c], num_dw, 3e-3f) << "train dw ch " << c;

      auto bp = b_vals;
      auto bm = b_vals;
      bp[c] += kDelta;
      bm[c] -= kDelta;
      const float num_db =
          (eval_loss(x_vals, w_vals, bp) - eval_loss(x_vals, w_vals, bm)) /
          (2.0f * kDelta);
      EXPECT_NEAR(db_analytic[c], num_db, 3e-3f) << "train db ch " << c;
    }
  }

  // Eval-mode backward check with fixed running stats.
  {
    const std::vector<float> rm_vals{0.1f, -0.4f, 0.25f};
    const std::vector<float> rv_vals{0.8f, 1.5f, 0.6f};
    auto rm = std::make_shared<Tensor>(rm_vals.data(), std::vector<int64_t>{3},
                                       DataType::kFLOAT32, GetDevice());
    auto rv = std::make_shared<Tensor>(rv_vals.data(), std::vector<int64_t>{3},
                                       DataType::kFLOAT32, GetDevice());
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice())
                 ->RequiresGrad();
    auto w = std::make_shared<Tensor>(w_vals.data(), std::vector<int64_t>{3},
                                      DataType::kFLOAT32, GetDevice())
                 ->RequiresGrad();
    auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{3},
                                      DataType::kFLOAT32, GetDevice())
                 ->RequiresGrad();
    auto dy = std::make_shared<Tensor>(dy_vals.data(), dims, DataType::kFLOAT32,
                                       GetDevice());

    auto fn = std::make_shared<autograd::BatchNorm2d>(
        rm, rv, /*num_batches_tracked=*/nullptr, /*training=*/false,
        /*track_running_stats=*/true, /*momentum=*/0.1f, kEps);
    auto out = fn->Apply({x, w, b})[0];
    out->Backward(dy);

    std::vector<float> expected_dx(24);
    std::vector<float> expected_dw(3, 0.0f);
    std::vector<float> expected_db(3, 0.0f);
    for (int ni = 0; ni < 2; ++ni) {
      for (int ch = 0; ch < 3; ++ch) {
        const float invstd = 1.0f / std::sqrt(rv_vals[ch] + kEps);
        for (int s = 0; s < 4; ++s) {
          const int idx = (ni * 3 + ch) * 4 + s;
          expected_dx[idx] = dy_vals[idx] * w_vals[ch] * invstd;
          expected_dw[ch] +=
              dy_vals[idx] * (x_vals[idx] - rm_vals[ch]) * invstd;
          expected_db[ch] += dy_vals[idx];
        }
      }
    }
    test::ExpectTensorNear(x->grad(), expected_dx, 1e-5f);
    test::ExpectTensorNear(w->grad(), expected_dw, 1e-5f);
    test::ExpectTensorNear(b->grad(), expected_db, 1e-5f);
  }
}

TEST_P(AutogradBatchNorm2dTest, NonAffineAndSgdExcludesBuffers) {
  // Non-affine BatchNorm2d has zero parameters and 3 buffers.
  auto bn_no_affine = std::make_shared<nn::BatchNorm2d>(
      /*num_features=*/3, 1e-5f, 0.1f,
      /*affine=*/false, /*track_running_stats=*/true, GetDevice());
  EXPECT_EQ(bn_no_affine->Parameters().size(), 0U);
  EXPECT_EQ(bn_no_affine->NamedBuffers().size(), 3U);

  const std::vector<int64_t> dims{2, 3, 2, 2};
  std::vector<float> x_vals(24);
  for (size_t i = 0; i < 24; ++i) {
    x_vals[i] = static_cast<float>(i) * 0.25f - 2.0f;
  }
  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice())
               ->RequiresGrad();
  auto y = (*bn_no_affine)({x})[0];
  auto dy = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  dy->Fill(1.0f);
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);

  // Affine BatchNorm2d + SGD: optimizer must update weight/bias only, never
  // buffers.
  auto bn_affine = std::make_shared<nn::BatchNorm2d>(
      /*num_features=*/3, 1e-5f, 0.1f, /*affine=*/true,
      /*track_running_stats=*/true, GetDevice());
  optimizers::SGD opt(bn_affine->NamedParameters(), /*learning_rate=*/0.1f,
                      /*momentum=*/0.9f, /*weight_decay=*/1e-4f);
  auto x2 = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  auto y2 = (*bn_affine)({x2})[0];
  const auto rm_before_step = ToHostVector(bn_affine->buffer("running_mean"));
  const auto rv_before_step = ToHostVector(bn_affine->buffer("running_var"));
  const auto w_before_step = ToHostVector(bn_affine->parameter("weight"));

  std::vector<float> dy2_vals(24);
  for (size_t i = 0; i < 24; ++i) {
    dy2_vals[i] = static_cast<float>((i % 5) - 2) * 0.5f;
  }
  auto dy2 = std::make_shared<Tensor>(dy2_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
  y2->Backward(dy2);
  opt.Step();

  // Buffers remain untouched by SGD::Step.
  test::ExpectTensorFloatEqual(bn_affine->buffer("running_mean"),
                               rm_before_step);
  test::ExpectTensorFloatEqual(bn_affine->buffer("running_var"),
                               rv_before_step);
  // Weight changed after SGD::Step.
  const auto w_after_step = ToHostVector(bn_affine->parameter("weight"));
  bool weight_changed = false;
  for (size_t i = 0; i < w_before_step.size(); ++i) {
    if (std::fabs(w_after_step[i] - w_before_step[i]) > 1e-6f) {
      weight_changed = true;
    }
  }
  EXPECT_TRUE(weight_changed);
}

TEST_P(AutogradBatchNorm2dTest, AutocastPreservesActivationDtypeWithFp32Stats) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 3, 3},
                                    DataType::kBFLOAT16, GetDevice(), true);
  x->Fill(1.5f);
  nn::BatchNorm2d bn(4, 1e-5f, 0.1f, true, true, GetDevice());

  AutocastGuard autocast_guard(GetDevice().type(), DataType::kBFLOAT16);
  auto y = bn({x})[0];
  EXPECT_EQ(y->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(bn.buffer("running_mean")->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(bn.buffer("running_var")->Dtype(), DataType::kFLOAT32);

  auto dy =
      std::make_shared<Tensor>(y->Dims(), DataType::kBFLOAT16, GetDevice());
  dy->Fill(0.5f);
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_NE(bn.parameter("weight")->grad(), nullptr);
  ASSERT_NE(bn.parameter("bias")->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(bn.parameter("weight")->grad()->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(bn.parameter("bias")->grad()->Dtype(), DataType::kFLOAT32);
}

TEST_P(AutogradBatchNorm2dTest, LargeSplitNReductionMatchesReference) {
  // Forces Split-N multi-block Welford path on CUDA (C=8, N=64, H=W=16 ->
  // M=16384 per channel) and checks forward/backward accuracy + shifted input.
  const int64_t n = 64;
  const int64_t c = 8;
  const int64_t h = 16;
  const int64_t w = 16;
  const int64_t hw = h * w;
  const int64_t m = n * hw;
  const std::vector<int64_t> dims{n, c, h, w};

  std::mt19937 gen(4242);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> x_vals(static_cast<size_t>(n * c * hw));
  std::vector<float> dy_vals(static_cast<size_t>(n * c * hw));
  for (int64_t ni = 0; ni < n; ++ni) {
    for (int64_t ch = 0; ch < c; ++ch) {
      // Add large per-channel offset to test cancellation resistance.
      const float offset = ch == 0 ? 1000.0f : static_cast<float>(ch) * 5.0f;
      for (int64_t s = 0; s < hw; ++s) {
        const size_t idx = static_cast<size_t>((ni * c + ch) * hw + s);
        x_vals[idx] = offset + dist(gen);
        dy_vals[idx] = dist(gen);
      }
    }
  }

  constexpr float kEps = 1e-5f;
  nn::BatchNorm2d bn(c, kEps, 0.1f, true, true, GetDevice());
  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice())
               ->RequiresGrad();
  auto dy = std::make_shared<Tensor>(dy_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  auto y = bn({x})[0];
  y->Backward(dy);

  std::vector<float> expected_rm(static_cast<size_t>(c), 0.0f);
  std::vector<float> expected_rv(static_cast<size_t>(c), 0.0f);
  std::vector<float> expected_dw(static_cast<size_t>(c), 0.0f);
  std::vector<float> expected_db(static_cast<size_t>(c), 0.0f);
  for (int64_t ch = 0; ch < c; ++ch) {
    double sum = 0.0;
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t s = 0; s < hw; ++s) {
        sum += x_vals[static_cast<size_t>((ni * c + ch) * hw + s)];
      }
    }
    const double mean = sum / static_cast<double>(m);
    double sq = 0.0;
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t s = 0; s < hw; ++s) {
        const double d =
            x_vals[static_cast<size_t>((ni * c + ch) * hw + s)] - mean;
        sq += d * d;
      }
    }
    const double var_biased = sq / static_cast<double>(m);
    const double var_unbiased = sq / static_cast<double>(m - 1);
    const double invstd = 1.0 / std::sqrt(var_biased + kEps);
    expected_rm[static_cast<size_t>(ch)] = static_cast<float>(0.1 * mean);
    expected_rv[static_cast<size_t>(ch)] =
        static_cast<float>(0.9 + 0.1 * var_unbiased);
    double sdy = 0.0;
    double sdyx = 0.0;
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t s = 0; s < hw; ++s) {
        const size_t idx = static_cast<size_t>((ni * c + ch) * hw + s);
        sdy += dy_vals[idx];
        sdyx += dy_vals[idx] * (x_vals[idx] - mean) * invstd;
      }
    }
    expected_dw[static_cast<size_t>(ch)] = static_cast<float>(sdyx);
    expected_db[static_cast<size_t>(ch)] = static_cast<float>(sdy);
  }

  test::ExpectTensorNear(bn.buffer("running_mean"), expected_rm, 1e-3f);
  test::ExpectTensorNear(bn.buffer("running_var"), expected_rv, 1e-3f);
  test::ExpectTensorNear(bn.parameter("weight")->grad(), expected_dw, 5e-2f);
  test::ExpectTensorNear(bn.parameter("bias")->grad(), expected_db, 5e-2f);
}

TEST_P(AutogradBatchNorm2dTest,
       FusedReLUAndReLU6MatchUnfusedForwardAndBackward) {
  const std::vector<int64_t> dims{4, 8, 8, 8};
  const int64_t numel = 4 * 8 * 8 * 8;
  std::mt19937 gen(777);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  std::vector<float> x_vals(static_cast<size_t>(numel));
  std::vector<float> dy_vals(static_cast<size_t>(numel));
  for (int64_t i = 0; i < numel; ++i) {
    x_vals[static_cast<size_t>(i)] = dist(gen);
    dy_vals[static_cast<size_t>(i)] = dist(gen);
  }
  std::vector<float> gamma_vals{1.5f, 2.2f, 0.7f, 3.1f, 1.8f, 0.9f, 2.5f, 1.3f};
  std::vector<float> beta_vals{2.5f, -0.5f, 5.2f,  0.3f,
                               3.1f, 5.8f,  -1.2f, 1.9f};

  for (const int act :
       {nn::BatchNorm2d::kActivationReLU, nn::BatchNorm2d::kActivationReLU6}) {
    nn::BatchNorm2d bn_ref(8, 1e-5f, 0.1f, true, true, GetDevice(),
                           nn::BatchNorm2d::kActivationNone);
    nn::BatchNorm2d bn_fused(8, 1e-5f, 0.1f, true, true, GetDevice(), act);
    auto init_w =
        std::make_shared<Tensor>(gamma_vals.data(), std::vector<int64_t>{8},
                                 DataType::kFLOAT32, GetDevice());
    auto init_b =
        std::make_shared<Tensor>(beta_vals.data(), std::vector<int64_t>{8},
                                 DataType::kFLOAT32, GetDevice());
    bn_ref.parameter("weight")->CopyFrom(init_w);
    bn_ref.parameter("bias")->CopyFrom(init_b);
    bn_fused.parameter("weight")->CopyFrom(init_w);
    bn_fused.parameter("bias")->CopyFrom(init_b);

    auto x_ref = std::make_shared<Tensor>(x_vals.data(), dims,
                                          DataType::kFLOAT32, GetDevice())
                     ->RequiresGrad();
    auto x_fused = std::make_shared<Tensor>(x_vals.data(), dims,
                                            DataType::kFLOAT32, GetDevice())
                       ->RequiresGrad();
    auto dy = std::make_shared<Tensor>(dy_vals.data(), dims, DataType::kFLOAT32,
                                       GetDevice());

    auto y_ref = bn_ref({x_ref})[0];
    if (act == nn::BatchNorm2d::kActivationReLU) {
      y_ref = std::make_shared<autograd::ReLU>()->Apply({y_ref})[0];
    } else {
      y_ref = std::make_shared<autograd::ReLU6>()->Apply({y_ref})[0];
    }
    auto y_fused = bn_fused({x_fused})[0];

    y_ref->Backward(dy);
    y_fused->Backward(dy);

    test::ExpectTensorNear(y_fused, ToHostVector(y_ref), 1e-6f);
    test::ExpectTensorNear(x_fused->grad(), ToHostVector(x_ref->grad()), 1e-5f);
    test::ExpectTensorNear(bn_fused.parameter("weight")->grad(),
                           ToHostVector(bn_ref.parameter("weight")->grad()),
                           1e-5f);
    test::ExpectTensorNear(bn_fused.parameter("bias")->grad(),
                           ToHostVector(bn_ref.parameter("bias")->grad()),
                           1e-5f);
    test::ExpectTensorNear(bn_fused.buffer("running_mean"),
                           ToHostVector(bn_ref.buffer("running_mean")), 1e-6f);
    test::ExpectTensorNear(bn_fused.buffer("running_var"),
                           ToHostVector(bn_ref.buffer("running_var")), 1e-6f);
  }
}

TEST_P(AutogradBatchNorm2dTest, ReLU6EndpointsCustomEpsilonAndTracker) {
  const std::vector<int64_t> dims{1, 3, 1, 2};
  const std::vector<float> values{-1, 1, -1, 1, -1, 1};
  nn::BatchNorm2d bn(3, 3.0f, 0.25f, true, true, GetDevice(),
                     nn::BatchNorm2d::kActivationReLU6);
  const std::vector<float> offsets{0.5f, 5.5f, 3.0f};
  bn.parameter("bias")->CopyFrom(
      std::make_shared<Tensor>(offsets.data(), std::vector<int64_t>{3},
                               DataType::kFLOAT32, GetDevice()));
  auto x = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice())
               ->RequiresGrad();
  auto y = bn({x})[0];
  test::ExpectTensorNear(y, {0, 1, 5, 6, 2.5f, 3.5f}, 1e-6f);
  auto dy = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  dy->Fill(1.0f);
  y->Backward(dy);
  test::ExpectTensorNear(bn.parameter("bias")->grad(), {1, 1, 2}, 1e-6f);
  test::ExpectTensorNear(bn.parameter("weight")->grad(), {0.5f, -0.5f, 0},
                         1e-6f);
  test::ExpectTensorNear(x->grad(),
                         {-0.1875f, 0.1875f, 0.1875f, -0.1875f, 0, 0}, 1e-6f);
  EXPECT_EQ(ReadScalarInt64(bn.buffer("num_batches_tracked")), 1);
  bn({x});
  bn.Eval();
  bn({x});
  EXPECT_EQ(ReadScalarInt64(bn.buffer("num_batches_tracked")), 2);
  test::ExpectTensorNear(bn.buffer("running_var"), {1.4375f, 1.4375f, 1.4375f},
                         1e-6f);
}

INFINI_TRAIN_REGISTER_TEST(AutogradBatchNorm2dTest);
