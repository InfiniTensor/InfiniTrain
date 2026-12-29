#include <stddef.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values,
                                   const std::vector<int64_t> &dims,
                                   Device device, bool requires_grad = false) {
  auto t =
      std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, device);
  if (requires_grad) {
    t->RequiresGrad();
  }
  return t;
}

std::vector<float> ReadFloatVec(const std::shared_ptr<Tensor> &t) {
  Tensor cpu = t->To(Device());
  const float *p = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(p, p + cpu.NumElements());
}

class VisionOpsTest : public test::InfiniTrainTest {};

TEST_P(VisionOpsTest, ReLUAndReLU6ForwardBackward) {
  const Device dev = GetDevice();
  const std::vector<float> x_vals = {-2.0f, 0.0f, 0.5f, 3.0f, 6.0f, 8.5f};

  // ReLU
  auto x1 = MakeTensor(x_vals, {2, 3}, dev, true);
  nn::ReLU relu;
  auto y1 = relu({x1})[0];
  test::ExpectTensorFloatEqual(y1, {0.0f, 0.0f, 0.5f, 3.0f, 6.0f, 8.5f});
  auto dy = MakeTensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, dev);
  y1->Backward(dy);
  test::ExpectTensorFloatEqual(x1->grad(),
                               {0.0f, 0.0f, 3.0f, 4.0f, 5.0f, 6.0f});

  // ReLU6
  auto x2 = MakeTensor(x_vals, {2, 3}, dev, true);
  nn::ReLU6 relu6;
  auto y2 = relu6({x2})[0];
  test::ExpectTensorFloatEqual(y2, {0.0f, 0.0f, 0.5f, 3.0f, 6.0f, 6.0f});
  y2->Backward(dy);
  test::ExpectTensorFloatEqual(x2->grad(),
                               {0.0f, 0.0f, 3.0f, 4.0f, 0.0f, 0.0f});
}

TEST_P(VisionOpsTest, MaxPool2dForwardBackwardOverlapping) {
  const Device dev = GetDevice();
  // [1, 1, 3, 3] with k=2, s=1, p=0 -> [1, 1, 2, 2]
  const std::vector<float> x_vals = {
      1.0f, 5.0f, 2.0f, 3.0f, 9.0f, 4.0f, 6.0f, 7.0f, 8.0f,
  };
  auto x = MakeTensor(x_vals, {1, 1, 3, 3}, dev, true);
  nn::MaxPool2d pool(/*kernel_size=*/2, /*stride=*/1, /*padding=*/0);
  auto y = pool({x})[0];
  ASSERT_EQ(y->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  // All four 2x2 windows contain center element 9.0!
  test::ExpectTensorFloatEqual(y, {9.0f, 9.0f, 9.0f, 9.0f});

  auto dy = MakeTensor({1.0f, 2.0f, 3.0f, 4.0f}, {1, 1, 2, 2}, dev);
  y->Backward(dy);
  // Gradient accumulates to center element (1+2+3+4 = 10.0)
  test::ExpectTensorFloatEqual(
      x->grad(), {0.0f, 0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f, 0.0f, 0.0f});
}

TEST_P(VisionOpsTest, AdaptiveAvgPool2dGAPAndGeneral) {
  const Device dev = GetDevice();
  const std::vector<float> x_vals = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
  };
  auto x = MakeTensor(x_vals, {1, 2, 2, 2}, dev, true);
  nn::AdaptiveAvgPool2d gap(1);
  auto y = gap({x})[0];
  ASSERT_EQ(y->Dims(), (std::vector<int64_t>{1, 2, 1, 1}));
  test::ExpectTensorNear(y, {2.5f, 6.5f}, 1e-5f);

  auto dy = MakeTensor({4.0f, 8.0f}, {1, 2, 1, 1}, dev);
  y->Backward(dy);
  test::ExpectTensorNear(
      x->grad(), {1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 2.0f}, 1e-5f);
}

TEST_P(VisionOpsTest, BatchNorm2dTrainEvalAndBufferIsolation) {
  const Device dev = GetDevice();
  auto bn = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, true, dev);

  // Parameters only contain weight & bias; running stats live in buffers.
  EXPECT_EQ(bn->Parameters().size(), 2U);
  EXPECT_EQ(bn->Buffers().size(), 2U);
  EXPECT_TRUE(bn->is_training());

  // [2, 2, 1, 2]: channel 0 = {1, 3, 5, 7} (mean=4, biased_var=5,
  // unbiased=20/3)
  //               channel 1 = {2, 2, 6, 6} (mean=4, biased_var=4,
  //               unbiased=16/3)
  const std::vector<float> x_vals = {
      1.0f, 3.0f, 2.0f, 2.0f, 5.0f, 7.0f, 6.0f, 6.0f,
  };
  auto x = MakeTensor(x_vals, {2, 2, 1, 2}, dev, true);
  auto y_train = (*bn)({x})[0];

  const auto r_mean = ReadFloatVec(bn->buffer("running_mean"));
  const auto r_var = ReadFloatVec(bn->buffer("running_var"));
  EXPECT_NEAR(r_mean[0], 0.4f, 1e-5f);
  EXPECT_NEAR(r_mean[1], 0.4f, 1e-5f);
  EXPECT_NEAR(r_var[0], 0.9f * 1.0f + 0.1f * (20.0f / 3.0f), 1e-4f);
  EXPECT_NEAR(r_var[1], 0.9f * 1.0f + 0.1f * (16.0f / 3.0f), 1e-4f);

  // Backward + SGD step should update weight/bias without altering running
  // stats
  auto loss = y_train->Sum(0)->Sum(0)->Sum(0)->Sum(0);
  loss->Backward();
  optimizers::SGD opt(bn->NamedParameters(), 0.1f);
  opt.Step();
  EXPECT_NEAR(ReadFloatVec(bn->buffer("running_mean"))[0], r_mean[0], 1e-6f);
  EXPECT_NEAR(ReadFloatVec(bn->buffer("running_var"))[0], r_var[0], 1e-6f);

  // Eval mode must NOT update running stats
  bn->eval();
  EXPECT_FALSE(bn->is_training());
  auto x2 = MakeTensor({10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f},
                       {2, 2, 1, 2}, dev, false);
  (void)(*bn)({x2});
  EXPECT_NEAR(ReadFloatVec(bn->buffer("running_mean"))[0], r_mean[0], 1e-6f);
  EXPECT_NEAR(ReadFloatVec(bn->buffer("running_var"))[0], r_var[0], 1e-6f);
}

TEST_P(VisionOpsTest, BatchNorm2dChannelMismatchRejectedBeforeKernel) {
  // Death tests use fork(), which is incompatible with an initialized CUDA
  // runtime context; autograd::BatchNorm2d::Forward validates channel/stats
  // lengths before device kernel dispatch on all backends.
  ONLY_CPU();
  const Device dev = GetDevice();
  // [2, 3, 2, 2] input passed to 2-channel BatchNorm2d (normal + fused +
  // non-affine) must fail validation before any kernel is invoked.
  auto bad_x =
      MakeTensor(std::vector<float>(2 * 3 * 2 * 2, 0.5f), {2, 3, 2, 2}, dev);
  auto bn_affine = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, true, dev);
  auto bn_no_affine =
      std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, false, dev);

  EXPECT_DEATH((void)(*bn_affine)({bad_x}), "length mismatch");
  EXPECT_DEATH(
      (void)bn_affine->ForwardWithAct({bad_x}, autograd::BatchNormAct::kReLU),
      "length mismatch");
  EXPECT_DEATH(
      (void)bn_affine->ForwardWithAct({bad_x}, autograd::BatchNormAct::kReLU6),
      "length mismatch");

  EXPECT_DEATH((void)(*bn_no_affine)({bad_x}), "length mismatch");
  EXPECT_DEATH((void)bn_no_affine->ForwardWithAct(
                   {bad_x}, autograd::BatchNormAct::kReLU),
               "length mismatch");
  EXPECT_DEATH((void)bn_no_affine->ForwardWithAct(
                   {bad_x}, autograd::BatchNormAct::kReLU6),
               "length mismatch");

  // Direct autograd::BatchNorm2d with matching 3-channel running stats but
  // mismatched 2-channel weight or bias must also be rejected.
  auto rm3 = MakeTensor({0.0f, 0.0f, 0.0f}, {3}, dev);
  auto rv3 = MakeTensor({1.0f, 1.0f, 1.0f}, {3}, dev);
  auto w3 = MakeTensor({1.0f, 1.0f, 1.0f}, {3}, dev);
  auto b3 = MakeTensor({0.0f, 0.0f, 0.0f}, {3}, dev);
  auto bad_w = MakeTensor({1.0f, 1.0f}, {2}, dev);
  auto bad_b = MakeTensor({0.0f, 0.0f}, {2}, dev);
  auto fn_plain =
      std::make_shared<autograd::BatchNorm2d>(rm3, rv3, true, 0.1f, 1e-5f);
  auto fn_fused = std::make_shared<autograd::BatchNorm2d>(
      rm3, rv3, true, 0.1f, 1e-5f, autograd::BatchNormAct::kReLU);
  EXPECT_DEATH((void)fn_plain->Apply({bad_x, bad_w, b3}),
               "weight length mismatch");
  EXPECT_DEATH((void)fn_fused->Apply({bad_x, w3, bad_b}),
               "bias length mismatch");
}

TEST_P(VisionOpsTest, Conv2dFiniteDiffStandard1x1AndDepthwise) {
  const Device dev = GetDevice();
  struct Case {
    int64_t n, c_in, h, w, c_out, k, s, p, g;
    bool bias;
  };
  const std::vector<Case> cases = {
      {2, 3, 5, 5, 4, 3, 1, 1, 1, true},   // standard 3x3
      {2, 4, 4, 4, 6, 1, 1, 0, 1, false},  // pointwise 1x1
      {2, 4, 5, 5, 4, 3, 2, 1, 4, true},   // depthwise stride=2
      {1, 4, 4, 4, 4, 3, 1, 1, 2, true},   // grouped (g=2)
  };

  constexpr float kEps = 1e-3f;
  for (const auto &c : cases) {
    const int64_t x_sz = c.n * c.c_in * c.h * c.w;
    const int64_t w_sz = c.c_out * (c.c_in / c.g) * c.k * c.k;
    std::vector<float> x_vals(x_sz);
    std::vector<float> w_vals(w_sz);
    for (int64_t i = 0; i < x_sz; ++i) {
      x_vals[i] = std::sin(static_cast<float>(i + 1) * 0.37f) * 0.5f;
    }
    for (int64_t i = 0; i < w_sz; ++i) {
      w_vals[i] = std::cos(static_cast<float>(i + 1) * 0.29f) * 0.5f;
    }
    std::vector<float> b_vals(c.c_out, 0.1f);

    auto x = MakeTensor(x_vals, {c.n, c.c_in, c.h, c.w}, dev, true);
    auto w = MakeTensor(w_vals, {c.c_out, c.c_in / c.g, c.k, c.k}, dev, true);
    auto b = c.bias ? MakeTensor(b_vals, {c.c_out}, dev, true) : nullptr;

    auto y = nn::function::Conv2d(x, w, b, {c.s, c.s}, {c.p, c.p}, {1, 1}, c.g);
    const int64_t y_sz = static_cast<int64_t>(y->NumElements());
    std::vector<float> dy_vals(y_sz);
    for (int64_t i = 0; i < y_sz; ++i) {
      dy_vals[i] = std::sin(static_cast<float>(i + 3) * 0.19f);
    }
    auto dy = MakeTensor(dy_vals, y->Dims(), dev);
    y->Backward(dy);

    auto eval_loss = [&](const std::vector<float> &xv,
                         const std::vector<float> &wv) -> float {
      auto xt = MakeTensor(xv, {c.n, c.c_in, c.h, c.w}, dev);
      auto wt = MakeTensor(wv, {c.c_out, c.c_in / c.g, c.k, c.k}, dev);
      auto bt = c.bias ? MakeTensor(b_vals, {c.c_out}, dev) : nullptr;
      auto yt =
          nn::function::Conv2d(xt, wt, bt, {c.s, c.s}, {c.p, c.p}, {1, 1}, c.g);
      auto yv = ReadFloatVec(yt);
      double dot = 0.0;
      for (size_t i = 0; i < yv.size(); ++i) {
        dot += static_cast<double>(yv[i]) * static_cast<double>(dy_vals[i]);
      }
      return static_cast<float>(dot);
    };

    const auto gx = ReadFloatVec(x->grad());
    const auto gw = ReadFloatVec(w->grad());
    for (int64_t i = 0; i < std::min<int64_t>(x_sz, 16); ++i) {
      auto xp = x_vals;
      auto xm = x_vals;
      xp[i] += kEps;
      xm[i] -= kEps;
      const float num_grad =
          (eval_loss(xp, w_vals) - eval_loss(xm, w_vals)) / (2.0f * kEps);
      EXPECT_NEAR(gx[i], num_grad, 2e-2f) << "x grad mismatch at i=" << i;
    }
    for (int64_t i = 0; i < std::min<int64_t>(w_sz, 16); ++i) {
      auto wp = w_vals;
      auto wm = w_vals;
      wp[i] += kEps;
      wm[i] -= kEps;
      const float num_grad =
          (eval_loss(x_vals, wp) - eval_loss(x_vals, wm)) / (2.0f * kEps);
      EXPECT_NEAR(gw[i], num_grad, 2e-2f) << "w grad mismatch at i=" << i;
    }
  }
}

TEST_P(VisionOpsTest, SgdMomentumWeightDecayAndCheckpointRoundTrip) {
  const Device dev = GetDevice();
  auto conv = std::make_shared<nn::Conv2d>(3, 4, 3, 1, 1, 1, 1, true, dev);
  auto bn = std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true, dev);

  auto x =
      MakeTensor(std::vector<float>(2 * 3 * 4 * 4, 0.25f), {2, 3, 4, 4}, dev);
  optimizers::SGD opt(conv->NamedParameters(), /*lr=*/0.1f, /*momentum=*/0.9f,
                      /*weight_decay=*/5e-4f);
  TrainingLRSchedulerConfig lr_cfg{
      .lr_decay_style = "cosine",
      .lr = 0.1f,
      .min_lr = 0.0f,
      .lr_decay_iters = 10,
  };
  auto sched = CreateLRScheduler(
      std::shared_ptr<Optimizer>(&opt, [](Optimizer *) {}), lr_cfg);

  for (int step = 0; step < 2; ++step) {
    opt.ZeroGrad();
    auto out = (*bn)((*conv)({x}))[0];
    auto loss = out->Sum(0)->Sum(0)->Sum(0)->Sum(0);
    loss->Backward();
    opt.Step();
    sched->Step();
  }

  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "infinitrain_vision_ckpt_test";
  std::filesystem::remove_all(tmp_dir);
  TrainerState save_state;
  save_state.epoch = 3;
  save_state.global_step = 2;
  save_state.rng_state = "123 456 789";
  Checkpoint::Save(tmp_dir, *conv, &opt, save_state, sched.get());

  auto conv2 = std::make_shared<nn::Conv2d>(3, 4, 3, 1, 1, 1, 1, true, dev);
  optimizers::SGD opt2(conv2->NamedParameters(), 0.1f, 0.9f, 5e-4f);
  auto sched2 = CreateLRScheduler(
      std::shared_ptr<Optimizer>(&opt2, [](Optimizer *) {}), lr_cfg);
  TrainerState load_state;
  Checkpoint::Load(tmp_dir, *conv2, &opt2, load_state, sched2.get());

  EXPECT_EQ(load_state.epoch, 3);
  EXPECT_EQ(load_state.global_step, 2);
  EXPECT_EQ(load_state.rng_state, "123 456 789");
  EXPECT_FLOAT_EQ(opt2.learning_rate(), opt.learning_rate());
  test::ExpectTensorFloatEqual(conv2->parameter("weight"),
                               ReadFloatVec(conv->parameter("weight")));
  std::filesystem::remove_all(tmp_dir);
}

TEST_P(VisionOpsTest, FusedBatchNormActAndAddReLUParity) {
  const Device dev = GetDevice();
  const int64_t n = 4, c = 3, h = 4, w = 4;
  std::vector<float> x_vals(static_cast<size_t>(n * c * h * w));
  std::vector<float> dy_vals(x_vals.size());
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] =
        std::sin(static_cast<float>(i) * 0.37f) * 4.0f + 2.5f;  // spans <0, >6
    dy_vals[i] = std::cos(static_cast<float>(i) * 0.21f);
  }
  auto dy = MakeTensor(dy_vals, {n, c, h, w}, dev);

  for (const auto act :
       {autograd::BatchNormAct::kReLU, autograd::BatchNormAct::kReLU6}) {
    auto bn_ref = std::make_shared<nn::BatchNorm2d>(c, 1e-5f, 0.1f, true, dev);
    auto bn_fused =
        std::make_shared<nn::BatchNorm2d>(c, 1e-5f, 0.1f, true, dev);
    auto w_init = MakeTensor({1.3f, 0.7f, 2.1f}, {c}, dev);
    auto b_init = MakeTensor({-0.5f, 3.0f, 5.5f}, {c}, dev);
    bn_ref->mutable_parameter("weight")->get()->CopyFrom(w_init);
    bn_ref->mutable_parameter("bias")->get()->CopyFrom(b_init);
    bn_fused->mutable_parameter("weight")->get()->CopyFrom(w_init);
    bn_fused->mutable_parameter("bias")->get()->CopyFrom(b_init);

    auto x_ref = MakeTensor(x_vals, {n, c, h, w}, dev, true);
    auto x_fused = MakeTensor(x_vals, {n, c, h, w}, dev, true);

    auto bn_out = (*bn_ref)({x_ref});
    std::shared_ptr<Tensor> y_ref;
    if (act == autograd::BatchNormAct::kReLU) {
      nn::ReLU relu;
      y_ref = relu(bn_out)[0];
    } else {
      nn::ReLU6 relu6;
      y_ref = relu6(bn_out)[0];
    }
    auto y_fused = bn_fused->ForwardWithAct({x_fused}, act)[0];
    test::ExpectTensorNear(y_fused, ReadFloatVec(y_ref), 1e-4f);

    y_ref->Backward(dy);
    y_fused->Backward(dy);
    test::ExpectTensorNear(x_fused->grad(), ReadFloatVec(x_ref->grad()), 1e-4f);
    test::ExpectTensorNear(bn_fused->parameter("weight")->grad(),
                           ReadFloatVec(bn_ref->parameter("weight")->grad()),
                           1e-4f);
    test::ExpectTensorNear(bn_fused->parameter("bias")->grad(),
                           ReadFloatVec(bn_ref->parameter("bias")->grad()),
                           1e-4f);
    test::ExpectTensorNear(bn_fused->buffer("running_mean"),
                           ReadFloatVec(bn_ref->buffer("running_mean")), 1e-5f);
    test::ExpectTensorNear(bn_fused->buffer("running_var"),
                           ReadFloatVec(bn_ref->buffer("running_var")), 1e-5f);
  }

  // Fused AddReLU + zero-copy Add::Backward diamond reuse (x + x)
  auto a_ref = MakeTensor(x_vals, {n, c, h, w}, dev, true);
  auto b_ref = MakeTensor(dy_vals, {n, c, h, w}, dev, true);
  auto a_fused = MakeTensor(x_vals, {n, c, h, w}, dev, true);
  auto b_fused = MakeTensor(dy_vals, {n, c, h, w}, dev, true);
  nn::ReLU relu;
  auto y_add_ref = relu({a_ref + b_ref})[0];
  auto y_add_fused =
      std::make_shared<autograd::AddReLU>()->Apply({a_fused, b_fused})[0];
  test::ExpectTensorNear(y_add_fused, ReadFloatVec(y_add_ref), 1e-5f);
  y_add_ref->Backward(dy);
  y_add_fused->Backward(dy);
  test::ExpectTensorNear(a_fused->grad(), ReadFloatVec(a_ref->grad()), 1e-5f);
  test::ExpectTensorNear(b_fused->grad(), ReadFloatVec(b_ref->grad()), 1e-5f);

  // Non-leaf diamond reuse: z = relu(a); out = z + z (exercises CoW guard)
  auto leaf = MakeTensor(x_vals, {n, c, h, w}, dev, true);
  auto z = relu({leaf})[0];
  auto dbl = z + z;
  dbl->Backward(dy);
  auto leaf_ref = MakeTensor(x_vals, {n, c, h, w}, dev, true);
  auto z_ref = relu({leaf_ref})[0];
  auto dbl_ref = z_ref * 2.0f;
  dbl_ref->Backward(dy);
  test::ExpectTensorNear(leaf->grad(), ReadFloatVec(leaf_ref->grad()), 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(VisionOpsTest);

}  // namespace
}  // namespace infini_train
