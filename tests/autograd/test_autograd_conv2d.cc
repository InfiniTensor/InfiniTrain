#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/core/runtime/stream_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/nn/vision_utils.h"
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

float DotProduct(const std::vector<float> &a, const std::vector<float> &b) {
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return static_cast<float>(sum);
}

std::vector<float> ReferenceConv2dForward(
    const std::vector<float> &x, const std::vector<float> &w,
    const std::vector<float> *b, int64_t n, int64_t in_c, int64_t in_h,
    int64_t in_w, int64_t out_c, int64_t kh, int64_t kw, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t groups) {
  const int64_t out_h = (in_h + 2 * pad_h - kh) / stride_h + 1;
  const int64_t out_w = (in_w + 2 * pad_w - kw) / stride_w + 1;
  const int64_t in_c_per_g = in_c / groups;
  const int64_t out_c_per_g = out_c / groups;
  std::vector<float> y(static_cast<size_t>(n * out_c * out_h * out_w), 0.0f);

  for (int64_t ni = 0; ni < n; ++ni) {
    for (int64_t g = 0; g < groups; ++g) {
      for (int64_t oc_local = 0; oc_local < out_c_per_g; ++oc_local) {
        const int64_t oc = g * out_c_per_g + oc_local;
        const double bias_val = b != nullptr ? (*b)[oc] : 0.0;
        for (int64_t oh = 0; oh < out_h; ++oh) {
          for (int64_t ow = 0; ow < out_w; ++ow) {
            double acc = bias_val;
            for (int64_t ic_local = 0; ic_local < in_c_per_g; ++ic_local) {
              const int64_t ic = g * in_c_per_g + ic_local;
              for (int64_t r = 0; r < kh; ++r) {
                const int64_t ih = oh * stride_h - pad_h + r;
                if (ih < 0 || ih >= in_h) {
                  continue;
                }
                for (int64_t s = 0; s < kw; ++s) {
                  const int64_t iw = ow * stride_w - pad_w + s;
                  if (iw < 0 || iw >= in_w) {
                    continue;
                  }
                  const int64_t x_idx =
                      ((ni * in_c + ic) * in_h + ih) * in_w + iw;
                  const int64_t w_idx =
                      ((oc * in_c_per_g + ic_local) * kh + r) * kw + s;
                  acc += static_cast<double>(x[x_idx]) *
                         static_cast<double>(w[w_idx]);
                }
              }
            }
            y[((ni * out_c + oc) * out_h + oh) * out_w + ow] =
                static_cast<float>(acc);
          }
        }
      }
    }
  }
  return y;
}

void VerifyConv2dCase(Device device, int64_t n, int64_t in_c, int64_t in_h,
                      int64_t in_w, int64_t out_c, int64_t kh, int64_t kw,
                      int64_t stride_h, int64_t stride_w, int64_t pad_h,
                      int64_t pad_w, int64_t groups, bool use_bias,
                      uint32_t seed) {
  const int64_t out_h = (in_h + 2 * pad_h - kh) / stride_h + 1;
  const int64_t out_w = (in_w + 2 * pad_w - kw) / stride_w + 1;
  const int64_t in_c_per_g = in_c / groups;

  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> x_vals(static_cast<size_t>(n * in_c * in_h * in_w));
  std::vector<float> w_vals(static_cast<size_t>(out_c * in_c_per_g * kh * kw));
  std::vector<float> b_vals(static_cast<size_t>(out_c));
  std::vector<float> dy_vals(static_cast<size_t>(n * out_c * out_h * out_w));
  for (float &v : x_vals) {
    v = dist(gen);
  }
  for (float &v : w_vals) {
    v = dist(gen);
  }
  for (float &v : b_vals) {
    v = dist(gen);
  }
  for (float &v : dy_vals) {
    v = dist(gen);
  }

  const std::vector<int64_t> x_dims{n, in_c, in_h, in_w};
  const std::vector<int64_t> w_dims{out_c, in_c_per_g, kh, kw};
  const std::vector<int64_t> y_dims{n, out_c, out_h, out_w};

  auto x = std::make_shared<Tensor>(x_vals.data(), x_dims, DataType::kFLOAT32,
                                    device)
               ->RequiresGrad();
  auto w = std::make_shared<Tensor>(w_vals.data(), w_dims, DataType::kFLOAT32,
                                    device)
               ->RequiresGrad();
  std::shared_ptr<Tensor> b =
      use_bias
          ? std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{out_c},
                                     DataType::kFLOAT32, device)
                ->RequiresGrad()
          : nullptr;
  auto dy = std::make_shared<Tensor>(dy_vals.data(), y_dims, DataType::kFLOAT32,
                                     device);

  auto fn = std::make_shared<autograd::Conv2d>(stride_h, stride_w, pad_h, pad_w,
                                               groups);
  auto y = use_bias ? fn->Apply({x, w, b})[0] : fn->Apply({x, w})[0];
  EXPECT_EQ(y->Dims(), y_dims);

  const auto expected_y = ReferenceConv2dForward(
      x_vals, w_vals, use_bias ? &b_vals : nullptr, n, in_c, in_h, in_w, out_c,
      kh, kw, stride_h, stride_w, pad_h, pad_w, groups);
  test::ExpectTensorNear(y, expected_y, 1e-4f);

  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_NE(w->grad(), nullptr);
  const auto dx_analytic = ToHostVector(x->grad());
  const auto dw_analytic = ToHostVector(w->grad());

  constexpr float kDelta = 1e-3f;
  auto ref_loss = [&](const std::vector<float> &xv,
                      const std::vector<float> &wv,
                      const std::vector<float> *bv) {
    return DotProduct(
        ReferenceConv2dForward(xv, wv, bv, n, in_c, in_h, in_w, out_c, kh, kw,
                               stride_h, stride_w, pad_h, pad_w, groups),
        dy_vals);
  };

  for (size_t i = 0; i < x_vals.size(); ++i) {
    auto xp = x_vals;
    auto xm = x_vals;
    xp[i] += kDelta;
    xm[i] -= kDelta;
    const float num_dx = (ref_loss(xp, w_vals, use_bias ? &b_vals : nullptr) -
                          ref_loss(xm, w_vals, use_bias ? &b_vals : nullptr)) /
                         (2.0f * kDelta);
    EXPECT_NEAR(dx_analytic[i], num_dx, 3e-3f) << "dx index " << i;
  }

  for (size_t i = 0; i < w_vals.size(); ++i) {
    auto wp = w_vals;
    auto wm = w_vals;
    wp[i] += kDelta;
    wm[i] -= kDelta;
    const float num_dw = (ref_loss(x_vals, wp, use_bias ? &b_vals : nullptr) -
                          ref_loss(x_vals, wm, use_bias ? &b_vals : nullptr)) /
                         (2.0f * kDelta);
    EXPECT_NEAR(dw_analytic[i], num_dw, 3e-3f) << "dw index " << i;
  }

  if (use_bias) {
    ASSERT_NE(b->grad(), nullptr);
    const auto db_analytic = ToHostVector(b->grad());
    for (size_t oc = 0; oc < b_vals.size(); ++oc) {
      auto bp = b_vals;
      auto bm = b_vals;
      bp[oc] += kDelta;
      bm[oc] -= kDelta;
      const float num_db =
          (ref_loss(x_vals, w_vals, &bp) - ref_loss(x_vals, w_vals, &bm)) /
          (2.0f * kDelta);
      EXPECT_NEAR(db_analytic[oc], num_db, 3e-3f) << "db index " << oc;
    }
  }
}

class MiniVisionNet : public nn::Module {
 public:
  explicit MiniVisionNet(Device device) : nn::Module("MiniVisionNet") {
    device_ = device;
    modules_["conv1"] = std::make_shared<nn::Conv2d>(
        /*in_channels=*/3, /*out_channels=*/4, /*kernel_size=*/3,
        /*stride=*/1, /*padding=*/1, /*groups=*/1, /*bias=*/false, device);
    modules_["bn1"] =
        std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true, true, device);
    modules_["relu1"] = std::make_shared<nn::ReLU>();
    modules_["pool1"] = std::make_shared<nn::MaxPool2d>(2, 2, 0);
    modules_["dwconv"] = std::make_shared<nn::Conv2d>(
        /*in_channels=*/4, /*out_channels=*/4, /*kernel_size=*/3,
        /*stride=*/1, /*padding=*/1, /*groups=*/4, /*bias=*/false, device);
    modules_["bn2"] =
        std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true, true, device);
    modules_["relu6"] = std::make_shared<nn::ReLU6>();
    modules_["gap"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
    modules_["flatten"] = std::make_shared<nn::Flatten>(1);
    modules_["fc"] = std::make_shared<nn::Linear>(4, 3, true, device);
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    auto x = (*modules_["conv1"])(input_tensors);
    x = (*modules_["bn1"])(x);
    x = (*modules_["relu1"])(x);
    x = (*modules_["pool1"])(x);
    x = (*modules_["dwconv"])(x);
    x = (*modules_["bn2"])(x);
    x = (*modules_["relu6"])(x);
    x = (*modules_["gap"])(x);
    x = (*modules_["flatten"])(x);
    return (*modules_["fc"])(x);
  }
};

}  // namespace

class AutogradConv2dTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradConv2dTest, ReuseDensePlansAcrossStreams) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA stream selection";
  }
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *previous = impl->GetStream(device);
  auto destroy = [impl](core::Stream *stream) { impl->DestroyStream(stream); };
  std::unique_ptr<core::Stream, decltype(destroy)> other(
      impl->CreateStream(device), destroy);
  for (auto *stream : {previous, other.get(), previous}) {
    core::StreamGuard guard(device, stream);
    VerifyConv2dCase(device, 2, 3, 5, 6, 4, 3, 3, 1, 1, 1, 1, 1, false, 67);
    impl->SynchronizeStream(stream);
  }
  EXPECT_EQ(impl->GetStream(device), previous);
}

TEST_P(AutogradConv2dTest, Standard3x3SingleBatchWithBias) {
  VerifyConv2dCase(GetDevice(), /*n=*/1, /*in_c=*/3, /*in_h=*/5, /*in_w=*/6,
                   /*out_c=*/4, /*kh=*/3, /*kw=*/3, /*stride_h=*/1,
                   /*stride_w=*/1, /*pad_h=*/1, /*pad_w=*/1, /*groups=*/1,
                   /*use_bias=*/true, /*seed=*/11);
}

TEST_P(AutogradConv2dTest, Stride2DownsampleNoBiasMultiBatch) {
  VerifyConv2dCase(GetDevice(), /*n=*/3, /*in_c=*/3, /*in_h=*/7, /*in_w=*/6,
                   /*out_c=*/5, /*kh=*/3, /*kw=*/3, /*stride_h=*/2,
                   /*stride_w=*/2, /*pad_h=*/1, /*pad_w=*/1, /*groups=*/1,
                   /*use_bias=*/false, /*seed=*/22);
}

TEST_P(AutogradConv2dTest, Pointwise1x1FastPathSingleAndMultiBatch) {
  VerifyConv2dCase(GetDevice(), /*n=*/1, /*in_c=*/6, /*in_h=*/4, /*in_w=*/5,
                   /*out_c=*/5, /*kh=*/1, /*kw=*/1, /*stride_h=*/1,
                   /*stride_w=*/1, /*pad_h=*/0, /*pad_w=*/0, /*groups=*/1,
                   /*use_bias=*/true, /*seed=*/33);
  VerifyConv2dCase(GetDevice(), /*n=*/3, /*in_c=*/6, /*in_h=*/4, /*in_w=*/4,
                   /*out_c=*/8, /*kh=*/1, /*kw=*/1, /*stride_h=*/1,
                   /*stride_w=*/1, /*pad_h=*/0, /*pad_w=*/0, /*groups=*/1,
                   /*use_bias=*/false, /*seed=*/34);
}

TEST_P(AutogradConv2dTest, DepthwiseConv2dStride1AndStride2) {
  VerifyConv2dCase(GetDevice(), 1, 2, 1, 1, 2, 3, 3, 1, 1, 1, 1, 2, true, 41);
  VerifyConv2dCase(GetDevice(), 1, 2, 1, 5, 2, 3, 3, 1, 1, 1, 1, 2, false, 42);
  VerifyConv2dCase(GetDevice(), 1, 2, 5, 1, 2, 3, 3, 1, 1, 1, 1, 2, true, 43);
  VerifyConv2dCase(GetDevice(), /*n=*/2, /*in_c=*/5, /*in_h=*/5, /*in_w=*/5,
                   /*out_c=*/5, /*kh=*/3, /*kw=*/3, /*stride_h=*/1,
                   /*stride_w=*/1, /*pad_h=*/1, /*pad_w=*/1, /*groups=*/5,
                   /*use_bias=*/true, /*seed=*/44);
  VerifyConv2dCase(GetDevice(), /*n=*/2, /*in_c=*/4, /*in_h=*/6, /*in_w=*/5,
                   /*out_c=*/4, /*kh=*/3, /*kw=*/3, /*stride_h=*/2,
                   /*stride_w=*/2, /*pad_h=*/1, /*pad_w=*/1, /*groups=*/4,
                   /*use_bias=*/false, /*seed=*/45);
}

TEST_P(AutogradConv2dTest, GeneralGroupedConv2d) {
  VerifyConv2dCase(GetDevice(), /*n=*/2, /*in_c=*/4, /*in_h=*/4, /*in_w=*/5,
                   /*out_c=*/6, /*kh=*/3, /*kw=*/3, /*stride_h=*/1,
                   /*stride_w=*/1, /*pad_h=*/1, /*pad_w=*/1, /*groups=*/2,
                   /*use_bias=*/true, /*seed=*/55);
  VerifyConv2dCase(GetDevice(), /*n=*/2, /*in_c=*/4, /*in_h=*/4, /*in_w=*/4,
                   /*out_c=*/6, /*kh=*/1, /*kw=*/1, /*stride_h=*/1,
                   /*stride_w=*/1, /*pad_h=*/0, /*pad_w=*/0, /*groups=*/2,
                   /*use_bias=*/false, /*seed=*/56);
}

TEST_P(AutogradConv2dTest, FirstLayerPrunesInputGrad) {
  // Mimics the first conv layer where raw image input has requires_grad=false.
  std::vector<float> x_vals(2 * 3 * 4 * 4, 0.5f);
  auto x =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{2, 3, 4, 4},
                               DataType::kFLOAT32, GetDevice());
  ASSERT_FALSE(x->requires_grad());

  nn::Conv2d conv(3, 4, 3, 1, 1, 1, true, GetDevice());
  auto y = conv({x})[0];
  auto dy =
      std::make_shared<Tensor>(y->Dims(), DataType::kFLOAT32, GetDevice());
  dy->Fill(1.0f);
  y->Backward(dy);

  EXPECT_EQ(x->grad(), nullptr);
  ASSERT_NE(conv.parameter("weight")->grad(), nullptr);
  ASSERT_NE(conv.parameter("bias")->grad(), nullptr);
  test::ExpectTensorNear(conv.parameter("bias")->grad(), 32.0f, 1e-5f);
}

TEST_P(AutogradConv2dTest, MiniVisionStackForwardBackwardSgdStep) {
  auto net = std::make_shared<MiniVisionNet>(GetDevice());
  optimizers::SGD opt(net->NamedParameters(), /*learning_rate=*/0.05f,
                      /*momentum=*/0.9f, /*weight_decay=*/1e-4f);
  nn::CrossEntropyLoss criterion;

  std::mt19937 gen(99);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> x_vals(static_cast<size_t>(2 * 3 * 8 * 8));
  for (float &v : x_vals) {
    v = dist(gen);
  }
  auto x =
      std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{2, 3, 8, 8},
                               DataType::kFLOAT32, GetDevice());
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kINT64, GetDevice());
  target->Fill(static_cast<int64_t>(1));

  const auto logits1 = (*net)({x})[0];
  EXPECT_EQ(logits1->Dims(), (std::vector<int64_t>{2, 3}));
  const auto loss1 = criterion({logits1, target})[0];
  const float loss1_val = ToHostVector(loss1)[0];
  EXPECT_TRUE(std::isfinite(loss1_val));

  const auto bn1_rm_after_fwd =
      ToHostVector(net->module("bn1").buffer("running_mean"));

  loss1->Backward();
  for (const auto &[name, param] : net->NamedParameters()) {
    ASSERT_NE(param->grad(), nullptr) << "missing grad for " << name;
  }

  opt.Step();
  opt.ZeroGrad();

  // BatchNorm running_mean must not be touched by SGD::Step.
  test::ExpectTensorFloatEqual(net->module("bn1").buffer("running_mean"),
                               bn1_rm_after_fwd);

  // Second forward step stays finite in both train and eval modes.
  net->Eval();
  const auto logits2 = (*net)({x})[0];
  const auto loss2 = criterion({logits2, target})[0];
  EXPECT_TRUE(std::isfinite(ToHostVector(loss2)[0]));
}

namespace {

void VerifyConv2dAgainstAnalyticReference(
    Device device, int64_t n, int64_t in_c, int64_t in_h, int64_t in_w,
    int64_t out_c, int64_t kh, int64_t kw, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups, bool use_bias,
    unsigned int seed, float tol) {
  const int64_t out_h = (in_h + 2 * pad_h - kh) / stride_h + 1;
  const int64_t out_w = (in_w + 2 * pad_w - kw) / stride_w + 1;
  const int64_t in_c_per_g = in_c / groups;
  const int64_t out_c_per_g = out_c / groups;

  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<float> x_vals(static_cast<size_t>(n * in_c * in_h * in_w));
  std::vector<float> w_vals(static_cast<size_t>(out_c * in_c_per_g * kh * kw));
  std::vector<float> b_vals(static_cast<size_t>(out_c));
  std::vector<float> dy_vals(static_cast<size_t>(n * out_c * out_h * out_w));
  for (float &v : x_vals) {
    v = dist(gen);
  }
  for (float &v : w_vals) {
    v = dist(gen);
  }
  for (float &v : b_vals) {
    v = dist(gen);
  }
  for (float &v : dy_vals) {
    v = dist(gen);
  }

  const std::vector<int64_t> x_dims{n, in_c, in_h, in_w};
  const std::vector<int64_t> w_dims{out_c, in_c_per_g, kh, kw};
  const std::vector<int64_t> y_dims{n, out_c, out_h, out_w};

  auto x = std::make_shared<Tensor>(x_vals.data(), x_dims, DataType::kFLOAT32,
                                    device)
               ->RequiresGrad();
  auto w = std::make_shared<Tensor>(w_vals.data(), w_dims, DataType::kFLOAT32,
                                    device)
               ->RequiresGrad();
  std::shared_ptr<Tensor> b = nullptr;
  if (use_bias) {
    b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{out_c},
                                 DataType::kFLOAT32, device)
            ->RequiresGrad();
  }
  auto dy = std::make_shared<Tensor>(dy_vals.data(), y_dims, DataType::kFLOAT32,
                                     device);

  auto fn = std::make_shared<autograd::Conv2d>(stride_h, stride_w, pad_h, pad_w,
                                               groups);
  auto y = use_bias ? fn->Apply({x, w, b})[0] : fn->Apply({x, w})[0];
  const auto expected_y = ReferenceConv2dForward(
      x_vals, w_vals, use_bias ? &b_vals : nullptr, n, in_c, in_h, in_w, out_c,
      kh, kw, stride_h, stride_w, pad_h, pad_w, groups);
  test::ExpectTensorNear(y, expected_y, tol);

  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_NE(w->grad(), nullptr);

  std::vector<double> ref_dx(x_vals.size(), 0.0);
  std::vector<double> ref_dw(w_vals.size(), 0.0);
  std::vector<double> ref_db(static_cast<size_t>(out_c), 0.0);
  for (int64_t ni = 0; ni < n; ++ni) {
    for (int64_t g = 0; g < groups; ++g) {
      for (int64_t oc_l = 0; oc_l < out_c_per_g; ++oc_l) {
        const int64_t oc = g * out_c_per_g + oc_l;
        for (int64_t oh = 0; oh < out_h; ++oh) {
          for (int64_t ow = 0; ow < out_w; ++ow) {
            const double dy_v = dy_vals[static_cast<size_t>(
                ((ni * out_c + oc) * out_h + oh) * out_w + ow)];
            ref_db[static_cast<size_t>(oc)] += dy_v;
            for (int64_t ic_l = 0; ic_l < in_c_per_g; ++ic_l) {
              const int64_t ic = g * in_c_per_g + ic_l;
              for (int64_t r = 0; r < kh; ++r) {
                const int64_t ih = oh * stride_h - pad_h + r;
                if (ih < 0 || ih >= in_h) {
                  continue;
                }
                for (int64_t s = 0; s < kw; ++s) {
                  const int64_t iw = ow * stride_w - pad_w + s;
                  if (iw < 0 || iw >= in_w) {
                    continue;
                  }
                  const size_t x_idx = static_cast<size_t>(
                      ((ni * in_c + ic) * in_h + ih) * in_w + iw);
                  const size_t w_idx = static_cast<size_t>(
                      ((oc * in_c_per_g + ic_l) * kh + r) * kw + s);
                  ref_dx[x_idx] += dy_v * static_cast<double>(w_vals[w_idx]);
                  ref_dw[w_idx] += dy_v * static_cast<double>(x_vals[x_idx]);
                }
              }
            }
          }
        }
      }
    }
  }

  std::vector<float> expected_dx(ref_dx.begin(), ref_dx.end());
  std::vector<float> expected_dw(ref_dw.begin(), ref_dw.end());
  test::ExpectTensorNear(x->grad(), expected_dx, tol);
  test::ExpectTensorNear(w->grad(), expected_dw, tol * 5.0f);
  if (use_bias) {
    ASSERT_NE(b->grad(), nullptr);
    std::vector<float> expected_db(ref_db.begin(), ref_db.end());
    test::ExpectTensorNear(b->grad(), expected_db, tol * 5.0f);
  }
}

}  // namespace

TEST_P(AutogradConv2dTest, PointwiseReductionTailAndOddSpatialSize) {
  // The 136-channel input leaves eight channels after a 128-channel tile.
  for (int width : {4, 5}) {
    VerifyConv2dAgainstAnalyticReference(GetDevice(), 1, 136, 4, width, 4, 1, 1,
                                         1, 1, 0, 0, 1, true, 91, 1e-4f);
  }
}

TEST_P(AutogradConv2dTest, WinogradF2x3EvenAndOddShapesMatchReference) {
  // Triggers Winograd F(2x2, 3x3) forward, backward-input, and backward-weight
  // on CUDA (in_c >= 16, out_c >= 16, n * tiles_hw >= 64) for both even (8x8)
  // and odd (7x5) spatial grids.
  VerifyConv2dAgainstAnalyticReference(
      GetDevice(), /*n=*/4, /*in_c=*/16, /*in_h=*/8, /*in_w=*/8, /*out_c=*/16,
      /*kh=*/3, /*kw=*/3, /*stride_h=*/1, /*stride_w=*/1, /*pad_h=*/1,
      /*pad_w=*/1, /*groups=*/1, /*use_bias=*/true, /*seed=*/101,
      /*tol=*/2e-4f);
  VerifyConv2dAgainstAnalyticReference(
      GetDevice(), /*n=*/6, /*in_c=*/16, /*in_h=*/7, /*in_w=*/5, /*out_c=*/20,
      /*kh=*/3, /*kw=*/3, /*stride_h=*/1, /*stride_w=*/1, /*pad_h=*/1,
      /*pad_w=*/1, /*groups=*/1, /*use_bias=*/false, /*seed=*/102,
      /*tol=*/2e-4f);
}

TEST_P(AutogradConv2dTest, BackwardWeightSplitKAndBatchBlockedMatchReference) {
  // Exercises Winograd Split-K BackwardWeight (p_total = 16 * 64 = 1024 ->
  // split_k > 1 on CUDA) and CPU multi-thread batch-blocked BackwardWeight.
  VerifyConv2dAgainstAnalyticReference(
      GetDevice(), /*n=*/16, /*in_c=*/16, /*in_h=*/16, /*in_w=*/16,
      /*out_c=*/16, /*kh=*/3, /*kw=*/3, /*stride_h=*/1, /*stride_w=*/1,
      /*pad_h=*/1, /*pad_w=*/1, /*groups=*/1, /*use_bias=*/false, /*seed=*/105,
      /*tol=*/5e-4f);
  // Exercises skinny-stem Packed Split-K BackwardWeight (3x3 stem, C_in=3).
  VerifyConv2dAgainstAnalyticReference(
      GetDevice(), /*n=*/32, /*in_c=*/3, /*in_h=*/32, /*in_w=*/32, /*out_c=*/8,
      /*kh=*/3, /*kw=*/3, /*stride_h=*/1, /*stride_w=*/1, /*pad_h=*/1,
      /*pad_w=*/1, /*groups=*/1, /*use_bias=*/true, /*seed=*/106,
      /*tol=*/5e-4f);
}

TEST_P(AutogradConv2dTest, Depthwise3x3TiledLargeBatchMatchesReference) {
  // Exercises halo-tiled 3x3 depthwise forward, backward-input, and Split-N
  // fused 9-accumulator backward-weight across multi-tile non-multiple-of-16
  // spatial sizes (19x17) for both stride=1 and stride=2.
  VerifyConv2dAgainstAnalyticReference(
      GetDevice(), /*n=*/8, /*in_c=*/16, /*in_h=*/19, /*in_w=*/17, /*out_c=*/16,
      /*kh=*/3, /*kw=*/3, /*stride_h=*/1, /*stride_w=*/1, /*pad_h=*/1,
      /*pad_w=*/1, /*groups=*/16, /*use_bias=*/true, /*seed=*/103,
      /*tol=*/2e-4f);
  VerifyConv2dAgainstAnalyticReference(
      GetDevice(), /*n=*/8, /*in_c=*/16, /*in_h=*/19, /*in_w=*/17, /*out_c=*/16,
      /*kh=*/3, /*kw=*/3, /*stride_h=*/2, /*stride_w=*/2, /*pad_h=*/1,
      /*pad_w=*/1, /*groups=*/16, /*use_bias=*/false, /*seed=*/104,
      /*tol=*/2e-4f);
}

TEST_P(AutogradConv2dTest, MiniVisionStackAutocastBFloat16AndFloat16) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Low-precision AMP vision stack test runs on CUDA";
  }
  for (const DataType amp_dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto net = std::make_shared<MiniVisionNet>(GetDevice());
    optimizers::SGD opt(net->NamedParameters(), /*learning_rate=*/0.05f,
                        /*momentum=*/0.9f, /*weight_decay=*/1e-4f);
    nn::CrossEntropyLoss criterion;

    std::mt19937 gen(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x_vals(static_cast<size_t>(2 * 3 * 8 * 8));
    for (float &v : x_vals) {
      v = dist(gen);
    }
    auto x = std::make_shared<Tensor>(x_vals.data(),
                                      std::vector<int64_t>{2, 3, 8, 8},
                                      DataType::kFLOAT32, GetDevice());
    auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                           DataType::kINT64, GetDevice());
    target->Fill(static_cast<int64_t>(1));

    std::shared_ptr<Tensor> loss;
    {
      AutocastGuard autocast_guard(GetDevice().type(), amp_dtype);
      const auto logits = (*net)({x})[0];
      EXPECT_EQ(logits->Dtype(), amp_dtype);
      loss = criterion({logits, target})[0];
      EXPECT_EQ(loss->Dtype(), DataType::kFLOAT32);
    }
    EXPECT_TRUE(std::isfinite(ToHostVector(loss)[0]));
    loss->Backward();
    for (const auto &[name, param] : net->NamedParameters()) {
      ASSERT_NE(param->grad(), nullptr) << "missing grad for " << name;
      EXPECT_EQ(param->grad()->Dtype(), DataType::kFLOAT32)
          << "param grad must stay FP32 for " << name;
    }
    opt.Step();
    opt.ZeroGrad();
  }
}

TEST_P(AutogradConv2dTest, FusedBackwardInputWeightMatchesSeparateKernels) {
  struct ShapeCase {
    int64_t n;
    int64_t in_c;
    int64_t in_h;
    int64_t in_w;
    int64_t out_c;
    int64_t kh;
    int64_t kw;
    int64_t stride;
    int64_t pad;
    int64_t groups;
    uint32_t seed;
  };
  const std::vector<ShapeCase> cases = {
      {4, 16, 8, 8, 32, 1, 1, 1, 0, 1, 201},    // 1x1 packed (out_hw <= 128)
      {4, 32, 4, 4, 64, 1, 1, 1, 0, 1, 202},    // 1x1 small spatial (4x4)
      {4, 16, 16, 16, 32, 3, 3, 2, 1, 1, 203},  // 3x3 stride-2 packed
      {4, 3, 16, 16, 16, 3, 3, 1, 1, 1, 204},  // 3x3 skinny stem (non-Winograd)
  };

  const Device device = GetDevice();
  std::vector<DataType> dtypes = {DataType::kFLOAT32};
  if (device.IsCUDA()) {
    dtypes.push_back(DataType::kBFLOAT16);
  }

  for (const DataType dtype : dtypes) {
    for (const auto &c : cases) {
      const int64_t out_h = (c.in_h + 2 * c.pad - c.kh) / c.stride + 1;
      const int64_t out_w = (c.in_w + 2 * c.pad - c.kw) / c.stride + 1;
      std::mt19937 gen(c.seed);
      std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

      std::vector<float> x_vals(
          static_cast<size_t>(c.n * c.in_c * c.in_h * c.in_w));
      std::vector<float> w_vals(
          static_cast<size_t>(c.out_c * (c.in_c / c.groups) * c.kh * c.kw));
      std::vector<float> dy_vals(
          static_cast<size_t>(c.n * c.out_c * out_h * out_w));
      for (float &v : x_vals) {
        v = dist(gen);
      }
      for (float &v : w_vals) {
        v = dist(gen);
      }
      for (float &v : dy_vals) {
        v = dist(gen);
      }

      const std::vector<int64_t> x_dims{c.n, c.in_c, c.in_h, c.in_w};
      const std::vector<int64_t> w_dims{c.out_c, c.in_c / c.groups, c.kh, c.kw};
      const std::vector<int64_t> dy_dims{c.n, c.out_c, out_h, out_w};

      auto x_f32 = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                            DataType::kFLOAT32, device);
      auto w_f32 = std::make_shared<Tensor>(w_vals.data(), w_dims,
                                            DataType::kFLOAT32, device);
      auto dy_f32 = std::make_shared<Tensor>(dy_vals.data(), dy_dims,
                                             DataType::kFLOAT32, device);
      auto x = (dtype == DataType::kFLOAT32)
                   ? x_f32
                   : std::make_shared<Tensor>(x_f32->To(dtype));
      auto w = (dtype == DataType::kFLOAT32)
                   ? w_f32
                   : std::make_shared<Tensor>(w_f32->To(dtype));
      auto dy = (dtype == DataType::kFLOAT32)
                    ? dy_f32
                    : std::make_shared<Tensor>(dy_f32->To(dtype));

      auto [fused_dx, fused_dw] =
          Dispatcher::Instance()
              .Call<
                  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                  {device.type(), "Conv2dBackwardInputWeight"}, x, w, dy,
                  c.stride, c.stride, c.pad, c.pad, c.groups);
      auto ref_dx = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device.type(), "Conv2dBackwardInput"}, w, dy, x_dims, c.stride,
          c.stride, c.pad, c.pad, c.groups);
      auto ref_dw = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {device.type(), "Conv2dBackwardWeight"}, x, dy, w_dims, c.stride,
          c.stride, c.pad, c.pad, c.groups);

      EXPECT_EQ(fused_dx->Dtype(), ref_dx->Dtype());
      EXPECT_EQ(fused_dw->Dtype(), ref_dw->Dtype());
      EXPECT_EQ(fused_dx->Dims(), ref_dx->Dims());
      EXPECT_EQ(fused_dw->Dims(), ref_dw->Dims());

      const float tol = (dtype == DataType::kFLOAT32) ? 1e-5f : 1e-4f;
      auto fused_dx_f32 =
          std::make_shared<Tensor>(fused_dx->To(DataType::kFLOAT32));
      auto ref_dx_f32 =
          std::make_shared<Tensor>(ref_dx->To(DataType::kFLOAT32));
      test::ExpectTensorNear(fused_dx_f32, ToHostVector(ref_dx_f32), tol);
      test::ExpectTensorNear(fused_dw, ToHostVector(ref_dw), tol);
    }
  }
}

TEST(VisionUtilsTest, ParseCudnnVisionModeHandlesAllAliases) {
  using nn::vision::CudnnVisionMode;
  using nn::vision::ParseCudnnVisionMode;

  for (const char *det :
       {"", "1", "true", "TRUE", "on", "ON", "deterministic", "det"}) {
    EXPECT_EQ(ParseCudnnVisionMode(det), CudnnVisionMode::kDeterministic)
        << "value=" << det;
  }
  for (const char *off : {"0", "false", "FALSE", "off", "OFF", "native"}) {
    EXPECT_EQ(ParseCudnnVisionMode(off), CudnnVisionMode::kOff)
        << "value=" << off;
  }
  for (const char *fast : {"fast", "FAST", "nondet", "nondeterministic"}) {
    EXPECT_EQ(ParseCudnnVisionMode(fast), CudnnVisionMode::kFast)
        << "value=" << fast;
  }
  EXPECT_EQ(ParseCudnnVisionMode("unexpected_value"),
            CudnnVisionMode::kDeterministic);
}

INFINI_TRAIN_REGISTER_TEST(AutogradConv2dTest);
