#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/conv.h"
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
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

struct ConvCase {
  const char *name;
  int64_t n;
  int64_t c_in;
  int64_t c_out;
  int64_t h_in;
  int64_t w_in;
  int64_t k_h;
  int64_t k_w;
  int64_t s_h;
  int64_t s_w;
  int64_t p_h;
  int64_t p_w;
  int64_t groups;
  bool bias;

  std::vector<int64_t> InputDims() const { return {n, c_in, h_in, w_in}; }
  std::vector<int64_t> WeightDims() const {
    return {c_out, c_in / groups, k_h, k_w};
  }
  std::vector<int64_t> OutputDims() const {
    const int64_t h_out = (h_in + 2 * p_h - k_h) / s_h + 1;
    const int64_t w_out = (w_in + 2 * p_w - k_w) / s_w + 1;
    return {n, c_out, h_out, w_out};
  }
};

struct ConvRefResult {
  std::vector<int64_t> out_dims;
  std::vector<float> y;
  std::vector<float> dx;
  std::vector<float> dw;
  std::vector<float> db;
};

std::vector<float> ToFloatVector(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  const auto *ptr = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(ptr, ptr + cpu.NumElements());
}

int64_t ReadInt64Scalar(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  return *static_cast<const int64_t *>(cpu.DataPtr());
}

double DotProduct(const std::vector<float> &a, const std::vector<float> &b) {
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return sum;
}

std::vector<float> MakePattern(size_t count, float freq, float phase,
                               float scale = 1.0f) {
  std::vector<float> vals(count);
  for (size_t i = 0; i < count; ++i) {
    vals[i] = scale * std::sin(static_cast<float>(i) * freq + phase);
  }
  return vals;
}

// Independent FP64 direct convolution reference for forward and all 3 grads.
ConvRefResult ReferenceConv2d(const ConvCase &cfg, const std::vector<float> &x,
                              const std::vector<float> &w,
                              const std::vector<float> &b,
                              const std::vector<float> &dy) {
  const int64_t h_out = (cfg.h_in + 2 * cfg.p_h - cfg.k_h) / cfg.s_h + 1;
  const int64_t w_out = (cfg.w_in + 2 * cfg.p_w - cfg.k_w) / cfg.s_w + 1;
  const int64_t c_in_g = cfg.c_in / cfg.groups;
  const int64_t c_out_g = cfg.c_out / cfg.groups;

  ConvRefResult res;
  res.out_dims = {cfg.n, cfg.c_out, h_out, w_out};
  std::vector<double> y_d(
      static_cast<size_t>(cfg.n * cfg.c_out * h_out * w_out), 0.0);
  std::vector<double> dx_d(x.size(), 0.0);
  std::vector<double> dw_d(w.size(), 0.0);
  std::vector<double> db_d(static_cast<size_t>(cfg.c_out), 0.0);

  for (int64_t bi = 0; bi < cfg.n; ++bi) {
    for (int64_t g = 0; g < cfg.groups; ++g) {
      for (int64_t oc_g = 0; oc_g < c_out_g; ++oc_g) {
        const int64_t oc = g * c_out_g + oc_g;
        for (int64_t oh = 0; oh < h_out; ++oh) {
          for (int64_t ow = 0; ow < w_out; ++ow) {
            const int64_t y_idx =
                ((bi * cfg.c_out + oc) * h_out + oh) * w_out + ow;
            const double dy_val = static_cast<double>(dy[y_idx]);
            double acc = cfg.bias ? static_cast<double>(b[oc]) : 0.0;
            if (cfg.bias) {
              db_d[oc] += dy_val;
            }
            for (int64_t ic_g = 0; ic_g < c_in_g; ++ic_g) {
              const int64_t ic = g * c_in_g + ic_g;
              for (int64_t kh = 0; kh < cfg.k_h; ++kh) {
                const int64_t ih = oh * cfg.s_h - cfg.p_h + kh;
                if (ih < 0 || ih >= cfg.h_in) {
                  continue;
                }
                for (int64_t kw = 0; kw < cfg.k_w; ++kw) {
                  const int64_t iw = ow * cfg.s_w - cfg.p_w + kw;
                  if (iw < 0 || iw >= cfg.w_in) {
                    continue;
                  }
                  const int64_t x_idx =
                      ((bi * cfg.c_in + ic) * cfg.h_in + ih) * cfg.w_in + iw;
                  const int64_t w_idx =
                      ((oc * c_in_g + ic_g) * cfg.k_h + kh) * cfg.k_w + kw;
                  acc += static_cast<double>(x[x_idx]) *
                         static_cast<double>(w[w_idx]);
                  dx_d[x_idx] += dy_val * static_cast<double>(w[w_idx]);
                  dw_d[w_idx] += dy_val * static_cast<double>(x[x_idx]);
                }
              }
            }
            y_d[y_idx] = acc;
          }
        }
      }
    }
  }

  res.y.assign(y_d.begin(), y_d.end());
  res.dx.assign(dx_d.begin(), dx_d.end());
  res.dw.assign(dw_d.begin(), dw_d.end());
  if (cfg.bias) {
    res.db.assign(db_d.begin(), db_d.end());
  }
  return res;
}

std::vector<float> NumericalGrad(const std::vector<float> &vals,
                                 const std::vector<int64_t> &dims,
                                 const std::vector<float> &grad_out,
                                 Device device,
                                 const std::function<std::shared_ptr<Tensor>(
                                     const std::shared_ptr<Tensor> &)> &fn,
                                 float eps = 1e-3f) {
  std::vector<float> num_grad(vals.size(), 0.0f);
  std::vector<float> perturbed = vals;
  for (size_t i = 0; i < vals.size(); ++i) {
    perturbed[i] = vals[i] + eps;
    auto tp = std::make_shared<Tensor>(perturbed.data(), dims,
                                       DataType::kFLOAT32, device);
    const double lp = DotProduct(ToFloatVector(fn(tp)), grad_out);

    perturbed[i] = vals[i] - eps;
    auto tm = std::make_shared<Tensor>(perturbed.data(), dims,
                                       DataType::kFLOAT32, device);
    const double lm = DotProduct(ToFloatVector(fn(tm)), grad_out);

    perturbed[i] = vals[i];
    num_grad[i] = static_cast<float>((lp - lm) / (2.0 * eps));
  }
  return num_grad;
}

class MiniCnn : public nn::CloneableModule<MiniCnn> {
 public:
  explicit MiniCnn(Device device) : CloneableModule("MiniCnn") {
    device_ = device;
    modules_["conv1"] = std::make_shared<nn::Conv2d>(
        3, 8, 3, /*stride=*/1, /*padding=*/1, /*dilation=*/1, /*groups=*/1,
        /*bias=*/false, device);
    modules_["bn1"] =
        std::make_shared<nn::BatchNorm2d>(8, 1e-5f, 0.1f, true, true, device);
    modules_["relu1"] = std::make_shared<nn::ReLU>();
    modules_["dwconv"] = std::make_shared<nn::Conv2d>(
        8, 8, 3, /*stride=*/2, /*padding=*/1, /*dilation=*/1, /*groups=*/8,
        /*bias=*/false, device);
    modules_["pwconv"] = std::make_shared<nn::Conv2d>(
        8, 16, 1, /*stride=*/1, /*padding=*/0, /*dilation=*/1, /*groups=*/1,
        /*bias=*/true, device);
    modules_["bn2"] =
        std::make_shared<nn::BatchNorm2d>(16, 1e-5f, 0.1f, true, true, device);
    modules_["relu6"] = std::make_shared<nn::ReLU6>();
    modules_["gap"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
    modules_["flatten"] = std::make_shared<nn::Flatten>(1);
    modules_["fc"] = std::make_shared<nn::Linear>(16, 4, true, device);
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    auto x = (*modules_["conv1"])(input_tensors);
    x = (*modules_["bn1"])(x);
    x = (*modules_["relu1"])(x);
    x = (*modules_["dwconv"])(x);
    x = (*modules_["pwconv"])(x);
    x = (*modules_["bn2"])(x);
    x = (*modules_["relu6"])(x);
    x = (*modules_["gap"])(x);
    x = (*modules_["flatten"])(x);
    return (*modules_["fc"])(x);
  }
};

}  // namespace

class AutogradConv2dTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradConv2dTest, ModuleMetadataConstructorsAndToDevice) {
  nn::Conv2d conv_scalar(6, 12, 3, /*stride=*/2, /*padding=*/1, /*dilation=*/1,
                         /*groups=*/2, /*bias=*/true, GetDevice());
  EXPECT_EQ(conv_scalar.in_channels(), 6);
  EXPECT_EQ(conv_scalar.out_channels(), 12);
  EXPECT_EQ(conv_scalar.kernel_size(), (std::pair<int64_t, int64_t>{3, 3}));
  EXPECT_EQ(conv_scalar.stride(), (std::pair<int64_t, int64_t>{2, 2}));
  EXPECT_EQ(conv_scalar.padding(), (std::pair<int64_t, int64_t>{1, 1}));
  EXPECT_EQ(conv_scalar.dilation(), (std::pair<int64_t, int64_t>{1, 1}));
  EXPECT_EQ(conv_scalar.groups(), 2);
  EXPECT_TRUE(conv_scalar.has_bias());

  auto named_params = conv_scalar.NamedParameters();
  ASSERT_EQ(named_params.size(), 2u);
  EXPECT_EQ(named_params[0].first, "bias");
  EXPECT_EQ(named_params[1].first, "weight");
  EXPECT_EQ(conv_scalar.parameter("weight")->Dims(),
            (std::vector<int64_t>{12, 3, 3, 3}));
  EXPECT_EQ(conv_scalar.parameter("bias")->Dims(), (std::vector<int64_t>{12}));

  // Pair constructor without bias; construct on CPU then move to GetDevice().
  nn::Conv2d conv_pair(4, 8, std::pair<int64_t, int64_t>{3, 5}, {1, 2}, {1, 2},
                       {1, 1}, /*groups=*/1, /*bias=*/false, Device());
  conv_pair.To(GetDevice());
  EXPECT_FALSE(conv_pair.has_bias());
  EXPECT_EQ(conv_pair.Parameters().size(), 1u);
  EXPECT_EQ(conv_pair.parameter("weight")->Dims(),
            (std::vector<int64_t>{8, 4, 3, 5}));
  EXPECT_EQ(conv_pair.parameter("weight")->GetDevice(), GetDevice());

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 6, 7},
                                    DataType::kFLOAT32, GetDevice());
  x->Fill(0.5f);
  auto y = conv_pair({x})[0];
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{2, 8, 6, 4}));
}

TEST_P(AutogradConv2dTest, DirectReferenceAllGeometries) {
  const std::vector<ConvCase> cases = {
      {"conv3x3_s1_p1_bias", 2, 3, 5, 6, 6, 3, 3, 1, 1, 1, 1, 1, true},
      {"conv3x3_s2_p1_nobias", 3, 4, 6, 7, 7, 3, 3, 2, 2, 1, 1, 1, false},
      {"conv1x1_s1_p0_bias_n2", 2, 4, 6, 5, 5, 1, 1, 1, 1, 0, 0, 1, true},
      {"conv1x1_s1_p0_nobias_n1", 1, 5, 4, 4, 5, 1, 1, 1, 1, 0, 0, 1, false},
      {"conv1x1_s2_p0_bias", 2, 4, 5, 6, 6, 1, 1, 2, 2, 0, 0, 1, true},
      {"depthwise_3x3_s1_p1_bias", 2, 6, 6, 6, 6, 3, 3, 1, 1, 1, 1, 6, true},
      {"depthwise_3x3_s2_p1_nobias", 2, 5, 5, 7, 6, 3, 3, 2, 2, 1, 1, 5, false},
      {"depthwise_mult2_bias", 2, 3, 6, 5, 5, 3, 3, 1, 1, 1, 1, 3, true},
      {"groups2_3x3_s1_p1_bias", 2, 4, 6, 5, 5, 3, 3, 1, 1, 1, 1, 2, true},
      {"groups4_3x3_s2_p1_nobias", 2, 8, 12, 6, 6, 3, 3, 2, 2, 1, 1, 4, false},
      {"nonsquare_k3x5_s1x2_p1x2", 2, 3, 4, 5, 7, 3, 5, 1, 2, 1, 2, 1, true},
      {"single_sample_3x3_general", 1, 4, 6, 5, 5, 3, 3, 1, 1, 1, 1, 1, true},
      // m = 4 * 32 * 32 = 4096 > kTargetElemsPerBlock (2048): exercises
      // ReducePartialsStage2Kernel for depthwise weight grad and bias grad.
      {"depthwise_3x3_stage2_m4096", 4, 4, 4, 32, 32, 3, 3, 1, 1, 1, 1, 4,
       true},
  };

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const auto x_dims = cfg.InputDims();
    const auto w_dims = cfg.WeightDims();
    const auto y_dims = cfg.OutputDims();
    const int64_t h_out = y_dims[2];
    const int64_t w_out = y_dims[3];

    auto x_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in),
                    0.37f, 0.1f, 0.8f);
    auto w_vals =
        MakePattern(static_cast<size_t>(cfg.c_out * (cfg.c_in / cfg.groups) *
                                        cfg.k_h * cfg.k_w),
                    0.53f, -0.2f, 0.6f);
    auto b_vals = cfg.bias ? MakePattern(static_cast<size_t>(cfg.c_out), 0.71f,
                                         0.3f, 0.5f)
                           : std::vector<float>{};
    auto dy_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_out * h_out * w_out),
                    0.29f, 0.4f, 0.7f);

    auto ref = ReferenceConv2d(cfg, x_vals, w_vals, b_vals, dy_vals);

    nn::Conv2d conv(cfg.c_in, cfg.c_out, {cfg.k_h, cfg.k_w}, {cfg.s_h, cfg.s_w},
                    {cfg.p_h, cfg.p_w}, {1, 1}, cfg.groups, cfg.bias,
                    GetDevice());
    conv.parameter("weight")->CopyFrom(
        Tensor(w_vals.data(), w_dims, DataType::kFLOAT32, GetDevice()));
    if (cfg.bias) {
      conv.parameter("bias")->CopyFrom(Tensor(b_vals.data(),
                                              std::vector<int64_t>{cfg.c_out},
                                              DataType::kFLOAT32, GetDevice()));
    }

    auto x = std::make_shared<Tensor>(x_vals.data(), x_dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = conv({x})[0];
    EXPECT_EQ(y->Dims(), y_dims);
    test::ExpectTensorNear(y, ref.y, 1e-4f);

    auto dy = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                       DataType::kFLOAT32, GetDevice());
    y->Backward(dy);
    test::ExpectTensorNear(x->grad(), ref.dx, 1e-4f);
    test::ExpectTensorNear(conv.parameter("weight")->grad(), ref.dw, 1e-4f);
    if (cfg.bias) {
      test::ExpectTensorNear(conv.parameter("bias")->grad(), ref.db, 1e-4f);
    }
  }
}

TEST_P(AutogradConv2dTest, NeedsInputGradPruning) {
  const ConvCase cfg{"stem_conv3x3", 2, 3, 6, 6, 6, 3, 3, 1, 1, 1, 1, 1, true};
  const auto x_dims = cfg.InputDims();
  const auto w_dims = cfg.WeightDims();
  const auto y_dims = cfg.OutputDims();

  auto x_vals = MakePattern(static_cast<size_t>(2 * 3 * 6 * 6), 0.31f, 0.2f);
  auto w_vals = MakePattern(static_cast<size_t>(6 * 3 * 3 * 3), 0.47f, -0.1f);
  auto b_vals = MakePattern(static_cast<size_t>(6), 0.67f, 0.5f);
  auto dy_vals = MakePattern(static_cast<size_t>(2 * 6 * 6 * 6), 0.23f, 0.3f);
  auto ref = ReferenceConv2d(cfg, x_vals, w_vals, b_vals, dy_vals);
  auto dy = std::make_shared<Tensor>(dy_vals.data(), y_dims, DataType::kFLOAT32,
                                     GetDevice());

  auto run_pruning_case = [&](bool req_x, bool req_w, bool req_b) {
    auto x = std::make_shared<Tensor>(x_vals.data(), x_dims, DataType::kFLOAT32,
                                      GetDevice());
    auto w = std::make_shared<Tensor>(w_vals.data(), w_dims, DataType::kFLOAT32,
                                      GetDevice());
    auto b = std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{6},
                                      DataType::kFLOAT32, GetDevice());
    if (req_x) {
      x->RequiresGrad();
    }
    if (req_w) {
      w->RequiresGrad();
    }
    if (req_b) {
      b->RequiresGrad();
    }

    auto y =
        std::make_shared<autograd::Conv2d>(std::pair<int64_t, int64_t>{1, 1},
                                           std::pair<int64_t, int64_t>{1, 1})
            ->Apply({x, w, b})[0];
    y->Backward(dy);
    if (req_x) {
      ASSERT_NE(x->grad(), nullptr);
      test::ExpectTensorNear(x->grad(), ref.dx, 1e-4f);
    } else {
      EXPECT_EQ(x->grad(), nullptr);
    }
    if (req_w) {
      ASSERT_NE(w->grad(), nullptr);
      test::ExpectTensorNear(w->grad(), ref.dw, 1e-4f);
    } else {
      EXPECT_EQ(w->grad(), nullptr);
    }
    if (req_b) {
      ASSERT_NE(b->grad(), nullptr);
      test::ExpectTensorNear(b->grad(), ref.db, 1e-4f);
    } else {
      EXPECT_EQ(b->grad(), nullptr);
    }
  };

  // Case A: input frozen (stem conv); Case B: params frozen; Case C: bias only.
  run_pruning_case(/*req_x=*/false, /*req_w=*/true, /*req_b=*/true);
  run_pruning_case(/*req_x=*/true, /*req_w=*/false, /*req_b=*/false);
  run_pruning_case(/*req_x=*/false, /*req_w=*/false, /*req_b=*/true);
}

TEST_P(AutogradConv2dTest, BackwardBitwiseDeterminism) {
  const std::vector<ConvCase> cases = {
      {"det_3x3_s1_p1", 4, 8, 12, 16, 16, 3, 3, 1, 1, 1, 1, 1, true},
      {"det_3x3_s2_p1", 4, 8, 12, 16, 16, 3, 3, 2, 2, 1, 1, 1, true},
      {"det_1x1_s1_p0", 4, 12, 16, 16, 16, 1, 1, 1, 1, 0, 0, 1, true},
      {"det_dw_3x3_s1_p1", 4, 16, 16, 16, 16, 3, 3, 1, 1, 1, 1, 16, true},
      {"det_dw_3x3_stage2_m4096", 4, 4, 4, 32, 32, 3, 3, 1, 1, 1, 1, 4, true},
      {"det_groups2_3x3", 4, 8, 12, 16, 16, 3, 3, 1, 1, 1, 1, 2, true},
  };

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const auto x_dims = cfg.InputDims();
    const auto w_dims = cfg.WeightDims();
    const auto y_dims = cfg.OutputDims();
    const int64_t h_out = y_dims[2];
    const int64_t w_out = y_dims[3];

    auto x_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in),
                    0.17f, 0.1f, 0.5f);
    auto w_vals =
        MakePattern(static_cast<size_t>(cfg.c_out * (cfg.c_in / cfg.groups) *
                                        cfg.k_h * cfg.k_w),
                    0.29f, -0.3f, 0.5f);
    auto b_vals =
        MakePattern(static_cast<size_t>(cfg.c_out), 0.43f, 0.2f, 0.5f);
    auto dy_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_out * h_out * w_out),
                    0.13f, 0.7f, 0.5f);

    auto run_once = [&]() {
      nn::Conv2d conv(cfg.c_in, cfg.c_out, {cfg.k_h, cfg.k_w},
                      {cfg.s_h, cfg.s_w}, {cfg.p_h, cfg.p_w}, {1, 1},
                      cfg.groups, true, GetDevice());
      conv.parameter("weight")->CopyFrom(
          Tensor(w_vals.data(), w_dims, DataType::kFLOAT32, GetDevice()));
      conv.parameter("bias")->CopyFrom(Tensor(b_vals.data(),
                                              std::vector<int64_t>{cfg.c_out},
                                              DataType::kFLOAT32, GetDevice()));
      auto x = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                        DataType::kFLOAT32, GetDevice());
      x->RequiresGrad();
      auto y = conv({x})[0];
      auto dy = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                         DataType::kFLOAT32, GetDevice());
      y->Backward(dy);
      return std::vector<std::vector<float>>{
          ToFloatVector(y), ToFloatVector(x->grad()),
          ToFloatVector(conv.parameter("weight")->grad()),
          ToFloatVector(conv.parameter("bias")->grad())};
    };

    auto r1 = run_once();
    auto r2 = run_once();
    EXPECT_EQ(r1[0], r2[0]);
    EXPECT_EQ(r1[1], r2[1]);
    EXPECT_EQ(r1[2], r2[2]);
    EXPECT_EQ(r1[3], r2[3]);
  }
}

TEST_P(AutogradConv2dTest, FiniteDifferenceNumericalGradients) {
  const std::vector<ConvCase> cases = {
      {"fd_3x3_s1_p1", 2, 2, 3, 4, 4, 3, 3, 1, 1, 1, 1, 1, true},
      {"fd_3x3_s2_p1", 2, 2, 3, 5, 5, 3, 3, 2, 2, 1, 1, 1, true},
      {"fd_1x1_s1_p0", 2, 3, 4, 3, 3, 1, 1, 1, 1, 0, 0, 1, true},
      {"fd_dw_3x3_s2_p1", 2, 4, 4, 5, 4, 3, 3, 2, 2, 1, 1, 4, true},
      {"fd_groups2_nonsquare", 2, 4, 4, 4, 5, 2, 3, 1, 2, 0, 1, 2, false},
  };

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const auto x_dims = cfg.InputDims();
    const auto w_dims = cfg.WeightDims();
    const auto y_dims = cfg.OutputDims();
    const int64_t h_out = y_dims[2];
    const int64_t w_out = y_dims[3];

    auto x_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in),
                    0.41f, 0.1f, 0.7f);
    auto w_vals =
        MakePattern(static_cast<size_t>(cfg.c_out * (cfg.c_in / cfg.groups) *
                                        cfg.k_h * cfg.k_w),
                    0.59f, -0.2f, 0.6f);
    auto b_vals = cfg.bias ? MakePattern(static_cast<size_t>(cfg.c_out), 0.73f,
                                         0.3f, 0.5f)
                           : std::vector<float>{};
    auto dy_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_out * h_out * w_out),
                    0.31f, 0.4f, 0.7f);

    auto x = std::make_shared<Tensor>(x_vals.data(), x_dims, DataType::kFLOAT32,
                                      GetDevice());
    auto w = std::make_shared<Tensor>(w_vals.data(), w_dims, DataType::kFLOAT32,
                                      GetDevice());
    std::shared_ptr<Tensor> b = nullptr;
    x->RequiresGrad();
    w->RequiresGrad();
    if (cfg.bias) {
      b = std::make_shared<Tensor>(b_vals.data(),
                                   std::vector<int64_t>{cfg.c_out},
                                   DataType::kFLOAT32, GetDevice());
      b->RequiresGrad();
    }

    auto make_fn = [&]() {
      return std::make_shared<autograd::Conv2d>(
          std::pair<int64_t, int64_t>{cfg.s_h, cfg.s_w},
          std::pair<int64_t, int64_t>{cfg.p_h, cfg.p_w},
          std::pair<int64_t, int64_t>{1, 1}, cfg.groups);
    };
    auto y =
        cfg.bias ? make_fn()->Apply({x, w, b})[0] : make_fn()->Apply({x, w})[0];
    auto dy = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                       DataType::kFLOAT32, GetDevice());
    y->Backward(dy);

    auto x_const = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                            DataType::kFLOAT32, GetDevice());
    auto w_const = std::make_shared<Tensor>(w_vals.data(), w_dims,
                                            DataType::kFLOAT32, GetDevice());
    std::shared_ptr<Tensor> b_const =
        cfg.bias ? std::make_shared<Tensor>(b_vals.data(),
                                            std::vector<int64_t>{cfg.c_out},
                                            DataType::kFLOAT32, GetDevice())
                 : nullptr;

    auto num_dx = NumericalGrad(
        x_vals, x_dims, dy_vals, GetDevice(),
        [&](const std::shared_ptr<Tensor> &xp) {
          return cfg.bias ? make_fn()->Apply({xp, w_const, b_const})[0]
                          : make_fn()->Apply({xp, w_const})[0];
        },
        1e-3f);
    test::ExpectTensorNear(x->grad(), num_dx, 5e-3f);

    auto num_dw = NumericalGrad(
        w_vals, w_dims, dy_vals, GetDevice(),
        [&](const std::shared_ptr<Tensor> &wp) {
          return cfg.bias ? make_fn()->Apply({x_const, wp, b_const})[0]
                          : make_fn()->Apply({x_const, wp})[0];
        },
        1e-3f);
    test::ExpectTensorNear(w->grad(), num_dw, 5e-3f);

    if (cfg.bias) {
      auto num_db = NumericalGrad(
          b_vals, std::vector<int64_t>{cfg.c_out}, dy_vals, GetDevice(),
          [&](const std::shared_ptr<Tensor> &bp) {
            return make_fn()->Apply({x_const, w_const, bp})[0];
          },
          1e-3f);
      test::ExpectTensorNear(b->grad(), num_db, 5e-3f);
    }
  }
}

TEST_P(AutogradConv2dTest, ReducedPrecisionForwardBackward) {
  const std::vector<ConvCase> cases = {
      {"general_3x3", 2, 4, 6, 6, 6, 3, 3, 1, 1, 1, 1, 1, true},
      {"pointwise_1x1", 2, 4, 6, 6, 6, 1, 1, 1, 1, 0, 0, 1, true},
      {"depthwise_3x3", 2, 6, 6, 6, 6, 3, 3, 1, 1, 1, 1, 6, true},
  };

  for (const DataType dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    const float y_tol = (dtype == DataType::kFLOAT16) ? 2e-2f : 1e-1f;
    const float dx_tol = (dtype == DataType::kFLOAT16) ? 3e-2f : 1.5e-1f;
    const float dw_tol = (dtype == DataType::kFLOAT16) ? 5e-2f : 2.5e-1f;
    for (const auto &cfg : cases) {
      SCOPED_TRACE(std::string(cfg.name) + "_" + kDataTypeToDesc.at(dtype));
      const auto x_dims = cfg.InputDims();
      const auto w_dims = cfg.WeightDims();
      const auto y_dims = cfg.OutputDims();

      auto x_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in), 0.27f,
          0.1f, 0.5f);
      auto w_vals =
          MakePattern(static_cast<size_t>(cfg.c_out * (cfg.c_in / cfg.groups) *
                                          cfg.k_h * cfg.k_w),
                      0.43f, -0.2f, 0.5f);
      auto b_vals =
          MakePattern(static_cast<size_t>(cfg.c_out), 0.61f, 0.3f, 0.5f);
      auto dy_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_out * y_dims[2] * y_dims[3]), 0.19f,
          0.4f, 0.5f);
      auto ref = ReferenceConv2d(cfg, x_vals, w_vals, b_vals, dy_vals);

      auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                             DataType::kFLOAT32, GetDevice());
      auto w_fp32 = std::make_shared<Tensor>(w_vals.data(), w_dims,
                                             DataType::kFLOAT32, GetDevice());
      auto b_fp32 = std::make_shared<Tensor>(b_vals.data(),
                                             std::vector<int64_t>{cfg.c_out},
                                             DataType::kFLOAT32, GetDevice());
      auto dy_fp32 = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                              DataType::kFLOAT32, GetDevice());
      auto x = std::make_shared<Tensor>(x_fp32->To(dtype));
      auto w = std::make_shared<Tensor>(w_fp32->To(dtype));
      auto b = std::make_shared<Tensor>(b_fp32->To(dtype));
      auto dy = std::make_shared<Tensor>(dy_fp32->To(dtype));
      x->RequiresGrad();
      w->RequiresGrad();
      b->RequiresGrad();

      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{cfg.s_h, cfg.s_w},
                   std::pair<int64_t, int64_t>{cfg.p_h, cfg.p_w},
                   std::pair<int64_t, int64_t>{1, 1}, cfg.groups)
                   ->Apply({x, w, b})[0];
      EXPECT_EQ(y->Dtype(), dtype);
      y->Backward(dy);
      EXPECT_EQ(x->grad()->Dtype(), dtype);
      EXPECT_EQ(w->grad()->Dtype(), dtype);
      EXPECT_EQ(b->grad()->Dtype(), dtype);

      test::ExpectTensorNear(
          std::make_shared<Tensor>(y->To(DataType::kFLOAT32)), ref.y, y_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)), ref.dx,
          dx_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(w->grad()->To(DataType::kFLOAT32)), ref.dw,
          dw_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(b->grad()->To(DataType::kFLOAT32)), ref.db,
          dw_tol);
    }
  }
}

TEST_P(AutogradConv2dTest, MiniCnnVerticalSliceTraining) {
  // End-to-end mini-CNN: Conv3x3 -> BN -> ReLU -> DWConv3x3 -> PWConv1x1 -> BN
  // -> ReLU6 -> GAP -> Flatten -> Linear -> CrossEntropyLoss +
  // SGD(momentum,wd).
  const int64_t n = 8;
  const int64_t c = 3;
  const int64_t h = 8;
  const int64_t w = 8;
  const std::vector<int64_t> x_dims{n, c, h, w};
  std::vector<int64_t> labels{0, 1, 2, 3, 0, 1, 2, 3};
  std::vector<float> x_vals(static_cast<size_t>(n * c * h * w));
  for (int64_t bi = 0; bi < n; ++bi) {
    const float cls = static_cast<float>(labels[bi]);
    for (int64_t ch = 0; ch < c; ++ch) {
      for (int64_t p = 0; p < h * w; ++p) {
        const size_t idx = static_cast<size_t>((bi * c + ch) * h * w + p);
        x_vals[idx] =
            std::sin(static_cast<float>(p) * 0.25f + cls * 1.1f +
                     static_cast<float>(ch) * 0.7f) +
            0.4f * (cls - 1.5f) * (ch == (labels[bi] % c) ? 1.0f : -0.5f);
      }
    }
  }

  MiniCnn model(GetDevice());
  nn::CrossEntropyLoss criterion;
  optimizers::SGD optimizer(model.Parameters(), /*learning_rate=*/0.1f,
                            /*momentum=*/0.9f, /*weight_decay=*/5e-4f);

  auto x = std::make_shared<Tensor>(x_vals.data(), x_dims, DataType::kFLOAT32,
                                    GetDevice());
  auto target_cpu =
      std::make_shared<Tensor>(std::vector<int64_t>{n}, DataType::kINT64);
  for (int64_t i = 0; i < n; ++i) {
    static_cast<int64_t *>(target_cpu->DataPtr())[i] = labels[i];
  }
  auto target = std::make_shared<Tensor>(target_cpu->To(GetDevice()));

  model.Train();
  float first_loss = 0.0f;
  float last_loss = 0.0f;
  constexpr int kSteps = 25;
  for (int step = 0; step < kSteps; ++step) {
    optimizer.ZeroGrad();
    auto logits = model({x})[0];
    ASSERT_EQ(logits->Dims(), (std::vector<int64_t>{n, 4}));
    auto loss = criterion({logits, target})[0];
    const float loss_val = ToFloatVector(loss)[0];
    ASSERT_TRUE(std::isfinite(loss_val)) << "Non-finite loss at step " << step;
    if (step == 0) {
      first_loss = loss_val;
    }
    last_loss = loss_val;
    loss->Backward();
    optimizer.Step();
  }

  EXPECT_LT(last_loss, 0.25f * first_loss)
      << "Mini-CNN failed to overfit synthetic batch: first_loss=" << first_loss
      << ", last_loss=" << last_loss;
  EXPECT_EQ(ReadInt64Scalar(model.module("bn1").buffer("num_batches_tracked")),
            kSteps);
  EXPECT_EQ(ReadInt64Scalar(model.module("bn2").buffer("num_batches_tracked")),
            kSteps);

  // Verify Eval() mode freezes BN tracking and produces finite logits.
  model.Eval();
  auto eval_logits = model({x})[0];
  for (float v : ToFloatVector(eval_logits)) {
    EXPECT_TRUE(std::isfinite(v));
  }
  EXPECT_EQ(ReadInt64Scalar(model.module("bn1").buffer("num_batches_tracked")),
            kSteps);
}

TEST_P(AutogradConv2dTest, OptimizedDepthwiseAndUnit1x1Paths) {
  // Exercises all 3x3 depthwise tile sizes (<=4x4, <=8x8, >8x8), stride=1/2,
  // odd/even spatial dims, batch sizes B=1/8/128, grouped 1x1, and pointwise
  // 1x1 (small-HW merged-N CNHW and large-HW zero-copy strided-batched) paths.
  const std::vector<ConvCase> cases = {
      {"dw_3x3_s1_p1_3x3_b1", 1, 6, 6, 3, 3, 3, 3, 1, 1, 1, 1, 6, true},
      {"dw_3x3_s1_p0_5x7_b8", 8, 5, 5, 5, 7, 3, 3, 1, 1, 0, 0, 5, true},
      {"dw_3x3_s1_p2_6x5_b2", 2, 4, 4, 6, 5, 3, 3, 1, 1, 2, 2, 4, true},
      {"dw_3x3_s1_p1_4x4_b128", 128, 4, 4, 4, 4, 3, 3, 1, 1, 1, 1, 4, true},
      {"dw_3x3_s1_p1_8x8_b128", 128, 4, 4, 8, 8, 3, 3, 1, 1, 1, 1, 4, false},
      {"dw_3x3_s1_p1_19x21_b1", 1, 4, 4, 19, 21, 3, 3, 1, 1, 1, 1, 4, true},
      {"dw_3x3_s2_p1_7x9_b8", 8, 6, 6, 7, 9, 3, 3, 2, 2, 1, 1, 6, true},
      {"dw_3x3_s2_p1_8x8_b128", 128, 4, 4, 8, 8, 3, 3, 2, 2, 1, 1, 4, false},
      {"dw_3x3_s2_p0_16x16_b8", 8, 4, 4, 16, 16, 3, 3, 2, 2, 0, 0, 4, true},
      // Grouped 1x1 (s=1, p=0, groups > 1): N=1 zero-copy and N>1 CNHW paths,
      // both vectorized (hw=16) and scalar (hw=15) spatial planes.
      {"g2_1x1_n1_4x4_bias", 1, 4, 6, 4, 4, 1, 1, 1, 1, 0, 0, 2, true},
      {"g2_1x1_n4_4x4_bias", 4, 4, 6, 4, 4, 1, 1, 1, 1, 0, 0, 2, true},
      {"g4_1x1_n4_3x5_nobias", 4, 8, 12, 3, 5, 1, 1, 1, 1, 0, 0, 4, false},
      {"g4_1x1_n1_3x5_nobias", 1, 8, 12, 3, 5, 1, 1, 1, 1, 0, 0, 4, false},
      // Small-HW pointwise 1x1 (groups=1, N>1, HW<256): routed through
      // merged-N CNHW + single GEMM + CNHW->NCHWWithBias.
      {"pw_1x1_smallhw_4x4_n8_bias", 8, 16, 24, 4, 4, 1, 1, 1, 1, 0, 0, 1,
       true},
      {"pw_1x1_smallhw_4x4_n16_nobias", 16, 16, 32, 4, 4, 1, 1, 1, 1, 0, 0, 1,
       false},
      {"pw_1x1_smallhw_8x8_n8_bias", 8, 12, 20, 8, 8, 1, 1, 1, 1, 0, 0, 1,
       true},
      {"pw_1x1_smallhw_8x8_n16_nobias", 16, 12, 24, 8, 8, 1, 1, 1, 1, 0, 0, 1,
       false},
      {"pw_1x1_smallhw_3x5_n8_bias", 8, 8, 12, 3, 5, 1, 1, 1, 1, 0, 0, 1, true},
      // Large-HW pointwise 1x1 (HW >= 256): stays on zero-copy strided-batched
      // GEMM path.
      {"pw_1x1_largehw_16x16_n4_bias", 4, 8, 12, 16, 16, 1, 1, 1, 1, 0, 0, 1,
       true},
  };

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const auto x_dims = cfg.InputDims();
    const auto w_dims = cfg.WeightDims();
    const auto y_dims = cfg.OutputDims();
    const int64_t h_out = y_dims[2];
    const int64_t w_out = y_dims[3];

    auto x_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in),
                    0.23f, 0.1f, 0.5f);
    auto w_vals =
        MakePattern(static_cast<size_t>(cfg.c_out * (cfg.c_in / cfg.groups) *
                                        cfg.k_h * cfg.k_w),
                    0.41f, -0.2f, 0.5f);
    auto b_vals = cfg.bias ? MakePattern(static_cast<size_t>(cfg.c_out), 0.59f,
                                         0.2f, 0.4f)
                           : std::vector<float>{};
    auto dy_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_out * h_out * w_out),
                    0.19f, 0.3f, 0.5f);
    auto ref = ReferenceConv2d(cfg, x_vals, w_vals, b_vals, dy_vals);

    nn::Conv2d conv(cfg.c_in, cfg.c_out, {cfg.k_h, cfg.k_w}, {cfg.s_h, cfg.s_w},
                    {cfg.p_h, cfg.p_w}, {1, 1}, cfg.groups, cfg.bias,
                    GetDevice());
    conv.parameter("weight")->CopyFrom(
        Tensor(w_vals.data(), w_dims, DataType::kFLOAT32, GetDevice()));
    if (cfg.bias) {
      conv.parameter("bias")->CopyFrom(Tensor(b_vals.data(),
                                              std::vector<int64_t>{cfg.c_out},
                                              DataType::kFLOAT32, GetDevice()));
    }
    auto x = std::make_shared<Tensor>(x_vals.data(), x_dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = conv({x})[0];
    const float tol = (cfg.n >= 128) ? 5e-4f : 1e-4f;
    test::ExpectTensorNear(y, ref.y, tol);
    auto dy = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                       DataType::kFLOAT32, GetDevice());
    y->Backward(dy);
    test::ExpectTensorNear(x->grad(), ref.dx, tol);
    test::ExpectTensorNear(conv.parameter("weight")->grad(), ref.dw, tol);
    if (cfg.bias) {
      test::ExpectTensorNear(conv.parameter("bias")->grad(), ref.db, tol);
    }
  }

  // Verify reduced-precision (BF16/FP16) on 3x3 depthwise stride=1 & stride=2
  // (including odd spatial dims), grouped 1x1, and large-HW pointwise 1x1.
  const std::vector<ConvCase> lp_cases = {
      {"lp_dw_s1_5x7", 2, 6, 6, 5, 7, 3, 3, 1, 1, 1, 1, 6, true},
      {"lp_dw_s1_16x16", 2, 4, 4, 16, 16, 3, 3, 1, 1, 1, 1, 4, true},
      {"lp_dw_s2_7x7", 2, 6, 6, 7, 7, 3, 3, 2, 2, 1, 1, 6, false},
      {"lp_g2_1x1_4x4", 4, 4, 6, 4, 4, 1, 1, 1, 1, 0, 0, 2, true},
      {"lp_pw_1x1_largehw_16x16_n4", 4, 8, 16, 16, 16, 1, 1, 1, 1, 0, 0, 1,
       true},
  };
  for (const DataType dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    const float y_tol = (dtype == DataType::kFLOAT16) ? 2e-2f : 1e-1f;
    const float dx_tol = (dtype == DataType::kFLOAT16) ? 3e-2f : 1.5e-1f;
    const float dw_tol = (dtype == DataType::kFLOAT16) ? 8e-2f : 3.5e-1f;
    for (const auto &cfg : lp_cases) {
      SCOPED_TRACE(std::string(cfg.name) + "_" + kDataTypeToDesc.at(dtype));
      const auto x_dims = cfg.InputDims();
      const auto w_dims = cfg.WeightDims();
      const auto y_dims = cfg.OutputDims();

      auto x_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in), 0.27f,
          0.1f, 0.4f);
      auto w_vals =
          MakePattern(static_cast<size_t>(cfg.c_out * (cfg.c_in / cfg.groups) *
                                          cfg.k_h * cfg.k_w),
                      0.43f, -0.2f, 0.4f);
      auto b_vals = cfg.bias ? MakePattern(static_cast<size_t>(cfg.c_out),
                                           0.61f, 0.3f, 0.4f)
                             : std::vector<float>{};
      auto dy_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_out * y_dims[2] * y_dims[3]), 0.19f,
          0.4f, 0.4f);
      auto ref = ReferenceConv2d(cfg, x_vals, w_vals, b_vals, dy_vals);

      auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                             DataType::kFLOAT32, GetDevice());
      auto w_fp32 = std::make_shared<Tensor>(w_vals.data(), w_dims,
                                             DataType::kFLOAT32, GetDevice());
      auto dy_fp32 = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                              DataType::kFLOAT32, GetDevice());
      auto x = std::make_shared<Tensor>(x_fp32->To(dtype));
      auto w = std::make_shared<Tensor>(w_fp32->To(dtype));
      auto dy = std::make_shared<Tensor>(dy_fp32->To(dtype));
      x->RequiresGrad();
      w->RequiresGrad();
      std::shared_ptr<Tensor> b = nullptr;
      std::vector<std::shared_ptr<Tensor>> inputs{x, w};
      if (cfg.bias) {
        auto b_fp32 = std::make_shared<Tensor>(b_vals.data(),
                                               std::vector<int64_t>{cfg.c_out},
                                               DataType::kFLOAT32, GetDevice());
        b = std::make_shared<Tensor>(b_fp32->To(dtype));
        b->RequiresGrad();
        inputs.push_back(b);
      }

      auto y = std::make_shared<autograd::Conv2d>(
                   std::pair<int64_t, int64_t>{cfg.s_h, cfg.s_w},
                   std::pair<int64_t, int64_t>{cfg.p_h, cfg.p_w},
                   std::pair<int64_t, int64_t>{1, 1}, cfg.groups)
                   ->Apply(inputs)[0];
      y->Backward(dy);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(y->To(DataType::kFLOAT32)), ref.y, y_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)), ref.dx,
          dx_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(w->grad()->To(DataType::kFLOAT32)), ref.dw,
          dw_tol);
      if (cfg.bias) {
        test::ExpectTensorNear(
            std::make_shared<Tensor>(b->grad()->To(DataType::kFLOAT32)), ref.db,
            dw_tol);
      }
    }
  }
}

TEST_P(AutogradConv2dTest, MultiChunkFP16BackwardWeightAvoidsOverflow) {
  SKIP_CPU();
  // Im2col scratch per sample = 64 * 9 * 128 * 128 * 2B = 18 MiB (+0.25 MiB
  // CNHW), so N=8 exceeds the 128 MiB cap (n_chunk=6, 2 chunks). Samples 0..5
  // sum to +98304 (> FP16 max 65504) and samples 6..7 sum to -98304, so exact
  // FP32 accumulation yields 0.0 whereas per-chunk FP16 accumulation overflows.
  const int64_t n = 8;
  const int64_t c_in = 64;
  const int64_t c_out = 8;
  const int64_t h = 128;
  const int64_t w = 128;
  const std::vector<int64_t> x_dims{n, c_in, h, w};
  const std::vector<int64_t> w_dims{c_out, c_in, 3, 3};
  const std::vector<int64_t> y_dims{n, c_out, h, w};

  const size_t sample_elems = static_cast<size_t>(c_in * h * w);
  std::vector<float> x_vals(static_cast<size_t>(n) * sample_elems);
  std::fill(x_vals.begin(), x_vals.begin() + 6 * sample_elems, 1.0f);
  std::fill(x_vals.begin() + 6 * sample_elems, x_vals.end(), -3.0f);

  auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                         DataType::kFLOAT32, GetDevice());
  auto w_fp32 =
      std::make_shared<Tensor>(w_dims, DataType::kFLOAT32, GetDevice());
  w_fp32->Fill(0.01f);
  auto dy_fp32 =
      std::make_shared<Tensor>(y_dims, DataType::kFLOAT32, GetDevice());
  dy_fp32->Fill(1.0f);

  for (const DataType dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
    auto x = std::make_shared<Tensor>(x_fp32->To(dtype));
    auto weight = std::make_shared<Tensor>(w_fp32->To(dtype));
    auto dy = std::make_shared<Tensor>(dy_fp32->To(dtype));
    weight->RequiresGrad();

    auto y =
        std::make_shared<autograd::Conv2d>(std::pair<int64_t, int64_t>{1, 1},
                                           std::pair<int64_t, int64_t>{1, 1})
            ->Apply({x, weight})[0];
    y->Backward(dy);
    ASSERT_NE(weight->grad(), nullptr);
    EXPECT_EQ(weight->grad()->Dtype(), dtype);
    auto dw_fp32 =
        std::make_shared<Tensor>(weight->grad()->To(DataType::kFLOAT32));
    for (float v : ToFloatVector(dw_fp32)) {
      EXPECT_TRUE(std::isfinite(v));
      EXPECT_NEAR(v, 0.0f, 1e-2f);
    }
  }
}

TEST_P(AutogradConv2dTest,
       LowPrecisionBackwardWeightAndBiasOutputFP32NoOverflow) {
  // Verifies both standard and depthwise Conv2dBackwardWeight/Bias return FP32
  // directly for FP16/BF16 inputs so scaled gradients > 65504 never overflow
  // FP16, while leaf low-precision weights still receive low-precision grad
  // through Function::BackwardPartial restoration.
  const std::vector<int64_t> x_dims{4, 4, 4, 4};
  const std::vector<int64_t> y_dims{4, 4, 4, 4};

  auto x_fp32 =
      std::make_shared<Tensor>(x_dims, DataType::kFLOAT32, GetDevice());
  x_fp32->Fill(1.0f);
  auto dy_scaled_fp32 =
      std::make_shared<Tensor>(y_dims, DataType::kFLOAT32, GetDevice());
  dy_scaled_fp32->Fill(2048.0f);  // 4*4*4 * 2048 = 131072 > FP16 max 65504.

  for (const int64_t groups : {int64_t{1}, int64_t{4}}) {
    const std::vector<int64_t> w_dims{4, 4 / groups, 3, 3};
    auto w_fp32 =
        std::make_shared<Tensor>(w_dims, DataType::kFLOAT32, GetDevice());
    w_fp32->Fill(0.1f);
    auto b_fp32 = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                           DataType::kFLOAT32, GetDevice());
    b_fp32->Fill(0.0f);

    for (const DataType dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
      auto x_low = std::make_shared<Tensor>(x_fp32->To(dtype));
      auto w_low = std::make_shared<Tensor>(w_fp32->To(dtype));
      auto b_low = std::make_shared<Tensor>(b_fp32->To(dtype));
      auto dy_scaled = std::make_shared<Tensor>(dy_scaled_fp32->To(dtype));
      x_low->RequiresGrad();
      w_low->RequiresGrad();
      b_low->RequiresGrad();

      // Raw autograd::Conv2d::Backward returns FP32 dW/dBias directly.
      auto conv_fn = std::make_shared<autograd::Conv2d>(
          std::pair<int64_t, int64_t>{1, 1}, std::pair<int64_t, int64_t>{1, 1},
          std::pair<int64_t, int64_t>{1, 1}, groups);
      conv_fn->Apply({x_low, w_low, b_low});
      auto raw_grads = conv_fn->Backward({dy_scaled});
      ASSERT_EQ(raw_grads.size(), 3u);
      EXPECT_EQ(raw_grads[0]->Dtype(), dtype);
      EXPECT_EQ(raw_grads[1]->Dtype(), DataType::kFLOAT32);
      EXPECT_EQ(raw_grads[2]->Dtype(), DataType::kFLOAT32);
      for (float v : ToFloatVector(raw_grads[1])) {
        EXPECT_TRUE(std::isfinite(v));
      }
      test::ExpectTensorNear(raw_grads[2], 131072.0f, 1.0f);

      // End-to-end autocast with FP32 master weights accumulates FP32 grads
      // without overflowing FP16.
      nn::Conv2d conv_mod(4, 4, /*kernel_size=*/3, /*stride=*/1, /*padding=*/1,
                          /*dilation=*/1, groups, /*bias=*/true, GetDevice());
      auto x_master = std::make_shared<Tensor>(x_fp32->To(DataType::kFLOAT32));
      x_master->RequiresGrad();
      std::shared_ptr<Tensor> y_amp;
      {
        AutocastGuard guard(GetDevice().type(), dtype);
        y_amp = conv_mod({x_master})[0];
        EXPECT_EQ(y_amp->Dtype(), dtype);
      }
      y_amp->Backward(dy_scaled);
      ASSERT_NE(conv_mod.parameter("weight")->grad(), nullptr);
      ASSERT_NE(conv_mod.parameter("bias")->grad(), nullptr);
      EXPECT_EQ(conv_mod.parameter("weight")->grad()->Dtype(),
                DataType::kFLOAT32);
      EXPECT_EQ(conv_mod.parameter("bias")->grad()->Dtype(),
                DataType::kFLOAT32);
      for (float v : ToFloatVector(conv_mod.parameter("weight")->grad())) {
        EXPECT_TRUE(std::isfinite(v));
      }
      test::ExpectTensorNear(conv_mod.parameter("bias")->grad(), 131072.0f,
                             1.0f);

      // Leaf low-precision parameters still receive restored low-precision
      // grads via Function::BackwardPartial.
      auto w_leaf = std::make_shared<Tensor>(w_fp32->To(dtype));
      auto b_leaf = std::make_shared<Tensor>(b_fp32->To(dtype));
      w_leaf->RequiresGrad();
      b_leaf->RequiresGrad();
      auto y_leaf = std::make_shared<autograd::Conv2d>(
                        std::pair<int64_t, int64_t>{1, 1},
                        std::pair<int64_t, int64_t>{1, 1},
                        std::pair<int64_t, int64_t>{1, 1}, groups)
                        ->Apply({x_low, w_leaf, b_leaf})[0];
      auto dy_unit = std::make_shared<Tensor>(y_dims, dtype, GetDevice());
      dy_unit->Fill(1.0f);
      y_leaf->Backward(dy_unit);
      ASSERT_NE(w_leaf->grad(), nullptr);
      ASSERT_NE(b_leaf->grad(), nullptr);
      EXPECT_EQ(w_leaf->grad()->Dtype(), dtype);
      EXPECT_EQ(b_leaf->grad()->Dtype(), dtype);
    }
  }
}

TEST_P(AutogradConv2dTest, BalancedChunkBackwardWeightReferenceAndDeterminism) {
  // Covers FP32 backward-weight on large/unaligned/odd p_cols plus CUDA
  // balanced multi-chunk accumulation, verifying FP64 reference accuracy and
  // bitwise determinism.
  const std::vector<ConvCase> cases = {
      {"large_pcols_3x3_n32_32x32", 32, 3, 16, 32, 32, 3, 3, 1, 1, 1, 1, 1,
       true},
      {"unaligned_pcols_3x3", 4, 3, 16, 17, 17, 3, 3, 1, 1, 1, 1, 1, true},
      {"odd_pcols_3x3", 3, 3, 16, 15, 17, 3, 3, 1, 1, 1, 1, 1, false},
  };

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const auto x_dims = cfg.InputDims();
    const auto w_dims = cfg.WeightDims();
    const auto y_dims = cfg.OutputDims();
    const int64_t h_out = y_dims[2];
    const int64_t w_out = y_dims[3];

    auto x_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in),
                    0.23f, 0.1f, 0.4f);
    auto w_vals = MakePattern(
        static_cast<size_t>(cfg.c_out * cfg.c_in * cfg.k_h * cfg.k_w), 0.41f,
        -0.2f, 0.4f);
    auto b_vals = cfg.bias ? MakePattern(static_cast<size_t>(cfg.c_out), 0.59f,
                                         0.2f, 0.3f)
                           : std::vector<float>{};
    auto dy_vals =
        MakePattern(static_cast<size_t>(cfg.n * cfg.c_out * h_out * w_out),
                    0.19f, 0.3f, 0.4f);
    auto ref = ReferenceConv2d(cfg, x_vals, w_vals, b_vals, dy_vals);

    auto run_once = [&]() {
      nn::Conv2d conv(cfg.c_in, cfg.c_out, {cfg.k_h, cfg.k_w},
                      {cfg.s_h, cfg.s_w}, {cfg.p_h, cfg.p_w}, {1, 1},
                      cfg.groups, cfg.bias, GetDevice());
      conv.parameter("weight")->CopyFrom(
          Tensor(w_vals.data(), w_dims, DataType::kFLOAT32, GetDevice()));
      if (cfg.bias) {
        conv.parameter("bias")->CopyFrom(
            Tensor(b_vals.data(), std::vector<int64_t>{cfg.c_out},
                   DataType::kFLOAT32, GetDevice()));
      }
      auto x = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                        DataType::kFLOAT32, GetDevice());
      x->RequiresGrad();
      auto y = conv({x})[0];
      auto dy = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                         DataType::kFLOAT32, GetDevice());
      y->Backward(dy);
      const float tol = (cfg.n >= 32) ? 5e-4f : 1e-4f;
      test::ExpectTensorNear(y, ref.y, tol);
      test::ExpectTensorNear(x->grad(), ref.dx, tol);
      test::ExpectTensorNear(conv.parameter("weight")->grad(), ref.dw, tol);
      if (cfg.bias) {
        test::ExpectTensorNear(conv.parameter("bias")->grad(), ref.db, tol);
      }
      return ToFloatVector(conv.parameter("weight")->grad());
    };

    auto dw1 = run_once();
    auto dw2 = run_once();
    EXPECT_EQ(dw1, dw2);
  }

  // CUDA balanced multi-chunk backward-weight with odd spatial dims:
  // n=63, c_in=16, c_out=16, 63x63 (hw=3969 odd) splits into balanced chunks
  // (32, 31) and verifies exact beta=1.0 multi-chunk accumulation.
  if (GetDevice().IsCUDA()) {
    const int64_t n = 63;
    const int64_t c_in = 16;
    const int64_t c_out = 16;
    const int64_t h = 63;
    const int64_t w = 63;
    const std::vector<int64_t> x_dims{n, c_in, h, w};
    const std::vector<int64_t> w_dims{c_out, c_in, 3, 3};
    const std::vector<int64_t> y_dims{n, c_out, h, w};
    const size_t sample_elems = static_cast<size_t>(c_in * h * w);
    std::vector<float> x_vals(static_cast<size_t>(n) * sample_elems);
    std::fill(x_vals.begin(), x_vals.begin() + 32 * sample_elems, 1.0f);
    std::fill(x_vals.begin() + 32 * sample_elems, x_vals.end(), 2.0f);

    auto x = std::make_shared<Tensor>(x_vals.data(), x_dims, DataType::kFLOAT32,
                                      GetDevice());
    auto weight =
        std::make_shared<Tensor>(w_dims, DataType::kFLOAT32, GetDevice());
    weight->Fill(0.01f);
    weight->RequiresGrad();
    auto dy = std::make_shared<Tensor>(y_dims, DataType::kFLOAT32, GetDevice());
    dy->Fill(1.0f);

    auto y =
        std::make_shared<autograd::Conv2d>(std::pair<int64_t, int64_t>{1, 1},
                                           std::pair<int64_t, int64_t>{1, 1})
            ->Apply({x, weight})[0];
    y->Backward(dy);
    ASSERT_NE(weight->grad(), nullptr);

    std::vector<float> expected_dw(static_cast<size_t>(c_out * c_in * 9));
    for (int64_t oc = 0; oc < c_out; ++oc) {
      for (int64_t ic = 0; ic < c_in; ++ic) {
        for (int64_t kh = 0; kh < 3; ++kh) {
          const int64_t valid_h = (kh == 1) ? h : (h - 1);
          for (int64_t kw = 0; kw < 3; ++kw) {
            const int64_t valid_w = (kw == 1) ? w : (w - 1);
            const int64_t idx = ((oc * c_in + ic) * 3 + kh) * 3 + kw;
            expected_dw[idx] = static_cast<float>(94 * valid_h * valid_w);
          }
        }
      }
    }
    test::ExpectTensorNear(weight->grad(), expected_dw, 1e-1f);
  }
}

TEST_P(AutogradConv2dTest, Vectorized3x3S1P1AndStride2QuadFastPaths) {
  // Exercises vectorized 3x3 s=1 p=1 Col2Im/Im2Col (including w=4 Vec4
  // fallback for BF16/FP16, w=8 Vec8, and odd w=5 scalar fallback), packed
  // single-Tensor chunk workspace, and 2x2-quad DW 3x3 s=2 dX (even vs odd).
  const std::vector<ConvCase> cases = {
      {"std_3x3_s1p1_4x4", 2, 4, 4, 4, 4, 3, 3, 1, 1, 1, 1, 1, true},
      {"std_3x3_s1p1_8x8", 2, 4, 4, 8, 8, 3, 3, 1, 1, 1, 1, 1, true},
      {"std_3x3_s1p1_odd_5x5", 2, 4, 4, 5, 5, 3, 3, 1, 1, 1, 1, 1, false},
      {"dw_3x3_s2p1_quad_16x16", 2, 8, 8, 16, 16, 3, 3, 2, 2, 1, 1, 8, true},
      {"dw_3x3_s2p1_quad_2x2", 2, 4, 4, 2, 2, 3, 3, 2, 2, 1, 1, 4, false},
      {"dw_3x3_s2p1_odd_7x7", 2, 4, 4, 7, 7, 3, 3, 2, 2, 1, 1, 4, true},
  };

  for (const DataType dtype :
       {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
    const float y_tol = (dtype == DataType::kFLOAT32)
                            ? 2e-5f
                            : (dtype == DataType::kFLOAT16 ? 2e-2f : 8e-2f);
    const float dx_tol = (dtype == DataType::kFLOAT32)
                             ? 2e-5f
                             : (dtype == DataType::kFLOAT16 ? 3e-2f : 1e-1f);
    const float dw_tol = (dtype == DataType::kFLOAT32)
                             ? 5e-5f
                             : (dtype == DataType::kFLOAT16 ? 6e-2f : 2e-1f);
    for (const auto &cfg : cases) {
      SCOPED_TRACE(cfg.name);
      const auto x_dims = cfg.InputDims();
      const auto w_dims = cfg.WeightDims();
      const auto y_dims = cfg.OutputDims();

      auto x_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in), 0.27f,
          0.1f, 0.5f);
      auto w_vals =
          MakePattern(static_cast<size_t>(cfg.c_out * (cfg.c_in / cfg.groups) *
                                          cfg.k_h * cfg.k_w),
                      0.41f, -0.15f, 0.4f);
      auto b_vals = cfg.bias ? MakePattern(static_cast<size_t>(cfg.c_out),
                                           0.53f, 0.2f, 0.3f)
                             : std::vector<float>{};
      auto dy_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_out * y_dims[2] * y_dims[3]), 0.23f,
          0.3f, 0.4f);
      auto ref = ReferenceConv2d(cfg, x_vals, w_vals, b_vals, dy_vals);

      struct RunResult {
        std::shared_ptr<Tensor> y;
        std::shared_ptr<Tensor> gx;
        std::shared_ptr<Tensor> gw;
        std::shared_ptr<Tensor> gb;
      };
      auto run_once = [&]() {
        auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                               DataType::kFLOAT32, GetDevice());
        auto w_fp32 = std::make_shared<Tensor>(w_vals.data(), w_dims,
                                               DataType::kFLOAT32, GetDevice());
        auto dy_fp32 = std::make_shared<Tensor>(
            dy_vals.data(), y_dims, DataType::kFLOAT32, GetDevice());
        auto x = std::make_shared<Tensor>(x_fp32->To(dtype));
        auto w = std::make_shared<Tensor>(w_fp32->To(dtype));
        auto dy = std::make_shared<Tensor>(dy_fp32->To(dtype));
        x->RequiresGrad();
        w->RequiresGrad();
        std::shared_ptr<Tensor> b = nullptr;
        std::vector<std::shared_ptr<Tensor>> inputs{x, w};
        if (cfg.bias) {
          auto b_fp32 = std::make_shared<Tensor>(
              b_vals.data(), std::vector<int64_t>{cfg.c_out},
              DataType::kFLOAT32, GetDevice());
          b = std::make_shared<Tensor>(b_fp32->To(dtype));
          b->RequiresGrad();
          inputs.push_back(b);
        }
        auto y = std::make_shared<autograd::Conv2d>(
                     std::pair<int64_t, int64_t>{cfg.s_h, cfg.s_w},
                     std::pair<int64_t, int64_t>{cfg.p_h, cfg.p_w},
                     std::pair<int64_t, int64_t>{1, 1}, cfg.groups)
                     ->Apply(inputs)[0];
        y->Backward(dy);
        return RunResult{y, x->grad(), w->grad(), b ? b->grad() : nullptr};
      };

      auto [y, gx, gw, gb] = run_once();
      test::ExpectTensorNear(
          std::make_shared<Tensor>(y->To(DataType::kFLOAT32)), ref.y, y_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(gx->To(DataType::kFLOAT32)), ref.dx, dx_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(gw->To(DataType::kFLOAT32)), ref.dw, dw_tol);
      if (cfg.bias) {
        test::ExpectTensorNear(
            std::make_shared<Tensor>(gb->To(DataType::kFLOAT32)), ref.db,
            dw_tol);
      }

      // Bitwise determinism across repeated invocations.
      auto [y2, gx2, gw2, gb2] = run_once();
      EXPECT_EQ(
          ToFloatVector(std::make_shared<Tensor>(y->To(DataType::kFLOAT32))),
          ToFloatVector(std::make_shared<Tensor>(y2->To(DataType::kFLOAT32))));
      EXPECT_EQ(
          ToFloatVector(std::make_shared<Tensor>(gx->To(DataType::kFLOAT32))),
          ToFloatVector(std::make_shared<Tensor>(gx2->To(DataType::kFLOAT32))));
    }
  }
}

TEST_P(AutogradConv2dTest, ZeroCopyLowPrecisionPointwise) {
  // Exercises BF16/FP16 zero-copy 1x1 pointwise Fwd/dX GEMM for 8-aligned
  // hw >= 64 (8x8), the unaligned 9x9 fallback, and merged-N dW on hw >= 256
  // (16x16 / 32x32) with large batches.
  const std::vector<ConvCase> cases = {
      {"pw_8x8_expand", 4, 16, 32, 8, 8, 1, 1, 1, 1, 0, 0, 1, true},
      {"pw_8x8_project", 4, 32, 16, 8, 8, 1, 1, 1, 1, 0, 0, 1, false},
      {"pw_9x9_unaligned_fallback", 4, 16, 16, 9, 9, 1, 1, 1, 1, 0, 0, 1, true},
      {"pw_16x16_merged_dw", 4, 8, 16, 16, 16, 1, 1, 1, 1, 0, 0, 1, false},
  };

  for (const DataType dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
    const float y_tol = (dtype == DataType::kFLOAT16) ? 2e-2f : 8e-2f;
    const float dw_tol = (dtype == DataType::kFLOAT16) ? 6e-2f : 2.5e-1f;
    for (const auto &cfg : cases) {
      SCOPED_TRACE(cfg.name);
      const auto x_dims = cfg.InputDims();
      const auto w_dims = cfg.WeightDims();
      const auto y_dims = cfg.OutputDims();
      auto x_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in), 0.29f,
          0.1f, 0.35f);
      auto w_vals = MakePattern(static_cast<size_t>(cfg.c_out * cfg.c_in),
                                0.43f, -0.1f, 0.35f);
      auto b_vals = cfg.bias ? MakePattern(static_cast<size_t>(cfg.c_out),
                                           0.57f, 0.1f, 0.3f)
                             : std::vector<float>{};
      auto dy_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_out * y_dims[2] * y_dims[3]), 0.19f,
          0.2f, 0.35f);
      auto ref = ReferenceConv2d(cfg, x_vals, w_vals, b_vals, dy_vals);

      auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                             DataType::kFLOAT32, GetDevice());
      auto w_fp32 = std::make_shared<Tensor>(w_vals.data(), w_dims,
                                             DataType::kFLOAT32, GetDevice());
      auto dy_fp32 = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                              DataType::kFLOAT32, GetDevice());
      auto x = std::make_shared<Tensor>(x_fp32->To(dtype));
      auto w = std::make_shared<Tensor>(w_fp32->To(dtype));
      auto dy = std::make_shared<Tensor>(dy_fp32->To(dtype));
      x->RequiresGrad();
      w->RequiresGrad();
      std::vector<std::shared_ptr<Tensor>> inputs{x, w};
      std::shared_ptr<Tensor> b = nullptr;
      if (cfg.bias) {
        auto b_fp32 = std::make_shared<Tensor>(b_vals.data(),
                                               std::vector<int64_t>{cfg.c_out},
                                               DataType::kFLOAT32, GetDevice());
        b = std::make_shared<Tensor>(b_fp32->To(dtype));
        b->RequiresGrad();
        inputs.push_back(b);
      }
      auto y =
          std::make_shared<autograd::Conv2d>(std::pair<int64_t, int64_t>{1, 1},
                                             std::pair<int64_t, int64_t>{0, 0})
              ->Apply(inputs)[0];
      y->Backward(dy);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(y->To(DataType::kFLOAT32)), ref.y, y_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)), ref.dx,
          y_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(w->grad()->To(DataType::kFLOAT32)), ref.dw,
          dw_tol);
    }
  }

  if (GetDevice().IsCUDA()) {
    // CUDA-only large shapes: MobileNetV2 8x8 (64->384, 384->64), 32x32
    // (n=128, 24->144), and 16x16 large-N (n=300, n=257) merged-N dW.
    struct CudaPwCase {
      const char *name;
      int64_t n;
      int64_t c_in;
      int64_t c_out;
      int64_t hw;
    };
    const std::vector<CudaPwCase> cuda_cases = {
        {"mbv2_8x8_64_384", 8, 64, 384, 8},
        {"mbv2_8x8_384_64", 8, 384, 64, 8},
        {"mbv2_32x32_24_144_n128", 128, 24, 144, 32},
        {"pw_16x16_16_32_n300_multichunk", 300, 16, 32, 16},
        {"pw_16x16_8_16_n257_tail1", 257, 8, 16, 16},
    };
    for (const DataType dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
      for (const auto &cfg : cuda_cases) {
        SCOPED_TRACE(cfg.name);
        const std::vector<int64_t> x_dims{cfg.n, cfg.c_in, cfg.hw, cfg.hw};
        const std::vector<int64_t> w_dims{cfg.c_out, cfg.c_in, 1, 1};
        const std::vector<int64_t> y_dims{cfg.n, cfg.c_out, cfg.hw, cfg.hw};
        const size_t x_sample = static_cast<size_t>(cfg.c_in * cfg.hw * cfg.hw);
        std::vector<float> x_vals(static_cast<size_t>(cfg.n) * x_sample, 0.25f);
        // Split sample values so dW must reduce over every sample (including
        // those past index 256) to match the exact analytical value.
        if (cfg.n > 256) {
          std::fill(x_vals.begin() + 256 * x_sample, x_vals.end(), 0.5f);
        }
        auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                               DataType::kFLOAT32, GetDevice());
        auto x = std::make_shared<Tensor>(x_fp32->To(dtype));
        auto w = std::make_shared<Tensor>(w_dims, dtype, GetDevice());
        w->Fill(0.125f);
        auto dy = std::make_shared<Tensor>(y_dims, dtype, GetDevice());
        dy->Fill(0.5f);
        x->RequiresGrad();
        w->RequiresGrad();
        auto y = std::make_shared<autograd::Conv2d>(
                     std::pair<int64_t, int64_t>{1, 1},
                     std::pair<int64_t, int64_t>{0, 0})
                     ->Apply({x, w})[0];
        y->Backward(dy);
        const double x_sum = (cfg.n > 256)
                                 ? (256.0 * 0.25 + (cfg.n - 256) * 0.5)
                                 : (static_cast<double>(cfg.n) * 0.25);
        const float expected_dw = static_cast<float>(
            x_sum * static_cast<double>(cfg.hw * cfg.hw) * 0.5);
        const float expected_dx = static_cast<float>(cfg.c_out) * 0.125f * 0.5f;
        test::ExpectTensorNear(
            std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)),
            expected_dx, 5e-2f);
        test::ExpectTensorNear(
            std::make_shared<Tensor>(w->grad()->To(DataType::kFLOAT32)),
            expected_dw, std::max(1.0f, expected_dw * 1e-2f));
      }
    }
  }
}

TEST_P(AutogradConv2dTest, Col2Im3x3S2P1QuadAndTransposedDW) {
  // Exercises 0-ULP Col2Im 3x3 s=2 p=1 quad fast-path (even vs odd fallback),
  // aligned transposed dW GEMM for unaligned k_size (c_in=3 -> k_size=27,
  // groups=1 and groups=2), and multi-chunk ComputeChunkBatchSize splits.
  const std::vector<ConvCase> cases = {
      {"s2p1_quad_8x8", 2, 4, 8, 8, 8, 3, 3, 2, 2, 1, 1, 1, true},
      {"s2p1_quad_2x2", 2, 4, 8, 2, 2, 3, 3, 2, 2, 1, 1, 1, false},
      {"s2p1_odd_7x7_fallback", 2, 4, 8, 7, 7, 3, 3, 2, 2, 1, 1, 1, true},
      {"stem_k27_cout32", 2, 3, 32, 8, 8, 3, 3, 1, 1, 1, 1, 1, true},
      {"stem_k27_cout64", 2, 3, 64, 8, 8, 3, 3, 1, 1, 1, 1, 1, false},
      {"grouped_k27_g2_cout16", 2, 6, 16, 8, 8, 3, 3, 1, 1, 1, 1, 2, true},
  };

  for (const DataType dtype :
       {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
    const float y_tol = (dtype == DataType::kFLOAT32)
                            ? 3e-5f
                            : (dtype == DataType::kFLOAT16 ? 2e-2f : 8e-2f);
    const float dx_tol = (dtype == DataType::kFLOAT32)
                             ? 3e-5f
                             : (dtype == DataType::kFLOAT16 ? 3e-2f : 1e-1f);
    const float dw_tol = (dtype == DataType::kFLOAT32)
                             ? 1e-4f
                             : (dtype == DataType::kFLOAT16 ? 6e-2f : 2.5e-1f);
    for (const auto &cfg : cases) {
      SCOPED_TRACE(cfg.name);
      const auto x_dims = cfg.InputDims();
      const auto w_dims = cfg.WeightDims();
      const auto y_dims = cfg.OutputDims();
      auto x_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_in * cfg.h_in * cfg.w_in), 0.31f,
          0.1f, 0.4f);
      auto w_vals =
          MakePattern(static_cast<size_t>(cfg.c_out * (cfg.c_in / cfg.groups) *
                                          cfg.k_h * cfg.k_w),
                      0.37f, -0.15f, 0.4f);
      auto b_vals = cfg.bias ? MakePattern(static_cast<size_t>(cfg.c_out),
                                           0.47f, 0.1f, 0.3f)
                             : std::vector<float>{};
      auto dy_vals = MakePattern(
          static_cast<size_t>(cfg.n * cfg.c_out * y_dims[2] * y_dims[3]), 0.17f,
          0.25f, 0.4f);
      auto ref = ReferenceConv2d(cfg, x_vals, w_vals, b_vals, dy_vals);

      auto run_once = [&]() {
        auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                               DataType::kFLOAT32, GetDevice());
        auto w_fp32 = std::make_shared<Tensor>(w_vals.data(), w_dims,
                                               DataType::kFLOAT32, GetDevice());
        auto dy_fp32 = std::make_shared<Tensor>(
            dy_vals.data(), y_dims, DataType::kFLOAT32, GetDevice());
        auto x = std::make_shared<Tensor>(x_fp32->To(dtype));
        auto w = std::make_shared<Tensor>(w_fp32->To(dtype));
        auto dy = std::make_shared<Tensor>(dy_fp32->To(dtype));
        x->RequiresGrad();
        w->RequiresGrad();
        std::vector<std::shared_ptr<Tensor>> inputs{x, w};
        if (cfg.bias) {
          auto b_fp32 = std::make_shared<Tensor>(
              b_vals.data(), std::vector<int64_t>{cfg.c_out},
              DataType::kFLOAT32, GetDevice());
          auto b = std::make_shared<Tensor>(b_fp32->To(dtype));
          b->RequiresGrad();
          inputs.push_back(b);
        }
        auto y = std::make_shared<autograd::Conv2d>(
                     std::pair<int64_t, int64_t>{cfg.s_h, cfg.s_w},
                     std::pair<int64_t, int64_t>{cfg.p_h, cfg.p_w},
                     std::pair<int64_t, int64_t>{1, 1}, cfg.groups)
                     ->Apply(inputs)[0];
        y->Backward(dy);
        test::ExpectTensorNear(
            std::make_shared<Tensor>(y->To(DataType::kFLOAT32)), ref.y, y_tol);
        return std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>{
            x->grad(), w->grad()};
      };

      auto [gx1, gw1] = run_once();
      auto [gx2, gw2] = run_once();
      test::ExpectTensorNear(
          std::make_shared<Tensor>(gx1->To(DataType::kFLOAT32)), ref.dx,
          dx_tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(gw1->To(DataType::kFLOAT32)), ref.dw,
          dw_tol);
      EXPECT_EQ(
          ToFloatVector(std::make_shared<Tensor>(gx1->To(DataType::kFLOAT32))),
          ToFloatVector(std::make_shared<Tensor>(gx2->To(DataType::kFLOAT32))));
      EXPECT_EQ(
          ToFloatVector(std::make_shared<Tensor>(gw1->To(DataType::kFLOAT32))),
          ToFloatVector(std::make_shared<Tensor>(gw2->To(DataType::kFLOAT32))));
    }
  }

  if (GetDevice().IsCUDA()) {
    // Larger CUDA s=2 p=1 even (32->16) and odd (31->16) fallback check.
    for (const int64_t hw : {int64_t{32}, int64_t{31}}) {
      const std::vector<int64_t> x_dims{4, 16, hw, hw};
      const std::vector<int64_t> w_dims{32, 16, 3, 3};
      const int64_t h_out = (hw + 2 - 3) / 2 + 1;
      const std::vector<int64_t> y_dims{4, 32, h_out, h_out};
      auto x_vals = MakePattern(static_cast<size_t>(4 * 16 * hw * hw), 0.23f,
                                0.05f, 0.3f);
      auto w_vals =
          MakePattern(static_cast<size_t>(32 * 16 * 9), 0.41f, -0.1f, 0.3f);
      auto dy_vals = MakePattern(static_cast<size_t>(4 * 32 * h_out * h_out),
                                 0.19f, 0.1f, 0.3f);
      auto x_cpu = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                            DataType::kFLOAT32, Device());
      auto w_cpu = std::make_shared<Tensor>(w_vals.data(), w_dims,
                                            DataType::kFLOAT32, Device());
      auto dy_cpu = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                             DataType::kFLOAT32, Device());
      x_cpu->RequiresGrad();
      auto y_cpu =
          std::make_shared<autograd::Conv2d>(std::pair<int64_t, int64_t>{2, 2},
                                             std::pair<int64_t, int64_t>{1, 1})
              ->Apply({x_cpu, w_cpu})[0];
      y_cpu->Backward(dy_cpu);

      auto x_cu = std::make_shared<Tensor>(x_vals.data(), x_dims,
                                           DataType::kFLOAT32, GetDevice());
      auto w_cu = std::make_shared<Tensor>(w_vals.data(), w_dims,
                                           DataType::kFLOAT32, GetDevice());
      auto dy_cu = std::make_shared<Tensor>(dy_vals.data(), y_dims,
                                            DataType::kFLOAT32, GetDevice());
      x_cu->RequiresGrad();
      auto y_cu =
          std::make_shared<autograd::Conv2d>(std::pair<int64_t, int64_t>{2, 2},
                                             std::pair<int64_t, int64_t>{1, 1})
              ->Apply({x_cu, w_cu})[0];
      y_cu->Backward(dy_cu);
      test::ExpectTensorNear(x_cu->grad(), ToFloatVector(x_cpu->grad()), 1e-4f);
    }

    // CUDA multi-chunk unaligned k_size=27 stem (bs=128) across FP32/BF16/FP16.
    for (const DataType dtype :
         {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
      const int64_t n = 128;
      const int64_t h = 32;
      const int64_t w = 32;
      auto x = std::make_shared<Tensor>(std::vector<int64_t>{n, 3, h, w}, dtype,
                                        GetDevice());
      x->Fill(0.5f);
      auto wt = std::make_shared<Tensor>(std::vector<int64_t>{64, 3, 3, 3},
                                         dtype, GetDevice());
      wt->Fill(0.125f);
      wt->RequiresGrad();
      auto dy = std::make_shared<Tensor>(std::vector<int64_t>{n, 64, h, w},
                                         dtype, GetDevice());
      dy->Fill(0.25f);
      auto conv_fn = std::make_shared<autograd::Conv2d>(
          std::pair<int64_t, int64_t>{1, 1}, std::pair<int64_t, int64_t>{1, 1});
      conv_fn->Apply({x, wt});
      auto raw_grads = conv_fn->Backward({dy});
      ASSERT_EQ(raw_grads.size(), 2u);
      EXPECT_EQ(raw_grads[1]->Dtype(), DataType::kFLOAT32);
      std::vector<float> expected_dw(64 * 27);
      for (int64_t oc = 0; oc < 64; ++oc) {
        for (int64_t ic = 0; ic < 3; ++ic) {
          for (int64_t kh = 0; kh < 3; ++kh) {
            const int64_t vh = (kh == 1) ? h : (h - 1);
            for (int64_t kw = 0; kw < 3; ++kw) {
              const int64_t vw = (kw == 1) ? w : (w - 1);
              expected_dw[((oc * 3 + ic) * 3 + kh) * 3 + kw] =
                  static_cast<float>(n * vh * vw) * 0.5f * 0.25f;
            }
          }
        }
      }
      test::ExpectTensorNear(raw_grads[1], expected_dw, 1e-1f);
    }

    // CUDA multi-chunk ComputeChunkBatchSize on rn18_l1 (c=64, 32x32) for
    // prime n=97 ([49, 48]), n=128 ([44, 44, 40]), and n=256 ([44x5, 36]).
    for (const int64_t n : {int64_t{97}, int64_t{128}, int64_t{256}}) {
      const int64_t c = 64;
      const int64_t h = 32;
      const int64_t w = 32;
      auto x = std::make_shared<Tensor>(std::vector<int64_t>{n, c, h, w},
                                        DataType::kFLOAT32, GetDevice());
      x->Fill(0.25f);
      auto wt = std::make_shared<Tensor>(std::vector<int64_t>{c, c, 3, 3},
                                         DataType::kFLOAT32, GetDevice());
      wt->Fill(0.0625f);
      x->RequiresGrad();
      wt->RequiresGrad();
      auto dy = std::make_shared<Tensor>(std::vector<int64_t>{n, c, h, w},
                                         DataType::kFLOAT32, GetDevice());
      dy->Fill(0.5f);
      auto y =
          std::make_shared<autograd::Conv2d>(std::pair<int64_t, int64_t>{1, 1},
                                             std::pair<int64_t, int64_t>{1, 1})
              ->Apply({x, wt})[0];
      y->Backward(dy);
      std::vector<float> expected_dw(static_cast<size_t>(c * c * 9));
      for (int64_t oc = 0; oc < c; ++oc) {
        for (int64_t ic = 0; ic < c; ++ic) {
          for (int64_t kh = 0; kh < 3; ++kh) {
            const int64_t vh = (kh == 1) ? h : (h - 1);
            for (int64_t kw = 0; kw < 3; ++kw) {
              const int64_t vw = (kw == 1) ? w : (w - 1);
              expected_dw[((oc * c + ic) * 3 + kh) * 3 + kw] =
                  static_cast<float>(n * vh * vw) * 0.25f * 0.5f;
            }
          }
        }
      }
      test::ExpectTensorNear(wt->grad(), expected_dw, 5e-1f);
      // Center pixels (1..30, 1..30) receive all 9 taps: c * 9 * 0.0625 * 0.5.
      auto dx_vec = ToFloatVector(x->grad());
      EXPECT_NEAR(dx_vec[1 * w + 1], static_cast<float>(c * 9) * 0.0625f * 0.5f,
                  1e-3f);
      // Corner pixel (0, 0) receives 4 taps.
      EXPECT_NEAR(dx_vec[0], static_cast<float>(c * 4) * 0.0625f * 0.5f, 1e-3f);
    }
  }
}

TEST_P(AutogradConv2dTest, FusedBackwardMatchesSeparateKernels) {
  // Fused Conv2dBackward must be bitwise identical to the standalone
  // Conv2dBackwardInput + Conv2dBackwardWeight kernels on the shared-transpose
  // path (single and multi-chunk, cur_n == 1 tail, 3x3 s1/s2, 1x1 s2, 1x1
  // pointwise hw=16, grouped, k_size=27 stem) and on every fallback
  // (depthwise, zero-copy pointwise, mixed input/weight dtypes).
  struct FusedCase {
    const char *name;
    int64_t n;
    int64_t c_in;
    int64_t c_out;
    int64_t hw;
    int64_t k;
    int64_t stride;
    int64_t pad;
    int64_t groups;
    bool cuda_only;
    bool fp32_only;
  };
  const std::vector<FusedCase> cases = {
      {"3x3_s1", 4, 8, 16, 8, 3, 1, 1, 1, false, false},
      {"3x3_s2", 4, 8, 16, 8, 3, 2, 1, 1, false, false},
      {"1x1_s2_downsample", 4, 8, 16, 8, 1, 2, 0, 1, false, false},
      {"1x1_pw_hw16", 4, 16, 32, 4, 1, 1, 0, 1, false, false},
      {"grouped_g2", 4, 8, 16, 8, 3, 1, 1, 2, false, false},
      {"stem_k27", 4, 3, 64, 8, 3, 1, 1, 1, false, false},
      {"depthwise_fallback", 4, 8, 8, 8, 3, 1, 1, 8, false, false},
      {"pw_zero_copy_fallback", 4, 16, 32, 16, 1, 1, 0, 1, false, false},
      // rn18_l1 chunks: n=97 FP32 [49, 48] / BF16+FP16 [97]; n=128 FP32
      // [44, 44, 40] / BF16+FP16 [64, 64].
      {"rn18_l1_n97", 97, 64, 64, 32, 3, 1, 1, 1, true, false},
      {"rn18_l1_n128", 128, 64, 64, 32, 3, 1, 1, 1, true, false},
      {"stem_k27_n128", 128, 3, 64, 32, 3, 1, 1, 1, true, false},
      // Multi-chunk accumulation through the transposed stem dW buffer:
      // FP32 [6, 6, 4], BF16/FP16 [8, 8].
      {"stem_k27_n16_hw224", 16, 3, 64, 224, 3, 1, 1, 1, true, false},
      // FP32 ~44 MiB/sample scratch -> 2-sample chunks [2, 1]: the tail chunk
      // has cur_n == 1 (no dY transpose; unit 1x1 reads x in place).
      {"3x3_tail1", 3, 64, 128, 128, 3, 1, 1, 1, true, true},
      {"1x1_hw225_tail1", 3, 8, 52000, 15, 1, 1, 0, 1, true, true},
  };

  auto expect_bitwise_equal = [](const std::shared_ptr<Tensor> &actual,
                                 const std::shared_ptr<Tensor> &expected) {
    ASSERT_EQ(actual->Dtype(), expected->Dtype());
    ASSERT_EQ(actual->Dims(), expected->Dims());
    const auto a = actual->To(Device());
    const auto e = expected->To(Device());
    EXPECT_EQ(std::memcmp(a.DataPtr(), e.DataPtr(), a.SizeInBytes()), 0);
  };

  const auto device_type = GetDevice().type();
  for (const DataType dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    for (const auto &cfg : cases) {
      if ((cfg.cuda_only && !GetDevice().IsCUDA()) ||
          (cfg.fp32_only && dtype != DataType::kFLOAT32)) {
        continue;
      }
      // Mixed dtypes (FP32 weight with low-precision x/dY) must fall back.
      for (const bool mixed : {false, true}) {
        if (mixed && (dtype == DataType::kFLOAT32 || cfg.cuda_only)) {
          continue;
        }
        SCOPED_TRACE(std::string(cfg.name) + (mixed ? "/mixed" : ""));
        const int64_t hw_out = (cfg.hw + 2 * cfg.pad - cfg.k) / cfg.stride + 1;
        const std::vector<int64_t> x_dims{cfg.n, cfg.c_in, cfg.hw, cfg.hw};
        const std::vector<int64_t> w_dims{cfg.c_out, cfg.c_in / cfg.groups,
                                          cfg.k, cfg.k};
        const std::vector<int64_t> y_dims{cfg.n, cfg.c_out, hw_out, hw_out};
        auto make = [&](const std::vector<int64_t> &dims, float freq,
                        DataType dt) {
          int64_t count = 1;
          for (const int64_t d : dims) {
            count *= d;
          }
          auto vals = MakePattern(static_cast<size_t>(count), freq, 0.3f, 0.5f);
          auto fp32 = std::make_shared<Tensor>(vals.data(), dims,
                                               DataType::kFLOAT32, GetDevice());
          return std::make_shared<Tensor>(fp32->To(dt));
        };
        auto x = make(x_dims, 0.37f, dtype);
        auto w = make(w_dims, 0.53f, mixed ? DataType::kFLOAT32 : dtype);
        auto dy = make(y_dims, 0.29f, dtype);
        const auto x_before = x->To(Device());

        const auto [dx_fused, dw_fused] =
            Dispatcher::Instance()
                .Call<std::tuple<std::shared_ptr<Tensor>,
                                 std::shared_ptr<Tensor>>>(
                    {device_type, "Conv2dBackward"}, dy, x, w, cfg.stride,
                    cfg.stride, cfg.pad, cfg.pad, cfg.groups);
        const auto dx = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device_type, "Conv2dBackwardInput"}, dy, w, x_dims, cfg.stride,
            cfg.stride, cfg.pad, cfg.pad, cfg.groups);
        const auto dw = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
            {device_type, "Conv2dBackwardWeight"}, dy, x, w_dims, cfg.stride,
            cfg.stride, cfg.pad, cfg.pad, cfg.groups);

        expect_bitwise_equal(dx_fused, dx);
        expect_bitwise_equal(dw_fused, dw);
        const auto x_after = x->To(Device());
        EXPECT_EQ(std::memcmp(x_after.DataPtr(), x_before.DataPtr(),
                              x_after.SizeInBytes()),
                  0);
      }
    }
  }
}

TEST_P(AutogradConv2dTest, Winograd3x3ParityAndEdgeCases) {
  // FP32 3x3/s1/p1 convolutions with >= 64 channels use Winograd F(2x2, 3x3)
  // on CUDA (forward up to 32x32, dX/dW up to 16x16). Checks every direction
  // against the CPU reference (relL2 <= 1e-5) on odd/tiny maps, n=1, bias,
  // asymmetric channels, multi-chunk batches with ragged dW slices, the 32x32
  // forward-only range and gate negatives (c_in=32, stride 2, groups 2), plus
  // fused Conv2dBackward == standalone kernels bitwise.
  SKIP_CPU();
  struct WinogradCase {
    const char *name;
    int64_t n;
    int64_t c_in;
    int64_t c_out;
    int64_t h;
    int64_t w;
    int64_t stride;
    int64_t groups;
    bool bias;
  };
  const std::vector<WinogradCase> cases = {
      {"odd_7x7", 2, 64, 64, 7, 7, 1, 1, true},
      {"odd_5x9", 2, 64, 64, 5, 9, 1, 1, false},
      {"tiny_1x1", 2, 64, 64, 1, 1, 1, 1, true},
      {"tiny_2x2", 2, 64, 64, 2, 2, 1, 1, false},
      {"n1_c64_to_c96", 1, 64, 96, 8, 8, 1, 1, true},
      {"l4_4x4_c512", 2, 512, 512, 4, 4, 1, 1, false},
      // Two chunks [152, 148]; dW uses 38 slices of 256 / 250 tiles (ragged).
      {"multi_chunk_16x16_n300", 300, 64, 64, 16, 16, 1, 1, false},
      {"fwd_only_32x32", 4, 64, 64, 32, 32, 1, 1, true},
      {"neg_c_in_32", 2, 32, 64, 8, 8, 1, 1, true},
      {"neg_stride2", 2, 64, 64, 8, 8, 2, 1, false},
      {"neg_groups2", 2, 64, 64, 8, 8, 1, 2, false},
  };

  auto rel_l2 = [](const std::vector<float> &actual,
                   const std::vector<float> &expected) {
    double diff = 0.0;
    double ref = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      const double d = static_cast<double>(actual[i]) - expected[i];
      diff += d * d;
      ref += static_cast<double>(expected[i]) * expected[i];
    }
    return std::sqrt(diff / std::max(ref, 1e-30));
  };
  auto expect_bitwise_equal = [](const std::shared_ptr<Tensor> &actual,
                                 const std::shared_ptr<Tensor> &expected) {
    const auto a = actual->To(Device());
    const auto e = expected->To(Device());
    ASSERT_EQ(a.SizeInBytes(), e.SizeInBytes());
    EXPECT_EQ(std::memcmp(a.DataPtr(), e.DataPtr(), a.SizeInBytes()), 0);
  };

  using TensorPair =
      std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const int64_t h_out = (cfg.h + 2 - 3) / cfg.stride + 1;
    const int64_t w_out = (cfg.w + 2 - 3) / cfg.stride + 1;
    const std::vector<int64_t> x_dims{cfg.n, cfg.c_in, cfg.h, cfg.w};
    const std::vector<int64_t> w_dims{cfg.c_out, cfg.c_in / cfg.groups, 3, 3};
    const std::vector<int64_t> y_dims{cfg.n, cfg.c_out, h_out, w_out};
    const std::vector<int64_t> b_dims{cfg.c_out};
    auto numel = [](const std::vector<int64_t> &dims) {
      int64_t count = 1;
      for (const int64_t d : dims) {
        count *= d;
      }
      return static_cast<size_t>(count);
    };
    const auto x_vals = MakePattern(numel(x_dims), 0.37f, 0.1f, 0.8f);
    const auto w_vals = MakePattern(numel(w_dims), 0.53f, 0.2f, 0.1f);
    const auto b_vals = MakePattern(numel(b_dims), 0.71f, 0.3f, 0.5f);
    const auto dy_vals = MakePattern(numel(y_dims), 0.29f, 0.4f, 0.6f);

    // Runs forward, dX, dW and fused backward on `device`.
    auto run = [&](const Device &device) {
      auto make = [&](const std::vector<float> &vals,
                      const std::vector<int64_t> &dims) {
        return std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32,
                                        device);
      };
      const auto x = make(x_vals, x_dims);
      const auto w = make(w_vals, w_dims);
      const auto b = cfg.bias ? make(b_vals, b_dims) : nullptr;
      const auto dy = make(dy_vals, y_dims);
      const auto type = device.type();
      auto &dispatcher = Dispatcher::Instance();
      const auto y = dispatcher.Call<std::shared_ptr<Tensor>>(
          {type, "Conv2dForward"}, x, w, b, cfg.stride, cfg.stride, int64_t{1},
          int64_t{1}, cfg.groups);
      const auto dx = dispatcher.Call<std::shared_ptr<Tensor>>(
          {type, "Conv2dBackwardInput"}, dy, w, x_dims, cfg.stride, cfg.stride,
          int64_t{1}, int64_t{1}, cfg.groups);
      const auto dw = dispatcher.Call<std::shared_ptr<Tensor>>(
          {type, "Conv2dBackwardWeight"}, dy, x, w_dims, cfg.stride, cfg.stride,
          int64_t{1}, int64_t{1}, cfg.groups);
      const auto fused = dispatcher.Call<TensorPair>(
          {type, "Conv2dBackward"}, dy, x, w, cfg.stride, cfg.stride,
          int64_t{1}, int64_t{1}, cfg.groups);
      return std::make_tuple(y, dx, dw, fused);
    };

    const auto [y, dx, dw, fused] = run(GetDevice());
    const auto [y_ref, dx_ref, dw_ref, fused_ref] = run(Device());
    EXPECT_LE(rel_l2(ToFloatVector(y), ToFloatVector(y_ref)), 1e-5);
    EXPECT_LE(rel_l2(ToFloatVector(dx), ToFloatVector(dx_ref)), 1e-5);
    EXPECT_LE(rel_l2(ToFloatVector(dw), ToFloatVector(dw_ref)), 1e-5);
    expect_bitwise_equal(std::get<0>(fused), dx);
    expect_bitwise_equal(std::get<1>(fused), dw);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradConv2dTest);
