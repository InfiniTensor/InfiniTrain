#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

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

class ParentContainer : public nn::CloneableModule<ParentContainer> {
 public:
  explicit ParentContainer(int64_t channels, Device device)
      : CloneableModule("ParentContainer") {
    device_ = device;
    modules_["bn"] = std::make_shared<nn::BatchNorm2d>(channels, 1e-5f, 0.1f,
                                                       true, true, device);
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    return (*modules_["bn"])(input_tensors);
  }
};

}  // namespace

class AutogradBatchNormTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradBatchNormTest, ParametersBuffersAndMetadata) {
  nn::BatchNorm2d bn(4, 1e-5f, 0.1f, /*affine=*/true,
                     /*track_running_stats=*/true, GetDevice());

  // Parameters() must exclude buffers.
  auto params = bn.Parameters();
  EXPECT_EQ(params.size(), 2u);
  auto named_params = bn.NamedParameters();
  ASSERT_EQ(named_params.size(), 2u);
  EXPECT_EQ(named_params[0].first, "bias");
  EXPECT_EQ(named_params[1].first, "weight");
  test::ExpectTensorFloatEqual(bn.parameter("weight"), 1.0f);
  test::ExpectTensorFloatEqual(bn.parameter("bias"), 0.0f);

  // NamedBuffers() must be sorted by name.
  auto named_buffers = bn.NamedBuffers();
  ASSERT_EQ(named_buffers.size(), 3u);
  EXPECT_EQ(named_buffers[0].first, "num_batches_tracked");
  EXPECT_EQ(named_buffers[1].first, "running_mean");
  EXPECT_EQ(named_buffers[2].first, "running_var");
  EXPECT_EQ(bn.buffer("num_batches_tracked")->Dtype(), DataType::kINT64);
  EXPECT_TRUE(bn.buffer("num_batches_tracked")->Dims().empty());
  EXPECT_EQ(ReadInt64Scalar(bn.buffer("num_batches_tracked")), 0);
  test::ExpectTensorFloatEqual(bn.buffer("running_mean"), 0.0f);
  test::ExpectTensorFloatEqual(bn.buffer("running_var"), 1.0f);

  // StateDict includes both parameters and buffers (5 entries total).
  EXPECT_EQ(bn.StateDict().size(), 5u);

  // affine=false registers no parameters.
  nn::BatchNorm2d bn_no_affine(4, 1e-5f, 0.1f, /*affine=*/false,
                               /*track_running_stats=*/true, GetDevice());
  EXPECT_TRUE(bn_no_affine.Parameters().empty());
  EXPECT_EQ(bn_no_affine.Buffers().size(), 3u);

  // track_running_stats=false registers no buffers.
  nn::BatchNorm2d bn_no_stats(4, 1e-5f, 0.1f, /*affine=*/true,
                              /*track_running_stats=*/false, GetDevice());
  EXPECT_EQ(bn_no_stats.Parameters().size(), 2u);
  EXPECT_TRUE(bn_no_stats.Buffers().empty());
}

TEST_P(AutogradBatchNormTest, TrainModeForwardBackwardAndRunningStats) {
  const int64_t n = 2;
  const int64_t c = 3;
  const int64_t h = 2;
  const int64_t w = 2;
  const int64_t hw = h * w;
  const int64_t m = n * hw;
  const std::vector<int64_t> dims{n, c, h, w};
  const float eps = 1e-5f;
  const float momentum = 0.1f;

  std::vector<float> x_vals(n * c * hw);
  std::vector<float> go_vals(n * c * hw);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = std::sin(static_cast<float>(i) * 0.7f) * 2.0f + 0.5f;
    go_vals[i] = std::cos(static_cast<float>(i) * 0.4f);
  }
  std::vector<float> w_vals{1.2f, 0.8f, -0.5f};
  std::vector<float> b_vals{0.1f, -0.3f, 0.4f};

  nn::BatchNorm2d bn(c, eps, momentum, true, true, GetDevice());
  bn.parameter("weight")->CopyFrom(Tensor(
      w_vals.data(), std::vector<int64_t>{c}, DataType::kFLOAT32, GetDevice()));
  bn.parameter("bias")->CopyFrom(Tensor(b_vals.data(), std::vector<int64_t>{c},
                                        DataType::kFLOAT32, GetDevice()));

  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  x->RequiresGrad();
  auto y = bn({x})[0];
  EXPECT_EQ(y->Dims(), dims);

  // Analytical forward and running stats verification.
  std::vector<float> expected_y(x_vals.size());
  std::vector<float> expected_rm(c);
  std::vector<float> expected_rv(c);
  for (int64_t ch = 0; ch < c; ++ch) {
    double sum = 0.0;
    for (int64_t bi = 0; bi < n; ++bi) {
      for (int64_t p = 0; p < hw; ++p) {
        sum += x_vals[(bi * c + ch) * hw + p];
      }
    }
    const double mean = sum / m;
    double sq = 0.0;
    for (int64_t bi = 0; bi < n; ++bi) {
      for (int64_t p = 0; p < hw; ++p) {
        const double d = x_vals[(bi * c + ch) * hw + p] - mean;
        sq += d * d;
      }
    }
    const double var_biased = sq / m;
    const double var_unbiased = sq / (m - 1);
    const double invstd = 1.0 / std::sqrt(var_biased + eps);
    expected_rm[ch] = static_cast<float>(momentum * mean);
    expected_rv[ch] =
        static_cast<float>((1.0 - momentum) * 1.0 + momentum * var_unbiased);
    for (int64_t bi = 0; bi < n; ++bi) {
      for (int64_t p = 0; p < hw; ++p) {
        const int64_t idx = (bi * c + ch) * hw + p;
        expected_y[idx] = static_cast<float>(
            (x_vals[idx] - mean) * invstd * w_vals[ch] + b_vals[ch]);
      }
    }
  }

  test::ExpectTensorNear(y, expected_y, 1e-5f);
  test::ExpectTensorNear(bn.buffer("running_mean"), expected_rm, 1e-5f);
  test::ExpectTensorNear(bn.buffer("running_var"), expected_rv, 1e-5f);
  EXPECT_EQ(ReadInt64Scalar(bn.buffer("num_batches_tracked")), 1);

  auto go = std::make_shared<Tensor>(go_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  y->Backward(go);

  // Finite-difference check for dx, dweight, dbias using a fresh
  // track_running_stats=false clone so probes do not mutate running stats.
  nn::BatchNorm2d probe_bn(c, eps, momentum, true, false, GetDevice());
  probe_bn.parameter("weight")->CopyFrom(*bn.parameter("weight"));
  probe_bn.parameter("bias")->CopyFrom(*bn.parameter("bias"));

  const float fd_eps = 1e-3f;
  std::vector<float> num_dx(x_vals.size());
  std::vector<float> xp_vals = x_vals;
  for (size_t i = 0; i < x_vals.size(); ++i) {
    xp_vals[i] = x_vals[i] + fd_eps;
    auto xp = std::make_shared<Tensor>(xp_vals.data(), dims, DataType::kFLOAT32,
                                       GetDevice());
    const double lp = DotProduct(ToFloatVector(probe_bn({xp})[0]), go_vals);
    xp_vals[i] = x_vals[i] - fd_eps;
    auto xm = std::make_shared<Tensor>(xp_vals.data(), dims, DataType::kFLOAT32,
                                       GetDevice());
    const double lm = DotProduct(ToFloatVector(probe_bn({xm})[0]), go_vals);
    xp_vals[i] = x_vals[i];
    num_dx[i] = static_cast<float>((lp - lm) / (2.0 * fd_eps));
  }
  test::ExpectTensorNear(x->grad(), num_dx, 2e-3f);

  std::vector<float> num_dw(c);
  std::vector<float> wp_vals = w_vals;
  auto x_const = std::make_shared<Tensor>(x_vals.data(), dims,
                                          DataType::kFLOAT32, GetDevice());
  for (int64_t ch = 0; ch < c; ++ch) {
    wp_vals[ch] = w_vals[ch] + fd_eps;
    probe_bn.parameter("weight")->CopyFrom(
        Tensor(wp_vals.data(), std::vector<int64_t>{c}, DataType::kFLOAT32,
               GetDevice()));
    const double lp =
        DotProduct(ToFloatVector(probe_bn({x_const})[0]), go_vals);
    wp_vals[ch] = w_vals[ch] - fd_eps;
    probe_bn.parameter("weight")->CopyFrom(
        Tensor(wp_vals.data(), std::vector<int64_t>{c}, DataType::kFLOAT32,
               GetDevice()));
    const double lm =
        DotProduct(ToFloatVector(probe_bn({x_const})[0]), go_vals);
    wp_vals[ch] = w_vals[ch];
    num_dw[ch] = static_cast<float>((lp - lm) / (2.0 * fd_eps));
  }
  probe_bn.parameter("weight")->CopyFrom(*bn.parameter("weight"));
  test::ExpectTensorNear(bn.parameter("weight")->grad(), num_dw, 2e-3f);

  std::vector<float> num_db(c);
  std::vector<float> bp_vals = b_vals;
  for (int64_t ch = 0; ch < c; ++ch) {
    bp_vals[ch] = b_vals[ch] + fd_eps;
    probe_bn.parameter("bias")->CopyFrom(
        Tensor(bp_vals.data(), std::vector<int64_t>{c}, DataType::kFLOAT32,
               GetDevice()));
    const double lp =
        DotProduct(ToFloatVector(probe_bn({x_const})[0]), go_vals);
    bp_vals[ch] = b_vals[ch] - fd_eps;
    probe_bn.parameter("bias")->CopyFrom(
        Tensor(bp_vals.data(), std::vector<int64_t>{c}, DataType::kFLOAT32,
               GetDevice()));
    const double lm =
        DotProduct(ToFloatVector(probe_bn({x_const})[0]), go_vals);
    bp_vals[ch] = b_vals[ch];
    num_db[ch] = static_cast<float>((lp - lm) / (2.0 * fd_eps));
  }
  test::ExpectTensorNear(bn.parameter("bias")->grad(), num_db, 2e-3f);
}

TEST_P(AutogradBatchNormTest, EvalModeForwardBackwardFreezesStats) {
  const int64_t n = 2;
  const int64_t c = 3;
  const int64_t h = 2;
  const int64_t w = 2;
  const int64_t hw = h * w;
  const std::vector<int64_t> dims{n, c, h, w};
  const float eps = 1e-5f;

  nn::BatchNorm2d bn(c, eps, 0.1f, true, true, GetDevice());
  std::vector<float> w_vals{1.5f, 0.5f, -1.0f};
  std::vector<float> b_vals{0.2f, -0.4f, 0.7f};
  std::vector<float> rm_vals{0.25f, -0.5f, 1.0f};
  std::vector<float> rv_vals{0.64f, 1.44f, 0.25f};
  bn.parameter("weight")->CopyFrom(Tensor(
      w_vals.data(), std::vector<int64_t>{c}, DataType::kFLOAT32, GetDevice()));
  bn.parameter("bias")->CopyFrom(Tensor(b_vals.data(), std::vector<int64_t>{c},
                                        DataType::kFLOAT32, GetDevice()));
  bn.buffer("running_mean")
      ->CopyFrom(Tensor(rm_vals.data(), std::vector<int64_t>{c},
                        DataType::kFLOAT32, GetDevice()));
  bn.buffer("running_var")
      ->CopyFrom(Tensor(rv_vals.data(), std::vector<int64_t>{c},
                        DataType::kFLOAT32, GetDevice()));

  bn.Eval();
  EXPECT_FALSE(bn.training());

  std::vector<float> x_vals(n * c * hw);
  std::vector<float> go_vals(n * c * hw);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = static_cast<float>(i) * 0.2f - 2.0f;
    go_vals[i] = std::sin(static_cast<float>(i) * 0.9f);
  }
  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  x->RequiresGrad();
  auto y = bn({x})[0];

  // Running stats must remain untouched in eval mode.
  test::ExpectTensorFloatEqual(bn.buffer("running_mean"), rm_vals);
  test::ExpectTensorFloatEqual(bn.buffer("running_var"), rv_vals);
  EXPECT_EQ(ReadInt64Scalar(bn.buffer("num_batches_tracked")), 0);

  auto go = std::make_shared<Tensor>(go_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  y->Backward(go);

  // Analytical constant-stat eval forward and backward.
  std::vector<float> expected_y(x_vals.size());
  std::vector<float> expected_dx(x_vals.size());
  std::vector<float> expected_dw(c, 0.0f);
  std::vector<float> expected_db(c, 0.0f);
  for (int64_t ch = 0; ch < c; ++ch) {
    const double invstd =
        1.0 / std::sqrt(static_cast<double>(rv_vals[ch]) + eps);
    for (int64_t bi = 0; bi < n; ++bi) {
      for (int64_t p = 0; p < hw; ++p) {
        const int64_t idx = (bi * c + ch) * hw + p;
        const double x_hat = (x_vals[idx] - rm_vals[ch]) * invstd;
        expected_y[idx] = static_cast<float>(x_hat * w_vals[ch] + b_vals[ch]);
        expected_dx[idx] =
            static_cast<float>(go_vals[idx] * w_vals[ch] * invstd);
        expected_dw[ch] += static_cast<float>(go_vals[idx] * x_hat);
        expected_db[ch] += go_vals[idx];
      }
    }
  }
  test::ExpectTensorNear(y, expected_y, 1e-5f);
  test::ExpectTensorNear(x->grad(), expected_dx, 1e-5f);
  test::ExpectTensorNear(bn.parameter("weight")->grad(), expected_dw, 1e-5f);
  test::ExpectTensorNear(bn.parameter("bias")->grad(), expected_db, 1e-5f);
}

TEST_P(AutogradBatchNormTest, NonAffineAndSingleElementSafety) {
  const std::vector<int64_t> dims{2, 2, 2, 2};
  std::vector<float> x_vals(16);
  std::vector<float> go_vals(16);
  for (size_t i = 0; i < 16; ++i) {
    x_vals[i] = static_cast<float>(i) * 0.3f - 1.5f;
    go_vals[i] = static_cast<float>(16 - i) * 0.1f;
  }

  nn::BatchNorm2d bn(2, 1e-5f, 0.1f, /*affine=*/false,
                     /*track_running_stats=*/true, GetDevice());
  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  x->RequiresGrad();
  auto y = bn({x})[0];
  auto go = std::make_shared<Tensor>(go_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  y->Backward(go);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(ReadInt64Scalar(bn.buffer("num_batches_tracked")), 1);

  // Also test eval mode backward with affine=false.
  bn.Eval();
  auto x_eval = std::make_shared<Tensor>(x_vals.data(), dims,
                                         DataType::kFLOAT32, GetDevice());
  x_eval->RequiresGrad();
  auto y_eval = bn({x_eval})[0];
  y_eval->Backward(go);
  ASSERT_NE(x_eval->grad(), nullptr);

  // M == 1 (N=1, H=1, W=1) is valid in eval mode for both forward & backward.
  std::vector<float> single_x{3.0f, -2.0f};
  auto xs = std::make_shared<Tensor>(single_x.data(),
                                     std::vector<int64_t>{1, 2, 1, 1},
                                     DataType::kFLOAT32, GetDevice());
  xs->RequiresGrad();
  auto ys = bn({xs})[0];
  for (float v : ToFloatVector(ys)) {
    EXPECT_FALSE(std::isnan(v));
  }
  std::vector<float> single_go{0.5f, -1.25f};
  auto go_single = std::make_shared<Tensor>(single_go.data(),
                                            std::vector<int64_t>{1, 2, 1, 1},
                                            DataType::kFLOAT32, GetDevice());
  ys->Backward(go_single);
  ASSERT_NE(xs->grad(), nullptr);
  for (float v : ToFloatVector(xs->grad())) {
    EXPECT_TRUE(std::isfinite(v));
  }
}

TEST_P(AutogradBatchNormTest, BF16ForwardBackwardAndResetParameters) {
  const std::vector<int64_t> dims{2, 4, 4, 4};
  std::vector<float> x_vals(2 * 4 * 4 * 4);
  std::vector<float> go_vals(2 * 4 * 4 * 4);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = std::sin(static_cast<float>(i) * 0.37f) * 1.5f + 0.25f;
    go_vals[i] = std::cos(static_cast<float>(i) * 0.29f);
  }

  nn::BatchNorm2d bn(4, 1e-5f, 0.1f, /*affine=*/true,
                     /*track_running_stats=*/true, GetDevice());
  bn.To(DataType::kBFLOAT16);
  // ResetParameters() must remain safe on BF16 parameters/buffers.
  bn.ResetParameters();
  EXPECT_EQ(bn.parameter("weight")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(bn.buffer("running_mean")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(bn.buffer("running_var")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(bn.buffer("num_batches_tracked")->Dtype(), DataType::kINT64);

  auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), dims,
                                         DataType::kFLOAT32, GetDevice());
  auto go_fp32 = std::make_shared<Tensor>(go_vals.data(), dims,
                                          DataType::kFLOAT32, GetDevice());

  // Train forward + backward in BF16 (exercises non-FP32 running-stats path).
  auto x_bf16 = std::make_shared<Tensor>(x_fp32->To(DataType::kBFLOAT16));
  x_bf16->RequiresGrad();
  auto go_bf16 = std::make_shared<Tensor>(go_fp32->To(DataType::kBFLOAT16));
  auto y_bf16 = bn({x_bf16})[0];
  EXPECT_EQ(y_bf16->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(ReadInt64Scalar(bn.buffer("num_batches_tracked")), 1);
  y_bf16->Backward(go_bf16);
  ASSERT_NE(x_bf16->grad(), nullptr);
  ASSERT_NE(bn.parameter("weight")->grad(), nullptr);
  ASSERT_NE(bn.parameter("bias")->grad(), nullptr);

  // Compare against FP32 reference.
  nn::BatchNorm2d bn_ref(4, 1e-5f, 0.1f, true, true, GetDevice());
  x_fp32->RequiresGrad();
  auto y_ref = bn_ref({x_fp32})[0];
  y_ref->Backward(go_fp32);
  test::ExpectTensorNear(
      std::make_shared<Tensor>(y_bf16->To(DataType::kFLOAT32)),
      ToFloatVector(y_ref), 5e-2f);
  test::ExpectTensorNear(
      std::make_shared<Tensor>(x_bf16->grad()->To(DataType::kFLOAT32)),
      ToFloatVector(x_fp32->grad()), 1e-1f);
  test::ExpectTensorNear(std::make_shared<Tensor>(
                             bn.buffer("running_mean")->To(DataType::kFLOAT32)),
                         ToFloatVector(bn_ref.buffer("running_mean")), 2e-2f);

  // Eval forward + backward in BF16 (exercises non-FP32 eval stats prep).
  // Detach x_fp32 first so To(kBFLOAT16) does not copy x_fp32's populated grad.
  bn.parameter("weight")->ZeroGrad(/*set_to_none=*/true);
  bn.parameter("bias")->ZeroGrad(/*set_to_none=*/true);
  bn.Eval();
  bn_ref.Eval();
  auto x_eval_bf16 =
      std::make_shared<Tensor>(x_fp32->Detach()->To(DataType::kBFLOAT16));
  x_eval_bf16->RequiresGrad();
  auto y_eval_bf16 = bn({x_eval_bf16})[0];
  y_eval_bf16->Backward(go_bf16);
  auto y_eval_ref = bn_ref({x_fp32})[0];
  test::ExpectTensorNear(
      std::make_shared<Tensor>(y_eval_bf16->To(DataType::kFLOAT32)),
      ToFloatVector(y_eval_ref), 5e-2f);
  EXPECT_EQ(ReadInt64Scalar(bn.buffer("num_batches_tracked")), 1);
}

TEST_P(AutogradBatchNormTest, RejectsSingleElementPerChannelWhenTraining) {
  ONLY_CPU();
  nn::BatchNorm2d bn(2, 1e-5f, 0.1f, true, true, GetDevice());
  std::vector<float> single_x{3.0f, -2.0f};
  auto xs = std::make_shared<Tensor>(single_x.data(),
                                     std::vector<int64_t>{1, 2, 1, 1},
                                     DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH(bn({xs}),
               "Expected more than 1 value per channel when training");
}

TEST_P(AutogradBatchNormTest, RecursiveTrainEvalStateDictAndToDevice) {
  // Construct on CPU, then move to GetDevice() to verify buffers/params are
  // resolved dynamically rather than cached as stale pointers.
  auto parent = std::make_shared<ParentContainer>(4, Device());
  parent->To(GetDevice());

  const std::vector<int64_t> dims{2, 4, 4, 4};
  std::vector<float> x_vals(2 * 4 * 4 * 4);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = std::sin(static_cast<float>(i) * 0.23f) * 3.0f + 1.0f;
  }
  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());

  // Two training steps via parent container.
  parent->Train();
  EXPECT_TRUE(parent->module("bn").training());
  (*parent)({x});
  (*parent)({x});
  EXPECT_EQ(ReadInt64Scalar(parent->module("bn").buffer("num_batches_tracked")),
            2);

  // Recursive Eval() freezes stats.
  parent->Eval();
  EXPECT_FALSE(parent->module("bn").training());
  auto y_eval = (*parent)({x})[0];
  EXPECT_EQ(ReadInt64Scalar(parent->module("bn").buffer("num_batches_tracked")),
            2);

  // StateDict / LoadStateDict roundtrip into a fresh container produces
  // identical eval output.
  auto restored = std::make_shared<ParentContainer>(4, GetDevice());
  restored->LoadStateDict(parent->StateDict());
  restored->Eval();
  EXPECT_EQ(
      ReadInt64Scalar(restored->module("bn").buffer("num_batches_tracked")), 2);
  auto y_restored = (*restored)({x})[0];
  test::ExpectTensorFloatEqual(y_restored, ToFloatVector(y_eval));
}

TEST_P(AutogradBatchNormTest, LargeSpatial2DGridAndHighOffsetStability) {
  // M = 8 * 32 * 32 = 8192 elements/channel across C=64 exercises single-CTA
  // reduction, and large +1000 offset checks cancellation resistance.
  const int64_t n = 8;
  const int64_t c = 64;
  const int64_t h = 32;
  const int64_t w = 32;
  const int64_t hw = h * w;
  const std::vector<int64_t> dims{n, c, h, w};
  std::vector<float> x_vals(n * c * hw);
  for (int64_t bi = 0; bi < n; ++bi) {
    for (int64_t ch = 0; ch < c; ++ch) {
      const float offset = 1000.0f + static_cast<float>(ch);
      for (int64_t p = 0; p < hw; ++p) {
        const int64_t idx = (bi * c + ch) * hw + p;
        x_vals[idx] = offset + std::sin(static_cast<float>(idx) * 0.017f);
      }
    }
  }

  nn::BatchNorm2d bn(c, 1e-5f, 0.1f, true, true, GetDevice());
  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  x->RequiresGrad();
  auto y = bn({x})[0];
  auto y_host = ToFloatVector(y);

  // With default weight=1, bias=0, each channel output has mean ~0 and var ~1.
  for (int64_t ch = 0; ch < c; ++ch) {
    double sum = 0.0;
    double sq = 0.0;
    for (int64_t bi = 0; bi < n; ++bi) {
      for (int64_t p = 0; p < hw; ++p) {
        const double v = y_host[(bi * c + ch) * hw + p];
        sum += v;
        sq += v * v;
      }
    }
    const double mean = sum / (n * hw);
    const double var = sq / (n * hw) - mean * mean;
    EXPECT_NEAR(mean, 0.0, 1e-4);
    EXPECT_NEAR(var, 1.0, 1e-3);
  }

  // Backward with constant grad_output=1 on normal-scale inputs gives
  // dx ~ 0, dbias = M, dweight ~ 0 across all 64 channels (exercises 2D grid
  // backward reduction without FP32 save_mean quantization at +1000 offset).
  std::vector<float> x_norm_vals(n * c * hw);
  for (int64_t bi = 0; bi < n; ++bi) {
    for (int64_t ch = 0; ch < c; ++ch) {
      const float bias = 0.05f * static_cast<float>(ch - 32);
      for (int64_t p = 0; p < hw; ++p) {
        const int64_t idx = (bi * c + ch) * hw + p;
        x_norm_vals[idx] = bias + std::sin(static_cast<float>(idx) * 0.017f);
      }
    }
  }
  nn::BatchNorm2d bn_bwd(c, 1e-5f, 0.1f, true, true, GetDevice());
  auto x_bwd = std::make_shared<Tensor>(x_norm_vals.data(), dims,
                                        DataType::kFLOAT32, GetDevice());
  x_bwd->RequiresGrad();
  auto y_bwd = bn_bwd({x_bwd})[0];
  auto go = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  go->Fill(1.0f);
  y_bwd->Backward(go);
  test::ExpectTensorNear(x_bwd->grad(), 0.0f, 1e-5f);
  test::ExpectTensorNear(bn_bwd.parameter("bias")->grad(),
                         static_cast<float>(n * hw), 1e-3f);
  test::ExpectTensorNear(bn_bwd.parameter("weight")->grad(), 0.0f, 5e-3f);
}

TEST_P(AutogradBatchNormTest, SingleBlockVectorizedAndNonVectorizedPaths) {
  // Both cases have m <= 2048 (spatial_blocks == 1), exercising the fused
  // single-block stats/backward reduction and both vectorized (hw=16) and
  // scalar (hw=15) apply/backward-input paths.
  struct ShapeCase {
    const char *name;
    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;
    bool affine;
  };
  const std::vector<ShapeCase> cases = {
      {"vec_hw16_affine", 8, 16, 4, 4, true},
      {"vec_hw16_noaffine", 8, 16, 4, 4, false},
      {"scalar_hw15_affine", 8, 12, 3, 5, true},
      {"scalar_hw15_noaffine", 8, 12, 3, 5, false},
  };
  const float eps = 1e-5f;
  const float momentum = 0.1f;

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const int64_t hw = cfg.h * cfg.w;
    const int64_t m = cfg.n * hw;
    const std::vector<int64_t> dims{cfg.n, cfg.c, cfg.h, cfg.w};

    std::vector<float> x_vals(static_cast<size_t>(cfg.n * cfg.c * hw));
    std::vector<float> go_vals(static_cast<size_t>(cfg.n * cfg.c * hw));
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] = std::sin(static_cast<float>(i) * 0.19f) * 1.8f + 0.3f;
      go_vals[i] = std::cos(static_cast<float>(i) * 0.27f);
    }
    std::vector<float> w_vals(static_cast<size_t>(cfg.c));
    std::vector<float> b_vals(static_cast<size_t>(cfg.c));
    for (int64_t ch = 0; ch < cfg.c; ++ch) {
      w_vals[ch] = 0.6f + 0.08f * static_cast<float>(ch);
      b_vals[ch] = -0.3f + 0.05f * static_cast<float>(ch);
    }

    nn::BatchNorm2d bn(cfg.c, eps, momentum, cfg.affine, true, GetDevice());
    if (cfg.affine) {
      bn.parameter("weight")->CopyFrom(Tensor(w_vals.data(),
                                              std::vector<int64_t>{cfg.c},
                                              DataType::kFLOAT32, GetDevice()));
      bn.parameter("bias")->CopyFrom(Tensor(b_vals.data(),
                                            std::vector<int64_t>{cfg.c},
                                            DataType::kFLOAT32, GetDevice()));
    }

    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = bn({x})[0];
    auto go = std::make_shared<Tensor>(go_vals.data(), dims, DataType::kFLOAT32,
                                       GetDevice());
    y->Backward(go);

    // FP64 analytical reference for forward, running stats, and backward.
    std::vector<float> exp_y(x_vals.size());
    std::vector<float> exp_dx(x_vals.size());
    std::vector<float> exp_rm(cfg.c);
    std::vector<float> exp_rv(cfg.c);
    std::vector<float> exp_dw(cfg.c, 0.0f);
    std::vector<float> exp_db(cfg.c, 0.0f);
    for (int64_t ch = 0; ch < cfg.c; ++ch) {
      double sum = 0.0;
      for (int64_t bi = 0; bi < cfg.n; ++bi) {
        for (int64_t p = 0; p < hw; ++p) {
          sum += x_vals[(bi * cfg.c + ch) * hw + p];
        }
      }
      const double mean = sum / static_cast<double>(m);
      double sq = 0.0;
      for (int64_t bi = 0; bi < cfg.n; ++bi) {
        for (int64_t p = 0; p < hw; ++p) {
          const double d = x_vals[(bi * cfg.c + ch) * hw + p] - mean;
          sq += d * d;
        }
      }
      const double invstd = 1.0 / std::sqrt(sq / static_cast<double>(m) + eps);
      const double gamma = cfg.affine ? w_vals[ch] : 1.0;
      const double beta = cfg.affine ? b_vals[ch] : 0.0;
      exp_rm[ch] = static_cast<float>(momentum * mean);
      exp_rv[ch] = static_cast<float>((1.0 - momentum) * 1.0 +
                                      momentum * (sq / (m - 1)));

      double sum_dy = 0.0;
      double sum_dy_xmu = 0.0;
      for (int64_t bi = 0; bi < cfg.n; ++bi) {
        for (int64_t p = 0; p < hw; ++p) {
          const int64_t idx = (bi * cfg.c + ch) * hw + p;
          const double xmu = x_vals[idx] - mean;
          exp_y[idx] = static_cast<float>(xmu * invstd * gamma + beta);
          sum_dy += go_vals[idx];
          sum_dy_xmu += go_vals[idx] * xmu;
        }
      }
      exp_dw[ch] = static_cast<float>(sum_dy_xmu * invstd);
      exp_db[ch] = static_cast<float>(sum_dy);
      const double mean_dy = sum_dy / static_cast<double>(m);
      const double dot_p =
          sum_dy_xmu * invstd * invstd / static_cast<double>(m);
      for (int64_t bi = 0; bi < cfg.n; ++bi) {
        for (int64_t p = 0; p < hw; ++p) {
          const int64_t idx = (bi * cfg.c + ch) * hw + p;
          const double xmu = x_vals[idx] - mean;
          exp_dx[idx] = static_cast<float>(
              gamma * invstd * (go_vals[idx] - mean_dy - xmu * dot_p));
        }
      }
    }

    test::ExpectTensorNear(y, exp_y, 1e-5f);
    test::ExpectTensorNear(bn.buffer("running_mean"), exp_rm, 1e-5f);
    test::ExpectTensorNear(bn.buffer("running_var"), exp_rv, 1e-5f);
    EXPECT_EQ(ReadInt64Scalar(bn.buffer("num_batches_tracked")), 1);
    test::ExpectTensorNear(x->grad(), exp_dx, 1e-5f);
    if (cfg.affine) {
      test::ExpectTensorNear(bn.parameter("weight")->grad(), exp_dw, 1e-4f);
      test::ExpectTensorNear(bn.parameter("bias")->grad(), exp_db, 1e-4f);
    }

    // Eval mode vectorized/scalar forward + backward check.
    bn.Eval();
    auto x_eval = std::make_shared<Tensor>(x_vals.data(), dims,
                                           DataType::kFLOAT32, GetDevice());
    x_eval->RequiresGrad();
    auto y_eval = bn({x_eval})[0];
    y_eval->Backward(go);
    ASSERT_NE(x_eval->grad(), nullptr);
    EXPECT_EQ(ReadInt64Scalar(bn.buffer("num_batches_tracked")), 1);
  }
}

TEST_P(AutogradBatchNormTest, HighResLargeBatchDoubleVarianceGuard) {
  // Exercises m > 131,072 on both vectorized (VecSize=4, hw=4096) and scalar
  // (VecSize=1, odd hw=4095) paths so an extreme outlier at index 0 does not
  // cancel mantissa bits in shifted variance computation.
  struct GuardCase {
    const char *name;
    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;
  };
  const std::vector<GuardCase> cases = {
      {"vec4_64x64", 36, 2, 64, 64},
      {"scalar_63x65", 36, 2, 63, 65},
  };
  const float eps = 1e-5f;
  const float momentum = 1.0f;

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const int64_t hw = cfg.h * cfg.w;
    const int64_t m = cfg.n * hw;
    const std::vector<int64_t> dims{cfg.n, cfg.c, cfg.h, cfg.w};

    std::vector<float> x_vals(static_cast<size_t>(cfg.n * cfg.c * hw));
    for (int64_t bi = 0; bi < cfg.n; ++bi) {
      for (int64_t ch = 0; ch < cfg.c; ++ch) {
        for (int64_t p = 0; p < hw; ++p) {
          const int64_t idx = (bi * cfg.c + ch) * hw + p;
          x_vals[idx] =
              0.05f * std::sin(static_cast<float>(bi * hw + p) * 0.13f +
                               static_cast<float>(ch));
        }
      }
    }
    // Inject outlier at first_idx = 0 for both channels.
    x_vals[0] = 5000.0f;
    x_vals[hw] = -5000.0f;

    std::vector<double> ref_mean(static_cast<size_t>(cfg.c), 0.0);
    std::vector<double> ref_var_unbiased(static_cast<size_t>(cfg.c), 0.0);
    for (int64_t ch = 0; ch < cfg.c; ++ch) {
      double sum = 0.0;
      for (int64_t bi = 0; bi < cfg.n; ++bi) {
        for (int64_t p = 0; p < hw; ++p) {
          sum += static_cast<double>(x_vals[(bi * cfg.c + ch) * hw + p]);
        }
      }
      ref_mean[ch] = sum / static_cast<double>(m);
      double sq = 0.0;
      for (int64_t bi = 0; bi < cfg.n; ++bi) {
        for (int64_t p = 0; p < hw; ++p) {
          const double d =
              static_cast<double>(x_vals[(bi * cfg.c + ch) * hw + p]) -
              ref_mean[ch];
          sq += d * d;
        }
      }
      ref_var_unbiased[ch] = sq / static_cast<double>(m - 1);
    }

    nn::BatchNorm2d bn(cfg.c, eps, momentum, true, true, GetDevice());
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = bn({x})[0];

    auto rm_host = ToFloatVector(bn.buffer("running_mean"));
    auto rv_host = ToFloatVector(bn.buffer("running_var"));
    for (int64_t ch = 0; ch < cfg.c; ++ch) {
      EXPECT_NEAR(rm_host[ch], static_cast<float>(ref_mean[ch]), 1e-4f);
      EXPECT_NEAR(rv_host[ch], static_cast<float>(ref_var_unbiased[ch]), 1e-2f);
    }

    auto go = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
    go->Fill(1.0f);
    y->Backward(go);
    ASSERT_NE(x->grad(), nullptr);
    test::ExpectTensorNear(bn.parameter("bias")->grad(), static_cast<float>(m),
                           1e-1f);
  }
}

TEST_P(AutogradBatchNormTest, HighResCornerOutlierMedianOfMediansGuard) {
  // Guards against spatial (0, 0) corner aliasing on power-of-2 H*W and
  // multi-outlier cancellation at large m > 131,072 (N=64 with outliers at
  // images 0 and N/2, and N=128 where images 0 and 1 share chunk 0).
  struct CornerCase {
    const char *name;
    int64_t n;
    bool inject_second_image;
  };
  const std::vector<CornerCase> cases = {
      {"n64_64x64_two_corner_outliers", 64, false},
      {"n128_64x64_same_chunk_corner_outliers", 128, true},
  };
  const int64_t c = 2;
  const int64_t h = 64;
  const int64_t w = 64;
  const int64_t hw = h * w;
  const float eps = 1e-5f;
  const float momentum = 1.0f;

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const int64_t m = cfg.n * hw;
    const std::vector<int64_t> dims{cfg.n, c, h, w};
    std::vector<float> x_vals(static_cast<size_t>(cfg.n * c * hw));
    for (int64_t bi = 0; bi < cfg.n; ++bi) {
      for (int64_t ch = 0; ch < c; ++ch) {
        for (int64_t p = 0; p < hw; ++p) {
          const int64_t idx = (bi * c + ch) * hw + p;
          x_vals[idx] =
              0.3f + 0.01f * std::sin(static_cast<float>(bi * hw + p) * 0.17f +
                                      static_cast<float>(ch));
        }
      }
    }

    auto set_corner = [&](int64_t bi) {
      x_vals[(bi * c + 0) * hw] = 4096.7f;
      x_vals[(bi * c + 1) * hw] = -4096.7f;
    };
    set_corner(0);
    set_corner(cfg.n / 2);
    if (cfg.inject_second_image) {
      set_corner(1);
    }

    std::vector<double> ref_mean(static_cast<size_t>(c), 0.0);
    std::vector<double> ref_var_unbiased(static_cast<size_t>(c), 0.0);
    for (int64_t ch = 0; ch < c; ++ch) {
      double sum = 0.0;
      for (int64_t bi = 0; bi < cfg.n; ++bi) {
        for (int64_t p = 0; p < hw; ++p) {
          sum += static_cast<double>(x_vals[(bi * c + ch) * hw + p]);
        }
      }
      ref_mean[ch] = sum / static_cast<double>(m);
      double sq = 0.0;
      for (int64_t bi = 0; bi < cfg.n; ++bi) {
        for (int64_t p = 0; p < hw; ++p) {
          const double d = static_cast<double>(x_vals[(bi * c + ch) * hw + p]) -
                           ref_mean[ch];
          sq += d * d;
        }
      }
      ref_var_unbiased[ch] = sq / static_cast<double>(m - 1);
    }

    nn::BatchNorm2d bn(c, eps, momentum, true, true, GetDevice());
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    auto y = bn({x})[0];
    ASSERT_NE(y, nullptr);

    auto rm_host = ToFloatVector(bn.buffer("running_mean"));
    auto rv_host = ToFloatVector(bn.buffer("running_var"));
    for (int64_t ch = 0; ch < c; ++ch) {
      EXPECT_NEAR(rm_host[ch], static_cast<float>(ref_mean[ch]), 1e-4f);
      const float var_tol =
          static_cast<float>(std::max(1e-3, ref_var_unbiased[ch] * 1e-3));
      EXPECT_NEAR(rv_host[ch], static_cast<float>(ref_var_unbiased[ch]),
                  var_tol);
    }
  }
}

TEST_P(AutogradBatchNormTest, EvalModeSkipsStatsAndPrunesSavedInputWhenFrozen) {
  const int64_t n = 4;
  const int64_t c = 8;
  const int64_t h = 4;
  const int64_t w = 4;
  const int64_t hw = h * w;
  const std::vector<int64_t> dims{n, c, h, w};
  const float eps = 1e-5f;

  std::vector<float> x_vals(static_cast<size_t>(n * c * hw));
  std::vector<float> go_vals(static_cast<size_t>(n * c * hw));
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = std::sin(static_cast<float>(i) * 0.23f) * 1.5f;
    go_vals[i] = std::cos(static_cast<float>(i) * 0.17f);
  }
  std::vector<float> w_vals(static_cast<size_t>(c));
  std::vector<float> b_vals(static_cast<size_t>(c));
  std::vector<float> rm_vals(static_cast<size_t>(c));
  std::vector<float> rv_vals(static_cast<size_t>(c));
  for (int64_t ch = 0; ch < c; ++ch) {
    w_vals[ch] = 0.7f + 0.1f * static_cast<float>(ch);
    b_vals[ch] = -0.2f + 0.05f * static_cast<float>(ch);
    rm_vals[ch] = 0.15f * static_cast<float>(ch - 3);
    rv_vals[ch] = 0.5f + 0.2f * static_cast<float>(ch);
  }

  auto make_eval_bn = [&]() {
    nn::BatchNorm2d bn(c, eps, 0.1f, /*affine=*/true,
                       /*track_running_stats=*/true, GetDevice());
    bn.parameter("weight")->CopyFrom(Tensor(w_vals.data(),
                                            std::vector<int64_t>{c},
                                            DataType::kFLOAT32, GetDevice()));
    bn.parameter("bias")->CopyFrom(Tensor(b_vals.data(),
                                          std::vector<int64_t>{c},
                                          DataType::kFLOAT32, GetDevice()));
    bn.buffer("running_mean")
        ->CopyFrom(Tensor(rm_vals.data(), std::vector<int64_t>{c},
                          DataType::kFLOAT32, GetDevice()));
    bn.buffer("running_var")
        ->CopyFrom(Tensor(rv_vals.data(), std::vector<int64_t>{c},
                          DataType::kFLOAT32, GetDevice()));
    bn.Eval();
    return bn;
  };

  std::vector<float> exp_y(x_vals.size());
  std::vector<float> exp_dx(x_vals.size());
  std::vector<float> exp_dw(static_cast<size_t>(c), 0.0f);
  std::vector<float> exp_db(static_cast<size_t>(c), 0.0f);
  for (int64_t ch = 0; ch < c; ++ch) {
    const double invstd =
        1.0 / std::sqrt(static_cast<double>(rv_vals[ch]) + eps);
    for (int64_t bi = 0; bi < n; ++bi) {
      for (int64_t p = 0; p < hw; ++p) {
        const int64_t idx = (bi * c + ch) * hw + p;
        const double x_hat = (x_vals[idx] - rm_vals[ch]) * invstd;
        exp_y[idx] = static_cast<float>(x_hat * w_vals[ch] + b_vals[ch]);
        exp_dx[idx] = static_cast<float>(go_vals[idx] * w_vals[ch] * invstd);
        exp_dw[ch] += static_cast<float>(go_vals[idx] * x_hat);
        exp_db[ch] += go_vals[idx];
      }
    }
  }

  auto go = std::make_shared<Tensor>(go_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());

  // Verify direct autograd::BatchNorm2d in eval mode returns null save_mean &
  // save_invstd.
  {
    auto bn = make_eval_bn();
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    auto fn = std::make_shared<autograd::BatchNorm2d>(
        bn.buffer("running_mean"), bn.buffer("running_var"),
        bn.buffer("num_batches_tracked"), /*training=*/false, 0.1f, eps, c);
    auto outs = fn->Apply({x, bn.parameter("weight"), bn.parameter("bias")});
    ASSERT_EQ(outs.size(), 3u);
    EXPECT_EQ(outs[1], nullptr);
    EXPECT_EQ(outs[2], nullptr);
    test::ExpectTensorNear(outs[0], exp_y, 1e-5f);
  }

  // Case 1: Eval mode with frozen weight & bias (!need_grad_weight): must NOT
  // save the 4D input tensor while still producing exact grad_input.
  {
    auto bn = make_eval_bn();
    bn.parameter("weight")->set_requires_grad(false);
    bn.parameter("bias")->set_requires_grad(false);
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();

    bool saved_4d_input = false;
    {
      autograd::FunctionCtx::SavedTensorHooks hooks{
          .pack =
              [&](const std::shared_ptr<Tensor> &t) -> std::shared_ptr<void> {
            if (t && t->Dims() == dims) {
              saved_4d_input = true;
            }
            return t;
          },
          .unpack =
              [](const std::shared_ptr<void> &state) {
                return std::static_pointer_cast<Tensor>(state);
              },
      };
      autograd::FunctionCtx::SavedTensorHooksGuard guard(std::move(hooks));
      auto y = bn({x})[0];
      EXPECT_FALSE(saved_4d_input);
      test::ExpectTensorNear(y, exp_y, 1e-5f);
      y->Backward(go);
    }
    ASSERT_NE(x->grad(), nullptr);
    EXPECT_EQ(bn.parameter("weight")->grad(), nullptr);
    EXPECT_EQ(bn.parameter("bias")->grad(), nullptr);
    test::ExpectTensorNear(x->grad(), exp_dx, 1e-5f);
  }

  // Case 2: Eval mode with frozen weight but trainable bias (!need_grad_weight
  // && need_grad_bias): skips saving 4D input yet computes exact dx and db.
  {
    auto bn = make_eval_bn();
    bn.parameter("weight")->set_requires_grad(false);
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = bn({x})[0];
    y->Backward(go);
    ASSERT_NE(x->grad(), nullptr);
    EXPECT_EQ(bn.parameter("weight")->grad(), nullptr);
    ASSERT_NE(bn.parameter("bias")->grad(), nullptr);
    test::ExpectTensorNear(x->grad(), exp_dx, 1e-5f);
    test::ExpectTensorNear(bn.parameter("bias")->grad(), exp_db, 1e-5f);
  }

  // Case 3: Vectorized (hw=16) and scalar (hw=15) spatial dims at m=2560/2400
  // exercise both training and eval single-block paths across aligned/unaligned
  // shapes (multi-block Stage-1/Stage-2 at m > 8192 is covered below).
  for (const int64_t w_case : {int64_t{4}, int64_t{5}}) {
    const int64_t h_case = (w_case == 4) ? 4 : 3;
    const int64_t n_case = 160;
    const int64_t c_case = 4;
    const int64_t hw_case = h_case * w_case;
    const std::vector<int64_t> d_case{n_case, c_case, h_case, w_case};
    std::vector<float> xv(static_cast<size_t>(n_case * c_case * hw_case));
    std::vector<float> gv(static_cast<size_t>(n_case * c_case * hw_case));
    for (size_t i = 0; i < xv.size(); ++i) {
      xv[i] = std::sin(static_cast<float>(i % 509) * 0.11f) + 0.25f;
      gv[i] = std::cos(static_cast<float>(i % 499) * 0.13f);
    }
    nn::BatchNorm2d bn(c_case, eps, 0.1f, true, true, GetDevice());
    auto x = std::make_shared<Tensor>(xv.data(), d_case, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = bn({x})[0];
    auto g = std::make_shared<Tensor>(gv.data(), d_case, DataType::kFLOAT32,
                                      GetDevice());
    y->Backward(g);

    // Compare against CPU reference to validate CUDA Stage-1 vectorized/scalar.
    nn::BatchNorm2d bn_cpu(c_case, eps, 0.1f, true, true, Device());
    auto x_cpu = std::make_shared<Tensor>(xv.data(), d_case, DataType::kFLOAT32,
                                          Device());
    x_cpu->RequiresGrad();
    auto y_cpu = bn_cpu({x_cpu})[0];
    auto g_cpu = std::make_shared<Tensor>(gv.data(), d_case, DataType::kFLOAT32,
                                          Device());
    y_cpu->Backward(g_cpu);

    test::ExpectTensorNear(y, ToFloatVector(y_cpu), 1e-4f);
    test::ExpectTensorNear(x->grad(), ToFloatVector(x_cpu->grad()), 1e-4f);
    test::ExpectTensorNear(bn.parameter("weight")->grad(),
                           ToFloatVector(bn_cpu.parameter("weight")->grad()),
                           1e-3f);
    test::ExpectTensorNear(bn.parameter("bias")->grad(),
                           ToFloatVector(bn_cpu.parameter("bias")->grad()),
                           1e-3f);

    // Eval mode on the same m=2560/2400 shapes validates eval backward
    // reduction (kEvalFromRunning=true) and scalar/vectorized eval dx.
    std::vector<float> cw(static_cast<size_t>(c_case));
    std::vector<float> cb(static_cast<size_t>(c_case));
    std::vector<float> crm(static_cast<size_t>(c_case));
    std::vector<float> crv(static_cast<size_t>(c_case));
    for (int64_t ch = 0; ch < c_case; ++ch) {
      cw[ch] = 0.8f + 0.15f * static_cast<float>(ch);
      cb[ch] = -0.1f + 0.07f * static_cast<float>(ch);
      crm[ch] = -0.2f + 0.12f * static_cast<float>(ch);
      crv[ch] = 0.6f + 0.25f * static_cast<float>(ch);
    }
    nn::BatchNorm2d bn_eval(c_case, eps, 0.1f, true, true, GetDevice());
    bn_eval.parameter("weight")->CopyFrom(
        Tensor(cw.data(), std::vector<int64_t>{c_case}, DataType::kFLOAT32,
               GetDevice()));
    bn_eval.parameter("bias")->CopyFrom(
        Tensor(cb.data(), std::vector<int64_t>{c_case}, DataType::kFLOAT32,
               GetDevice()));
    bn_eval.buffer("running_mean")
        ->CopyFrom(Tensor(crm.data(), std::vector<int64_t>{c_case},
                          DataType::kFLOAT32, GetDevice()));
    bn_eval.buffer("running_var")
        ->CopyFrom(Tensor(crv.data(), std::vector<int64_t>{c_case},
                          DataType::kFLOAT32, GetDevice()));
    bn_eval.Eval();

    auto xe = std::make_shared<Tensor>(xv.data(), d_case, DataType::kFLOAT32,
                                       GetDevice());
    xe->RequiresGrad();
    auto ye = bn_eval({xe})[0];
    ye->Backward(g);

    std::vector<float> ref_y(xv.size());
    std::vector<float> ref_dx(xv.size());
    std::vector<float> ref_dw(static_cast<size_t>(c_case), 0.0f);
    std::vector<float> ref_db(static_cast<size_t>(c_case), 0.0f);
    for (int64_t ch = 0; ch < c_case; ++ch) {
      const double invstd = 1.0 / std::sqrt(static_cast<double>(crv[ch]) + eps);
      double dw_sum = 0.0;
      double db_sum = 0.0;
      for (int64_t bi = 0; bi < n_case; ++bi) {
        for (int64_t p = 0; p < hw_case; ++p) {
          const int64_t idx = (bi * c_case + ch) * hw_case + p;
          const double x_hat = (xv[idx] - crm[ch]) * invstd;
          ref_y[idx] = static_cast<float>(x_hat * cw[ch] + cb[ch]);
          ref_dx[idx] = static_cast<float>(gv[idx] * cw[ch] * invstd);
          dw_sum += gv[idx] * x_hat;
          db_sum += gv[idx];
        }
      }
      ref_dw[ch] = static_cast<float>(dw_sum);
      ref_db[ch] = static_cast<float>(db_sum);
    }

    test::ExpectTensorNear(ye, ref_y, 1e-5f);
    test::ExpectTensorNear(xe->grad(), ref_dx, 1e-5f);
    test::ExpectTensorNear(bn_eval.parameter("weight")->grad(), ref_dw, 1e-3f);
    test::ExpectTensorNear(bn_eval.parameter("bias")->grad(), ref_db, 1e-3f);
  }
}

TEST_P(AutogradBatchNormTest,
       MixedDtypeLowPrecisionInputWithFP32AffineAndScaledGrad) {
  const float eps = 1e-5f;
  const float momentum = 0.1f;

  // Verify PyTorch-style mixed-dtype BatchNorm2d (FP16/BF16 4D activations +
  // FP32 1D weight/bias/running_stats) in both train & eval modes across
  // vectorized (hw=16) and scalar (hw=15) spatial sizes.
  struct Case {
    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;
    DataType dtype;
    bool training;
  };
  const std::vector<Case> cases = {
      {4, 8, 4, 4, DataType::kFLOAT16, true},
      {4, 8, 4, 4, DataType::kBFLOAT16, true},
      {4, 6, 3, 5, DataType::kFLOAT16, true},
      {4, 6, 3, 5, DataType::kBFLOAT16, false},
      {4, 8, 4, 4, DataType::kFLOAT16, false},
  };

  for (const auto &cfg : cases) {
    const std::vector<int64_t> dims{cfg.n, cfg.c, cfg.h, cfg.w};
    const size_t numel = static_cast<size_t>(cfg.n * cfg.c * cfg.h * cfg.w);
    std::vector<float> xv(numel);
    std::vector<float> gv(numel);
    for (size_t i = 0; i < numel; ++i) {
      xv[i] = std::sin(static_cast<float>(i) * 0.17f) * 1.2f + 0.2f;
      gv[i] = std::cos(static_cast<float>(i) * 0.23f) * 0.5f;
    }
    std::vector<float> wv(static_cast<size_t>(cfg.c));
    std::vector<float> bv(static_cast<size_t>(cfg.c));
    std::vector<float> rmv(static_cast<size_t>(cfg.c));
    std::vector<float> rvv(static_cast<size_t>(cfg.c));
    for (int64_t ch = 0; ch < cfg.c; ++ch) {
      wv[ch] = 0.8f + 0.05f * static_cast<float>(ch);
      bv[ch] = -0.15f + 0.03f * static_cast<float>(ch);
      rmv[ch] = 0.1f * static_cast<float>(ch - 3);
      rvv[ch] = 0.7f + 0.15f * static_cast<float>(ch);
    }

    auto make_bn = [&]() {
      nn::BatchNorm2d bn(cfg.c, eps, momentum, /*affine=*/true,
                         /*track_running_stats=*/true, GetDevice());
      bn.parameter("weight")->CopyFrom(Tensor(wv.data(),
                                              std::vector<int64_t>{cfg.c},
                                              DataType::kFLOAT32, GetDevice()));
      bn.parameter("bias")->CopyFrom(Tensor(bv.data(),
                                            std::vector<int64_t>{cfg.c},
                                            DataType::kFLOAT32, GetDevice()));
      bn.buffer("running_mean")
          ->CopyFrom(Tensor(rmv.data(), std::vector<int64_t>{cfg.c},
                            DataType::kFLOAT32, GetDevice()));
      bn.buffer("running_var")
          ->CopyFrom(Tensor(rvv.data(), std::vector<int64_t>{cfg.c},
                            DataType::kFLOAT32, GetDevice()));
      if (cfg.training) {
        bn.Train();
      } else {
        bn.Eval();
      }
      return bn;
    };

    auto bn_ref = make_bn();
    auto x_ref = std::make_shared<Tensor>(xv.data(), dims, DataType::kFLOAT32,
                                          GetDevice());
    x_ref->RequiresGrad();
    auto y_ref = bn_ref({x_ref})[0];
    auto g_ref = std::make_shared<Tensor>(gv.data(), dims, DataType::kFLOAT32,
                                          GetDevice());
    y_ref->Backward(g_ref);

    auto bn_amp = make_bn();
    auto x_amp = std::make_shared<Tensor>(x_ref->Detach()->To(cfg.dtype));
    x_amp->RequiresGrad();
    auto y_amp = bn_amp({x_amp})[0];
    EXPECT_EQ(y_amp->Dtype(), cfg.dtype);
    auto g_amp = std::make_shared<Tensor>(g_ref->To(cfg.dtype));
    y_amp->Backward(g_amp);

    ASSERT_NE(x_amp->grad(), nullptr);
    EXPECT_EQ(x_amp->grad()->Dtype(), cfg.dtype);
    ASSERT_NE(bn_amp.parameter("weight")->grad(), nullptr);
    ASSERT_NE(bn_amp.parameter("bias")->grad(), nullptr);
    EXPECT_EQ(bn_amp.parameter("weight")->grad()->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(bn_amp.parameter("bias")->grad()->Dtype(), DataType::kFLOAT32);

    const float tol = cfg.dtype == DataType::kFLOAT16 ? 2e-2f : 5e-2f;
    const float grad_tol = cfg.dtype == DataType::kFLOAT16 ? 5e-2f : 2e-1f;
    test::ExpectTensorNear(
        std::make_shared<Tensor>(y_amp->To(DataType::kFLOAT32)),
        ToFloatVector(y_ref), tol);
    test::ExpectTensorNear(
        std::make_shared<Tensor>(x_amp->grad()->To(DataType::kFLOAT32)),
        ToFloatVector(x_ref->grad()), tol);
    test::ExpectTensorNear(bn_amp.parameter("weight")->grad(),
                           ToFloatVector(bn_ref.parameter("weight")->grad()),
                           grad_tol);
    test::ExpectTensorNear(bn_amp.parameter("bias")->grad(),
                           ToFloatVector(bn_ref.parameter("bias")->grad()),
                           grad_tol);
  }

  // Scaled FP16 gradient test: M = 4 * 4 * 4 = 64, grad_output = 2048.0 (finite
  // in FP16) -> exact dBias = 131072.0 > FP16 max (65504). Keeping 1D BN
  // weight/bias gradients in FP32 prevents silent FP16 overflow.
  const std::vector<int64_t> scaled_dims{4, 4, 4, 4};
  std::vector<float> scaled_x(4 * 4 * 4 * 4);
  for (size_t i = 0; i < scaled_x.size(); ++i) {
    scaled_x[i] = std::sin(static_cast<float>(i) * 0.31f);
  }
  nn::BatchNorm2d bn_scaled(4, eps, momentum, true, true, GetDevice());
  auto x_fp32 = std::make_shared<Tensor>(scaled_x.data(), scaled_dims,
                                         DataType::kFLOAT32, GetDevice());
  auto x_fp16 = std::make_shared<Tensor>(x_fp32->To(DataType::kFLOAT16));
  x_fp16->RequiresGrad();
  auto y_fp16 = bn_scaled({x_fp16})[0];
  EXPECT_EQ(y_fp16->Dtype(), DataType::kFLOAT16);

  auto go_fp32 =
      std::make_shared<Tensor>(scaled_dims, DataType::kFLOAT32, GetDevice());
  go_fp32->Fill(2048.0f);
  auto go_fp16 = std::make_shared<Tensor>(go_fp32->To(DataType::kFLOAT16));
  y_fp16->Backward(go_fp16);

  ASSERT_NE(bn_scaled.parameter("bias")->grad(), nullptr);
  ASSERT_NE(bn_scaled.parameter("weight")->grad(), nullptr);
  EXPECT_EQ(bn_scaled.parameter("bias")->grad()->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(bn_scaled.parameter("weight")->grad()->Dtype(), DataType::kFLOAT32);
  test::ExpectTensorNear(bn_scaled.parameter("bias")->grad(), 131072.0f, 1.0f);
  for (float v : ToFloatVector(bn_scaled.parameter("weight")->grad())) {
    EXPECT_TRUE(std::isfinite(v));
  }
}

TEST_P(AutogradBatchNormTest, AdaptiveSingleBlockAndZeroAllocBackwardPaths) {
  // Exercises adaptive ComputeBatchNormSpatialBlocks (SingleBlock for
  // m <= 8192 and c >= 32 && m <= 32768; multi-block for c < 32 && m > 8192)
  // and both the zero-alloc direct_from_grads training backward path and the
  // channel_params_buf fallback when weight grad is frozen.
  struct ShapeCase {
    const char *name;
    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;
    bool freeze_weight;
    bool eval_mode;
  };
  const std::vector<ShapeCase> cases = {
      {"single_block_m8192_c32", 32, 32, 16, 16, false, false},
      {"single_block_m16384_c32", 64, 32, 16, 16, false, false},
      {"single_block_frozen_weight_fallback", 32, 32, 8, 8, true, false},
      {"multi_block_train_c4_m16384", 64, 4, 16, 16, false, false},
      {"multi_block_eval_c4_m16384", 64, 4, 16, 16, false, true},
  };
  const float eps = 1e-5f;
  const float momentum = 0.1f;

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const std::vector<int64_t> dims{cfg.n, cfg.c, cfg.h, cfg.w};
    const size_t numel = static_cast<size_t>(cfg.n * cfg.c * cfg.h * cfg.w);
    std::vector<float> xv(numel);
    std::vector<float> gv(numel);
    for (size_t i = 0; i < numel; ++i) {
      xv[i] = std::sin(static_cast<float>(i % 701) * 0.13f) * 1.1f + 0.15f;
      gv[i] = std::cos(static_cast<float>(i % 653) * 0.17f) * 0.4f;
    }

    auto make_bn = [&](Device dev) {
      nn::BatchNorm2d bn(cfg.c, eps, momentum, /*affine=*/true,
                         /*track_running_stats=*/true, dev);
      if (cfg.freeze_weight) {
        bn.parameter("weight")->set_requires_grad(false);
      }
      if (cfg.eval_mode) {
        bn.Eval();
      }
      return bn;
    };

    auto bn_cpu = make_bn(Device());
    auto x_cpu =
        std::make_shared<Tensor>(xv.data(), dims, DataType::kFLOAT32, Device());
    x_cpu->RequiresGrad();
    auto g_cpu =
        std::make_shared<Tensor>(gv.data(), dims, DataType::kFLOAT32, Device());
    auto y_cpu = bn_cpu({x_cpu})[0];
    y_cpu->Backward(g_cpu);

    auto bn_dev = make_bn(GetDevice());
    auto x_dev = std::make_shared<Tensor>(xv.data(), dims, DataType::kFLOAT32,
                                          GetDevice());
    x_dev->RequiresGrad();
    auto g_dev = std::make_shared<Tensor>(gv.data(), dims, DataType::kFLOAT32,
                                          GetDevice());
    auto y_dev = bn_dev({x_dev})[0];
    y_dev->Backward(g_dev);

    test::ExpectTensorNear(y_dev, ToFloatVector(y_cpu), 1e-4f);
    test::ExpectTensorNear(x_dev->grad(), ToFloatVector(x_cpu->grad()), 1e-4f);
    test::ExpectTensorNear(bn_dev.parameter("bias")->grad(),
                           ToFloatVector(bn_cpu.parameter("bias")->grad()),
                           2e-3f);
    if (cfg.freeze_weight) {
      EXPECT_EQ(bn_dev.parameter("weight")->grad(), nullptr);
    } else {
      test::ExpectTensorNear(bn_dev.parameter("weight")->grad(),
                             ToFloatVector(bn_cpu.parameter("weight")->grad()),
                             2e-3f);
    }

    // Verify BF16 & FP16 AMP (FP32 1D affine -> zero-alloc direct_from_grads)
    // on the adaptive SingleBlock training case.
    if (!cfg.freeze_weight && !cfg.eval_mode && cfg.c >= 32) {
      for (const DataType dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
        auto bn_amp = make_bn(GetDevice());
        auto x_amp = std::make_shared<Tensor>(x_dev->Detach()->To(dt));
        x_amp->RequiresGrad();
        auto g_amp = std::make_shared<Tensor>(g_dev->To(dt));
        auto y_amp = bn_amp({x_amp})[0];
        y_amp->Backward(g_amp);
        const float tol = (dt == DataType::kFLOAT16) ? 2e-2f : 5e-2f;
        test::ExpectTensorNear(
            std::make_shared<Tensor>(y_amp->To(DataType::kFLOAT32)),
            ToFloatVector(y_cpu), tol);
        test::ExpectTensorNear(
            std::make_shared<Tensor>(x_amp->grad()->To(DataType::kFLOAT32)),
            ToFloatVector(x_cpu->grad()), tol);
      }
    }
  }
}

TEST_P(AutogradBatchNormTest, FusedSingleBlockBitwiseParityAndEdgeCases) {
  // Exercises CUDA single-CTA fused forward & backward kernels (c >= 32,
  // spatial_blocks == 1) and Pow2ShiftOrNeg1 indexing across power-of-2
  // vectorized (hw=16) and non-power-of-2 scalar (hw=15) shapes, affine /
  // non-affine, frozen weight/bias, track_running_stats=false, same-dtype
  // WeightT != StatType, and FP32/BF16/FP16/FP64.
  struct Case {
    const char *name;
    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;
    bool affine;
    bool freeze_weight;
    bool freeze_bias;
    bool track_running_stats;
    DataType input_dtype;
    bool affine_fp32;
  };
  const std::vector<Case> cases = {
      {"c32_hw16_fp32_full", 4, 32, 4, 4, true, false, false, true,
       DataType::kFLOAT32, true},
      {"c32_hw15_fp32_scalar", 4, 32, 3, 5, true, false, false, true,
       DataType::kFLOAT32, true},
      {"c64_hw16_fp32_no_affine", 4, 64, 4, 4, false, false, false, true,
       DataType::kFLOAT32, true},
      {"c64_hw16_fp32_frozen_w", 4, 64, 4, 4, true, true, false, true,
       DataType::kFLOAT32, true},
      {"c64_hw16_fp32_frozen_b", 4, 64, 4, 4, true, false, true, true,
       DataType::kFLOAT32, true},
      {"c96_hw16_fp32_no_track", 4, 96, 4, 4, true, false, false, false,
       DataType::kFLOAT32, true},
      {"c32_hw16_bf16_amp_fp32w", 4, 32, 4, 4, true, false, false, true,
       DataType::kBFLOAT16, true},
      {"c64_hw15_bf16_same_w", 4, 64, 3, 5, true, false, false, true,
       DataType::kBFLOAT16, false},
      {"c96_hw16_fp16_amp_fp32w", 4, 96, 4, 4, true, false, false, true,
       DataType::kFLOAT16, true},
      {"c32_hw16_fp16_same_w_frozen_w", 4, 32, 4, 4, true, true, false, false,
       DataType::kFLOAT16, false},
      {"c32_hw16_fp64", 2, 32, 4, 4, true, false, false, true,
       DataType::kFLOAT64, false},
      {"c32_hw16_fp64_fp32w", 2, 32, 4, 4, true, false, false, true,
       DataType::kFLOAT64, true},
      {"c32_hw15_fp64_no_affine", 2, 32, 3, 5, false, false, false, true,
       DataType::kFLOAT64, false},
  };
  const float eps = 1e-5f;
  const float momentum = 0.1f;

  for (const auto &cfg : cases) {
    SCOPED_TRACE(cfg.name);
    const std::vector<int64_t> dims{cfg.n, cfg.c, cfg.h, cfg.w};
    const size_t numel = static_cast<size_t>(cfg.n * cfg.c * cfg.h * cfg.w);
    std::vector<float> xv(numel);
    std::vector<float> gv(numel);
    for (size_t i = 0; i < numel; ++i) {
      xv[i] = std::sin(static_cast<float>(i % 733) * 0.13f) * 1.1f + 0.2f;
      gv[i] = std::cos(static_cast<float>(i % 677) * 0.19f) * 0.5f;
    }
    std::vector<float> wv(static_cast<size_t>(cfg.c));
    std::vector<float> bv(static_cast<size_t>(cfg.c));
    for (int64_t ch = 0; ch < cfg.c; ++ch) {
      wv[ch] = 0.75f + 0.01f * static_cast<float>(ch);
      bv[ch] = -0.2f + 0.005f * static_cast<float>(ch);
    }

    auto build_bn = [&](Device dev) {
      nn::BatchNorm2d bn(cfg.c, eps, momentum, cfg.affine,
                         cfg.track_running_stats, dev);
      if (cfg.affine) {
        bn.parameter("weight")->CopyFrom(Tensor(
            wv.data(), std::vector<int64_t>{cfg.c}, DataType::kFLOAT32, dev));
        bn.parameter("bias")->CopyFrom(Tensor(
            bv.data(), std::vector<int64_t>{cfg.c}, DataType::kFLOAT32, dev));
        if (!cfg.affine_fp32 && cfg.input_dtype != DataType::kFLOAT32) {
          bn.To(cfg.input_dtype);
        }
        if (cfg.freeze_weight) {
          bn.parameter("weight")->set_requires_grad(false);
        }
        if (cfg.freeze_bias) {
          bn.parameter("bias")->set_requires_grad(false);
        }
      } else if (!cfg.affine_fp32 && cfg.input_dtype != DataType::kFLOAT32) {
        bn.To(cfg.input_dtype);
      }
      return bn;
    };

    auto run_on = [&](Device dev) {
      auto bn = build_bn(dev);
      auto x_fp32 =
          std::make_shared<Tensor>(xv.data(), dims, DataType::kFLOAT32, dev);
      auto g_fp32 =
          std::make_shared<Tensor>(gv.data(), dims, DataType::kFLOAT32, dev);
      auto x = (cfg.input_dtype == DataType::kFLOAT32)
                   ? x_fp32
                   : std::make_shared<Tensor>(x_fp32->To(cfg.input_dtype));
      auto g = (cfg.input_dtype == DataType::kFLOAT32)
                   ? g_fp32
                   : std::make_shared<Tensor>(g_fp32->To(cfg.input_dtype));
      x->RequiresGrad();
      auto y = bn({x})[0];
      y->Backward(g);
      struct Out {
        std::vector<float> y;
        std::vector<float> dx;
        std::vector<float> dw;
        std::vector<float> db;
        std::vector<float> rm;
        std::vector<float> rv;
      };
      Out out;
      out.y =
          ToFloatVector(std::make_shared<Tensor>(y->To(DataType::kFLOAT32)));
      out.dx = ToFloatVector(
          std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)));
      if (cfg.affine && !cfg.freeze_weight) {
        EXPECT_NE(bn.parameter("weight")->grad(), nullptr);
        if (bn.parameter("weight")->grad() != nullptr) {
          out.dw = ToFloatVector(std::make_shared<Tensor>(
              bn.parameter("weight")->grad()->To(DataType::kFLOAT32)));
        }
      } else if (cfg.affine) {
        EXPECT_EQ(bn.parameter("weight")->grad(), nullptr);
      }
      if (cfg.affine && !cfg.freeze_bias) {
        EXPECT_NE(bn.parameter("bias")->grad(), nullptr);
        if (bn.parameter("bias")->grad() != nullptr) {
          out.db = ToFloatVector(std::make_shared<Tensor>(
              bn.parameter("bias")->grad()->To(DataType::kFLOAT32)));
        }
      } else if (cfg.affine) {
        EXPECT_EQ(bn.parameter("bias")->grad(), nullptr);
      }
      if (cfg.track_running_stats) {
        out.rm = ToFloatVector(std::make_shared<Tensor>(
            bn.buffer("running_mean")->To(DataType::kFLOAT32)));
        out.rv = ToFloatVector(std::make_shared<Tensor>(
            bn.buffer("running_var")->To(DataType::kFLOAT32)));
      }
      return out;
    };

    const auto ref = run_on(Device());
    const auto got = run_on(GetDevice());
    const auto got2 = run_on(GetDevice());
    EXPECT_EQ(got.y, got2.y);
    EXPECT_EQ(got.dx, got2.dx);

    const float tol =
        (cfg.input_dtype == DataType::kFLOAT32 ||
         cfg.input_dtype == DataType::kFLOAT64)
            ? 1e-4f
            : (cfg.input_dtype == DataType::kFLOAT16 ? 1e-2f : 5e-2f);
    const float gtol =
        (cfg.input_dtype == DataType::kFLOAT32 ||
         cfg.input_dtype == DataType::kFLOAT64)
            ? 5e-4f
            : (cfg.input_dtype == DataType::kFLOAT16 ? 3e-2f : 1.5e-1f);
    ASSERT_EQ(got.y.size(), ref.y.size());
    for (size_t i = 0; i < ref.y.size(); ++i) {
      EXPECT_NEAR(got.y[i], ref.y[i], tol);
      EXPECT_NEAR(got.dx[i], ref.dx[i], tol);
    }
    for (size_t i = 0; i < ref.dw.size(); ++i) {
      EXPECT_NEAR(got.dw[i], ref.dw[i], gtol);
    }
    for (size_t i = 0; i < ref.db.size(); ++i) {
      EXPECT_NEAR(got.db[i], ref.db[i], gtol);
    }
    for (size_t i = 0; i < ref.rm.size(); ++i) {
      EXPECT_NEAR(got.rm[i], ref.rm[i], tol);
      EXPECT_NEAR(got.rv[i], ref.rv[i], tol);
    }
  }

  // Direct 0-ULP bitwise parity between CUDA fused single-block (c=32) and
  // unfused single-block (c=16) paths on matching channel slices (power-of-2
  // m=64 so inv_m is exact and channel_params/fused formulas match bit-exact).
  if (GetDevice().IsCUDA()) {
    constexpr int64_t kN = 4;
    constexpr int64_t kH = 4;
    constexpr int64_t kW = 4;
    constexpr int64_t kHW = kH * kW;
    constexpr int64_t kCUnfused = 16;
    constexpr int64_t kCFused = 32;
    std::vector<float> x32(static_cast<size_t>(kN * kCFused * kHW));
    std::vector<float> g32(static_cast<size_t>(kN * kCFused * kHW));
    std::vector<float> w32(kCFused);
    std::vector<float> b32(kCFused);
    for (int64_t ch = 0; ch < kCFused; ++ch) {
      w32[ch] = 0.8f + 0.015f * static_cast<float>(ch % kCUnfused);
      b32[ch] = -0.15f + 0.007f * static_cast<float>(ch % kCUnfused);
    }
    for (int64_t n = 0; n < kN; ++n) {
      for (int64_t ch = 0; ch < kCFused; ++ch) {
        for (int64_t p = 0; p < kHW; ++p) {
          const int64_t src_ch = ch % kCUnfused;
          const size_t dst = static_cast<size_t>((n * kCFused + ch) * kHW + p);
          const int64_t seed = (n * kCUnfused + src_ch) * kHW + p;
          x32[dst] = std::sin(static_cast<float>(seed) * 0.17f) * 1.2f + 0.3f;
          g32[dst] = std::cos(static_cast<float>(seed) * 0.23f) * 0.4f;
        }
      }
    }
    std::vector<float> x16(static_cast<size_t>(kN * kCUnfused * kHW));
    std::vector<float> g16(static_cast<size_t>(kN * kCUnfused * kHW));
    for (int64_t n = 0; n < kN; ++n) {
      for (int64_t ch = 0; ch < kCUnfused; ++ch) {
        const size_t src = static_cast<size_t>((n * kCFused + ch) * kHW);
        const size_t dst = static_cast<size_t>((n * kCUnfused + ch) * kHW);
        std::copy_n(x32.begin() + src, kHW, x16.begin() + dst);
        std::copy_n(g32.begin() + src, kHW, g16.begin() + dst);
      }
    }
    auto run_slice = [&](int64_t c, const std::vector<float> &xv_in,
                         const std::vector<float> &gv_in) {
      nn::BatchNorm2d bn(c, eps, momentum, true, true, GetDevice());
      bn.parameter("weight")->CopyFrom(Tensor(w32.data(),
                                              std::vector<int64_t>{c},
                                              DataType::kFLOAT32, GetDevice()));
      bn.parameter("bias")->CopyFrom(Tensor(b32.data(), std::vector<int64_t>{c},
                                            DataType::kFLOAT32, GetDevice()));
      auto x = std::make_shared<Tensor>(xv_in.data(),
                                        std::vector<int64_t>{kN, c, kH, kW},
                                        DataType::kFLOAT32, GetDevice());
      auto g = std::make_shared<Tensor>(gv_in.data(),
                                        std::vector<int64_t>{kN, c, kH, kW},
                                        DataType::kFLOAT32, GetDevice());
      x->RequiresGrad();
      auto y = bn({x})[0];
      y->Backward(g);
      return std::pair<std::vector<float>, std::vector<float>>{
          ToFloatVector(y), ToFloatVector(x->grad())};
    };
    const auto [y16, dx16] = run_slice(kCUnfused, x16, g16);
    const auto [y32, dx32] = run_slice(kCFused, x32, g32);
    for (int64_t n = 0; n < kN; ++n) {
      for (int64_t ch = 0; ch < kCUnfused; ++ch) {
        const size_t off16 = static_cast<size_t>((n * kCUnfused + ch) * kHW);
        const size_t off32 = static_cast<size_t>((n * kCFused + ch) * kHW);
        EXPECT_EQ(std::memcmp(y16.data() + off16, y32.data() + off32,
                              static_cast<size_t>(kHW) * sizeof(float)),
                  0);
        EXPECT_EQ(std::memcmp(dx16.data() + off16, dx32.data() + off32,
                              static_cast<size_t>(kHW) * sizeof(float)),
                  0);
      }
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradBatchNormTest);
