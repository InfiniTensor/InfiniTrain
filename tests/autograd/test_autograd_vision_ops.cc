#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/pooling.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/nn/vision_utils.h"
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

std::vector<int64_t> ToIndexVector(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  std::vector<int64_t> out(cpu.NumElements());
  if (cpu.Dtype() == DataType::kINT32) {
    const auto *ptr = static_cast<const int32_t *>(cpu.DataPtr());
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = static_cast<int64_t>(ptr[i]);
    }
  } else {
    const auto *ptr = static_cast<const int64_t *>(cpu.DataPtr());
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = ptr[i];
    }
  }
  return out;
}

double DotProduct(const std::vector<float> &a, const std::vector<float> &b) {
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return sum;
}

std::vector<float> NumericalGrad(const std::vector<float> &x_vals,
                                 const std::vector<int64_t> &dims,
                                 const std::vector<float> &grad_out,
                                 Device device,
                                 const std::function<std::shared_ptr<Tensor>(
                                     const std::shared_ptr<Tensor> &)> &fn,
                                 float eps = 1e-3f) {
  std::vector<float> num_grad(x_vals.size(), 0.0f);
  std::vector<float> perturbed = x_vals;
  for (size_t i = 0; i < x_vals.size(); ++i) {
    perturbed[i] = x_vals[i] + eps;
    auto xp = std::make_shared<Tensor>(perturbed.data(), dims,
                                       DataType::kFLOAT32, device);
    const double lp = DotProduct(ToFloatVector(fn(xp)), grad_out);

    perturbed[i] = x_vals[i] - eps;
    auto xm = std::make_shared<Tensor>(perturbed.data(), dims,
                                       DataType::kFLOAT32, device);
    const double lm = DotProduct(ToFloatVector(fn(xm)), grad_out);

    perturbed[i] = x_vals[i];
    num_grad[i] = static_cast<float>((lp - lm) / (2.0 * eps));
  }
  return num_grad;
}

}  // namespace

class AutogradVisionOpsTest : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradVisionOpsTest, VisionUtilsShapeValidation) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 8, 8},
                                    DataType::kFLOAT32, GetDevice(), true);
  x->Fill(1.0f);
  auto checked = nn::EnsureContiguous4D(x, "TestOp");
  // Already contiguous: must return the same tensor without adding a NoOp node.
  EXPECT_EQ(checked.get(), x.get());
  EXPECT_EQ(checked->grad_fn(), nullptr);

  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{16},
                                       DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(nn::ValidateAndComputeConv2dOutputShape(
                {2, 3, 32, 32}, {16, 3, 3, 3}, bias, {1, 1}, {1, 1}, {1, 1}, 1),
            (std::vector<int64_t>{2, 16, 32, 32}));
  EXPECT_EQ(
      nn::ValidateAndComputeConv2dOutputShape(
          {2, 16, 32, 32}, {16, 1, 3, 3}, nullptr, {2, 2}, {1, 1}, {1, 1}, 16),
      (std::vector<int64_t>{2, 16, 16, 16}));
  EXPECT_EQ(nn::ValidateAndComputePool2dOutputShape({2, 8, 7, 9}, {3, 3},
                                                    {2, 2}, {1, 1}),
            (std::vector<int64_t>{2, 8, 4, 5}));
}

TEST_P(AutogradVisionOpsTest, ReLUForwardBackwardBoundaries) {
  const std::vector<int64_t> dims{2, 2, 2, 1};
  std::vector<float> x_vals{-3.0f, -0.0f, 0.0f,   0.25f,
                            1.5f,  6.0f,  -1e-6f, 2.0f};
  std::vector<float> go_vals{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};

  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  x->RequiresGrad();
  nn::ReLU relu;
  auto y = relu({x})[0];
  EXPECT_EQ(y->Dims(), dims);
  test::ExpectTensorFloatEqual(
      y, {0.0f, 0.0f, 0.0f, 0.25f, 1.5f, 6.0f, 0.0f, 2.0f});

  auto go = std::make_shared<Tensor>(go_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  y->Backward(go);
  test::ExpectTensorFloatEqual(
      x->grad(), {0.0f, 0.0f, 0.0f, 4.0f, 5.0f, 6.0f, 0.0f, 8.0f});

  // Functional wrapper produces identical forward & backward.
  auto x2 = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  x2->RequiresGrad();
  auto y2 = nn::function::ReLU(x2);
  test::ExpectTensorFloatEqual(
      y2, {0.0f, 0.0f, 0.0f, 0.25f, 1.5f, 6.0f, 0.0f, 2.0f});
  y2->Backward(go);
  test::ExpectTensorFloatEqual(
      x2->grad(), {0.0f, 0.0f, 0.0f, 4.0f, 5.0f, 6.0f, 0.0f, 8.0f});
}

TEST_P(AutogradVisionOpsTest, ReLU6ForwardBackwardBoundaries) {
  const std::vector<int64_t> dims{2, 1, 2, 2};
  std::vector<float> x_vals{-2.0f, 0.0f, 0.5f, 3.0f, 5.99f, 6.0f, 6.01f, 12.0f};
  std::vector<float> go_vals{1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, 8.5f};

  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  x->RequiresGrad();
  nn::ReLU6 relu6;
  auto y = relu6({x})[0];
  test::ExpectTensorFloatEqual(
      y, {0.0f, 0.0f, 0.5f, 3.0f, 5.99f, 6.0f, 6.0f, 6.0f});

  auto go = std::make_shared<Tensor>(go_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  y->Backward(go);
  // Exact PyTorch F.relu6 boundaries: grad is 0 at x <= 0 and x >= 6.
  test::ExpectTensorFloatEqual(
      x->grad(), {0.0f, 0.0f, 3.5f, 4.5f, 5.5f, 0.0f, 0.0f, 0.0f});

  auto x2 = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  x2->RequiresGrad();
  auto y2 = nn::function::ReLU6(x2);
  test::ExpectTensorFloatEqual(
      y2, {0.0f, 0.0f, 0.5f, 3.0f, 5.99f, 6.0f, 6.0f, 6.0f});
  y2->Backward(go);
  test::ExpectTensorFloatEqual(
      x2->grad(), {0.0f, 0.0f, 3.5f, 4.5f, 5.5f, 0.0f, 0.0f, 0.0f});
}

TEST_P(AutogradVisionOpsTest, ReLUAndReLU6ReducedPrecision) {
  const std::vector<int64_t> dims{1, 2, 4, 4};
  std::vector<float> x_vals(32);
  for (int i = 0; i < 32; ++i) {
    x_vals[i] = static_cast<float>(i - 10) * 0.5f;
  }
  auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), dims,
                                         DataType::kFLOAT32, GetDevice());

  for (const DataType dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto go = std::make_shared<Tensor>(dims, dtype, GetDevice());
    go->Fill(1.0f);

    // ReLU reduced precision.
    auto x_relu = std::make_shared<Tensor>(x_fp32->To(dtype));
    x_relu->RequiresGrad();
    auto y_relu = nn::function::ReLU(x_relu);
    EXPECT_EQ(y_relu->Dtype(), dtype);
    y_relu->Backward(go);
    ASSERT_NE(x_relu->grad(), nullptr);
    EXPECT_EQ(x_relu->grad()->Dtype(), dtype);
    auto g_relu_fp32 =
        std::make_shared<Tensor>(x_relu->grad()->To(DataType::kFLOAT32));
    std::vector<float> expected_relu_grad(32, 0.0f);
    for (int i = 0; i < 32; ++i) {
      if (x_vals[i] > 0.0f) {
        expected_relu_grad[i] = 1.0f;
      }
    }
    test::ExpectTensorNear(g_relu_fp32, expected_relu_grad, 1e-2f);

    // ReLU6 reduced precision.
    auto x_relu6 = std::make_shared<Tensor>(x_fp32->To(dtype));
    x_relu6->RequiresGrad();
    auto y_relu6 = nn::function::ReLU6(x_relu6);
    EXPECT_EQ(y_relu6->Dtype(), dtype);
    y_relu6->Backward(go);
    ASSERT_NE(x_relu6->grad(), nullptr);
    EXPECT_EQ(x_relu6->grad()->Dtype(), dtype);
    auto g_relu6_fp32 =
        std::make_shared<Tensor>(x_relu6->grad()->To(DataType::kFLOAT32));
    std::vector<float> expected_relu6_grad(32, 0.0f);
    for (int i = 0; i < 32; ++i) {
      if (x_vals[i] > 0.0f && x_vals[i] < 6.0f) {
        expected_relu6_grad[i] = 1.0f;
      }
    }
    test::ExpectTensorNear(g_relu6_fp32, expected_relu6_grad, 1e-2f);
  }
}

TEST_P(AutogradVisionOpsTest, ReLUAndReLU6OddNumelAndNaNPropagation) {
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  // Sizes 13 (vectorized main + tail loop) and 3 (scalar fallback < kVecSize).
  for (const int64_t len : {int64_t{13}, int64_t{3}}) {
    const std::vector<int64_t> dims{len};
    std::vector<float> x_vals(static_cast<size_t>(len));
    std::vector<float> go_vals(static_cast<size_t>(len));
    for (int64_t i = 0; i < len; ++i) {
      x_vals[static_cast<size_t>(i)] = static_cast<float>(i - 1) * 1.5f - 1.0f;
      go_vals[static_cast<size_t>(i)] = static_cast<float>(i + 1) * 0.5f;
    }
    // Place NaN at the last element so both scalar and vectorized tail paths
    // exercise NaN handling.
    x_vals.back() = nan_v;

    auto go = std::make_shared<Tensor>(go_vals.data(), dims, DataType::kFLOAT32,
                                       GetDevice());

    // ReLU: NaN propagates in forward and passes upstream grad in backward.
    auto x1 = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                       GetDevice());
    x1->RequiresGrad();
    auto y1 = nn::function::ReLU(x1);
    y1->Backward(go);
    auto y1_host = ToFloatVector(y1);
    auto g1_host = ToFloatVector(x1->grad());
    for (int64_t i = 0; i < len - 1; ++i) {
      const size_t idx = static_cast<size_t>(i);
      EXPECT_FLOAT_EQ(y1_host[idx], x_vals[idx] > 0.0f ? x_vals[idx] : 0.0f);
      EXPECT_FLOAT_EQ(g1_host[idx], x_vals[idx] > 0.0f ? go_vals[idx] : 0.0f);
    }
    EXPECT_TRUE(std::isnan(y1_host.back()));
    EXPECT_FLOAT_EQ(g1_host.back(), go_vals.back());

    // ReLU6: NaN propagates in forward and passes upstream grad in backward.
    auto x2 = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                       GetDevice());
    x2->RequiresGrad();
    auto y2 = nn::function::ReLU6(x2);
    y2->Backward(go);
    auto y2_host = ToFloatVector(y2);
    auto g2_host = ToFloatVector(x2->grad());
    for (int64_t i = 0; i < len - 1; ++i) {
      const size_t idx = static_cast<size_t>(i);
      const float expected_y = x_vals[idx] <= 0.0f
                                   ? 0.0f
                                   : (x_vals[idx] >= 6.0f ? 6.0f : x_vals[idx]);
      const float expected_g =
          (x_vals[idx] > 0.0f && x_vals[idx] < 6.0f) ? go_vals[idx] : 0.0f;
      EXPECT_FLOAT_EQ(y2_host[idx], expected_y);
      EXPECT_FLOAT_EQ(g2_host[idx], expected_g);
    }
    EXPECT_TRUE(std::isnan(y2_host.back()));
    EXPECT_FLOAT_EQ(g2_host.back(), go_vals.back());
  }
}

TEST_P(AutogradVisionOpsTest, FlattenModuleForwardBackward) {
  const std::vector<int64_t> dims{2, 3, 2, 2};
  std::vector<float> x_vals(24);
  std::vector<float> go_vals(24);
  for (int i = 0; i < 24; ++i) {
    x_vals[i] = static_cast<float>(i) * 0.25f - 2.0f;
    go_vals[i] = static_cast<float>(24 - i) * 0.1f;
  }

  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  x->RequiresGrad();
  nn::Flatten flatten;
  auto y = flatten({x})[0];
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{2, 12}));
  test::ExpectTensorFloatEqual(y, x_vals);

  auto go =
      std::make_shared<Tensor>(go_vals.data(), std::vector<int64_t>{2, 12},
                               DataType::kFLOAT32, GetDevice());
  y->Backward(go);
  EXPECT_EQ(x->grad()->Dims(), dims);
  test::ExpectTensorFloatEqual(x->grad(), go_vals);

  // Custom start_dim/end_dim.
  nn::Flatten partial_flatten(2, 3);
  auto y2 = partial_flatten({x})[0];
  EXPECT_EQ(y2->Dims(), (std::vector<int64_t>{2, 3, 4}));
}

TEST_P(AutogradVisionOpsTest, MaxPool2dOverlappingTieBreakingAndNegatives) {
  // Overlapping k=3, s=2, p=1 on 1x1x4x4 with all-negative values (checks -inf
  // padding) and deliberate ties (checks smallest-index tie breaking).
  const std::vector<int64_t> dims{1, 1, 4, 4};
  std::vector<float> x_vals{
      -5.0f, -2.0f, -2.0f, -9.0f,  // row 0: tie at (0,1) and (0,2)
      -4.0f, -1.0f, -8.0f, -3.0f,  // row 1: (1,1)=-1.0 is max for multiple wins
      -6.0f, -1.0f, -7.0f, -3.0f,  // row 2: tie (1,1) vs (2,1), (1,3) vs (2,3)
      -9.0f, -8.0f, -4.0f, -4.0f,  // row 3
  };
  // Output shape: H_out = (4 + 2 - 3)/2 + 1 = 2, W_out = 2.
  // oh=0,ow=0: window [0..1, 0..1] -> max=-1.0 at (1,1)=idx 5
  // oh=0,ow=1: window [0..1, 1..3] -> max=-1.0 at (1,1)=idx 5
  // oh=1,ow=0: window [1..3, 0..1] -> tie -1.0 at (1,1)=5 and (2,1)=9 -> idx 5
  // oh=1,ow=1: window [1..3, 1..3] -> tie -1.0 at (1,1)=5 and (2,1)=9 -> idx 5
  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  x->RequiresGrad();
  auto fn = std::make_shared<autograd::MaxPool2d>(std::array<int64_t, 2>{3, 3},
                                                  std::array<int64_t, 2>{2, 2},
                                                  std::array<int64_t, 2>{1, 1});
  auto outputs = fn->Apply({x});
  ASSERT_EQ(outputs.size(), 2u);
  const auto &y = outputs[0];
  const auto &indices = outputs[1];
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  EXPECT_EQ(indices->Dtype(), DataType::kINT32);
  EXPECT_FALSE(indices->requires_grad());
  EXPECT_EQ(indices->grad_fn(), nullptr);

  test::ExpectTensorFloatEqual(y, {-1.0f, -1.0f, -1.0f, -1.0f});
  EXPECT_EQ(ToIndexVector(indices), (std::vector<int64_t>{5, 5, 5, 5}));

  std::vector<float> go_vals{1.25f, -0.5f, 2.0f, 3.75f};
  auto go =
      std::make_shared<Tensor>(go_vals.data(), std::vector<int64_t>{1, 1, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  y->Backward(go);
  std::vector<float> expected_grad(16, 0.0f);
  expected_grad[5] = 1.25f - 0.5f + 2.0f + 3.75f;
  test::ExpectTensorFloatEqual(x->grad(), expected_grad);

  // Direct MaxPool2dBackward also accepts kINT64 indices for large spatial
  // planes, and MaxPool2dForward enforces pad <= kernel / 2 at kernel boundary.
  auto indices_i64 = std::make_shared<Tensor>(indices->To(DataType::kINT64));
  auto gi_i64 = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {GetDevice().type(), "MaxPool2dBackward"}, go, indices_i64, dims,
      int64_t{3}, int64_t{3}, int64_t{2}, int64_t{2}, int64_t{1}, int64_t{1});
  test::ExpectTensorFloatEqual(gi_i64, expected_grad);
  if (!IsAccelerator()) {
    EXPECT_DEATH(
        (Dispatcher::Instance()
             .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                 {GetDevice().type(), "MaxPool2dForward"}, x, int64_t{2},
                 int64_t{2}, int64_t{1}, int64_t{1}, int64_t{2}, int64_t{0})),
        "p_h <= k_h / 2");
  }

  // NaN propagation: NaN wins over finite values, and first NaN wins ties.
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> nan_x{1.0f, nan_v, 5.0f, nan_v};
  auto xn =
      std::make_shared<Tensor>(nan_x.data(), std::vector<int64_t>{1, 1, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  auto nan_fn = std::make_shared<autograd::MaxPool2d>(
      std::array<int64_t, 2>{2, 2}, std::array<int64_t, 2>{2, 2},
      std::array<int64_t, 2>{0, 0});
  auto nan_out = nan_fn->Apply({xn});
  EXPECT_TRUE(std::isnan(ToFloatVector(nan_out[0])[0]));
  EXPECT_EQ(ToIndexVector(nan_out[1])[0], 1);
}

TEST_P(AutogradVisionOpsTest, MaxPool2dNumericalGradientAndDeterminism) {
  const std::vector<int64_t> dims{2, 3, 5, 6};
  const size_t numel = 2 * 3 * 5 * 6;
  std::vector<float> x_vals(numel);
  // Distinct values per window so finite-difference perturbation does not flip
  // argmax.
  for (size_t i = 0; i < numel; ++i) {
    x_vals[i] = std::sin(static_cast<float>(i) * 1.37f) +
                0.05f * static_cast<float>(i % 17);
  }
  nn::MaxPool2d pool(std::array<int64_t, 2>{3, 3}, std::array<int64_t, 2>{2, 2},
                     std::array<int64_t, 2>{1, 1});
  const std::vector<int64_t> out_dims{2, 3, 3, 3};
  std::vector<float> go_vals(2 * 3 * 3 * 3);
  for (size_t i = 0; i < go_vals.size(); ++i) {
    go_vals[i] = std::cos(static_cast<float>(i) * 0.73f);
  }

  auto run_once = [&]() {
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = pool({x})[0];
    EXPECT_EQ(y->Dims(), out_dims);
    auto go = std::make_shared<Tensor>(go_vals.data(), out_dims,
                                       DataType::kFLOAT32, GetDevice());
    y->Backward(go);
    return ToFloatVector(x->grad());
  };

  auto g1 = run_once();
  auto g2 = run_once();
  // Gather-style backward must be bitwise deterministic.
  EXPECT_EQ(g1, g2);

  auto num_grad = NumericalGrad(
      x_vals, dims, go_vals, GetDevice(),
      [&](const std::shared_ptr<Tensor> &in) { return pool({in})[0]; }, 1e-3f);
  ASSERT_EQ(g1.size(), num_grad.size());
  for (size_t i = 0; i < g1.size(); ++i) {
    EXPECT_NEAR(g1[i], num_grad[i], 5e-3f) << "Mismatch at index " << i;
  }
}

TEST_P(AutogradVisionOpsTest, AdaptiveAvgPool2dGAPAndGeneral) {
  const std::vector<int64_t> dims{2, 3, 5, 7};
  const size_t numel = 2 * 3 * 5 * 7;
  std::vector<float> x_vals(numel);
  for (size_t i = 0; i < numel; ++i) {
    x_vals[i] = std::sin(static_cast<float>(i) * 0.41f) * 2.0f;
  }

  // Case 1: 1x1 Global Average Pooling fast path.
  {
    nn::AdaptiveAvgPool2d gap(1);
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = gap({x})[0];
    EXPECT_EQ(y->Dims(), (std::vector<int64_t>{2, 3, 1, 1}));

    std::vector<float> expected_y(6, 0.0f);
    for (int nc = 0; nc < 6; ++nc) {
      double s = 0.0;
      for (int p = 0; p < 35; ++p) {
        s += x_vals[nc * 35 + p];
      }
      expected_y[nc] = static_cast<float>(s / 35.0);
    }
    test::ExpectTensorNear(y, expected_y, 1e-5f);

    std::vector<float> go_vals{0.5f, -1.0f, 2.0f, 1.5f, -0.75f, 3.0f};
    auto go = std::make_shared<Tensor>(go_vals.data(),
                                       std::vector<int64_t>{2, 3, 1, 1},
                                       DataType::kFLOAT32, GetDevice());
    y->Backward(go);
    std::vector<float> expected_gx(numel);
    for (int nc = 0; nc < 6; ++nc) {
      for (int p = 0; p < 35; ++p) {
        expected_gx[nc * 35 + p] = go_vals[nc] / 35.0f;
      }
    }
    test::ExpectTensorNear(x->grad(), expected_gx, 1e-6f);
  }

  // Case 2: General non-divisible (2, 3) output size + numerical grad check.
  {
    nn::AdaptiveAvgPool2d pool(std::array<int64_t, 2>{2, 3});
    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = pool({x})[0];
    const std::vector<int64_t> out_dims{2, 3, 2, 3};
    EXPECT_EQ(y->Dims(), out_dims);

    std::vector<float> go_vals(2 * 3 * 2 * 3);
    for (size_t i = 0; i < go_vals.size(); ++i) {
      go_vals[i] = std::cos(static_cast<float>(i) * 0.53f);
    }
    auto go = std::make_shared<Tensor>(go_vals.data(), out_dims,
                                       DataType::kFLOAT32, GetDevice());
    y->Backward(go);

    auto num_grad = NumericalGrad(
        x_vals, dims, go_vals, GetDevice(),
        [&](const std::shared_ptr<Tensor> &in) { return pool({in})[0]; },
        1e-3f);
    test::ExpectTensorNear(x->grad(), num_grad, 2e-3f);
  }

  // Case 3: Upsampling (2x2 -> 3x5) numerical grad check.
  {
    const std::vector<int64_t> small_dims{1, 2, 2, 2};
    std::vector<float> small_x{0.3f,  -0.7f, 1.2f,  0.5f,
                               -1.1f, 0.8f,  -0.2f, 1.5f};
    nn::AdaptiveAvgPool2d up_pool(std::array<int64_t, 2>{3, 5});
    auto x = std::make_shared<Tensor>(small_x.data(), small_dims,
                                      DataType::kFLOAT32, GetDevice());
    x->RequiresGrad();
    auto y = up_pool({x})[0];
    const std::vector<int64_t> out_dims{1, 2, 3, 5};
    EXPECT_EQ(y->Dims(), out_dims);

    std::vector<float> go_vals(30);
    for (size_t i = 0; i < go_vals.size(); ++i) {
      go_vals[i] = static_cast<float>(i + 1) * 0.1f - 1.5f;
    }
    auto go = std::make_shared<Tensor>(go_vals.data(), out_dims,
                                       DataType::kFLOAT32, GetDevice());
    y->Backward(go);

    auto num_grad = NumericalGrad(
        small_x, small_dims, go_vals, GetDevice(),
        [&](const std::shared_ptr<Tensor> &in) { return up_pool({in})[0]; },
        1e-3f);
    test::ExpectTensorNear(x->grad(), num_grad, 2e-3f);
  }
}

TEST_P(AutogradVisionOpsTest, AdaptiveAvgPool2dSubWarpAndExactBackward) {
  // Exercises sub-warp packed GAP (in_plane <= 32: 1x1, 2x2, 2x3, 3x3, 4x4,
  // 5x5, 4x8) and BlockReduce GAP (in_plane > 32: 7x7, 8x8, 19x19) across
  // non-multiple-of-CTA nc_total, verifying exact 1-ULP division on backward.
  struct GapCase {
    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;
  };
  const std::vector<GapCase> cases = {
      {2, 70, 1, 1}, {4, 33, 2, 2},  {2, 35, 2, 3}, {2, 20, 3, 3},
      {4, 35, 4, 4}, {2, 19, 5, 5},  {2, 17, 4, 8}, {2, 13, 7, 7},
      {2, 9, 8, 8},  {1, 5, 19, 19},
  };

  nn::AdaptiveAvgPool2d gap(1);
  for (const auto &cfg : cases) {
    const int64_t nc_total = cfg.n * cfg.c;
    const int64_t in_plane = cfg.h * cfg.w;
    const std::vector<int64_t> dims{cfg.n, cfg.c, cfg.h, cfg.w};
    const std::vector<int64_t> out_dims{cfg.n, cfg.c, 1, 1};

    std::vector<float> x_vals(static_cast<size_t>(nc_total * in_plane));
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] = std::sin(static_cast<float>(i % 997) * 0.37f) * 2.0f;
    }
    std::vector<float> go_vals(static_cast<size_t>(nc_total));
    for (int64_t nc = 0; nc < nc_total; ++nc) {
      go_vals[nc] = std::cos(static_cast<float>(nc) * 0.51f) * 1.7f + 0.13f;
    }

    auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    x->RequiresGrad();
    auto y = gap({x})[0];
    EXPECT_EQ(y->Dims(), out_dims);

    std::vector<float> exp_y(static_cast<size_t>(nc_total));
    for (int64_t nc = 0; nc < nc_total; ++nc) {
      double s = 0.0;
      for (int64_t p = 0; p < in_plane; ++p) {
        s += x_vals[nc * in_plane + p];
      }
      exp_y[nc] = static_cast<float>(s / static_cast<double>(in_plane));
    }
    test::ExpectTensorNear(y, exp_y, 1e-5f);

    auto go = std::make_shared<Tensor>(go_vals.data(), out_dims,
                                       DataType::kFLOAT32, GetDevice());
    y->Backward(go);
    auto gx_host = ToFloatVector(x->grad());
    ASSERT_EQ(gx_host.size(), x_vals.size());
    for (int64_t nc = 0; nc < nc_total; ++nc) {
      // Exact division go / static_cast<float>(in_plane) (e.g. 5x5=25, 7x7=49).
      const float expected = go_vals[nc] / static_cast<float>(in_plane);
      for (int64_t p = 0; p < in_plane; ++p) {
        EXPECT_FLOAT_EQ(gx_host[nc * in_plane + p], expected);
      }
    }
  }

  // Verify FP64 & BF16/FP16 on scalar (5x5, 7x7) and vectorized (8x8) GAP.
  for (const int64_t side : {int64_t{5}, int64_t{7}, int64_t{8}}) {
    const std::vector<int64_t> dims{2, 10, side, side};
    const std::vector<int64_t> out_dims{2, 10, 1, 1};
    const int64_t in_plane = side * side;
    std::vector<float> x_vals(static_cast<size_t>(20 * in_plane));
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] = std::sin(static_cast<float>(i) * 0.29f);
    }
    auto x_fp32 = std::make_shared<Tensor>(x_vals.data(), dims,
                                           DataType::kFLOAT32, GetDevice());
    auto y_ref = gap({x_fp32})[0];
    auto y_ref_vals = ToFloatVector(y_ref);

    for (const DataType dt :
         {DataType::kFLOAT64, DataType::kBFLOAT16, DataType::kFLOAT16}) {
      auto x_dt = std::make_shared<Tensor>(x_fp32->To(dt));
      x_dt->RequiresGrad();
      auto y_dt = gap({x_dt})[0];
      EXPECT_EQ(y_dt->Dtype(), dt);
      const float tol = (dt == DataType::kFLOAT64) ? 1e-5f : 2e-2f;
      test::ExpectTensorNear(
          std::make_shared<Tensor>(y_dt->To(DataType::kFLOAT32)), y_ref_vals,
          tol);
      auto go_dt = std::make_shared<Tensor>(out_dims, dt, GetDevice());
      go_dt->Fill(1.0f);
      y_dt->Backward(go_dt);
      ASSERT_NE(x_dt->grad(), nullptr);
      EXPECT_EQ(x_dt->grad()->Dtype(), dt);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(x_dt->grad()->To(DataType::kFLOAT32)),
          1.0f / static_cast<float>(in_plane), tol);
    }
  }
}

TEST_P(AutogradVisionOpsTest, Residual4DAddForwardBackward) {
  const std::vector<int64_t> dims{2, 4, 4, 4};
  const size_t numel = 2 * 4 * 4 * 4;
  std::vector<float> x_vals(numel);
  std::vector<float> go_vals(numel);
  for (size_t i = 0; i < numel; ++i) {
    x_vals[i] = std::sin(static_cast<float>(i) * 0.31f);
    go_vals[i] = std::cos(static_cast<float>(i) * 0.19f);
  }

  auto x = std::make_shared<Tensor>(x_vals.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  x->RequiresGrad();
  // Simulates a ResNet skip connection: out = ReLU(x) + x.
  auto y = nn::function::ReLU(x) + x;
  EXPECT_EQ(y->Dims(), dims);

  std::vector<float> expected_y(numel);
  std::vector<float> expected_gx(numel);
  for (size_t i = 0; i < numel; ++i) {
    expected_y[i] = (x_vals[i] > 0.0f ? x_vals[i] : 0.0f) + x_vals[i];
    expected_gx[i] = (x_vals[i] > 0.0f ? 2.0f : 1.0f) * go_vals[i];
  }
  test::ExpectTensorNear(y, expected_y, 1e-6f);

  auto go = std::make_shared<Tensor>(go_vals.data(), dims, DataType::kFLOAT32,
                                     GetDevice());
  y->Backward(go);
  test::ExpectTensorNear(x->grad(), expected_gx, 1e-6f);
}

TEST_P(AutogradVisionOpsTest, VectorizedBinaryForwardAlignedAndTailDtypes) {
  // Exercises BinaryForwardKernelNoBroadcastVectorized on aligned exact
  // multiples (1024), aligned non-multiples with scalar tail (1031), and
  // small tensors below kVecSize (3) across FP32, BF16, and FP16.
  for (const int64_t numel : {int64_t{3}, int64_t{1024}, int64_t{1031}}) {
    const std::vector<int64_t> dims{numel};
    std::vector<float> a_vals(static_cast<size_t>(numel));
    std::vector<float> b_vals(static_cast<size_t>(numel));
    std::vector<float> exp_add(static_cast<size_t>(numel));
    std::vector<float> exp_mul(static_cast<size_t>(numel));
    for (int64_t i = 0; i < numel; ++i) {
      a_vals[i] = std::sin(static_cast<float>(i) * 0.21f) * 1.5f;
      b_vals[i] = std::cos(static_cast<float>(i) * 0.37f) * 1.25f;
      exp_add[i] = a_vals[i] + b_vals[i];
      exp_mul[i] = a_vals[i] * b_vals[i];
    }

    auto a_fp32 = std::make_shared<Tensor>(a_vals.data(), dims,
                                           DataType::kFLOAT32, GetDevice());
    auto b_fp32 = std::make_shared<Tensor>(b_vals.data(), dims,
                                           DataType::kFLOAT32, GetDevice());

    for (const DataType dt :
         {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
      auto a = std::make_shared<Tensor>(a_fp32->To(dt));
      auto b = std::make_shared<Tensor>(b_fp32->To(dt));
      auto out_add = a + b;
      auto out_mul = a * b;
      EXPECT_EQ(out_add->Dtype(), dt);
      EXPECT_EQ(out_mul->Dtype(), dt);
      const float tol = (dt == DataType::kFLOAT32)
                            ? 1e-6f
                            : (dt == DataType::kFLOAT16 ? 5e-3f : 3e-2f);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(out_add->To(DataType::kFLOAT32)), exp_add,
          tol);
      test::ExpectTensorNear(
          std::make_shared<Tensor>(out_mul->To(DataType::kFLOAT32)), exp_mul,
          tol);
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradVisionOpsTest);
