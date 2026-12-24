#include <stdint.h>

#include <cmath>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradNormalizationBackwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradNormalizationBackwardTest, LayerNormBackward) {
  const std::vector<int64_t> input_dims{1, 2, 4};
  std::vector<float> input_values{-1.5f, -0.5f, 0.5f, 1.5f,
                                  -3.0f, -1.0f, 1.0f, 3.0f};
  std::vector<float> weight_values{1.0f, 0.5f, -1.0f, 2.0f};
  std::vector<float> bias_values{0.5f, -0.5f, 1.0f, -1.0f};
  auto input = std::make_shared<Tensor>(input_values.data(), input_dims,
                                        DataType::kFLOAT32, GetDevice());
  auto weight =
      std::make_shared<Tensor>(weight_values.data(), std::vector<int64_t>{4},
                               DataType::kFLOAT32, GetDevice());
  auto bias =
      std::make_shared<Tensor>(bias_values.data(), std::vector<int64_t>{4},
                               DataType::kFLOAT32, GetDevice());

  auto layernorm_fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto result = layernorm_fn->Apply({input, weight, bias});
  ASSERT_EQ(result.size(), 3);
  test::ExpectTensorNear(result[1], {0.0f, 0.0f}, 1e-5f);
  test::ExpectTensorNear(result[2], {0.89442366f, 0.44721317f}, 1e-5f);

  std::vector<float> grad_values{1.0f, 2.0f,  3.0f, 4.0f,
                                 0.5f, -1.0f, 2.0f, -0.5f};
  auto grad = std::make_shared<Tensor>(grad_values.data(), input_dims,
                                       DataType::kFLOAT32, GetDevice());
  auto grad_inputs = layernorm_fn->Backward({grad});
  ASSERT_EQ(grad_inputs.size(), 3);
  test::ExpectTensorNear(grad_inputs[0],
                         {1.60994446f, 0.08943637f, -5.00876665f, 3.30938578f,
                          0.15652537f, -0.02236041f, -0.42485276f, 0.29068780f},
                         1e-5f);
  test::ExpectTensorNear(grad_inputs[1],
                         {-2.01245522f, -0.44721049f, 2.23606181f, 4.69572210f},
                         1e-5f);
  test::ExpectTensorNear(grad_inputs[2], {1.5f, 1.0f, 5.0f, 3.5f}, 1e-5f);
}

TEST_P(AutogradNormalizationBackwardTest, LayerNormBackwardZeroBias) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto layernorm_fn = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto result = layernorm_fn->Apply({a, weight, bias});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = layernorm_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 3);
}

TEST_P(AutogradNormalizationBackwardTest, RMSNormAutocastTailAndFrozenInputs) {
  // A partial 64-row tile and a partial 32-column warp.
  constexpr int rows = 67, width = 35;
  constexpr float eps = 1e-5f;
  const std::vector<int64_t> shape{rows, width};
  std::vector<float> x(rows * width), w(width), dy(x.size()), y(x.size()),
      dx(x.size()), dw(width), padded(2 * x.size(), 100.f);
  for (int col = 0; col < width; ++col) w[col] = (col % 9 - 4) * 0.25f;
  for (int row = 0; row < rows; ++row) {
    double square = 0, dot = 0;
    for (int col = 0; col < width; ++col) {
      const int i = row * width + col;
      x[i] = padded[2 * i + 1] = (i % 19 - 9) * 0.125f;
      dy[i] = (i % 13 - 6) * 0.125f;
      square += x[i] * x[i];
      dot += x[i] * dy[i] * w[col];
    }
    const double inv = 1.0 / std::sqrt(square / width + eps);
    for (int col = 0; col < width; ++col) {
      const int i = row * width + col;
      y[i] = x[i] * inv * w[col];
      dx[i] = inv * (dy[i] * w[col] - x[i] * inv * inv * dot / width);
      dw[col] += dy[i] * x[i] * inv;
    }
  }
  auto check = [&](bool train_x, bool train_w, bool strided) {
    nn::RMSNorm norm(width, eps, GetDevice());
    auto weight = norm.parameter(nn::RMSNorm::kParamWeightName);
    weight->CopyFrom(
        Tensor(w.data(), weight->Dims(), DataType::kFLOAT32, GetDevice()));
    weight->set_requires_grad(train_w);
    auto input = std::make_shared<Tensor>(x.data(), shape, DataType::kFLOAT32,
                                          GetDevice());
    if (strided) {
      auto base = std::make_shared<Tensor>(
          padded.data(), std::vector<int64_t>{rows, 2 * width},
          DataType::kFLOAT32, GetDevice());
      input = base->Slice(1, 1, 2 * width, 2)->Detach();
      ASSERT_FALSE(input->IsContiguous());
    }
    input->set_requires_grad(train_x);
    AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
    auto result = norm.Forward({input})[0];
    guard.Disable();
    ASSERT_EQ(result->Dims(), shape);
    test::ExpectTensorNear(result, y, 2e-6f);
    result->Backward(std::make_shared<Tensor>(dy.data(), shape,
                                              DataType::kFLOAT32, GetDevice()));
    EXPECT_EQ(input->grad() != nullptr, train_x);
    EXPECT_EQ(weight->grad() != nullptr, train_w);
    if (train_x) test::ExpectTensorNear(input->grad(), dx, 3e-6f);
    if (train_w) test::ExpectTensorNear(weight->grad(), dw, 2e-5f);
  };
  check(true, true, false);
  check(false, true, false);
  check(true, false, false);
  check(true, true, true);
}

INFINI_TRAIN_REGISTER_TEST(AutogradNormalizationBackwardTest);
