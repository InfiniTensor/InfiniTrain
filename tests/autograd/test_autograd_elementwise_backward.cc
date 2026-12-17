#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {

void ExpectExpGradient(const std::shared_ptr<Tensor> &actual,
                       const std::vector<float> &input_values,
                       const std::vector<float> &grad_values,
                       Device expected_device) {
  ASSERT_NE(actual, nullptr);
  ASSERT_EQ(input_values.size(), grad_values.size());
  ASSERT_EQ(actual->NumElements(), input_values.size());
  EXPECT_EQ(actual->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(actual->GetDevice(), expected_device);

  auto actual_cpu = actual->To(Device());
  core::GetDeviceGuardImpl(actual->GetDevice().type())
      ->SynchronizeDevice(actual->GetDevice());
  const auto *actual_data = static_cast<const float *>(actual_cpu.DataPtr());
  for (size_t idx = 0; idx < input_values.size(); ++idx) {
    const float expected = grad_values[idx] * std::exp(input_values[idx]);
    EXPECT_NEAR(actual_data[idx], expected, 1e-5f)
        << "Mismatch at index " << idx;
  }
}

void ReferenceSwiGLU(const std::vector<float> &input_values,
                     const std::vector<float> &grad_values, int64_t hidden,
                     std::vector<float> *expected_output,
                     std::vector<float> *expected_grad) {
  const int64_t total = static_cast<int64_t>(input_values.size());
  const int64_t rows = total / (2 * hidden);
  expected_output->assign(rows * hidden, 0.0f);
  expected_grad->assign(total, 0.0f);
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t col = 0; col < hidden; ++col) {
      const int64_t base = row * 2 * hidden;
      const float gate = input_values[base + col];
      const float up = input_values[base + hidden + col];
      const float grad = grad_values[row * hidden + col];
      const float sigmoid = 1.0f / (1.0f + std::exp(-gate));
      (*expected_output)[row * hidden + col] = up * gate * sigmoid;
      (*expected_grad)[base + col] =
          grad * up * sigmoid * (1.0f + gate * (1.0f - sigmoid));
      (*expected_grad)[base + hidden + col] = grad * gate * sigmoid;
    }
  }
}

// Deterministic values in [-2, 2] with a 0.25 step (exact in FP16/BF16).
inline float SwiGLUValue(size_t i) {
  return 0.25f * static_cast<float>(static_cast<int>(i % 17) - 8);
}

constexpr float kBf16FwdTol = 2e-2f;
constexpr float kBf16GradTol = 3e-2f;

}  // namespace

class AutogradElementwiseBackwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradElementwiseBackwardTest, SwiGLUForwardBackward) {
  const std::vector<int64_t> input_dims{2, 6};
  const std::vector<float> input_values{-1.0f, 0.5f,  2.0f, -2.0f, 0.0f,  1.5f,
                                        0.25f, -3.0f, 1.0f, 0.5f,  -1.0f, 2.0f};
  const std::vector<float> grad_values{1.0f, -0.5f, 2.0f, -1.5f, 0.25f, 0.75f};
  auto input = std::make_shared<Tensor>(input_values.data(), input_dims,
                                        DataType::kFLOAT32, GetDevice());
  auto grad_output =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());

  std::vector<float> expected_output(6);
  std::vector<float> expected_grad(12);
  for (int64_t row = 0; row < 2; ++row) {
    for (int64_t col = 0; col < 3; ++col) {
      const int64_t packed_base = row * 6;
      const int64_t output_idx = row * 3 + col;
      const float gate = input_values[packed_base + col];
      const float up = input_values[packed_base + 3 + col];
      const float grad = grad_values[output_idx];
      const float sigmoid = 1.0f / (1.0f + std::exp(-gate));
      expected_output[output_idx] = up * gate * sigmoid;
      expected_grad[packed_base + col] =
          grad * up * sigmoid * (1.0f + gate * (1.0f - sigmoid));
      expected_grad[packed_base + 3 + col] = grad * gate * sigmoid;
    }
  }

  auto swiglu_fn = std::make_shared<autograd::SwiGLU>();
  auto result = swiglu_fn->Apply({input});
  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 3}));
  test::ExpectTensorNear(result[0], expected_output, 1e-5f);

  auto grad_inputs = swiglu_fn->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 1);
  EXPECT_EQ(grad_inputs[0]->Dims(), input_dims);
  test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-5f);
}

TEST_P(AutogradElementwiseBackwardTest, SwiGLUAutocastBackward) {
  SKIP_CPU();
  const std::vector<int64_t> input_dims{1, 4};
  const std::vector<float> input_values{0.5f, -1.0f, 1.0f, -0.5f};
  const std::vector<float> grad_values{2.0f, -0.25f};
  auto input_fp32 = std::make_shared<Tensor>(input_values.data(), input_dims,
                                             DataType::kFLOAT32, GetDevice());
  auto input = std::make_shared<Tensor>(input_fp32->To(DataType::kBFLOAT16));
  auto grad_output =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{1, 2},
                               DataType::kFLOAT32, GetDevice());

  auto swiglu_fn = std::make_shared<autograd::SwiGLU>();
  swiglu_fn->Apply({input});
  auto grad_inputs = swiglu_fn->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 1);
  EXPECT_EQ(grad_inputs[0]->Dtype(), DataType::kFLOAT32);

  std::vector<float> expected_grad(4);
  for (int64_t col = 0; col < 2; ++col) {
    const float gate = input_values[col];
    const float up = input_values[2 + col];
    const float grad = grad_values[col];
    const float sigmoid = 1.0f / (1.0f + std::exp(-gate));
    expected_grad[col] = grad * up * sigmoid * (1.0f + gate * (1.0f - sigmoid));
    expected_grad[2 + col] = grad * gate * sigmoid;
  }
  test::ExpectTensorNear(grad_inputs[0], expected_grad, 2e-3f);
}

TEST_P(AutogradElementwiseBackwardTest, AddBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto add_fn = std::make_shared<autograd::Add>();
  auto result = add_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = add_fn->Backward({grad});
  ASSERT_EQ(grad_inputs.size(), 2);
  EXPECT_NE(grad_inputs[0].get(), grad_inputs[1].get());
  EXPECT_NE(grad_inputs[0]->DataPtr(), grad_inputs[1]->DataPtr());
}

TEST_P(AutogradElementwiseBackwardTest, SubBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto sub_fn = std::make_shared<autograd::Sub>();
  auto result = sub_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = sub_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradElementwiseBackwardTest, MulBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto mul_fn = std::make_shared<autograd::Mul>();
  auto result = mul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = mul_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradElementwiseBackwardTest,
       Float32MulBroadcastBackwardAcrossLogicalWarps) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 64},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 1},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto mul_fn = std::make_shared<autograd::Mul>();
  auto result = mul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 64},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);

  auto grad_inputs = mul_fn->Backward({grad});
  ASSERT_EQ(grad_inputs.size(), 2);

  test::ExpectTensorFloatEqual(grad_inputs[0], 2.0f);
  test::ExpectTensorFloatEqual(grad_inputs[1],
                               std::vector<float>{64.0f, 64.0f});
}

TEST_P(AutogradElementwiseBackwardTest,
       Float32MulBroadcastBackwardPartialLogicalWarps) {
  // A single row covers 31/33-element tails; multiple rows also exercise
  // nonzero B offsets and logical warps that straddle rows with different B
  // offsets.
  for (int64_t rows : {1, 3}) {
    for (int64_t cols : {31, 33}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << ", cols=" << cols);
      const std::vector<int64_t> a_dims{rows, cols};
      const std::vector<int64_t> b_dims{rows, 1};
      std::vector<float> a_values(rows * cols), b_values(rows),
          grad_values(rows * cols);
      std::vector<float> expected_grad_a(rows * cols),
          expected_grad_b(rows, 0.0f);
      for (int64_t row = 0; row < rows; ++row) {
        b_values[row] = static_cast<float>(row + 2);
        for (int64_t col = 0; col < cols; ++col) {
          const int64_t idx = row * cols + col;
          a_values[idx] = static_cast<float>(idx + 1);
          grad_values[idx] = static_cast<float>(col % 3 + 1);
          expected_grad_a[idx] = grad_values[idx] * b_values[row];
          expected_grad_b[row] += grad_values[idx] * a_values[idx];
        }
      }

      auto a = std::make_shared<Tensor>(a_values.data(), a_dims,
                                        DataType::kFLOAT32, GetDevice());
      auto b = std::make_shared<Tensor>(b_values.data(), b_dims,
                                        DataType::kFLOAT32, GetDevice());
      auto mul_fn = std::make_shared<autograd::Mul>();
      auto result = mul_fn->Apply({a, b});
      auto grad = std::make_shared<Tensor>(grad_values.data(), a_dims,
                                           DataType::kFLOAT32, GetDevice());
      auto grad_inputs = mul_fn->Backward({grad});
      ASSERT_EQ(grad_inputs.size(), 2);
      EXPECT_EQ(grad_inputs[0]->Dims(), a_dims);
      EXPECT_EQ(grad_inputs[1]->Dims(), b_dims);
      test::ExpectTensorFloatEqual(grad_inputs[0], expected_grad_a);
      test::ExpectTensorFloatEqual(grad_inputs[1], expected_grad_b);
    }
  }
}

TEST_P(AutogradElementwiseBackwardTest,
       BFloat16MulBroadcastBackwardLargeBlock) {
  SKIP_CPU();
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{512, 8192},
                                    DataType::kBFLOAT16, GetDevice(), true);
  a->Fill(2.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{8192},
                                    DataType::kBFLOAT16, GetDevice(), true);
  b->Fill(3.0f);
  auto mul_fn = std::make_shared<autograd::Mul>();
  auto result = mul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{512, 8192},
                                       DataType::kBFLOAT16, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = mul_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
  EXPECT_EQ(grad_inputs[0]->Dims(), (std::vector<int64_t>{512, 8192}));
  EXPECT_EQ(grad_inputs[1]->Dims(), (std::vector<int64_t>{8192}));
}

TEST_P(AutogradElementwiseBackwardTest, DivBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(6.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto div_fn = std::make_shared<autograd::Div>();
  auto result = div_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = div_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradElementwiseBackwardTest, NegBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto neg_fn = std::make_shared<autograd::Neg>();
  auto result = neg_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = neg_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradElementwiseBackwardTest, SinBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto sin_fn = std::make_shared<autograd::Sin>();
  auto result = sin_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = sin_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradElementwiseBackwardTest, CosBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto cos_fn = std::make_shared<autograd::Cos>();
  auto result = cos_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = cos_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradElementwiseBackwardTest, TanhBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto tanh_fn = std::make_shared<autograd::Tanh>();
  auto result = tanh_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = tanh_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradElementwiseBackwardTest, ExpBackward) {
  const std::vector<float> input_values = {-1.0f, -0.5f, 0.0f,
                                           0.5f,  1.0f,  2.0f};
  const std::vector<float> grad_values = {0.25f, -0.5f, 1.0f,
                                          1.5f,  -2.0f, 0.125f};
  auto a =
      std::make_shared<Tensor>(input_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  a->RequiresGrad();
  auto exp_fn = std::make_shared<autograd::Exp>();
  auto result = exp_fn->Apply({a});
  ASSERT_EQ(result.size(), 1);
  auto grad =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto grad_inputs = exp_fn->Backward({grad});
  ASSERT_EQ(grad_inputs.size(), 1);
  ExpectExpGradient(grad_inputs[0], input_values, grad_values, GetDevice());
}

TEST_P(AutogradElementwiseBackwardTest, ExpBackwardAccumulatesIntoLeaf) {
  const std::vector<float> input_values = {-1.0f, -0.5f, 0.0f,
                                           0.5f,  1.0f,  2.0f};
  const std::vector<float> grad_values = {0.25f, -0.5f, 1.0f,
                                          1.5f,  -2.0f, 0.125f};
  auto input =
      std::make_shared<Tensor>(input_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  input->RequiresGrad();
  auto output = input->Exp();
  auto grad =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());

  output->Backward(grad);

  ExpectExpGradient(input->grad(), input_values, grad_values, GetDevice());
}

TEST_P(AutogradElementwiseBackwardTest, LogBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto log_fn = std::make_shared<autograd::Log>();
  auto result = log_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = log_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradElementwiseBackwardTest, ReciprocalBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto reciprocal_fn = std::make_shared<autograd::Reciprocal>();
  auto result = reciprocal_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = reciprocal_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradElementwiseBackwardTest, PowBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto pow_fn = std::make_shared<autograd::Pow>(2.0f);
  auto result = pow_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = pow_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradElementwiseBackwardTest, RsqrtBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(4.0f);
  auto rsqrt_fn = std::make_shared<autograd::Rsqrt>();
  auto result = rsqrt_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = rsqrt_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradElementwiseBackwardTest, SwiGLUForwardBackwardAlignedLarge) {
  for (int64_t hidden : {1024, 4096, 11008}) {
    const std::vector<int64_t> dims{2, 2 * hidden};
    std::vector<float> input_values(2 * 2 * hidden);
    for (size_t i = 0; i < input_values.size(); ++i) {
      input_values[i] = SwiGLUValue(i);
    }
    std::vector<float> grad_values(2 * hidden);
    for (size_t i = 0; i < grad_values.size(); ++i) {
      grad_values[i] = SwiGLUValue(i + 1);
    }
    std::vector<float> expected_output;
    std::vector<float> expected_grad;
    ReferenceSwiGLU(input_values, grad_values, hidden, &expected_output,
                    &expected_grad);

    auto input = std::make_shared<Tensor>(input_values.data(), dims,
                                          DataType::kFLOAT32, GetDevice());
    auto grad_output = std::make_shared<Tensor>(
        grad_values.data(), std::vector<int64_t>{2, hidden}, DataType::kFLOAT32,
        GetDevice());

    auto swiglu_fn = std::make_shared<autograd::SwiGLU>();
    auto result = swiglu_fn->Apply({input});
    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, hidden}));
    test::ExpectTensorNear(result[0], expected_output, 1e-5f);

    auto grad_inputs = swiglu_fn->Backward({grad_output});
    ASSERT_EQ(grad_inputs.size(), 1);
    EXPECT_EQ(grad_inputs[0]->Dims(), dims);
    test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-5f);
  }
}

TEST_P(AutogradElementwiseBackwardTest, SwiGLUForwardBackwardAlignedLargeBf16) {
  SKIP_CPU();
  for (int64_t hidden : {1024, 4096, 11008}) {
    const std::vector<int64_t> dims{2, 2 * hidden};
    std::vector<float> input_values(2 * 2 * hidden);
    for (size_t i = 0; i < input_values.size(); ++i) {
      input_values[i] = SwiGLUValue(i);
    }
    std::vector<float> grad_values(2 * hidden);
    for (size_t i = 0; i < grad_values.size(); ++i) {
      grad_values[i] = SwiGLUValue(i + 1);
    }
    std::vector<float> expected_output;
    std::vector<float> expected_grad;
    ReferenceSwiGLU(input_values, grad_values, hidden, &expected_output,
                    &expected_grad);

    auto input_fp32 = std::make_shared<Tensor>(input_values.data(), dims,
                                               DataType::kFLOAT32, GetDevice());
    auto grad_fp32 = std::make_shared<Tensor>(grad_values.data(),
                                              std::vector<int64_t>{2, hidden},
                                              DataType::kFLOAT32, GetDevice());
    auto input = std::make_shared<Tensor>(input_fp32->To(DataType::kBFLOAT16));
    auto grad_output =
        std::make_shared<Tensor>(grad_fp32->To(DataType::kBFLOAT16));

    auto swiglu_fn = std::make_shared<autograd::SwiGLU>();
    auto result = swiglu_fn->Apply({input});
    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0]->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, hidden}));
    auto output_fp32 =
        std::make_shared<Tensor>(result[0]->To(DataType::kFLOAT32));
    test::ExpectTensorNear(output_fp32, expected_output, kBf16FwdTol);

    auto grad_inputs = swiglu_fn->Backward({grad_output});
    ASSERT_EQ(grad_inputs.size(), 1);
    EXPECT_EQ(grad_inputs[0]->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(grad_inputs[0]->Dims(), dims);
    auto grad_input_fp32 =
        std::make_shared<Tensor>(grad_inputs[0]->To(DataType::kFLOAT32));
    test::ExpectTensorNear(grad_input_fp32, expected_grad, kBf16GradTol);
  }
}

TEST_P(AutogradElementwiseBackwardTest, SwiGLUBackwardDtypeCombinations) {
  SKIP_CPU();
  const int64_t hidden = 1024;
  const std::vector<int64_t> dims{2, 2 * hidden};
  std::vector<float> input_values(2 * 2 * hidden);
  for (size_t i = 0; i < input_values.size(); ++i) {
    input_values[i] = SwiGLUValue(i);
  }
  std::vector<float> grad_values(2 * hidden);
  for (size_t i = 0; i < grad_values.size(); ++i) {
    grad_values[i] = SwiGLUValue(i + 1);
  }
  std::vector<float> expected_output;
  std::vector<float> expected_grad;
  ReferenceSwiGLU(input_values, grad_values, hidden, &expected_output,
                  &expected_grad);

  auto input_fp32 = std::make_shared<Tensor>(input_values.data(), dims,
                                             DataType::kFLOAT32, GetDevice());
  auto grad_fp32 = std::make_shared<Tensor>(grad_values.data(),
                                            std::vector<int64_t>{2, hidden},
                                            DataType::kFLOAT32, GetDevice());

  struct Combination {
    DataType input_dtype;
    DataType grad_dtype;
    DataType out_dtype;
    float fwd_tol;
    float grad_tol;
  };
  const std::vector<Combination> combinations = {
      {DataType::kFLOAT32, DataType::kFLOAT32, DataType::kFLOAT32, 1e-5f,
       1e-5f},
      {DataType::kBFLOAT16, DataType::kBFLOAT16, DataType::kBFLOAT16,
       kBf16FwdTol, kBf16GradTol},
      {DataType::kBFLOAT16, DataType::kFLOAT32, DataType::kFLOAT32, kBf16FwdTol,
       1e-5f},
      {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT32, 1e-5f,
       1e-5f},
  };
  for (const auto &combination : combinations) {
    auto input =
        combination.input_dtype == DataType::kFLOAT32
            ? input_fp32
            : std::make_shared<Tensor>(input_fp32->To(combination.input_dtype));
    auto grad_output =
        combination.grad_dtype == DataType::kFLOAT32
            ? grad_fp32
            : std::make_shared<Tensor>(grad_fp32->To(combination.grad_dtype));

    auto swiglu_fn = std::make_shared<autograd::SwiGLU>();
    auto result = swiglu_fn->Apply({input});
    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0]->Dtype(), combination.input_dtype);
    auto output_fp32 =
        std::make_shared<Tensor>(result[0]->To(DataType::kFLOAT32));
    test::ExpectTensorNear(output_fp32, expected_output, combination.fwd_tol);

    auto grad_inputs = swiglu_fn->Backward({grad_output});
    ASSERT_EQ(grad_inputs.size(), 1);
    EXPECT_EQ(grad_inputs[0]->Dtype(), combination.out_dtype);
    EXPECT_EQ(grad_inputs[0]->Dims(), dims);
    auto grad_input_fp32 =
        std::make_shared<Tensor>(grad_inputs[0]->To(DataType::kFLOAT32));
    test::ExpectTensorNear(grad_input_fp32, expected_grad,
                           combination.grad_tol);
  }
}

TEST_P(AutogradElementwiseBackwardTest, SwiGLUForwardBackwardUnaligned) {
  const int64_t hidden = 1024;
  const std::vector<int64_t> dims{2, 2 * hidden};
  const size_t numel = static_cast<size_t>(2 * 2 * hidden);
  std::vector<float> input_values(numel);
  for (size_t i = 0; i < numel; ++i) {
    input_values[i] = SwiGLUValue(i);
  }
  std::vector<float> grad_values(numel / 2);
  for (size_t i = 0; i < grad_values.size(); ++i) {
    grad_values[i] = SwiGLUValue(i + 1);
  }
  std::vector<float> expected_output;
  std::vector<float> expected_grad;
  ReferenceSwiGLU(input_values, grad_values, hidden, &expected_output,
                  &expected_grad);

  // Prefixes of one dummy element shift the views by one element so their base
  // pointers are not 16-byte aligned.
  std::vector<float> big_input(numel + 1, 0.0f);
  for (size_t i = 0; i < numel; ++i) {
    big_input[i + 1] = input_values[i];
  }
  auto big_input_tensor = std::make_shared<Tensor>(
      big_input.data(), std::vector<int64_t>{static_cast<int64_t>(numel) + 1},
      DataType::kFLOAT32, GetDevice());
  auto input = std::make_shared<Tensor>(*big_input_tensor, sizeof(float), dims);
  EXPECT_NE(reinterpret_cast<uintptr_t>(input->DataPtr()) % 16, 0u);

  const int64_t grad_numel = static_cast<int64_t>(grad_values.size());
  std::vector<float> big_grad(grad_numel + 1, 0.0f);
  for (size_t i = 0; i < grad_values.size(); ++i) {
    big_grad[i + 1] = grad_values[i];
  }
  auto big_grad_tensor = std::make_shared<Tensor>(
      big_grad.data(), std::vector<int64_t>{grad_numel + 1}, DataType::kFLOAT32,
      GetDevice());
  auto grad_output = std::make_shared<Tensor>(*big_grad_tensor, sizeof(float),
                                              std::vector<int64_t>{2, hidden});
  EXPECT_NE(reinterpret_cast<uintptr_t>(grad_output->DataPtr()) % 16, 0u);

  auto swiglu_fn = std::make_shared<autograd::SwiGLU>();
  auto result = swiglu_fn->Apply({input});
  ASSERT_EQ(result.size(), 1);
  test::ExpectTensorNear(result[0], expected_output, 1e-5f);
  auto grad_inputs = swiglu_fn->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 1);
  EXPECT_EQ(grad_inputs[0]->Dims(), dims);
  test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-5f);

  if (!IsAccelerator()) {
    return;
  }
  const size_t bf16_size = kDataTypeToSize.at(DataType::kBFLOAT16);
  auto big_input_bf16 =
      std::make_shared<Tensor>(big_input_tensor->To(DataType::kBFLOAT16));
  auto input_bf16 = std::make_shared<Tensor>(*big_input_bf16, bf16_size, dims);
  EXPECT_NE(reinterpret_cast<uintptr_t>(input_bf16->DataPtr()) % 16, 0u);
  auto big_grad_bf16 =
      std::make_shared<Tensor>(big_grad_tensor->To(DataType::kBFLOAT16));
  auto grad_bf16 = std::make_shared<Tensor>(*big_grad_bf16, bf16_size,
                                            std::vector<int64_t>{2, hidden});
  EXPECT_NE(reinterpret_cast<uintptr_t>(grad_bf16->DataPtr()) % 16, 0u);

  auto swiglu_bf16 = std::make_shared<autograd::SwiGLU>();
  auto result_bf16 = swiglu_bf16->Apply({input_bf16});
  ASSERT_EQ(result_bf16.size(), 1);
  auto output_bf16_fp32 =
      std::make_shared<Tensor>(result_bf16[0]->To(DataType::kFLOAT32));
  test::ExpectTensorNear(output_bf16_fp32, expected_output, kBf16FwdTol);
  auto grad_inputs_bf16 = swiglu_bf16->Backward({grad_bf16});
  ASSERT_EQ(grad_inputs_bf16.size(), 1);
  auto grad_bf16_fp32 =
      std::make_shared<Tensor>(grad_inputs_bf16[0]->To(DataType::kFLOAT32));
  test::ExpectTensorNear(grad_bf16_fp32, expected_grad, kBf16GradTol);
}

TEST_P(AutogradElementwiseBackwardTest, SwiGLUForwardBackwardLargeRows) {
  // rows beyond the 65535 CUDA gridDim.y limit exercise the row grid-stride
  // loops; hidden 8 takes the vectorized path and hidden 6 the scalar fallback.
  const int64_t rows = 65536 + 5;
  for (int64_t hidden : {6, 8}) {
    const std::vector<int64_t> dims{rows, 2 * hidden};
    std::vector<float> input_values(static_cast<size_t>(rows * 2 * hidden));
    for (size_t i = 0; i < input_values.size(); ++i) {
      input_values[i] = SwiGLUValue(i);
    }
    std::vector<float> grad_values(static_cast<size_t>(rows * hidden));
    for (size_t i = 0; i < grad_values.size(); ++i) {
      grad_values[i] = SwiGLUValue(i + 1);
    }
    std::vector<float> expected_output;
    std::vector<float> expected_grad;
    ReferenceSwiGLU(input_values, grad_values, hidden, &expected_output,
                    &expected_grad);

    auto input = std::make_shared<Tensor>(input_values.data(), dims,
                                          DataType::kFLOAT32, GetDevice());
    auto grad_output = std::make_shared<Tensor>(
        grad_values.data(), std::vector<int64_t>{rows, hidden},
        DataType::kFLOAT32, GetDevice());

    auto swiglu_fn = std::make_shared<autograd::SwiGLU>();
    auto result = swiglu_fn->Apply({input});
    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{rows, hidden}));
    test::ExpectTensorNear(result[0], expected_output, 1e-5f);

    auto grad_inputs = swiglu_fn->Backward({grad_output});
    ASSERT_EQ(grad_inputs.size(), 1);
    EXPECT_EQ(grad_inputs[0]->Dims(), dims);
    test::ExpectTensorNear(grad_inputs[0], expected_grad, 1e-5f);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradElementwiseBackwardTest);
