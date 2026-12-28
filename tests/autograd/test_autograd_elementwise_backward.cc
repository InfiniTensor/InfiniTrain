#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::autograd {
class Function;
}  // namespace infini_train::autograd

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

TEST_P(AutogradElementwiseBackwardTest, SwiGLUVectorizedShapesAndDtypes) {
  struct Shape2D {
    int64_t rows;
    int64_t cols;
  };
  const std::vector<Shape2D> shapes{
      {3, 32}, {5, 128}, {4, 26}, {3, 2400}, {3, 6144}};
  for (const auto &s : shapes) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << s.rows << ", cols=" << s.cols);
    const int64_t hidden = s.cols / 2;
    std::vector<float> input_vals(static_cast<size_t>(s.rows * s.cols));
    std::vector<float> grad_vals(static_cast<size_t>(s.rows * hidden));
    std::vector<float> exp_out(static_cast<size_t>(s.rows * hidden));
    std::vector<float> exp_grad(static_cast<size_t>(s.rows * s.cols));
    for (int64_t r = 0; r < s.rows; ++r) {
      for (int64_t c = 0; c < s.cols; ++c) {
        input_vals[static_cast<size_t>(r * s.cols + c)] =
            static_cast<float>(((r * 7 + c * 3) % 17) - 8) * 0.25f;
      }
      for (int64_t c = 0; c < hidden; ++c) {
        const size_t base = static_cast<size_t>(r * s.cols);
        const size_t oidx = static_cast<size_t>(r * hidden + c);
        const float gate = input_vals[base + static_cast<size_t>(c)];
        const float up = input_vals[base + static_cast<size_t>(hidden + c)];
        const float grad =
            static_cast<float>(((r * 5 + c * 11) % 9) - 4) * 0.25f;
        grad_vals[oidx] = grad;
        const float sigmoid = 1.0f / (1.0f + std::exp(-gate));
        exp_out[oidx] = up * gate * sigmoid;
        exp_grad[base + static_cast<size_t>(c)] =
            grad * up * sigmoid * (1.0f + gate * (1.0f - sigmoid));
        exp_grad[base + static_cast<size_t>(hidden + c)] =
            grad * gate * sigmoid;
      }
    }

    auto input_fp32 = std::make_shared<Tensor>(
        input_vals.data(), std::vector<int64_t>{s.rows, s.cols},
        DataType::kFLOAT32, GetDevice());
    auto grad_fp32 = std::make_shared<Tensor>(
        grad_vals.data(), std::vector<int64_t>{s.rows, hidden},
        DataType::kFLOAT32, GetDevice());

    auto fn_fp32 = std::make_shared<autograd::SwiGLU>();
    auto out_fp32 = fn_fp32->Apply({input_fp32});
    ASSERT_EQ(out_fp32.size(), 1);
    test::ExpectTensorNear(out_fp32[0], exp_out, 1e-5f);
    auto gi_fp32 = fn_fp32->Backward({grad_fp32});
    ASSERT_EQ(gi_fp32.size(), 1);
    test::ExpectTensorNear(gi_fp32[0], exp_grad, 1e-5f);

    if (!GetDevice().IsCUDA()) {
      continue;
    }

    auto input_bf16 =
        std::make_shared<Tensor>(input_fp32->To(DataType::kBFLOAT16));
    auto grad_bf16 =
        std::make_shared<Tensor>(grad_fp32->To(DataType::kBFLOAT16));

    auto fn_bf16 = std::make_shared<autograd::SwiGLU>();
    auto out_bf16 = fn_bf16->Apply({input_bf16});
    ASSERT_EQ(out_bf16.size(), 1);
    EXPECT_EQ(out_bf16[0]->Dtype(), DataType::kBFLOAT16);
    test::ExpectTensorNear(
        std::make_shared<Tensor>(out_bf16[0]->To(DataType::kFLOAT32)), exp_out,
        5e-2f);
    auto gi_bf16 = fn_bf16->Backward({grad_bf16});
    ASSERT_EQ(gi_bf16.size(), 1);
    EXPECT_EQ(gi_bf16[0]->Dtype(), DataType::kBFLOAT16);
    test::ExpectTensorNear(
        std::make_shared<Tensor>(gi_bf16[0]->To(DataType::kFLOAT32)), exp_grad,
        5e-2f);

    auto fn_bf16_fp32 = std::make_shared<autograd::SwiGLU>();
    (void)fn_bf16_fp32->Apply({input_bf16});
    auto gi_bf16_fp32 = fn_bf16_fp32->Backward({grad_fp32});
    ASSERT_EQ(gi_bf16_fp32.size(), 1);
    EXPECT_EQ(gi_bf16_fp32[0]->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorNear(gi_bf16_fp32[0], exp_grad, 2e-3f);

    auto fn_fp32_bf16 = std::make_shared<autograd::SwiGLU>();
    (void)fn_fp32_bf16->Apply({input_fp32});
    auto gi_fp32_bf16 = fn_fp32_bf16->Backward({grad_bf16});
    ASSERT_EQ(gi_fp32_bf16.size(), 1);
    EXPECT_EQ(gi_fp32_bf16[0]->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorNear(gi_fp32_bf16[0], exp_grad, 2e-3f);
  }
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

TEST_P(AutogradElementwiseBackwardTest, VectorizedPowSquareBackward) {
  const std::vector<int64_t> sizes{3, 275, 1024};
  for (int64_t sz : sizes) {
    SCOPED_TRACE(::testing::Message() << "sz=" << sz);
    std::vector<float> x_vals(static_cast<size_t>(sz));
    std::vector<float> g_vals(static_cast<size_t>(sz));
    std::vector<float> exp_gx(static_cast<size_t>(sz));
    for (int64_t i = 0; i < sz; ++i) {
      const float x = static_cast<float>((i % 13) - 6) * 0.5f;
      const float g = static_cast<float>((i % 7) - 3) * 0.25f;
      x_vals[static_cast<size_t>(i)] = x;
      g_vals[static_cast<size_t>(i)] = g;
      exp_gx[static_cast<size_t>(i)] = g * 2.0f * x;
    }
    auto x = std::make_shared<Tensor>(x_vals.data(), std::vector<int64_t>{sz},
                                      DataType::kFLOAT32, GetDevice());
    auto g = std::make_shared<Tensor>(g_vals.data(), std::vector<int64_t>{sz},
                                      DataType::kFLOAT32, GetDevice());
    auto pow_fn = std::make_shared<autograd::Pow>(2.0f);
    (void)pow_fn->Apply({x});
    test::ExpectTensorFloatEqual(pow_fn->Backward({g})[0], exp_gx);
  }
}

TEST_P(AutogradElementwiseBackwardTest,
       VectorizedRowAndColBroadcastMulBackward) {
  struct Shape2D {
    int64_t r;
    int64_t c;
  };
  const std::vector<Shape2D> row_shapes{{300, 128}, {72, 1024}, {5, 275}};
  for (const auto &s : row_shapes) {
    SCOPED_TRACE(::testing::Message() << "row R=" << s.r << ", C=" << s.c);
    std::vector<float> a_vals(static_cast<size_t>(s.r * s.c));
    std::vector<float> b_vals(static_cast<size_t>(s.r));
    std::vector<float> g_vals(static_cast<size_t>(s.r * s.c));
    std::vector<float> exp_ga(static_cast<size_t>(s.r * s.c));
    std::vector<float> exp_gb(static_cast<size_t>(s.r), 0.0f);
    for (int64_t r = 0; r < s.r; ++r) {
      b_vals[static_cast<size_t>(r)] = static_cast<float>((r % 9) - 4) * 0.25f;
      for (int64_t c = 0; c < s.c; ++c) {
        const size_t idx = static_cast<size_t>(r * s.c + c);
        a_vals[idx] = static_cast<float>(((r * 5 + c * 3) % 11) - 5) * 0.25f;
        g_vals[idx] = static_cast<float>(((r + c * 7) % 9) - 4) * 0.25f;
        exp_ga[idx] = g_vals[idx] * b_vals[static_cast<size_t>(r)];
        exp_gb[static_cast<size_t>(r)] += g_vals[idx] * a_vals[idx];
      }
    }
    auto a =
        std::make_shared<Tensor>(a_vals.data(), std::vector<int64_t>{s.r, s.c},
                                 DataType::kFLOAT32, GetDevice());
    auto b =
        std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{s.r, 1},
                                 DataType::kFLOAT32, GetDevice());
    auto g =
        std::make_shared<Tensor>(g_vals.data(), std::vector<int64_t>{s.r, s.c},
                                 DataType::kFLOAT32, GetDevice());
    auto mul_fn = std::make_shared<autograd::Mul>();
    (void)mul_fn->Apply({a, b});
    auto grads = mul_fn->Backward({g});
    ASSERT_EQ(grads.size(), 2);
    test::ExpectTensorFloatEqual(grads[0], exp_ga);
    test::ExpectTensorNear(grads[1], exp_gb, 1e-4f);
  }

  std::vector<Shape2D> col_shapes{
      {17, 20}, {1024, 128}, {256, 1024}, {100, 275}};
  if (GetDevice().IsCUDA()) {
    col_shapes.push_back({9000, 128});
  }
  for (const auto &s : col_shapes) {
    SCOPED_TRACE(::testing::Message() << "col R=" << s.r << ", C=" << s.c);
    std::vector<float> a_vals(static_cast<size_t>(s.r * s.c));
    std::vector<float> b_vals(static_cast<size_t>(s.c));
    std::vector<float> g_vals(static_cast<size_t>(s.r * s.c));
    std::vector<float> exp_ga(static_cast<size_t>(s.r * s.c));
    std::vector<float> exp_gb(static_cast<size_t>(s.c), 0.0f);
    for (int64_t c = 0; c < s.c; ++c) {
      b_vals[static_cast<size_t>(c)] = static_cast<float>((c % 9) - 4) * 0.25f;
    }
    for (int64_t r = 0; r < s.r; ++r) {
      for (int64_t c = 0; c < s.c; ++c) {
        const size_t idx = static_cast<size_t>(r * s.c + c);
        a_vals[idx] = static_cast<float>(((r * 3 + c * 5) % 11) - 5) * 0.25f;
        g_vals[idx] = static_cast<float>(((r * 7 + c) % 9) - 4) * 0.25f;
        exp_ga[idx] = g_vals[idx] * b_vals[static_cast<size_t>(c)];
        exp_gb[static_cast<size_t>(c)] += g_vals[idx] * a_vals[idx];
      }
    }
    auto a =
        std::make_shared<Tensor>(a_vals.data(), std::vector<int64_t>{s.r, s.c},
                                 DataType::kFLOAT32, GetDevice());
    auto b =
        std::make_shared<Tensor>(b_vals.data(), std::vector<int64_t>{1, s.c},
                                 DataType::kFLOAT32, GetDevice());
    auto g =
        std::make_shared<Tensor>(g_vals.data(), std::vector<int64_t>{s.r, s.c},
                                 DataType::kFLOAT32, GetDevice());
    auto mul_fn = std::make_shared<autograd::Mul>();
    (void)mul_fn->Apply({a, b});
    auto grads = mul_fn->Backward({g});
    ASSERT_EQ(grads.size(), 2);
    test::ExpectTensorFloatEqual(grads[0], exp_ga);
    test::ExpectTensorNear(grads[1], exp_gb, 1e-3f);
  }
}

TEST_P(AutogradElementwiseBackwardTest, FusedNewGELUParityAndEdges) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Fused NewGELU kernel is CUDA-only";
  }
  auto ref_gelu = [](float x) {
    const double xd = static_cast<double>(x);
    const double inner = std::sqrt(2.0 / M_PI) * (xd + 0.044715 * xd * xd * xd);
    return static_cast<float>(0.5 * xd * (1.0 + std::tanh(inner)));
  };
  auto ref_gelu_grad = [](float x, float go) {
    const double xd = static_cast<double>(x);
    const double inner = std::sqrt(2.0 / M_PI) * (xd + 0.044715 * xd * xd * xd);
    const double t = std::tanh(inner);
    const double sech2 = 1.0 - t * t;
    double dy = 0.5 * (1.0 + t);
    if (sech2 != 0.0) {
      dy += 0.5 * xd * sech2 * std::sqrt(2.0 / M_PI) *
            (1.0 + 3.0 * 0.044715 * xd * xd);
    }
    return static_cast<float>(static_cast<double>(go) * dy);
  };
  auto to_f32_vec = [&](const std::shared_ptr<Tensor> &t) {
    auto f = std::make_shared<Tensor>(t->Contiguous()->To(DataType::kFLOAT32));
    auto cpu = f->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    const auto *p = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(p, p + cpu.NumElements());
  };

  nn::NewGELU mod;
  for (int64_t n : {1, 7, 131, 1024}) {
    for (DataType dt :
         {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
      for (bool use_ac : {false, true}) {
        std::vector<float> xv(static_cast<size_t>(n));
        std::vector<float> gv(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
          xv[static_cast<size_t>(i)] =
              static_cast<float>(((i * 13) % 41) - 20) * 0.2f;
          gv[static_cast<size_t>(i)] =
              static_cast<float>(((i * 7) % 19) - 9) * 0.15f;
        }
        auto x_f32 =
            std::make_shared<Tensor>(xv.data(), std::vector<int64_t>{n},
                                     DataType::kFLOAT32, GetDevice());
        auto x = (dt == DataType::kFLOAT32)
                     ? x_f32
                     : std::make_shared<Tensor>(x_f32->To(dt));
        x->set_requires_grad(true);
        auto x_q = to_f32_vec(x);

        const DataType exp_out_dt =
            (use_ac && dt != DataType::kFLOAT32) ? DataType::kFLOAT32 : dt;
        std::shared_ptr<Tensor> y;
        {
          std::unique_ptr<AutocastGuard> ac;
          if (use_ac) {
            ac = std::make_unique<AutocastGuard>(
                Device::DeviceType::kCUDA,
                dt == DataType::kFLOAT32 ? DataType::kBFLOAT16 : dt);
          }
          y = mod({x})[0];
        }
        EXPECT_EQ(y->Dtype(), exp_out_dt);

        auto go_f32 =
            std::make_shared<Tensor>(gv.data(), std::vector<int64_t>{n},
                                     DataType::kFLOAT32, GetDevice());
        auto go = (exp_out_dt == DataType::kFLOAT32)
                      ? go_f32
                      : std::make_shared<Tensor>(go_f32->To(exp_out_dt));
        auto go_q = to_f32_vec(go);

        std::vector<float> exp_y(static_cast<size_t>(n));
        std::vector<float> exp_gx(static_cast<size_t>(n));
        for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
          exp_y[i] = ref_gelu(x_q[i]);
          exp_gx[i] = ref_gelu_grad(x_q[i], go_q[i]);
        }
        const float tol = (exp_out_dt == DataType::kFLOAT32) ? 1e-4f : 5e-2f;
        test::ExpectTensorNear(
            std::make_shared<Tensor>(y->To(DataType::kFLOAT32)), exp_y, tol);

        auto fn = std::make_shared<autograd::NewGELU>();
        {
          std::unique_ptr<AutocastGuard> ac;
          if (use_ac) {
            ac = std::make_unique<AutocastGuard>(
                Device::DeviceType::kCUDA,
                dt == DataType::kFLOAT32 ? DataType::kBFLOAT16 : dt);
          }
          (void)fn->Apply({x});
        }
        auto gx = fn->Backward({go})[0];
        EXPECT_EQ(gx->Dtype(), PromoteDataTypes(dt, exp_out_dt));
        test::ExpectTensorNear(
            std::make_shared<Tensor>(gx->To(DataType::kFLOAT32)), exp_gx, tol);
      }
    }
  }

  // Large finite magnitudes must not yield NaN in backward (inf * 0 guard).
  std::vector<float> big = {-1e10f, -100.0f, 0.0f, 100.0f, 1e10f};
  auto x_big = std::make_shared<Tensor>(big.data(), std::vector<int64_t>{5},
                                        DataType::kFLOAT32, GetDevice());
  x_big->set_requires_grad(true);
  auto g_big = std::make_shared<Tensor>(std::vector<int64_t>{5},
                                        DataType::kFLOAT32, GetDevice());
  g_big->Fill(1.0f);
  auto fn_big = std::make_shared<autograd::NewGELU>();
  auto y_big = fn_big->Apply({x_big})[0];
  auto gx_big = fn_big->Backward({g_big})[0];
  auto y_vec = to_f32_vec(y_big);
  auto gx_vec = to_f32_vec(gx_big);
  for (size_t i = 0; i < 5; ++i) {
    EXPECT_FALSE(std::isnan(y_vec[i]));
    EXPECT_FALSE(std::isnan(gx_vec[i]));
  }
  EXPECT_NEAR(gx_vec[0], 0.0f, 1e-6f);
  EXPECT_NEAR(gx_vec[1], 0.0f, 1e-6f);
  EXPECT_NEAR(gx_vec[2], 0.5f, 1e-6f);
  EXPECT_NEAR(gx_vec[3], 1.0f, 1e-6f);
  EXPECT_NEAR(gx_vec[4], 1.0f, 1e-6f);

  // Non-contiguous input and empty input.
  std::vector<float> mat(24);
  for (size_t i = 0; i < 24; ++i) {
    mat[i] = static_cast<float>(static_cast<int>(i) - 12) * 0.25f;
  }
  auto nc = std::make_shared<Tensor>(mat.data(), std::vector<int64_t>{4, 6},
                                     DataType::kFLOAT32, GetDevice())
                ->Transpose(0, 1);
  auto y_nc = mod({nc})[0];
  auto y_c = mod({nc->Contiguous()})[0];
  test::ExpectTensorNear(y_nc, to_f32_vec(y_c), 1e-6f);

  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{0, 16},
                                        DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(mod({empty})[0]->NumElements(), 0);
}

TEST_P(AutogradElementwiseBackwardTest, AddSubZeroCopyEngineAndCowSafety) {
  auto make_f32 = [&](const std::vector<float> &vals,
                      const std::vector<int64_t> &dims, bool req_grad) {
    auto t = std::make_shared<Tensor>(vals.data(), dims, DataType::kFLOAT32,
                                      GetDevice());
    t->set_requires_grad(req_grad);
    return t;
  };
  const std::vector<float> g_vals = {1.0f, -2.0f, 3.0f, 0.5f, -1.5f, 4.0f};
  const std::vector<float> x_vals = {2.0f, 3.0f, -1.0f, 4.0f, 0.5f, -2.0f};
  const std::vector<float> w_vals = {0.5f, 2.0f, -3.0f, 1.5f, 4.0f, -0.5f};

  // Leaf y = x + x: exact 2*g, user_grad untouched and not aliased.
  {
    auto x = make_f32(x_vals, {2, 3}, true);
    auto g = make_f32(g_vals, {2, 3}, false);
    auto y = x + x;
    y->Backward(g);
    std::vector<float> exp(6);
    for (size_t i = 0; i < 6; ++i) {
      exp[i] = 2.0f * g_vals[i];
    }
    test::ExpectTensorNear(x->grad(), exp, 1e-6f);
    test::ExpectTensorNear(g, g_vals, 1e-6f);
    EXPECT_NE(x->grad()->DataPtr(), g->DataPtr());
  }

  // Non-leaf y = h + h where h = x * 2: exercises BackwardPartial CoW.
  {
    auto x = make_f32(x_vals, {2, 3}, true);
    auto g = make_f32(g_vals, {2, 3}, false);
    auto h = x * 2.0f;
    auto y = h + h;
    y->Backward(g);
    std::vector<float> exp(6);
    for (size_t i = 0; i < 6; ++i) {
      exp[i] = 4.0f * g_vals[i];
    }
    test::ExpectTensorNear(x->grad(), exp, 1e-6f);
    test::ExpectTensorNear(g, g_vals, 1e-6f);
  }

  // Leaf and non-leaf y = h - h: exact 0, user_grad untouched.
  {
    auto x = make_f32(x_vals, {2, 3}, true);
    auto g = make_f32(g_vals, {2, 3}, false);
    auto h = x * 1.5f;
    auto y = h - h;
    y->Backward(g);
    test::ExpectTensorNear(x->grad(), std::vector<float>(6, 0.0f), 1e-6f);
    test::ExpectTensorNear(g, g_vals, 1e-6f);
  }

  // Residual y = h + (h * w) where h = x * 1.0 (non-leaf): exact g * (1 + w).
  {
    auto x = make_f32(x_vals, {2, 3}, true);
    auto w = make_f32(w_vals, {2, 3}, false);
    auto g = make_f32(g_vals, {2, 3}, false);
    auto h = x * 1.0f;
    auto y = h + (h * w);
    y->Backward(g);
    std::vector<float> exp(6);
    for (size_t i = 0; i < 6; ++i) {
      exp[i] = g_vals[i] * (1.0f + w_vals[i]);
    }
    test::ExpectTensorNear(x->grad(), exp, 1e-6f);
    test::ExpectTensorNear(g, g_vals, 1e-6f);
  }

  // Fan-out sharing y = (a + b) + a: da = 2*g, db = g, g untouched.
  {
    auto a = make_f32(x_vals, {2, 3}, true);
    auto b = make_f32(w_vals, {2, 3}, true);
    auto g = make_f32(g_vals, {2, 3}, false);
    auto y = (a + b) + a;
    y->Backward(g);
    std::vector<float> exp_a(6);
    for (size_t i = 0; i < 6; ++i) {
      exp_a[i] = 2.0f * g_vals[i];
    }
    test::ExpectTensorNear(a->grad(), exp_a, 1e-6f);
    test::ExpectTensorNear(b->grad(), g_vals, 1e-6f);
    test::ExpectTensorNear(g, g_vals, 1e-6f);
  }

  // Pre-accumulate hook mutating grad_output on a must not corrupt b->grad().
  {
    class ZeroGradHook final : public autograd::PreAccumulateGradHook {
     public:
      void operator()(const std::shared_ptr<Tensor> &grad_output) override {
        grad_output->Fill(0.0f);
      }
    };
    auto a = make_f32(x_vals, {2, 3}, true);
    auto b = make_f32(w_vals, {2, 3}, true);
    a->RegisterPreAccumulateGradHook(std::make_unique<ZeroGradHook>());
    auto g = make_f32(g_vals, {2, 3}, false);
    auto y = a + b;
    y->Backward(g);
    test::ExpectTensorNear(a->grad(), std::vector<float>(6, 0.0f), 1e-6f);
    test::ExpectTensorNear(b->grad(), g_vals, 1e-6f);
    test::ExpectTensorNear(g, g_vals, 1e-6f);
  }

  // Backward post-hook on Add still observes distinct grad_input pointers.
  {
    auto a = make_f32(x_vals, {2, 3}, true);
    auto b = make_f32(w_vals, {2, 3}, true);
    auto g = make_f32(g_vals, {2, 3}, false);
    auto add_fn = std::make_shared<autograd::Add>();
    auto y = add_fn->Apply({a, b})[0];
    bool hook_called = false;
    auto handle = add_fn->RegisterBackwardPostHook(
        [&](autograd::Function *,
            const std::vector<std::shared_ptr<Tensor>> &gi,
            const std::vector<std::shared_ptr<Tensor>> &) {
          hook_called = true;
          ASSERT_EQ(gi.size(), 2);
          EXPECT_NE(gi[0].get(), gi[1].get());
          EXPECT_NE(gi[0]->DataPtr(), gi[1]->DataPtr());
        });
    (void)handle;
    y->Backward(g);
    EXPECT_TRUE(hook_called);
    test::ExpectTensorNear(a->grad(), g_vals, 1e-6f);
    test::ExpectTensorNear(b->grad(), g_vals, 1e-6f);
  }

  // Non-contiguous inputs: y = a^T + b^T.
  {
    auto a_base = make_f32(x_vals, {3, 2}, true);
    auto b_base = make_f32(w_vals, {3, 2}, true);
    auto g = make_f32(g_vals, {2, 3}, false);
    auto y = a_base->Transpose(0, 1) + b_base->Transpose(0, 1);
    y->Backward(g);
    const std::vector<float> exp_t = {1.0f, 0.5f, -2.0f, -1.5f, 3.0f, 4.0f};
    test::ExpectTensorNear(a_base->grad(), exp_t, 1e-6f);
    test::ExpectTensorNear(b_base->grad(), exp_t, 1e-6f);
  }
}

INFINI_TRAIN_REGISTER_TEST(AutogradElementwiseBackwardTest);
