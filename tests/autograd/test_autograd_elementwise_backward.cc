#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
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

std::shared_ptr<Tensor> MakeBinaryInput(const std::vector<float> &values,
                                        const std::vector<int64_t> &dims,
                                        DataType dtype, Device device) {
  auto fp32 =
      std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, device);
  return std::make_shared<Tensor>(fp32->To(dtype));
}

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

TEST_P(AutogradElementwiseBackwardTest, BinaryBroadcastForwardAndBackward) {
  // Derive offsets explicitly for [batch, 3, 7], independently of the
  // production broadcast metadata. Padding a leading one needs no reduction.
  struct BroadcastCase {
    int batch;
    std::vector<int64_t> b_dims;
    int (*b_index)(int);
  };
  const BroadcastCase cases[] = {
      {2, {2, 3, 7}, [](int i) { return i; }},
      {1, {3, 7}, [](int i) { return i; }},
      {2, {7}, [](int i) { return i % 7; }},
      {2, {3, 7}, [](int i) { return i % 21; }},
      {2, {2, 1, 7}, [](int i) { return i / 21 * 7 + i % 7; }},
      {2, {2, 3, 1}, [](int i) { return i / 7; }},
      {2, {1}, [](int) { return 0; }},
  };
  struct Reference {
    float value, dx, dy;
  };
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
    // Reduced-precision coverage targets the CUDA implementation.
    if (!GetDevice().IsCUDA() && dtype != DataType::kFLOAT32) {
      continue;
    }
    SCOPED_TRACE(kDataTypeToDesc.at(dtype));
    const float atol = dtype == DataType::kFLOAT32   ? 1e-5f
                       : dtype == DataType::kFLOAT16 ? 2e-3f
                                                     : 2e-2f;
    auto expect = [&](const std::shared_ptr<Tensor> &actual,
                      const std::vector<int64_t> &dims,
                      const std::vector<float> &expected) {
      ASSERT_NE(actual, nullptr);
      EXPECT_EQ(actual->Dims(), dims);
      EXPECT_EQ(actual->Dtype(), dtype);
      EXPECT_EQ(actual->GetDevice(), GetDevice());
      test::ExpectTensorNear(
          std::make_shared<Tensor>(actual->To(DataType::kFLOAT32)), expected,
          atol);
    };
    for (const auto &[batch, b_dims, b_index] : cases) {
      SCOPED_TRACE(::testing::Message() << "batch=" << batch << ", b="
                                        << ::testing::PrintToString(b_dims));
      const std::vector<int64_t> a_dims{batch, 3, 7};
      const int n = batch * 21;
      const int m = std::accumulate(b_dims.begin(), b_dims.end(), 1,
                                    std::multiplies<int>());
      std::vector<float> x(n), y(m), g(n);
      for (int i = 0; i < n; ++i) {
        x[i] = (i % 11 - 5) * 0.25f;
        g[i] = (i % 5 - 1) * 0.25f;
      }
      for (int i = 0; i < m; ++i) {
        y[i] = 1.0f + (i % 4) * 0.5f;
      }
      auto a = MakeBinaryInput(x, a_dims, dtype, GetDevice());
      auto b = MakeBinaryInput(y, b_dims, dtype, GetDevice());
      auto grad = MakeBinaryInput(g, a_dims, dtype, GetDevice());
      auto check = [&](const auto &op, Reference (*eval)(float, float)) {
        SCOPED_TRACE(op->type());
        std::vector<float> output(n), grad_a(n), grad_b(m, 0.0f);
        for (int i = 0; i < n; ++i) {
          const int j = b_index(i);
          const auto [value, dx, dy] = eval(x[i], y[j]);
          output[i] = value;
          grad_a[i] = g[i] * dx;
          grad_b[j] += g[i] * dy;
        }
        auto result = op->Apply({a, b});
        ASSERT_EQ(result.size(), 1);
        auto grads = op->Backward({grad});
        ASSERT_EQ(grads.size(), 2);
        expect(result[0], a_dims, output);
        expect(grads[0], a_dims, grad_a);
        expect(grads[1], b_dims, grad_b);
      };
      check(std::make_shared<autograd::Add>(), [](float x, float y) {
        return Reference{x + y, 1.0f, 1.0f};
      });
      check(std::make_shared<autograd::Sub>(), [](float x, float y) {
        return Reference{x - y, 1.0f, -1.0f};
      });
      check(std::make_shared<autograd::Mul>(), [](float x, float y) {
        return Reference{x * y, y, x};
      });
      check(std::make_shared<autograd::Div>(), [](float x, float y) {
        return Reference{x / y, 1.0f / y, -x / (y * y)};
      });
    }
  }
}

TEST_P(AutogradElementwiseBackwardTest, HalfDivBackwardLargeDenominator) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA FP16 division";
  }
  auto a = MakeBinaryInput({512.0f, 512.0f}, {2, 1}, DataType::kFLOAT16,
                           GetDevice());
  auto b = MakeBinaryInput({256.0f}, {1}, DataType::kFLOAT16, GetDevice());
  auto grad =
      MakeBinaryInput({1.0f, 1.0f}, {2, 1}, DataType::kFLOAT16, GetDevice());
  auto op = std::make_shared<autograd::Div>();
  op->Apply({a, b});
  auto grads = op->Backward({grad});
  ASSERT_EQ(grads.size(), 2);
  // 256^2 overflows FP16 but both gradients are representable.
  test::ExpectTensorNear(
      std::make_shared<Tensor>(grads[0]->To(DataType::kFLOAT32)), 1.0f / 256,
      1e-5f);
  test::ExpectTensorNear(
      std::make_shared<Tensor>(grads[1]->To(DataType::kFLOAT32)), -1.0f / 64,
      1e-5f);
}

TEST_P(AutogradElementwiseBackwardTest, HalfDivBackwardIntermediatePrecision) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA FP16 division";
  }
  auto check = [&](int rows, int cols, float x, float y, float g) {
    SCOPED_TRACE(::testing::Message()
                 << "rows=" << rows << ", cols=" << cols << ", x=" << x
                 << ", y=" << y << ", g=" << g);
    const std::vector<int64_t> a_dims{rows, cols}, b_dims{cols};
    auto a = MakeBinaryInput(std::vector<float>(rows * cols, x), a_dims,
                             DataType::kFLOAT16, GetDevice());
    auto b = MakeBinaryInput(std::vector<float>(cols, y), b_dims,
                             DataType::kFLOAT16, GetDevice());
    auto grad = MakeBinaryInput(std::vector<float>(rows * cols, g), a_dims,
                                DataType::kFLOAT16, GetDevice());
    auto op = std::make_shared<autograd::Div>();
    op->Apply({a, b});
    auto grads = op->Backward({grad});
    ASSERT_EQ(grads.size(), 2);
    ASSERT_NE(grads[0], nullptr);
    ASSERT_NE(grads[1], nullptr);
    EXPECT_EQ(grads[0]->Dims(), a_dims);
    EXPECT_EQ(grads[1]->Dims(), b_dims);
    EXPECT_EQ(grads[0]->Dtype(), DataType::kFLOAT16);
    EXPECT_EQ(grads[1]->Dtype(), DataType::kFLOAT16);
    // All final gradients are exactly representable, including subnormals.
    test::ExpectTensorNear(
        std::make_shared<Tensor>(grads[0]->To(DataType::kFLOAT32)), g / y,
        0.0f);
    test::ExpectTensorNear(
        std::make_shared<Tensor>(grads[1]->To(DataType::kFLOAT32)),
        -rows * (g / y) * (x / y), 0.0f);
  };

  // Both local derivatives overflow before scaling. Exercise the scalar
  // kernel and a full FP16 vector followed by one tail element.
  constexpr float kTiny = 1.0f / 65536;
  check(1, 1, kTiny, kTiny, 1.0f / 1024);
  check(1, 9, kTiny, kTiny, 1.0f / 1024);
  for (int cols : {1, 3}) {  // WarpAtomic and TwoPassHist, respectively.
    check(2, cols, kTiny, kTiny, 1.0f / 1024);
    // -x/y^2 overflows or underflows FP16 before multiplication by g.
    check(2, cols, 1.0f, 1.0f / 256, 1.0f / 1024);
    check(64, cols, 1.0f, 8192.0f, 4096.0f);
    // Each scaled contribution is -2^-26, but their sum is -2^-20.
    check(64, cols, 1.0f, 256.0f, 1.0f / 1024);
  }
}

TEST_P(AutogradElementwiseBackwardTest, MulBroadcastBackwardLongReduction) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "CUDA reduction paths";
  }
  // Each bin sees enough contributions for low-precision atomics to lose
  // increments. These dyadic inputs and final sums are exactly representable.
  constexpr int kRows = 8192, kCols = 33;
  const std::vector<int64_t> a_dims{kRows, kCols}, b_dims{kCols};
  std::vector<float> x(kRows * kCols), expected(kCols, 0.0f);
  for (int row = 0; row < kRows; ++row) {
    for (int col = 0; col < kCols; ++col) {
      const float value = (1 + col % 5) * (row % 2 == 0 ? 1.0f : 0.5f);
      x[row * kCols + col] = value;
      expected[col] += value;
    }
  }
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
    SCOPED_TRACE(kDataTypeToDesc.at(dtype));
    auto a = MakeBinaryInput(x, a_dims, dtype, GetDevice());
    auto b = std::make_shared<Tensor>(b_dims, dtype, GetDevice());
    b->Fill(2.0f);
    auto grad = std::make_shared<Tensor>(a_dims, dtype, GetDevice());
    grad->Fill(1.0f);
    auto op = std::make_shared<autograd::Mul>();
    op->Apply({a, b});
    auto grads = op->Backward({grad});
    ASSERT_EQ(grads.size(), 2);
    EXPECT_EQ(grads[1]->Dims(), b_dims);
    EXPECT_EQ(grads[1]->Dtype(), dtype);
    test::ExpectTensorNear(
        std::make_shared<Tensor>(grads[1]->To(DataType::kFLOAT32)), expected,
        1e-5f);
  }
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
  ASSERT_EQ(grad_inputs.size(), 2);
  EXPECT_EQ(grad_inputs[0]->Dims(), (std::vector<int64_t>{512, 8192}));
  EXPECT_EQ(grad_inputs[1]->Dims(), (std::vector<int64_t>{8192}));
  test::ExpectTensorNear(
      std::make_shared<Tensor>(grad_inputs[1]->To(DataType::kFLOAT32)), 1024.0f,
      1e-5f);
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

INFINI_TRAIN_REGISTER_TEST(AutogradElementwiseBackwardTest);
