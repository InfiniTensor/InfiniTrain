#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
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

}  // namespace

class AutogradElementwiseBackwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST(CpuElementwiseDeathTest, RejectsBf16InStridedFloatReader) {
  auto base =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 4}, DataType::kBFLOAT16);
  auto view = base->Narrow(1, 1, 3);
  EXPECT_DEATH(view->Tanh(), "requires FP32 for CPU input");
}

TEST(CpuElementwiseDeathTest, ChecksDtypeForContiguousSlicesWithOffsets) {
  auto base =
      std::make_shared<Tensor>(std::vector<int64_t>{8}, DataType::kBFLOAT16);
  for (int64_t start : {2, 6}) {
    auto view = base->Narrow(0, start, 2);
    ASSERT_TRUE(view->IsContiguous());
    EXPECT_DEATH(view->Tanh(), "requires FP32");
  }
  // Independent FP32 references from torch.arange(8).float().tanh().
  const float values[] = {0, 1, 2, 3, 4, 5, 6, 7};
  auto floats = std::make_shared<Tensor>(values, std::vector<int64_t>{8},
                                         DataType::kFLOAT32);
  test::ExpectTensorNear(floats->Narrow(0, 2, 2)->Tanh(),
                         {0.96402758f, 0.99505478f}, 1e-6f);
  test::ExpectTensorNear(floats->Narrow(0, 6, 2)->Tanh(),
                         {0.99998772f, 0.99999833f}, 1e-6f);
}

TEST_P(AutogradElementwiseBackwardTest, SigmoidReadsStridedInput) {
  const float values[] = {9, 0, 9, 1};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  auto sigmoid = std::make_shared<autograd::Sigmoid>();
  auto output = sigmoid->Apply({base->Slice(0, 1, 4, 2)})[0];
  test::ExpectTensorNear(output, {0.5f, 0.7310586f}, 1e-6f);
  auto grad =
      std::make_shared<Tensor>(output->Dims(), output->Dtype(), GetDevice());
  grad->Fill(1.0f);
  test::ExpectTensorNear(sigmoid->Backward({grad})[0], {0.25f, 0.1966119f},
                         1e-6f);
}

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
       Float32MulBroadcastBackwardWithPaddedInput) {
  const float values[] = {90, 1, -2, 3, 91, -4,  5,  -6,
                          92, 7, -8, 9, 93, -10, 11, -12};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2, 4},
                                       DataType::kFLOAT32, GetDevice());
  base->set_requires_grad(true);
  auto left = base->Slice(-1, 1, 4, 1);
  ASSERT_FALSE(left->IsContiguous());
  ASSERT_EQ(left->StorageOffset(), 1);
  ASSERT_EQ(left->Strides(), (std::vector<int64_t>{8, 4, 1}));

  const float scales[] = {2, 3, -1, 0.5f};
  auto right = std::make_shared<Tensor>(scales, std::vector<int64_t>{2, 2, 1},
                                        DataType::kFLOAT32, GetDevice());
  right->set_requires_grad(true);
  const float upstream[] = {1, -2, 3, -1, 0.5f, 2, 3, 1, -0.5f, 0.25f, -2, 1};
  auto output = left->Mul(right);
  output->Backward(std::make_shared<Tensor>(upstream, output->Dims(),
                                            DataType::kFLOAT32, GetDevice()));
  test::ExpectTensorNear(
      base->grad(),
      {0, 2, -4, 6, 0, -3, 1.5f, 6, 0, -3, -1, 0.5f, 0, 0.125f, -1, 0.5f},
      1e-6f);
  test::ExpectTensorNear(right->grad(), {14, -5.5f, 8.5f, -36.5f}, 1e-6f);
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

TEST_P(AutogradElementwiseBackwardTest, TanhWithStridedInput) {
  const float values[] = {90, -2, 91, -1, 92, 0, 93, 1, 94, 0.5f, 95, 2};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 6},
                                       DataType::kFLOAT32, GetDevice());
  base->set_requires_grad(true);
  auto input = base->Slice(1, 1, 6, 2);
  ASSERT_FALSE(input->IsContiguous());
  ASSERT_EQ(input->StorageOffset(), 1);
  ASSERT_EQ(input->Strides(), (std::vector<int64_t>{6, 2}));

  auto output = input->Tanh();
  ASSERT_EQ(output->Dims(), input->Dims());
  test::ExpectTensorNear(
      output,
      {-0.96402758f, -0.76159416f, 0, 0.76159416f, 0.46211716f, 0.96402758f},
      1e-6f);
  const float upstream[] = {1, -2, 3, 4, -1, 0.5f};
  output->Backward(std::make_shared<Tensor>(upstream, output->Dims(),
                                            DataType::kFLOAT32, GetDevice()));
  test::ExpectTensorNear(base->grad(),
                         {0, 0.07065082f, 0, -0.83994868f, 0, 3, 0, 1.67989737f,
                          0, -0.78644773f, 0, 0.03532541f},
                         1e-6f);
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

TEST_P(AutogradElementwiseBackwardTest, PowBackwardWithPaddedInput) {
  const float values[] = {90, 1, -2, 3, 91, -4,  5,  -6,
                          92, 7, -8, 9, 93, -10, 11, -12};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2, 4},
                                       DataType::kFLOAT32, GetDevice());
  base->set_requires_grad(true);
  auto input = base->Slice(-1, 1, 4, 1);
  ASSERT_FALSE(input->IsContiguous());
  ASSERT_EQ(input->StorageOffset(), 1);
  ASSERT_EQ(input->Strides(), (std::vector<int64_t>{8, 4, 1}));

  const float upstream[] = {1, -2, 3, -1, 0.5f, 2, 3, 1, -0.5f, 0.25f, -2, 1};
  auto output = input->Pow(2.0f);
  output->Backward(std::make_shared<Tensor>(upstream, output->Dims(),
                                            DataType::kFLOAT32, GetDevice()));
  test::ExpectTensorNear(
      base->grad(),
      {0, 2, 8, 18, 0, 8, 5, -24, 0, 42, -16, -9, 0, -5, -44, -24}, 1e-6f);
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
