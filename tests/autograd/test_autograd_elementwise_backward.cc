#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_access.h"
#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"

namespace infini_train {
class HookHandle;
}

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

TEST_P(AutogradElementwiseBackwardTest, SwiGLURejectsInvalidShapes) {
  auto fn = std::make_shared<autograd::SwiGLU>();
  auto make = [&](std::vector<int64_t> dims) {
    auto tensor =
        std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
    tensor->Fill(1.f);
    return tensor;
  };
  EXPECT_THROW(fn->Forward({make({})}), std::invalid_argument);
  EXPECT_THROW(fn->Forward({make({2, 3})}), std::invalid_argument);
  fn->Apply({make({2, 6})});
  EXPECT_THROW(fn->Backward({make({3, 2})}), std::invalid_argument);
}

TEST_P(AutogradElementwiseBackwardTest, SwiGLUReusesOnlyPrivateSavedInputs) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Fill", "AddScalarForward", "AddScalarBackward",
                          "SwiGLUForward", "SwiGLUBackward",
                          test::Writes("SwiGLUBackwardInPlace", 0)});
  enum class Owner { kPrivate, kCaller, kAlias, kPostHook, kForced };
  for (auto owner : {Owner::kPrivate, Owner::kCaller, Owner::kAlias,
                     Owner::kPostHook, Owner::kForced}) {
    SCOPED_TRACE(static_cast<int>(owner));
    LayoutConfigGuard guard(owner == Owner::kForced, false);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 8},
                                      DataType::kFLOAT32, device);
    x->Fill(0.5f);
    x->RequiresGrad();
    auto packed = x->Add(0.5f);
    auto storage = TensorAccess::WeakStorage(*packed);
    const auto version = packed->Version();
    bool observed = false;
    auto observe = packed->grad_fn()->RegisterBackwardPreHook(
        [&](autograd::Function *, const auto &grads) {
          observed = true;
          EXPECT_EQ(grads.at(0)->Storage() == storage.lock().get(),
                    owner == Owner::kPrivate);
        });
    auto fn = std::make_shared<autograd::SwiGLU>();
    auto output = fn->Apply({packed})[0];
    std::shared_ptr<HookHandle> post;
    if (owner == Owner::kPostHook)
      post = fn->RegisterBackwardPostHook(
          [&](autograd::Function *, const auto &, const auto &grads) {
            ASSERT_EQ(grads.size(), 1u);
            ASSERT_NE(storage.lock(), nullptr);
            EXPECT_EQ(storage.lock()->Version(), version);
          });
    std::shared_ptr<Tensor> retained;
    if (owner == Owner::kCaller) retained = packed;
    if (owner == Owner::kAlias) retained = packed->Detach();
    packed.reset();
    auto upstream =
        std::make_shared<Tensor>(output->Dims(), output->Dtype(), device);
    upstream->Fill(1);
    output->Backward(upstream);
    EXPECT_TRUE(observed);
    if (retained) {
      EXPECT_EQ(retained->Version(), version);
      test::ExpectTensorNear(retained, 1.f, 0.f);
    }
    const float s = 1.f / (1.f + std::exp(-1.f));
    std::vector<float> expected(16, s);
    for (int i = 0; i < 16; ++i)
      if (i % 8 < 4) expected[i] *= 2.f - s;
    test::ExpectTensorNear(x->grad(), expected, 1e-6f);
  }
}

TEST_P(AutogradElementwiseBackwardTest, SwiGLUAutocastBackward) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "SwiGLUForward", "SwiGLUBackward"},
                         DataType::kBFLOAT16);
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
  REQUIRE_LAYOUT_SUPPORT({"Fill", "MulForward", "MulBackward"},
                         DataType::kBFLOAT16);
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

INFINI_TRAIN_REGISTER_TEST(AutogradElementwiseBackwardTest);
