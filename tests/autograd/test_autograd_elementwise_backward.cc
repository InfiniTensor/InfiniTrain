#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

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
  for (std::size_t idx = 0; idx < input_values.size(); ++idx) {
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

TEST_P(AutogradElementwiseBackwardTest, SwiGLUPackedMatchesOffsetViews) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Checks the CUDA packed and scalar paths";
  }
  // 257 packs leave a partial block. Vary gate, up and gradient values
  // independently to detect row, column or half-row indexing mistakes.
  constexpr int64_t kHidden = 1028;
  constexpr int64_t kRows = 3;
  auto make = [device](int64_t width, DataType type, int64_t offset) {
    const int64_t count = kRows * width;
    std::vector<float> values(count + offset);
    for (int64_t i = 0; i < count; ++i) {
      values[i + offset] =
          static_cast<float>((i * 17 + width) % 97 - 48) / 13.0f;
    }
    auto flat = std::make_shared<Tensor>(values.data(),
                                         std::vector<int64_t>{count + offset},
                                         DataType::kFLOAT32, device);
    if (type == DataType::kBFLOAT16) {
      flat = std::make_shared<Tensor>(flat->To(type));
    }
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    return flat->Narrow(0, offset, count)->View({kRows, width});
  };
  auto same = [device](const std::shared_ptr<Tensor> &a,
                       const std::shared_ptr<Tensor> &b) {
    ASSERT_EQ(a->Dims(), b->Dims());
    ASSERT_EQ(a->Dtype(), b->Dtype());
    auto lhs = a->To(Device());
    auto rhs = b->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    EXPECT_EQ(std::memcmp(lhs.DataPtr(), rhs.DataPtr(), lhs.SizeInBytes()), 0);
  };
  for (auto input_type : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (auto grad_type : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      const auto x = make(2 * kHidden, input_type, 0);
      const auto dy = make(kHidden, grad_type, 0);
      const auto x_offset = make(2 * kHidden, input_type, 1);
      const auto dy_offset = make(kHidden, grad_type, 1);
      ASSERT_EQ(x_offset->StorageOffset(), 1u);
      ASSERT_EQ(dy_offset->StorageOffset(), 1u);
      auto packed = std::make_shared<autograd::SwiGLU>();
      auto scalar = std::make_shared<autograd::SwiGLU>();
      same(packed->Apply({x}).at(0), scalar->Apply({x_offset}).at(0));
      auto grad = packed->Backward({dy}).at(0);
      EXPECT_EQ(grad->Dtype(), PromoteDataTypes(input_type, grad_type));
      same(grad, scalar->Backward({dy}).at(0));
      auto offset_grad = std::make_shared<autograd::SwiGLU>();
      offset_grad->Apply({x});
      same(grad, offset_grad->Backward({dy_offset}).at(0));
    }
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

TEST_P(AutogradElementwiseBackwardTest, MixedResidualAddMatchesPromotion) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA FP32 and BF16 residual addition";
  }
  auto &feedback = utils::StrideFeedback::Instance();
  struct Restore {
    utils::StrideFeedback &fb;
    utils::StrideFallbackMode mode;
    std::unordered_set<std::string> ops;
    bool enabled;
    ~Restore() {
      fb.SetFallbackMode(mode);
      fb.SetFallbackOps(std::move(ops));
      fb.SetEnabled(enabled);
    }
  } restore{feedback, feedback.fallback_mode(), feedback.fallback_ops(),
            feedback.enabled()};
  feedback.SetFallbackMode(utils::StrideFallbackMode::kNone);
  feedback.SetEnabled(true);

  constexpr int64_t count = 1027;
  std::vector<float> data(count + 8);
  for (int64_t i = 0; i < count + 8; ++i) {
    data[i] = static_cast<float>(i % 509 - 257) / 31.0f;
  }
  auto base = std::make_shared<Tensor>(
      data.data(), std::vector<int64_t>{count + 8}, DataType::kFLOAT32, device);
  auto packed = std::make_shared<Tensor>(base->To(DataType::kBFLOAT16));
  auto dy = base->Narrow(0, 0, count);
  using Ptr = std::shared_ptr<Tensor>;
  auto run = [&](const Ptr &left, const Ptr &right,
                 std::unordered_set<std::string> disabled) {
    feedback.SetFallbackOps(std::move(disabled));
    feedback.ResetStats();
    auto add = std::make_shared<autograd::Add>();
    auto sum = add->Apply({left->Detach()->RequiresGrad(),
                           right->Detach()->RequiresGrad()})
                   .at(0);
    auto grads = add->Backward({dy});
    return std::vector<Ptr>{sum, grads.at(0), grads.at(1)};
  };
  auto used_mixed = [&] {
    const auto events = feedback.SnapshotRecords();
    return std::any_of(events.begin(), events.end(), [](const auto &e) {
      return e.op_type == "AddFunction" && e.reason == "mixed_residual_add";
    });
  };
  // Aligned vector loads with a three-element tail, then misaligned slices.
  for (int64_t offset : {4, 1}) {
    auto x = base->Narrow(0, offset, count);
    auto y = packed->Narrow(0, 2 * offset, count);
    for (bool reverse : {false, true}) {
      const auto &a = reverse ? y : x;
      const auto &b = reverse ? x : y;
      const auto expected =
          run(a, b, {reverse ? "AddFunction" : "MixedResidualAdd"});
      EXPECT_FALSE(used_mixed());
      const auto actual = run(a, b, {});
      EXPECT_TRUE(used_mixed());
      for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE(actual[i] && expected[i]);
        ASSERT_EQ(actual[i]->Dtype(), DataType::kFLOAT32);
        ASSERT_EQ(expected[i]->Dtype(), DataType::kFLOAT32);
        ASSERT_EQ(actual[i]->Dims(), dy->Dims());
        ASSERT_EQ(expected[i]->Dims(), dy->Dims());
        const auto got = actual[i]->To(Device());
        const auto want = expected[i]->To(Device());
        core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
        ASSERT_EQ(
            std::memcmp(got.DataPtr(), want.DataPtr(), count * sizeof(float)),
            0)
            << "offset=" << offset << ", reverse=" << reverse
            << ", index=" << i;
      }
    }
  }
}

TEST_P(AutogradElementwiseBackwardTest, BroadcastBiasGradientInRowOrder) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Checks the CUDA reduction order";
  }
  // Both aligned and odd widths must reduce the same way across CUDA blocks.
  for (const int64_t width : {128, 129}) {
    const std::vector<int64_t> dims{4, 64, width};
    std::vector<float> values(256 * width);
    std::vector<float> sums(width, 0.0f);
    for (int64_t i = 0; i < 256 * width; ++i) {
      values[i] = static_cast<float>((i * 17) % 31 - 13) / 23.0f;
      sums[i % width] += values[i];
    }
    auto a =
        std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice(), true);
    auto b = std::make_shared<Tensor>(std::vector<int64_t>{width},
                                      DataType::kFLOAT32, GetDevice(), true);
    a->Fill(0.0f);
    b->Fill(0.0f);
    auto grad = std::make_shared<Tensor>(values.data(), dims,
                                         DataType::kFLOAT32, GetDevice());
    for (int repeat = 0; repeat < 3; ++repeat) {
      auto add = std::make_shared<autograd::Add>();
      auto output = add->Apply({a, b});
      auto gradients = add->Backward({grad});
      ASSERT_EQ(gradients.size(), 2);
      test::ExpectTensorNear(gradients[0], values, 0.0f);
      test::ExpectTensorNear(gradients[1], sums, 0.0f);
    }
  }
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
  if (GetDevice().type() == Device::DeviceType::kCUDA) {
    test::ExpectTensorNear(
        std::make_shared<Tensor>(grad_inputs[1]->To(DataType::kFLOAT32)),
        1024.0f, 0.0f);
  }
}

TEST_P(AutogradElementwiseBackwardTest, BFloat16RowScaleAccumulatesInFloat) {
  if (GetDevice().type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Checks the CUDA reduction order";
  }
  for (const int64_t rows : {1, 3}) {
    const std::vector<int64_t> dims{rows, 1040};
    auto a =
        std::make_shared<Tensor>(dims, DataType::kBFLOAT16, GetDevice(), true);
    auto b = std::make_shared<Tensor>(std::vector<int64_t>{rows, 1},
                                      DataType::kBFLOAT16, GetDevice(), true);
    a->Fill(1.0f);
    b->Fill(2.0f);
    std::vector<float> values(rows * 1040, 1.0f);
    for (int64_t row = 0; row < rows; ++row) {
      // A large first term makes early BF16 rounding lose small contributions.
      values[row * 1040] = 4096.0f * static_cast<float>(row + 1);
    }
    auto fp32 = std::make_shared<Tensor>(values.data(), dims,
                                         DataType::kFLOAT32, GetDevice());
    auto grad = std::make_shared<Tensor>(fp32->To(DataType::kBFLOAT16));
    auto mul = std::make_shared<autograd::Mul>();
    auto output = mul->Apply({a, b});
    auto gradients = mul->Backward({grad});
    ASSERT_EQ(gradients.size(), 2);
    // 4096, 8192 or 12288 plus 1039, rounded to BF16 only once.
    std::vector<float> expected{5120.0f, 9216.0f, 13312.0f};
    expected.resize(rows);
    test::ExpectTensorNear(
        std::make_shared<Tensor>(gradients[1]->To(DataType::kFLOAT32)),
        expected, 0.0f);
  }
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
