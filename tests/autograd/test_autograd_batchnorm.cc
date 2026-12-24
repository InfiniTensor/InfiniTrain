#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {
std::shared_ptr<Tensor> MakeTensor(const std::vector<int64_t> &dims,
                                   const std::vector<float> &values,
                                   bool requires_grad = true) {
  auto tensor = std::make_shared<Tensor>(values.data(), dims,
                                         DataType::kFLOAT32, Device());
  if (requires_grad) {
    tensor->RequiresGrad();
  }
  return tensor;
}

std::vector<std::shared_ptr<Tensor>> MakeFiveSlotInputs(
    const std::shared_ptr<Tensor> &input, bool affine,
    const std::shared_ptr<Tensor> &weight, const std::shared_ptr<Tensor> &bias,
    const std::shared_ptr<Tensor> &running_mean,
    const std::shared_ptr<Tensor> &running_var) {
  // Disabled entries keep their slot as nullptr; the vector never shrinks.
  return {input, affine ? weight : nullptr, affine ? bias : nullptr,
          running_mean, running_var};
}
}  // namespace

class AutogradBatchNorm2dTest : public test::InfiniTrainTest {};

TEST_P(AutogradBatchNorm2dTest, FiveSlotForwardAndBackwardContract) {
  ONLY_CPU();  // CUDA BatchNorm2d kernels are not implemented yet.

  const std::vector<int64_t> dims{2, 2, 1, 2};
  const std::vector<float> values{1.0f,  3.0f, 2.0f, 4.0f,
                                  -1.0f, 0.0f, 2.0f, 5.0f};

  for (bool affine : {true, false}) {
    for (bool track_running_stats : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "affine=" << affine
                   << " track_running_stats=" << track_running_stats);
      auto input = MakeTensor(dims, values);
      auto weight = MakeTensor({2}, {2.0f, 0.5f});
      auto bias = MakeTensor({2}, {0.5f, -1.0f});
      auto running_mean = MakeTensor({2}, {0.0f, 0.0f}, false);
      auto running_var = MakeTensor({2}, {1.0f, 1.0f}, false);

      auto fn = std::make_shared<autograd::BatchNorm2d>(1e-5f, 0.1f,
                                                        /*training=*/true);
      auto outputs = fn->Apply(
          MakeFiveSlotInputs(input, affine, weight, bias,
                             track_running_stats ? running_mean : nullptr,
                             track_running_stats ? running_var : nullptr));

      ASSERT_EQ(outputs.size(), 3);
      EXPECT_EQ(outputs[0]->Dims(), dims);
      EXPECT_TRUE(outputs[0]->requires_grad());
      EXPECT_FALSE(outputs[1]->requires_grad());
      EXPECT_EQ(outputs[1]->grad_fn(), nullptr);
      EXPECT_FALSE(outputs[2]->requires_grad());
      EXPECT_EQ(outputs[2]->grad_fn(), nullptr);

      // The engine wires one edge per input slot and therefore demands one
      // gradient per slot, including the two buffer slots.
      auto grad_output = MakeTensor(dims, std::vector<float>(8, 1.0f), false);
      auto grad_inputs = fn->Backward({grad_output, nullptr, nullptr});
      ASSERT_EQ(grad_inputs.size(), 5u);
      EXPECT_NE(grad_inputs[0], nullptr);
      EXPECT_EQ(grad_inputs[3], nullptr);
      EXPECT_EQ(grad_inputs[4], nullptr);
      if (affine) {
        EXPECT_NE(grad_inputs[1], nullptr);
        EXPECT_NE(grad_inputs[2], nullptr);
      } else {
        EXPECT_EQ(grad_inputs[1], nullptr);
        EXPECT_EQ(grad_inputs[2], nullptr);
      }
    }
  }
}

TEST_P(AutogradBatchNorm2dTest, TrainingMatchesPyTorchStatistics) {
  ONLY_CPU();

  // N = 2, C = 1, H = W = 1, but two spatial elements per sample:
  // mean = 2.5, biased variance = 1.25.
  auto input = MakeTensor({2, 1, 1, 2}, {1.0f, 3.0f, 2.0f, 4.0f});
  auto weight = MakeTensor({1}, {2.0f});
  auto bias = MakeTensor({1}, {0.5f});
  auto running_mean = MakeTensor({1}, {0.0f}, false);
  auto running_var = MakeTensor({1}, {1.0f}, false);

  auto fn = std::make_shared<autograd::BatchNorm2d>(0.0f, 0.1f,
                                                    /*training=*/true);
  auto outputs = fn->Apply(
      MakeFiveSlotInputs(input, true, weight, bias, running_mean, running_var));

  const float invstd = 1.0f / std::sqrt(1.25f);
  test::ExpectTensorNear(outputs[0],
                         {2.0f * (1.0f - 2.5f) * invstd + 0.5f,
                          2.0f * (3.0f - 2.5f) * invstd + 0.5f,
                          2.0f * (2.0f - 2.5f) * invstd + 0.5f,
                          2.0f * (4.0f - 2.5f) * invstd + 0.5f},
                         1e-5f);
  test::ExpectTensorNear(outputs[1], {2.5f}, 1e-5f);
  test::ExpectTensorNear(outputs[2], {invstd}, 1e-5f);

  // running = 0.9 * initial + 0.1 * statistic; the variance statistic is the
  // unbiased one (4 / 3) and running_var starts at 1.
  const float unbiased = 1.25f * 4.0f / 3.0f;
  test::ExpectTensorNear(running_mean, {0.25f}, 1e-5f);
  test::ExpectTensorNear(running_var, {0.9f + 0.1f * unbiased}, 1e-5f);

  // With a constant weight and unit upstream gradient the per-channel
  // gradients must vanish: sum(grad_input) = 0, grad_bias = count,
  // grad_weight = sum((x - mean) / std) = 0.
  auto grad_output =
      MakeTensor({2, 1, 1, 2}, std::vector<float>(4, 1.0f), false);
  auto grad_inputs = fn->Backward({grad_output, nullptr, nullptr});
  float sum = 0.0f;
  for (int64_t i = 0; i < grad_inputs[0]->NumElements(); ++i) {
    sum += static_cast<const float *>(grad_inputs[0]->DataPtr())[i];
  }
  EXPECT_NEAR(sum, 0.0f, 1e-5f);
  test::ExpectTensorNear(grad_inputs[1], {0.0f}, 1e-4f);
  test::ExpectTensorNear(grad_inputs[2], {4.0f}, 1e-5f);
}

TEST_P(AutogradBatchNorm2dTest, EvalUsesRunningStatistics) {
  ONLY_CPU();

  auto input = MakeTensor({2, 1, 1, 2}, {1.0f, 3.0f, 2.0f, 4.0f});
  auto weight = MakeTensor({1}, {2.0f});
  auto bias = MakeTensor({1}, {0.5f});
  auto running_mean = MakeTensor({1}, {1.0f}, false);
  auto running_var = MakeTensor({1}, {4.0f}, false);

  auto fn = std::make_shared<autograd::BatchNorm2d>(0.0f, 0.1f,
                                                    /*training=*/false);
  auto outputs = fn->Apply(
      MakeFiveSlotInputs(input, true, weight, bias, running_mean, running_var));

  // y = 2 * (x - 1) / 2 + 0.5 = x - 0.5
  test::ExpectTensorNear(outputs[0], {0.5f, 2.5f, 1.5f, 3.5f}, 1e-5f);
  // Evaluation must not touch the running statistics.
  test::ExpectTensorNear(running_mean, {1.0f}, 1e-6f);
  test::ExpectTensorNear(running_var, {4.0f}, 1e-6f);

  auto grad_output =
      MakeTensor({2, 1, 1, 2}, std::vector<float>(4, 1.0f), false);
  auto grad_inputs = fn->Backward({grad_output, nullptr, nullptr});
  // dL/dx = weight * invstd = 2 * 0.5 = 1.
  test::ExpectTensorNear(grad_inputs[0], std::vector<float>(4, 1.0f), 1e-5f);
  // dL/dweight = sum(grad * (x - mean) / std) = 0 + 1 + 0.5 + 1.5 = 3.
  test::ExpectTensorNear(grad_inputs[1], {3.0f}, 1e-5f);
  test::ExpectTensorNear(grad_inputs[2], {4.0f}, 1e-5f);
}

TEST_P(AutogradBatchNorm2dTest, LargeBatchKeepsChannelStatisticsIndependent) {
  ONLY_CPU();
  constexpr int64_t batch = 8;
  constexpr int64_t channels = 32;
  constexpr int64_t area = 16 * 8;
  const std::vector<int64_t> shape{batch, channels, 16, 8};
  std::vector<float> values(batch * channels * area);
  std::vector<float> reference(values.size());
  std::vector<float> means(channels);
  for (int64_t n = 0; n < batch; ++n) {
    for (int64_t c = 0; c < channels; ++c) {
      means[c] = static_cast<float>(c);
      for (int64_t i = 0; i < area; ++i) {
        const auto index = (n * channels + c) * area + i;
        reference[index] = (i % 2 == 0) ? -1.0f : 1.0f;
        values[index] = means[c] + reference[index];
      }
    }
  }
  auto input = MakeTensor(shape, values);
  auto weight = MakeTensor({channels}, std::vector<float>(channels, 1.0f));
  auto bias = MakeTensor({channels}, std::vector<float>(channels, 0.0f));
  auto fn = std::make_shared<autograd::BatchNorm2d>(0.0f, 0.1f, true);
  auto outputs = fn->Apply({input, weight, bias, nullptr, nullptr});
  test::ExpectTensorNear(outputs[0], reference, 0.0f);
  test::ExpectTensorNear(outputs[1], means, 0.0f);
  test::ExpectTensorNear(outputs[2], std::vector<float>(channels, 1.0f), 0.0f);
  auto grad = MakeTensor(shape, std::vector<float>(values.size(), 0.5f), false);
  auto grads = fn->Backward({grad, nullptr, nullptr});
  test::ExpectTensorNear(grads[0], 0.0f, 0.0f);
  test::ExpectTensorNear(grads[1], 0.0f, 0.0f);
  test::ExpectTensorNear(grads[2], static_cast<float>(batch * area) / 2, 0.0f);
}

INFINI_TRAIN_REGISTER_TEST(AutogradBatchNorm2dTest);
