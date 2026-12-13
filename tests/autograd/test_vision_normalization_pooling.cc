#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/convolution.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class VisionLayersTest : public test::InfiniTrainTest {};

namespace {
void ExpectSameTensor(const std::shared_ptr<Tensor> &actual,
                      const std::shared_ptr<Tensor> &expected,
                      float tolerance) {
  ASSERT_NE(actual, nullptr);
  ASSERT_NE(expected, nullptr);
  ASSERT_EQ(actual->Dims(), expected->Dims());
  const auto actual_host = actual->To(DataType::kFLOAT32).To(Device());
  const auto expected_host = expected->To(DataType::kFLOAT32).To(Device());
  const auto *actual_values = static_cast<const float *>(actual_host.DataPtr());
  const auto *expected_values =
      static_cast<const float *>(expected_host.DataPtr());
  for (int64_t index = 0; index < actual_host.NumElements(); ++index) {
    EXPECT_NEAR(actual_values[index], expected_values[index], tolerance)
        << "flat index " << index;
  }
}
}  // namespace

TEST_P(VisionLayersTest, BatchNormTrainingMatchesIndependentGradientFormula) {
  const std::vector<float> values{1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> gradients{1, -2, 3, -4, 2, 1, -1, 3};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 2, 2, 2},
                               DataType::kFLOAT32, GetDevice())
          ->RequiresGrad();
  nn::BatchNorm2d layer(2, 1e-5f, 0.1f, true, true, GetDevice());
  layer.parameter("weight")->Fill(2.0f);
  layer.parameter("bias")->Fill(0.25f);
  auto output = layer({input})[0];
  output->Backward(std::make_shared<Tensor>(gradients.data(), input->Dims(),
                                            DataType::kFLOAT32, GetDevice()));
  std::vector<float> expected_output(8), expected_dx(8), expected_dw(2),
      expected_db(2);
  const double inverse_std = 1.0 / std::sqrt(1.25 + 1e-5);
  for (int channel = 0; channel < 2; ++channel) {
    double sum_grad = 0, sum_grad_normalized = 0;
    for (int index = 0; index < 4; ++index) {
      const int offset = channel * 4 + index;
      const double normalized =
          (values[offset] - (2.5 + channel * 4)) * inverse_std;
      expected_output[offset] = normalized * 2 + 0.25;
      sum_grad += gradients[offset];
      sum_grad_normalized += gradients[offset] * normalized;
    }
    expected_dw[channel] = sum_grad_normalized;
    expected_db[channel] = sum_grad;
    for (int index = 0; index < 4; ++index) {
      const int offset = channel * 4 + index;
      const double normalized =
          (values[offset] - (2.5 + channel * 4)) * inverse_std;
      expected_dx[offset] = 2 * inverse_std *
                            (gradients[offset] - sum_grad / 4 -
                             normalized * sum_grad_normalized / 4);
    }
  }
  test::ExpectTensorNear(output, expected_output, 2e-6f);
  test::ExpectTensorNear(input->grad(), expected_dx, 2e-6f);
  test::ExpectTensorNear(layer.parameter("weight")->grad(), expected_dw, 2e-6f);
  test::ExpectTensorNear(layer.parameter("bias")->grad(), expected_db, 2e-6f);
  const auto state = layer.StateDict();
  test::ExpectTensorNear(state.at("running_mean"), {0.25f, 0.65f}, 1e-6f);
  test::ExpectTensorNear(state.at("running_var"), 1.0666667f, 1e-6f);
  EXPECT_FALSE(state.at("running_mean")->requires_grad());
  EXPECT_FALSE(state.at("running_var")->requires_grad());
  const auto counter = state.at("num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(counter.DataPtr()), 1);
}

TEST_P(VisionLayersTest,
       BatchNormEvaluationPreservesStatsAndSupportsSingleton) {
  auto layer = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, true, true,
                                                 GetDevice());
  auto network = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{layer});
  network->Eval();
  EXPECT_FALSE(network->is_training());
  EXPECT_FALSE(layer->is_training());
  const auto state = layer->StateDict();
  state.at("running_mean")->Fill(2.0f);
  state.at("running_var")->Fill(4.0f);
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 1, 1},
                                        DataType::kFLOAT32, GetDevice())
                   ->RequiresGrad();
  input->Fill(4.0f);
  auto output = (*network)({input})[0];
  auto grad =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  output->Backward(grad);
  test::ExpectTensorNear(output, 2.0f / std::sqrt(4.0f + 1e-5f), 1e-6f);
  test::ExpectTensorNear(input->grad(), 1.0f / std::sqrt(4.0f + 1e-5f), 1e-6f);
  test::ExpectTensorFloatEqual(state.at("running_mean"), 2.0f);
  test::ExpectTensorFloatEqual(state.at("running_var"), 4.0f);
  network->Train();
  EXPECT_TRUE(layer->is_training());
  network->To(DataType::kFLOAT32);
  EXPECT_EQ(layer->StateDict().at("num_batches_tracked")->Dtype(),
            DataType::kINT64);
}

TEST_P(VisionLayersTest, BatchNormReducesAcrossBatchWithoutMixingChannels) {
  const std::vector<float> values{1, 2, 5, 6, 3, 4, 7, 8};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 2, 1, 2},
                               DataType::kFLOAT32, GetDevice());
  nn::BatchNorm2d layer(2, 1e-5f, 0.1f, false, true, GetDevice());
  const float scale = 1.0f / std::sqrt(1.25f + 1e-5f);
  test::ExpectTensorNear(
      layer({input})[0],
      {-1.5f * scale, -0.5f * scale, -1.5f * scale, -0.5f * scale, 0.5f * scale,
       1.5f * scale, 0.5f * scale, 1.5f * scale},
      1e-6f);
  test::ExpectTensorNear(layer.StateDict().at("running_mean"), {0.25f, 0.65f},
                         1e-6f);
  test::ExpectTensorNear(layer.StateDict().at("running_var"), 1.0666667f,
                         1e-6f);
}

TEST_P(VisionLayersTest, CumulativeBatchNormResumesCounterFromStateDict) {
  nn::BatchNorm2d original(1, 1e-5f, std::nullopt, false, true, GetDevice());
  auto first = std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 2, 2},
                                        DataType::kFLOAT32, GetDevice());
  first->Fill(2.0f);
  original({first});
  nn::BatchNorm2d resumed(1, 1e-5f, std::nullopt, false, true, GetDevice());
  resumed.LoadStateDict(original.StateDict());
  first->Fill(6.0f);
  resumed({first});
  test::ExpectTensorFloatEqual(resumed.StateDict().at("running_mean"), 4.0f);
  test::ExpectTensorFloatEqual(resumed.StateDict().at("running_var"), 0.0f);
  const auto counter =
      resumed.StateDict().at("num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(counter.DataPtr()), 2);
}

TEST_P(VisionLayersTest, StatelessBatchNormUsesBatchStatsInEvaluation) {
  nn::BatchNorm2d layer(1, 1e-5f, 0.1f, false, false, GetDevice());
  layer.Eval();
  const std::vector<float> values{1, 3};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 1, 1, 2},
                               DataType::kFLOAT32, GetDevice());
  const float value = 1.0f / std::sqrt(1.0f + 1e-5f);
  test::ExpectTensorNear(layer({input})[0], {-value, value}, 1e-6f);
  EXPECT_TRUE(layer.StateDict().empty());
}

TEST_P(VisionLayersTest, MaxPoolOverlapsAccumulateAndTiesChooseFirst) {
  for (const auto values : {std::vector<float>{1, 2, 3, 4, 10, 6, 7, 8, 9},
                            std::vector<float>(9, 1.0f)}) {
    auto input = std::make_shared<Tensor>(values.data(),
                                          std::vector<int64_t>{1, 1, 3, 3},
                                          DataType::kFLOAT32, GetDevice())
                     ->RequiresGrad();
    nn::MaxPool2d layer(2, 1);
    auto output = layer({input})[0];
    EXPECT_EQ(output->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
    auto gradient = std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32,
                                             GetDevice());
    gradient->Fill(1.0f);
    output->Backward(gradient);
    const bool tied = values[0] == values[4];
    test::ExpectTensorFloatEqual(output, tied ? 1.0f : 10.0f);
    test::ExpectTensorFloatEqual(
        input->grad(), tied ? std::vector<float>{1, 1, 0, 1, 1, 0, 0, 0, 0}
                            : std::vector<float>{0, 0, 0, 0, 4, 0, 0, 0, 0});
  }
}

TEST_P(VisionLayersTest, MaxPoolPaddingPreservesNegativeValues) {
  const std::vector<float> values{-4, -3, -2, -1};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 1, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  nn::MaxPool2d layer(3, 1, 1);
  test::ExpectTensorFloatEqual(layer({input})[0], -1.0f);
}

TEST_P(VisionLayersTest,
       AdaptiveAverageNondivisibleWindowsAccumulateGradients) {
  const std::vector<float> values{1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 1, 3, 3},
                               DataType::kFLOAT32, GetDevice())
          ->RequiresGrad();
  nn::AdaptiveAvgPool2d layer(2);
  auto output = layer({input})[0];
  test::ExpectTensorFloatEqual(output, {3, 4, 6, 7});
  auto gradient =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(1.0f);
  output->Backward(gradient);
  test::ExpectTensorFloatEqual(input->grad(), {0.25f, 0.5f, 0.25f, 0.5f, 1.0f,
                                               0.5f, 0.25f, 0.5f, 0.25f});
}

TEST_P(VisionLayersTest, MaxPoolTransposedInputPreservesForwardAndGradient) {
  const std::vector<float> base_values{1, 7, 2, 5, 4, 0, 8, 3, 6, 9, 2, 1};
  std::vector<float> transposed_values(12);
  for (int64_t height = 0; height < 3; ++height) {
    for (int64_t width = 0; width < 4; ++width) {
      transposed_values[width * 3 + height] = base_values[height * 4 + width];
    }
  }
  auto base = std::make_shared<Tensor>(base_values.data(),
                                       std::vector<int64_t>{1, 1, 3, 4},
                                       DataType::kFLOAT32, GetDevice())
                  ->RequiresGrad();
  auto input = base->Transpose(2, 3);
  auto reference = std::make_shared<Tensor>(transposed_values.data(),
                                            std::vector<int64_t>{1, 1, 4, 3},
                                            DataType::kFLOAT32, GetDevice())
                       ->RequiresGrad();
  nn::MaxPool2d layer(2, 1);
  auto output = layer({input})[0];
  auto reference_output = layer({reference})[0];
  ExpectSameTensor(output, reference_output, 0.0f);
  auto gradient =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(1.0f);
  output->Backward(gradient);
  reference_output->Backward(gradient);
  const auto reference_grad_host = reference->grad()->To(Device());
  const auto *reference_gradient =
      static_cast<const float *>(reference_grad_host.DataPtr());
  std::vector<float> expected_base_gradient(12);
  for (int64_t height = 0; height < 3; ++height) {
    for (int64_t width = 0; width < 4; ++width) {
      expected_base_gradient[height * 4 + width] =
          reference_gradient[width * 3 + height];
    }
  }
  test::ExpectTensorNear(base->grad(), expected_base_gradient, 0.0f);
}

TEST_P(VisionLayersTest,
       AdaptiveAveragePoolTransposedInputPreservesForwardAndGradient) {
  const std::vector<float> base_values{1, 7, 2, 5, 4, 0, 8, 3, 6, 9, 2, 1};
  std::vector<float> transposed_values(12);
  for (int64_t height = 0; height < 3; ++height) {
    for (int64_t width = 0; width < 4; ++width) {
      transposed_values[width * 3 + height] = base_values[height * 4 + width];
    }
  }
  auto base = std::make_shared<Tensor>(base_values.data(),
                                       std::vector<int64_t>{1, 1, 3, 4},
                                       DataType::kFLOAT32, GetDevice())
                  ->RequiresGrad();
  auto input = base->Transpose(2, 3);
  auto reference = std::make_shared<Tensor>(transposed_values.data(),
                                            std::vector<int64_t>{1, 1, 4, 3},
                                            DataType::kFLOAT32, GetDevice())
                       ->RequiresGrad();
  nn::AdaptiveAvgPool2d layer(2);
  auto output = layer({input})[0];
  auto reference_output = layer({reference})[0];
  ExpectSameTensor(output, reference_output, 1e-6f);
  auto gradient =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(1.0f);
  output->Backward(gradient);
  reference_output->Backward(gradient);
  const auto reference_grad_host = reference->grad()->To(Device());
  const auto *reference_gradient =
      static_cast<const float *>(reference_grad_host.DataPtr());
  std::vector<float> expected_base_gradient(12);
  for (int64_t height = 0; height < 3; ++height) {
    for (int64_t width = 0; width < 4; ++width) {
      expected_base_gradient[height * 4 + width] =
          reference_gradient[width * 3 + height];
    }
  }
  test::ExpectTensorNear(base->grad(), expected_base_gradient, 1e-6f);
}

TEST_P(VisionLayersTest,
       ConvolutionNormalizationActivationAndPoolingTrainTogether) {
  auto network =
      std::make_shared<nn::Sequential>(std::vector<std::shared_ptr<nn::Module>>{
          std::make_shared<nn::Conv2d>(2, 4, 3, 1, 1, 1, false, GetDevice()),
          std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true, true,
                                            GetDevice()),
          std::make_shared<nn::ReLU6>(), std::make_shared<nn::MaxPool2d>(2),
          std::make_shared<nn::AdaptiveAvgPool2d>(1)});
  std::vector<float> values(2 * 2 * 4 * 4);
  for (int index = 0; index < values.size(); ++index) {
    values[index] = std::sin(static_cast<float>(index));
  }
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 2, 4, 4},
                               DataType::kFLOAT32, GetDevice());
  optimizers::SGD optimizer(network->Parameters(), 0.1f);
  for (int step = 0; step < 2; ++step) {
    optimizer.ZeroGrad();
    auto output = (*network)({input})[0];
    EXPECT_EQ(output->Dims(), (std::vector<int64_t>{2, 4, 1, 1}));
    auto loss = output->Pow(2.0f)->Mean(0)->Mean(0)->Mean(0)->Mean(0);
    loss->Backward();
    for (const auto &parameter : network->Parameters()) {
      ASSERT_NE(parameter->grad(), nullptr);
      const auto gradient = parameter->grad()->To(Device());
      const auto *data = static_cast<const float *>(gradient.DataPtr());
      for (int64_t index = 0; index < gradient.NumElements(); ++index) {
        EXPECT_TRUE(std::isfinite(data[index]));
      }
    }
    optimizer.Step();
  }
}

#ifdef USE_CUDA
namespace {
void ExpectVisionTensorNear(const std::shared_ptr<Tensor> &actual,
                            const std::shared_ptr<Tensor> &reference,
                            float absolute_error, float relative_error) {
  ASSERT_NE(actual, nullptr);
  ASSERT_NE(reference, nullptr);
  ASSERT_EQ(actual->Dims(), reference->Dims());
  const auto actual_host = actual->To(DataType::kFLOAT32).To(Device());
  const auto reference_host = reference->To(DataType::kFLOAT32).To(Device());
  const auto *values = static_cast<const float *>(actual_host.DataPtr());
  const auto *expected = static_cast<const float *>(reference_host.DataPtr());
  for (int64_t index = 0; index < actual_host.NumElements(); ++index) {
    EXPECT_NEAR(values[index], expected[index],
                absolute_error + relative_error * std::abs(expected[index]))
        << "flat index " << index;
  }
}
}  // namespace

TEST_P(VisionLayersTest, CudaBfloat16BatchNormPreservesFp32AffineAndBuffers) {
  SKIP_CPU();
  const std::vector<float> values{1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> gradients{1, -2, 3, -4, 2, 1, -1, 3};
  for (const bool training : {true, false}) {
    SCOPED_TRACE(training);
    auto reference_input = std::make_shared<Tensor>(
                               values.data(), std::vector<int64_t>{1, 2, 2, 2},
                               DataType::kFLOAT32, GetDevice())
                               ->RequiresGrad();
    auto input =
        std::make_shared<Tensor>(reference_input->To(DataType::kBFLOAT16));
    nn::BatchNorm2d reference(2, 1e-5f, 0.1f, true, true, GetDevice());
    nn::BatchNorm2d layer(2, 1e-5f, 0.1f, true, true, GetDevice());
    for (auto *module : {&reference, &layer}) {
      module->Train(training);
      module->parameter("weight")->Fill(1.5f);
      module->parameter("bias")->Fill(0.25f);
      module->StateDict().at("running_mean")->Fill(0.5f);
      module->StateDict().at("running_var")->Fill(1.25f);
    }
    auto reference_output = reference({reference_input})[0];
    auto output = layer({input})[0];
    ASSERT_EQ(output->Dtype(), DataType::kBFLOAT16);
    auto gradient = std::make_shared<Tensor>(gradients.data(), input->Dims(),
                                             DataType::kFLOAT32, GetDevice());
    reference_output->Backward(gradient);
    output->Backward(
        std::make_shared<Tensor>(gradient->To(DataType::kBFLOAT16)));
    ASSERT_NE(input->grad(), nullptr);
    EXPECT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
    ExpectVisionTensorNear(output, reference_output, 0.01f, 0.01f);
    ExpectVisionTensorNear(input->grad(), reference_input->grad(), 0.01f,
                           0.01f);
    for (const auto *name : {"weight", "bias"}) {
      ASSERT_NE(layer.parameter(name)->grad(), nullptr);
      EXPECT_EQ(layer.parameter(name)->Dtype(), DataType::kFLOAT32);
      EXPECT_EQ(layer.parameter(name)->grad()->Dtype(), DataType::kFLOAT32);
      ExpectVisionTensorNear(layer.parameter(name)->grad(),
                             reference.parameter(name)->grad(), 1e-5f, 1e-5f);
    }
    for (const auto *name : {"running_mean", "running_var"}) {
      const auto actual = layer.StateDict().at(name);
      EXPECT_EQ(actual->Dtype(), DataType::kFLOAT32);
      ExpectVisionTensorNear(actual, reference.StateDict().at(name), 1e-6f,
                             1e-6f);
    }
    EXPECT_EQ(layer.StateDict().at("num_batches_tracked")->Dtype(),
              DataType::kINT64);
  }
}

TEST_P(VisionLayersTest,
       CudaBfloat16MaxPoolMatchesFp32WithOverlapTiesAndPadding) {
  SKIP_CPU();
  const std::vector<float> values{-4, -2, -3, -1, -1, -6, -7, -8, -9};
  auto reference_input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{1, 1, 3, 3},
                               DataType::kFLOAT32, GetDevice())
          ->RequiresGrad();
  auto input =
      std::make_shared<Tensor>(reference_input->To(DataType::kBFLOAT16));
  nn::MaxPool2d layer(2, 1, 1);
  auto reference_output = layer({reference_input})[0];
  auto output = layer({input})[0];
  ASSERT_EQ(output->Dtype(), DataType::kBFLOAT16);
  auto gradient =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(0.5f);
  reference_output->Backward(gradient);
  output->Backward(std::make_shared<Tensor>(gradient->To(DataType::kBFLOAT16)));
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
  // Inputs and accumulated half-unit gradients are exactly representable.
  ExpectVisionTensorNear(output, reference_output, 0.0f, 0.0f);
  ExpectVisionTensorNear(input->grad(), reference_input->grad(), 0.0f, 0.0f);
}

TEST_P(VisionLayersTest,
       CudaBfloat16AdaptiveAveragePoolMatchesFp32WithOverlap) {
  SKIP_CPU();
  const std::vector<float> values{-3, -2, -1, 0, 1, 2,  3, 4,
                                  5,  6,  7,  8, 9, 10, 11};
  for (const int64_t output_size : {2, 4}) {
    SCOPED_TRACE(output_size);
    auto reference_input = std::make_shared<Tensor>(
                               values.data(), std::vector<int64_t>{1, 1, 3, 5},
                               DataType::kFLOAT32, GetDevice())
                               ->RequiresGrad();
    auto input =
        std::make_shared<Tensor>(reference_input->To(DataType::kBFLOAT16));
    nn::AdaptiveAvgPool2d layer(output_size);
    auto reference_output = layer({reference_input})[0];
    auto output = layer({input})[0];
    ASSERT_EQ(output->Dtype(), DataType::kBFLOAT16);
    auto gradient = std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32,
                                             GetDevice());
    gradient->Fill(0.5f);
    reference_output->Backward(gradient);
    output->Backward(
        std::make_shared<Tensor>(gradient->To(DataType::kBFLOAT16)));
    ASSERT_NE(input->grad(), nullptr);
    EXPECT_EQ(input->grad()->Dtype(), DataType::kBFLOAT16);
    ExpectVisionTensorNear(output, reference_output, 0.01f, 0.01f);
    ExpectVisionTensorNear(input->grad(), reference_input->grad(), 0.01f,
                           0.01f);
  }
}
#endif

INFINI_TRAIN_REGISTER_TEST(VisionLayersTest);
