#include <array>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/convolution.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/convolution.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

#ifdef USE_CUDA
#include <cmath>

#include "infini_train/include/autocast.h"
#include "infini_train/include/device.h"
#endif

using namespace infini_train;

namespace {
struct ConvCase {
  int64_t batch;
  int64_t channels;
  int64_t outputs;
  int64_t height;
  int64_t width;
  std::array<int64_t, 2> kernel;
  std::array<int64_t, 2> stride;
  std::array<int64_t, 2> padding;
  int64_t groups;
  bool bias;
};

std::vector<float> Values(int64_t count) {
  std::vector<float> values(count);
  for (int64_t index = 0; index < count; ++index) {
    values[index] = static_cast<float>(index % 9 - 4) / 8.0f;
  }
  return values;
}

// Independent direct cross-correlation oracle, including all three gradients.
std::array<std::vector<float>, 4> Reference(
    const ConvCase &s, const std::vector<float> &input,
    const std::vector<float> &weight, const std::vector<float> &bias,
    const std::vector<float> &gradient) {
  const int64_t oh =
      (s.height + 2 * s.padding[0] - s.kernel[0]) / s.stride[0] + 1;
  const int64_t ow =
      (s.width + 2 * s.padding[1] - s.kernel[1]) / s.stride[1] + 1;
  std::array<std::vector<float>, 4> result{
      std::vector<float>(gradient.size()), std::vector<float>(input.size()),
      std::vector<float>(weight.size()), std::vector<float>(s.outputs)};
  for (int64_t batch = 0; batch < s.batch; ++batch) {
    for (int64_t output = 0; output < s.outputs; ++output) {
      const int64_t group = output / (s.outputs / s.groups);
      for (int64_t h = 0; h < oh; ++h) {
        for (int64_t w = 0; w < ow; ++w) {
          const int64_t destination =
              ((batch * s.outputs + output) * oh + h) * ow + w;
          result[0][destination] = s.bias ? bias[output] : 0.0f;
          result[3][output] += gradient[destination];
          for (int64_t channel = 0; channel < s.channels / s.groups;
               ++channel) {
            for (int64_t kh = 0; kh < s.kernel[0]; ++kh) {
              for (int64_t kw = 0; kw < s.kernel[1]; ++kw) {
                const int64_t ih = h * s.stride[0] - s.padding[0] + kh;
                const int64_t iw = w * s.stride[1] - s.padding[1] + kw;
                if (ih < 0 || ih >= s.height || iw < 0 || iw >= s.width) {
                  continue;
                }
                const int64_t source =
                    ((batch * s.channels + group * (s.channels / s.groups) +
                      channel) *
                         s.height +
                     ih) *
                        s.width +
                    iw;
                const int64_t filter =
                    ((output * (s.channels / s.groups) + channel) *
                         s.kernel[0] +
                     kh) *
                        s.kernel[1] +
                    kw;
                result[0][destination] += input[source] * weight[filter];
                result[1][source] += gradient[destination] * weight[filter];
                result[2][filter] += gradient[destination] * input[source];
              }
            }
          }
        }
      }
    }
  }
  return result;
}
}  // namespace

class Conv2dTest : public test::InfiniTrainTest {};

TEST_P(Conv2dTest, ForwardAndBackwardCoverDenseGroupedDepthwiseAndRectangular) {
  const std::vector<ConvCase> cases{
      {2, 3, 4, 5, 7, {3, 3}, {1, 1}, {1, 1}, 1, true},
      {2, 4, 6, 5, 7, {3, 3}, {2, 2}, {1, 1}, 2, false},
      {2, 4, 8, 4, 6, {3, 3}, {1, 1}, {1, 1}, 4, true},
      {2, 4, 4, 5, 7, {3, 3}, {2, 2}, {1, 1}, 4, false},
      {1, 4, 3, 5, 7, {1, 1}, {1, 1}, {0, 0}, 1, false},
      {2, 2, 4, 5, 7, {2, 3}, {2, 1}, {0, 2}, 2, true},

      // ResNetStemConv2dBackward: exact ResNet stem geometry.
      {8, 3, 32, 32, 64, {3, 3}, {1, 1}, {1, 1}, 1, true},
      // MobileNetV2 depthwise Conv2dBackward geometries.
      {8, 32, 32, 16, 16, {3, 3}, {1, 1}, {1, 1}, 32, false},
      {8, 144, 144, 8, 8, {3, 3}, {1, 1}, {1, 1}, 144, false},
      {8, 960, 960, 1, 1, {3, 3}, {1, 1}, {1, 1}, 960, false},
  };
  for (const auto &s : cases) {
    SCOPED_TRACE(s.groups);
    const std::vector<int64_t> input_dims{s.batch, s.channels, s.height,
                                          s.width};
    const std::vector<int64_t> weight_dims{s.outputs, s.channels / s.groups,
                                           s.kernel[0], s.kernel[1]};
    const int64_t oh =
        (s.height + 2 * s.padding[0] - s.kernel[0]) / s.stride[0] + 1;
    const int64_t ow =
        (s.width + 2 * s.padding[1] - s.kernel[1]) / s.stride[1] + 1;
    const std::vector<int64_t> output_dims{s.batch, s.outputs, oh, ow};
    const auto input_values = Values(s.batch * s.channels * s.height * s.width);
    const auto weight_values =
        Values(s.outputs * (s.channels / s.groups) * s.kernel[0] * s.kernel[1]);
    const auto bias_values = Values(s.outputs);
    const auto grad_values = Values(s.batch * s.outputs * oh * ow);
    auto input = std::make_shared<Tensor>(input_values.data(), input_dims,
                                          DataType::kFLOAT32, GetDevice())
                     ->RequiresGrad();
    nn::Conv2d module(s.channels, s.outputs, s.kernel, s.stride, s.padding,
                      s.groups, s.bias, GetDevice());
    module.parameter("weight")->CopyFrom(
        Tensor(weight_values.data(), weight_dims, DataType::kFLOAT32));
    if (s.bias) {
      module.parameter("bias")->CopyFrom(
          Tensor(bias_values.data(), {s.outputs}, DataType::kFLOAT32));
    }
    auto output = module({input})[0];
    EXPECT_EQ(output->Dims(), output_dims);
    output->Backward(std::make_shared<Tensor>(grad_values.data(), output_dims,
                                              DataType::kFLOAT32, GetDevice()));
    const auto expected =
        Reference(s, input_values, weight_values, bias_values, grad_values);
    test::ExpectTensorNear(output, expected[0], 1e-5f);
    test::ExpectTensorNear(input->grad(), expected[1], 1e-5f);
    test::ExpectTensorNear(module.parameter("weight")->grad(), expected[2],
                           1e-5f);
    if (s.bias) {
      test::ExpectTensorNear(module.parameter("bias")->grad(), expected[3],
                             1e-5f);
    }
  }
}

TEST_P(Conv2dTest, Dense3x3S1P1SpatialBoundariesMatchDirectReference) {
  const std::vector<std::array<int64_t, 2>> sizes{
      {1, 1}, {3, 3}, {7, 5}, {32, 32}};
  for (const auto &size : sizes) {
    for (const int64_t batch : {1, 3}) {
      SCOPED_TRACE(::testing::PrintToString(size));
      SCOPED_TRACE(batch);
      const ConvCase shape{batch,  2,      3,      size[0], size[1],
                           {3, 3}, {1, 1}, {1, 1}, 1,       false};
      const std::vector<int64_t> input_dims{batch, 2, size[0], size[1]};
      const std::vector<int64_t> output_dims{batch, 3, size[0], size[1]};
      const auto input_values = Values(batch * 2 * size[0] * size[1]);
      const auto weight_values = Values(3 * 2 * 9);
      const auto gradient_values = Values(batch * 3 * size[0] * size[1]);
      auto input = std::make_shared<Tensor>(input_values.data(), input_dims,
                                            DataType::kFLOAT32, GetDevice())
                       ->RequiresGrad();
      nn::Conv2d layer(2, 3, 3, 1, 1, 1, false, GetDevice());
      layer.parameter("weight")->CopyFrom(
          Tensor(weight_values.data(), {3, 2, 3, 3}, DataType::kFLOAT32));
      auto output = layer({input})[0];
      output->Backward(std::make_shared<Tensor>(gradient_values.data(),
                                                output_dims, DataType::kFLOAT32,
                                                GetDevice()));
      const auto expected =
          Reference(shape, input_values, weight_values, {}, gradient_values);
      test::ExpectTensorNear(output, expected[0], 1e-5f);
      test::ExpectTensorNear(input->grad(), expected[1], 1e-5f);
      test::ExpectTensorNear(layer.parameter("weight")->grad(), expected[2],
                             1e-5f);
    }
  }
}

TEST_P(Conv2dTest, TransposedInputForwardAndBackwardMatchDirectReference) {
  const auto base_values = Values(2 * 4 * 5);
  std::vector<float> transposed_values(2 * 5 * 4);
  for (int64_t channel = 0; channel < 2; ++channel) {
    for (int64_t height = 0; height < 5; ++height) {
      for (int64_t width = 0; width < 4; ++width) {
        transposed_values[(channel * 5 + height) * 4 + width] =
            base_values[(channel * 4 + width) * 5 + height];
      }
    }
  }
  const ConvCase shape{1, 2, 3, 5, 4, {3, 3}, {1, 1}, {1, 1}, 1, true};
  const auto weight_values = Values(3 * 2 * 3 * 3);
  const auto bias_values = Values(3);
  const auto gradient_values = Values(3 * 5 * 4);
  auto base = std::make_shared<Tensor>(base_values.data(),
                                       std::vector<int64_t>{1, 2, 4, 5},
                                       DataType::kFLOAT32, GetDevice())
                  ->RequiresGrad();
  auto input = base->Transpose(2, 3);
  nn::Conv2d layer(2, 3, 3, 1, 1, 1, true, GetDevice());
  layer.parameter("weight")->CopyFrom(
      Tensor(weight_values.data(), {3, 2, 3, 3}, DataType::kFLOAT32));
  layer.parameter("bias")->CopyFrom(
      Tensor(bias_values.data(), {3}, DataType::kFLOAT32));
  auto output = layer({input})[0];
  output->Backward(std::make_shared<Tensor>(
      gradient_values.data(), output->Dims(), DataType::kFLOAT32, GetDevice()));

  const auto expected = Reference(shape, transposed_values, weight_values,
                                  bias_values, gradient_values);
  std::vector<float> expected_base_gradient(base_values.size());
  for (int64_t channel = 0; channel < 2; ++channel) {
    for (int64_t height = 0; height < 4; ++height) {
      for (int64_t width = 0; width < 5; ++width) {
        expected_base_gradient[(channel * 4 + height) * 5 + width] =
            expected[1][(channel * 5 + width) * 4 + height];
      }
    }
  }
  test::ExpectTensorNear(output, expected[0], 1e-5f);
  test::ExpectTensorNear(base->grad(), expected_base_gradient, 1e-5f);
}

TEST_P(Conv2dTest, FrozenInputStillProducesParameterGradients) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2, 3, 3},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(1.0f);
  nn::Conv2d module(2, 4, 1, 1, 0, 2, true, GetDevice());
  module.parameter("weight")->Fill(2.0f);
  module.parameter("bias")->Fill(0.0f);
  auto output = module({input})[0];
  auto gradient =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(1.0f);
  output->Backward(gradient);
  EXPECT_EQ(input->grad(), nullptr);
  test::ExpectTensorFloatEqual(module.parameter("weight")->grad(), 18.0f);
  test::ExpectTensorFloatEqual(module.parameter("bias")->grad(), 18.0f);
}

TEST_P(Conv2dTest, FrozenWeightStillProducesInputGradientWithoutBias) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 3, 3},
                                        DataType::kFLOAT32, GetDevice())
                   ->RequiresGrad();
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 1, 1},
                                         DataType::kFLOAT32, GetDevice());
  input->Fill(1.0f);
  weight->Fill(3.0f);
  auto output = std::make_shared<autograd::Conv2d>()->Apply({input, weight})[0];
  auto gradient =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  gradient->Fill(2.0f);
  output->Backward(gradient);
  EXPECT_EQ(weight->grad(), nullptr);
  test::ExpectTensorFloatEqual(input->grad(), 6.0f);
}

#ifdef USE_CUDA
namespace {
void ExpectBfloat16ConvolutionNear(const std::shared_ptr<Tensor> &actual,
                                   const std::vector<float> &expected) {
  ASSERT_NE(actual, nullptr);
  const auto host = actual->To(DataType::kFLOAT32).To(Device());
  ASSERT_EQ(host.NumElements(), expected.size());
  const auto *values = static_cast<const float *>(host.DataPtr());
  for (int64_t index = 0; index < host.NumElements(); ++index) {
    // BF16 rounds both GEMM output and intermediate gradients.
    EXPECT_NEAR(values[index], expected[index],
                0.01f + 0.01f * std::abs(expected[index]))
        << "flat index " << index;
  }
}

void CheckBfloat16Convolution(Device device, bool autocast) {
  const std::vector<ConvCase> cases{
      {2, 3, 4, 5, 7, {3, 3}, {1, 1}, {1, 1}, 1, true},
      {2, 4, 3, 5, 7, {1, 1}, {1, 1}, {0, 0}, 1, false},
      {2, 4, 6, 5, 7, {3, 3}, {2, 2}, {1, 1}, 2, true},
      {2, 4, 4, 4, 6, {3, 3}, {1, 1}, {1, 1}, 4, true},
      {2, 4, 4, 5, 7, {3, 3}, {2, 2}, {1, 1}, 4, false},
  };
  for (const auto &s : cases) {
    SCOPED_TRACE(s.groups);
    SCOPED_TRACE(s.kernel[0]);
    const std::vector<int64_t> input_dims{s.batch, s.channels, s.height,
                                          s.width};
    const std::vector<int64_t> weight_dims{s.outputs, s.channels / s.groups,
                                           s.kernel[0], s.kernel[1]};
    const int64_t oh =
        (s.height + 2 * s.padding[0] - s.kernel[0]) / s.stride[0] + 1;
    const int64_t ow =
        (s.width + 2 * s.padding[1] - s.kernel[1]) / s.stride[1] + 1;
    const std::vector<int64_t> output_dims{s.batch, s.outputs, oh, ow};
    // Multiples of 1/8 are exactly representable in FP32 and BF16.
    const auto input_values = Values(s.batch * s.channels * s.height * s.width);
    const auto weight_values =
        Values(s.outputs * (s.channels / s.groups) * s.kernel[0] * s.kernel[1]);
    const auto bias_values = Values(s.outputs);
    const auto grad_values = Values(s.batch * s.outputs * oh * ow);
    auto input = std::make_shared<Tensor>(input_values.data(), input_dims,
                                          DataType::kFLOAT32, device)
                     ->RequiresGrad();
    nn::Conv2d module(s.channels, s.outputs, s.kernel, s.stride, s.padding,
                      s.groups, s.bias, device);
    module.parameter("weight")->CopyFrom(
        Tensor(weight_values.data(), weight_dims, DataType::kFLOAT32));
    if (s.bias) {
      module.parameter("bias")->CopyFrom(
          Tensor(bias_values.data(), {s.outputs}, DataType::kFLOAT32));
    }
    std::shared_ptr<Tensor> output;
    if (autocast) {
      AutocastGuard guard(Device::DeviceType::kCUDA, DataType::kBFLOAT16);
      output = module({input})[0];
    } else {
      input = std::make_shared<Tensor>(input->To(DataType::kBFLOAT16));
      module.To(DataType::kBFLOAT16);
      output = module({input})[0];
    }
    ASSERT_EQ(output->Dtype(), DataType::kBFLOAT16);
    EXPECT_EQ(output->Dims(), output_dims);
    auto gradient = std::make_shared<Tensor>(grad_values.data(), output_dims,
                                             DataType::kFLOAT32, device);
    // Backward runs after the autocast guard has left scope.
    output->Backward(
        std::make_shared<Tensor>(gradient->To(DataType::kBFLOAT16)));
    const auto original_dtype =
        autocast ? DataType::kFLOAT32 : DataType::kBFLOAT16;
    ASSERT_NE(input->grad(), nullptr);
    EXPECT_EQ(input->Dtype(), original_dtype);
    EXPECT_EQ(input->grad()->Dtype(), original_dtype);
    ASSERT_NE(module.parameter("weight")->grad(), nullptr);
    EXPECT_EQ(module.parameter("weight")->Dtype(), original_dtype);
    EXPECT_EQ(module.parameter("weight")->grad()->Dtype(), original_dtype);
    const auto expected =
        Reference(s, input_values, weight_values, bias_values, grad_values);
    ExpectBfloat16ConvolutionNear(output, expected[0]);
    ExpectBfloat16ConvolutionNear(input->grad(), expected[1]);
    ExpectBfloat16ConvolutionNear(module.parameter("weight")->grad(),
                                  expected[2]);
    if (s.bias) {
      ASSERT_NE(module.parameter("bias")->grad(), nullptr);
      EXPECT_EQ(module.parameter("bias")->Dtype(), original_dtype);
      EXPECT_EQ(module.parameter("bias")->grad()->Dtype(), original_dtype);
      ExpectBfloat16ConvolutionNear(module.parameter("bias")->grad(),
                                    expected[3]);
    }
  }
}
}  // namespace

TEST_P(Conv2dTest, CudaBfloat16Dense3x3S1P1SpatialBoundariesMatchReference) {
  SKIP_CPU();
  const std::vector<std::array<int64_t, 2>> sizes{
      {1, 1}, {3, 3}, {7, 5}, {32, 32}};
  for (const auto &size : sizes) {
    for (const int64_t batch : {1, 3}) {
      SCOPED_TRACE(::testing::PrintToString(size));
      SCOPED_TRACE(batch);
      const ConvCase shape{batch,  2,      3,      size[0], size[1],
                           {3, 3}, {1, 1}, {1, 1}, 1,       false};
      const std::vector<int64_t> input_dims{batch, 2, size[0], size[1]};
      const std::vector<int64_t> output_dims{batch, 3, size[0], size[1]};
      // Exact fractions isolate indexing errors without relaxing tolerances.
      std::vector<float> input_values(batch * 2 * size[0] * size[1]);
      std::vector<float> weight_values(3 * 2 * 9);
      std::vector<float> gradient_values(batch * 3 * size[0] * size[1]);
      for (size_t index = 0; index < input_values.size(); ++index) {
        input_values[index] = index % 5 < 2 ? -0.0625f : 0.0625f;
      }
      for (size_t index = 0; index < weight_values.size(); ++index) {
        weight_values[index] = index % 7 < 3 ? -0.0625f : 0.0625f;
      }
      for (size_t index = 0; index < gradient_values.size(); ++index) {
        gradient_values[index] = index % 11 < 5 ? -0.0625f : 0.0625f;
      }
      auto input_fp32 = std::make_shared<Tensor>(
          input_values.data(), input_dims, DataType::kFLOAT32, GetDevice());
      auto input = std::make_shared<Tensor>(input_fp32->To(DataType::kBFLOAT16))
                       ->RequiresGrad();
      nn::Conv2d layer(2, 3, 3, 1, 1, 1, false, GetDevice());
      layer.parameter("weight")->CopyFrom(
          Tensor(weight_values.data(), {3, 2, 3, 3}, DataType::kFLOAT32));
      layer.To(DataType::kBFLOAT16);
      auto output = layer({input})[0];
      auto gradient = std::make_shared<Tensor>(
          gradient_values.data(), output_dims, DataType::kFLOAT32, GetDevice());
      output->Backward(
          std::make_shared<Tensor>(gradient->To(DataType::kBFLOAT16)));
      const auto expected =
          Reference(shape, input_values, weight_values, {}, gradient_values);
      const std::array<std::shared_ptr<Tensor>, 3> actual{
          output, input->grad(), layer.parameter("weight")->grad()};
      for (size_t index = 0; index < actual.size(); ++index) {
        ASSERT_NE(actual[index], nullptr);
        EXPECT_EQ(actual[index]->Dtype(), DataType::kBFLOAT16);
        const auto reference_fp32 = std::make_shared<Tensor>(
            expected[index].data(), actual[index]->Dims(), DataType::kFLOAT32,
            GetDevice());
        const auto reference_bf16 =
            std::make_shared<Tensor>(reference_fp32->To(DataType::kBFLOAT16));
        const auto rounded =
            reference_bf16->To(DataType::kFLOAT32).To(Device());
        const auto *values = static_cast<const float *>(rounded.DataPtr());
        test::ExpectTensorNear(
            std::make_shared<Tensor>(actual[index]->To(DataType::kFLOAT32)),
            std::vector<float>(values, values + rounded.NumElements()), 1e-5f);
      }
    }
  }
}

TEST_P(Conv2dTest, CudaBfloat16ForwardAndBackwardMatchFp32Reference) {
  SKIP_CPU();
  CheckBfloat16Convolution(GetDevice(), false);
}

TEST_P(Conv2dTest, CudaAutocastRestoresFp32InputAndParameterGradientDtypes) {
  SKIP_CPU();
  CheckBfloat16Convolution(GetDevice(), true);
}
#endif

INFINI_TRAIN_REGISTER_TEST(Conv2dTest);
