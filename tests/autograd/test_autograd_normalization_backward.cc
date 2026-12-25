#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradNormalizationBackwardTest
    : public infini_train::test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> MakePaddedInput() {
    const float values[] = {90, 1, 3, 2, 91, -2, 1, 4};
    auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 4},
                                         DataType::kFLOAT32, GetDevice());
    base->set_requires_grad(true);
    return base;
  }
};

TEST(LayerNormShapeDeathTest, TotalElementsCannotHideShortFeatureAxis) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2, 3},
                                        DataType::kFLOAT32);
  auto weight =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kFLOAT32);
  auto bias =
      std::make_shared<Tensor>(std::vector<int64_t>{3}, DataType::kFLOAT32);
  auto norm = std::make_shared<autograd::LayerNorm>(1e-5f);
  EXPECT_DEATH(norm->Apply({input, weight, bias}), "shorter than the feature");
  EXPECT_DEATH(norm->Apply({input, bias, weight}), "shorter than the feature");
}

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

TEST_P(AutogradNormalizationBackwardTest, LayerNormWithPaddedInput) {
  auto base = MakePaddedInput();
  auto input = base->Narrow(1, 1, 3);
  ASSERT_FALSE(input->IsContiguous());
  ASSERT_EQ(input->StorageOffset(), 1);
  const float w[] = {1, 2, -1};
  const float b[] = {-1, 0.5f, 1};
  const float dy[] = {2, -1, 3, 1, 3, -2};
  auto weight = std::make_shared<Tensor>(w, std::vector<int64_t>{3},
                                         DataType::kFLOAT32, GetDevice());
  auto bias = std::make_shared<Tensor>(b, std::vector<int64_t>{3},
                                       DataType::kFLOAT32, GetDevice());
  weight->set_requires_grad(true);
  bias->set_requires_grad(true);

  auto output = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, bias})[0];
  ASSERT_EQ(output->Dims(), input->Dims());
  test::ExpectTensorNear(
      output, {-2.22473569f, 2.94947137f, 1, -2.22474385f, 0.5f, -0.22474385f},
      1e-5f);
  output->Backward(std::make_shared<Tensor>(dy, input->Dims(),
                                            DataType::kFLOAT32, GetDevice()));
  test::ExpectTensorNear(base->grad(),
                         {0, 1.22477243f, 1.22469894f, -2.44947137f, 0,
                          -0.61237227f, 1.22474385f, -0.61237159f},
                         1e-5f);
  test::ExpectTensorNear(weight->grad(),
                         {-3.67421522f, -1.22473569f, -2.44948770f}, 1e-5f);
  test::ExpectTensorFloatEqual(bias->grad(), {3, 2, 1});
}

TEST_P(AutogradNormalizationBackwardTest, RMSNormWithPaddedInput) {
  auto base = MakePaddedInput();
  auto input = base->Narrow(1, 1, 3);
  ASSERT_FALSE(input->IsContiguous());
  ASSERT_EQ(input->StorageOffset(), 1);
  const float w[] = {1, 2, -1};
  const float dy[] = {2, -1, 3, 1, 3, -2};
  nn::RMSNorm norm(3, 1e-5f, GetDevice());
  auto weight = norm.parameter(nn::RMSNorm::kParamWeightName);
  weight->CopyFrom(
      Tensor(w, std::vector<int64_t>{3}, DataType::kFLOAT32, GetDevice()));

  auto output = norm({input})[0];
  ASSERT_EQ(output->Dims(), input->Dims());
  test::ExpectTensorNear(output,
                         {0.46290955f, 2.77745732f, -0.92581911f, -0.75592841f,
                          0.75592841f, -1.51185681f},
                         1e-5f);
  output->Backward(std::make_shared<Tensor>(dy, input->Dims(),
                                            DataType::kFLOAT32, GetDevice()));
  test::ExpectTensorNear(base->grad(),
                         {0, 1.25646808f, 0.06612781f, -0.72743072f, 0,
                          0.80992268f, 2.05180598f, -0.10798854f},
                         1e-5f);
  test::ExpectTensorNear(weight->grad(),
                         {0.16989070f, -0.25483605f, -0.24625630f}, 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(AutogradNormalizationBackwardTest);
