#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class Conv2dTest : public test::InfiniTrainTest {};

TEST_P(Conv2dTest, ForwardAndBackward) {
  const std::vector<float> input_values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
                                        6.0f, 7.0f, 8.0f, 9.0f};
  const std::vector<float> weight_values(4, 1.0f);
  const std::vector<float> bias_values{0.0f};

  auto input = std::make_shared<Tensor>(input_values.data(),
                                        std::vector<int64_t>{1, 1, 3, 3},
                                        DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  auto weight = std::make_shared<Tensor>(weight_values.data(),
                                         std::vector<int64_t>{1, 1, 2, 2},
                                         DataType::kFLOAT32, GetDevice());
  weight->set_requires_grad(true);
  auto bias =
      std::make_shared<Tensor>(bias_values.data(), std::vector<int64_t>{1},
                               DataType::kFLOAT32, GetDevice());
  bias->set_requires_grad(true);

  auto conv = std::make_shared<nn::Conv2d>(1, 1, 2, 1, 0, 1, true, GetDevice());
  *conv->mutable_parameter(nn::Conv2d::kParamWeightName) = weight;
  *conv->mutable_parameter(nn::Conv2d::kParamBiasName) = bias;

  auto output = (*conv)({input})[0];
  EXPECT_EQ(output->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  test::ExpectTensorNear(output, {12.0f, 16.0f, 24.0f, 28.0f}, 1e-5f);

  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{1, 1, 2, 2},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(1.0f);
  output->Backward(grad_output);

  test::ExpectTensorNear(input->grad(),
                         {1.0f, 2.0f, 1.0f, 2.0f, 4.0f, 2.0f, 1.0f, 2.0f, 1.0f},
                         1e-5f);
  test::ExpectTensorNear(weight->grad(), {12.0f, 16.0f, 24.0f, 28.0f}, 1e-5f);
  test::ExpectTensorNear(bias->grad(), {4.0f}, 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(Conv2dTest);
