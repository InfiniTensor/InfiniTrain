#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class ReLUTest : public test::InfiniTrainTest {};

TEST_P(ReLUTest, ForwardAndBackward) {
  const std::vector<float> values{-2.0f, -0.0f, 1.5f, 3.0f};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 2},
                               DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  auto relu = std::make_shared<nn::ReLU>();
  auto output = (*relu)({input})[0];
  test::ExpectTensorFloatEqual(output, {0.0f, 0.0f, 1.5f, 3.0f});

  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(2.0f);
  output->Backward(grad_output);
  test::ExpectTensorFloatEqual(input->grad(), {0.0f, 0.0f, 2.0f, 2.0f});
}

TEST_P(ReLUTest, ReLU6ForwardAndBackward) {
  const std::vector<float> values{-2.0f, 0.0f, 1.5f, 7.0f};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 2},
                               DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  auto relu6 = std::make_shared<nn::ReLU6>();
  auto output = (*relu6)({input})[0];
  test::ExpectTensorFloatEqual(output, {0.0f, 0.0f, 1.5f, 6.0f});

  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(2.0f);
  output->Backward(grad_output);
  test::ExpectTensorFloatEqual(input->grad(), {0.0f, 0.0f, 2.0f, 0.0f});
}

INFINI_TRAIN_REGISTER_TEST(ReLUTest);
