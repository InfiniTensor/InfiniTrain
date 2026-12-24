#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class BatchNorm2dTest : public test::InfiniTrainTest {};

TEST_P(BatchNorm2dTest, TrainingAndEvaluation) {
  const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
  auto input =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 2, 1, 1},
                               DataType::kFLOAT32, GetDevice());
  input->set_requires_grad(true);
  auto batch_norm = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 1.0f, true,
                                                      true, GetDevice());

  auto output = (*batch_norm)({input})[0];
  test::ExpectTensorNear(output, {-0.999995f, -0.999995f, 0.999995f, 0.999995f},
                         1e-5f);
  auto state = batch_norm->StateDict();
  test::ExpectTensorNear(state.at(nn::BatchNorm2d::kRunningMeanName),
                         {2.0f, 3.0f}, 1e-6f);
  test::ExpectTensorNear(state.at(nn::BatchNorm2d::kRunningVarianceName),
                         {2.0f, 2.0f}, 1e-5f);

  auto grad_output = std::make_shared<Tensor>(std::vector<int64_t>{2, 2, 1, 1},
                                              DataType::kFLOAT32, GetDevice());
  grad_output->Fill(1.0f);
  output->Backward(grad_output);
  test::ExpectTensorNear(input->grad(), 0.0f, 1e-5f);

  batch_norm->Eval();
  auto eval_output = (*batch_norm)({input->Detach()})[0];
  test::ExpectTensorNear(eval_output,
                         {-0.707105f, -0.707105f, 0.707105f, 0.707105f}, 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(BatchNorm2dTest);
