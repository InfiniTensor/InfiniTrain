#include <stdint.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class OptimizerStepTest : public infini_train::test::InfiniTrainTest {};

TEST_P(OptimizerStepTest, SGDStep) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  param->Fill(1.0f);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  optimizer->ZeroGrad();
  optimizer->Step();
}

TEST_P(OptimizerStepTest, AdamStep) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  param->Fill(1.0f);
  auto optimizer = std::make_shared<optimizers::Adam>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.001);
  optimizer->ZeroGrad();
  optimizer->Step();
}

TEST_P(OptimizerStepTest, ZeroGrad) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  optimizer->ZeroGrad();
}

TEST_P(OptimizerStepTest, ZeroGradWithNone) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  optimizer->ZeroGrad(false);
}

TEST_P(OptimizerStepTest, SGDMultiParams) {
  std::vector<std::shared_ptr<Tensor>> params;
  for (int i = 0; i < 3; ++i) {
    auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                          DataType::kFLOAT32, GetDevice());
    param->set_requires_grad(true);
    params.push_back(param);
  }
  auto optimizer = std::make_shared<optimizers::SGD>(params, 0.01);
  EXPECT_NE(optimizer, nullptr);
  optimizer->ZeroGrad();
}

TEST_P(OptimizerStepTest, SGDMomentumDecayAndMissingGradient) {
  const std::vector<int64_t> dims{1};
  auto param = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  auto other = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  auto grad = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  param->Fill(2.0f);
  other->Fill(4.0f);
  grad->Fill(3.0f);
  param->set_grad(grad);
  optimizers::SGD sgd(NamedParameterList{{"p", param}, {"q", other}}, 0.25f,
                      0.5f, 0.1f);
  sgd.Step();
  test::ExpectTensorNear(param, 1.2f, 1e-6f);
  test::ExpectTensorNear(sgd.StateDict().at("sgd.momentum.p"), 3.2f, 1e-6f);
  sgd.Step();
  test::ExpectTensorNear(param, 0.02f, 1e-6f);
  test::ExpectTensorNear(sgd.StateDict().at("sgd.momentum.p"), 4.72f, 1e-6f);
  test::ExpectTensorNear(sgd.StateDict().at("sgd.momentum.q"), 0.0f, 0.0f);
  test::ExpectTensorNear(other, 4.0f, 0.0f);
  test::ExpectTensorNear(grad, 3.0f, 0.0f);
}

TEST_P(OptimizerStepTest, SGDWeightDecayWithoutMomentum) {
  const std::vector<int64_t> dims{1};
  auto param = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  auto grad = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  param->Fill(2.0f);
  grad->Fill(3.0f);
  param->set_grad(grad);
  optimizers::SGD sgd(NamedParameterList{{"p", param}}, 0.25f, 0.0f, 0.1f);
  sgd.Step();
  test::ExpectTensorNear(param, 1.2f, 1e-6f);
  EXPECT_TRUE(sgd.StateDict().empty());
}

INFINI_TRAIN_REGISTER_TEST(OptimizerStepTest);
