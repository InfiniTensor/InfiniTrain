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

class OptimizerCreationTest : public infini_train::test::InfiniTrainTest {};

TEST_P(OptimizerCreationTest, SGDCreation) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  auto optimizer = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01);
  EXPECT_NE(optimizer, nullptr);
}

TEST_P(OptimizerCreationTest, AdamCreation) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  auto optimizer = std::make_shared<optimizers::Adam>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.001);
  EXPECT_NE(optimizer, nullptr);
}

TEST_P(OptimizerCreationTest, SGDMultiParams) {
  std::vector<std::shared_ptr<Tensor>> params;
  for (int i = 0; i < 3; ++i) {
    auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                          DataType::kFLOAT32, GetDevice());
    param->set_requires_grad(true);
    params.push_back(param);
  }
  auto optimizer = std::make_shared<optimizers::SGD>(params, 0.01);
  EXPECT_NE(optimizer, nullptr);
}

TEST_P(OptimizerCreationTest, SGDUpdatesParametersWithMomentumAndWeightDecay) {
  const auto device = GetDevice();
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                        DataType::kFLOAT32, device);
  param->Fill(2.0f);
  param->set_requires_grad(true);
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                       DataType::kFLOAT32, device);
  auto optimizer = optimizers::SGD(std::vector<std::shared_ptr<Tensor>>{param},
                                   /*learning_rate=*/0.1f, /*momentum=*/0.9f,
                                   /*weight_decay=*/0.1f);
  grad->Fill(3.0f);
  param->set_grad(grad);
  optimizer.Step();
  test::ExpectTensorNear(param, 1.68f, 1e-6f);

  grad->Fill(4.0f);
  param->set_grad(grad);
  optimizer.Step();
  test::ExpectTensorNear(param, 0.9752f, 1e-6f);
  test::ExpectTensorNear(optimizer.StateDict().at("sgd.momentum.0"), 7.048f,
                         1e-6f);
}

TEST_P(OptimizerCreationTest, AdamMultiParams) {
  std::vector<std::shared_ptr<Tensor>> params;
  for (int i = 0; i < 3; ++i) {
    auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                          DataType::kFLOAT32, GetDevice());
    param->set_requires_grad(true);
    params.push_back(param);
  }
  auto optimizer = std::make_shared<optimizers::Adam>(params, 0.001);
  EXPECT_NE(optimizer, nullptr);
}

INFINI_TRAIN_REGISTER_TEST(OptimizerCreationTest);
