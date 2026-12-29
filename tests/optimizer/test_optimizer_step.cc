#include <stdint.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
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

TEST_P(OptimizerStepTest, MomentumDecayTwoStepsWithRestore) {
  auto device = GetDevice();
  auto p = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                                    device)
               ->RequiresGrad();
  p->Fill(2);
  NamedParameterList named{{"w", p}};
  optimizers::SGD first(named, 0.1f, 0.9f, 0.0005f);
  p->Mul(3)->Mean(0)->Backward();
  first.Step();
  auto scalar = [](const auto &t) {
    auto host = t->To(Device());
    return *static_cast<const float *>(host.DataPtr());
  };
  EXPECT_NEAR(scalar(p), 1.6999f, 1e-6);
  optimizers::SGD resumed(named, 0.099384417f, 0.9f, 0.0005f);
  resumed.LoadStateDict(first.StateDict());
  resumed.ZeroGrad();
  p->Mul(-2)->Mean(0)->Backward();
  resumed.Step();
  float direction = 0.9f * 3.001f - 2 + 0.0005f * 1.6999f;
  EXPECT_NEAR(scalar(resumed.StateDict().at("sgd.m.w")), direction, 1e-6);
  EXPECT_NEAR(scalar(p), 1.6999f - 0.099384417f * direction, 1e-6);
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

INFINI_TRAIN_REGISTER_TEST(OptimizerStepTest);
