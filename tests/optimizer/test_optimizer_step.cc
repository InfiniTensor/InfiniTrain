#include <stdint.h>

#include <memory>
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

TEST_P(OptimizerStepTest, ScaledMomentumWithChangingGradients) {
  // Cross the CUDA descriptor batch boundary and include vector tails.
  auto device = GetDevice();
  std::vector<std::shared_ptr<Tensor>> params;
  for (int i = 0; i < 111; ++i) {
    auto p = std::make_shared<Tensor>(std::vector<int64_t>{i % 2 ? 7 : 1027},
                                      DataType::kFLOAT32, device, true);
    p->Fill(2.f);
    params.push_back(p);
  }
  optimizers::SGD opt(params, 0.25f, 0.5f, 0.125f);
  auto lr = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                     DataType::kFLOAT32, device);
  const float scale = device.IsCUDA() ? 128.f : 1.f;
  float weight = 2.f, velocity = 0.f;
  for (int step = 0; step < 2; ++step) {
    float rate = step ? 0.125f : 0.25f;
    float grad = step ? -0.25f : 1.f;
    for (const auto &p : params) {
      auto g = std::make_shared<Tensor>(p->Dims(), DataType::kFLOAT32, device);
      g->Fill(grad * scale);
      p->set_grad(g);
    }
    if (device.IsCUDA()) {
      lr->Fill(rate);
      opt.StepWithDeviceLR(lr, 1.f / scale);
    } else {
      opt.set_learning_rate(rate);
      opt.Step();
    }
    velocity = 0.5f * velocity + grad + 0.125f * weight;
    weight -= rate * velocity;
    for (const auto &p : params) {
      test::ExpectTensorFloatEqual(p, weight);
      test::ExpectTensorFloatEqual(p->grad(), grad * scale);
    }
    opt.ZeroGrad(true);
    for (const auto &p : params) EXPECT_EQ(p->grad(), nullptr);
  }
}

INFINI_TRAIN_REGISTER_TEST(OptimizerStepTest);
