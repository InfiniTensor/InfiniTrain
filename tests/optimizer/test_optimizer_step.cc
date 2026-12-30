#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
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

TEST_P(OptimizerStepTest, DeviceSubsetsUpdateOnlyReadyGradients) {
  auto device = GetDevice();
  if (!device.IsCUDA()) GTEST_SKIP() << "requires device learning rate";
  auto make = [&](int64_t size, float value) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{size},
                                      DataType::kFLOAT32, device);
    t->Fill(value);
    return t;
  };
  // More than one descriptor batch, an unaligned tail and many chunks
  // per block in the bounded grid. The middle parameter is ready last.
  std::vector<std::shared_ptr<Tensor>> params;
  std::vector<size_t> early;
  for (size_t i = 0; i < 108; ++i) {
    params.push_back(make(i == 0 ? 131075 : 7, 2.f));
    if (i != 1) early.push_back(i);
  }
  optimizers::SGD opt(params, .25f, .5f, .125f);
  auto lr = make(1, .25f), status = make(1, 3.f);
  float weight = 2.f, velocity = 0.f;
  for (float grad : {1.f, -.25f}) {
    for (size_t i : early)
      params[i]->set_grad(make(params[i]->Dims()[0], grad * 128.f));
    opt.StepSubsetWithDeviceLR(early, lr, 1.f / 128, status, true);
    test::ExpectTensorFloatEqual(params[1], weight);
    params[1]->set_grad(make(7, grad * 128.f));
    opt.StepSubsetWithDeviceLR({1}, lr, 1.f / 128, status);
    velocity = .5f * velocity + grad + .125f * weight;
    weight -= .25f * velocity;
    for (const auto &p : params) {
      test::ExpectTensorFloatEqual(p, weight);
      test::ExpectTensorFloatEqual(p->grad(), grad * 128.f);
    }
    test::ExpectTensorFloatEqual(status, 3.f);
    opt.ZeroGrad(true);
  }
}

TEST_P(OptimizerStepTest, DeviceLearningRateSkipsMissingGradients) {
  auto device = GetDevice();
  if (!device.IsCUDA()) GTEST_SKIP() << "requires device learning rate";
  auto make = [&](float value, int64_t size = 7) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{size},
                                      DataType::kFLOAT32, device);
    t->Fill(value);
    return t;
  };

  auto first = make(2.f), second = make(2.f);
  optimizers::SGD opt({first, second}, .25f, .5f, .125f);
  auto lr = make(.25f, 1), status = make(3.f, 1);

  // ZeroGrad(set_to_none=true) leaves every parameter without a gradient.
  // Device-LR stepping should treat that as a no-op instead of reaching the
  // fallback assertion intended for mixed-device parameters.
  opt.ZeroGrad(true);
  opt.StepWithDeviceLR(lr, 1.f, status);
  test::ExpectTensorFloatEqual(first, 2.f);
  test::ExpectTensorFloatEqual(second, 2.f);

  first->set_grad(make(128.f));
  opt.StepWithDeviceLR(lr, 1.f / 128.f, status);
  test::ExpectTensorFloatEqual(first, 1.6875f);
  test::ExpectTensorFloatEqual(second, 2.f);
  test::ExpectTensorFloatEqual(status, 3.f);
}

INFINI_TRAIN_REGISTER_TEST(OptimizerStepTest);
