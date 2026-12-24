#include <stdint.h>

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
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

TEST_P(OptimizerStepTest, SGDMomentumWithDecayRestoresSecondStep) {
  ONLY_CPU();
  const std::vector<int64_t> shape{1};
  auto make = [&](float value) {
    return std::make_shared<Tensor>(&value, shape, DataType::kFLOAT32,
                                    GetDevice());
  };
  auto a = make(2.0f);
  a->set_requires_grad(true);
  optimizers::SGD original(NamedParameterList{{"weight", a}}, 0.125f, 0.5f,
                           0.25f);
  EXPECT_TRUE(original.StateDict().empty());
  original.Step();  // No gradient; don't create a momentum buffer.
  EXPECT_TRUE(original.StateDict().empty());
  a->set_grad(make(3.0f));
  original.Step();
  test::ExpectTensorNear(a, {1.5625f}, 0.0f);

  auto b = make(1.5625f);
  b->set_requires_grad(true);
  optimizers::SGD resumed(NamedParameterList{{"weight", b}}, 0.125f, 0.5f,
                          0.25f);
  const auto first = original.StateDict();
  ASSERT_EQ(first.size(), 1u);
  test::ExpectTensorNear(first.at("sgd.momentum.weight"), {3.5f}, 0.0f);
  resumed.LoadStateDict(first);
  a->set_grad(make(-1.0f));
  b->set_grad(make(-1.0f));
  original.Step();
  resumed.Step();
  test::ExpectTensorNear(a, {1.419921875f}, 0.0f);
  test::ExpectTensorNear(b, {1.419921875f}, 0.0f);
  test::ExpectTensorNear(resumed.StateDict().at("sgd.momentum.weight"),
                         {1.140625f}, 0.0f);
}

TEST_P(OptimizerStepTest, SGDCreateOverloadsSupportMomentumAndDecay) {
  auto make_on_device = [&](float value) {
    auto host = std::make_shared<Tensor>(&value, std::vector<int64_t>{1},
                                         DataType::kFLOAT32, Device());
    return std::make_shared<Tensor>(host->To(GetDevice()));
  };
  auto p1 = make_on_device(2.0f);
  p1->set_requires_grad(true);
  p1->set_grad(make_on_device(3.0f));
  auto opt1 = optimizers::SGD::Create(0.125f, 0.5f, 0.25f)({p1});
  opt1->Step();
  test::ExpectTensorNear(p1, {1.5625f}, 1e-6f);
  test::ExpectTensorNear(opt1->StateDict().at("sgd.momentum.0"), {3.5f}, 1e-6f);

  auto p2 = make_on_device(2.0f);
  p2->set_requires_grad(true);
  p2->set_grad(make_on_device(3.0f));
  auto opt2 =
      optimizers::SGD::CreateNamed(0.125f, 0.5f, 0.25f)({{"layer.weight", p2}});
  opt2->Step();
  test::ExpectTensorNear(p2, {1.5625f}, 1e-6f);
  test::ExpectTensorNear(opt2->StateDict().at("sgd.momentum.layer.weight"),
                         {3.5f}, 1e-6f);
}

INFINI_TRAIN_REGISTER_TEST(OptimizerStepTest);
