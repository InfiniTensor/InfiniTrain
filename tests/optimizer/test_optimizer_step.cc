#include <stdint.h>

#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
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

TEST_P(OptimizerStepTest, AdamBatchMatchesIndividualSteps) {
  SKIP_CPU();
  using Params = std::vector<std::shared_ptr<Tensor>>;
  Params params;
  Params reference;
  std::vector<std::shared_ptr<optimizers::Adam>> singles;
  // More than 64 equal-length tensors, a different size, and uneven tails.
  for (int i = 0; i < 68; ++i) {
    const std::vector<int64_t> shape{i == 3 ? 7 : 257};
    for (auto *group : {&params, &reference}) {
      auto p = std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice());
      p->Fill(0.125f * (i + 1));
      group->push_back(p);
    }
    singles.push_back(std::make_shared<optimizers::Adam>(
        Params{reference.back()}, 0.003f, 0.8f, 0.95f, 1e-6f));
  }
  optimizers::Adam batch(params, 0.003f, 0.8f, 0.95f, 1e-6f);
  for (int step = 0; step < 3; ++step) {
    for (int i = 0; i < 68; ++i) {
      std::shared_ptr<Tensor> grad;
      if (i != step) {
        grad = std::make_shared<Tensor>(params[i]->Dims(), DataType::kFLOAT32,
                                        GetDevice());
        grad->Fill(0.07f * ((i + step) % 11 - 5));
      }
      params[i]->set_grad(grad);
      reference[i]->set_grad(grad);
      singles[i]->Step();
    }
    batch.Step();
  }
  auto compare = [](const auto &actual, const auto &expected) {
    ASSERT_EQ(actual->Dims(), expected->Dims());
    ASSERT_EQ(actual->Dtype(), expected->Dtype());
    const auto a = actual->To(Device());
    const auto b = expected->To(Device());
    const auto device = actual->GetDevice();
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    EXPECT_EQ(std::memcmp(a.DataPtr(), b.DataPtr(), a.SizeInBytes()), 0);
  };
  const auto state = batch.StateDict();
  for (int i = 0; i < 68; ++i) {
    SCOPED_TRACE(i);
    compare(params[i], reference[i]);
    const auto single = singles[i]->StateDict();
    compare(state.at("adam.m." + std::to_string(i)), single.at("adam.m.0"));
    compare(state.at("adam.v." + std::to_string(i)), single.at("adam.v.0"));
  }
}

TEST_P(OptimizerStepTest, AdamReadsOverlappingGradientInParameterOrder) {
  SKIP_CPU();
  auto storage = std::make_shared<Tensor>(std::vector<int64_t>{258},
                                          DataType::kFLOAT32, GetDevice());
  storage->Fill(0.25f);
  auto first = storage->Narrow(0, 0, 257);
  auto second =
      std::make_shared<Tensor>(first->Dims(), DataType::kFLOAT32, GetDevice());
  second->Fill(0.0f);
  auto grad =
      std::make_shared<Tensor>(first->Dims(), DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  first->set_grad(grad);
  // The first update changes the sign of all but the last gradient element.
  second->set_grad(storage->Narrow(0, 1, 257));
  optimizers::Adam adam(std::vector<std::shared_ptr<Tensor>>{first, second},
                        0.5f);
  adam.Step();
  const auto host = second->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const auto *values = static_cast<const float *>(host.DataPtr());
  for (int i = 0; i < 256; ++i) {
    EXPECT_GT(values[i], 0.f);
  }
  EXPECT_LT(values[256], 0.f);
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
