#include <stddef.h>
#include <stdint.h>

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

namespace {

std::shared_ptr<Tensor> MakeParam(const std::vector<int64_t> &dims,
                                  Device device, float value) {
  auto param = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  param->set_requires_grad(true);
  param->Fill(value);
  return param;
}

void SetGrad(const std::shared_ptr<Tensor> &param, Device device, float value) {
  auto grad = std::make_shared<Tensor>(param->Dims(), param->Dtype(), device);
  grad->Fill(value);
  param->set_grad(grad);
}

void ExpectSameTensor(const std::shared_ptr<Tensor> &lhs,
                      const std::shared_ptr<Tensor> &rhs,
                      const std::string &key) {
  ASSERT_NE(lhs, nullptr) << key;
  ASSERT_NE(rhs, nullptr) << key;
  const auto lhs_cpu = lhs->To(Device());
  const auto rhs_cpu = rhs->To(Device());
  ASSERT_EQ(lhs_cpu.Dims(), rhs_cpu.Dims()) << key;
  ASSERT_EQ(lhs_cpu.Dtype(), DataType::kFLOAT32) << key;
  const auto *lhs_data = static_cast<const float *>(lhs_cpu.DataPtr());
  const auto *rhs_data = static_cast<const float *>(rhs_cpu.DataPtr());
  for (size_t i = 0; i < lhs_cpu.NumElements(); ++i) {
    EXPECT_FLOAT_EQ(lhs_data[i], rhs_data[i])
        << "Mismatch for " << key << " at index " << i;
  }
}

}  // namespace

class OptimizerStateTest : public test::InfiniTrainTest {};

// ---------- Adam StateDict ----------
TEST_P(OptimizerStateTest, AdamStateDictKeys) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  param->Fill(1.0f);

  auto adam = std::make_shared<optimizers::Adam>(
      std::vector<std::shared_ptr<Tensor>>{{param}}, 0.001);

  adam->ZeroGrad();
  adam->Step();  // t=1
  adam->Step();  // t=2

  auto state = adam->StateDict();
  EXPECT_GT(state.size(), 0);
  EXPECT_TRUE(state.count("adam.m.0"));
  EXPECT_TRUE(state.count("adam.v.0"));
  EXPECT_TRUE(state.count("adam.t"));

  auto t_cpu = state["adam.t"]->To(Device());
  int64_t t_val = *static_cast<const int64_t *>(t_cpu.DataPtr());
  EXPECT_EQ(t_val, 2);
}

// ---------- Adam LoadStateDict roundtrip ----------
TEST_P(OptimizerStateTest, AdamStateDictRoundTrip) {
  auto param1 = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                         DataType::kFLOAT32, GetDevice());
  param1->set_requires_grad(true);
  param1->Fill(1.0f);

  auto adam1 = std::make_shared<optimizers::Adam>(
      std::vector<std::shared_ptr<Tensor>>{{param1}}, 0.001);
  adam1->ZeroGrad();
  adam1->Step();
  adam1->Step();
  adam1->Step();

  auto saved = adam1->StateDict();

  auto param2 = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                         DataType::kFLOAT32, GetDevice());
  param2->set_requires_grad(true);
  param2->Fill(1.0f);

  auto adam2 = std::make_shared<optimizers::Adam>(
      std::vector<std::shared_ptr<Tensor>>{{param2}}, 0.001);
  adam2->LoadStateDict(saved);

  adam2->ZeroGrad();
  adam2->Step();
  auto restored = adam2->StateDict();
  auto t_cpu = restored["adam.t"]->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(t_cpu.DataPtr()), 4);  // 3 + 1

  auto saved_state = adam1->StateDict();
  for (const auto &[key, tensor] : saved_state) {
    if (key == "adam.t") {
      continue;
    }
    ASSERT_TRUE(restored.count(key)) << "Missing optimizer state key: " << key;
    auto s_cpu = tensor->To(Device());
    auto r_cpu = restored.at(key)->To(Device());
    EXPECT_EQ(s_cpu.Dims(), r_cpu.Dims()) << "Shape mismatch for " << key;
    const float *s = static_cast<const float *>(s_cpu.DataPtr());
    const float *r = static_cast<const float *>(r_cpu.DataPtr());
    for (size_t i = 0; i < s_cpu.NumElements(); ++i) {
      EXPECT_NEAR(s[i], r[i], 1e-6)
          << "Value mismatch for " << key << " at index " << i;
    }
  }
}

TEST_P(OptimizerStateTest, AdamStateDictUsesStableParameterNames) {
  auto first = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice());
  auto second = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                         DataType::kFLOAT32, GetDevice());
  const NamedParameterList named_parameters{{"transformer.h.0.weight", first},
                                            {"transformer.h.0.bias", second}};
  auto adam = std::make_shared<optimizers::Adam>(named_parameters, 0.001);

  const auto state = adam->StateDict();
  EXPECT_TRUE(state.contains("adam.m.transformer.h.0.weight"));
  EXPECT_TRUE(state.contains("adam.v.transformer.h.0.weight"));
  EXPECT_TRUE(state.contains("adam.m.transformer.h.0.bias"));
  EXPECT_TRUE(state.contains("adam.v.transformer.h.0.bias"));
  EXPECT_TRUE(state.contains("adam.t"));

  auto restored = std::make_shared<optimizers::Adam>(named_parameters, 0.001);
  restored->LoadStateDict(state);
  EXPECT_EQ(restored->StateDict().size(), state.size());
}

// ---------- SGD momentum state ----------
TEST_P(OptimizerStateTest, SGDMomentumStateDictKeys) {
  auto first = MakeParam({2, 2}, GetDevice(), 1.0f);
  auto second = MakeParam({3}, GetDevice(), 0.5f);
  const NamedParameterList named_parameters{{"transformer.h.0.weight", first},
                                            {"transformer.h.0.bias", second}};
  auto sgd = std::make_shared<optimizers::SGD>(named_parameters, 0.01f, 0.9f);

  const auto state = sgd->StateDict();
  EXPECT_EQ(state.size(), 2u);
  EXPECT_TRUE(state.contains("sgd.momentum.transformer.h.0.weight"));
  EXPECT_TRUE(state.contains("sgd.momentum.transformer.h.0.bias"));
  EXPECT_FALSE(state.contains("adam.t"));
  EXPECT_FALSE(state.contains("adam.m.transformer.h.0.weight"));
}

TEST_P(OptimizerStateTest, SGDMomentumStateDictEmptyWithoutParameters) {
  auto sgd = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{}, 0.01f, 0.9f);
  EXPECT_TRUE(sgd->StateDict().empty());
}

TEST_P(OptimizerStateTest, SGDMomentumStateDictRoundTrip) {
  const auto device = GetDevice();
  auto p1 = MakeParam({2, 2}, device, 1.0f);
  auto p2 = MakeParam({2, 2}, device, 1.0f);
  auto p_ref = MakeParam({2, 2}, device, 1.0f);
  auto s1 = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{p1}, 0.01f, 0.9f);
  auto s2 = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{p2}, 0.01f, 0.9f);
  auto s_ref = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{p_ref}, 0.01f, 0.9f);

  for (int step = 0; step < 3; ++step) {
    SetGrad(p1, device, 0.3f + 0.1f * step);
    SetGrad(p_ref, device, 0.3f + 0.1f * step);
    s1->Step();
    s_ref->Step();
  }
  const auto saved = s1->StateDict();
  ASSERT_EQ(saved.size(), 1u);
  ASSERT_TRUE(saved.contains("sgd.momentum.0"));

  s2->LoadStateDict(saved);
  // Checkpoint::Load restores model parameters separately; LoadStateDict only
  // restores the optimizer's own buffers, so mirror that here.
  p2->CopyFrom(*p1);
  SetGrad(p1, device, 0.6f);
  SetGrad(p2, device, 0.6f);
  SetGrad(p_ref, device, 0.6f);
  s1->Step();
  s2->Step();
  s_ref->Step();

  const auto uninterrupted = s_ref->StateDict();
  for (const auto &[key, tensor] : uninterrupted) {
    ASSERT_TRUE(s2->StateDict().contains(key)) << key;
    ExpectSameTensor(s2->StateDict().at(key), tensor, key);
  }
  ExpectSameTensor(p2, p_ref, "parameter after resumed step");
}

TEST_P(OptimizerStateTest, SGDMomentumLoadMissingKeyRejects) {
  auto param = MakeParam({2, 2}, GetDevice(), 1.0f);
  auto sgd = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, 0.01f, 0.9f);
  EXPECT_DEATH(sgd->LoadStateDict({}), "Missing optimizer state");
}

INFINI_TRAIN_REGISTER_TEST(OptimizerStateTest);
