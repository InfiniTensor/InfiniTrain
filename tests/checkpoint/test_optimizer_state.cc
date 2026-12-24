#include <stdint.h>

#include <cstring>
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

class OptimizerStateTest : public test::InfiniTrainTest {};

// ---------- Adam StateDict ----------
TEST_P(OptimizerStateTest, AdamMomentFlags) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  constexpr int64_t kSize = 65536 + 128;
  const auto make = [&](int64_t n) {
    auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{n},
                                           DataType::kFLOAT32, GetDevice());
    tensor->Fill(0.f);
    return tensor;
  };
  const auto same = [&](const std::shared_ptr<Tensor> &a,
                        const std::shared_ptr<Tensor> &b) {
    auto x = a->To(Device());
    auto y = b->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    ASSERT_EQ(x.SizeInBytes(), y.SizeInBytes());
    EXPECT_EQ(std::memcmp(x.DataPtr(), y.DataPtr(), x.SizeInBytes()), 0);
  };
  auto p = make(kSize);
  auto q = make(kSize + 1)->Narrow(0, 1, kSize);
  auto g = make(kSize);
  p->set_grad(g);
  q->set_grad(g);
  // The offset forces the reference through the scalar fallback.
  optimizers::Adam candidate(std::vector<std::shared_ptr<Tensor>>{p});
  optimizers::Adam reference(std::vector<std::shared_ptr<Tensor>>{q});
  auto step = [&] {
    candidate.Step();
    reference.Step();
    same(p, q);
  };
  step();
  step();
  g->Narrow(0, kSize - 1, 1)->Fill(1.f);
  step();
  g->Fill(0.f);
  step();
  auto donor = make(kSize);
  optimizers::Adam other(std::vector<std::shared_ptr<Tensor>>{donor});
  auto saved = other.StateDict();
  saved.at("adam.m.0")->Fill(0.25f);
  saved.at("adam.v.0")->Fill(0.125f);
  candidate.LoadStateDict(saved);
  reference.LoadStateDict(saved);
  step();
  saved.at("adam.m.0")->Fill(0.f);
  saved.at("adam.v.0")->Fill(0.f);
  candidate.LoadStateDict(saved);
  reference.LoadStateDict(saved);
  step();
  // An optimizer copy can expose the same physical moments.
  auto copy = candidate;
  auto alias = copy.StateDict();
  auto ref = reference.StateDict();
  alias.at("adam.m.0")->Fill(-0.125f);
  alias.at("adam.v.0")->Fill(0.0625f);
  ref.at("adam.m.0")->Fill(-0.125f);
  ref.at("adam.v.0")->Fill(0.0625f);
  step();
  same(alias.at("adam.m.0"), ref.at("adam.m.0"));
  same(alias.at("adam.v.0"), ref.at("adam.v.0"));
}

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

// ---------- SGD ----------
TEST_P(OptimizerStateTest, SGDStateDictEmpty) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  auto sgd = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{{param}}, 0.01);
  EXPECT_TRUE(sgd->StateDict().empty());
}

INFINI_TRAIN_REGISTER_TEST(OptimizerStateTest);
