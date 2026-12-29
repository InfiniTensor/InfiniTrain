#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <stdexcept>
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

namespace {
std::shared_ptr<Tensor> Filled(Device device, float value) {
  auto t = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32,
                                    device);
  t->Fill(value);
  return t;
}

int64_t StepCount(const optimizers::Adam &adam) {
  return *static_cast<const int64_t *>(
      adam.StateDict().at("adam.t")->ReadLayout().data);
}
}  // namespace

TEST_P(OptimizerStepTest, ReviewAdamCountsOnlyDefinedGradientsAcrossRestore) {
  auto p = Filled(GetDevice(), 1);
  auto q = Filled(GetDevice(), 3);
  optimizers::Adam adam(NamedParameterList{{"p", p}, {"q", q}}, 0.1);
  adam.Step();
  p->set_grad(Filled(GetDevice(), 1));
  adam.Step();
  test::ExpectTensorFloatEqual(p, 0.9f);
  test::ExpectTensorFloatEqual(q, 3);
  adam.ZeroGrad();
  q->set_grad(Filled(GetDevice(), 2));
  optimizers::Adam restored(NamedParameterList{{"q", q}, {"p", p}}, 0.1);
  restored.LoadStateDict(adam.StateDict());
  restored.Step();
  test::ExpectTensorFloatEqual(q, 2.9f);
  p->set_grad(Filled(GetDevice(), 0));
  restored.Step();
  // A defined zero decays both moments and advances p to its second update.
  const double expected =
      0.9 - 0.1 * (0.9 / 1.9) / (std::sqrt(0.999 / 1.999) + 1e-8);
  test::ExpectTensorFloatEqual(p, static_cast<float>(expected));
  test::ExpectTensorFloatEqual(q, 2.8f);
}

TEST_P(OptimizerStepTest, ReviewAdamInvalidCheckpointPreservesAllState) {
  auto p = Filled(GetDevice(), 1);
  auto q = Filled(GetDevice(), 2);
  optimizers::Adam adam(NamedParameterList{{"p", p}, {"q", q}});
  auto state = adam.StateDict();
  auto first = state.at("adam.m.p");
  const auto version = first->StorageVersion();
  state.at("adam.m.p") = Filled(GetDevice(), 7);
  const auto valid = state.at("adam.m.q");
  state.at("adam.m.q") = std::make_shared<Tensor>(
      std::vector<int64_t>{3}, DataType::kFLOAT32, GetDevice());
  EXPECT_THROW(adam.LoadStateDict(state), std::logic_error);
  test::ExpectTensorFloatEqual(first, 0);
  state.at("adam.m.q") = valid;
  const auto bad_step = [&](const std::vector<int64_t> &dims, DataType type,
                            int value) {
    auto step = std::make_shared<Tensor>(dims, type);
    step->Fill(value);
    state.at("adam.t") = step;
    EXPECT_THROW(adam.LoadStateDict(state), std::logic_error);
    EXPECT_EQ(StepCount(adam), 0);
    EXPECT_EQ(first->StorageVersion(), version);
    test::ExpectTensorFloatEqual(adam.StateDict().at("adam.m.p"), 0);
  };
  bad_step({}, DataType::kINT64, -1);
  bad_step({1}, DataType::kINT64, -1);
  bad_step({}, DataType::kFLOAT64, -1);
  bad_step({1}, DataType::kINT64, 1);
  bad_step({}, DataType::kFLOAT64, 1);

  state.at("adam.t") = adam.StateDict().at("adam.t");
  auto count =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kINT64);
  state["adam.t.q"] = count;
  for (int value : {-1, 1}) {
    count->Fill(value);
    EXPECT_THROW(adam.LoadStateDict(state), std::logic_error);
    EXPECT_EQ(StepCount(adam), 0);
    EXPECT_EQ(first->StorageVersion(), version);
    EXPECT_EQ(adam.StateDict().at("adam.m.p"), first);
    test::ExpectTensorFloatEqual(first, 0);
  }
}

TEST_P(OptimizerStepTest, ReviewRejectInvalidSkippedTargetsBeforeWriting) {
  auto p = Filled(GetDevice(), 1);
  auto q = Filled(GetDevice(), 2);
  auto version = p->StorageVersion();
  p->set_grad(Filled(GetDevice(), 1));
  NamedParameterList params{{"p", p}, {"q", q}};
  optimizers::SGD sgd(params, 0.1f);
  optimizers::Adam adam(params);
  {
    auto read = q->ReadLayout();
    EXPECT_THROW(sgd.Step(), std::logic_error);
    EXPECT_THROW(adam.Step(), std::logic_error);
  }
  for (const auto &key : {"adam.m.q", "adam.v.q"}) {
    auto read = adam.StateDict().at(key)->ReadLayout();
    EXPECT_THROW(adam.Step(), std::logic_error);
  }
  for (auto bad :
       {std::make_shared<Tensor>(),
        std::make_shared<Tensor>(q->Dims(), DataType::kINT64, GetDevice())}) {
    optimizers::SGD invalid(NamedParameterList{{"p", p}, {"bad", bad}}, 0.1f);
    EXPECT_THROW(invalid.Step(), std::logic_error);
  }
  EXPECT_EQ(p->StorageVersion(), version);
  EXPECT_EQ(StepCount(adam), 0);
  test::ExpectTensorFloatEqual(p, 1);
}

TEST_P(OptimizerStepTest, ReviewEmptySelfAliasHasNoWritableElements) {
  auto p = std::make_shared<Tensor>(std::vector<int64_t>{0}, DataType::kFLOAT32,
                                    GetDevice());
  p->set_grad(p->Detach());
  NamedParameterList params{{"p", p}};
  optimizers::SGD sgd(params, 0.1f);
  optimizers::Adam adam(params);
  EXPECT_NO_THROW(sgd.Step());
  EXPECT_NO_THROW(adam.Step());
  EXPECT_EQ(p->StorageVersion(), 0);
}

TEST_P(OptimizerStepTest, ReviewAdamDoublePrecision) {
  const auto scalar = [&](double value) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                      DataType::kFLOAT64, GetDevice());
    t->CopyFromHost(&value, sizeof(value));
    return t;
  };
  const auto read = [](const auto &t) {
    const auto cpu = t->To(Device());
    return *static_cast<const double *>(cpu.DataPtr());
  };
  auto p = scalar(1.0 / 3.0);
  optimizers::Adam adam(NamedParameterList{{"p", p}}, 0.01);
  EXPECT_DOUBLE_EQ(adam.learning_rate(), 0.01);
  adam.set_learning_rate(0.01);
  EXPECT_DOUBLE_EQ(adam.learning_rate(), 0.01);
  double w = 1.0 / 3.0, m = 0, v = 0;
  int step = 0;
  for (double g : {0.712345678901234, -1.35792468013579}) {
    p->set_grad(scalar(g));
    if (!IsAccelerator()) {
      EXPECT_THROW(adam.Step(), std::logic_error);
      EXPECT_EQ(read(p), w);
      continue;
    }
    adam.Step();
    ++step;
    m = 0.9 * m + 0.1 * g;
    v = 0.999 * v + 0.001 * g * g;
    w -= 0.01 * (m / (1 - std::pow(0.9, step))) /
         (std::sqrt(v / (1 - std::pow(0.999, step))) + 1e-8);
    EXPECT_NEAR(read(p), w, 1e-12);
    EXPECT_NEAR(read(adam.StateDict().at("adam.m.p")), m, 1e-12);
    EXPECT_NEAR(read(adam.StateDict().at("adam.v.p")), v, 1e-12);
  }
}

TEST_P(OptimizerStepTest, ReviewAdamLoadStateDictValidationAndCompatibility) {
  auto p = Filled(GetDevice(), 1);
  auto q = Filled(GetDevice(), 2);
  optimizers::Adam adam(NamedParameterList{{"p", p}, {"q", q}}, 0.1);
  p->set_grad(Filled(GetDevice(), 1));
  adam.Step();  // t=1, steps[p]=1, steps[q]=0
  adam.ZeroGrad();
  const auto baseline = adam.StateDict();
  const auto mp_handle = baseline.at("adam.m.p");
  const auto mp_version = mp_handle->StorageVersion();

  auto expect_preserved = [&] {
    const auto cur = adam.StateDict();
    EXPECT_EQ(StepCount(adam), 1);
    EXPECT_EQ(cur.at("adam.m.p"), mp_handle);
    EXPECT_EQ(mp_handle->StorageVersion(), mp_version);
    test::ExpectTensorFloatEqual(mp_handle, 0.1f);
    ASSERT_TRUE(cur.contains("adam.t.q"));
    EXPECT_EQ(
        *static_cast<const int64_t *>(cur.at("adam.t.q")->ReadLayout().data),
        0);
  };

  // Missing required keys.
  for (const auto &missing : {"adam.t", "adam.m.p", "adam.v.p"}) {
    auto bad = baseline;
    bad.erase(missing);
    EXPECT_THROW(adam.LoadStateDict(bad), std::out_of_range);
    expect_preserved();
  }

  // Null tensor entries (including optional per-parameter step).
  for (const auto &key : {"adam.t", "adam.m.p", "adam.v.p", "adam.t.q"}) {
    auto bad = baseline;
    bad[key] = nullptr;
    EXPECT_THROW(adam.LoadStateDict(bad), std::invalid_argument);
    expect_preserved();
  }

  // Invalid per-parameter step dtype or non-scalar shape.
  for (const auto &[dims, dtype] :
       std::initializer_list<std::pair<std::vector<int64_t>, DataType>>{
           {{}, DataType::kFLOAT64},
           {{}, DataType::kFLOAT32},
           {{1}, DataType::kINT64}}) {
    auto bad = baseline;
    auto step = std::make_shared<Tensor>(dims, dtype);
    step->Fill(0);
    bad["adam.t.q"] = step;
    EXPECT_THROW(adam.LoadStateDict(bad), std::invalid_argument);
    expect_preserved();
  }

  // Borrowed source tensors in state_dict (moment and step).
  for (const auto &key : {"adam.m.q", "adam.t"}) {
    auto bad = baseline;
    bad["adam.m.p"] = Filled(GetDevice(), 7);
    {
      auto borrowed = bad.at(key)->ReadLayout();
      EXPECT_THROW(adam.LoadStateDict(bad), std::logic_error);
    }
    expect_preserved();
  }

  // Self-reload from live StateDict() must succeed without self-aliasing error.
  EXPECT_NO_THROW(adam.LoadStateDict(adam.StateDict()));
  EXPECT_EQ(StepCount(adam), 1);
  test::ExpectTensorFloatEqual(adam.StateDict().at("adam.m.p"), 0.1f);
  ASSERT_TRUE(adam.StateDict().contains("adam.t.q"));
  EXPECT_EQ(*static_cast<const int64_t *>(
                adam.StateDict().at("adam.t.q")->ReadLayout().data),
            0);

  // Unnamed Adam per-parameter step roundtrip.
  {
    auto u0 = Filled(GetDevice(), 1);
    auto u1 = Filled(GetDevice(), 3);
    optimizers::Adam unnamed(std::vector<std::shared_ptr<Tensor>>{u0, u1}, 0.1);
    u1->set_grad(Filled(GetDevice(), 1));
    unnamed.Step();  // t=1, steps[0]=0, steps[1]=1
    unnamed.ZeroGrad();
    const auto unnamed_state = unnamed.StateDict();
    EXPECT_TRUE(unnamed_state.contains("adam.t.0"));
    EXPECT_FALSE(unnamed_state.contains("adam.t.1"));

    optimizers::Adam restored(std::vector<std::shared_ptr<Tensor>>{u0, u1},
                              0.1);
    restored.LoadStateDict(unnamed_state);
    u0->set_grad(Filled(GetDevice(), 1));
    restored.Step();
    test::ExpectTensorFloatEqual(u0, 0.9f);
  }

  // Legacy checkpoint without per-parameter step keys defaults steps_[i] to t_.
  {
    auto lp = Filled(GetDevice(), 1);
    auto lq = Filled(GetDevice(), 2);
    optimizers::Adam legacy(NamedParameterList{{"p", lp}, {"q", lq}}, 0.1);
    auto state = legacy.StateDict();
    auto step2 =
        std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kINT64);
    const int64_t two = 2;
    step2->CopyFromHost(&two, sizeof(two));
    state["adam.t"] = step2;
    ASSERT_FALSE(state.contains("adam.t.p"));
    ASSERT_FALSE(state.contains("adam.t.q"));
    legacy.LoadStateDict(state);

    lp->set_grad(Filled(GetDevice(), 1));
    legacy.Step();
    const double expected =
        1.0 - 0.1 * (0.1 / (1.0 - std::pow(0.9, 3))) /
                  (std::sqrt(0.001 / (1.0 - std::pow(0.999, 3))) + 1e-8);
    test::ExpectTensorFloatEqual(lp, static_cast<float>(expected));
    const auto after = legacy.StateDict();
    EXPECT_FALSE(after.contains("adam.t.p"));
    ASSERT_TRUE(after.contains("adam.t.q"));
    EXPECT_EQ(
        *static_cast<const int64_t *>(after.at("adam.t.q")->ReadLayout().data),
        2);
  }
}

INFINI_TRAIN_REGISTER_TEST(OptimizerStepTest);
