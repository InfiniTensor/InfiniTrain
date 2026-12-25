#include <stdint.h>

#include <cmath>
#include <memory>
#include <numbers>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class SgdMomentumAndCosineLrTest : public test::InfiniTrainTest {};

TEST_P(SgdMomentumAndCosineLrTest,
       MatchesPyTorchCoupledWeightDecayAndMomentumAcrossSteps) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice(), true);
  {
    std::vector<float> p_init = {2.0f, -1.0f};
    param->CopyFrom(
        Tensor(p_init.data(), {2}, DataType::kFLOAT32, GetDevice()));
  }

  constexpr float kLr = 0.1f;
  constexpr float kMom = 0.9f;
  constexpr float kDamp = 0.2f;
  constexpr float kWd = 0.05f;

  optimizers::SGD sgd({{"conv.weight", param}}, kLr, kMom, kDamp, kWd,
                      /*nesterov=*/false);
  EXPECT_TRUE(sgd.StateDict().empty());

  // Step 1: d_p = g + wd * p = [0.5 + 0.1, -0.4 - 0.05] = [0.6, -0.45]
  // is_first_step: buf_1 = d_p = [0.6, -0.45]
  // p_1 = p_0 - lr * buf_1 = [2.0 - 0.06, -1.0 + 0.045] = [1.94, -0.955]
  auto g1 = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                     DataType::kFLOAT32, GetDevice());
  {
    std::vector<float> g1_vals = {0.5f, -0.4f};
    g1->CopyFrom(Tensor(g1_vals.data(), {2}, DataType::kFLOAT32, GetDevice()));
  }
  param->set_grad(g1);
  sgd.Step();

  test::ExpectTensorNear(param, std::vector<float>{1.94f, -0.955f}, 1e-6f);
  // Verify param->grad() was NOT mutated in-place by weight_decay / momentum!
  test::ExpectTensorNear(param->grad(), std::vector<float>{0.5f, -0.4f}, 1e-6f);

  const auto sd1 = sgd.StateDict();
  ASSERT_TRUE(sd1.contains("sgd.momentum_buffer.conv.weight"));
  test::ExpectTensorNear(sd1.at("sgd.momentum_buffer.conv.weight"),
                         std::vector<float>{0.6f, -0.45f}, 1e-6f);

  // Step 2: d_p = g2 + wd * p_1 = [1.097, 0.15225]
  // buf_2 = 0.9 * [0.6, -0.45] + 0.8 * [1.097, 0.15225] = [1.4176, -0.2832]
  // p_2 = p_1 - 0.1 * buf_2 = [1.79824, -0.92668]
  auto g2 = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                     DataType::kFLOAT32, GetDevice());
  {
    std::vector<float> g2_vals = {1.0f, 0.2f};
    g2->CopyFrom(Tensor(g2_vals.data(), {2}, DataType::kFLOAT32, GetDevice()));
  }
  param->set_grad(g2);
  sgd.Step();

  test::ExpectTensorNear(param, std::vector<float>{1.79824f, -0.92668f}, 1e-5f);
}

TEST_P(SgdMomentumAndCosineLrTest, SupportsNesterovAndStateDictRoundTrip) {
  auto p1 = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                     DataType::kFLOAT32, GetDevice(), true);
  p1->Fill(1.0f);
  auto g = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32,
                                    GetDevice());
  g->Fill(0.5f);

  optimizers::SGD sgd1({{"w", p1}}, 0.1f, 0.9f, 0.0f, 1e-3f, /*nesterov=*/true);
  p1->set_grad(g);
  sgd1.Step();

  auto p2 = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                     DataType::kFLOAT32, GetDevice(), true);
  p2->CopyFrom(p1);
  optimizers::SGD sgd2({{"w", p2}}, 0.1f, 0.9f, 0.0f, 1e-3f, /*nesterov=*/true);
  sgd2.LoadStateDict(sgd1.StateDict());

  p1->set_grad(g);
  p2->set_grad(g);
  sgd1.Step();
  sgd2.Step();

  auto p1_cpu = p1->To(Device());
  auto p2_cpu = p2->To(Device());
  const auto *v1 = static_cast<const float *>(p1_cpu.DataPtr());
  const auto *v2 = static_cast<const float *>(p2_cpu.DataPtr());
  EXPECT_FLOAT_EQ(v1[0], v2[0]);
  EXPECT_FLOAT_EQ(v1[1], v2[1]);
}

TEST_P(SgdMomentumAndCosineLrTest,
       CosineAnnealingLrMatchesClosedFormAndSerializesExactState) {
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                        DataType::kFLOAT32, GetDevice(), true);
  param->Fill(1.0f);

  constexpr float kBaseLr = 0.1f;
  constexpr float kEtaMin = 0.001f;
  constexpr int64_t kTMax = 20;

  auto opt_ref = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, kBaseLr, 0.9f);
  auto sched_ref = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      opt_ref, kTMax, kEtaMin);

  for (int64_t t = 0; t <= kTMax; ++t) {
    const double expected =
        kEtaMin +
        0.5 * (kBaseLr - kEtaMin) *
            (1.0 + std::cos(std::numbers::pi * static_cast<double>(t) /
                            static_cast<double>(kTMax)));
    EXPECT_NEAR(opt_ref->learning_rate(), static_cast<float>(expected), 1e-6f)
        << "Mismatch at step " << t;
    if (t < kTMax) {
      sched_ref->Step();
    }
  }

  // Verify mid-schedule state dict save & load
  auto opt_a = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, kBaseLr, 0.9f);
  auto sched_a = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      opt_a, kTMax, kEtaMin);
  for (int i = 0; i < 7; ++i) {
    sched_a->Step();
  }
  const auto saved_state = sched_a->StateDict();

  auto opt_b = std::make_shared<optimizers::SGD>(
      std::vector<std::shared_ptr<Tensor>>{param}, kBaseLr, 0.9f);
  auto sched_b = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      opt_b, kTMax, kEtaMin);
  sched_b->LoadStateDict(saved_state);

  for (int i = 7; i < 25; ++i) {
    sched_a->Step();
    sched_b->Step();
    EXPECT_FLOAT_EQ(opt_a->learning_rate(), opt_b->learning_rate());
  }
}

INFINI_TRAIN_REGISTER_TEST(SgdMomentumAndCosineLrTest);
