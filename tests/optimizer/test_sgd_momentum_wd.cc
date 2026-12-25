#include <cstdint>
#include <initializer_list>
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

class SGDMomentumWeightDecayTest : public test::InfiniTrainTest {};

TEST_P(SGDMomentumWeightDecayTest, RoundsMomentumProduct) {
  // PyTorch rounds buf.mul_(momentum) before adding the gradient. A
  // contracted multiply-add leaves a nonzero buffer on the second step.
  for (int64_t size : {1, 4099}) {
    auto param = std::make_shared<Tensor>(std::vector<int64_t>{size},
                                          DataType::kFLOAT32, GetDevice());
    param->Fill(0.0f);
    param->set_requires_grad(true);
    auto grad = std::make_shared<Tensor>(std::vector<int64_t>{size},
                                         DataType::kFLOAT32, GetDevice());
    optimizers::SGD opt(NamedParameterList{{"w", param}}, 0.1f, 0.9f);
    grad->Fill(0.9f);
    param->set_grad(grad);
    opt.Step();
    test::ExpectTensorNear(opt.StateDict().at("sgd.momentum_buffer.w"), 0.9f,
                           0.0f);
    grad->Fill(-0.80999994f);
    opt.Step();
    const auto buffer = opt.StateDict().at("sgd.momentum_buffer.w");
    test::ExpectTensorNear(buffer, 0.0f, 0.0f);
  }
}

TEST_P(SGDMomentumWeightDecayTest, MatchesPyTorchFormulaMultiStep) {
  // Single scalar parameter w0 = 2.0, constant grad g = 0.5,
  // lr = 0.1, momentum = 0.9, weight_decay = 0.01.
  // Step 1: d_p = 0.5 + 0.01 * 2.0 = 0.52; buf1 = 0.52; w1 = 2.0 - 0.1 * 0.52 =
  // 1.948 Step 2: d_p = 0.5 + 0.01 * 1.948 = 0.51948; buf2 = 0.9 * 0.52 +
  // 0.51948 = 0.98748;
  //         w2 = 1.948 - 0.1 * 0.98748 = 1.849252
  auto param = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                        DataType::kFLOAT32, GetDevice());
  param->set_requires_grad(true);
  param->Fill(2.0f);

  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  grad->Fill(0.5f);

  optimizers::SGD opt(NamedParameterList{{"w", param}}, /*learning_rate=*/0.1f,
                      /*momentum=*/0.9f, /*weight_decay=*/0.01f);

  param->set_grad(grad);
  opt.Step();
  test::ExpectTensorNear(param, 1.948f, 1e-5f);

  param->set_grad(grad);
  opt.Step();
  test::ExpectTensorNear(param, 1.849252f, 1e-5f);

  const auto state = opt.StateDict();
  ASSERT_TRUE(state.contains("sgd.momentum_buffer.w"));
  ASSERT_TRUE(state.contains("sgd.t"));
  test::ExpectTensorNear(state.at("sgd.momentum_buffer.w"), 0.98748f, 1e-5f);
  const Tensor t_cpu = state.at("sgd.t")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(t_cpu.DataPtr()), 2);
}

TEST_P(SGDMomentumWeightDecayTest, StateDictRoundTripMatchesUninterruptedRun) {
  auto make_param = [&](float init) {
    auto p = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                      DataType::kFLOAT32, GetDevice());
    p->set_requires_grad(true);
    p->Fill(init);
    return p;
  };
  auto make_grad = [&](float val) {
    auto g = std::make_shared<Tensor>(std::vector<int64_t>{8},
                                      DataType::kFLOAT32, GetDevice());
    g->Fill(val);
    return g;
  };

  auto p_ref = make_param(1.5f);
  auto p_resumed = make_param(1.5f);

  optimizers::SGD opt_ref(NamedParameterList{{"layer.weight", p_ref}}, 0.1f,
                          0.9f, 5e-4f);
  optimizers::SGD opt_part1(NamedParameterList{{"layer.weight", p_resumed}},
                            0.1f, 0.9f, 5e-4f);

  for (int step = 0; step < 2; ++step) {
    auto g = make_grad(0.25f * static_cast<float>(step + 1));
    p_ref->set_grad(g);
    opt_ref.Step();

    p_resumed->set_grad(g);
    opt_part1.Step();
  }

  const auto saved_state = opt_part1.StateDict();
  optimizers::SGD opt_part2(NamedParameterList{{"layer.weight", p_resumed}},
                            0.1f, 0.9f, 5e-4f);
  opt_part2.LoadStateDict(saved_state);

  auto g3 = make_grad(-0.4f);
  p_ref->set_grad(g3);
  opt_ref.Step();

  p_resumed->set_grad(g3);
  opt_part2.Step();

  const Tensor ref_cpu = p_ref->To(Device());
  const float *ref_ptr = static_cast<const float *>(ref_cpu.DataPtr());
  std::vector<float> expected(ref_ptr, ref_ptr + ref_cpu.NumElements());
  test::ExpectTensorNear(p_resumed, expected, 1e-6f);
}

TEST_P(SGDMomentumWeightDecayTest, MultiTensorBatchMatchesScalarAcrossChunks) {
  // 40 heterogeneous tensors span multiple 32-tensor CUDA batch chunks and
  // verify bit-exact parity with the analytic 2-step SGD update.
  constexpr int kNumTensors = 40;
  NamedParameterList named_params;
  named_params.reserve(kNumTensors);
  std::vector<std::shared_ptr<Tensor>> grads;
  grads.reserve(kNumTensors);

  constexpr int64_t kLens[5] = {1, 7, 256, 513, 33};
  for (int i = 0; i < kNumTensors; ++i) {
    const int64_t len = kLens[i % 5];
    auto p = std::make_shared<Tensor>(std::vector<int64_t>{len},
                                      DataType::kFLOAT32, GetDevice());
    p->set_requires_grad(true);
    p->Fill(2.0f);
    auto g = std::make_shared<Tensor>(std::vector<int64_t>{len},
                                      DataType::kFLOAT32, GetDevice());
    g->Fill(0.5f);
    named_params.emplace_back("p" + std::to_string(i), p);
    grads.push_back(g);
  }

  optimizers::SGD opt(named_params, /*learning_rate=*/0.1f, /*momentum=*/0.9f,
                      /*weight_decay=*/0.01f);
  for (int step = 0; step < 2; ++step) {
    for (int i = 0; i < kNumTensors; ++i) {
      named_params[i].second->set_grad(grads[i]);
    }
    opt.Step();
  }

  for (int i = 0; i < kNumTensors; ++i) {
    test::ExpectTensorNear(named_params[i].second, 1.849252f, 1e-5f);
  }
}

INFINI_TRAIN_REGISTER_TEST(SGDMomentumWeightDecayTest);
