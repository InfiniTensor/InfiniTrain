#include <stddef.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/dropout.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class VisionModulesTest : public infini_train::test::InfiniTrainTest {};

TEST_P(VisionModulesTest, BatchNorm2dTrainEvalAndStateDict) {
  nn::BatchNorm2d bn(4, 1e-5f, 0.1f, true, true, GetDevice());
  bn.Train();
  EXPECT_TRUE(bn.is_training());

  auto state = bn.StateDict();
  EXPECT_TRUE(state.contains("weight"));
  EXPECT_TRUE(state.contains("bias"));
  EXPECT_TRUE(state.contains("running_mean"));
  EXPECT_TRUE(state.contains("running_var"));
  EXPECT_TRUE(state.contains("num_batches_tracked"));
  EXPECT_EQ(state.at("num_batches_tracked")->Dtype(), DataType::kINT64);

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 4, 2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  x->Fill(2.0f);
  auto y_train = bn.Forward({x})[0];
  EXPECT_EQ(y_train->Dims(), (std::vector<int64_t>{2, 4, 2, 2}));
  auto dy_train = std::make_shared<Tensor>(y_train->Dims(), DataType::kFLOAT32,
                                           GetDevice());
  dy_train->Fill(1.0f);
  y_train->Backward(dy_train);

  auto nb_cpu = state.at("num_batches_tracked")->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  EXPECT_EQ(*static_cast<const int64_t *>(nb_cpu.DataPtr()), 1);

  bn.Eval();
  EXPECT_FALSE(bn.is_training());
  auto y_eval = bn.Forward({x})[0];
  EXPECT_EQ(y_eval->Dims(), (std::vector<int64_t>{2, 4, 2, 2}));
  nb_cpu = bn.StateDict().at("num_batches_tracked")->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  EXPECT_EQ(*static_cast<const int64_t *>(nb_cpu.DataPtr()), 1);
}

TEST_P(VisionModulesTest, DropoutTrainEvalModeToggle) {
  nn::Dropout drop(0.5f);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 16},
                                    DataType::kFLOAT32, GetDevice(), true);
  x->Fill(3.0f);

  drop.Eval();
  auto y_eval = drop.Forward({x})[0];
  test::ExpectTensorNear(y_eval, std::vector<float>(32, 3.0f), 1e-6f);

  drop.Train();
  auto y_train = drop.Forward({x})[0];
  auto dy_train = std::make_shared<Tensor>(y_train->Dims(), DataType::kFLOAT32,
                                           GetDevice());
  dy_train->Fill(1.0f);
  y_train->Backward(dy_train);
  EXPECT_NE(x->grad(), nullptr);
}

TEST_P(VisionModulesTest, SGDMomentumWeightDecayAndStateDict) {
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                                    GetDevice(), true);
  w->Fill(10.0f);
  optimizers::SGD opt({w}, 0.1f, 0.9f, 0.1f, false);

  auto ones = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                       DataType::kFLOAT32, GetDevice());
  ones->Fill(1.0f);

  // Step 1: d(2*w)/dw = 2 -> g_wd=2 + 0.1*10 = 3.0 -> w = 9.7
  opt.ZeroGrad();
  auto l1 = std::make_shared<autograd::MulScalar>(2.0f)->Apply({w})[0];
  l1->Backward(ones);
  opt.Step();
  test::ExpectTensorNear(w, std::vector<float>{9.7f}, 1e-5f);

  // Step 2: g_wd=2 + 0.1*9.7 = 2.97 -> buf=0.9*3.0+2.97=5.67 -> w = 9.133
  opt.ZeroGrad();
  auto l2 = std::make_shared<autograd::MulScalar>(2.0f)->Apply({w})[0];
  l2->Backward(ones);
  opt.Step();
  test::ExpectTensorNear(w, std::vector<float>{9.133f}, 1e-4f);

  auto opt_state = opt.StateDict();
  EXPECT_TRUE(opt_state.contains("sgd.initialized"));
  EXPECT_TRUE(opt_state.contains("sgd.momentum.0"));
}

TEST_P(VisionModulesTest, MiniConvResidualPipelineForwardBackwardStep) {
  std::vector<std::shared_ptr<nn::Module>> stem_layers;
  stem_layers.push_back(
      std::make_shared<nn::Conv2d>(3, 8, 3, 1, 1, 1, 1, false, GetDevice()));
  stem_layers.push_back(std::make_shared<nn::BatchNorm2d>(8, 1e-5f, 0.1f, true,
                                                          true, GetDevice()));
  stem_layers.push_back(std::make_shared<nn::ReLU6>());
  stem_layers.push_back(std::make_shared<nn::MaxPool2d>(2, 2, 0));
  auto stem = std::make_shared<nn::Sequential>(std::move(stem_layers));

  auto dw_conv =
      std::make_shared<nn::Conv2d>(8, 8, 3, 1, 1, 1, 8, false, GetDevice());
  auto pw_conv =
      std::make_shared<nn::Conv2d>(8, 8, 1, 1, 0, 1, 1, false, GetDevice());
  auto pool = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  auto fc = std::make_shared<nn::Linear>(8, 4, true, GetDevice());

  std::vector<std::shared_ptr<Tensor>> params;
  for (const auto &p : stem->Parameters()) {
    params.push_back(p);
  }
  for (const auto &p : dw_conv->Parameters()) {
    params.push_back(p);
  }
  for (const auto &p : pw_conv->Parameters()) {
    params.push_back(p);
  }
  for (const auto &p : fc->Parameters()) {
    params.push_back(p);
  }

  optimizers::SGD opt(params, 0.05f, 0.9f, 1e-4f);
  nn::CrossEntropyLoss criterion;

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 8, 8},
                                    DataType::kFLOAT32, GetDevice());
  x->Fill(0.5f);
  auto y_cpu = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kINT64, Device());
  auto *yp = static_cast<int64_t *>(y_cpu->DataPtr());
  yp[0] = 1;
  yp[1] = 3;
  auto y = std::make_shared<Tensor>(y_cpu->To(GetDevice()));

  auto run_step = [&](bool use_autocast) {
    opt.ZeroGrad();
    std::shared_ptr<Tensor> h;
    std::shared_ptr<Tensor> loss;
    if (use_autocast) {
      AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
      h = stem->Forward({x})[0];
      auto res = pw_conv->Forward(dw_conv->Forward({h}))[0];
      h = std::make_shared<autograd::Add>()->Apply({h, res})[0];
      h = pool->Forward({h})[0]->Flatten(1);
      auto logits = fc->Forward({h})[0];
      loss = criterion.Forward({logits, y})[0];
    } else {
      h = stem->Forward({x})[0];
      auto res = pw_conv->Forward(dw_conv->Forward({h}))[0];
      h = std::make_shared<autograd::Add>()->Apply({h, res})[0];
      h = pool->Forward({h})[0]->Flatten(1);
      auto logits = fc->Forward({h})[0];
      loss = criterion.Forward({logits, y})[0];
    }
    loss->Backward();
    for (const auto &p : params) {
      EXPECT_NE(p->grad(), nullptr);
    }
    opt.Step();
  };

  run_step(false);
  if (GetDevice().IsCUDA()) {
    run_step(true);
  }
}

TEST_P(VisionModulesTest, NativeCheckpointSavesAndRestoresBNAndSGDMomentum) {
  auto build_net = [this]() {
    std::vector<std::shared_ptr<nn::Module>> layers;
    layers.push_back(
        std::make_shared<nn::Conv2d>(3, 4, 3, 1, 1, 1, 1, false, GetDevice()));
    layers.push_back(std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true,
                                                       true, GetDevice()));
    layers.push_back(std::make_shared<nn::ReLU>());
    layers.push_back(std::make_shared<nn::AdaptiveAvgPool2d>(1));
    return std::make_shared<nn::Sequential>(std::move(layers));
  };

  auto to_named_list = [](const nn::Module &m) {
    NamedParameterList out;
    for (const auto &kv : m.NamedParameters()) {
      out.emplace_back(kv.first, kv.second);
    }
    return out;
  };

  auto net1 = build_net();
  net1->Train();
  auto opt1 = std::make_shared<optimizers::SGD>(to_named_list(*net1), 0.05f,
                                                0.9f, 5e-4f, false);
  auto sched1 = CreateLRScheduler(
      opt1, TrainingLRSchedulerConfig{.lr_decay_style = "cosine",
                                      .lr = 0.05f,
                                      .min_lr = 0.0f,
                                      .lr_decay_iters = 10});

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4, 4},
                                    DataType::kFLOAT32, GetDevice());
  x->Fill(0.75f);

  opt1->ZeroGrad();
  auto y1 = net1->Forward({x})[0];
  auto dy =
      std::make_shared<Tensor>(y1->Dims(), DataType::kFLOAT32, GetDevice());
  dy->Fill(1.0f);
  y1->Backward(dy);
  opt1->Step();
  sched1->Step();

  const std::filesystem::path ckpt_dir =
      std::filesystem::temp_directory_path() /
      (std::string("infini_train_vision_ckpt_") +
       (GetDevice().IsCUDA() ? "cuda" : "cpu"));
  std::filesystem::remove_all(ckpt_dir);

  TrainerState saved_state;
  saved_state.global_step = 1;
  saved_state.consumed_train_samples = 2;
  Checkpoint::Save(ckpt_dir, *net1, opt1.get(), saved_state, sched1.get());

  auto net2 = build_net();
  net2->Train();
  auto opt2 = std::make_shared<optimizers::SGD>(to_named_list(*net2), 0.05f,
                                                0.9f, 5e-4f, false);
  auto sched2 = CreateLRScheduler(
      opt2, TrainingLRSchedulerConfig{.lr_decay_style = "cosine",
                                      .lr = 0.05f,
                                      .min_lr = 0.0f,
                                      .lr_decay_iters = 10});
  TrainerState loaded_state;
  Checkpoint::Load(ckpt_dir, *net2, opt2.get(), loaded_state, sched2.get());

  EXPECT_EQ(loaded_state.global_step, 1);
  EXPECT_NEAR(sched2->learning_rate(), sched1->learning_rate(), 1e-6f);

  auto sd1 = net1->StateDict();
  auto sd2 = net2->StateDict();
  for (const auto &[k, t1] : sd1) {
    ASSERT_TRUE(sd2.contains(k));
    auto c1 = t1->To(Device());
    auto c2 = sd2.at(k)->To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    if (c1.Dtype() == DataType::kINT64) {
      EXPECT_EQ(*static_cast<const int64_t *>(c1.DataPtr()),
                *static_cast<const int64_t *>(c2.DataPtr()));
    } else {
      const float *p1 = static_cast<const float *>(c1.DataPtr());
      const float *p2 = static_cast<const float *>(c2.DataPtr());
      for (size_t i = 0; i < c1.NumElements(); ++i) {
        EXPECT_NEAR(p1[i], p2[i], 1e-6f) << "mismatch at key=" << k;
      }
    }
  }

  // Next step from net1 vs resumed net2 must remain identical.
  opt1->ZeroGrad();
  opt2->ZeroGrad();
  auto n1 = net1->Forward({x})[0];
  auto n2 = net2->Forward({x})[0];
  n1->Backward(dy);
  n2->Backward(dy);
  opt1->Step();
  opt2->Step();

  auto out1 = n1->To(Device());
  auto out2 = n2->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const float *op1 = static_cast<const float *>(out1.DataPtr());
  const float *op2 = static_cast<const float *>(out2.DataPtr());
  for (size_t i = 0; i < out1.NumElements(); ++i) {
    EXPECT_NEAR(op1[i], op2[i], 1e-6f);
  }

  std::filesystem::remove_all(ckpt_dir);
}

INFINI_TRAIN_REGISTER_TEST(VisionModulesTest);
