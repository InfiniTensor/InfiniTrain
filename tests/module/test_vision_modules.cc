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
  EXPECT_TRUE(opt_state.contains("sgd.initialized.0"));
  EXPECT_TRUE(opt_state.contains("sgd.momentum.0"));
}

TEST_P(VisionModulesTest, SGDNamedStateDictReorderedPartialGrad) {
  auto make_param = [&](float init_val) {
    auto t = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                      DataType::kFLOAT32, GetDevice(), true);
    t->Fill(init_val);
    return t;
  };
  auto ones = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                       DataType::kFLOAT32, GetDevice());
  ones->Fill(1.0f);

  // Continuous reference ordered as (A, B).
  auto a_ref = make_param(10.0f);
  auto b_ref = make_param(5.0f);
  optimizers::SGD opt_ref(NamedParameterList{{"A", a_ref}, {"B", b_ref}}, 0.1f,
                          0.9f, 0.0f, false);

  // Save/restore path initially ordered as (A, B).
  auto a1 = make_param(10.0f);
  auto b1 = make_param(5.0f);
  optimizers::SGD opt1(NamedParameterList{{"A", a1}, {"B", b1}}, 0.1f, 0.9f,
                       0.0f, false);

  // Step 1: only A receives gradient 2.0; B has no gradient.
  opt_ref.ZeroGrad(true);
  opt1.ZeroGrad(true);
  std::make_shared<autograd::MulScalar>(2.0f)->Apply({a_ref})[0]->Backward(
      ones);
  std::make_shared<autograd::MulScalar>(2.0f)->Apply({a1})[0]->Backward(ones);
  opt_ref.Step();
  opt1.Step();

  const auto saved = opt1.StateDict();
  ASSERT_TRUE(saved.contains("sgd.momentum.A"));
  ASSERT_TRUE(saved.contains("sgd.momentum.B"));
  ASSERT_TRUE(saved.contains("sgd.initialized.A"));
  ASSERT_TRUE(saved.contains("sgd.initialized.B"));
  EXPECT_EQ(*static_cast<const uint8_t *>(
                saved.at("sgd.initialized.A")->To(Device()).DataPtr()),
            1u);
  EXPECT_EQ(*static_cast<const uint8_t *>(
                saved.at("sgd.initialized.B")->To(Device()).DataPtr()),
            0u);

  // Restore into a named SGD with reversed parameter order (B, A).
  auto a2 = make_param(10.0f);
  auto b2 = make_param(5.0f);
  a2->CopyFrom(a1);
  b2->CopyFrom(b1);
  optimizers::SGD opt2(NamedParameterList{{"B", b2}, {"A", a2}}, 0.1f, 0.9f,
                       0.0f, false);
  opt2.LoadStateDict(saved);

  // Step 2: give A gradient 1.0 (B still null). With momentum=0.9, update
  // direction must be 0.9*2 + 1 = 2.8 (w_A = 9.8 - 0.28 = 9.52), not 1.0.
  opt_ref.ZeroGrad(true);
  opt2.ZeroGrad(true);
  std::make_shared<autograd::MulScalar>(1.0f)->Apply({a_ref})[0]->Backward(
      ones);
  std::make_shared<autograd::MulScalar>(1.0f)->Apply({a2})[0]->Backward(ones);
  opt_ref.Step();
  opt2.Step();

  test::ExpectTensorNear(a_ref, std::vector<float>{9.52f}, 1e-5f);
  test::ExpectTensorNear(a2, std::vector<float>{9.52f}, 1e-5f);
  test::ExpectTensorNear(b2, std::vector<float>{5.0f}, 1e-5f);

  const auto sd_ref_step2 = opt_ref.StateDict();
  const auto sd_res_step2 = opt2.StateDict();
  test::ExpectTensorNear(sd_res_step2.at("sgd.momentum.A"),
                         std::vector<float>{2.8f}, 1e-5f);
  test::ExpectTensorNear(sd_ref_step2.at("sgd.momentum.A"),
                         std::vector<float>{2.8f}, 1e-5f);
  EXPECT_EQ(*static_cast<const uint8_t *>(
                sd_res_step2.at("sgd.initialized.A")->To(Device()).DataPtr()),
            1u);
  EXPECT_EQ(*static_cast<const uint8_t *>(
                sd_res_step2.at("sgd.initialized.B")->To(Device()).DataPtr()),
            0u);

  // Step 3: give both A (grad 0.5) and B (first-ever grad 3.0) gradients and
  // verify both weights and momentum buffers match continuous training.
  opt_ref.ZeroGrad(true);
  opt2.ZeroGrad(true);
  std::make_shared<autograd::MulScalar>(0.5f)->Apply({a_ref})[0]->Backward(
      ones);
  std::make_shared<autograd::MulScalar>(3.0f)->Apply({b_ref})[0]->Backward(
      ones);
  std::make_shared<autograd::MulScalar>(0.5f)->Apply({a2})[0]->Backward(ones);
  std::make_shared<autograd::MulScalar>(3.0f)->Apply({b2})[0]->Backward(ones);
  opt_ref.Step();
  opt2.Step();

  const auto sd_ref_step3 = opt_ref.StateDict();
  const auto sd_res_step3 = opt2.StateDict();
  auto a_ref_cpu = a_ref->To(Device());
  auto b_ref_cpu = b_ref->To(Device());
  auto ma_ref_cpu = sd_ref_step3.at("sgd.momentum.A")->To(Device());
  auto mb_ref_cpu = sd_ref_step3.at("sgd.momentum.B")->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  test::ExpectTensorNear(
      a2, std::vector<float>{*static_cast<const float *>(a_ref_cpu.DataPtr())},
      1e-5f);
  test::ExpectTensorNear(
      b2, std::vector<float>{*static_cast<const float *>(b_ref_cpu.DataPtr())},
      1e-5f);
  test::ExpectTensorNear(
      sd_res_step3.at("sgd.momentum.A"),
      std::vector<float>{*static_cast<const float *>(ma_ref_cpu.DataPtr())},
      1e-5f);
  test::ExpectTensorNear(
      sd_res_step3.at("sgd.momentum.B"),
      std::vector<float>{*static_cast<const float *>(mb_ref_cpu.DataPtr())},
      1e-5f);
}

TEST_P(VisionModulesTest, SGDStateDictMismatchAndInvalidDeviceLRRejected) {
  ONLY_CPU();

  auto a = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                                    Device(), true);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                                    Device(), true);
  a->Fill(1.0f);
  b->Fill(2.0f);
  optimizers::SGD opt_ab(NamedParameterList{{"A", a}, {"B", b}}, 0.1f, 0.9f,
                         0.0f, false);
  const auto saved = opt_ab.StateDict();

  // Mismatched parameter name fails explicitly.
  EXPECT_DEATH(
      {
        optimizers::SGD opt_ac(NamedParameterList{{"A", a}, {"C", b}}, 0.1f,
                               0.9f, 0.0f, false);
        opt_ac.LoadStateDict(saved);
      },
      "Missing optimizer state");

  // Extra unexpected entries in state_dict fail explicitly.
  EXPECT_DEATH(
      {
        optimizers::SGD opt_a(NamedParameterList{{"A", a}}, 0.1f, 0.9f, 0.0f,
                              false);
        opt_a.LoadStateDict(saved);
      },
      "Unexpected SGD optimizer state entries");

  // Unsupported device learning rate combinations are rejected before capture.
  EXPECT_DEATH(
      {
        auto lr_bf16 = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                                DataType::kBFLOAT16, Device());
        opt_ab.SetDeviceLearningRate(lr_bf16);
      },
      "kFLOAT32");
  EXPECT_DEATH(
      {
        auto lr_vec = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                               DataType::kFLOAT32, Device());
        opt_ab.SetDeviceLearningRate(lr_vec);
      },
      "1-element scalar");
  EXPECT_DEATH(
      {
        auto lr_cpu = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                               DataType::kFLOAT32, Device());
        opt_ab.SetDeviceLearningRate(lr_cpu);
      },
      "CUDA tensor");
}

TEST_P(VisionModulesTest, SGDDeviceLearningRateSmallParamCountsGraphReplay) {
  SKIP_CPU();
  auto *impl = core::GetDeviceGuardImpl(GetDevice().type());
  if (!impl->SupportsGraphCapture()) {
    GTEST_SKIP() << "backend does not support graph capture";
  }

  for (int num_params = 1; num_params <= 4; ++num_params) {
    for (int mode = 0; mode < 2; ++mode) {
      const bool with_momentum = (mode == 1);
      const float momentum = with_momentum ? 0.9f : 0.0f;
      const float weight_decay = with_momentum ? 5e-4f : 0.0f;

      std::vector<std::shared_ptr<Tensor>> p_graph;
      std::vector<std::shared_ptr<Tensor>> p_ref;
      std::vector<std::shared_ptr<Tensor>> ones;
      std::vector<float> scales;
      p_graph.reserve(num_params);
      p_ref.reserve(num_params);
      ones.reserve(num_params);
      scales.reserve(num_params);
      for (int i = 0; i < num_params; ++i) {
        const int64_t len = (i == 0) ? 1 : (4 * i + 1);
        auto pg = std::make_shared<Tensor>(
            std::vector<int64_t>{len}, DataType::kFLOAT32, GetDevice(), true);
        auto pr = std::make_shared<Tensor>(
            std::vector<int64_t>{len}, DataType::kFLOAT32, GetDevice(), true);
        auto o = std::make_shared<Tensor>(std::vector<int64_t>{len},
                                          DataType::kFLOAT32, GetDevice());
        pg->Fill(10.0f + static_cast<float>(i));
        pr->Fill(10.0f + static_cast<float>(i));
        o->Fill(1.0f);
        p_graph.push_back(pg);
        p_ref.push_back(pr);
        ones.push_back(o);
        scales.push_back(1.0f + 0.5f * static_cast<float>(i));
      }

      optimizers::SGD opt_graph(p_graph, 0.1f, momentum, weight_decay, false);
      optimizers::SGD opt_ref(p_ref, 0.1f, momentum, weight_decay, false);

      auto run_eager_step = [&](optimizers::SGD &opt,
                                const std::vector<std::shared_ptr<Tensor>> &ps,
                                float lr) {
        opt.set_learning_rate(lr);
        opt.ZeroGrad(true);
        for (int i = 0; i < num_params; ++i) {
          auto loss = std::make_shared<autograd::MulScalar>(scales[i])->Apply(
              {ps[i]})[0];
          loss->Backward(ones[i]);
        }
        opt.Step();
        opt.ZeroGrad(true);
      };

      if (with_momentum) {
        run_eager_step(opt_graph, p_graph, 0.1f);
        run_eager_step(opt_ref, p_ref, 0.1f);
      } else {
        // Warm up caching allocator pool before CUDA Graph capture.
        opt_graph.ZeroGrad(true);
        for (int i = 0; i < num_params; ++i) {
          auto loss = std::make_shared<autograd::MulScalar>(scales[i])->Apply(
              {p_graph[i]})[0];
          loss->Backward(ones[i]);
        }
        opt_graph.ZeroGrad(true);
      }

      auto lr_dev = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                             DataType::kFLOAT32, GetDevice());
      lr_dev->Fill(0.1f);

      auto *stream = impl->GetStream(GetDevice());
      impl->SynchronizeStream(stream);
      opt_graph.SetDeviceLearningRate(lr_dev);
      impl->GraphBeginCapture(stream);
      {
        opt_graph.ZeroGrad(true);
        for (int i = 0; i < num_params; ++i) {
          auto loss = std::make_shared<autograd::MulScalar>(scales[i])->Apply(
              {p_graph[i]})[0];
          loss->Backward(ones[i]);
        }
        opt_graph.Step();
        opt_graph.ZeroGrad(true);
      }
      void *graph_exec = impl->GraphEndCaptureAndInstantiate(stream);
      opt_graph.SetDeviceLearningRate(nullptr);
      ASSERT_NE(graph_exec, nullptr);

      const std::vector<float> replay_lrs = {0.0f, 0.1f, 0.25f, 0.0f};
      for (const float lr : replay_lrs) {
        lr_dev->Fill(lr);
        impl->GraphLaunch(graph_exec, stream);
        run_eager_step(opt_ref, p_ref, lr);
        impl->SynchronizeStream(stream);
        for (int i = 0; i < num_params; ++i) {
          const int64_t len = (i == 0) ? 1 : (4 * i + 1);
          auto ref_cpu = p_ref[i]->To(Device());
          const float *ref_ptr = static_cast<const float *>(ref_cpu.DataPtr());
          std::vector<float> expected(ref_ptr, ref_ptr + len);
          test::ExpectTensorNear(p_graph[i], expected, 1e-5f);
        }
      }

      impl->SynchronizeStream(stream);
      impl->GraphDestroy(graph_exec);
    }
  }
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
