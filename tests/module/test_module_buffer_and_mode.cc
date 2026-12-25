#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/shard_spec.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace {

using namespace infini_train;

class BufferTestModule : public nn::Module {
 public:
  explicit BufferTestModule(Device device) {
    parameters_["weight"] = std::make_shared<Tensor>(
        std::vector<int64_t>{4}, DataType::kFLOAT32, device, true);
    parameters_["weight"]->Fill(1.5f);

    auto p_buf = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                          DataType::kFLOAT32, device, false);
    p_buf->Fill(2.5f);
    RegisterBuffer("running_mean", p_buf, /*persistent=*/true);

    auto np_buf = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                           DataType::kFLOAT32, device, false);
    np_buf->Fill(9.0f);
    RegisterBuffer("workspace_cache", np_buf, /*persistent=*/false);

    auto int_buf = std::make_shared<Tensor>(std::vector<int64_t>{},
                                            DataType::kINT64, device, false);
    nn::init::Zeros(int_buf);
    RegisterBuffer("step_counter", int_buf, /*persistent=*/true);
  }

  void AddChild(const std::string &name, std::shared_ptr<nn::Module> child) {
    modules_[name] = std::move(child);
  }
};

}  // namespace

class ModuleBufferAndModeTest : public test::InfiniTrainTest {};

TEST_P(ModuleBufferAndModeTest,
       ParametersExcludeBuffersWhileStateDictKeepsPersistentBuffers) {
  auto root = std::make_shared<BufferTestModule>(GetDevice());
  auto child = std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true, true,
                                                 GetDevice());
  root->AddChild("bn", child);

  const auto params = root->Parameters();
  // root.weight + bn.weight + bn.bias = 3 trainable parameters
  EXPECT_EQ(params.size(), 3u);

  const auto named_buffers = root->NamedBuffers();
  // root: running_mean, step_counter, workspace_cache; bn: running_mean,
  // running_var -> 5 total buffers
  ASSERT_EQ(named_buffers.size(), 5u);
  EXPECT_EQ(named_buffers[0].first, "running_mean");
  EXPECT_EQ(named_buffers[1].first, "step_counter");
  EXPECT_EQ(named_buffers[2].first, "workspace_cache");
  EXPECT_EQ(named_buffers[3].first, "bn.running_mean");
  EXPECT_EQ(named_buffers[4].first, "bn.running_var");

  const auto state_dict = root->StateDict();
  EXPECT_TRUE(state_dict.contains("weight"));
  EXPECT_TRUE(state_dict.contains("running_mean"));
  EXPECT_TRUE(state_dict.contains("step_counter"));
  EXPECT_FALSE(state_dict.contains("workspace_cache"));
  EXPECT_TRUE(state_dict.contains("bn.running_mean"));
  EXPECT_TRUE(state_dict.contains("bn.running_var"));

  const auto sharded = root->BuildShardedStateDict();
  EXPECT_TRUE(sharded.tensors.contains("running_mean"));
  EXPECT_FALSE(sharded.tensors.contains("workspace_cache"));
  EXPECT_TRUE(sharded.tensors.contains("bn.running_var"));
}

TEST_P(ModuleBufferAndModeTest,
       ToDtypeCastsFloatingBuffersButPreservesIntegerBuffers) {
  auto mod = std::make_shared<BufferTestModule>(GetDevice());
  mod->To(DataType::kBFLOAT16);

  EXPECT_EQ(mod->parameter("weight")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(mod->buffer("running_mean")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(mod->buffer("workspace_cache")->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(mod->buffer("step_counter")->Dtype(), DataType::kINT64);
}

TEST_P(ModuleBufferAndModeTest, RecursiveTrainAndEvalPropagateToAllChildren) {
  auto seq = std::make_shared<nn::Sequential>();
  auto conv =
      std::make_shared<nn::Conv2d>(3, 4, 3, 1, 1, 1, 1, false, GetDevice());
  auto bn = std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true, true,
                                              GetDevice());
  auto relu = std::make_shared<nn::ReLU>();
  seq->AddModule("conv", conv);
  seq->AddModule("bn", bn);
  seq->AddModule("relu", relu);

  EXPECT_TRUE(seq->IsTraining());
  EXPECT_TRUE(bn->IsTraining());

  seq->Eval();
  EXPECT_FALSE(seq->IsTraining());
  EXPECT_FALSE(conv->IsTraining());
  EXPECT_FALSE(bn->IsTraining());
  EXPECT_FALSE(relu->IsTraining());

  seq->Train(true);
  EXPECT_TRUE(seq->IsTraining());
  EXPECT_TRUE(bn->IsTraining());
}

TEST_P(ModuleBufferAndModeTest,
       SequentialForwardDoesNotMutateCallerInputVector) {
  std::vector<std::shared_ptr<nn::Module>> layers;
  layers.push_back(
      std::make_shared<nn::Conv2d>(2, 4, 3, 1, 1, 1, 1, true, GetDevice()));
  layers.push_back(std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true, true,
                                                     GetDevice()));
  layers.push_back(std::make_shared<nn::ReLU6>());
  layers.push_back(std::make_shared<nn::MaxPool2d>(2, 2, 0));
  layers.push_back(std::make_shared<nn::AdaptiveAvgPool2d>(1, 1));
  layers.push_back(std::make_shared<nn::Flatten>(1, -1));
  layers.push_back(std::make_shared<nn::Linear>(4, 3, true, GetDevice()));
  nn::Sequential seq(std::move(layers));

  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 2, 8, 8},
                                    DataType::kFLOAT32, GetDevice(), true);
  nn::init::Normal(x, 0.0f, 1.0f);
  const std::vector<std::shared_ptr<Tensor>> caller_inputs = {x};

  auto out = seq(caller_inputs);
  ASSERT_EQ(caller_inputs.size(), 1u);
  EXPECT_EQ(caller_inputs[0].get(), x.get());
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0]->Dims(), (std::vector<int64_t>{2, 3}));
}

TEST_P(ModuleBufferAndModeTest,
       BatchNorm2dUpdatesRunningStatsInTrainAndFreezesInEval) {
  auto bn = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.2f, true, true,
                                              GetDevice());
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 2, 4, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  x->Fill(3.0f);

  bn->Eval();
  auto y_eval = (*bn)({x})[0];
  EXPECT_EQ(bn->num_batches_tracked(), 0);
  test::ExpectTensorNear(bn->buffer("running_mean"), 0.0f, 1e-6f);
  test::ExpectTensorNear(bn->buffer("running_var"), 1.0f, 1e-6f);

  bn->Train(true);
  auto y_train = (*bn)({x})[0];
  EXPECT_EQ(bn->num_batches_tracked(), 1);
  // Constant input 3.0 -> batch_mean = 3.0 -> running_mean = 0.2 * 3.0 = 0.6
  test::ExpectTensorNear(bn->buffer("running_mean"), 0.6f, 1e-5f);
  // Constant input -> unbiased var = 0.0 -> running_var = 0.8 * 1.0 = 0.8
  test::ExpectTensorNear(bn->buffer("running_var"), 0.8f, 1e-5f);
  (void)y_eval;
  (void)y_train;
}

TEST_P(ModuleBufferAndModeTest, KaimingNormalMatchesExpectedFanOutStd) {
  nn::init::ManualSeed(2026);
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{64, 32, 3, 3},
                                    DataType::kFLOAT32, GetDevice());
  nn::init::KaimingNormal(w, 0.0f, nn::init::KaimingMode::kFanOut,
                          nn::init::NonLinearityType::kReLU);
  auto w_cpu = w->To(Device());
  const auto *ptr = static_cast<const float *>(w_cpu.DataPtr());
  double sum = 0.0;
  double sq_sum = 0.0;
  const size_t n = w_cpu.NumElements();
  for (size_t i = 0; i < n; ++i) {
    sum += ptr[i];
    sq_sum += static_cast<double>(ptr[i]) * ptr[i];
  }
  const double mean = sum / static_cast<double>(n);
  const double std_val =
      std::sqrt(sq_sum / static_cast<double>(n) - mean * mean);
  // fan_out = 64 * 3 * 3 = 576; gain(relu) = sqrt(2); std = sqrt(2 / 576)
  const double expected_std = std::sqrt(2.0 / 576.0);
  EXPECT_NEAR(mean, 0.0, 5e-3);
  EXPECT_NEAR(std_val, expected_std, 5e-3);
}

TEST_P(ModuleBufferAndModeTest,
       UnbackwardedForwardAndAutocastBFloat16DeliverMasterGrads) {
  auto conv =
      std::make_shared<nn::Conv2d>(2, 4, 3, 1, 1, 1, 1, false, GetDevice());
  auto bn = std::make_shared<nn::BatchNorm2d>(4, 1e-5f, 0.1f, true, true,
                                              GetDevice());
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 2, 4, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  nn::init::Normal(x, 0.0f, 1.0f);

  // Run two forward-only passes without Backward() or NoGradGuard; destructor
  // cleanup must release leaf grad_accumulator dependency counts.
  for (int i = 0; i < 2; ++i) {
    auto c_tmp = (*conv)({x})[0];
    auto y_tmp = (*bn)({c_tmp})[0];
    (void)y_tmp;
  }

  for (auto &p : conv->Parameters()) {
    p->ZeroGrad();
  }
  for (auto &p : bn->Parameters()) {
    p->ZeroGrad();
  }
  x->ZeroGrad();

  AutocastGuard amp(GetDevice().type(), DataType::kBFLOAT16);
  auto c_amp = (*conv)({x})[0];
  EXPECT_EQ(c_amp->Dtype(), DataType::kBFLOAT16);
  auto y_amp = (*bn)({c_amp})[0];
  ASSERT_EQ(y_amp->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(bn->buffer("running_mean")->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(bn->buffer("running_var")->Dtype(), DataType::kFLOAT32);

  // Pass 1: backward with upstream grad matching y_amp dtype (BF16).
  auto dy_bf16 =
      std::make_shared<Tensor>(y_amp->Dims(), DataType::kBFLOAT16, GetDevice());
  dy_bf16->Fill(0.25f);
  y_amp->Backward(dy_bf16);

  ASSERT_NE(conv->parameter("weight")->grad(), nullptr);
  EXPECT_EQ(conv->parameter("weight")->grad()->Dtype(), DataType::kFLOAT32);
  ASSERT_NE(bn->parameter("weight")->grad(), nullptr);
  EXPECT_EQ(bn->parameter("weight")->grad()->Dtype(), DataType::kFLOAT32);

  // Pass 2: FP32 downstream op (Exp) feeding backward into BF16 BatchNorm2d,
  // plus direct mixed (BF16 input, FP32 grad_output) kernel call.
  for (auto &p : conv->Parameters()) {
    p->ZeroGrad();
  }
  for (auto &p : bn->Parameters()) {
    p->ZeroGrad();
  }
  x->ZeroGrad();
  auto c_amp2 = (*conv)({x})[0];
  auto y_amp2 = (*bn)({c_amp2})[0];
  ASSERT_EQ(y_amp2->Dtype(), DataType::kBFLOAT16);
  auto z_f32 = std::make_shared<autograd::Exp>()->Apply({y_amp2})[0];
  ASSERT_EQ(z_f32->Dtype(), DataType::kFLOAT32);
  auto dy_f32 =
      std::make_shared<Tensor>(z_f32->Dims(), DataType::kFLOAT32, GetDevice());
  dy_f32->Fill(0.25f);
  z_f32->Backward(dy_f32);

  ASSERT_NE(conv->parameter("weight")->grad(), nullptr);
  EXPECT_EQ(conv->parameter("weight")->grad()->Dtype(), DataType::kFLOAT32);
  ASSERT_NE(bn->parameter("weight")->grad(), nullptr);
  EXPECT_EQ(bn->parameter("weight")->grad()->Dtype(), DataType::kFLOAT32);

  // Direct mixed-dtype BatchNorm2dBackward (BF16 input, FP32 grad_output).
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                            DataType::kFLOAT32, GetDevice());
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                              DataType::kFLOAT32, GetDevice());
  save_mean->Fill(0.0f);
  save_invstd->Fill(1.0f);
  auto [dx_mix, dw_mix, db_mix, bwd_mode_mix] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>, int>>(
              {GetDevice().type(), "BatchNorm2dBackward"}, c_amp2->Detach(),
              dy_f32, bn->parameter("weight"), save_mean, save_invstd, true,
              true, true, true, 1e-5f, 0);
  EXPECT_EQ(bwd_mode_mix, 0);
  ASSERT_NE(dx_mix, nullptr);
  EXPECT_EQ(dx_mix->Dtype(), DataType::kFLOAT32);
  ASSERT_NE(dw_mix, nullptr);
  EXPECT_EQ(dw_mix->Dtype(), DataType::kFLOAT32);
  ASSERT_NE(db_mix, nullptr);
  EXPECT_EQ(db_mix->Dtype(), DataType::kFLOAT32);

  ASSERT_NE(conv->parameter("weight")->grad(), nullptr);
  EXPECT_EQ(conv->parameter("weight")->grad()->Dtype(), DataType::kFLOAT32);
  ASSERT_NE(bn->parameter("weight")->grad(), nullptr);
  EXPECT_EQ(bn->parameter("weight")->grad()->Dtype(), DataType::kFLOAT32);
}

INFINI_TRAIN_REGISTER_TEST(ModuleBufferAndModeTest);
