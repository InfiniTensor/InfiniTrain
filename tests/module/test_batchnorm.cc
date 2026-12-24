#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {
std::shared_ptr<Tensor> MakeTensor(const std::vector<int64_t> &dims,
                                   const std::vector<float> &values,
                                   bool requires_grad, const Device &device) {
  auto tensor =
      std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, device);
  if (requires_grad) {
    tensor->RequiresGrad();
  }
  return tensor;
}

std::vector<float> ReadFloats(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  const float *data = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(data, data + cpu.NumElements());
}

int64_t ReadInt64Scalar(const std::shared_ptr<Tensor> &tensor) {
  auto cpu = tensor->To(Device());
  EXPECT_EQ(cpu.NumElements(), 1u);
  return *static_cast<const int64_t *>(cpu.DataPtr());
}

std::shared_ptr<Tensor> SumAll(const std::shared_ptr<Tensor> &tensor) {
  auto loss = tensor;
  while (!loss->Dims().empty()) {
    loss = loss->Sum(0, false);
  }
  return loss;
}
}  // namespace

class BatchNorm2dModuleTest : public test::InfiniTrainTest {};

TEST_P(BatchNorm2dModuleTest, StateDictUsesPyTorchLayoutAndDtypes) {
  nn::BatchNorm2d bn(3, 1e-5f, 0.1f, /*affine=*/true,
                     /*track_running_stats=*/true, GetDevice());

  auto state_dict = bn.StateDict();
  ASSERT_EQ(state_dict.size(), 5u);
  EXPECT_TRUE(state_dict.contains(nn::BatchNorm2d::kParamWeightName));
  EXPECT_TRUE(state_dict.contains(nn::BatchNorm2d::kParamBiasName));
  EXPECT_TRUE(state_dict.contains(nn::BatchNorm2d::kBufferRunningMeanName));
  EXPECT_TRUE(state_dict.contains(nn::BatchNorm2d::kBufferRunningVarName));
  EXPECT_TRUE(
      state_dict.contains(nn::BatchNorm2d::kBufferNumBatchesTrackedName));

  // LoadStateDict validates shape and dtype, so the counter must be the same
  // 0-dim int64 scalar as torch.nn.BatchNorm2d.
  const auto &counter =
      state_dict.at(nn::BatchNorm2d::kBufferNumBatchesTrackedName);
  EXPECT_EQ(counter->Dtype(), DataType::kINT64);
  EXPECT_TRUE(counter->Dims().empty());
  EXPECT_EQ(ReadInt64Scalar(counter), 0);

  test::ExpectTensorNear(state_dict.at(nn::BatchNorm2d::kParamWeightName),
                         std::vector<float>(3, 1.0f), 0.0f);
  test::ExpectTensorNear(state_dict.at(nn::BatchNorm2d::kParamBiasName),
                         std::vector<float>(3, 0.0f), 0.0f);
  test::ExpectTensorNear(state_dict.at(nn::BatchNorm2d::kBufferRunningMeanName),
                         std::vector<float>(3, 0.0f), 0.0f);
  test::ExpectTensorNear(state_dict.at(nn::BatchNorm2d::kBufferRunningVarName),
                         std::vector<float>(3, 1.0f), 0.0f);
}

TEST_P(BatchNorm2dModuleTest, TrainUpdatesStatisticsAndCounterEvalDoesNot) {
  ONLY_CPU();  // CUDA BatchNorm2d kernels are not implemented yet.

  nn::BatchNorm2d bn(1, 1e-5f, 0.1f, /*affine=*/true,
                     /*track_running_stats=*/true, GetDevice());
  auto input =
      MakeTensor({2, 1, 1, 2}, {1.0f, 3.0f, 2.0f, 4.0f}, true, GetDevice());

  auto first = bn({input});
  EXPECT_EQ(ReadInt64Scalar(bn.StateDict().at(
                nn::BatchNorm2d::kBufferNumBatchesTrackedName)),
            1);
  // running = 0.9 * initial + 0.1 * statistic; running_var starts at 1 and
  // the variance statistic is the unbiased one.
  const float unbiased = 1.25f * 4.0f / 3.0f;
  const float expected_var_after_first = 0.9f + 0.1f * unbiased;
  test::ExpectTensorNear(
      bn.StateDict().at(nn::BatchNorm2d::kBufferRunningMeanName), {0.25f},
      1e-5f);
  test::ExpectTensorNear(
      bn.StateDict().at(nn::BatchNorm2d::kBufferRunningVarName),
      {expected_var_after_first}, 1e-5f);

  auto second = bn({input});
  EXPECT_EQ(ReadInt64Scalar(bn.StateDict().at(
                nn::BatchNorm2d::kBufferNumBatchesTrackedName)),
            2);
  test::ExpectTensorNear(
      bn.StateDict().at(nn::BatchNorm2d::kBufferRunningMeanName), {0.475f},
      1e-5f);
  test::ExpectTensorNear(
      bn.StateDict().at(nn::BatchNorm2d::kBufferRunningVarName),
      {0.9f * expected_var_after_first + 0.1f * unbiased}, 1e-5f);

  const auto mean_before_eval =
      ReadFloats(bn.StateDict().at(nn::BatchNorm2d::kBufferRunningMeanName));
  const auto var_before_eval =
      ReadFloats(bn.StateDict().at(nn::BatchNorm2d::kBufferRunningVarName));

  bn.Eval();
  auto evaluation = bn({input});
  EXPECT_EQ(ReadInt64Scalar(bn.StateDict().at(
                nn::BatchNorm2d::kBufferNumBatchesTrackedName)),
            2)
      << "num_batches_tracked must only advance in training mode";
  EXPECT_EQ(
      ReadFloats(bn.StateDict().at(nn::BatchNorm2d::kBufferRunningMeanName)),
      mean_before_eval);
  EXPECT_EQ(
      ReadFloats(bn.StateDict().at(nn::BatchNorm2d::kBufferRunningVarName)),
      var_before_eval);

  // Evaluation normalizes with the running statistics, not the batch ones.
  const float invstd = 1.0f / std::sqrt(var_before_eval[0] + 1e-5f);
  test::ExpectTensorNear(evaluation[0],
                         {(1.0f - mean_before_eval[0]) * invstd,
                          (3.0f - mean_before_eval[0]) * invstd,
                          (2.0f - mean_before_eval[0]) * invstd,
                          (4.0f - mean_before_eval[0]) * invstd},
                         1e-5f);

  bn.Train();
  bn({input});
  EXPECT_EQ(ReadInt64Scalar(bn.StateDict().at(
                nn::BatchNorm2d::kBufferNumBatchesTrackedName)),
            3);
}

TEST_P(BatchNorm2dModuleTest, AffineFalseKeepsRunningStatisticsInTheirSlots) {
  ONLY_CPU();  // CUDA BatchNorm2d kernels are not implemented yet.

  // Regression test: with affine=false the module used to push only three
  // operands, so running_mean/running_var landed in the weight/bias slots.
  // Training normalizes with the batch statistics, so channels {1, 3} and
  // {2, 4} normalize to {-1, 1} each; the buggy wiring treats the default
  // running_mean (0) as weight and produces the constant 1.
  nn::BatchNorm2d bn(2, 1e-4f, 0.1f, /*affine=*/false,
                     /*track_running_stats=*/true, GetDevice());
  auto input =
      MakeTensor({2, 2, 1, 1}, {1.0f, 2.0f, 3.0f, 4.0f}, true, GetDevice());

  auto outputs = bn({input});
  const float invstd = 1.0f / std::sqrt(1.0f + 1e-4f);
  test::ExpectTensorNear(outputs[0], {-invstd, -invstd, invstd, invstd}, 1e-5f);
  EXPECT_FALSE(bn.StateDict().contains(nn::BatchNorm2d::kParamWeightName));

  auto loss = SumAll(outputs[0]);
  loss->Backward();
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dims(), input->Dims());
  for (float value : ReadFloats(input->grad())) {
    EXPECT_TRUE(std::isfinite(value));
  }
}

TEST_P(BatchNorm2dModuleTest, AllAffineAndTrackingCombinationsForward) {
  ONLY_CPU();  // CUDA BatchNorm2d kernels are not implemented yet.

  auto input = MakeTensor({2, 2, 1, 2},
                          {1.0f, 3.0f, 2.0f, 4.0f, -1.0f, 0.0f, 2.0f, 5.0f},
                          false, GetDevice());
  for (bool affine : {true, false}) {
    for (bool track_running_stats : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "affine=" << affine
                   << " track_running_stats=" << track_running_stats);
      nn::BatchNorm2d bn(2, 1e-5f, 0.1f, affine, track_running_stats,
                         GetDevice());
      // Without running statistics the layer must ignore Eval() and keep
      // using the batch statistics.
      bn.Eval();
      auto outputs = bn({input});
      ASSERT_EQ(outputs.size(), 1u);
      EXPECT_EQ(outputs[0]->Dims(), input->Dims());

      auto state_dict = bn.StateDict();
      EXPECT_EQ(state_dict.contains(nn::BatchNorm2d::kParamWeightName), affine);
      EXPECT_EQ(state_dict.contains(nn::BatchNorm2d::kParamBiasName), affine);
      EXPECT_EQ(state_dict.contains(nn::BatchNorm2d::kBufferRunningMeanName),
                track_running_stats);
      EXPECT_EQ(state_dict.contains(nn::BatchNorm2d::kBufferRunningVarName),
                track_running_stats);
      EXPECT_EQ(
          state_dict.contains(nn::BatchNorm2d::kBufferNumBatchesTrackedName),
          track_running_stats);
    }
  }
}

TEST_P(BatchNorm2dModuleTest, BackwardProducesParameterAndInputGradients) {
  ONLY_CPU();  // CUDA BatchNorm2d kernels are not implemented yet.

  nn::BatchNorm2d bn(2, 1e-5f, 0.1f, /*affine=*/true,
                     /*track_running_stats=*/true, GetDevice());
  auto input = MakeTensor({2, 2, 1, 2},
                          {1.0f, 3.0f, 2.0f, 4.0f, -1.0f, 0.0f, 2.0f, 5.0f},
                          true, GetDevice());

  auto outputs = bn({input});
  auto loss = SumAll(outputs[0]);
  loss->Backward();

  auto weight = bn.parameter(nn::BatchNorm2d::kParamWeightName);
  auto bias = bn.parameter(nn::BatchNorm2d::kParamBiasName);
  ASSERT_NE(input->grad(), nullptr);
  ASSERT_NE(weight->grad(), nullptr);
  ASSERT_NE(bias->grad(), nullptr);
  EXPECT_EQ(weight->grad()->Dims(), weight->Dims());
  EXPECT_EQ(bias->grad()->Dims(), bias->Dims());
  // Constant weight => per-channel sum of grad_input is zero.
  const auto grad = ReadFloats(input->grad());
  EXPECT_NEAR(grad[0] + grad[1] + grad[4] + grad[5], 0.0f, 1e-4f);
  EXPECT_NEAR(grad[2] + grad[3] + grad[6] + grad[7], 0.0f, 1e-4f);
}

TEST_P(BatchNorm2dModuleTest, LoadStateDictRoundTripsCounterAndStatistics) {
  ONLY_CPU();  // CUDA BatchNorm2d kernels are not implemented yet.

  nn::BatchNorm2d source(2, 1e-5f, 0.1f, true, true, GetDevice());
  auto input = MakeTensor({2, 2, 1, 2},
                          {1.0f, 3.0f, 2.0f, 4.0f, -1.0f, 0.0f, 2.0f, 5.0f},
                          false, GetDevice());
  source({input});
  source({input});
  // Evaluation must not advance the counter, so the saved value stays 2.
  source.Eval();
  source({input});
  auto state_dict = source.StateDict();

  nn::BatchNorm2d target(2, 1e-5f, 0.1f, true, true, GetDevice());
  target.LoadStateDict(state_dict);

  auto target_state = target.StateDict();
  ASSERT_EQ(target_state.size(), state_dict.size());
  for (const auto &[name, tensor] : state_dict) {
    SCOPED_TRACE(name);
    ASSERT_TRUE(target_state.contains(name));
    EXPECT_EQ(target_state.at(name)->Dtype(), tensor->Dtype());
    EXPECT_EQ(target_state.at(name)->Dims(), tensor->Dims());
  }
  EXPECT_EQ(ReadInt64Scalar(
                target_state.at(nn::BatchNorm2d::kBufferNumBatchesTrackedName)),
            2);
}

TEST_P(BatchNorm2dModuleTest, TrainModeRecursesThroughContainers) {
  auto bn = std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.1f, true, true,
                                              GetDevice());
  nn::Sequential model(std::vector<std::shared_ptr<nn::Module>>{bn});

  model.Eval();
  EXPECT_FALSE(model.is_training());
  EXPECT_FALSE(bn->is_training());
  model.Train();
  EXPECT_TRUE(bn->is_training());
}

INFINI_TRAIN_REGISTER_TEST(BatchNorm2dModuleTest);
