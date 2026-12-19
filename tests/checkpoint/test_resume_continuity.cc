#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <filesystem>
#include <locale>
#include <memory>
#include <numbers>
#include <ostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/checkpoint_manager.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

constexpr int64_t kTotalSteps = 20;
constexpr int64_t kLocalBatchSize = 4;

struct RunState {
  std::shared_ptr<nn::Linear> model;
  std::shared_ptr<optimizers::SGD> optimizer;
  std::shared_ptr<LRScheduler> scheduler;
  std::mt19937 rng{42};
};

RunState MakeRun(Device device) {
  RunState run;
  run.model = std::make_shared<nn::Linear>(3, 2, true, device);
  // Deterministic initial parameters: nn::Linear consumes the framework
  // global generator, which is not part of the training-side RNG state.
  for (const auto &[key, tensor] : run.model->StateDict()) {
    tensor->Fill(key.find("bias") != std::string::npos ? -0.25f : 0.5f);
  }
  run.optimizer = std::make_shared<optimizers::SGD>(
      run.model->NamedParameters(), 0.01f, 0.9f);
  run.scheduler = LRScheduler::Create<lr_schedulers::LambdaLR>(
      run.optimizer, lr_schedulers::LambdaLR::LambdaFunc{[](int64_t step) {
        const double progress =
            static_cast<double>(step) / static_cast<double>(kTotalSteps);
        return static_cast<float>(
            0.5 * (1.0 + std::cos(std::numbers::pi * progress)));
      }});
  return run;
}

// One deterministic training step. Gradients and the reported loss depend on
// the training-side mt19937 stream, so a broken RNG restore breaks the curve.
float RunStep(RunState *run, int64_t global_step) {
  std::uniform_real_distribution<float> data(-0.5f, 0.5f);
  const float sample = data(run->rng);
  size_t index = 0;
  for (const auto &[name, parameter] : run->model->NamedParameters()) {
    auto grad = std::make_shared<Tensor>(parameter->Dims(), parameter->Dtype(),
                                         parameter->GetDevice());
    grad->Fill(sample + 0.05f * static_cast<float>(index++));
    parameter->set_grad(grad);
  }
  run->optimizer->Step();
  run->scheduler->Step(global_step);

  float loss = sample * sample;
  for (const auto &[name, tensor] : run->model->StateDict()) {
    const auto cpu = tensor->To(Device());
    core::GetDeviceGuardImpl(tensor->GetDevice().type())
        ->SynchronizeDevice(tensor->GetDevice());
    const auto *values = static_cast<const float *>(cpu.DataPtr());
    for (size_t i = 0; i < cpu.NumElements(); ++i) {
      loss += values[i] * values[i];
    }
  }
  return loss;
}

std::vector<float> RunSteps(RunState *run, int64_t from, int64_t to) {
  std::vector<float> losses;
  for (int64_t step = from; step < to; ++step) {
    losses.push_back(RunStep(run, step));
  }
  return losses;
}

std::string SaveRNG(const std::mt19937 &rng) {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << rng;
  return oss.str();
}

void RestoreRNG(const std::string &text, std::mt19937 *rng) {
  std::istringstream iss(text);
  iss.imbue(std::locale::classic());
  iss >> *rng;
  ASSERT_FALSE(iss.fail());
}

void ExpectSameTensor(const std::shared_ptr<Tensor> &lhs,
                      const std::shared_ptr<Tensor> &rhs,
                      const std::string &key) {
  ASSERT_NE(lhs, nullptr) << key;
  ASSERT_NE(rhs, nullptr) << key;
  const auto lhs_cpu = lhs->To(Device());
  const auto rhs_cpu = rhs->To(Device());
  core::GetDeviceGuardImpl(lhs->GetDevice().type())
      ->SynchronizeDevice(lhs->GetDevice());
  core::GetDeviceGuardImpl(rhs->GetDevice().type())
      ->SynchronizeDevice(rhs->GetDevice());
  ASSERT_EQ(lhs_cpu.Dims(), rhs_cpu.Dims()) << key;
  const auto *a = static_cast<const float *>(lhs_cpu.DataPtr());
  const auto *b = static_cast<const float *>(rhs_cpu.DataPtr());
  for (size_t i = 0; i < lhs_cpu.NumElements(); ++i) {
    EXPECT_FLOAT_EQ(a[i], b[i]) << "Mismatch for " << key << " at " << i;
  }
}

template <typename Map>
void ExpectSameStateDict(const Map &lhs, const Map &rhs) {
  ASSERT_EQ(lhs.size(), rhs.size());
  for (const auto &[key, tensor] : lhs) {
    ASSERT_TRUE(rhs.contains(key)) << key;
    ExpectSameTensor(tensor, rhs.at(key), key);
  }
}

}  // namespace

class ResumeContinuityTest : public test::InfiniTrainTest {};

TEST_P(ResumeContinuityTest, LossCurveMatchesUninterruptedRun) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_resume_continuity";
  std::filesystem::remove_all(dir);
  const auto device = GetDevice();

  auto baseline = MakeRun(device);
  const auto baseline_losses = RunSteps(&baseline, 0, kTotalSteps);

  auto interrupted = MakeRun(device);
  RunSteps(&interrupted, 0, 10);
  TrainerState saved{.global_step = 10,
                     .consumed_train_samples = 10 * kLocalBatchSize,
                     .epoch = 1};
  Checkpoint::Save(dir, *interrupted.model, interrupted.optimizer.get(), saved,
                   interrupted.scheduler.get());
  const auto rng_text = SaveRNG(interrupted.rng);

  auto resumed = MakeRun(device);
  TrainerState loaded;
  Checkpoint::Load(dir, *resumed.model, resumed.optimizer.get(), loaded,
                   resumed.scheduler.get());
  RestoreRNG(rng_text, &resumed.rng);
  EXPECT_EQ(loaded.global_step, 10);
  EXPECT_EQ(loaded.epoch, 1);
  EXPECT_EQ(DataLoaderBatchesToSkip(loaded.consumed_train_samples,
                                    kLocalBatchSize, 1),
            10u);

  const auto resumed_losses = RunSteps(&resumed, 10, kTotalSteps);
  ASSERT_EQ(resumed_losses.size(), 10u);
  for (size_t i = 0; i < resumed_losses.size(); ++i) {
    EXPECT_NEAR(resumed_losses[i], baseline_losses[i + 10], 1e-5)
        << "Loss curve diverged at step " << (i + 10);
  }
  ExpectSameStateDict(baseline.model->StateDict(), resumed.model->StateDict());
  ExpectSameStateDict(baseline.optimizer->StateDict(),
                      resumed.optimizer->StateDict());
  EXPECT_NEAR(baseline.scheduler->learning_rate(),
              resumed.scheduler->learning_rate(), 1e-6);
  EXPECT_EQ(baseline.scheduler->last_step(), resumed.scheduler->last_step());

  std::filesystem::remove_all(dir);
}

TEST_P(ResumeContinuityTest, EpochAndLearningRateResumePosition) {
  const auto dir =
      std::filesystem::temp_directory_path() / "test_resume_position";
  std::filesystem::remove_all(dir);
  const auto device = GetDevice();

  auto saved_run = MakeRun(device);
  saved_run.scheduler->Step(30);
  TrainerState saved{.global_step = 30, .epoch = 3};
  Checkpoint::Save(dir, *saved_run.model, saved_run.optimizer.get(), saved,
                   saved_run.scheduler.get());

  auto restored_run = MakeRun(device);
  TrainerState loaded;
  Checkpoint::Load(dir, *restored_run.model, restored_run.optimizer.get(),
                   loaded, restored_run.scheduler.get());
  EXPECT_EQ(loaded.epoch, 3);
  EXPECT_EQ(loaded.global_step, 30);
  EXPECT_EQ(restored_run.scheduler->last_step(),
            saved_run.scheduler->last_step());
  EXPECT_NEAR(restored_run.scheduler->learning_rate(),
              saved_run.scheduler->learning_rate(), 1e-6);

  std::filesystem::remove_all(dir);
}

TEST_P(ResumeContinuityTest, DataLoaderBatchesToSkipSupportsMidEpochOffsets) {
  constexpr size_t kStepsPerEpoch = 10;
  for (size_t epoch = 1; epoch <= 4; ++epoch) {
    const size_t consumed = epoch * kStepsPerEpoch * kLocalBatchSize;
    EXPECT_EQ(DataLoaderBatchesToSkip(consumed, kLocalBatchSize, 1),
              epoch * kStepsPerEpoch);
  }
  // A checkpoint written by --save_interval_steps can land inside an epoch:
  // 13 global batches with 10 steps per epoch means epoch 1, step 3.
  // DataLoaderBatchesToSkip must return that exact offset instead of the
  // epoch-boundary-only semantics asserted by the previous test version.
  constexpr size_t kMidEpochBatches = 13;
  EXPECT_EQ(DataLoaderBatchesToSkip(kMidEpochBatches * kLocalBatchSize,
                                    kLocalBatchSize, 1),
            kMidEpochBatches);
  EXPECT_NE(kMidEpochBatches % kStepsPerEpoch, 0u);
  EXPECT_EQ(kMidEpochBatches % kStepsPerEpoch, 3u);
}

INFINI_TRAIN_REGISTER_TEST(ResumeContinuityTest);
