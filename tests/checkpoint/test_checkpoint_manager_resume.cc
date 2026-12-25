// Alignment checks for the real CheckpointManager save/resume path.
//
// Unlike test_resume_continuity.cc (which calls Checkpoint::Save/Load
// directly), these tests go through SaveCheckpoint(), ResumeFromCheckpoint()
// and DataLoaderBatchesToSkip(), including the iter_XXXXXXX layout and the
// latest_checkpointed_iteration.txt pointer. The training-side RNG stream and
// the shuffled sample order are snapshotted in memory because the test target
// does not link example/cifar10/rng_state.cc (SaveRNGState /
// LoadShuffleIndices); see docs/cifar10_usage_guide.md for the manual commands
// that exercise those helpers.

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/checkpoint/checkpoint_manager.h"
#include "infini_train/include/checkpoint/constants.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/batchnorm2d.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

#include <locale>

using namespace infini_train;
namespace nn = infini_train::nn;

namespace {

constexpr int64_t kBatch = 4;
constexpr int64_t kChannels = 3;
constexpr int64_t kSpatial = 2;
constexpr size_t kLocalBatchSize = 4;
constexpr size_t kOrderSize = 16;
constexpr int64_t kStepsPerEpoch = 10;
// 1 completed epoch + 3 batches, i.e. a checkpoint written by
// --save_interval_steps in the middle of an epoch.
constexpr int64_t kMidEpochStep = 13;
constexpr int64_t kTotalSteps = 24;

using TensorMap = std::unordered_map<std::string, std::shared_ptr<Tensor>>;
using FloatVectorMap = std::map<std::string, std::vector<float>>;

// A tiny vision-style model: nn::Linear supplies optimizer parameters and
// BatchNorm2d supplies running_mean/running_var buffers under "bn1".
class TinyBNModel final : public nn::Module {
 public:
  explicit TinyBNModel(Device device) {
    modules_["fc"] = std::make_shared<nn::Linear>(3, 2, true, device);
    modules_["bn1"] =
        std::make_shared<nn::BatchNorm2d>(kChannels, 1e-5f, 0.1f, device);
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    return (*modules_.at("bn1"))(input_tensors);
  }
};

struct TrainingRun {
  std::shared_ptr<TinyBNModel> model;
  std::shared_ptr<optimizers::SGD> optimizer;
  std::shared_ptr<LRScheduler> scheduler;
  std::mt19937 rng{42};
  Device device;
};

class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::string name)
      : path_(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path_);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  ScopedTempDir(const ScopedTempDir &) = delete;
  ScopedTempDir &operator=(const ScopedTempDir &) = delete;

  const std::filesystem::path &path() const { return path_; }

 private:
  std::filesystem::path path_;
};

TrainingRun MakeRun(Device device) {
  TrainingRun run;
  run.device = device;
  run.model = std::make_shared<TinyBNModel>(device);
  // Deterministic initial parameters: nn::Linear consumes the framework
  // global generator, which is not part of the training-side RNG state.
  for (const auto &[key, tensor] : run.model->StateDict()) {
    if (key.starts_with("fc.")) {
      tensor->Fill(key.find("bias") != std::string::npos ? -0.25f : 0.5f);
    }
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

// The sample order plays the role of the shuffled idx vector in train.cc:
// it is captured at checkpoint time and must not be shuffled again on resume.
std::vector<int> MakeSampleOrder() {
  std::vector<int> order(kOrderSize);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 shuffle_rng(7);
  std::shuffle(order.begin(), order.end(), shuffle_rng);
  return order;
}

std::vector<float> ToFloatVector(const std::shared_ptr<Tensor> &tensor) {
  const auto cpu = tensor->To(Device());
  core::GetDeviceGuardImpl(tensor->GetDevice().type())
      ->SynchronizeDevice(tensor->GetDevice());
  const auto *data = static_cast<const float *>(cpu.DataPtr());
  return std::vector<float>(data, data + cpu.NumElements());
}

FloatVectorMap SnapshotRunningStats(const nn::Module &model) {
  FloatVectorMap stats;
  for (const auto &[key, tensor] : model.StateDict()) {
    if (key.find("running_") != std::string::npos) {
      stats.emplace(key, ToFloatVector(tensor));
    }
  }
  return stats;
}

void ExpectSameRunningStats(const FloatVectorMap &expected,
                            const nn::Module &actual) {
  ASSERT_EQ(expected.size(), 2u);
  const auto state = actual.StateDict();
  for (const auto &[key, values] : expected) {
    ASSERT_TRUE(state.contains(key)) << key;
    ASSERT_FALSE(values.empty()) << key;
    test::ExpectTensorFloatEqual(state.at(key), values);
  }
}

void ExpectSameTensorMap(const TensorMap &expected, const TensorMap &actual) {
  ASSERT_EQ(expected.size(), actual.size());
  for (const auto &[key, tensor] : expected) {
    ASSERT_TRUE(actual.contains(key)) << key;
    test::ExpectTensorFloatEqual(actual.at(key), ToFloatVector(tensor));
  }
}

void ExpectSameStateDict(const nn::Module &expected, const nn::Module &actual) {
  ExpectSameTensorMap(expected.StateDict(), actual.StateDict());
}

std::shared_ptr<Tensor> MakeInput(Device device, float sample, int index) {
  std::vector<float> data(kBatch * kChannels * kSpatial * kSpatial);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] =
        0.25f * static_cast<float>((i + static_cast<size_t>(index)) % 17) +
        sample + 0.5f;
  }
  auto input = std::make_shared<Tensor>(
      data.data(), std::vector<int64_t>{kBatch, kChannels, kSpatial, kSpatial},
      DataType::kFLOAT32, device);
  // H2D is async; wait before the host-side buffer goes out of scope.
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  return input;
}

// One deterministic step. The BN forward updates running stats from the
// rng-driven input; the reported loss folds in parameters, BN buffers, the
// scheduler learning rate and the sample order, so a partial restore breaks
// the curve immediately.
float RunStep(TrainingRun *run, int64_t global_step,
              const std::vector<int> &order) {
  std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
  const float sample = distribution(run->rng);
  const int index = order[static_cast<size_t>(global_step) % order.size()];
  const auto input = MakeInput(run->device, sample, index);
  {
    autograd::NoGradGuard no_grad;
    run->model->Forward({input});
  }

  size_t position = 0;
  for (const auto &[name, parameter] : run->model->NamedParameters()) {
    auto grad = std::make_shared<Tensor>(parameter->Dims(), parameter->Dtype(),
                                         parameter->GetDevice());
    grad->Fill(sample + 0.05f * static_cast<float>(position++));
    parameter->set_grad(grad);
  }
  run->optimizer->Step();
  run->scheduler->Step(global_step);

  float loss = sample * sample + 0.001f * static_cast<float>(index) +
               run->optimizer->learning_rate();
  for (const auto &[key, tensor] : run->model->StateDict()) {
    for (const float value : ToFloatVector(tensor)) {
      loss += value * value;
    }
  }
  return loss;
}

std::vector<float> RunSteps(TrainingRun *run, int64_t from, int64_t to,
                            const std::vector<int> &order) {
  std::vector<float> losses;
  for (int64_t step = from; step < to; ++step) {
    losses.push_back(RunStep(run, step, order));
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

void WriteCheckpoint(const std::filesystem::path &root,
                     const nn::parallel::Rank &rank, const TrainingRun &run,
                     int64_t global_step, size_t consumed_train_samples,
                     int64_t epoch, size_t max_checkpoint_keep) {
  SaveCheckpoint({.save_dir = root,
                  .global_step = global_step,
                  .consumed_train_samples = consumed_train_samples,
                  .checkpoint_root_dir = root,
                  .max_checkpoint_keep = max_checkpoint_keep,
                  .rank = rank,
                  .model = *run.model,
                  .optimizer = run.optimizer.get(),
                  .lr_scheduler = run.scheduler.get(),
                  .epoch = epoch,
                  .skip_vocab_validation = true});
}

ResumeFromCheckpointResult LoadCheckpoint(const std::filesystem::path &root,
                                          const nn::parallel::Rank &rank,
                                          TrainingRun *run) {
  // Vision/CIFAR-10 training has no TransformerConfig; opt out of the LLM
  // shape checks instead of bypassing CheckpointManager.
  nn::TransformerConfig placeholder_config;
  TrainerState state;
  return ResumeFromCheckpoint({.resume_root = root,
                               .rank = rank,
                               .model = run->model,
                               .optimizer = run->optimizer,
                               .model_config = placeholder_config,
                               .state = state,
                               .lr_scheduler = run->scheduler,
                               .skip_model_config_validation = true});
}

int64_t ReadLatestIteration(const std::filesystem::path &root) {
  std::ifstream latest(root / checkpoint::kLatestIterationFilename);
  if (!latest.is_open()) {
    return -1;
  }
  int64_t iteration = -1;
  latest >> iteration;
  return iteration;
}

void ExpectIterationLayout(const std::filesystem::path &root,
                           int64_t global_step) {
  const auto iteration = root / std::format("iter_{:07d}", global_step);
  EXPECT_TRUE(
      std::filesystem::exists(iteration / checkpoint::kMetadataFilename))
      << iteration;
  EXPECT_TRUE(
      std::filesystem::exists(iteration / checkpoint::kTrainerStateFilename))
      << iteration;
  EXPECT_TRUE(
      std::filesystem::exists(iteration / checkpoint::kLRSchedulerFilename))
      << iteration;
  EXPECT_TRUE(std::filesystem::exists(iteration / "rank_000000" /
                                      checkpoint::kModelCheckpointFilename))
      << iteration;
  EXPECT_TRUE(std::filesystem::exists(iteration / "rank_000000" /
                                      checkpoint::kOptimizerCheckpointFilename))
      << iteration;
}

}  // namespace

class CheckpointManagerResumeTest : public test::InfiniTrainTest {};

TEST_P(CheckpointManagerResumeTest,
       MidEpochResumeMatchesFirstTwoLossesAndBNBuffers) {
  ONLY_CPU();
  ScopedTempDir temp("test_checkpoint_manager_resume");
  const auto device = GetDevice();
  const nn::parallel::Rank rank(0, 0, 1, 1);
  const auto order = MakeSampleOrder();

  auto baseline = MakeRun(device);
  std::vector<float> baseline_losses;
  FloatVectorMap baseline_bn_after_two_steps;
  for (int64_t step = 0; step < kTotalSteps; ++step) {
    baseline_losses.push_back(RunStep(&baseline, step, order));
    if (step == kMidEpochStep + 1) {
      baseline_bn_after_two_steps = SnapshotRunningStats(*baseline.model);
    }
  }
  ASSERT_EQ(baseline_losses.size(), static_cast<size_t>(kTotalSteps));

  auto interrupted = MakeRun(device);
  RunSteps(&interrupted, 0, kMidEpochStep, order);
  const auto saved_stats = SnapshotRunningStats(*interrupted.model);
  ASSERT_EQ(saved_stats.size(), 2u);
  const auto rng_snapshot = SaveRNG(interrupted.rng);

  const size_t consumed = static_cast<size_t>(kMidEpochStep) * kLocalBatchSize;
  WriteCheckpoint(temp.path(), rank, interrupted, kMidEpochStep, consumed,
                  /*epoch=*/1, /*max_checkpoint_keep=*/3);
  ExpectIterationLayout(temp.path(), kMidEpochStep);
  EXPECT_EQ(ReadLatestIteration(temp.path()), kMidEpochStep);

  auto resumed = MakeRun(device);
  const auto resume = LoadCheckpoint(temp.path(), rank, &resumed);
  EXPECT_EQ(resume.global_step, kMidEpochStep);
  EXPECT_EQ(resume.consumed_train_samples, consumed);
  EXPECT_EQ(resume.epoch, 1);
  const auto batches_to_skip = DataLoaderBatchesToSkip(
      resume.consumed_train_samples, kLocalBatchSize, 1);
  EXPECT_EQ(batches_to_skip, static_cast<size_t>(kMidEpochStep));
  EXPECT_NE(batches_to_skip % static_cast<size_t>(kStepsPerEpoch), 0u)
      << "checkpoint must be inside an epoch";
  EXPECT_EQ(batches_to_skip % static_cast<size_t>(kStepsPerEpoch), 3u);

  // BN running_mean/running_var must match the save instant elementwise.
  ExpectSameRunningStats(saved_stats, *resumed.model);
  ExpectSameStateDict(*interrupted.model, *resumed.model);
  ExpectSameTensorMap(interrupted.optimizer->StateDict(),
                      resumed.optimizer->StateDict());
  EXPECT_NEAR(interrupted.scheduler->learning_rate(),
              resumed.scheduler->learning_rate(), 1e-6);
  EXPECT_EQ(interrupted.scheduler->last_step(), resumed.scheduler->last_step());

  RestoreRNG(rng_snapshot, &resumed.rng);
  // Acceptance criterion: the first 2 resumed steps match the uninterrupted
  // run. Continue to the end as an additional curve check (still tiny).
  const auto resumed_losses =
      RunSteps(&resumed, kMidEpochStep, kTotalSteps, order);
  ASSERT_EQ(resumed_losses.size(),
            static_cast<size_t>(kTotalSteps - kMidEpochStep));
  for (size_t i = 0; i < resumed_losses.size(); ++i) {
    EXPECT_NEAR(resumed_losses[i],
                baseline_losses[static_cast<size_t>(kMidEpochStep) + i], 1e-5)
        << "Loss curve diverged at step " << (kMidEpochStep + i);
  }
  // Re-snapshot after 2 steps would require replaying the resumed run; the
  // stored baseline BN snapshot is checked against the equivalent second-step
  // state by replaying 2 steps from a fresh load below.
  auto two_step = MakeRun(device);
  const auto two_step_resume = LoadCheckpoint(temp.path(), rank, &two_step);
  EXPECT_EQ(two_step_resume.global_step, kMidEpochStep);
  RestoreRNG(rng_snapshot, &two_step.rng);
  RunSteps(&two_step, kMidEpochStep, kMidEpochStep + 2, order);
  ExpectSameRunningStats(baseline_bn_after_two_steps, *two_step.model);
}

TEST_P(CheckpointManagerResumeTest, MidEpochResumeReusesSavedSampleOrder) {
  ONLY_CPU();
  ScopedTempDir temp("test_checkpoint_manager_sample_order");
  const auto device = GetDevice();
  const nn::parallel::Rank rank(0, 0, 1, 1);
  const auto order = MakeSampleOrder();

  auto baseline = MakeRun(device);
  const auto baseline_losses = RunSteps(&baseline, 0, kMidEpochStep + 2, order);
  ASSERT_EQ(baseline_losses.size(), static_cast<size_t>(kMidEpochStep + 2));

  auto interrupted = MakeRun(device);
  RunSteps(&interrupted, 0, kMidEpochStep, order);
  const auto rng_snapshot = SaveRNG(interrupted.rng);
  const size_t consumed = static_cast<size_t>(kMidEpochStep) * kLocalBatchSize;
  WriteCheckpoint(temp.path(), rank, interrupted, kMidEpochStep, consumed,
                  /*epoch=*/1, /*max_checkpoint_keep=*/3);

  // Restore the saved order (no fresh shuffle) => seamless continuation.
  auto kept = MakeRun(device);
  const auto kept_resume = LoadCheckpoint(temp.path(), rank, &kept);
  EXPECT_EQ(DataLoaderBatchesToSkip(kept_resume.consumed_train_samples,
                                    kLocalBatchSize, 1),
            static_cast<size_t>(kMidEpochStep));
  RestoreRNG(rng_snapshot, &kept.rng);
  const auto kept_losses =
      RunSteps(&kept, kMidEpochStep, kMidEpochStep + 2, order);
  ASSERT_EQ(kept_losses.size(), 2u);
  for (size_t i = 0; i < kept_losses.size(); ++i) {
    EXPECT_NEAR(kept_losses[i],
                baseline_losses[static_cast<size_t>(kMidEpochStep) + i], 1e-5)
        << "saved sample order was not reused at step " << i;
  }

  // Negative control: re-shuffling the order on resume diverges immediately.
  auto reshuffled_order = order;
  std::mt19937 reshuffle_rng(99);
  std::shuffle(reshuffled_order.begin(), reshuffled_order.end(), reshuffle_rng);
  EXPECT_NE(reshuffled_order, order);
  auto changed = MakeRun(device);
  const auto changed_resume = LoadCheckpoint(temp.path(), rank, &changed);
  EXPECT_EQ(changed_resume.consumed_train_samples, consumed);
  RestoreRNG(rng_snapshot, &changed.rng);
  const auto changed_losses =
      RunSteps(&changed, kMidEpochStep, kMidEpochStep + 2, reshuffled_order);
  ASSERT_EQ(changed_losses.size(), 2u);
  EXPECT_FALSE(std::abs(changed_losses[0] -
                        baseline_losses[static_cast<size_t>(kMidEpochStep)]) <=
               1e-5f)
      << "the test must be sensitive to a re-shuffled sample order";
}

TEST_P(CheckpointManagerResumeTest,
       LatestIterationAndPruningFollowMaxCheckpointKeep) {
  ONLY_CPU();
  ScopedTempDir temp("test_checkpoint_manager_prune");
  const auto device = GetDevice();
  const nn::parallel::Rank rank(0, 0, 1, 1);
  auto run = MakeRun(device);

  for (int64_t step = kMidEpochStep; step <= kMidEpochStep + 2; ++step) {
    WriteCheckpoint(temp.path(), rank, run, step,
                    static_cast<size_t>(step) * kLocalBatchSize,
                    /*epoch=*/1, /*max_checkpoint_keep=*/2);
    EXPECT_EQ(ReadLatestIteration(temp.path()), step);
  }
  EXPECT_FALSE(std::filesystem::exists(
      temp.path() / std::format("iter_{:07d}", kMidEpochStep)));
  EXPECT_TRUE(std::filesystem::exists(
      temp.path() / std::format("iter_{:07d}", kMidEpochStep + 1)));
  ExpectIterationLayout(temp.path(), kMidEpochStep + 2);

  auto resumed = MakeRun(device);
  const auto resume = LoadCheckpoint(temp.path(), rank, &resumed);
  EXPECT_EQ(resume.global_step, kMidEpochStep + 2);
  EXPECT_EQ(resume.epoch, 1);
  EXPECT_EQ(DataLoaderBatchesToSkip(resume.consumed_train_samples,
                                    kLocalBatchSize, 1),
            static_cast<size_t>(kMidEpochStep + 2));
  EXPECT_NE(static_cast<size_t>(kMidEpochStep + 2) %
                static_cast<size_t>(kStepsPerEpoch),
            0u);
}

TEST_P(CheckpointManagerResumeTest,
       PreCommitHookRunsBeforeLatestPointerPublication) {
  ONLY_CPU();
  ScopedTempDir temp("test_checkpoint_manager_pre_commit");
  const auto device = GetDevice();
  const nn::parallel::Rank rank(0, 0, 1, 1);
  auto run = MakeRun(device);

  bool hook_called = false;
  std::filesystem::path hook_directory;
  int64_t latest_during_hook = -2;
  SaveCheckpoint(
      {.save_dir = temp.path(),
       .global_step = kMidEpochStep,
       .consumed_train_samples =
           static_cast<size_t>(kMidEpochStep) * kLocalBatchSize,
       .checkpoint_root_dir = temp.path(),
       .max_checkpoint_keep = 3,
       .rank = rank,
       .model = *run.model,
       .optimizer = run.optimizer.get(),
       .lr_scheduler = run.scheduler.get(),
       .epoch = 1,
       .skip_vocab_validation = true,
       // train.cc writes rng_state.json / idx.bin in this hook. Observe
       // publication order without reimplementing those serializers.
       .pre_commit = [&](const std::filesystem::path &iteration_dir) {
         hook_called = true;
         hook_directory = iteration_dir;
         latest_during_hook = ReadLatestIteration(temp.path());
       }});

  EXPECT_TRUE(hook_called);
  EXPECT_EQ(hook_directory,
            temp.path() / std::format("iter_{:07d}", kMidEpochStep));
  EXPECT_TRUE(
      std::filesystem::exists(hook_directory / checkpoint::kMetadataFilename));
  EXPECT_EQ(latest_during_hook, -1)
      << "latest pointer must not be published before the hook returns";
  EXPECT_EQ(ReadLatestIteration(temp.path()), kMidEpochStep);
}

TEST_P(CheckpointManagerResumeTest, EmptyResumeRootStartsFromScratch) {
  ONLY_CPU();
  const nn::parallel::Rank rank(0, 0, 1, 1);
  auto run = MakeRun(GetDevice());
  const auto result = LoadCheckpoint(std::filesystem::path(), rank, &run);
  EXPECT_EQ(result.global_step, 0);
  EXPECT_EQ(result.consumed_train_samples, 0u);
  EXPECT_EQ(result.epoch, 0);
  EXPECT_EQ(DataLoaderBatchesToSkip(result.consumed_train_samples,
                                    kLocalBatchSize, 1),
            0u);
}

INFINI_TRAIN_REGISTER_TEST(CheckpointManagerResumeTest);
