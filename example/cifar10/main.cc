#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "gflags/gflags.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/execution.h"
#include "example/cifar10/models.h"
#include "example/cifar10/training_checkpoint.h"

DEFINE_string(dataset, "", "CIFAR-10 binary batch directory");
DEFINE_string(model, "resnet18", "resnet18 or mobilenet_v2");
DEFINE_string(device, "cpu", "cpu or cuda");
DEFINE_int32(device_index, 0, "CUDA device index in a single process");
DEFINE_int32(batch_size, 128, "Global training batch size");
DEFINE_int32(epochs, 20,
             "Number of training epochs and cosine schedule length");
DEFINE_double(lr, 0.1, "Initial SGD learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 0.0005, "SGD L2 weight decay");
DEFINE_bool(augment, true, "Apply padding-4 random crop and horizontal flip");
DEFINE_uint32(seed, 42, "Initialization and training seed");
DEFINE_int32(train_samples, 0,
             "Limit training to the first N samples, 0 for all");
DEFINE_int32(test_samples, 0,
             "Limit evaluation to the first N samples, 0 for all");
DEFINE_int32(log_every, 50,
             "Print step metrics every N steps, 0 for epoch-only");
DEFINE_int64(stop_after_step, 0,
             "Stop after this global step, 0 for all epochs");
DEFINE_string(weights, "", "Optional initial InfiniTrain model state .bin");
DEFINE_string(checkpoint_dir, "",
              "Write new checkpoint generations under this directory");
DEFINE_string(resume, "",
              "Resume from a completed checkpoint generation directory");
DEFINE_string(shard_log_dir, "",
              "Optional directory for per-epoch, per-rank sample index lists");

namespace infini_train::cifar10 {
namespace {
using Clock = std::chrono::steady_clock;
using vision::LoadTrainingCheckpoint;
using vision::SaveTrainingCheckpoint;
using vision::TrainingState;
namespace fs = std::filesystem;

void ValidateFlags() {
  if (FLAGS_dataset.empty() || FLAGS_epochs <= 0 || FLAGS_batch_size <= 0 ||
      FLAGS_train_samples < 0 || FLAGS_test_samples < 0 ||
      FLAGS_log_every < 0 || FLAGS_stop_after_step < 0 ||
      !std::isfinite(FLAGS_lr) || FLAGS_lr <= 0 ||
      !std::isfinite(FLAGS_momentum) || FLAGS_momentum < 0 ||
      FLAGS_momentum >= 1 || !std::isfinite(FLAGS_weight_decay) ||
      FLAGS_weight_decay < 0) {
    throw std::invalid_argument("Invalid CIFAR-10 training arguments");
  }
  if (!FLAGS_resume.empty() && !FLAGS_weights.empty()) {
    throw std::invalid_argument(
        "Initial weights and resume are mutually exclusive");
  }
}

size_t SampleCount(size_t available, int limit) {
  if (static_cast<size_t>(limit) > available) {
    throw std::invalid_argument(
        "Requested sample count exceeds the dataset split");
  }
  return limit == 0 ? available : static_cast<size_t>(limit);
}

float ReadLoss(Tensor &loss) {
  auto cpu = loss.To(Device());
  const auto device = loss.GetDevice();
  if (device.IsCUDA()) {
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  }
  const float value = *static_cast<const float *>(cpu.DataPtr());
  if (!std::isfinite(value)) {
    throw std::runtime_error("Non-finite CIFAR-10 loss");
  }
  return value;
}

void SaveIndices(std::span<const size_t> indices, int64_t epoch, int rank) {
  if (FLAGS_shard_log_dir.empty()) {
    return;
  }
  fs::create_directories(FLAGS_shard_log_dir);
  const fs::path path = fs::path(FLAGS_shard_log_dir) /
                        std::format("epoch_{}_rank_{}.txt", epoch, rank);
  std::ofstream output(path);
  output.exceptions(std::ios::badbit | std::ios::failbit);
  for (const auto index : indices) {
    output << index << '\n';
  }
  output.close();
}

void SaveGeneration(const Execution &execution, const nn::Module &model,
                    const Optimizer &optimizer, const LRScheduler &scheduler,
                    const TrainingState &state, const std::string &run_id) {
  if (FLAGS_checkpoint_dir.empty()) {
    return;
  }
  const fs::path directory =
      fs::path(FLAGS_checkpoint_dir) / std::format("step_{}", state.step);
  if (execution.rank() == 0) {
    fs::create_directories(FLAGS_checkpoint_dir);
    if (!fs::create_directory(directory)) {
      throw std::runtime_error("Checkpoint generation already exists: " +
                               directory.string());
    }
  }
  execution.Barrier();
  SaveTrainingCheckpoint(directory, model, optimizer, scheduler, state, run_id,
                         execution.rank(), execution.world_size());
  execution.Barrier();
  if (execution.rank() == 0) {
    std::ofstream marker(directory / "READY.tmp");
    marker.exceptions(std::ios::badbit | std::ios::failbit);
    marker << state.step << '\n';
    marker.close();
    fs::rename(directory / "READY.tmp", directory / "READY");
    std::cout << std::format(
                     "{{\"event\":\"checkpoint\",\"step\":{},\"epoch\":{}}}\n",
                     state.step, state.epoch)
              << std::flush;
  }
  execution.Barrier();
}

struct Evaluation {
  double loss = 0;
  double accuracy = 0;
  double seconds = 0;
};

Evaluation Evaluate(nn::Module &model, nn::CrossEntropyLoss &criterion,
                    const Cifar10 &dataset, size_t count, size_t batch_size,
                    const Execution &execution) {
  if (execution.rank() != 0) {
    return {};
  }
  autograd::NoGradGuard no_grad;
  model.eval();
  std::mt19937 unused_rng;
  const auto indices = MakeIndices(count);
  const auto start = Clock::now();
  size_t correct = 0;
  double total_loss = 0;
  for (size_t offset = 0; offset < count; offset += batch_size) {
    const auto size = std::min(batch_size, count - offset);
    auto batch = dataset.MakeBatch(std::span(indices).subspan(offset, size),
                                   false, unused_rng, execution.device());
    const auto logits = model({batch.inputs}).at(0);
    auto loss = criterion({logits, batch.targets}).at(0);
    total_loss += ReadLoss(*loss) * size;
    const auto predictions = logits->To(Device());
    const auto targets = batch.targets->To(Device());
    execution.Synchronize();
    const auto *scores = static_cast<const float *>(predictions.DataPtr());
    const size_t classes = predictions.Dims().back();
    for (size_t i = 0; i < size; ++i) {
      const auto *row = scores + i * classes;
      const int64_t prediction = std::max_element(row, row + classes) - row;
      const int64_t target =
          targets.Dtype() == DataType::kINT64
              ? static_cast<const int64_t *>(targets.DataPtr())[i]
              : static_cast<const uint8_t *>(targets.DataPtr())[i];
      correct += prediction == target;
    }
  }
  execution.Synchronize();
  return {
      .loss = total_loss / count,
      .accuracy = static_cast<double>(correct) / count,
      .seconds = std::chrono::duration<double>(Clock::now() - start).count()};
}

void Train() {
  ValidateFlags();
  const Execution execution(FLAGS_device, FLAGS_device_index);
  const core::DeviceGuard guard(execution.device());
  const auto world_size = static_cast<size_t>(execution.world_size());
  const Cifar10 training(FLAGS_dataset, true);
  const Cifar10 testing(FLAGS_dataset, false);
  const auto train_count = SampleCount(training.size(), FLAGS_train_samples);
  const auto test_count = SampleCount(testing.size(), FLAGS_test_samples);
  if (train_count == 0 || test_count == 0 || train_count % world_size != 0 ||
      FLAGS_batch_size % world_size != 0) {
    throw std::invalid_argument(
        "DDP requires equal non-empty sample shards and local batches");
  }
  const size_t local_count = train_count / world_size;
  const size_t local_batch = FLAGS_batch_size / world_size;
  const auto steps_per_epoch =
      static_cast<int64_t>((local_count + local_batch - 1) / local_batch);
  const auto run_id = std::format(
      "cifar10-v1:{}:{}:{}:{}:{}:{}:{:.17g}:{:.17g}:{:.17g}:{}", FLAGS_model,
      FLAGS_epochs, FLAGS_batch_size, train_count, test_count, FLAGS_augment,
      FLAGS_lr, FLAGS_momentum, FLAGS_weight_decay, FLAGS_seed);

  auto model = MakeModel(FLAGS_model, FLAGS_seed);
  if (!FLAGS_weights.empty()) {
    model->LoadStateDict(Checkpoint::LoadStateDictFile(FLAGS_weights));
  }
  model->To(execution.device());
  auto execution_model = execution.Wrap(model);
  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum),
      static_cast<float>(FLAGS_weight_decay));
  auto scheduler = LRScheduler::Create<lr_schedulers::LambdaLR>(
      optimizer, [](int64_t epoch) {
        return static_cast<float>(
            0.5 * (1.0 + std::cos(std::numbers::pi * epoch / FLAGS_epochs)));
      });
  nn::CrossEntropyLoss criterion;
  TrainingState state{};
  state.sampler_rng.seed(FLAGS_seed);
  std::seed_seq augment_seed{
      FLAGS_seed, static_cast<uint32_t>(execution.rank()), 0x43494641u};
  state.augment_rng.seed(augment_seed);
  if (!FLAGS_resume.empty()) {
    const fs::path directory(FLAGS_resume);
    std::ifstream ready(directory / "READY");
    int64_t committed_step = -1;
    if (!(ready >> committed_step)) {
      throw std::runtime_error(
          "Checkpoint generation has no completion marker");
    }
    state = LoadTrainingCheckpoint(directory, *model, *optimizer, *scheduler,
                                   run_id, execution.rank(),
                                   execution.world_size());
    if (state.step != committed_step || state.epoch < 0 ||
        state.epoch > FLAGS_epochs || state.step_in_epoch < 0 ||
        state.step_in_epoch >= steps_per_epoch ||
        state.step != state.epoch * steps_per_epoch + state.step_in_epoch ||
        state.epoch != scheduler->last_step() ||
        !std::isfinite(state.epoch_loss)) {
      throw std::runtime_error(
          "Checkpoint progress does not match this training run");
    }
    execution.CheckProgress(state.epoch, state.step, state.step_in_epoch);
    if (execution.rank() == 0) {
      std::cout << std::format(
                       "{{\"event\":\"resume\",\"step\":{},\"epoch\":{},"
                       "\"batch\":{}}}\n",
                       state.step, state.epoch, state.step_in_epoch)
                << std::flush;
    }
  }

  for (; state.epoch < FLAGS_epochs;) {
    if (FLAGS_stop_after_step > 0 && state.step >= FLAGS_stop_after_step) {
      return;
    }
    execution_model->train();
    execution.ResetPeakMemory();
    // 保留轮首 RNG 直到整轮结束，以便从轮中断点重建相同的排列。
    auto next_sampler = state.sampler_rng;
    const auto permutation = MakeIndices(train_count, &next_sampler);
    const auto indices =
        ShardIndices(permutation, execution.rank(), world_size);
    const int64_t epoch = state.epoch + 1;
    SaveIndices(indices, epoch, execution.rank());
    const auto first = static_cast<size_t>(state.step_in_epoch) * local_batch;
    const auto epoch_start = Clock::now();
    const double epoch_lr = optimizer->learning_rate();
    for (size_t offset = first; offset < local_count; offset += local_batch) {
      const auto step_start = Clock::now();
      const size_t count = std::min(local_batch, local_count - offset);
      auto batch = training.MakeBatch(std::span(indices).subspan(offset, count),
                                      FLAGS_augment, state.augment_rng,
                                      execution.device());
      optimizer->ZeroGrad();
      auto logits = (*execution_model)({batch.inputs}).at(0);
      auto loss = criterion({logits, batch.targets}).at(0);
      loss->Backward();
      execution.FinishGradSync(*execution_model);
      optimizer->Step();
      const float value = ReadLoss(*loss);
      state.epoch_loss += value * static_cast<double>(count);
      ++state.step;
      ++state.step_in_epoch;
      if (FLAGS_log_every > 0 && state.step % FLAGS_log_every == 0) {
        execution.Synchronize();
        const double seconds = execution.Max(
            std::chrono::duration<double>(Clock::now() - step_start).count());
        const auto losses = execution.Sum({value, 0, 0});
        if (execution.rank() == 0) {
          std::cout << std::format(
                           "{{\"event\":\"step\",\"epoch\":{},\"step\":{},"
                           "\"lr\":{:.9g},"
                           "\"train_loss\":{:.9g},\"seconds\":{:.9g},"
                           "\"samples\":{}}}\n",
                           epoch, state.step, epoch_lr, losses[0] / world_size,
                           seconds, count * world_size)
                    << std::flush;
        }
      }
      if (FLAGS_stop_after_step > 0 && state.step >= FLAGS_stop_after_step &&
          state.step_in_epoch < steps_per_epoch) {
        SaveGeneration(execution, *model, *optimizer, *scheduler, state,
                       run_id);
        return;
      }
    }
    execution.Synchronize();
    const double seconds = execution.Max(
        std::chrono::duration<double>(Clock::now() - epoch_start).count());
    const auto losses = execution.Sum({state.epoch_loss, 0, 0});
    auto [used, reserved] = execution.PeakMemoryMB();
    const double peak_used = execution.Max(used);
    const double peak_reserved = execution.Max(reserved);
    const auto evaluation = Evaluate(*model, criterion, testing, test_count,
                                     local_batch, execution);
    if (execution.rank() == 0) {
      const size_t timed_samples = (local_count - first) * world_size;
      std::cout
          << std::format(
                 "{{\"event\":\"epoch\",\"epoch\":{},\"step\":{},\"lr\":{:.9g},"
                 "\"train_loss\":{:.9g},\"test_loss\":{:.9g},\"test_accuracy\":"
                 "{:.9g},"
                 "\"train_seconds\":{:.9g},\"test_seconds\":{:.9g},\"timed_"
                 "samples\":{},"
                 "\"samples_per_second\":{:.9g},\"peak_used_mib\":{},\"peak_"
                 "reserved_mib\":{}}}\n",
                 epoch, state.step, epoch_lr, losses[0] / train_count,
                 evaluation.loss, evaluation.accuracy, seconds,
                 evaluation.seconds, timed_samples, timed_samples / seconds,
                 peak_used, peak_reserved)
          << std::flush;
    }
    execution.Barrier();
    scheduler->Step();
    state.epoch = epoch;
    state.step_in_epoch = 0;
    state.epoch_loss = 0;
    state.sampler_rng = next_sampler;
    SaveGeneration(execution, *model, *optimizer, *scheduler, state, run_id);
  }
}
}  // namespace
}  // namespace infini_train::cifar10

int main(int argc, char **argv) {
  gflags::SetUsageMessage("Train ResNet-18 or MobileNetV2 on CIFAR-10.");
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  try {
    infini_train::cifar10::Train();
  } catch (const std::exception &error) {
    std::cerr << "cifar10: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
