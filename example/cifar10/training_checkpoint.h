#pragma once

#include <cstdint>
#include <filesystem>

namespace infini_train {
class LRScheduler;
class Optimizer;
namespace nn {
class Module;
}
}  // namespace infini_train

namespace infini_train::example::cifar10 {
struct RunConfig {
  int64_t architecture = 0;
  int64_t batch_size;
  int64_t batches_per_epoch;
  int64_t seed;
  int64_t schedule_steps;
  int64_t train_fingerprint;
  float base_lr;
  float momentum;
  float weight_decay;
};

// Single-process CIFAR example checkpoint. This does not use or change the
// distributed optimizer/shard planner.
void SaveTrainingCheckpoint(const std::filesystem::path &path,
                            const nn::Module &model, const Optimizer &optimizer,
                            const LRScheduler &scheduler,
                            const RunConfig &config, int64_t global_step);
int64_t LoadTrainingCheckpoint(const std::filesystem::path &path,
                               nn::Module *model, Optimizer *optimizer,
                               LRScheduler *scheduler, const RunConfig &config);
}  // namespace infini_train::example::cifar10
