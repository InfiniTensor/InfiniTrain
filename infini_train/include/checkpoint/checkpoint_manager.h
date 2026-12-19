#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>

namespace infini_train {
class Optimizer;
struct TrainerState;
}  // namespace infini_train
namespace infini_train::nn {
class Module;
}  // namespace infini_train::nn
namespace infini_train::nn::parallel {
class Rank;
}  // namespace infini_train::nn::parallel

using namespace infini_train;
namespace nn = infini_train::nn;

namespace infini_train {
class LRScheduler;
}

namespace infini_train::nn {
class TransformerConfig;
}

struct ResumeFromCheckpointArgs {
  std::filesystem::path resume_root;
  const nn::parallel::Rank &rank;
  std::shared_ptr<nn::Module> model;
  std::shared_ptr<Optimizer> optimizer;
  const nn::TransformerConfig &model_config;
  TrainerState &state;
  std::shared_ptr<LRScheduler> lr_scheduler = nullptr;
  // Vision/CIFAR-10 training has no TransformerConfig; opt out of the LLM
  // shape checks instead of bypassing CheckpointManager.
  bool skip_model_config_validation = false;
};

struct ResumeFromCheckpointResult {
  int global_step = 0;
  size_t consumed_train_samples = 0;
  int64_t epoch = 0;
};

struct SaveCheckpointArgs {
  std::filesystem::path save_dir;
  int64_t global_step = 0;
  size_t consumed_train_samples = 0;
  int64_t n_layer = 0;
  int64_t n_head = 0;
  int64_t n_kv_head = 0;
  int64_t n_embd = 0;
  int64_t original_vocab_size = 0;
  int64_t padded_vocab_size = 0;
  int ddp_size = 1;
  int tp_size = 1;
  int sp_size = 1;
  int cp_size = 1;
  int pp_size = 1;
  int vpp_size = 1;
  std::filesystem::path checkpoint_root_dir;
  size_t max_checkpoint_keep = 0;
  const nn::parallel::Rank &rank;
  const nn::Module &model;
  const Optimizer *optimizer = nullptr;
  const LRScheduler *lr_scheduler = nullptr;
  int64_t epoch = 0;
  bool skip_vocab_validation = false;
  // Optional hook for caller-owned payload (e.g. DataLoader sampler order and
  // training RNG). It receives the final iteration directory and runs before
  // the latest pointer is published, so all state is written atomically.
  std::function<void(const std::filesystem::path &)> pre_commit = nullptr;
};

ResumeFromCheckpointResult ResumeFromCheckpoint(
    const ResumeFromCheckpointArgs &args);

void SaveCheckpoint(const SaveCheckpointArgs &args);

size_t DataLoaderBatchesToSkip(size_t consumed_train_samples,
                               size_t local_batch_size, size_t ddp_world_size);
