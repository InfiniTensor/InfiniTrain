#pragma once

#include <cstdint>
#include <filesystem>
#include <random>
#include <string_view>

namespace infini_train {
class LRScheduler;
class Optimizer;
namespace nn {
class Module;
}  // namespace nn

namespace vision {

struct TrainingState {
  int64_t epoch = 0;
  int64_t step = 0;
  int64_t step_in_epoch = 0;
  double epoch_loss = 0.0;
  std::mt19937 sampler_rng;
  std::mt19937 augment_rng;
};

// path is a checkpoint directory; each rank owns its own atomic file. run_id
// must identify the complete fixed run configuration (model, data, batch size,
// optimizer and scheduler options, augmentation, seeds, etc.). The caller must
// use the same identity on resume and synchronize ranks and compare progress
// before accepting a distributed checkpoint. Use a distinct directory per
// checkpoint generation so files from different saves cannot be combined.
//
// For a mid-epoch save, sampler_rng must be the state immediately before the
// current epoch's permutation was generated; the trainer regenerates that
// permutation and skips step_in_epoch batches. augment_rng is the state for the
// next augmentation. epoch_loss is the accumulated loss for the current epoch.
// Save only at a completed optimizer step, with no concurrent model updates.
void SaveTrainingCheckpoint(const std::filesystem::path &path,
                            const nn::Module &model, const Optimizer &optimizer,
                            const LRScheduler &scheduler,
                            const TrainingState &state, std::string_view run_id,
                            int rank, int world_size);

TrainingState LoadTrainingCheckpoint(const std::filesystem::path &path,
                                     nn::Module &model, Optimizer &optimizer,
                                     LRScheduler &scheduler,
                                     std::string_view run_id, int rank,
                                     int world_size);

}  // namespace vision
}  // namespace infini_train
