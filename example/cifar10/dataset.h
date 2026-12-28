#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::vision {

// CIFAR-10 binary dataset reader (supports standard cifar-10-batches-bin
// layout: data_batch_1..5.bin and test_batch.bin).
class Cifar10Dataset : public Dataset {
 public:
  static constexpr int64_t kChannels = 3;
  static constexpr int64_t kHeight = 32;
  static constexpr int64_t kWidth = 32;
  static constexpr int64_t kImageBytes = kChannels * kHeight * kWidth;
  static constexpr int64_t kRecordBytes = 1 + kImageBytes;
  static constexpr int64_t kNumClasses = 10;

  Cifar10Dataset(const std::string &dataset_dir, bool train,
                 bool augment = false);

  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t idx) const override;
  size_t Size() const override;

  // Builds a contiguous NCHW batch [B, 3, 32, 32] (FP32) and labels [B] (INT64)
  // using an explicit RNG for deterministic, checkpoint-resumable augmentation.
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> LoadBatch(
      const std::vector<size_t> &indices, std::mt19937 *rng) const;

 private:
  void LoadBinFile(const std::string &path);

  bool train_ = true;
  bool augment_ = false;
  std::vector<uint8_t> images_;  // flat [N, 3, 32, 32]
  std::vector<uint8_t> labels_;  // flat [N]
};

// Generates equal-length, full-coverage per-rank sample index shards for an
// epoch (matching PyTorch DistributedSampler with drop_last=false).
// Every rank receives exactly ceil(total_samples / ddp_world_size) indices so
// all ranks execute identical step counts, LR scheduler steps, and collective
// sequences. When total_samples is divisible by ddp_world_size, shards are
// strictly disjoint; otherwise at most (ddp_world_size - 1) wrap-around
// padding samples are appended.
std::vector<size_t> BuildEpochShardIndices(size_t total_samples, bool shuffle,
                                           int ddp_rank, int ddp_world_size,
                                           std::mt19937 *rng);

std::string SerializeRngState(const std::mt19937 &rng);
void DeserializeRngState(const std::string &state, std::mt19937 *rng);

std::filesystem::path RankAugRngStatePath(
    const std::filesystem::path &checkpoint_dir, int ddp_rank);
void SaveRankAugRngState(const std::filesystem::path &checkpoint_dir,
                         int ddp_rank, const std::mt19937 &aug_rng);
bool LoadRankAugRngState(const std::filesystem::path &checkpoint_dir,
                         int ddp_rank, std::mt19937 *aug_rng);

}  // namespace infini_train::vision
