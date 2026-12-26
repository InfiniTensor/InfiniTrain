#pragma once

#include <cstddef>
#include <cstdint>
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

// Generates disjoint, full-coverage per-rank sample index shards for an epoch.
// Union over rank in [0, world_size) equals {0, ..., total_samples - 1} with
// zero pairwise overlap.
std::vector<size_t> BuildEpochShardIndices(size_t total_samples, bool shuffle,
                                           int ddp_rank, int ddp_world_size,
                                           std::mt19937 *rng);

std::string SerializeRngState(const std::mt19937 &rng);
void DeserializeRngState(const std::string &state, std::mt19937 *rng);

}  // namespace infini_train::vision
