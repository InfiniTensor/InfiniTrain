#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::vision {

class Cifar10Dataset;

struct VisionBatch {
  std::shared_ptr<Tensor> images;
  std::shared_ptr<Tensor> labels;
  size_t batch_size = 0;
};

// 4D NCHW Vision DataLoader with deterministic per-epoch shuffle, exact
// non-overlapping DDP sharding across ranks, index dumping for verification,
// and RNG state serialization for checkpoint resume.
class VisionDataLoader {
 public:
  VisionDataLoader(std::shared_ptr<Cifar10Dataset> dataset, size_t batch_size,
                   bool shuffle = true, bool drop_last = false,
                   int ddp_rank = 0, int ddp_world_size = 1,
                   uint64_t base_seed = 42, bool prefetch = false,
                   bool equalize_ddp_shards = true);
  ~VisionDataLoader();

  VisionDataLoader(const VisionDataLoader &) = delete;
  VisionDataLoader &operator=(const VisionDataLoader &) = delete;

  // Prepare deterministic index permutation and shard for the given epoch.
  void SetEpoch(int64_t epoch);

  // Reset batch cursor to the beginning of the current epoch.
  void Reset();

  bool HasNext() const;
  VisionBatch NextBatch();

  size_t NumBatches() const;
  size_t NumRankSamples() const;
  size_t BatchCursor() const;
  void SetBatchCursor(size_t batch_idx);

  const std::vector<size_t> &RankIndices() const;
  void DumpRankIndices(const std::filesystem::path &output_path) const;

  std::string SerializeRngState() const;
  void DeserializeRngState(const std::string &state);

 private:
  void BuildEpochIndices();
  VisionBatch LoadBatchAt(size_t batch_idx) const;
  void PrefetchWorkerLoop();
  void CancelPrefetch();
  void LaunchPrefetch(size_t batch_idx);

  std::shared_ptr<Cifar10Dataset> dataset_;
  size_t batch_size_ = 1;
  bool shuffle_ = true;
  bool drop_last_ = false;
  int ddp_rank_ = 0;
  int ddp_world_size_ = 1;
  uint64_t base_seed_ = 42;
  bool prefetch_ = false;
  bool equalize_ddp_shards_ = true;
  int64_t epoch_ = 0;
  std::mt19937 rng_;
  std::vector<size_t> rank_indices_;
  size_t batch_cursor_ = 0;
  std::mutex prefetch_mu_;
  std::condition_variable prefetch_cv_;
  std::condition_variable prefetch_done_cv_;
  std::thread prefetch_thread_;
  bool prefetch_stop_ = false;
  bool prefetch_requested_ = false;
  bool prefetch_busy_ = false;
  bool prefetch_ready_ = false;
  size_t prefetch_target_idx_ = 0;
  VisionBatch prefetched_batch_;
};

}  // namespace infini_train::vision
