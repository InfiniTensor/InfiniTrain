#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::example::cifar10 {

// Official CIFAR-10 binary format dataset reader (cifar-10-batches-bin).
// Outputs contiguous 4D NCHW FP32 images [B, 3, 32, 32] and kINT64 labels [B].
class CIFAR10Dataset {
 public:
  static constexpr int64_t kChannels = 3;
  static constexpr int64_t kHeight = 32;
  static constexpr int64_t kWidth = 32;
  static constexpr int64_t kPixelsPerImage = kChannels * kHeight * kWidth;
  static constexpr int64_t kImageBytes = kPixelsPerImage;
  static constexpr int64_t kRecordBytes = 1 + kImageBytes;
  static constexpr int64_t kRecordsPerBatchFile = 10000;
  static constexpr int64_t kPadSize = 4;

  CIFAR10Dataset(const std::filesystem::path &dataset_dir, bool train,
                 std::array<float, 3> mean = {0.4914f, 0.4822f, 0.4465f},
                 std::array<float, 3> std = {0.2470f, 0.2435f, 0.2616f});

  size_t Size() const;

  // Extracts one normalized CHW sample into dst_chw (size 3*32*32).
  // When augment is true, applies zero-pad(4) + RandomCrop(32x32) +
  // RandomHorizontalFlip(0.5) using stateless SplitMix64(seed, epoch, idx).
  void ExtractSample(size_t global_idx, float *dst_chw, bool augment,
                     uint64_t seed, int64_t epoch) const;

  // Fills caller-provided host tensors images_out [batch_size, 3, 32, 32] FP32
  // and labels_out [batch_size] INT64 in place without heap allocations.
  void GetBatchInto(const size_t *indices, size_t batch_size, bool augment,
                    uint64_t seed, int64_t epoch, Tensor *images_out,
                    Tensor *labels_out) const;

  // Builds a contiguous batch: images [B, 3, 32, 32] FP32, labels [B] INT64.
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> GetBatch(
      const std::vector<size_t> &indices, bool augment, uint64_t seed,
      int64_t epoch) const;

 private:
  std::vector<uint8_t> raw_images_;
  std::vector<int64_t> labels_;
  std::array<float, 3> mean_;
  std::array<float, 3> std_;
  std::array<std::array<float, 256>, kChannels> norm_lut_{};
};

// Stateful epoch shuffler + DDP-ready disjoint full-coverage rank sharder (no
// drop_last) with serializable mt19937 RNG state for exact checkpoint resume.
class CIFAR10BatchLoader {
 public:
  CIFAR10BatchLoader(std::shared_ptr<const CIFAR10Dataset> dataset,
                     size_t local_batch_size, bool shuffle, bool augment,
                     uint32_t seed, int rank = 0, int world_size = 1,
                     std::filesystem::path dump_indices_dir = {});

  // Prepares the full epoch permutation, slices this rank's disjoint shard, and
  // optionally writes rank_<R>_epoch_<E>.txt to dump_indices_dir_.
  void StartEpoch(int64_t epoch);

  bool HasNext() const;
  bool IsEpochInitializedFor(int64_t epoch) const;

  // Returns the next local batch {images [B,3,32,32] FP32, labels [B] INT64}
  // in freshly allocated host tensors.
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> NextBatch();

  // Fills the next local batch into reusable host staging tensors of capacity
  // local_batch_size_ (returning zero-copy views on shorter tail batches).
  // Callers must consume or transfer the returned tensors before the next call.
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> NextBatchInto(
      const std::shared_ptr<Tensor> &images_staging,
      const std::shared_ptr<Tensor> &labels_staging);

  static size_t ShardSampleCount(size_t total_samples, int rank,
                                 int world_size);

  size_t NumBatchesPerEpoch() const;
  size_t RankSampleCount() const;
  size_t LocalBatchSize() const;
  size_t Cursor() const;
  int64_t CurrentEpoch() const;

  // Serializes base_seed, resume epoch/cursor, and mt19937 state for
  // TrainerState::rng_state so both mid-epoch and epoch-boundary resumes are
  // bitwise reproducible.
  std::string SerializeState() const;

  // Restores RNG & epoch cursor state; sets *out_resume_epoch to the epoch at
  // which training should continue.
  void RestoreState(const std::string &serialized, int64_t *out_resume_epoch);

 private:
  void BuildEpochShard(int64_t epoch, bool dump_to_disk);

  std::shared_ptr<const CIFAR10Dataset> dataset_;
  size_t local_batch_size_ = 128;
  bool shuffle_ = true;
  bool augment_ = true;
  uint32_t seed_ = 42;
  int rank_ = 0;
  int world_size_ = 1;
  std::filesystem::path dump_indices_dir_;

  std::mt19937 shuffle_rng_;
  std::mt19937 epoch_start_rng_;
  int64_t current_epoch_ = -1;
  bool epoch_initialized_ = false;
  std::vector<size_t> rank_indices_;
  size_t cursor_ = 0;
};

}  // namespace infini_train::example::cifar10
