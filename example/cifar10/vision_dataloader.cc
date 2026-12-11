#include "example/cifar10/vision_dataloader.h"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"

namespace infini_train::vision {

namespace {

uint32_t MixSampleSeed(uint64_t base_seed, int64_t epoch, size_t sample_pos) {
  uint64_t z = base_seed ^
               (static_cast<uint64_t>(epoch) * 0x9E3779B97F4A7C15ULL) ^
               (static_cast<uint64_t>(sample_pos) * 0xBF58476D1CE4E5B9ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return static_cast<uint32_t>(z & 0xFFFFFFFFULL);
}

}  // namespace

VisionDataLoader::VisionDataLoader(std::shared_ptr<Cifar10Dataset> dataset,
                                   size_t batch_size, bool shuffle,
                                   bool drop_last, int ddp_rank,
                                   int ddp_world_size, uint64_t base_seed,
                                   bool prefetch, bool equalize_ddp_shards)
    : dataset_(std::move(dataset)),
      batch_size_(batch_size),
      shuffle_(shuffle),
      drop_last_(drop_last),
      ddp_rank_(ddp_rank),
      ddp_world_size_(ddp_world_size),
      base_seed_(base_seed),
      prefetch_(prefetch),
      equalize_ddp_shards_(equalize_ddp_shards),
      rng_(static_cast<uint32_t>(base_seed)) {
  CHECK(dataset_ != nullptr) << "VisionDataLoader: dataset must not be null";
  CHECK_GT(batch_size_, 0U) << "VisionDataLoader: batch_size must be > 0";
  CHECK_GT(ddp_world_size_, 0)
      << "VisionDataLoader: ddp_world_size must be > 0";
  CHECK_GE(ddp_rank_, 0);
  CHECK_LT(ddp_rank_, ddp_world_size_);
  SetEpoch(0);
  if (prefetch_) {
    prefetch_thread_ = std::thread(&VisionDataLoader::PrefetchWorkerLoop, this);
  }
}

VisionDataLoader::~VisionDataLoader() {
  if (prefetch_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(prefetch_mu_);
      prefetch_stop_ = true;
      prefetch_requested_ = false;
    }
    prefetch_cv_.notify_one();
    prefetch_thread_.join();
  }
}

void VisionDataLoader::PrefetchWorkerLoop() {
  while (true) {
    size_t target_idx = 0;
    {
      std::unique_lock<std::mutex> lock(prefetch_mu_);
      prefetch_cv_.wait(
          lock, [this]() { return prefetch_stop_ || prefetch_requested_; });
      if (prefetch_stop_) {
        return;
      }
      target_idx = prefetch_target_idx_;
      prefetch_requested_ = false;
      prefetch_busy_ = true;
    }

    VisionBatch batch = LoadBatchAt(target_idx);

    {
      std::lock_guard<std::mutex> lock(prefetch_mu_);
      prefetched_batch_ = std::move(batch);
      prefetch_ready_ = true;
      prefetch_busy_ = false;
    }
    prefetch_done_cv_.notify_all();
  }
}

void VisionDataLoader::CancelPrefetch() {
  if (!prefetch_) {
    return;
  }
  std::unique_lock<std::mutex> lock(prefetch_mu_);
  prefetch_requested_ = false;
  prefetch_done_cv_.wait(lock, [this]() { return !prefetch_busy_; });
  prefetch_ready_ = false;
  prefetched_batch_ = VisionBatch{};
}

void VisionDataLoader::LaunchPrefetch(size_t batch_idx) {
  if (!prefetch_ || batch_idx >= NumBatches()) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(prefetch_mu_);
    prefetch_target_idx_ = batch_idx;
    prefetch_ready_ = false;
    prefetch_requested_ = true;
  }
  prefetch_cv_.notify_one();
}

void VisionDataLoader::SetEpoch(int64_t epoch) {
  CancelPrefetch();
  epoch_ = epoch;
  rng_.seed(static_cast<uint32_t>(base_seed_ +
                                  static_cast<uint64_t>(epoch_) * 1000003ULL));
  BuildEpochIndices();
  batch_cursor_ = 0;
}

void VisionDataLoader::BuildEpochIndices() {
  const size_t total = dataset_->Size();
  std::vector<size_t> perm(total);
  std::iota(perm.begin(), perm.end(), 0U);
  if (shuffle_) {
    std::shuffle(perm.begin(), perm.end(), rng_);
  }

  rank_indices_.clear();
  if (ddp_world_size_ == 1) {
    rank_indices_ = std::move(perm);
    return;
  }

  if (total == 0U) {
    return;
  }

  const size_t world_size = static_cast<size_t>(ddp_world_size_);
  const size_t rank = static_cast<size_t>(ddp_rank_);

  if (equalize_ddp_shards_) {
    // Match PyTorch DistributedSampler semantics so every DDP rank executes the
    // exact same number of batches per epoch (preventing collective hangs on
    // uneven tails). When total % world_size == 0, no padding or truncation
    // occurs and shards remain strictly pairwise disjoint over [0, total).
    const size_t shard_total =
        drop_last_ ? (total / world_size) * world_size
                   : ((total + world_size - 1U) / world_size) * world_size;
    rank_indices_.reserve(shard_total / world_size);
    for (size_t i = rank; i < shard_total; i += world_size) {
      rank_indices_.push_back(perm[i % total]);
    }
    return;
  }

  // Exact strided partition without padding (used for evaluation so every
  // sample in [0, total) is scored exactly once).
  rank_indices_.reserve((total + world_size - 1U) / world_size);
  for (size_t i = rank; i < total; i += world_size) {
    rank_indices_.push_back(perm[i]);
  }
}

void VisionDataLoader::Reset() {
  CancelPrefetch();
  batch_cursor_ = 0;
}

size_t VisionDataLoader::NumRankSamples() const { return rank_indices_.size(); }

size_t VisionDataLoader::NumBatches() const {
  const size_t n = rank_indices_.size();
  if (n == 0U) {
    return 0U;
  }
  if (drop_last_) {
    return n / batch_size_;
  }
  return ((n - 1U) / batch_size_) + 1U;
}

bool VisionDataLoader::HasNext() const { return batch_cursor_ < NumBatches(); }

size_t VisionDataLoader::BatchCursor() const { return batch_cursor_; }

void VisionDataLoader::SetBatchCursor(size_t batch_idx) {
  CancelPrefetch();
  CHECK_LE(batch_idx, NumBatches());
  batch_cursor_ = batch_idx;
}

VisionBatch VisionDataLoader::LoadBatchAt(size_t batch_idx) const {
  const size_t start = batch_idx * batch_size_;
  const size_t end = std::min(start + batch_size_, rank_indices_.size());
  const size_t cur_bs = end - start;

  auto images = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(cur_bs),
                           Cifar10Dataset::kChannels, Cifar10Dataset::kHeight,
                           Cifar10Dataset::kWidth},
      DataType::kFLOAT32, Device());
  auto labels = std::make_shared<Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(cur_bs)}, DataType::kINT64,
      Device());

  float *img_ptr = static_cast<float *>(images->DataPtr());
  int64_t *lbl_ptr = static_cast<int64_t *>(labels->DataPtr());
  const size_t sample_floats = Cifar10Dataset::kImageBytes;
  const bool do_aug = dataset_->augment();

  // Run batch materialization on a single thread (either caller or persistent
  // prefetch worker) to avoid uncapped OpenMP thread-team storms on high-core
  // cgroup-throttled hosts for tiny CIFAR-10 batches (~384 KB).
  for (size_t i = 0; i < cur_bs; ++i) {
    const size_t global_idx = rank_indices_[start + i];
    if (do_aug) {
      std::mt19937 sample_rng(MixSampleSeed(base_seed_, epoch_, global_idx));
      dataset_->WriteSampleTo(global_idx, img_ptr + i * sample_floats,
                              lbl_ptr + i, &sample_rng);
    } else {
      dataset_->WriteSampleTo(global_idx, img_ptr + i * sample_floats,
                              lbl_ptr + i, nullptr);
    }
  }

  return VisionBatch{
      .images = std::move(images),
      .labels = std::move(labels),
      .batch_size = cur_bs,
  };
}

VisionBatch VisionDataLoader::NextBatch() {
  CHECK(HasNext()) << "VisionDataLoader: NextBatch called past end of epoch";
  const size_t cur_idx = batch_cursor_;
  ++batch_cursor_;

  VisionBatch batch;
  bool got_prefetched = false;
  if (prefetch_) {
    std::unique_lock<std::mutex> lock(prefetch_mu_);
    if ((prefetch_requested_ || prefetch_busy_ || prefetch_ready_) &&
        prefetch_target_idx_ == cur_idx) {
      prefetch_done_cv_.wait(
          lock, [this]() { return prefetch_ready_ && !prefetch_busy_; });
      batch = std::move(prefetched_batch_);
      prefetched_batch_ = VisionBatch{};
      prefetch_ready_ = false;
      got_prefetched = true;
    }
  }
  if (!got_prefetched) {
    CancelPrefetch();
    batch = LoadBatchAt(cur_idx);
  }

  if (prefetch_ && batch_cursor_ < NumBatches()) {
    LaunchPrefetch(batch_cursor_);
  }
  return batch;
}

const std::vector<size_t> &VisionDataLoader::RankIndices() const {
  return rank_indices_;
}

void VisionDataLoader::DumpRankIndices(
    const std::filesystem::path &output_path) const {
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path());
  }
  std::ofstream ofs(output_path);
  CHECK(ofs.is_open()) << "VisionDataLoader: failed to open " << output_path;
  for (const size_t idx : rank_indices_) {
    ofs << idx << "\n";
  }
}

std::string VisionDataLoader::SerializeRngState() const {
  std::ostringstream oss;
  oss << rng_;
  return oss.str();
}

void VisionDataLoader::DeserializeRngState(const std::string &state) {
  if (state.empty()) {
    return;
  }
  std::istringstream iss(state);
  iss >> rng_;
  CHECK(!iss.fail()) << "VisionDataLoader: failed to deserialize RNG state";
}

}  // namespace infini_train::vision
