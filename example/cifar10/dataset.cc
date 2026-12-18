#include "example/cifar10/dataset.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {

namespace {

constexpr uint64_t kSplitMixIncrement = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t kSplitMixMul1 = 0xbf58476d1ce4e5b9ULL;
constexpr uint64_t kSplitMixMul2 = 0x94d049bb133111ebULL;

uint64_t SplitMix64(uint64_t x) {
  x += kSplitMixIncrement;
  x = (x ^ (x >> 30)) * kSplitMixMul1;
  x = (x ^ (x >> 27)) * kSplitMixMul2;
  return x ^ (x >> 31);
}

// Stateless counter-based hash keyed by (seed, epoch, global_sample_idx, salt).
uint64_t SampleHash(uint64_t seed, int64_t epoch, size_t global_idx,
                    uint64_t salt) {
  uint64_t h = SplitMix64(seed ^ 0x243f6a8885a308d3ULL);
  h = SplitMix64(h ^ (static_cast<uint64_t>(epoch) + 0x13198a2e03707344ULL));
  h = SplitMix64(h ^
                 (static_cast<uint64_t>(global_idx) + 0xa4093822299f31d0ULL));
  return SplitMix64(h ^ salt);
}

std::filesystem::path ResolveBinDir(const std::filesystem::path &dataset_dir) {
  if (std::filesystem::exists(dataset_dir / "data_batch_1.bin")) {
    return dataset_dir;
  }
  const auto nested = dataset_dir / "cifar-10-batches-bin";
  if (std::filesystem::exists(nested / "data_batch_1.bin")) {
    return nested;
  }
  LOG(FATAL) << "CIFAR-10 binary batch files not found under: " << dataset_dir
             << " (expected data_batch_1.bin .. data_batch_5.bin and "
                "test_batch.bin)";
  return dataset_dir;
}

}  // namespace

CIFAR10Dataset::CIFAR10Dataset(const std::filesystem::path &dataset_dir,
                               bool train, std::array<float, 3> mean,
                               std::array<float, 3> std)
    : mean_(mean), std_(std) {
  for (size_t c = 0; c < static_cast<size_t>(kChannels); ++c) {
    CHECK_GT(std_[c], 0.0f) << "CIFAR10Dataset std must be positive";
    for (int v = 0; v < 256; ++v) {
      // Exact division matches torchvision ToTensor() (/ 255.0f) + Normalize()
      // (/ std) to 0 ULP.
      norm_lut_[c][static_cast<size_t>(v)] =
          (static_cast<float>(v) / 255.0f - mean_[c]) / std_[c];
    }
  }

  const auto bin_dir = ResolveBinDir(dataset_dir);
  std::vector<std::filesystem::path> files;
  if (train) {
    files.reserve(5);
    for (int i = 1; i <= 5; ++i) {
      files.push_back(bin_dir / std::format("data_batch_{}.bin", i));
    }
  } else {
    files.push_back(bin_dir / "test_batch.bin");
  }

  const size_t total_samples =
      files.size() * static_cast<size_t>(kRecordsPerBatchFile);
  raw_images_.resize(total_samples * static_cast<size_t>(kImageBytes));
  labels_.resize(total_samples);

  std::vector<uint8_t> record_buf(static_cast<size_t>(kRecordBytes));
  size_t sample_idx = 0;
  for (const auto &file_path : files) {
    std::ifstream ifs(file_path, std::ios::binary);
    CHECK(ifs.is_open()) << "Failed to open CIFAR-10 file: " << file_path;
    const auto file_size = std::filesystem::file_size(file_path);
    const auto expected_size =
        static_cast<uintmax_t>(kRecordsPerBatchFile * kRecordBytes);
    CHECK_EQ(file_size, expected_size)
        << "Unexpected CIFAR-10 file size for " << file_path;

    for (int64_t i = 0; i < kRecordsPerBatchFile; ++i) {
      ifs.read(reinterpret_cast<char *>(record_buf.data()), kRecordBytes);
      CHECK(ifs.good()) << "Failed to read record " << i << " from "
                        << file_path;
      const uint8_t label = record_buf[0];
      CHECK_LT(label, 10u) << "Invalid CIFAR-10 label: "
                           << static_cast<int>(label);
      labels_[sample_idx] = static_cast<int64_t>(label);
      std::copy_n(
          record_buf.data() + 1, static_cast<size_t>(kImageBytes),
          raw_images_.data() + sample_idx * static_cast<size_t>(kImageBytes));
      ++sample_idx;
    }
  }
}

size_t CIFAR10Dataset::Size() const { return labels_.size(); }

void CIFAR10Dataset::ExtractSample(size_t global_idx, float *dst_chw,
                                   bool augment, uint64_t seed,
                                   int64_t epoch) const {
  CHECK_LT(global_idx, labels_.size());
  const uint8_t *src =
      raw_images_.data() + global_idx * static_cast<size_t>(kImageBytes);

  int64_t crop_y = kPadSize;
  int64_t crop_x = kPadSize;
  bool hflip = false;
  if (augment) {
    // Padded image is (32 + 2*4) = 40; valid top-left crop coords are [0, 8].
    const uint64_t max_offset = static_cast<uint64_t>(2 * kPadSize + 1);
    crop_y = static_cast<int64_t>(
        SampleHash(seed, epoch, global_idx, /*salt=*/0) % max_offset);
    crop_x = static_cast<int64_t>(
        SampleHash(seed, epoch, global_idx, /*salt=*/1) % max_offset);
    hflip = (SampleHash(seed, epoch, global_idx, /*salt=*/2) & 1ULL) != 0ULL;
  }

  constexpr int64_t kPlaneSize = kHeight * kWidth;

  for (int64_t c = 0; c < kChannels; ++c) {
    const float *lut = norm_lut_[static_cast<size_t>(c)].data();
    // Zero-padding before Normalize matches torchvision:
    // RandomCrop(32, padding=4) -> RandomHorizontalFlip -> ToTensor ->
    // Normalize
    const float zero_norm = lut[0];
    const uint8_t *src_plane = src + c * kPlaneSize;
    float *dst_plane = dst_chw + c * kPlaneSize;

    for (int64_t y = 0; y < kHeight; ++y) {
      const int64_t src_y = y + crop_y - kPadSize;
      float *dst_row = dst_plane + y * kWidth;
      if (src_y < 0 || src_y >= kHeight) {
        std::fill_n(dst_row, kWidth, zero_norm);
        continue;
      }
      const uint8_t *src_row = src_plane + src_y * kWidth;
      for (int64_t x = 0; x < kWidth; ++x) {
        const int64_t out_x = hflip ? (kWidth - 1 - x) : x;
        const int64_t src_x = out_x + crop_x - kPadSize;
        dst_row[x] =
            (src_x < 0 || src_x >= kWidth) ? zero_norm : lut[src_row[src_x]];
      }
    }
  }
}

void CIFAR10Dataset::GetBatchInto(const size_t *indices, size_t batch_size,
                                  bool augment, uint64_t seed, int64_t epoch,
                                  Tensor *images_out,
                                  Tensor *labels_out) const {
  CHECK_GT(batch_size, 0u)
      << "CIFAR10Dataset::GetBatchInto requires non-empty batch";
  CHECK(indices != nullptr);
  CHECK(images_out != nullptr && labels_out != nullptr);
  CHECK(images_out->GetDevice().IsCPU() && labels_out->GetDevice().IsCPU());
  CHECK(images_out->Dtype() == DataType::kFLOAT32 &&
        labels_out->Dtype() == DataType::kINT64);
  const int64_t bs = static_cast<int64_t>(batch_size);
  CHECK(images_out->Dims() ==
        (std::vector<int64_t>{bs, kChannels, kHeight, kWidth}));
  CHECK(labels_out->Dims() == (std::vector<int64_t>{bs}));

  auto *img_ptr = static_cast<float *>(images_out->DataPtr());
  auto *lbl_ptr = static_cast<int64_t *>(labels_out->DataPtr());

  // ExtractSample is completely stateless per sample, so parallelizing across
  // the batch is bitwise deterministic across thread counts.
#ifdef USE_OMP
#pragma omp parallel for schedule(static) if (bs >= 16)
#endif
  for (int64_t i = 0; i < bs; ++i) {
    const size_t global_idx = indices[static_cast<size_t>(i)];
    ExtractSample(global_idx, img_ptr + i * kPixelsPerImage, augment, seed,
                  epoch);
    lbl_ptr[i] = labels_[global_idx];
  }
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CIFAR10Dataset::GetBatch(const std::vector<size_t> &indices, bool augment,
                         uint64_t seed, int64_t epoch) const {
  CHECK(!indices.empty())
      << "CIFAR10Dataset::GetBatch requires non-empty batch";
  const int64_t batch_size = static_cast<int64_t>(indices.size());
  auto images = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, kChannels, kHeight, kWidth},
      DataType::kFLOAT32, Device());
  auto labels = std::make_shared<Tensor>(std::vector<int64_t>{batch_size},
                                         DataType::kINT64, Device());
  GetBatchInto(indices.data(), indices.size(), augment, seed, epoch,
               images.get(), labels.get());
  return {images, labels};
}

// -----------------------------------------------------------------------------
// CIFAR10BatchLoader
// -----------------------------------------------------------------------------

CIFAR10BatchLoader::CIFAR10BatchLoader(
    std::shared_ptr<const CIFAR10Dataset> dataset, size_t local_batch_size,
    bool shuffle, bool augment, uint32_t seed, int rank, int world_size,
    std::filesystem::path dump_indices_dir)
    : dataset_(std::move(dataset)),
      local_batch_size_(local_batch_size),
      shuffle_(shuffle),
      augment_(augment),
      seed_(seed),
      rank_(rank),
      world_size_(world_size),
      dump_indices_dir_(std::move(dump_indices_dir)),
      shuffle_rng_(seed),
      epoch_start_rng_(seed) {
  CHECK(dataset_ != nullptr);
  CHECK_GT(local_batch_size_, 0u);
  CHECK_GT(world_size_, 0);
  CHECK_GE(rank_, 0);
  CHECK_LT(rank_, world_size_);
}

void CIFAR10BatchLoader::BuildEpochShard(int64_t epoch, bool dump_to_disk) {
  const size_t total = dataset_->Size();
  epoch_start_rng_ = shuffle_rng_;

  std::vector<size_t> all_indices(total);
  std::iota(all_indices.begin(), all_indices.end(), size_t{0});
  if (shuffle_) {
    std::shuffle(all_indices.begin(), all_indices.end(), shuffle_rng_);
  }

  // Disjoint full-coverage contiguous sharding across ranks (no drop_last).
  // For N=50000 and world_size=2, each rank receives 25000 samples
  // (390 * 64 + 40 tail batch).
  const size_t base = total / static_cast<size_t>(world_size_);
  const size_t rem = total % static_cast<size_t>(world_size_);
  const size_t r = static_cast<size_t>(rank_);
  const size_t start = r * base + std::min<size_t>(r, rem);
  const size_t count = ShardSampleCount(total, rank_, world_size_);

  rank_indices_.assign(
      all_indices.begin() + static_cast<std::ptrdiff_t>(start),
      all_indices.begin() + static_cast<std::ptrdiff_t>(start + count));
  current_epoch_ = epoch;
  epoch_initialized_ = true;
  cursor_ = 0;

  if (dump_to_disk && !dump_indices_dir_.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(dump_indices_dir_, ec);
    CHECK(!ec || std::filesystem::is_directory(dump_indices_dir_))
        << "Failed to create index dump directory: " << dump_indices_dir_
        << " (" << ec.message() << ")";
    const auto out_path =
        dump_indices_dir_ / std::format("rank_{}_epoch_{}.txt", rank_, epoch);
    std::ofstream ofs(out_path);
    CHECK(ofs.is_open()) << "Failed to open index dump file: " << out_path;
    for (const size_t idx : rank_indices_) {
      ofs << idx << '\n';
    }
  }
}

void CIFAR10BatchLoader::StartEpoch(int64_t epoch) {
  BuildEpochShard(epoch, /*dump_to_disk=*/true);
}

bool CIFAR10BatchLoader::HasNext() const {
  return epoch_initialized_ && cursor_ < rank_indices_.size();
}

bool CIFAR10BatchLoader::IsEpochInitializedFor(int64_t epoch) const {
  return epoch_initialized_ && current_epoch_ == epoch;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CIFAR10BatchLoader::NextBatch() {
  CHECK(HasNext()) << "CIFAR10BatchLoader::NextBatch called at end of epoch";
  const size_t start = cursor_;
  const size_t end =
      std::min<size_t>(cursor_ + local_batch_size_, rank_indices_.size());
  const size_t cur_bs = end - start;
  cursor_ = end;
  const int64_t bs = static_cast<int64_t>(cur_bs);
  auto images = std::make_shared<Tensor>(
      std::vector<int64_t>{bs, CIFAR10Dataset::kChannels,
                           CIFAR10Dataset::kHeight, CIFAR10Dataset::kWidth},
      DataType::kFLOAT32, Device());
  auto labels = std::make_shared<Tensor>(std::vector<int64_t>{bs},
                                         DataType::kINT64, Device());
  dataset_->GetBatchInto(rank_indices_.data() + start, cur_bs, augment_, seed_,
                         current_epoch_, images.get(), labels.get());
  return {images, labels};
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CIFAR10BatchLoader::NextBatchInto(
    const std::shared_ptr<Tensor> &images_staging,
    const std::shared_ptr<Tensor> &labels_staging) {
  CHECK(HasNext())
      << "CIFAR10BatchLoader::NextBatchInto called at end of epoch";
  CHECK(images_staging != nullptr && labels_staging != nullptr);
  const size_t start = cursor_;
  const size_t end =
      std::min<size_t>(cursor_ + local_batch_size_, rank_indices_.size());
  const size_t cur_bs = end - start;
  cursor_ = end;
  const int64_t bs = static_cast<int64_t>(cur_bs);
  std::shared_ptr<Tensor> images = images_staging;
  std::shared_ptr<Tensor> labels = labels_staging;
  if (cur_bs < local_batch_size_) {
    images = std::make_shared<Tensor>(
        *images_staging, 0,
        std::vector<int64_t>{bs, CIFAR10Dataset::kChannels,
                             CIFAR10Dataset::kHeight, CIFAR10Dataset::kWidth});
    labels =
        std::make_shared<Tensor>(*labels_staging, 0, std::vector<int64_t>{bs});
  }
  dataset_->GetBatchInto(rank_indices_.data() + start, cur_bs, augment_, seed_,
                         current_epoch_, images.get(), labels.get());
  return {images, labels};
}

size_t CIFAR10BatchLoader::ShardSampleCount(size_t total_samples, int rank,
                                            int world_size) {
  CHECK_GT(world_size, 0);
  CHECK_GE(rank, 0);
  CHECK_LT(rank, world_size);
  const size_t base = total_samples / static_cast<size_t>(world_size);
  const size_t rem = total_samples % static_cast<size_t>(world_size);
  return base + (static_cast<size_t>(rank) < rem ? 1 : 0);
}

size_t CIFAR10BatchLoader::NumBatchesPerEpoch() const {
  const size_t n = RankSampleCount();
  return (n + local_batch_size_ - 1) / local_batch_size_;
}

size_t CIFAR10BatchLoader::RankSampleCount() const {
  return ShardSampleCount(dataset_->Size(), rank_, world_size_);
}

size_t CIFAR10BatchLoader::LocalBatchSize() const { return local_batch_size_; }

size_t CIFAR10BatchLoader::Cursor() const { return cursor_; }

int64_t CIFAR10BatchLoader::CurrentEpoch() const { return current_epoch_; }

std::string CIFAR10BatchLoader::SerializeState() const {
  std::ostringstream oss;
  if (epoch_initialized_ && cursor_ < rank_indices_.size()) {
    // Mid-epoch: save the RNG snapshot from the start of current_epoch_ and
    // world_size_ so RestoreState validates topology and regenerates the exact
    // same epoch shard before advancing cursor_.
    oss << "v1|" << seed_ << '|' << world_size_ << '|' << current_epoch_ << '|'
        << cursor_ << '|' << epoch_start_rng_;
  } else {
    // End-of-epoch, before epoch 0, or right after an epoch-boundary restore
    // (where current_epoch_ is -1 or resume_epoch - 1).
    const int64_t next_epoch = current_epoch_ + 1;
    oss << "v1|" << seed_ << '|' << world_size_ << '|' << next_epoch << "|0|"
        << shuffle_rng_;
  }
  return oss.str();
}

void CIFAR10BatchLoader::RestoreState(const std::string &serialized,
                                      int64_t *out_resume_epoch) {
  CHECK(out_resume_epoch != nullptr);
  if (serialized.empty()) {
    *out_resume_epoch = 0;
    return;
  }

  const auto p1 = serialized.find('|');
  CHECK(p1 != std::string::npos) << "Malformed CIFAR10 RNG state";
  const std::string version = serialized.substr(0, p1);
  CHECK_EQ(version, "v1") << "Unsupported CIFAR10 RNG state version: "
                          << version;

  const auto p2 = serialized.find('|', p1 + 1);
  CHECK(p2 != std::string::npos) << "Malformed CIFAR10 RNG state fields";
  const auto p3 = serialized.find('|', p2 + 1);
  CHECK(p3 != std::string::npos) << "Malformed CIFAR10 RNG state fields";
  const auto p4 = serialized.find('|', p3 + 1);
  CHECK(p4 != std::string::npos) << "Malformed CIFAR10 RNG state fields";
  const auto p5 = serialized.find('|', p4 + 1);
  CHECK(p5 != std::string::npos) << "Malformed CIFAR10 RNG state fields";

  // Format: v1|seed|world_size|epoch|cursor|rng
  seed_ =
      static_cast<uint32_t>(std::stoul(serialized.substr(p1 + 1, p2 - p1 - 1)));
  const int saved_world_size =
      std::stoi(serialized.substr(p2 + 1, p3 - p2 - 1));
  const int64_t resume_epoch =
      std::stoll(serialized.substr(p3 + 1, p4 - p3 - 1));
  const size_t resume_cursor =
      static_cast<size_t>(std::stoull(serialized.substr(p4 + 1, p5 - p4 - 1)));

  std::istringstream rng_iss(serialized.substr(p5 + 1));
  rng_iss >> shuffle_rng_;
  CHECK(!rng_iss.fail()) << "Failed to deserialize mt19937 RNG state";
  epoch_start_rng_ = shuffle_rng_;

  *out_resume_epoch = resume_epoch;
  if (resume_cursor > 0) {
    CHECK_EQ(saved_world_size, world_size_)
        << "Mid-epoch resume requires matching DDP world_size (checkpoint="
        << saved_world_size << ", current=" << world_size_ << ")";
    BuildEpochShard(resume_epoch, /*dump_to_disk=*/false);
    CHECK_LE(resume_cursor, rank_indices_.size());
    cursor_ = resume_cursor;
  } else {
    epoch_initialized_ = false;
    current_epoch_ = resume_epoch - 1;
    cursor_ = 0;
  }
}

}  // namespace infini_train::example::cifar10
