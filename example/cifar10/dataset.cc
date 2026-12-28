#include "example/cifar10/dataset.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {

namespace {
constexpr std::array<float, 3> kCifarMean = {0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, 3> kCifarStd = {0.2023f, 0.1994f, 0.2010f};
constexpr int kCropPadding = 4;

std::filesystem::path ResolveCifarDir(const std::string &root) {
  std::filesystem::path p(root);
  if (std::filesystem::exists(p / "data_batch_1.bin")) {
    return p;
  }
  if (std::filesystem::exists(p / "cifar-10-batches-bin" /
                              "data_batch_1.bin")) {
    return p / "cifar-10-batches-bin";
  }
  return p;
}
}  // namespace

Cifar10Dataset::Cifar10Dataset(const std::string &dataset_dir, bool train,
                               bool augment)
    : train_(train), augment_(train && augment) {
  const auto resolved = ResolveCifarDir(dataset_dir);
  if (train_) {
    for (int i = 1; i <= 5; ++i) {
      LoadBinFile(
          (resolved / ("data_batch_" + std::to_string(i) + ".bin")).string());
    }
  } else {
    LoadBinFile((resolved / "test_batch.bin").string());
  }
  CHECK(!labels_.empty()) << "No CIFAR-10 samples loaded from " << resolved;
}

void Cifar10Dataset::LoadBinFile(const std::string &path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  CHECK(ifs.is_open()) << "Failed to open CIFAR-10 binary file: " << path;
  const std::streamsize file_size = ifs.tellg();
  CHECK_GT(file_size, 0);
  CHECK_EQ(file_size % kRecordBytes, 0)
      << "Unexpected CIFAR-10 binary file size: " << file_size << " (" << path
      << ")";
  ifs.seekg(0, std::ios::beg);

  const size_t num_records = static_cast<size_t>(file_size / kRecordBytes);
  std::vector<uint8_t> raw(static_cast<size_t>(file_size));
  ifs.read(reinterpret_cast<char *>(raw.data()), file_size);
  CHECK(ifs.good()) << "Failed reading CIFAR-10 binary file: " << path;

  const size_t prev_n = labels_.size();
  labels_.resize(prev_n + num_records);
  images_.resize((prev_n + num_records) * static_cast<size_t>(kImageBytes));

  for (size_t i = 0; i < num_records; ++i) {
    const uint8_t *rec = raw.data() + i * static_cast<size_t>(kRecordBytes);
    labels_[prev_n + i] = rec[0];
    std::copy_n(
        rec + 1, static_cast<size_t>(kImageBytes),
        images_.data() + (prev_n + i) * static_cast<size_t>(kImageBytes));
  }
}

size_t Cifar10Dataset::Size() const { return labels_.size(); }

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Cifar10Dataset::operator[](size_t idx) const {
  CHECK_LT(idx, labels_.size());
  auto img =
      std::make_shared<Tensor>(std::vector<int64_t>{kChannels, kHeight, kWidth},
                               DataType::kFLOAT32, Device());
  auto lbl = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kINT64,
                                      Device());
  float *dst = static_cast<float *>(img->DataPtr());
  const uint8_t *src = images_.data() + idx * static_cast<size_t>(kImageBytes);
  for (int c = 0; c < kChannels; ++c) {
    const float inv_std = 1.0f / kCifarStd[c];
    const float mean = kCifarMean[c];
    for (int i = 0; i < kHeight * kWidth; ++i) {
      const size_t off = static_cast<size_t>(c * kHeight * kWidth + i);
      dst[off] = (static_cast<float>(src[off]) / 255.0f - mean) * inv_std;
    }
  }
  *static_cast<int64_t *>(lbl->DataPtr()) = static_cast<int64_t>(labels_[idx]);
  return {img, lbl};
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Cifar10Dataset::LoadBatch(const std::vector<size_t> &indices,
                          std::mt19937 *rng) const {
  CHECK(!indices.empty());
  const int64_t bs = static_cast<int64_t>(indices.size());
  auto batch_img = std::make_shared<Tensor>(
      std::vector<int64_t>{bs, kChannels, kHeight, kWidth}, DataType::kFLOAT32,
      Device());
  auto batch_lbl = std::make_shared<Tensor>(std::vector<int64_t>{bs},
                                            DataType::kINT64, Device());

  float *dst_all = static_cast<float *>(batch_img->DataPtr());
  int64_t *lbl_all = static_cast<int64_t *>(batch_lbl->DataPtr());

  std::uniform_int_distribution<int> crop_dist(0, 2 * kCropPadding);
  std::uniform_real_distribution<float> flip_dist(0.0f, 1.0f);

  for (int64_t b = 0; b < bs; ++b) {
    const size_t idx = indices[static_cast<size_t>(b)];
    CHECK_LT(idx, labels_.size());
    lbl_all[b] = static_cast<int64_t>(labels_[idx]);

    const uint8_t *src =
        images_.data() + idx * static_cast<size_t>(kImageBytes);
    float *dst = dst_all + b * kImageBytes;

    int crop_y = kCropPadding;
    int crop_x = kCropPadding;
    bool do_flip = false;
    if (augment_ && rng != nullptr) {
      crop_y = crop_dist(*rng);
      crop_x = crop_dist(*rng);
      do_flip = flip_dist(*rng) < 0.5f;
    }

    for (int c = 0; c < kChannels; ++c) {
      const float mean = kCifarMean[c];
      const float inv_std = 1.0f / kCifarStd[c];
      const uint8_t *src_c = src + c * kHeight * kWidth;
      float *dst_c = dst + c * kHeight * kWidth;
      for (int oh = 0; oh < kHeight; ++oh) {
        const int ih = oh + crop_y - kCropPadding;
        for (int ow = 0; ow < kWidth; ++ow) {
          const int src_ow = do_flip ? (static_cast<int>(kWidth) - 1 - ow) : ow;
          const int iw = src_ow + crop_x - kCropPadding;
          float pixel = 0.0f;
          if (ih >= 0 && ih < kHeight && iw >= 0 && iw < kWidth) {
            pixel = static_cast<float>(src_c[ih * kWidth + iw]) / 255.0f;
          }
          dst_c[oh * kWidth + ow] = (pixel - mean) * inv_std;
        }
      }
    }
  }

  return {batch_img, batch_lbl};
}

std::vector<size_t> BuildEpochShardIndices(size_t total_samples, bool shuffle,
                                           int ddp_rank, int ddp_world_size,
                                           std::mt19937 *rng) {
  CHECK_GT(total_samples, 0U);
  CHECK_GT(ddp_world_size, 0);
  CHECK_GE(ddp_rank, 0);
  CHECK_LT(ddp_rank, ddp_world_size);

  const size_t world = static_cast<size_t>(ddp_world_size);
  const size_t per_rank_samples = (total_samples + world - 1U) / world;
  const size_t padded_total = per_rank_samples * world;

  std::vector<size_t> all_indices(total_samples);
  std::iota(all_indices.begin(), all_indices.end(), 0U);
  if (shuffle && rng != nullptr) {
    std::shuffle(all_indices.begin(), all_indices.end(), *rng);
  }

  // Pad to an exact multiple of ddp_world_size (PyTorch DistributedSampler
  // semantics with drop_last=false) so every rank executes the exact same
  // number of training steps and collective operations.
  all_indices.reserve(padded_total);
  for (size_t i = total_samples; i < padded_total; ++i) {
    all_indices.push_back(all_indices[i % total_samples]);
  }

  std::vector<size_t> shard;
  shard.reserve(per_rank_samples);
  for (size_t i = static_cast<size_t>(ddp_rank); i < padded_total; i += world) {
    shard.push_back(all_indices[i]);
  }
  CHECK_EQ(shard.size(), per_rank_samples);
  return shard;
}

std::string SerializeRngState(const std::mt19937 &rng) {
  std::ostringstream oss;
  oss << rng;
  return oss.str();
}

void DeserializeRngState(const std::string &state, std::mt19937 *rng) {
  CHECK(rng != nullptr);
  if (state.empty()) {
    return;
  }
  std::istringstream iss(state);
  iss >> *rng;
  CHECK(!iss.fail()) << "Failed to deserialize std::mt19937 RNG state";
}

std::filesystem::path RankAugRngStatePath(
    const std::filesystem::path &checkpoint_dir, int ddp_rank) {
  return checkpoint_dir / std::format("aug_rng_rank_{:06d}.txt", ddp_rank);
}

void SaveRankAugRngState(const std::filesystem::path &checkpoint_dir,
                         int ddp_rank, const std::mt19937 &aug_rng) {
  std::filesystem::create_directories(checkpoint_dir);
  const auto path = RankAugRngStatePath(checkpoint_dir, ddp_rank);
  std::ofstream ofs(path);
  CHECK(ofs.is_open()) << "Failed to open per-rank aug RNG file for writing: "
                       << path;
  ofs << SerializeRngState(aug_rng);
  CHECK(ofs.good()) << "Failed to write per-rank aug RNG state to " << path;
}

bool LoadRankAugRngState(const std::filesystem::path &checkpoint_dir,
                         int ddp_rank, std::mt19937 *aug_rng) {
  CHECK(aug_rng != nullptr);
  const auto path = RankAugRngStatePath(checkpoint_dir, ddp_rank);
  if (!std::filesystem::exists(path)) {
    return false;
  }
  std::ifstream ifs(path);
  CHECK(ifs.is_open()) << "Failed to open per-rank aug RNG file for reading: "
                       << path;
  const std::string state((std::istreambuf_iterator<char>(ifs)),
                          std::istreambuf_iterator<char>());
  DeserializeRngState(state, aug_rng);
  return true;
}

}  // namespace infini_train::vision
