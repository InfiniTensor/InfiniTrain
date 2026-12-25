#include "example/cifar10/dataset.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {

namespace {

std::filesystem::path ResolveCifar10Dir(const std::filesystem::path &root_dir) {
  const auto nested = root_dir / "cifar-10-batches-bin";
  if (std::filesystem::exists(nested / "data_batch_1.bin") ||
      std::filesystem::exists(nested / "test_batch.bin")) {
    return nested;
  }
  return root_dir;
}

}  // namespace

Cifar10Dataset::Cifar10Dataset(const std::filesystem::path &root_dir,
                               bool train, bool augment,
                               int random_crop_padding,
                               float horizontal_flip_prob)
    : train_(train),
      augment_(train && augment),
      random_crop_padding_(random_crop_padding),
      horizontal_flip_prob_(horizontal_flip_prob) {
  CHECK_GE(random_crop_padding_, 0)
      << "Cifar10Dataset: random_crop_padding must be >= 0";
  CHECK_GE(horizontal_flip_prob_, 0.0f);
  CHECK_LE(horizontal_flip_prob_, 1.0f);

  const auto bin_dir = ResolveCifar10Dir(root_dir);
  if (train_) {
    for (int shard = 1; shard <= 5; ++shard) {
      const auto shard_path =
          bin_dir / ("data_batch_" + std::to_string(shard) + ".bin");
      LoadBinaryFile(shard_path);
    }
  } else {
    LoadBinaryFile(bin_dir / "test_batch.bin");
  }
  CHECK(!labels_.empty()) << "Cifar10Dataset: loaded 0 samples from "
                          << bin_dir;
}

void Cifar10Dataset::LoadBinaryFile(const std::filesystem::path &path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  CHECK(ifs.is_open()) << "Cifar10Dataset: failed to open " << path;

  const auto file_size = static_cast<size_t>(ifs.tellg());
  CHECK_GT(file_size, 0U) << "Cifar10Dataset: empty file " << path;
  CHECK_EQ(file_size % kRecordBytes, 0U)
      << "Cifar10Dataset: file size (" << file_size
      << ") is not a multiple of record size (" << kRecordBytes
      << "): " << path;

  const size_t num_records = file_size / kRecordBytes;
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(file_size);
  ifs.read(reinterpret_cast<char *>(raw.data()),
           static_cast<std::streamsize>(file_size));
  CHECK(ifs.good()) << "Cifar10Dataset: failed reading " << path;

  const size_t old_count = labels_.size();
  labels_.resize(old_count + num_records);
  raw_images_.resize((old_count + num_records) * kImageBytes);

  for (size_t i = 0; i < num_records; ++i) {
    const uint8_t *record = raw.data() + i * kRecordBytes;
    const uint8_t label = record[0];
    CHECK_LT(static_cast<int64_t>(label), kNumClasses)
        << "Cifar10Dataset: invalid label " << static_cast<int>(label) << " in "
        << path;
    labels_[old_count + i] = label;
    uint8_t *dst = raw_images_.data() + (old_count + i) * kImageBytes;
    std::copy(record + 1, record + kRecordBytes, dst);
  }
}

size_t Cifar10Dataset::Size() const { return labels_.size(); }

bool Cifar10Dataset::is_train() const { return train_; }

bool Cifar10Dataset::augment() const { return augment_; }

void Cifar10Dataset::WriteSampleTo(size_t idx, float *out_chw,
                                   int64_t *out_label,
                                   std::mt19937 *rng) const {
  CHECK_LT(idx, labels_.size()) << "Cifar10Dataset: index out of range";
  const uint8_t *src = raw_images_.data() + idx * kImageBytes;
  *out_label = static_cast<int64_t>(labels_[idx]);

  int crop_y = 0;
  int crop_x = 0;
  bool do_flip = false;
  const bool apply_aug = augment_ && rng != nullptr;
  if (apply_aug) {
    if (random_crop_padding_ > 0) {
      std::uniform_int_distribution<int> crop_dist(0, 2 * random_crop_padding_);
      crop_y = crop_dist(*rng);
      crop_x = crop_dist(*rng);
    }
    if (horizontal_flip_prob_ > 0.0f) {
      std::bernoulli_distribution flip_dist(horizontal_flip_prob_);
      do_flip = flip_dist(*rng);
    }
  }

  constexpr float kInv255 = 1.0f / 255.0f;
  const int pad = apply_aug ? random_crop_padding_ : 0;

  for (int c = 0; c < kChannels; ++c) {
    const float mean = kNormalizeMean[static_cast<size_t>(c)];
    const float inv_std = 1.0f / kNormalizeStd[static_cast<size_t>(c)];
    const uint8_t *src_c = src + static_cast<size_t>(c * kHeight * kWidth);
    float *dst_c = out_chw + static_cast<size_t>(c * kHeight * kWidth);

    if (!apply_aug) {
      for (int i = 0; i < kHeight * kWidth; ++i) {
        dst_c[i] = (static_cast<float>(src_c[i]) * kInv255 - mean) * inv_std;
      }
      continue;
    }

    for (int y = 0; y < kHeight; ++y) {
      const int src_y = crop_y + y - pad;
      float *dst_row = dst_c + y * kWidth;
      if (src_y < 0 || src_y >= kHeight) {
        const float zero_norm = -mean * inv_std;
        std::fill(dst_row, dst_row + kWidth, zero_norm);
        continue;
      }
      const uint8_t *src_row = src_c + src_y * kWidth;
      for (int x = 0; x < kWidth; ++x) {
        const int target_x = do_flip ? (static_cast<int>(kWidth) - 1 - x) : x;
        const int src_x = crop_x + target_x - pad;
        const float pixel = (src_x >= 0 && src_x < kWidth)
                                ? static_cast<float>(src_row[src_x]) * kInv255
                                : 0.0f;
        dst_row[x] = (pixel - mean) * inv_std;
      }
    }
  }
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Cifar10Dataset::operator[](size_t idx) const {
  auto image =
      std::make_shared<Tensor>(std::vector<int64_t>{kChannels, kHeight, kWidth},
                               DataType::kFLOAT32, Device());
  auto label = std::make_shared<Tensor>(std::vector<int64_t>{},
                                        DataType::kINT64, Device());
  WriteSampleTo(idx, static_cast<float *>(image->DataPtr()),
                static_cast<int64_t *>(label->DataPtr()), nullptr);
  return {image, label};
}

}  // namespace infini_train::vision
