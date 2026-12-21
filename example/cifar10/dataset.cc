#include "example/cifar10/dataset.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace {
constexpr size_t kChannels = 3;
constexpr size_t kHeight = 32;
constexpr size_t kWidth = 32;
constexpr size_t kImageElements = kChannels * kHeight * kWidth;
constexpr size_t kRecordBytes = kImageElements + 1;
constexpr int kCropPadding = 4;
constexpr std::array<float, kChannels> kMean{0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, kChannels> kStd{0.2470f, 0.2435f, 0.2616f};

std::filesystem::path ResolveDataRoot(const std::filesystem::path &root) {
  if (std::filesystem::exists(root / "data_batch_1.bin")) {
    return root;
  }
  const auto nested = root / "cifar-10-batches-bin";
  if (std::filesystem::exists(nested / "data_batch_1.bin")) {
    return nested;
  }
  return root;
}
}  // namespace

CIFAR10Dataset::CIFAR10Dataset(const std::filesystem::path &root, bool train,
                               bool augmentation, uint64_t seed)
    : train_(train), augmentation_(train && augmentation), seed_(seed) {
  const auto data_root = ResolveDataRoot(root);
  if (train_) {
    for (int batch = 1; batch <= 5; ++batch) {
      ReadBatch(data_root / ("data_batch_" + std::to_string(batch) + ".bin"));
    }
  } else {
    ReadBatch(data_root / "test_batch.bin");
  }
  CHECK(!labels_.empty()) << "CIFAR-10 dataset is empty: " << data_root;
  CHECK_EQ(images_.size(), labels_.size() * kImageElements);
  indices_.resize(labels_.size());
  std::iota(indices_.begin(), indices_.end(), 0);
  SetEpoch(0);
}

void CIFAR10Dataset::ReadBatch(const std::filesystem::path &path) {
  CHECK(std::filesystem::exists(path)) << "CIFAR-10 file not found: " << path;
  const auto bytes = std::filesystem::file_size(path);
  CHECK_EQ(bytes % kRecordBytes, 0)
      << "Invalid CIFAR-10 binary file size: " << path;

  std::ifstream stream(path, std::ios::binary);
  CHECK(stream.good()) << "Failed to open CIFAR-10 file: " << path;
  std::array<uint8_t, kImageElements> image{};
  const size_t records = bytes / kRecordBytes;
  labels_.reserve(labels_.size() + records);
  images_.reserve(images_.size() + records * kImageElements);
  for (size_t record = 0; record < records; ++record) {
    uint8_t label = 0;
    stream.read(reinterpret_cast<char *>(&label), 1);
    stream.read(reinterpret_cast<char *>(image.data()), image.size());
    CHECK(stream.good()) << "Truncated CIFAR-10 record in " << path;
    labels_.push_back(label);
    images_.insert(images_.end(), image.begin(), image.end());
  }
}

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
CIFAR10Dataset::operator[](size_t idx) const {
  CHECK_LT(idx, indices_.size());
  const size_t sample = indices_[idx];
  const auto *source = images_.data() + sample * kImageElements;
  auto image = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{static_cast<int64_t>(kImageElements)},
      infini_train::DataType::kFLOAT32);
  auto *destination = static_cast<float *>(image->DataPtr());

  int crop_y = 0;
  int crop_x = 0;
  bool flip = false;
  if (augmentation_) {
    std::seed_seq sequence{
        static_cast<uint32_t>(seed_), static_cast<uint32_t>(seed_ >> 32),
        static_cast<uint32_t>(epoch_), static_cast<uint32_t>(epoch_ >> 32),
        static_cast<uint32_t>(sample)};
    std::mt19937 generator(sequence);
    std::uniform_int_distribution<int> crop_distribution(-kCropPadding,
                                                         kCropPadding);
    crop_y = crop_distribution(generator);
    crop_x = crop_distribution(generator);
    flip = std::bernoulli_distribution(0.5)(generator);
  }

  for (size_t channel = 0; channel < kChannels; ++channel) {
    for (size_t y = 0; y < kHeight; ++y) {
      for (size_t x = 0; x < kWidth; ++x) {
        const int source_y = static_cast<int>(y) + crop_y;
        int source_x = static_cast<int>(x) + crop_x;
        if (flip) {
          source_x = static_cast<int>(kWidth) - 1 - source_x;
        }
        float value = 0.0f;
        if (source_y >= 0 && source_y < static_cast<int>(kHeight) &&
            source_x >= 0 && source_x < static_cast<int>(kWidth)) {
          const size_t source_offset =
              (channel * kHeight + static_cast<size_t>(source_y)) * kWidth +
              static_cast<size_t>(source_x);
          value = static_cast<float>(source[source_offset]) / 255.0f;
        }
        const size_t destination_offset = (channel * kHeight + y) * kWidth + x;
        destination[destination_offset] =
            (value - kMean[channel]) / kStd[channel];
      }
    }
  }

  auto label = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{1}, infini_train::DataType::kUINT8);
  static_cast<uint8_t *>(label->DataPtr())[0] = labels_[sample];
  return {std::move(image), std::move(label)};
}

size_t CIFAR10Dataset::Size() const { return labels_.size(); }

void CIFAR10Dataset::SetEpoch(int64_t epoch) {
  epoch_ = epoch;
  std::iota(indices_.begin(), indices_.end(), 0);
  if (train_) {
    std::seed_seq sequence{
        static_cast<uint32_t>(seed_), static_cast<uint32_t>(seed_ >> 32),
        static_cast<uint32_t>(epoch_), static_cast<uint32_t>(epoch_ >> 32)};
    std::mt19937 generator(sequence);
    std::shuffle(indices_.begin(), indices_.end(), generator);
  }
}
