#include "example/cifar10/dataset.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {
namespace {
constexpr int64_t kSide = 32;
constexpr int64_t kChannels = 3;
constexpr int64_t kPlane = kSide * kSide;
constexpr size_t kRecordBytes = 1 + kChannels * kPlane;
constexpr size_t kRecordsPerFile = 10000;
constexpr std::array<float, 3> kMean{0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, 3> kStd{0.2470f, 0.2435f, 0.2616f};

uint64_t SplitMix64(uint64_t &state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
}  // namespace

Cifar10Dataset::Cifar10Dataset(const std::filesystem::path &root, bool train,
                               uint32_t seed, bool augment)
    : train_(train), augment_(augment), seed_(seed) {
  if (train_) {
    records_.reserve(5 * kRecordsPerFile * kRecordBytes);
    for (int batch = 1; batch <= 5; ++batch) {
      ReadBatch(root / ("data_batch_" + std::to_string(batch) + ".bin"));
    }
  } else {
    ReadBatch(root / "test_batch.bin");
  }
  order_.resize(records_.size() / kRecordBytes);
  SetEpoch(0);
}

void Cifar10Dataset::ReadBatch(const std::filesystem::path &path) {
  constexpr size_t kBatchBytes = kRecordsPerFile * kRecordBytes;
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  CHECK(file.is_open()) << "Missing CIFAR-10 binary batch: " << path;
  CHECK_EQ(file.tellg(), static_cast<std::streamoff>(kBatchBytes))
      << "Unexpected file size: " << path;
  file.seekg(0);
  const auto offset = records_.size();
  records_.resize(offset + kBatchBytes);
  CHECK(file.read(reinterpret_cast<char *>(records_.data() + offset),
                  static_cast<std::streamsize>(kBatchBytes)))
      << "Could not read full CIFAR-10 batch: " << path;
  for (size_t i = offset; i < records_.size(); i += kRecordBytes) {
    CHECK_LT(records_[i], 10) << "Invalid CIFAR-10 label: " << path;
  }
}

void Cifar10Dataset::SetEpoch(uint32_t epoch) {
  epoch_ = epoch;
  std::iota(order_.begin(), order_.end(), 0);
  if (train_) {
    std::mt19937 engine(seed_ ^ (epoch_ * 0x9e3779b9u));
    std::shuffle(order_.begin(), order_.end(), engine);
  }
}

size_t Cifar10Dataset::Size() const { return order_.size(); }

size_t Cifar10Dataset::SampleIndex(size_t index) const {
  return order_.at(index);
}

int64_t Cifar10Dataset::Fingerprint() const {
  uint64_t result = 14695981039346656037ull;
  for (const uint8_t byte : records_) {
    result = (result ^ byte) * 1099511628211ull;
  }
  return std::bit_cast<int64_t>(result);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Cifar10Dataset::operator[](size_t index) const {
  const auto sample = SampleIndex(index);
  const auto *record = records_.data() + sample * kRecordBytes;
  int64_t top = 0;
  int64_t left = 0;
  bool flip = false;
  if (train_ && augment_) {
    uint64_t state = (static_cast<uint64_t>(seed_) * 0x9e3779b97f4a7c15ull) ^
                     (static_cast<uint64_t>(epoch_) * 0xbf58476d1ce4e5b9ull) ^
                     (static_cast<uint64_t>(sample) * 0x94d049bb133111ebull);
    top = static_cast<int64_t>(SplitMix64(state) % 9) - 4;
    left = static_cast<int64_t>(SplitMix64(state) % 9) - 4;
    flip = (SplitMix64(state) & 1ull) != 0;
  }
  auto image =
      std::make_shared<Tensor>(std::vector<int64_t>{kChannels, kSide, kSide},
                               DataType::kFLOAT32, Device());
  auto *pixels = static_cast<float *>(image->DataPtr());
  for (int64_t c = 0; c < kChannels; ++c) {
    for (int64_t h = 0; h < kSide; ++h) {
      for (int64_t w = 0; w < kSide; ++w) {
        const int64_t ih = top + h;
        const int64_t iw = left + (flip ? kSide - 1 - w : w);
        float value = 0.0f;
        if (ih >= 0 && ih < kSide && iw >= 0 && iw < kSide) {
          value = record[1 + c * kPlane + ih * kSide + iw] / 255.0f;
        }
        pixels[c * kPlane + h * kSide + w] = (value - kMean[c]) / kStd[c];
      }
    }
  }
  auto label = std::make_shared<Tensor>(std::vector<int64_t>{},
                                        DataType::kINT64, Device());
  *static_cast<int64_t *>(label->DataPtr()) = record[0];
  return {image, label};
}
}  // namespace infini_train::example::cifar10
