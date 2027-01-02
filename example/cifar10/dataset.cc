#include "example/cifar10/dataset.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"

namespace {
constexpr std::array<float, 3> kMean = {0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, 3> kStd = {0.2470f, 0.2435f, 0.2616f};

// (value / 255 - mean) / std for every uint8 pixel value and channel. The
// per-sample loop touches 3072 pixels, so replacing the float divide and two
// multiplies with a table lookup is a measurable win for the data pipeline.
const std::array<float, 3 * 256> &NormLut() {
  static const auto lut = [] {
    std::array<float, 3 * 256> table{};
    for (int c = 0; c < 3; ++c) {
      for (int v = 0; v < 256; ++v) {
        table[c * 256 + v] =
            (static_cast<float>(v) / 255.0f - kMean[c]) / kStd[c];
      }
    }
    return table;
  }();
  return lut;
}
}  // namespace

SyntheticCifarDataset::SyntheticCifarDataset(size_t size) : size_(size) {}

bool SyntheticCifarDataset::ThreadSafeRead() const { return true; }

size_t SyntheticCifarDataset::Size() const { return size_; }

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
SyntheticCifarDataset::operator[](size_t idx) const {
  constexpr int kSize = 32;
  std::vector<float> data(3 * kSize * kSize);
  for (size_t i = 0; i < data.size(); ++i) {
    const uint64_t hash = (idx * 2654435761ULL + i * 40503ULL) & 0xFFFFFF;
    data[i] = (static_cast<float>(hash) / 16777215.0f - 0.5f) * 0.2f;
  }
  auto image = std::make_shared<infini_train::Tensor>(
      data.data(), std::vector<int64_t>{3, kSize, kSize},
      infini_train::DataType::kFLOAT32);
  auto label = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{1}, infini_train::DataType::kINT64);
  *static_cast<int64_t *>(label->DataPtr()) = static_cast<int64_t>(idx % 10);
  return {image, label};
}

Cifar10Dataset::Cifar10Dataset(const std::string &path, bool train,
                               uint64_t seed)
    : train_(train), seed_(seed) {
  std::ifstream ifs(path, std::ios::binary);
  CHECK(ifs.is_open()) << "Failed to open CIFAR-10 binary file: " << path;
  int64_t count = 0;
  ifs.read(reinterpret_cast<char *>(&count), sizeof(count));
  CHECK_GT(count, 0);
  size_ = static_cast<size_t>(count);
  images_.resize(size_ * kPixels);
  labels_.resize(size_);
  ifs.read(reinterpret_cast<char *>(images_.data()),
           static_cast<std::streamsize>(images_.size()));
  ifs.read(reinterpret_cast<char *>(labels_.data()),
           static_cast<std::streamsize>(labels_.size()));
  CHECK(ifs.good()) << "Truncated CIFAR-10 binary file: " << path;
}

size_t Cifar10Dataset::Size() const { return size_; }

bool Cifar10Dataset::ThreadSafeRead() const { return true; }

uint64_t Cifar10Dataset::rng_state() const { return seed_; }

void Cifar10Dataset::set_rng_state(uint64_t state) { seed_ = state; }

void Cifar10Dataset::SetEpoch(uint64_t epoch) { epoch_ = epoch; }

uint64_t Cifar10Dataset::RandomForSample(size_t idx, uint64_t draw) const {
  // Each sample has an independent reproducible stream for each epoch.
  uint64_t z = seed_ + (epoch_ * size_ + idx) * 3 + draw + 1;
  z *= 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
Cifar10Dataset::operator[](size_t idx) const {
  CHECK_LT(idx, size_);
  int top = 0;
  int left = 0;
  bool flip = false;
  if (train_) {
    top = static_cast<int>(RandomForSample(idx, 0) % (2 * kPad + 1));
    left = static_cast<int>(RandomForSample(idx, 1) % (2 * kPad + 1));
    flip = (RandomForSample(idx, 2) & 1) != 0;
  }

  auto image = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{3, kImageSize, kImageSize},
      infini_train::DataType::kFLOAT32);
  auto *output = static_cast<float *>(image->DataPtr());
  const auto &lut = NormLut();
  const uint8_t *sample = images_.data() + idx * kPixels;
  for (int c = 0; c < 3; ++c) {
    const float *lut_c = lut.data() + c * 256;
    for (int h = 0; h < kImageSize; ++h) {
      const int src_h = h + top - kPad;
      float *dst_row = output + (c * kImageSize + h) * kImageSize;
      if (src_h < 0 || src_h >= kImageSize) {
        for (int w = 0; w < kImageSize; ++w) {
          dst_row[w] = lut_c[0];
        }
        continue;
      }
      // CIFAR stores each image as three 32x32 channel planes (CHW).
      const uint8_t *src_row =
          sample + c * kImageSize * kImageSize + src_h * kImageSize;
      for (int w = 0; w < kImageSize; ++w) {
        const int src_w =
            flip ? (kImageSize - 1 - (w + left - kPad)) : (w + left - kPad);
        dst_row[w] = (src_w >= 0 && src_w < kImageSize) ? lut_c[src_row[src_w]]
                                                        : lut_c[0];
      }
    }
  }
  auto label = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{1}, infini_train::DataType::kINT64);
  auto raw = static_cast<int64_t *>(label->DataPtr());
  raw[0] = static_cast<int64_t>(labels_[idx]);
  return {image, label};
}
