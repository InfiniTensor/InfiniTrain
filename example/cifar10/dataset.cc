#include "example/cifar10/dataset.h"

#include <algorithm>
#include <array>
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

namespace infini_train::example::cifar10 {
namespace {
constexpr size_t kImageSize = 3 * 32 * 32;
constexpr size_t kRecordSize = kImageSize + 1;
constexpr std::array<float, 3> kMean{0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, 3> kStd{0.2023f, 0.1994f, 0.2010f};
}  // namespace

CIFAR10Dataset::CIFAR10Dataset(const std::string &directory, bool train,
                               bool augment, uint32_t seed, size_t limit,
                               size_t offset)
    : train_(train), augment_(train && augment), seed_(seed) {
  const int file_count = train ? 5 : 1;
  for (int file = 1; file <= file_count; ++file) {
    const auto name = train ? "data_batch_" + std::to_string(file) + ".bin"
                            : "test_batch.bin";
    const auto path = std::filesystem::path(directory) / name;
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    CHECK(input) << "Cannot open CIFAR-10 batch: " << path;
    const auto bytes = input.tellg();
    CHECK_EQ(bytes, 10000 * kRecordSize) << "Invalid CIFAR-10 batch: " << path;
    const size_t record_offset = records_.size();
    records_.resize(record_offset + static_cast<size_t>(bytes));
    input.seekg(0);
    input.read(reinterpret_cast<char *>(records_.data() + record_offset),
               bytes);
    CHECK(input) << "Truncated CIFAR-10 batch: " << path;
  }
  const size_t count = records_.size() / kRecordSize;
  for (size_t index = 0; index < count; ++index) {
    CHECK_LT(records_[index * kRecordSize], 10);
  }
  indices_.resize(count);
  std::iota(indices_.begin(), indices_.end(), 0);
  if (train_) {
    std::mt19937 generator(seed_);
    std::shuffle(indices_.begin(), indices_.end(), generator);
  }
  CHECK_LE(offset, count);
  const size_t selected_count = limit == 0 ? count - offset : limit;
  CHECK_LE(selected_count, count - offset);
  indices_ = std::vector<size_t>(
      indices_.begin() + static_cast<std::ptrdiff_t>(offset),
      indices_.begin() + static_cast<std::ptrdiff_t>(offset + selected_count));
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CIFAR10Dataset::operator[](size_t index) const {
  CHECK_LT(index, Size());
  const size_t sample = indices_[index];
  const auto *record = records_.data() + sample * kRecordSize;
  int top = 0;
  int left = 0;
  bool flip = false;
  if (augment_) {
    std::seed_seq seeds{seed_, epoch_, static_cast<uint32_t>(sample)};
    std::mt19937 generator(seeds);
    std::uniform_int_distribution<int> crop(0, 8);
    top = crop(generator) - 4;
    left = crop(generator) - 4;
    flip = std::bernoulli_distribution(0.5)(generator);
  }
  auto image = std::make_shared<Tensor>(std::vector<int64_t>{3, 32, 32},
                                        DataType::kFLOAT32);
  auto *pixels = static_cast<float *>(image->DataPtr());
  for (int channel = 0; channel < 3; ++channel) {
    for (int row = 0; row < 32; ++row) {
      for (int column = 0; column < 32; ++column) {
        const int source_row = row + top;
        const int source_column = (flip ? 31 - column : column) + left;
        float value = 0.0f;
        if (source_row >= 0 && source_row < 32 && source_column >= 0 &&
            source_column < 32) {
          value = record[1 + channel * 1024 + source_row * 32 + source_column] /
                  255.0f;
        }
        pixels[channel * 1024 + row * 32 + column] =
            (value - kMean[channel]) / kStd[channel];
      }
    }
  }
  auto label =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kINT64);
  *static_cast<int64_t *>(label->DataPtr()) = record[0];
  return {image, label};
}

size_t CIFAR10Dataset::Size() const { return indices_.size(); }

size_t CIFAR10Dataset::SampleIndex(size_t index) const {
  CHECK_LT(index, indices_.size());
  return indices_[index];
}

void CIFAR10Dataset::SetEpoch(uint32_t epoch) {
  epoch_ = epoch;
  if (train_) {
    std::sort(indices_.begin(), indices_.end());
    std::seed_seq seeds{seed_, epoch_};
    std::mt19937 generator(seeds);
    std::shuffle(indices_.begin(), indices_.end(), generator);
  }
}
}  // namespace infini_train::example::cifar10
