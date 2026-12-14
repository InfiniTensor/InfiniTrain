#include "example/cifar10/dataset.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <memory>
#include <numeric>
#include <ostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {
namespace {

constexpr int kChannels = 3;
constexpr int kSide = 32;
constexpr int kPlaneSize = kSide * kSide;
constexpr int kRecordSize = 1 + kChannels * kPlaneSize;
constexpr int kPadding = 4;
constexpr std::array<float, kChannels> kMean{0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, kChannels> kStd{0.2470f, 0.2435f, 0.2616f};

std::mt19937 MakeGenerator(uint64_t seed, uint64_t epoch, uint64_t sample) {
  std::seed_seq key{
      static_cast<uint32_t>(seed),   static_cast<uint32_t>(seed >> 32),
      static_cast<uint32_t>(epoch),  static_cast<uint32_t>(epoch >> 32),
      static_cast<uint32_t>(sample), static_cast<uint32_t>(sample >> 32)};
  return std::mt19937(key);
}

}  // namespace

Cifar10Dataset::Cifar10Dataset(const std::filesystem::path &root, bool train,
                               uint64_t seed, bool augment)
    : train_(train), augment_(train && augment), seed_(seed) {
  if (train_) {
    for (int batch = 1; batch <= 5; ++batch) {
      ReadBatch(root / ("data_batch_" + std::to_string(batch) + ".bin"));
    }
  } else {
    ReadBatch(root / "test_batch.bin");
  }
  order_.resize(records_.size() / kRecordSize);
  SetEpoch(0);
}

void Cifar10Dataset::ReadBatch(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  CHECK(file.is_open()) << "Cannot open CIFAR-10 batch: " << path;
  const std::streamoff bytes = file.tellg();
  CHECK_GT(bytes, 0) << "Empty or unreadable CIFAR-10 batch: " << path;
  CHECK_EQ(bytes % kRecordSize, 0) << "Truncated CIFAR-10 batch: " << path;
  const auto start = records_.size();
  CHECK_LE(static_cast<std::size_t>(bytes), records_.max_size() - start);
  records_.resize(start + static_cast<std::size_t>(bytes));
  file.seekg(0);
  CHECK(file.read(reinterpret_cast<char *>(records_.data() + start), bytes))
      << "Cannot read CIFAR-10 batch: " << path;
  for (auto offset = start; offset < records_.size(); offset += kRecordSize) {
    CHECK_LT(records_[offset], 10) << "Invalid CIFAR-10 label in " << path;
  }
}

std::size_t Cifar10Dataset::Size() const { return order_.size(); }

std::size_t Cifar10Dataset::SampleIndex(std::size_t index) const {
  return order_.at(index);
}

void Cifar10Dataset::SetEpoch(uint64_t epoch) {
  epoch_ = epoch;
  std::iota(order_.begin(), order_.end(), std::size_t{0});
  if (train_) {
    auto rng = MakeGenerator(seed_, epoch_, UINT64_MAX);
    std::shuffle(order_.begin(), order_.end(), rng);
  }
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Cifar10Dataset::operator[](std::size_t index) const {
  const auto sample = SampleIndex(index);
  const auto *record = records_.data() + sample * kRecordSize;
  auto image = std::make_shared<Tensor>(
      std::vector<int64_t>{kChannels, kSide, kSide}, DataType::kFLOAT32);
  auto label =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kUINT8);
  *static_cast<uint8_t *>(label->DataPtr()) = record[0];

  int crop_y = 0;
  int crop_x = 0;
  bool flip = false;
  if (augment_) {
    auto rng = MakeGenerator(seed_, epoch_, sample);
    std::uniform_int_distribution<int> offset(-kPadding, kPadding);
    crop_y = offset(rng);
    crop_x = offset(rng);
    flip = std::bernoulli_distribution(0.5)(rng);
  }

  auto *data = static_cast<float *>(image->DataPtr());
  for (int c = 0; c < kChannels; ++c) {
    const auto *plane = record + 1 + c * kPlaneSize;
    for (int h = 0; h < kSide; ++h) {
      const int source_y = h + crop_y;
      for (int w = 0; w < kSide; ++w) {
        const int source_x = (flip ? kSide - 1 - w : w) + crop_x;
        const bool in_bounds = source_y >= 0 && source_y < kSide &&
                               source_x >= 0 && source_x < kSide;
        const float pixel =
            in_bounds ? plane[source_y * kSide + source_x] / 255.0f : 0.0f;
        data[c * kPlaneSize + h * kSide + w] = (pixel - kMean[c]) / kStd[c];
      }
    }
  }
  return {image, label};
}

Cifar10Shard::Cifar10Shard(std::shared_ptr<const Cifar10Dataset> dataset,
                           std::size_t rank, std::size_t world_size)
    : dataset_(std::move(dataset)), rank_(rank), world_size_(world_size) {
  CHECK(dataset_ != nullptr);
  CHECK_GT(world_size_, 0);
  CHECK_LT(rank_, world_size_);
  CHECK_EQ(dataset_->Size() % world_size_, 0)
      << "Equal-sized CIFAR-10 shards require the split size to divide evenly";
}

std::size_t Cifar10Shard::Size() const {
  return dataset_->Size() / world_size_;
}

std::size_t Cifar10Shard::EpochPosition(std::size_t index) const {
  CHECK_LT(index, Size());
  return index * world_size_ + rank_;
}

std::size_t Cifar10Shard::SampleIndex(std::size_t index) const {
  return dataset_->SampleIndex(EpochPosition(index));
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Cifar10Shard::operator[](std::size_t index) const {
  return (*dataset_)[EpochPosition(index)];
}

}  // namespace infini_train::example::cifar10
