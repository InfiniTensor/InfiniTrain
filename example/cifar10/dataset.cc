#include "example/cifar10/dataset.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <numeric>
#include <random>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example {
namespace {
constexpr size_t kPixels =
    CIFAR10Dataset::kChannels * CIFAR10Dataset::kSide * CIFAR10Dataset::kSide;
constexpr size_t kRecordSize = 1 + kPixels;
}  // namespace

CIFAR10Dataset::CIFAR10Dataset(const std::filesystem::path &directory,
                               bool train) {
  if (train) {
    for (int batch = 1; batch <= 5; ++batch) {
      ReadBatch(directory / std::format("data_batch_{}.bin", batch));
    }
  } else {
    ReadBatch(directory / "test_batch.bin");
  }
  order_.resize(records_.size() / kRecordSize);
  std::iota(order_.begin(), order_.end(), size_t{0});
}

void CIFAR10Dataset::ReadBatch(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  CHECK(file) << "Cannot open CIFAR-10 batch " << path.string();
  const std::streamoff length = file.tellg();
  CHECK_GT(length, 0);
  CHECK_EQ(length % kRecordSize, 0)
      << "Truncated CIFAR-10 batch " << path.string();
  const auto offset = records_.size();
  CHECK_LE(static_cast<size_t>(length), records_.max_size() - offset);
  records_.resize(offset + static_cast<size_t>(length));
  file.seekg(0);
  CHECK(file.read(reinterpret_cast<char *>(records_.data() + offset), length))
      << "Cannot read CIFAR-10 batch " << path.string();
  for (size_t index = offset; index < records_.size(); index += kRecordSize) {
    CHECK_LT(records_[index], kClasses) << "Invalid CIFAR-10 class";
  }
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CIFAR10Dataset::operator[](size_t index) const {
  const auto *record = records_.data() + order_.at(index) * kRecordSize;
  auto image = std::make_shared<Tensor>(
      std::vector<int64_t>{kChannels, kSide, kSide}, DataType::kFLOAT32);
  auto label =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kUINT8);
  *static_cast<uint8_t *>(label->DataPtr()) = record[0];
  auto *pixels = static_cast<float *>(image->DataPtr());
  for (size_t pixel = 0; pixel < kPixels; ++pixel) {
    pixels[pixel] = record[pixel + 1] / 255.0f;
  }
  return {image, label};
}

size_t CIFAR10Dataset::Size() const { return order_.size(); }

void CIFAR10Dataset::Shuffle(uint32_t seed) {
  std::iota(order_.begin(), order_.end(), size_t{0});
  std::mt19937 generator(seed);
  std::shuffle(order_.begin(), order_.end(), generator);
}
}  // namespace infini_train::example
