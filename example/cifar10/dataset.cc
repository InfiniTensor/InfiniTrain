#include "example/cifar10/dataset.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
namespace {
constexpr size_t kSide = 32;
constexpr size_t kChannels = 3;
constexpr size_t kImageSize = kChannels * kSide * kSide;
constexpr size_t kRecordSize = 1 + kImageSize;
constexpr size_t kRecordsPerFile = 10000;
constexpr size_t kFileSize = kRecordSize * kRecordsPerFile;
constexpr int kPadding = 4;
constexpr std::array<float, kChannels> kMean{0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, kChannels> kStd{0.2023f, 0.1994f, 0.2010f};

std::string PathForError(const std::filesystem::path &path) {
  const auto utf8 = path.u8string();
  return std::string(utf8.begin(), utf8.end());
}

void ReadFile(const std::filesystem::path &path,
              std::vector<uint8_t> &records) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("Cannot open CIFAR-10 file: " +
                             PathForError(path));
  }
  const auto length = file.tellg();
  if (length != static_cast<std::streamoff>(kFileSize)) {
    throw std::runtime_error(
        "Incorrect CIFAR-10 file length: " + PathForError(path) +
        "; expected " + std::to_string(kFileSize) + " bytes");
  }
  const size_t offset = records.size();
  records.resize(offset + kFileSize);
  file.seekg(0);
  file.read(reinterpret_cast<char *>(records.data() + offset),
            static_cast<std::streamsize>(kFileSize));
  if (!file) {
    throw std::runtime_error("Cannot read CIFAR-10 file: " +
                             PathForError(path));
  }
  for (size_t index = 0; index < kRecordsPerFile; ++index) {
    if (records[offset + index * kRecordSize] >= 10) {
      throw std::runtime_error("Invalid CIFAR-10 label at record " +
                               std::to_string(index) + " in " +
                               PathForError(path));
    }
  }
}
}  // namespace

Cifar10::Cifar10(const std::filesystem::path &directory, bool training)
    : training_(training) {
  records_.reserve(kFileSize * (training ? 5 : 1));
  if (training) {
    for (int batch = 1; batch <= 5; ++batch) {
      ReadFile(directory / ("data_batch_" + std::to_string(batch) + ".bin"),
               records_);
    }
  } else {
    ReadFile(directory / "test_batch.bin", records_);
  }
}

size_t Cifar10::size() const { return records_.size() / kRecordSize; }

Batch Cifar10::MakeBatch(std::span<const size_t> indices, bool augment,
                         std::mt19937 &rng, Device device) const {
  if (indices.empty()) {
    throw std::invalid_argument("CIFAR-10 batch must not be empty");
  }
  if (augment && !training_) {
    throw std::invalid_argument("CIFAR-10 evaluation cannot use augmentation");
  }
  if (indices.size() >
          static_cast<size_t>(std::numeric_limits<int64_t>::max()) /
              kImageSize ||
      indices.size() >
          std::numeric_limits<size_t>::max() / (kImageSize * sizeof(float))) {
    throw std::length_error("CIFAR-10 batch is too large");
  }
  for (size_t index : indices) {
    if (index >= size()) {
      throw std::out_of_range("CIFAR-10 sample index out of range: " +
                              std::to_string(index));
    }
  }

  const auto batch_size = static_cast<int64_t>(indices.size());
  auto inputs = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, 3, 32, 32}, DataType::kFLOAT32);
  auto targets = std::make_shared<Tensor>(std::vector<int64_t>{batch_size},
                                          DataType::kUINT8);
  auto *input_values = static_cast<float *>(inputs->DataPtr());
  auto *target_values = static_cast<uint8_t *>(targets->DataPtr());
  std::uniform_int_distribution<int> crop_offset(0, 2 * kPadding);
  std::bernoulli_distribution horizontal_flip(0.5);

  for (size_t sample = 0; sample < indices.size(); ++sample) {
    const auto *record = records_.data() + indices[sample] * kRecordSize;
    target_values[sample] = record[0];
    int top = 0;
    int left = 0;
    bool flip = false;
    if (augment) {
      top = crop_offset(rng) - kPadding;
      left = crop_offset(rng) - kPadding;
      flip = horizontal_flip(rng);
    }
    for (size_t channel = 0; channel < kChannels; ++channel) {
      for (size_t y = 0; y < kSide; ++y) {
        const int source_y = top + static_cast<int>(y);
        for (size_t x = 0; x < kSide; ++x) {
          const int source_x =
              left + static_cast<int>(flip ? kSide - 1 - x : x);
          uint8_t pixel = 0;
          if (source_y >= 0 && source_y < static_cast<int>(kSide) &&
              source_x >= 0 && source_x < static_cast<int>(kSide)) {
            pixel = record[1 + channel * kSide * kSide +
                           static_cast<size_t>(source_y) * kSide +
                           static_cast<size_t>(source_x)];
          }
          input_values[sample * kImageSize + channel * kSide * kSide +
                       y * kSide + x] =
              (static_cast<float>(pixel) / 255.0f - kMean[channel]) /
              kStd[channel];
        }
      }
    }
  }
  if (device.IsCPU()) {
    return {inputs, targets};
  }
  auto device_inputs = std::make_shared<Tensor>(inputs->To(device));
  auto device_targets = std::make_shared<Tensor>(targets->To(device));
  // Tensor::To enqueues H2D copies. Keep the host buffers alive until the
  // current stream finishes, even when the caller uses a non-default stream.
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->SynchronizeStream(impl->GetStream(device));
  return {device_inputs, device_targets};
}

std::vector<size_t> MakeIndices(size_t count, std::mt19937 *shuffle_rng) {
  std::vector<size_t> indices(count);
  std::iota(indices.begin(), indices.end(), size_t{0});
  if (shuffle_rng != nullptr) {
    std::shuffle(indices.begin(), indices.end(), *shuffle_rng);
  }
  return indices;
}

std::vector<size_t> ShardIndices(std::span<const size_t> indices, size_t rank,
                                 size_t world_size) {
  if (world_size == 0 || rank >= world_size) {
    throw std::invalid_argument("CIFAR-10 rank must be less than world size");
  }
  std::vector<size_t> shard;
  if (rank >= indices.size()) {
    return shard;
  }
  shard.reserve(1 + (indices.size() - 1 - rank) / world_size);
  for (size_t position = rank; position < indices.size();) {
    shard.push_back(indices[position]);
    if (world_size >= indices.size() - position) {
      break;
    }
    position += world_size;
  }
  return shard;
}

}  // namespace infini_train::cifar10
