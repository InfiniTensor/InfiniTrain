#include "example/cifar10/dataset.h"

#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"

namespace {

constexpr int64_t kImageSide = 32;
constexpr int64_t kChannels = 3;
constexpr int64_t kImageBytes = kChannels * kImageSide * kImageSide;
constexpr int64_t kRecordBytes = 1 + kImageBytes;
constexpr int64_t kCropPadding = 4;

// Standard CIFAR-10 normalisation; mirrored by example/cifar10/alignment.py.
constexpr float kMean[kChannels] = {0.4914f, 0.4822f, 0.4465f};
constexpr float kStd[kChannels] = {0.2470f, 0.2435f, 0.2616f};

std::string ResolveDirectory(const std::string &root, bool train) {
  const std::string probe =
      root + (train ? "/data_batch_1.bin" : "/test_batch.bin");
  std::ifstream probe_stream(probe, std::ios::binary);
  if (probe_stream.is_open()) {
    return root;
  }
  const std::string nested = root + "/cifar-10-batches-bin";
  std::ifstream nested_stream(
      nested + (train ? "/data_batch_1.bin" : "/test_batch.bin"),
      std::ios::binary);
  CHECK(nested_stream.is_open())
      << "Cannot find the CIFAR-10 binary files under '" << root
      << "'. Expected data_batch_1..5.bin / test_batch.bin either directly in "
         "that directory or in its cifar-10-batches-bin subdirectory.";
  return nested;
}

}  // namespace

CIFAR10Dataset::CIFAR10Dataset(const std::string &root, Options options)
    : augment_(options.augment && options.train), rng_(options.seed) {
  const std::string dir = ResolveDirectory(root, options.train);

  std::vector<std::string> files;
  if (options.train) {
    for (int i = 1; i <= 5; ++i) {
      files.push_back(dir + "/data_batch_" + std::to_string(i) + ".bin");
    }
  } else {
    files.push_back(dir + "/test_batch.bin");
  }

  // Size the backing tensors from the file sizes so the whole split is loaded
  // once and samples are cheap contiguous copies afterwards.
  int64_t total_records = 0;
  std::vector<int64_t> file_records;
  for (const auto &file : files) {
    std::ifstream ifs(file, std::ios::binary | std::ios::ate);
    CHECK(ifs.is_open()) << "Cannot open " << file;
    const auto bytes = static_cast<int64_t>(ifs.tellg());
    CHECK_EQ(bytes % kRecordBytes, 0) << "Malformed CIFAR-10 file: " << file;
    file_records.push_back(bytes / kRecordBytes);
    total_records += file_records.back();
  }
  CHECK_EQ(total_records, options.train ? 50000 : 10000)
      << "Unexpected CIFAR-10 split size";

  images_ = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{total_records, kChannels, kImageSide, kImageSide},
      infini_train::DataType::kUINT8);
  labels_ = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{total_records}, infini_train::DataType::kUINT8);

  int64_t offset = 0;
  for (size_t i = 0; i < files.size(); ++i) {
    AppendFile(files[i], offset, file_records[i]);
    offset += file_records[i];
  }
  size_ = total_records;
}

void CIFAR10Dataset::AppendFile(const std::string &path, int64_t offset,
                                int64_t records) {
  std::ifstream ifs(path, std::ios::binary);
  CHECK(ifs.is_open()) << "Cannot open " << path;

  auto *labels = static_cast<uint8_t *>(labels_->DataPtr()) + offset;
  auto *images =
      static_cast<uint8_t *>(images_->DataPtr()) + offset * kImageBytes;
  // One record at a time keeps the reader streaming without holding a second
  // copy of the whole split in memory.
  std::vector<uint8_t> record(kRecordBytes);
  for (int64_t i = 0; i < records; ++i) {
    ifs.read(reinterpret_cast<char *>(record.data()), kRecordBytes);
    CHECK(ifs.good()) << "Truncated CIFAR-10 file: " << path;
    labels[i] = record[0];
    std::memcpy(images + i * kImageBytes, record.data() + 1, kImageBytes);
  }
}

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
CIFAR10Dataset::operator[](size_t idx) const {
  CHECK_LT(static_cast<int64_t>(idx), size_);

  const auto *source =
      static_cast<const uint8_t *>(images_->DataPtr()) + idx * kImageBytes;

  // RandomCrop(padding=4) on the raw uint8 image, then RandomHorizontalFlip.
  // Padding is black before normalisation, so crop first and normalise after.
  int64_t offset_y = 0;
  int64_t offset_x = 0;
  bool flip = false;
  if (augment_) {
    offset_y =
        static_cast<int64_t>(rng_() % (2 * kCropPadding + 1)) - kCropPadding;
    offset_x =
        static_cast<int64_t>(rng_() % (2 * kCropPadding + 1)) - kCropPadding;
    flip = (rng_() % 2) == 0;
  }

  auto image = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{kChannels, kImageSide, kImageSide},
      infini_train::DataType::kFLOAT32);
  auto *destination = static_cast<float *>(image->DataPtr());
  for (int64_t c = 0; c < kChannels; ++c) {
    const float inv_std = 1.0f / kStd[c];
    const float padded = -kMean[c] * inv_std;
    for (int64_t y = 0; y < kImageSide; ++y) {
      const int64_t source_y = y + offset_y;
      for (int64_t x = 0; x < kImageSide; ++x) {
        const int64_t target_x = flip ? (kImageSide - 1 - x) : x;
        const int64_t source_x = target_x + offset_x;
        float value = 0.0f;
        if (source_y >= 0 && source_y < kImageSide && source_x >= 0 &&
            source_x < kImageSide) {
          const uint8_t pixel =
              source[(c * kImageSide + source_y) * kImageSide + source_x];
          value = (static_cast<float>(pixel) / 255.0f - kMean[c]) * inv_std;
        } else {
          // Cropped padding: the padded pixel is 0, i.e. (0 - mean) / std.
          value = padded;
        }
        destination[(c * kImageSide + y) * kImageSide + x] = value;
      }
    }
  }

  auto label = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{1}, infini_train::DataType::kINT64);
  *static_cast<int64_t *>(label->DataPtr()) = static_cast<int64_t>(
      static_cast<const uint8_t *>(labels_->DataPtr())[idx]);
  return {image, label};
}

size_t CIFAR10Dataset::Size() const { return static_cast<size_t>(size_); }

std::string CIFAR10Dataset::RngState() const {
  std::ostringstream oss;
  oss << rng_;
  return oss.str();
}

void CIFAR10Dataset::SetRngState(const std::string &state) {
  std::istringstream iss(state);
  iss >> rng_;
  CHECK(!iss.fail()) << "Malformed augmentation RNG state";
}
