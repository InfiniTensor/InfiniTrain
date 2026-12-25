#include "example/cifar10/dataset.h"

#include <stddef.h>
#include <stdint.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {

namespace {
constexpr size_t kBytesPerSample = 3073;
constexpr size_t kImageBytes = 3072;
constexpr size_t kChannelBytes = 1024;
constexpr int kImageH = 32;
constexpr int kImageW = 32;
constexpr int kPadding = 4;

constexpr std::array<float, 3> kMean = {0.4914f, 0.4822f, 0.4465f};
constexpr std::array<float, 3> kStd = {0.2023f, 0.1994f, 0.2010f};

std::filesystem::path ResolveDataDir(const std::filesystem::path &root_dir) {
  if (std::filesystem::exists(root_dir / "data_batch_1.bin") ||
      std::filesystem::exists(root_dir / "test_batch.bin")) {
    return root_dir;
  }
  auto sub1 = root_dir / "cifar-10-batches-bin";
  if (std::filesystem::exists(sub1 / "data_batch_1.bin") ||
      std::filesystem::exists(sub1 / "test_batch.bin")) {
    return sub1;
  }
  auto sub2 = root_dir / "cifar-10-binary" / "cifar-10-batches-bin";
  if (std::filesystem::exists(sub2 / "data_batch_1.bin") ||
      std::filesystem::exists(sub2 / "test_batch.bin")) {
    return sub2;
  }
  return root_dir;
}
}  // namespace

CIFAR10Dataset::CIFAR10Dataset(const std::filesystem::path &root_dir,
                               bool train, bool augment, uint64_t seed)
    : train_(train), augment_(augment), rng_(seed) {
  auto dir = ResolveDataDir(root_dir);
  std::vector<std::filesystem::path> files;
  if (train_) {
    for (int i = 1; i <= 5; ++i) {
      files.push_back(dir / ("data_batch_" + std::to_string(i) + ".bin"));
    }
  } else {
    files.push_back(dir / "test_batch.bin");
  }
  LoadBinaryFiles(files);
}

void CIFAR10Dataset::LoadBinaryFiles(
    const std::vector<std::filesystem::path> &file_paths) {
  for (const auto &path : file_paths) {
    std::ifstream ifs(path, std::ios::binary);
    CHECK(ifs.is_open()) << "Failed to open CIFAR-10 batch file: " << path;

    const size_t before = num_samples_;
    std::vector<uint8_t> buffer(kBytesPerSample);
    while (ifs.read(reinterpret_cast<char *>(buffer.data()), kBytesPerSample)) {
      CHECK_LT(static_cast<int>(buffer[0]), 10)
          << "Invalid CIFAR-10 label in " << path << " at record "
          << num_samples_ - before;
      labels_.push_back(buffer[0]);
      raw_images_.insert(raw_images_.end(), buffer.begin() + 1, buffer.end());
      ++num_samples_;
    }
    CHECK(ifs.eof() && !ifs.bad() && ifs.gcount() == 0)
        << "Incomplete CIFAR-10 record or read error in " << path;
    CHECK_GT(num_samples_, before) << "Empty CIFAR-10 batch file: " << path;
  }
  CHECK_GT(num_samples_, 0) << "No CIFAR-10 samples loaded";
  CHECK_EQ(labels_.size(), num_samples_);
  CHECK_EQ(raw_images_.size(), num_samples_ * kImageBytes);
}

size_t CIFAR10Dataset::Size() const { return num_samples_; }

bool CIFAR10Dataset::is_train() const { return train_; }

bool CIFAR10Dataset::is_augment() const { return augment_; }

void CIFAR10Dataset::SetSeed(uint64_t seed) { rng_.seed(seed); }

std::string CIFAR10Dataset::GetRngState() const {
  std::ostringstream oss;
  oss << rng_;
  return oss.str();
}

void CIFAR10Dataset::SetRngState(const std::string &state) {
  std::istringstream iss(state);
  iss >> rng_;
  CHECK(!iss.fail()) << "Invalid CIFAR-10 augmentation RNG state";
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
CIFAR10Dataset::operator[](size_t idx) const {
  CHECK_LT(idx, num_samples_) << "Sample index out of bounds: " << idx;

  auto image_tensor = std::make_shared<Tensor>(
      std::vector<int64_t>{3, kImageH, kImageW}, DataType::kFLOAT32, Device());
  auto *out_ptr = static_cast<float *>(image_tensor->DataPtr());

  const uint8_t *sample_ptr = &raw_images_[idx * kImageBytes];

  if (train_ && augment_) {
    std::uniform_int_distribution<int> crop_dist(0, 2 * kPadding);
    int crop_y = crop_dist(rng_);
    int crop_x = crop_dist(rng_);
    std::bernoulli_distribution flip_dist(0.5);
    bool do_flip = flip_dist(rng_);

    for (int c = 0; c < 3; ++c) {
      const uint8_t *c_ptr = sample_ptr + c * kChannelBytes;
      float *c_out = out_ptr + c * kChannelBytes;
      float mean_c = kMean[c];
      float std_c = kStd[c];

      for (int y = 0; y < kImageH; ++y) {
        int py = crop_y + y;
        for (int x = 0; x < kImageW; ++x) {
          int px = crop_x + (do_flip ? (kImageW - 1 - x) : x);
          float pixel = 0.0f;
          if (py >= kPadding && py < kPadding + kImageH && px >= kPadding &&
              px < kPadding + kImageW) {
            int orig_y = py - kPadding;
            int orig_x = px - kPadding;
            pixel =
                static_cast<float>(c_ptr[orig_y * kImageW + orig_x]) / 255.0f;
          }
          c_out[y * kImageW + x] = (pixel - mean_c) / std_c;
        }
      }
    }
  } else {
    for (int c = 0; c < 3; ++c) {
      const uint8_t *c_ptr = sample_ptr + c * kChannelBytes;
      float *c_out = out_ptr + c * kChannelBytes;
      float mean_c = kMean[c];
      float std_c = kStd[c];

      for (size_t i = 0; i < kChannelBytes; ++i) {
        float pixel = static_cast<float>(c_ptr[i]) / 255.0f;
        c_out[i] = (pixel - mean_c) / std_c;
      }
    }
  }

  auto label_tensor = std::make_shared<Tensor>(std::vector<int64_t>{},
                                               DataType::kINT64, Device());
  *static_cast<int64_t *>(label_tensor->DataPtr()) =
      static_cast<int64_t>(labels_[idx]);

  return {image_tensor, label_tensor};
}

}  // namespace infini_train::cifar10
