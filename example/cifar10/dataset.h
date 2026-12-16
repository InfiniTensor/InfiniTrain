#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::vision {

class Cifar10Dataset : public Dataset {
 public:
  static constexpr int64_t kNumClasses = 10;
  static constexpr int64_t kChannels = 3;
  static constexpr int64_t kHeight = 32;
  static constexpr int64_t kWidth = 32;
  static constexpr size_t kImageBytes =
      static_cast<size_t>(kChannels * kHeight * kWidth);
  static constexpr size_t kRecordBytes = 1U + kImageBytes;
  static constexpr std::array<float, 3> kNormalizeMean = {0.4914f, 0.4822f,
                                                          0.4465f};
  static constexpr std::array<float, 3> kNormalizeStd = {0.2023f, 0.1994f,
                                                         0.2010f};

  Cifar10Dataset(const std::filesystem::path &root_dir, bool train,
                 bool augment = false, int random_crop_padding = 4,
                 float horizontal_flip_prob = 0.5f);

  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t idx) const override;

  size_t Size() const override;

  // Materialize a single sample directly into pre-allocated batch buffers
  // (CHW FP32 normalized image + int64 class label). Pass rng != nullptr to
  // apply train-time random augmentation when augment_ is enabled.
  void WriteSampleTo(size_t idx, float *out_chw, int64_t *out_label,
                     std::mt19937 *rng) const;

  bool is_train() const;
  bool augment() const;

 private:
  void LoadBinaryFile(const std::filesystem::path &path);

  bool train_ = true;
  bool augment_ = false;
  int random_crop_padding_ = 4;
  float horizontal_flip_prob_ = 0.5f;
  std::vector<uint8_t> raw_images_;
  std::vector<uint8_t> labels_;
};

}  // namespace infini_train::vision
