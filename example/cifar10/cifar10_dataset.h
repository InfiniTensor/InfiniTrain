#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::vision {
class CIFAR10Dataset final : public Dataset {
 public:
  static constexpr int64_t kChannels = 3;
  static constexpr int64_t kHeight = 32;
  static constexpr int64_t kWidth = 32;
  static constexpr int64_t kNumClasses = 10;
  static constexpr size_t kImageBytes =
      static_cast<size_t>(kChannels * kHeight * kWidth);
  static constexpr size_t kRecordBytes = 1 + kImageBytes;

  explicit CIFAR10Dataset(const std::string &root_dir, bool train = true);

  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t idx) const override;

  size_t Size() const override;

  const uint8_t *RawImagePtr(size_t idx) const;
  uint8_t RawLabel(size_t idx) const;

 private:
  void LoadBinaryFile(const std::string &file_path, size_t expected_records);

  std::vector<uint8_t> images_;
  std::vector<uint8_t> labels_;
};

struct VisionLoaderConfig {
  size_t batch_size = 128;
  bool shuffle = true;
  bool random_crop = true;
  bool random_horizontal_flip = true;
  bool normalize = true;
  int64_t image_size = 32;
  bool drop_last = false;
  uint64_t seed = 42;
  int rank = 0;
  int world_size = 1;
};

struct VisionLoaderState {
  uint64_t epoch = 0;
  size_t cursor = 0;
  uint64_t seed = 42;
};

class VisionBatchLoader {
 public:
  VisionBatchLoader(std::shared_ptr<const CIFAR10Dataset> dataset,
                    const VisionLoaderConfig &config);

  void ResetEpoch(uint64_t epoch);
  void RestoreState(const VisionLoaderState &state);
  VisionLoaderState GetState() const;

  size_t NumBatches() const;
  size_t ShardSize() const;
  bool HasNext() const;
  const std::vector<size_t> &RankSampleIndices() const;
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> NextBatch();

 private:
  void BuildShardIndices(uint64_t epoch);

  std::shared_ptr<const CIFAR10Dataset> dataset_;
  VisionLoaderConfig config_;
  std::vector<size_t> indices_;
  size_t cursor_ = 0;
  size_t num_batches_ = 0;
  uint64_t current_epoch_ = 0;
  float lut_[3][256]{};
};
}  // namespace infini_train::vision
