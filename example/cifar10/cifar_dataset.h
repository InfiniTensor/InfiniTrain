#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"
#include "infini_train/include/tensor.h"

namespace infini_train::cifar10 {
struct Crop {
  int top = 4, left = 4;
  bool flip = false;
};

inline Crop TrainingCrop(uint32_t seed, uint32_t epoch, size_t index) {
  std::seed_seq seeds{seed, epoch, static_cast<uint32_t>(index)};
  std::mt19937 rng(seeds);
  std::uniform_int_distribution<int> offset(0, 8);
  return {offset(rng), offset(rng), std::bernoulli_distribution(0.5)(rng)};
}

class CifarDataset : public Dataset {
 public:
  CifarDataset(const std::filesystem::path& root, bool training,
               uint32_t seed = 5090);
  size_t Size() const override;
  void SetEpoch(uint32_t epoch);
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t index) const override;
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> Sample(
      size_t index, Crop crop) const;

 private:
  static constexpr size_t kRecord = 3073;
  bool training_;
  uint32_t seed_, epoch_ = 0;
  std::vector<uint8_t> records_;
};
}  // namespace infini_train::cifar10
