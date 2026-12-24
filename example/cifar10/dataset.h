#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"

namespace infini_train {
class Tensor;
}

class CIFAR10Dataset : public infini_train::Dataset {
 public:
  CIFAR10Dataset(const std::filesystem::path &root, bool train,
                 bool augmentation = true, uint64_t seed = 42);

  std::pair<std::shared_ptr<infini_train::Tensor>,
            std::shared_ptr<infini_train::Tensor>>
  operator[](size_t idx) const override;

  size_t Size() const override;
  void SetEpoch(int64_t epoch);

 private:
  void ReadBatch(const std::filesystem::path &path);

  bool train_ = false;
  bool augmentation_ = false;
  uint64_t seed_ = 0;
  int64_t epoch_ = 0;
  std::vector<uint8_t> images_;
  std::vector<uint8_t> labels_;
  std::vector<size_t> indices_;
};
