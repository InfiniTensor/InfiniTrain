#pragma once

#include <stdint.h>

#include <cstddef>
#include <filesystem>
#include <vector>

#include "infini_train/include/dataset.h"

namespace infini_train::example {
class CIFAR10Dataset : public Dataset {
 public:
  static constexpr int64_t kChannels = 3;
  static constexpr int64_t kSide = 32;
  static constexpr int64_t kClasses = 10;

  CIFAR10Dataset(const std::filesystem::path &directory, bool train);

  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t index) const override;
  size_t Size() const override;
  void Shuffle(uint32_t seed);

 private:
  void ReadBatch(const std::filesystem::path &path);
  std::vector<uint8_t> records_;
  std::vector<size_t> order_;
};
}  // namespace infini_train::example
