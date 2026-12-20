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

namespace infini_train::example::cifar10 {
class Cifar10Dataset : public Dataset {
 public:
  Cifar10Dataset(const std::filesystem::path &root, bool train, uint32_t seed,
                 bool augment = true);

  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t index) const override;
  // Directly materialize a contiguous [N, 3, 32, 32] image batch and [N] label
  // batch without per-sample Tensor allocations or intermediate Stack copies.
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> LoadBatch(
      size_t range_begin, size_t range_end) const;
  size_t Size() const override;
  size_t SampleIndex(size_t index) const;
  int64_t Fingerprint() const;

  // Shuffle training indices and set the deterministic augmentation seed.
  void SetEpoch(uint32_t epoch);

 private:
  void ReadBatch(const std::filesystem::path &path);

  bool train_;
  bool augment_;
  uint32_t seed_;
  uint32_t epoch_ = 0;
  std::vector<uint8_t> records_;
  std::vector<size_t> order_;
};
}  // namespace infini_train::example::cifar10
