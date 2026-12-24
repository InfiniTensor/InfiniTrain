#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"
#include "infini_train/include/tensor.h"

namespace infini_train::example::cifar10 {

class Cifar10Dataset : public Dataset {
 public:
  Cifar10Dataset(const std::filesystem::path &root, bool train,
                 uint64_t seed = 0, bool augment = true);

  std::size_t Size() const override;
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      std::size_t index) const override;

  // Call before constructing iterators for a new epoch. All ranks should use
  // the same epoch and seed before selecting their shards.
  void SetEpoch(uint64_t epoch);
  std::size_t SampleIndex(std::size_t index) const;

 private:
  void ReadBatch(const std::filesystem::path &path);

  bool train_;
  bool augment_;
  uint64_t seed_;
  uint64_t epoch_ = 0;
  std::vector<uint8_t> records_;
  std::vector<std::size_t> order_;
};

// Each local index takes one position from the shared epoch permutation.
// Equal shard sizes keep the final DataLoader step synchronized across ranks.
class Cifar10Shard : public Dataset {
 public:
  Cifar10Shard(std::shared_ptr<const Cifar10Dataset> dataset, std::size_t rank,
               std::size_t world_size);

  std::size_t Size() const override;
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      std::size_t index) const override;
  std::size_t SampleIndex(std::size_t index) const;

 private:
  std::size_t EpochPosition(std::size_t index) const;

  std::shared_ptr<const Cifar10Dataset> dataset_;
  std::size_t rank_;
  std::size_t world_size_;
};

}  // namespace infini_train::example::cifar10
