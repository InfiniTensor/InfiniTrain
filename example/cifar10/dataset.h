#pragma once

#include <stddef.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <span>
#include <vector>

namespace infini_train {
class Device;
class Tensor;

namespace cifar10 {

struct Batch {
  std::shared_ptr<Tensor> inputs;
  std::shared_ptr<Tensor> targets;
};

// Reads the extracted official cifar-10-batches-bin directory. Each file must
// contain exactly 10,000 records with labels in [0, 9].
class Cifar10 {
 public:
  Cifar10(const std::filesystem::path &directory, bool training);

  size_t size() const;

  // Samples are contiguous NCHW FP32. Labels are UINT8 for CrossEntropyLoss.
  // Normalization uses RGB mean (0.4914, 0.4822, 0.4465) and standard
  // deviation (0.2023, 0.1994, 0.2010). Training augmentation is zero pad(4),
  // random 32x32 crop, horizontal flip (p=0.5), then normalization. Evaluation
  // rejects augmentation. With no augmentation the caller's RNG is not
  // advanced. The caller owns RNG state.
  Batch MakeBatch(std::span<const size_t> indices, bool augment,
                  std::mt19937 &rng, Device device) const;

 private:
  bool training_;
  std::vector<uint8_t> records_;
};

// Shuffle once per epoch with the caller's RNG, or use sequential order.
std::vector<size_t> MakeIndices(size_t count,
                                std::mt19937 *shuffle_rng = nullptr);

// Select positions rank, rank + world_size, ... without padding or dropping.
// Equal-length batches across ranks are the trainer's responsibility.
std::vector<size_t> ShardIndices(std::span<const size_t> indices, size_t rank,
                                 size_t world_size);

}  // namespace cifar10
}  // namespace infini_train
