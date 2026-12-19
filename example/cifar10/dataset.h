#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"
#include "infini_train/include/tensor.h"

// CIFAR-10 dataset in a simple binary format produced by prepare_cifar10.py:
//   int64 N, N*3072 uint8 pixels (CHW, as stored by CIFAR), N uint8 labels.
// Augmentation mirrors the competition baseline: pad 4, random 32x32 crop,
// random horizontal flip, and channel-wise Normalize.
// Deterministic synthetic images for a hardware/model smoke test when a real
// CIFAR-10 binary is not available.
class SyntheticCifarDataset : public infini_train::Dataset {
 public:
  explicit SyntheticCifarDataset(size_t size);

  std::pair<std::shared_ptr<infini_train::Tensor>,
            std::shared_ptr<infini_train::Tensor>>
  operator[](size_t idx) const override;

  size_t Size() const override;

  // Fully deterministic, no mutable state.
  bool ThreadSafeRead() const override;

 private:
  size_t size_ = 0;
};

class Cifar10Dataset : public infini_train::Dataset {
 public:
  Cifar10Dataset(const std::string &path, bool train, uint64_t seed = 42);

  std::pair<std::shared_ptr<infini_train::Tensor>,
            std::shared_ptr<infini_train::Tensor>>
  operator[](size_t idx) const override;

  size_t Size() const override;

  // Augmentation depends on the sample index and epoch, so reads can run
  // concurrently without changing the generated samples.
  bool ThreadSafeRead() const override;

  // RNG state is persisted in checkpoints via TrainerState::rng_state.
  uint64_t rng_state() const;
  void set_rng_state(uint64_t state);
  void SetEpoch(uint64_t epoch);

 private:
  static constexpr int kImageSize = 32;
  static constexpr int kPad = 4;
  static constexpr int kPixels = kImageSize * kImageSize * 3;

  uint64_t RandomForSample(size_t idx, uint64_t draw) const;

  std::vector<uint8_t> images_;
  std::vector<uint8_t> labels_;
  size_t size_ = 0;
  bool train_ = true;
  uint64_t seed_ = 42;
  uint64_t epoch_ = 0;
};
