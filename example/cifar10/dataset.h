#pragma once

#include <stdint.h>

#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <utility>

#include "infini_train/include/dataset.h"
#include "infini_train/include/tensor.h"

// CIFAR-10 in the binary distribution format: every file is a flat sequence of
// 10000 records, each `[1-byte label][3072 bytes of pixels]`, where the pixels
// are three 32x32 planes in R, G, B order.
//
// Samples are normalised with the standard CIFAR-10 channel mean/std:
//   mean = (0.4914, 0.4822, 0.4465)
//   std  = (0.2470, 0.2435, 0.2616)
// The reference training recipe (and example/cifar10/alignment.py) must use the
// same constants.
class CIFAR10Dataset : public infini_train::Dataset {
 public:
  struct Options {
    // Loads data_batch_1..5.bin when true, test_batch.bin otherwise.
    bool train = true;
    // Random crop with padding 4 followed by a random horizontal flip.
    // Only meaningful for the training split.
    bool augment = true;
    // Seed of the augmentation RNG; part of the training state.
    uint64_t seed = 0;
  };

  // `root` may be either the directory that holds the .bin files or its parent
  // (the extracted cifar-10-batches-bin directory or the archive root).
  CIFAR10Dataset(const std::string &root, Options options);

  std::pair<std::shared_ptr<infini_train::Tensor>,
            std::shared_ptr<infini_train::Tensor>>
  operator[](size_t idx) const override;

  size_t Size() const override;

  // Serialises the augmentation RNG so a resumed run keeps drawing the same
  // augmentations.
  std::string RngState() const;
  void SetRngState(const std::string &state);

 private:
  void AppendFile(const std::string &path, int64_t offset, int64_t records);

  // Raw pixels [N, 3, 32, 32] (kUINT8) and labels [N] (kUINT8), kept in the
  // file's native layout so a sample is a contiguous 3072-byte copy.
  std::shared_ptr<infini_train::Tensor> images_;
  std::shared_ptr<infini_train::Tensor> labels_;
  int64_t size_ = 0;
  bool augment_ = false;
  mutable std::mt19937 rng_;
};
