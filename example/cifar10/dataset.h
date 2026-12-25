#pragma once

#include <stddef.h>
#include <stdint.h>

#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::cifar10 {

class CIFAR10Dataset : public Dataset {
 public:
  explicit CIFAR10Dataset(const std::filesystem::path &root_dir,
                          bool train = true, bool augment = true,
                          uint64_t seed = 42);

  ~CIFAR10Dataset() override = default;

  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t idx) const override;

  size_t Size() const override;

  bool is_train() const;
  bool is_augment() const;

  void SetSeed(uint64_t seed);
  std::string GetRngState() const;
  void SetRngState(const std::string &state);

 private:
  void LoadBinaryFiles(const std::vector<std::filesystem::path> &file_paths);

 private:
  bool train_ = true;
  bool augment_ = true;
  size_t num_samples_ = 0;
  std::vector<uint8_t> labels_;
  std::vector<uint8_t> raw_images_;  // num_samples * 3072 bytes (CHW)
  mutable std::mt19937 rng_;
};

}  // namespace infini_train::cifar10
