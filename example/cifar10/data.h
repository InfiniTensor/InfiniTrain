#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

namespace infini_train {
class Tensor;
}
namespace cifar10 {
std::vector<size_t> EpochOrder(size_t count, uint64_t seed, int epoch,
                               bool shuffle);
std::vector<size_t> RankBatch(const std::vector<size_t> &order, size_t start,
                              size_t global_batch, int rank, int world);
class BinaryDataset {
 public:
  BinaryDataset(const std::filesystem::path &directory, bool train);
  size_t Size() const;
  std::pair<std::shared_ptr<infini_train::Tensor>,
            std::shared_ptr<infini_train::Tensor>>
  Batch(const std::vector<size_t> &ids, uint64_t seed, int epoch,
        bool augment) const;

 private:
  std::vector<uint8_t> records_;
};
}  // namespace cifar10
