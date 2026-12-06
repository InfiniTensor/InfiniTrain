#pragma once
#include <stddef.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"
#include "infini_train/include/tensor.h"
namespace cifar10 {
using Batch = std::pair<std::shared_ptr<infini_train::Tensor>,
                        std::shared_ptr<infini_train::Tensor>>;
class CifarDataset final : public infini_train::Dataset {
 public:
  CifarDataset(const std::filesystem::path &root, bool train, int limit = 0);
  size_t Size() const override;
  Batch operator[](size_t index) const override;
  Batch GetBatch(const std::vector<int> &indices, bool augment, uint32_t seed,
                 int epoch) const;
  void GetBatchInto(const std::vector<int> &indices, bool augment,
                    uint32_t seed, int epoch, float *out,
                    int64_t *targets) const;

 private:
  std::vector<uint8_t> records_;
  float lut_[3][256];
};
std::vector<int> EpochOrder(int size, uint32_t seed, int epoch);
std::vector<int> Shard(const std::vector<int> &order, int begin, int end,
                       int rank, int world);
}  // namespace cifar10
