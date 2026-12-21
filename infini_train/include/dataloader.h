#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace infini_train {
class Tensor;
}
namespace infini_train {
class Dataset;

class DataLoaderIterator {
 public:
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator*() const;

  // Returns the dataset indices visited by the current batch.
  std::vector<size_t> BatchIndices() const;

  DataLoaderIterator &operator++();
  DataLoaderIterator operator++(int);

  friend bool operator<(const DataLoaderIterator &lhs,
                        const DataLoaderIterator &rhs);
  friend bool operator!=(const DataLoaderIterator &lhs,
                         const DataLoaderIterator &rhs);
  friend bool operator==(const DataLoaderIterator &lhs,
                         const DataLoaderIterator &rhs);

 private:
  friend class DataLoader;
  friend class DistributedDataLoader;

  DataLoaderIterator(const Dataset &dataset, size_t batch_size,
                     size_t batch_idx, size_t num_batches, size_t ddp_rank,
                     size_t ddp_world_size,
                     const std::vector<size_t> *order = nullptr,
                     bool drop_last = true);

  // Maps a position in the epoch ordering to a dataset index.
  size_t IndexAt(size_t position) const;
  std::pair<size_t, size_t> BatchPositionRange() const;

  const Dataset *dataset_ = nullptr;  // not owned
  // Null means "no shuffle": position N maps to dataset index N.
  const std::vector<size_t> *order_ = nullptr;  // not owned
  size_t batch_size_ = 0;
  size_t batch_idx_ = 0;
  size_t num_batches_ = 0;
  size_t ddp_rank_ = 0;
  size_t ddp_world_size_ = 1;
  bool drop_last_ = true;
};

class DataLoader {
 public:
  // shuffle=true reshuffles once per epoch, i.e. every time begin() is called.
  // The seed makes runs reproducible and is part of the training state.
  DataLoader(const std::shared_ptr<Dataset> &dataset, size_t batch_size,
             bool shuffle = false, uint64_t seed = 0);

  virtual DataLoaderIterator begin() const;
  virtual DataLoaderIterator end() const;

  bool shuffle() const;
  uint64_t seed() const;
  void set_seed(uint64_t seed);
  // Number of samples visited per epoch (the whole dataset).
  size_t Size() const;
  size_t BatchSize() const;
  size_t NumBatches() const;

 protected:
  void RefreshOrder() const;

  std::shared_ptr<Dataset> dataset_;
  size_t batch_size_ = 0;
  size_t num_batches_ = 0;
  bool shuffle_ = false;
  uint64_t seed_ = 0;
  // Mutable so that begin() (const in spirit, called once per epoch) can
  // regenerate the permutation.
  mutable std::vector<size_t> order_;
  mutable std::mt19937_64 rng_;
};

class DistributedDataLoader : public DataLoader {
 public:
  DistributedDataLoader(const std::shared_ptr<Dataset> &dataset,
                        size_t batch_size, size_t ddp_rank,
                        size_t ddp_world_size, bool shuffle = false,
                        uint64_t seed = 0, bool drop_last = true);

  DataLoaderIterator begin() const override;
  DataLoaderIterator end() const override;

  size_t Rank() const;
  size_t WorldSize() const;
  bool drop_last() const;

 private:
  size_t ddp_rank_ = 0;
  size_t ddp_world_size_ = 1;
  bool drop_last_ = true;
};
}  // namespace infini_train
