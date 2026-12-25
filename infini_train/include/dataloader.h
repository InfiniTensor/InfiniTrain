#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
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

  DataLoaderIterator &operator++();
  DataLoaderIterator operator++(int);

  size_t batch_idx() const;

  friend bool operator<(const DataLoaderIterator &lhs,
                        const DataLoaderIterator &rhs);
  friend bool operator!=(const DataLoaderIterator &lhs,
                         const DataLoaderIterator &rhs);
  friend bool operator==(const DataLoaderIterator &lhs,
                         const DataLoaderIterator &rhs);

 private:
  friend class DataLoader;
  friend class DistributedDataLoader;

  DataLoaderIterator(const Dataset &dataset, const std::vector<size_t> *indices,
                     size_t batch_size, size_t batch_idx, size_t num_batches);

  const Dataset *dataset_ = nullptr;              // not owned
  const std::vector<size_t> *indices_ = nullptr;  // not owned
  size_t batch_size_ = 0;
  size_t batch_idx_ = 0;
  size_t num_batches_ = 0;
};

class DataLoader {
 public:
  DataLoader(const std::shared_ptr<Dataset> &dataset, size_t batch_size,
             bool shuffle = false, uint64_t seed = 42, bool drop_last = false);

  virtual ~DataLoader() = default;

  virtual DataLoaderIterator begin() const;
  virtual DataLoaderIterator end() const;

  virtual void SetEpoch(int64_t epoch);
  void SetStartBatchIndex(size_t start_batch_idx);
  size_t start_batch_idx() const;
  size_t NumBatches() const;
  size_t batch_size() const;
  int64_t epoch() const;
  const std::vector<size_t> &GetSampleIndices() const;

 protected:
  void RebuildIndices();

  std::shared_ptr<Dataset> dataset_;
  size_t batch_size_ = 0;
  size_t num_batches_ = 0;
  size_t start_batch_idx_ = 0;
  bool shuffle_ = false;
  uint64_t seed_ = 42;
  bool drop_last_ = false;
  int64_t epoch_ = 0;
  std::vector<size_t> sample_indices_;
};

class DistributedDataLoader : public DataLoader {
 public:
  DistributedDataLoader(const std::shared_ptr<Dataset> &dataset,
                        size_t batch_size, size_t ddp_rank,
                        size_t ddp_world_size, bool shuffle = false,
                        uint64_t seed = 42, bool drop_last = true);

  DataLoaderIterator begin() const override;
  DataLoaderIterator end() const override;

  void SetEpoch(int64_t epoch) override;
  size_t ddp_rank() const;
  size_t ddp_world_size() const;

 private:
  void RebuildDistributedIndices();

  size_t ddp_rank_ = 0;
  size_t ddp_world_size_ = 1;
};
}  // namespace infini_train
