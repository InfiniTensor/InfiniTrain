#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace infini_train {
class Tensor;
}
namespace infini_train {
class Dataset;

enum class DistributedTailMode : int8_t {
  kDropLast = 0,
  kContiguousShard = 1,
  kInterleavedTailSplit = 2,
};

class DataLoaderIterator {
 public:
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator*() const;

  std::pair<size_t, size_t> SampleRange() const;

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
                     size_t ddp_world_size, DistributedTailMode tail_mode);

  const Dataset *dataset_ = nullptr;  // not owned
  size_t batch_size_ = 0;
  size_t batch_idx_ = 0;
  size_t num_batches_ = 0;
  size_t ddp_rank_ = 0;
  size_t ddp_world_size_ = 1;
  DistributedTailMode tail_mode_ = DistributedTailMode::kDropLast;
};

class DataLoader {
 public:
  DataLoader(const std::shared_ptr<Dataset> &dataset, size_t batch_size);
  virtual ~DataLoader() = default;

  size_t num_batches() const;

  virtual DataLoaderIterator begin() const;
  virtual DataLoaderIterator end() const;

 protected:
  std::shared_ptr<Dataset> dataset_;
  size_t batch_size_ = 0;
  size_t num_batches_ = 0;
};

class DistributedDataLoader : public DataLoader {
 public:
  DistributedDataLoader(
      const std::shared_ptr<Dataset> &dataset, size_t batch_size,
      size_t ddp_rank, size_t ddp_world_size,
      DistributedTailMode tail_mode = DistributedTailMode::kDropLast);

  DataLoaderIterator begin() const override;
  DataLoaderIterator end() const override;

 private:
  size_t ddp_rank_ = 0;
  size_t ddp_world_size_ = 1;
  DistributedTailMode tail_mode_ = DistributedTailMode::kDropLast;
};
}  // namespace infini_train
