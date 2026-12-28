#include "infini_train/include/dataloader.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/dataset.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
size_t CheckedCeilDiv(size_t numerator, size_t denominator) {
  CHECK_GT(denominator, 0);
  return (numerator + denominator - 1) / denominator;
}

// Stacks N samples of shape {d0, d1, ..., dk} into {N, d0, d1, ..., dk}.
// The batch dimension is prepended; sample dimensions are preserved so that
// image tensors keep their {C, H, W} layout instead of being flattened.
std::shared_ptr<Tensor> Stack(
    const std::vector<std::shared_ptr<Tensor>> &tensors) {
  CHECK(!tensors.empty())
      << "Cannot stack an empty batch. Check DataLoader iterator end handling.";
  const int batch_size = static_cast<int>(tensors.size());
  const auto &sample_dims = tensors[0]->Dims();

  size_t sample_elements = 1;
  for (const auto dim : sample_dims) {
    CHECK_GE(dim, 0) << "Cannot stack a tensor with negative dimension";
    sample_elements *= static_cast<size_t>(dim);
  }

  std::vector<int64_t> stacked_dims;
  stacked_dims.reserve(sample_dims.size() + 1);
  stacked_dims.push_back(batch_size);
  stacked_dims.insert(stacked_dims.end(), sample_dims.begin(),
                      sample_dims.end());

  auto stacked_tensor =
      std::make_shared<Tensor>(stacked_dims, tensors[0]->Dtype());

  for (const auto &tensor : tensors) {
    CHECK_EQ(static_cast<int>(tensors[0]->Dtype()),
             static_cast<int>(tensor->Dtype()));
    // Every sample must contribute exactly the same number of elements,
    // otherwise the flat memcpy below would silently misplace data.
    CHECK_EQ(sample_elements, tensor->NumElements())
        << "All samples in a batch must have identical shape";
  }

  const size_t sample_bytes = tensors[0]->SizeInBytes();
  size_t offset = 0;
  for (const auto &tensor : tensors) {
    memcpy(reinterpret_cast<uint8_t *>(stacked_tensor->DataPtr()) + offset,
           tensor->DataPtr(), sample_bytes);
    offset += sample_bytes;
  }
  return stacked_tensor;
}
}  // namespace

DataLoaderIterator::DataLoaderIterator(const Dataset &dataset,
                                       size_t batch_size, size_t batch_idx,
                                       size_t num_batches, size_t ddp_rank,
                                       size_t ddp_world_size,
                                       const std::vector<size_t> *order,
                                       bool drop_last)
    : dataset_(&dataset),
      order_(order),
      batch_size_(batch_size),
      batch_idx_(batch_idx),
      num_batches_(num_batches),
      ddp_rank_(ddp_rank),
      ddp_world_size_(ddp_world_size),
      drop_last_(drop_last){};

size_t DataLoaderIterator::IndexAt(size_t position) const {
  return order_ ? (*order_)[position] : position;
}

std::pair<size_t, size_t> DataLoaderIterator::BatchPositionRange() const {
  CHECK_LT(batch_idx_, num_batches_)
      << "Cannot dereference DataLoader end iterator. batch_idx=" << batch_idx_
      << ", num_batches=" << num_batches_ << ", ddp_rank=" << ddp_rank_
      << ", ddp_world_size=" << ddp_world_size_;
  const size_t dataset_size = dataset_->Size();
  if (ddp_world_size_ == 1 || drop_last_) {
    const size_t start_idx =
        (batch_idx_ * ddp_world_size_ + ddp_rank_) * batch_size_;
    CHECK_LT(start_idx, dataset_size)
        << "DataLoader batch starts past dataset end. batch_idx=" << batch_idx_
        << ", start_idx=" << start_idx << ", dataset_size=" << dataset_size
        << ", batch_size=" << batch_size_ << ", ddp_rank=" << ddp_rank_
        << ", ddp_world_size=" << ddp_world_size_;
    return {start_idx, std::min(start_idx + batch_size_, dataset_size)};
  }

  // drop_last == false with ddp_world_size > 1: partition all samples without
  // overlap while keeping num_batches identical across every rank.
  const size_t global_batch_size = ddp_world_size_ * batch_size_;
  const size_t full_batches = dataset_size / global_batch_size;
  const size_t remainder = dataset_size % global_batch_size;
  if (remainder >= ddp_world_size_ && batch_idx_ == full_batches) {
    const size_t tail_base = full_batches * global_batch_size;
    const size_t start_idx =
        tail_base + (remainder * ddp_rank_) / ddp_world_size_;
    const size_t end_idx =
        tail_base + (remainder * (ddp_rank_ + 1)) / ddp_world_size_;
    return {start_idx, end_idx};
  }
  if (remainder > 0 && remainder < ddp_world_size_ &&
      batch_idx_ + 1 == full_batches) {
    const size_t base = (full_batches - 1) * global_batch_size;
    const size_t total_last = global_batch_size + remainder;
    const size_t start_idx = base + (total_last * ddp_rank_) / ddp_world_size_;
    const size_t end_idx =
        base + (total_last * (ddp_rank_ + 1)) / ddp_world_size_;
    return {start_idx, end_idx};
  }
  const size_t start_idx =
      (batch_idx_ * ddp_world_size_ + ddp_rank_) * batch_size_;
  return {start_idx, start_idx + batch_size_};
}

std::vector<size_t> DataLoaderIterator::BatchIndices() const {
  const auto [start_idx, end_idx] = BatchPositionRange();
  std::vector<size_t> indices;
  indices.reserve(end_idx - start_idx);
  for (size_t idx = start_idx; idx < end_idx; ++idx) {
    indices.push_back(IndexAt(idx));
  }
  return indices;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
DataLoaderIterator::operator*() const {
  /*
    0,         1,            ..., x,                  ...
    [0, bs-1], [bs, 2*bs-1], ..., [x*bs, (x+1)*bs-1], ...
                                  ^
                                  batch_idx
  */
  std::vector<std::shared_ptr<Tensor>> data_vec;
  std::vector<std::shared_ptr<Tensor>> label_vec;
  const auto [start_idx, end_idx] = BatchPositionRange();
  for (size_t idx = start_idx; idx < end_idx; ++idx) {
    auto &&[data, label] = dataset_->operator[](IndexAt(idx));
    data_vec.push_back(std::move(data));
    label_vec.push_back(std::move(label));
  }
  return {Stack(std::move(data_vec)), Stack(std::move(label_vec))};
}

DataLoaderIterator &DataLoaderIterator::operator++() {
  batch_idx_ = std::min(batch_idx_ + 1, num_batches_);
  return *this;
}

DataLoaderIterator DataLoaderIterator::operator++(int) {
  DataLoaderIterator tmp(*this);
  ++(*this);
  return tmp;
}

bool operator<(const DataLoaderIterator &lhs, const DataLoaderIterator &rhs) {
  return lhs.batch_idx_ < rhs.batch_idx_;
}

bool operator!=(const DataLoaderIterator &lhs, const DataLoaderIterator &rhs) {
  return lhs.batch_idx_ != rhs.batch_idx_;
}

bool operator==(const DataLoaderIterator &lhs, const DataLoaderIterator &rhs) {
  return lhs.batch_idx_ == rhs.batch_idx_;
}

DataLoader::DataLoader(const std::shared_ptr<Dataset> &dataset,
                       size_t batch_size, bool shuffle, uint64_t seed)
    : dataset_(dataset),
      batch_size_(batch_size),
      shuffle_(shuffle),
      seed_(seed),
      rng_(seed) {
  CHECK(dataset_ != nullptr) << "DataLoader dataset must not be null";
  CHECK_GT(batch_size_, 0) << "DataLoader batch_size must be greater than zero";
  num_batches_ = CheckedCeilDiv(dataset_->Size(), batch_size_);
}

void DataLoader::RefreshOrder() const {
  if (!shuffle_) {
    order_.clear();
    return;
  }
  order_.resize(dataset_->Size());
  std::iota(order_.begin(), order_.end(), size_t{0});
  std::shuffle(order_.begin(), order_.end(), rng_);
}

DataLoaderIterator DataLoader::begin() const {
  RefreshOrder();
  return DataLoaderIterator(*dataset_, batch_size_, 0, num_batches_, 0, 1,
                            shuffle_ ? &order_ : nullptr);
}

DataLoaderIterator DataLoader::end() const {
  return DataLoaderIterator(*dataset_, batch_size_, num_batches_, num_batches_,
                            0, 1, shuffle_ ? &order_ : nullptr);
}

bool DataLoader::shuffle() const { return shuffle_; }

uint64_t DataLoader::seed() const { return seed_; }

void DataLoader::set_seed(uint64_t seed) {
  seed_ = seed;
  rng_.seed(seed);
}

size_t DataLoader::Size() const { return dataset_->Size(); }
size_t DataLoader::BatchSize() const { return batch_size_; }
size_t DataLoader::NumBatches() const { return num_batches_; }

DistributedDataLoader::DistributedDataLoader(
    const std::shared_ptr<Dataset> &dataset, size_t batch_size, size_t ddp_rank,
    size_t ddp_world_size, bool shuffle, uint64_t seed, bool drop_last)
    : DataLoader(dataset, batch_size, shuffle, seed),
      ddp_rank_(ddp_rank),
      ddp_world_size_(ddp_world_size),
      drop_last_(drop_last) {
  CHECK_GT(ddp_world_size_, 0);
  CHECK_LT(ddp_rank_, ddp_world_size_);
  const size_t global_batch_size = ddp_world_size_ * batch_size_;
  CHECK_GE(dataset_->Size(), global_batch_size)
      << "DistributedDataLoader needs enough samples for one global batch. "
         "dataset_size="
      << dataset_->Size() << ", global_batch_size=" << global_batch_size << " ("
      << batch_size_ << " per rank * " << ddp_world_size_
      << " ranks). Reduce batch size/world size or use a larger dataset.";
  const size_t full_batches = dataset_->Size() / global_batch_size;
  const size_t remainder = dataset_->Size() % global_batch_size;
  if (!drop_last_ && remainder >= ddp_world_size_) {
    num_batches_ = full_batches + 1;
  } else {
    num_batches_ = full_batches;
  }
}

DataLoaderIterator DistributedDataLoader::begin() const {
  RefreshOrder();
  return DataLoaderIterator(*dataset_, batch_size_, 0, num_batches_, ddp_rank_,
                            ddp_world_size_, shuffle_ ? &order_ : nullptr,
                            drop_last_);
}

DataLoaderIterator DistributedDataLoader::end() const {
  return DataLoaderIterator(*dataset_, batch_size_, num_batches_, num_batches_,
                            ddp_rank_, ddp_world_size_,
                            shuffle_ ? &order_ : nullptr, drop_last_);
}

size_t DistributedDataLoader::Rank() const { return ddp_rank_; }
size_t DistributedDataLoader::WorldSize() const { return ddp_world_size_; }
bool DistributedDataLoader::drop_last() const { return drop_last_; }
}  // namespace infini_train
