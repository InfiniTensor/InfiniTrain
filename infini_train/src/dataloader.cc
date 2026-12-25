#include "infini_train/include/dataloader.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <ostream>
#include <random>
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

std::shared_ptr<Tensor> Stack(
    const std::vector<std::shared_ptr<Tensor>> &tensors) {
  CHECK(!tensors.empty())
      << "Cannot stack an empty batch. Check DataLoader iterator end handling.";
  const int64_t batch_size = static_cast<int64_t>(tensors.size());
  const auto &sample_dims = tensors[0]->Dims();
  std::vector<int64_t> out_dims;
  out_dims.reserve(1 + sample_dims.size());
  out_dims.push_back(batch_size);
  out_dims.insert(out_dims.end(), sample_dims.begin(), sample_dims.end());

  auto stacked_tensor = std::make_shared<Tensor>(out_dims, tensors[0]->Dtype());
  for (const auto &tensor : tensors) {
    CHECK_EQ(static_cast<int>(tensors[0]->Dtype()),
             static_cast<int>(tensor->Dtype()));
    CHECK(sample_dims == tensor->Dims())
        << "DataLoader Stack requires all samples in a batch to have the same "
           "shape";
  }

  size_t offset = 0;
  for (const auto &tensor : tensors) {
    std::memcpy(reinterpret_cast<uint8_t *>(stacked_tensor->DataPtr()) + offset,
                tensor->DataPtr(), tensor->SizeInBytes());
    offset += tensor->SizeInBytes();
  }
  return stacked_tensor;
}
}  // namespace

DataLoaderIterator::DataLoaderIterator(const Dataset &dataset,
                                       const std::vector<size_t> *indices,
                                       size_t batch_size, size_t batch_idx,
                                       size_t num_batches)
    : dataset_(&dataset),
      indices_(indices),
      batch_size_(batch_size),
      batch_idx_(batch_idx),
      num_batches_(num_batches) {}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
DataLoaderIterator::operator*() const {
  CHECK_LT(batch_idx_, num_batches_)
      << "Cannot dereference DataLoader end iterator. batch_idx=" << batch_idx_
      << ", num_batches=" << num_batches_;
  CHECK_NOTNULL(indices_);
  const size_t start_pos = batch_idx_ * batch_size_;
  CHECK_LT(start_pos, indices_->size())
      << "DataLoader batch starts past rank sample indices end. batch_idx="
      << batch_idx_ << ", start_pos=" << start_pos
      << ", num_samples=" << indices_->size();
  const size_t end_pos = std::min(start_pos + batch_size_, indices_->size());

  std::vector<std::shared_ptr<Tensor>> data_vec;
  std::vector<std::shared_ptr<Tensor>> label_vec;
  data_vec.reserve(end_pos - start_pos);
  label_vec.reserve(end_pos - start_pos);

  for (size_t pos = start_pos; pos < end_pos; ++pos) {
    const size_t sample_idx = (*indices_)[pos];
    auto &&[data, label] = dataset_->operator[](sample_idx);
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

size_t DataLoaderIterator::batch_idx() const { return batch_idx_; }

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
                       size_t batch_size, bool shuffle, uint64_t seed,
                       bool drop_last)
    : dataset_(dataset),
      batch_size_(batch_size),
      shuffle_(shuffle),
      seed_(seed),
      drop_last_(drop_last) {
  CHECK(dataset_ != nullptr) << "DataLoader dataset must not be null";
  CHECK_GT(batch_size_, 0) << "DataLoader batch_size must be greater than zero";
  RebuildIndices();
}

void DataLoader::RebuildIndices() {
  const size_t total = dataset_->Size();
  std::vector<size_t> global_perm(total);
  std::iota(global_perm.begin(), global_perm.end(), size_t{0});
  if (shuffle_) {
    std::mt19937_64 rng(seed_ + static_cast<uint64_t>(epoch_));
    std::shuffle(global_perm.begin(), global_perm.end(), rng);
  }
  if (drop_last_) {
    const size_t kept = (total / batch_size_) * batch_size_;
    global_perm.resize(kept);
  }
  sample_indices_ = std::move(global_perm);
  num_batches_ =
      sample_indices_.empty()
          ? 0
          : (drop_last_ ? sample_indices_.size() / batch_size_
                        : CheckedCeilDiv(sample_indices_.size(), batch_size_));
  if (start_batch_idx_ > num_batches_) {
    start_batch_idx_ = num_batches_;
  }
}

void DataLoader::SetEpoch(int64_t epoch) {
  epoch_ = epoch;
  start_batch_idx_ = 0;
  RebuildIndices();
}

void DataLoader::SetStartBatchIndex(size_t start_batch_idx) {
  CHECK_LE(start_batch_idx, num_batches_);
  start_batch_idx_ = start_batch_idx;
}

size_t DataLoader::start_batch_idx() const { return start_batch_idx_; }

size_t DataLoader::NumBatches() const { return num_batches_; }

size_t DataLoader::batch_size() const { return batch_size_; }

int64_t DataLoader::epoch() const { return epoch_; }

const std::vector<size_t> &DataLoader::GetSampleIndices() const {
  return sample_indices_;
}

DataLoaderIterator DataLoader::begin() const {
  return DataLoaderIterator(*dataset_, &sample_indices_, batch_size_,
                            start_batch_idx_, num_batches_);
}

DataLoaderIterator DataLoader::end() const {
  return DataLoaderIterator(*dataset_, &sample_indices_, batch_size_,
                            num_batches_, num_batches_);
}

DistributedDataLoader::DistributedDataLoader(
    const std::shared_ptr<Dataset> &dataset, size_t batch_size, size_t ddp_rank,
    size_t ddp_world_size, bool shuffle, uint64_t seed, bool drop_last)
    : DataLoader(dataset, batch_size, shuffle, seed, drop_last),
      ddp_rank_(ddp_rank),
      ddp_world_size_(ddp_world_size) {
  CHECK_GT(ddp_world_size_, 0);
  CHECK_LT(ddp_rank_, ddp_world_size_);
  const size_t global_batch_size = ddp_world_size_ * batch_size_;
  CHECK_GE(dataset_->Size(), global_batch_size)
      << "DistributedDataLoader needs enough samples for one global batch. "
         "dataset_size="
      << dataset_->Size() << ", global_batch_size=" << global_batch_size << " ("
      << batch_size_ << " per rank * " << ddp_world_size_
      << " ranks). Reduce batch size/world size or use a larger dataset.";
  RebuildDistributedIndices();
}

void DistributedDataLoader::RebuildDistributedIndices() {
  const size_t total = dataset_->Size();
  std::vector<size_t> global_perm(total);
  std::iota(global_perm.begin(), global_perm.end(), size_t{0});
  if (shuffle_) {
    std::mt19937_64 rng(seed_ + static_cast<uint64_t>(epoch_));
    std::shuffle(global_perm.begin(), global_perm.end(), rng);
  }

  const size_t global_batch_size = ddp_world_size_ * batch_size_;
  const size_t full_global_batches = total / global_batch_size;
  const size_t full_covered = full_global_batches * global_batch_size;
  const size_t remainder = total - full_covered;

  const bool include_divisible_tail =
      !drop_last_ && remainder > 0 && (remainder % ddp_world_size_ == 0);
  const size_t tail_per_rank =
      include_divisible_tail ? (remainder / ddp_world_size_) : 0;

  sample_indices_.clear();
  sample_indices_.reserve(full_global_batches * batch_size_ + tail_per_rank);

  for (size_t b = 0; b < full_global_batches; ++b) {
    const size_t offset = (b * ddp_world_size_ + ddp_rank_) * batch_size_;
    for (size_t i = 0; i < batch_size_; ++i) {
      sample_indices_.push_back(global_perm[offset + i]);
    }
  }
  if (tail_per_rank > 0) {
    const size_t tail_offset = full_covered + ddp_rank_ * tail_per_rank;
    for (size_t i = 0; i < tail_per_rank; ++i) {
      sample_indices_.push_back(global_perm[tail_offset + i]);
    }
  }

  num_batches_ = full_global_batches + (tail_per_rank > 0 ? 1 : 0);
  if (start_batch_idx_ > num_batches_) {
    start_batch_idx_ = num_batches_;
  }
}

void DistributedDataLoader::SetEpoch(int64_t epoch) {
  epoch_ = epoch;
  start_batch_idx_ = 0;
  RebuildDistributedIndices();
}

size_t DistributedDataLoader::ddp_rank() const { return ddp_rank_; }

size_t DistributedDataLoader::ddp_world_size() const { return ddp_world_size_; }

DataLoaderIterator DistributedDataLoader::begin() const {
  return DataLoaderIterator(*dataset_, &sample_indices_, batch_size_,
                            start_batch_idx_, num_batches_);
}

DataLoaderIterator DistributedDataLoader::end() const {
  return DataLoaderIterator(*dataset_, &sample_indices_, batch_size_,
                            num_batches_, num_batches_);
}
}  // namespace infini_train
