#include "infini_train/include/dataloader.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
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

std::pair<size_t, size_t> SplitRangeEvenly(size_t range_begin, size_t range_len,
                                           size_t rank, size_t world_size) {
  const size_t base = range_len / world_size;
  const size_t rem = range_len % world_size;
  const size_t start = range_begin + rank * base + std::min(rank, rem);
  const size_t len = base + (rank < rem ? 1 : 0);
  return {start, start + len};
}

// TODO(dcj): Use official stack implementation later.
std::shared_ptr<Tensor> Stack(
    const std::vector<std::shared_ptr<Tensor>> &tensors) {
  CHECK(!tensors.empty())
      << "Cannot stack an empty batch. Check DataLoader iterator end handling.";
  const int batch_size = tensors.size();
  const auto &dims = tensors[0]->Dims();
  const int stacked_dim =
      std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int64_t>());
  auto stacked_tensor = std::make_shared<Tensor>(
      std::vector<int64_t>{batch_size, stacked_dim}, tensors[0]->Dtype());
  for (const auto &tensor : tensors) {
    CHECK_EQ(static_cast<int>(tensors[0]->Dtype()),
             static_cast<int>(tensor->Dtype()));
    const auto &dims = tensor->Dims();
    CHECK_EQ(stacked_dim, std::accumulate(dims.begin(), dims.end(), 1,
                                          std::multiplies<int64_t>()));
  }

  size_t offset = 0;
  for (const auto &tensor : tensors) {
    memcpy(reinterpret_cast<uint8_t *>(stacked_tensor->DataPtr()) + offset,
           tensor->DataPtr(), tensor->SizeInBytes());
    offset += tensor->SizeInBytes();
  }
  return stacked_tensor;
}
}  // namespace

DataLoaderIterator::DataLoaderIterator(const Dataset &dataset,
                                       size_t batch_size, size_t batch_idx,
                                       size_t num_batches, size_t ddp_rank,
                                       size_t ddp_world_size,
                                       DistributedTailMode tail_mode)
    : dataset_(&dataset),
      batch_size_(batch_size),
      batch_idx_(batch_idx),
      num_batches_(num_batches),
      ddp_rank_(ddp_rank),
      ddp_world_size_(ddp_world_size),
      tail_mode_(tail_mode) {}

std::pair<size_t, size_t> DataLoaderIterator::SampleRange() const {
  CHECK_LT(batch_idx_, num_batches_)
      << "Cannot dereference DataLoader end iterator. batch_idx=" << batch_idx_
      << ", num_batches=" << num_batches_ << ", ddp_rank=" << ddp_rank_
      << ", ddp_world_size=" << ddp_world_size_;
  const size_t dataset_size = dataset_->Size();

  if (ddp_world_size_ == 1 || tail_mode_ == DistributedTailMode::kDropLast) {
    const size_t start_idx =
        (batch_idx_ * ddp_world_size_ + ddp_rank_) * batch_size_;
    CHECK_LT(start_idx, dataset_size)
        << "DataLoader batch starts past dataset end. batch_idx=" << batch_idx_
        << ", start_idx=" << start_idx << ", dataset_size=" << dataset_size
        << ", batch_size=" << batch_size_ << ", ddp_rank=" << ddp_rank_
        << ", ddp_world_size=" << ddp_world_size_;
    const size_t end_idx = std::min(start_idx + batch_size_, dataset_size);
    return {start_idx, end_idx};
  }

  if (tail_mode_ == DistributedTailMode::kContiguousShard) {
    const auto [shard_begin, shard_end] =
        SplitRangeEvenly(0, dataset_size, ddp_rank_, ddp_world_size_);
    const size_t shard_len = shard_end - shard_begin;
    CHECK_GE(shard_len, num_batches_)
        << "Contiguous DDP shard is too small for synchronized batch count. "
           "shard_len="
        << shard_len << ", num_batches=" << num_batches_;
    const size_t rel_start = std::min(batch_idx_ * batch_size_,
                                      shard_len - (num_batches_ - batch_idx_));
    const size_t rel_end =
        std::min((batch_idx_ + 1) * batch_size_,
                 shard_len - (num_batches_ - (batch_idx_ + 1)));
    CHECK_LT(rel_start, rel_end);
    return {shard_begin + rel_start, shard_begin + rel_end};
  }

  CHECK(tail_mode_ == DistributedTailMode::kInterleavedTailSplit)
      << "Unsupported DistributedTailMode: " << static_cast<int>(tail_mode_);
  const size_t global_batch_size = ddp_world_size_ * batch_size_;
  const size_t global_start =
      std::min(batch_idx_ * global_batch_size,
               dataset_size - (num_batches_ - batch_idx_) * ddp_world_size_);
  const size_t global_end = std::min(
      (batch_idx_ + 1) * global_batch_size,
      dataset_size - (num_batches_ - (batch_idx_ + 1)) * ddp_world_size_);
  CHECK_GE(global_end - global_start, ddp_world_size_);
  return SplitRangeEvenly(global_start, global_end - global_start, ddp_rank_,
                          ddp_world_size_);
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
  const auto [start_idx, end_idx] = SampleRange();
  for (size_t idx = start_idx; idx < end_idx; ++idx) {
    auto &&[data, label] = dataset_->operator[](idx);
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
                       size_t batch_size)
    : dataset_(dataset), batch_size_(batch_size) {
  CHECK(dataset_ != nullptr) << "DataLoader dataset must not be null";
  CHECK_GT(batch_size_, 0) << "DataLoader batch_size must be greater than zero";
  num_batches_ = CheckedCeilDiv(dataset_->Size(), batch_size_);
}

size_t DataLoader::num_batches() const { return num_batches_; }

DataLoaderIterator DataLoader::begin() const {
  return DataLoaderIterator(*dataset_, batch_size_, 0, num_batches_, 0, 1,
                            DistributedTailMode::kDropLast);
}

DataLoaderIterator DataLoader::end() const {
  return DataLoaderIterator(*dataset_, batch_size_, num_batches_, num_batches_,
                            0, 1, DistributedTailMode::kDropLast);
}

DistributedDataLoader::DistributedDataLoader(
    const std::shared_ptr<Dataset> &dataset, size_t batch_size, size_t ddp_rank,
    size_t ddp_world_size, DistributedTailMode tail_mode)
    : DataLoader(dataset, batch_size),
      ddp_rank_(ddp_rank),
      ddp_world_size_(ddp_world_size),
      tail_mode_(tail_mode) {
  CHECK_GT(ddp_world_size_, 0);
  CHECK_LT(ddp_rank_, ddp_world_size_);
  const size_t global_batch_size = ddp_world_size_ * batch_size_;
  if (tail_mode_ == DistributedTailMode::kDropLast) {
    CHECK_GE(dataset_->Size(), global_batch_size)
        << "DistributedDataLoader needs enough samples for one global batch. "
           "dataset_size="
        << dataset_->Size() << ", global_batch_size=" << global_batch_size
        << " (" << batch_size_ << " per rank * " << ddp_world_size_
        << " ranks). Reduce batch size/world size or use a larger dataset.";
    num_batches_ = dataset_->Size() / global_batch_size;
  } else {
    CHECK_GE(dataset_->Size(), ddp_world_size_)
        << "DistributedDataLoader full-coverage mode needs at least one sample "
           "per rank. dataset_size="
        << dataset_->Size() << ", ddp_world_size=" << ddp_world_size_;
    num_batches_ = CheckedCeilDiv(dataset_->Size(), global_batch_size);
    CHECK_GE(dataset_->Size() / ddp_world_size_, num_batches_)
        << "Dataset cannot be partitioned into equal non-empty batches across "
           "all ranks. dataset_size="
        << dataset_->Size() << ", batch_size=" << batch_size_
        << ", ddp_world_size=" << ddp_world_size_;
  }
}

DataLoaderIterator DistributedDataLoader::begin() const {
  return DataLoaderIterator(*dataset_, batch_size_, 0, num_batches_, ddp_rank_,
                            ddp_world_size_, tail_mode_);
}

DataLoaderIterator DistributedDataLoader::end() const {
  return DataLoaderIterator(*dataset_, batch_size_, num_batches_, num_batches_,
                            ddp_rank_, ddp_world_size_, tail_mode_);
}
}  // namespace infini_train
