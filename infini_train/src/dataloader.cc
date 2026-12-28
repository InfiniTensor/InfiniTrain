#include "infini_train/include/dataloader.h"

#include <stdint.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/dataset.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
size_t CheckedCeilDiv(size_t numerator, size_t denominator) {
  CHECK_GT(denominator, 0);
  return (numerator + denominator - 1) / denominator;
}

// TODO(dcj): Use official stack implementation later.
std::shared_ptr<Tensor> Stack(
    const std::vector<std::shared_ptr<Tensor>> &tensors) {
  CHECK(!tensors.empty())
      << "Cannot stack an empty batch. Check DataLoader iterator end handling.";
  const auto &first = *tensors.front();
  const size_t elements = first.NumElements();
  for (const auto &tensor : tensors) {
    CHECK(tensor->GetDevice().IsCPU()) << "DataLoader requires CPU samples";
    CHECK_EQ(static_cast<int>(first.Dtype()),
             static_cast<int>(tensor->Dtype()));
    CHECK_EQ(elements, tensor->NumElements());
  }

  const std::vector<int64_t> batch_shape{static_cast<int64_t>(tensors.size()),
                                         static_cast<int64_t>(elements)};
  auto stacked_tensor = std::make_shared<Tensor>(batch_shape, first.Dtype());
  const size_t sample_bytes = first.SizeInBytes();
  if (sample_bytes == 0) {
    return stacked_tensor;
  }

  auto *const bytes = static_cast<uint8_t *>(stacked_tensor->DataPtr());
  size_t offset = 0;
  for (const auto &tensor : tensors) {
    if (tensor->IsContiguous()) {
      std::memcpy(bytes + offset, tensor->DataPtr(), sample_bytes);
    } else {
      // Present the output row in the sample's original shape so CopyFrom
      // writes the logical elements directly into the flat batch.
      Tensor row(*stacked_tensor, offset, tensor->Dims());
      row.CopyFrom(*tensor);
    }
    offset += sample_bytes;
  }
  return stacked_tensor;
}
}  // namespace

DataLoaderIterator::DataLoaderIterator(const Dataset &dataset,
                                       size_t batch_size, size_t batch_idx,
                                       size_t num_batches, size_t ddp_rank,
                                       size_t ddp_world_size)
    : dataset_(&dataset),
      batch_size_(batch_size),
      batch_idx_(batch_idx),
      num_batches_(num_batches),
      ddp_rank_(ddp_rank),
      ddp_world_size_(ddp_world_size){};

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
  CHECK_LT(batch_idx_, num_batches_)
      << "Cannot dereference DataLoader end iterator. batch_idx=" << batch_idx_
      << ", num_batches=" << num_batches_ << ", ddp_rank=" << ddp_rank_
      << ", ddp_world_size=" << ddp_world_size_;
  const size_t start_idx =
      (batch_idx_ * ddp_world_size_ + ddp_rank_) * batch_size_;
  CHECK_LT(start_idx, dataset_->Size())
      << "DataLoader batch starts past dataset end. batch_idx=" << batch_idx_
      << ", start_idx=" << start_idx << ", dataset_size=" << dataset_->Size()
      << ", batch_size=" << batch_size_ << ", ddp_rank=" << ddp_rank_
      << ", ddp_world_size=" << ddp_world_size_;
  const size_t end_idx = std::min(start_idx + batch_size_, dataset_->Size());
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

DataLoaderIterator DataLoader::begin() const {
  return DataLoaderIterator(*dataset_, batch_size_, 0, num_batches_, 0, 1);
}

DataLoaderIterator DataLoader::end() const {
  return DataLoaderIterator(*dataset_, batch_size_, num_batches_, num_batches_,
                            0, 1);
}

DistributedDataLoader::DistributedDataLoader(
    const std::shared_ptr<Dataset> &dataset, size_t batch_size, size_t ddp_rank,
    size_t ddp_world_size)
    : DataLoader(dataset, batch_size),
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
  num_batches_ = dataset_->Size() / global_batch_size;
}

DataLoaderIterator DistributedDataLoader::begin() const {
  return DataLoaderIterator(*dataset_, batch_size_, 0, num_batches_, ddp_rank_,
                            ddp_world_size_);
}

DataLoaderIterator DistributedDataLoader::end() const {
  return DataLoaderIterator(*dataset_, batch_size_, num_batches_, num_batches_,
                            ddp_rank_, ddp_world_size_);
}
}  // namespace infini_train
