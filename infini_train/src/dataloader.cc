#include "infini_train/include/dataloader.h"

#include <stdint.h>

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

  // Fast path: datasets that support concurrent reads assemble the batch in
  // place, in parallel, and write straight into the stacked tensors. This
  // avoids the serial per-sample allocation + memcpy pass in Stack(), which
  // otherwise dominates the CIFAR-10 training loop.
  const size_t count = end_idx - start_idx;
  if (dataset_->ThreadSafeRead() && count > 1) {
    auto [probe_image, probe_label] = (*dataset_)[start_idx];
    const auto &image_dims = probe_image->Dims();
    const auto &label_dims = probe_label->Dims();
    const int64_t image_flat =
        std::accumulate(image_dims.begin(), image_dims.end(), int64_t{1},
                        std::multiplies<int64_t>());
    const int64_t label_flat =
        std::accumulate(label_dims.begin(), label_dims.end(), int64_t{1},
                        std::multiplies<int64_t>());
    auto images = std::make_shared<Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(count), image_flat},
        probe_image->Dtype());
    auto labels = std::make_shared<Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(count), label_flat},
        probe_label->Dtype());
    const size_t image_bytes = probe_image->SizeInBytes();
    const size_t label_bytes = probe_label->SizeInBytes();
    auto *image_dst = static_cast<uint8_t *>(images->DataPtr());
    auto *label_dst = static_cast<uint8_t *>(labels->DataPtr());
    const int64_t n = static_cast<int64_t>(count);
    std::memcpy(image_dst, probe_image->DataPtr(), image_bytes);
    std::memcpy(label_dst, probe_label->DataPtr(), label_bytes);
#ifdef USE_OMP
    // Cap the team size: a batch is small, and waking one worker per core on a
    // many-core host costs far more than the work itself.
    const int workers =
        static_cast<int>(std::min<int64_t>(8, std::max<int64_t>(1, n / 16)));
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
    for (int64_t i = 1; i < n; ++i) {
      auto [data, label] = (*dataset_)[start_idx + i];
      std::memcpy(image_dst + static_cast<size_t>(i) * image_bytes,
                  data->DataPtr(), image_bytes);
      std::memcpy(label_dst + static_cast<size_t>(i) * label_bytes,
                  label->DataPtr(), label_bytes);
    }
    return {std::move(images), std::move(labels)};
  }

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
