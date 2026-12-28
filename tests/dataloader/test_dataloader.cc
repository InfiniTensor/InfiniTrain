#include <stddef.h>

#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/dataloader.h"
#include "infini_train/include/dataset.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

using namespace infini_train;

static_assert(!std::is_constructible_v<DataLoaderIterator, const Dataset &,
                                       size_t, size_t, size_t, size_t, size_t>);

namespace {
class IndexDataset : public Dataset {
 public:
  explicit IndexDataset(size_t size) : size_(size) {}

  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t idx) const override {
    auto data =
        std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kINT64);
    auto label =
        std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kINT64);
    *static_cast<int64_t *>(data->DataPtr()) = static_cast<int64_t>(idx);
    *static_cast<int64_t *>(label->DataPtr()) =
        static_cast<int64_t>(idx + 1000);
    return {data, label};
  }

  size_t Size() const override { return size_; }

 private:
  size_t size_ = 0;
};

template <typename T = int64_t>
std::vector<T> TensorValues(const std::shared_ptr<Tensor> &tensor) {
  const auto *data = static_cast<const T *>(tensor->DataPtr());
  return std::vector<T>(data, data + tensor->NumElements());
}

template <typename T>
std::shared_ptr<Tensor> SampleView(DataType dtype, T start,
                                   const std::vector<int64_t> &dims,
                                   const std::vector<int64_t> &strides,
                                   size_t offset) {
  Tensor storage({24}, dtype);
  auto *data = static_cast<T *>(storage.DataPtr());
  for (size_t i = 0; i < storage.NumElements(); ++i) {
    data[i] = start + static_cast<T>(i);
  }
  return std::make_shared<Tensor>(storage, dims, strides, offset);
}

class ViewDataset : public Dataset {
 public:
  std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> operator[](
      size_t idx) const override {
    if (idx == 0) {
      return {SampleView(DataType::kINT64, int64_t{0}, {2, 3}, {1, 3}, 2),
              SampleView(DataType::kFLOAT32, 1000.0f, {2}, {4}, 3)};
    }
    if (idx == 1) {
      return {SampleView(DataType::kINT64, int64_t{100}, {3, 2}, {7, 2}, 1),
              SampleView(DataType::kFLOAT32, 2000.0f, {1, 2}, {0, 0}, 4)};
    }
    return {SampleView(DataType::kINT64, int64_t{200}, {6}, {1}, 5),
            SampleView(DataType::kFLOAT32, 3000.0f, {2}, {1}, 1)};
  }

  size_t Size() const override { return 3; }
};
}  // namespace

TEST(DataLoaderTest, RejectsInvalidConstructorArguments) {
  EXPECT_DEATH({ DataLoader loader(nullptr, 2); }, "dataset must not be null");
  EXPECT_DEATH({ DataLoader loader(std::make_shared<IndexDataset>(5), 0); },
               "batch_size must be greater than zero");
}

TEST(DataLoaderTest, RegularDataLoaderKeepsPartialLastBatch) {
  DataLoader loader(std::make_shared<IndexDataset>(5), 2);

  std::vector<std::vector<int64_t>> batches;
  for (const auto &[x, y] : loader) {
    batches.push_back(TensorValues(x));
  }

  ASSERT_EQ(batches.size(), 3);
  EXPECT_EQ(batches[0], (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(batches[1], (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(batches[2], (std::vector<int64_t>{4}));
}

TEST(DataLoaderTest, BatchesSampleViewsInLogicalOrder) {
  DataLoader loader(std::make_shared<ViewDataset>(), 2);
  auto iter = loader.begin();
  auto [features, labels] = *iter;

  EXPECT_EQ(features->Dims(), (std::vector<int64_t>{2, 6}));
  EXPECT_EQ(labels->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(features->Dtype(), DataType::kINT64);
  EXPECT_EQ(labels->Dtype(), DataType::kFLOAT32);
  EXPECT_TRUE(features->IsContiguous());
  EXPECT_TRUE(labels->IsContiguous());
  const std::vector<int64_t> expected_features{2,   5,   8,   3,   6,   9,
                                               101, 103, 108, 110, 115, 117};
  EXPECT_EQ(TensorValues(features), expected_features);
  EXPECT_EQ(TensorValues<float>(labels),
            (std::vector<float>{1003, 1007, 2004, 2004}));

  ++iter;
  auto [tail_features, tail_labels] = *iter;
  EXPECT_EQ(tail_features->Dims(), (std::vector<int64_t>{1, 6}));
  EXPECT_EQ(tail_labels->Dims(), (std::vector<int64_t>{1, 2}));
  EXPECT_EQ(TensorValues(tail_features),
            (std::vector<int64_t>{205, 206, 207, 208, 209, 210}));
  EXPECT_EQ(TensorValues<float>(tail_labels), (std::vector<float>{3001, 3002}));
  ++iter;
  EXPECT_EQ(iter, loader.end());
}

TEST(DataLoaderTest, DistributedDataLoaderPartitionsEachStepByRank) {
  const auto dataset = std::make_shared<IndexDataset>(13);
  const size_t batch_size = 2;
  const size_t world_size = 3;

  DistributedDataLoader rank0(dataset, batch_size, 0, world_size);
  DistributedDataLoader rank1(dataset, batch_size, 1, world_size);
  DistributedDataLoader rank2(dataset, batch_size, 2, world_size);

  auto r0 = rank0.begin();
  auto r1 = rank1.begin();
  auto r2 = rank2.begin();

  EXPECT_EQ(TensorValues((*r0).first), (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(TensorValues((*r1).first), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(TensorValues((*r2).first), (std::vector<int64_t>{4, 5}));

  ++r0;
  ++r1;
  ++r2;

  EXPECT_EQ(TensorValues((*r0).first), (std::vector<int64_t>{6, 7}));
  EXPECT_EQ(TensorValues((*r1).first), (std::vector<int64_t>{8, 9}));
  EXPECT_EQ(TensorValues((*r2).first), (std::vector<int64_t>{10, 11}));

  ++r0;
  ++r1;
  ++r2;

  EXPECT_EQ(r0, rank0.end());
  EXPECT_EQ(r1, rank1.end());
  EXPECT_EQ(r2, rank2.end());
}

TEST(DataLoaderTest, DistributedDataLoaderCanRestartAtGlobalBatchBoundary) {
  DistributedDataLoader loader(std::make_shared<IndexDataset>(13), 2, 2, 3);
  auto iter = loader.begin();

  ++iter;
  EXPECT_EQ(TensorValues((*iter).first), (std::vector<int64_t>{10, 11}));

  ++iter;
  EXPECT_EQ(iter, loader.end());
  iter = loader.begin();
  EXPECT_EQ(TensorValues((*iter).first), (std::vector<int64_t>{4, 5}));
}
