#include <stddef.h>

#include <cstdint>
#include <memory>
#include <set>
#include <tuple>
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

std::vector<int64_t> TensorValues(const std::shared_ptr<Tensor> &tensor) {
  const auto *data = static_cast<const int64_t *>(tensor->DataPtr());
  return std::vector<int64_t>(data, data + tensor->NumElements());
}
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

TEST(DataLoaderTest,
     DistributedDataLoaderCoversFullDatasetWithoutOverlapWhenKeepingTail) {
  for (const auto [dataset_size, batch_size, world_size] :
       std::vector<std::tuple<size_t, size_t, size_t>>{
           {10, 2, 2}, {13, 2, 3}, {25, 4, 2}, {12, 3, 2}}) {
    const auto dataset = std::make_shared<IndexDataset>(dataset_size);
    std::set<size_t> all_seen;
    size_t expected_batches = 0;

    for (size_t rank = 0; rank < world_size; ++rank) {
      DistributedDataLoader loader(dataset, batch_size, rank, world_size,
                                   /*shuffle=*/true, /*seed=*/42,
                                   /*drop_last=*/false);
      if (rank == 0) {
        expected_batches = loader.NumBatches();
      } else {
        EXPECT_EQ(loader.NumBatches(), expected_batches);
      }

      size_t batch_count = 0;
      for (auto it = loader.begin(); it != loader.end(); ++it) {
        const auto indices = it.BatchIndices();
        const auto values = TensorValues((*it).first);
        ASSERT_EQ(indices.size(), values.size());
        EXPECT_GT(indices.size(), 0U);
        for (size_t i = 0; i < indices.size(); ++i) {
          EXPECT_EQ(static_cast<int64_t>(indices[i]), values[i]);
          EXPECT_TRUE(all_seen.insert(indices[i]).second)
              << "Duplicate index " << indices[i] << " on rank " << rank;
        }
        ++batch_count;
      }
      EXPECT_EQ(batch_count, expected_batches);
    }

    EXPECT_EQ(all_seen.size(), dataset_size);
    for (size_t idx = 0; idx < dataset_size; ++idx) {
      EXPECT_TRUE(all_seen.contains(idx)) << "Missing index " << idx;
    }
  }
}
