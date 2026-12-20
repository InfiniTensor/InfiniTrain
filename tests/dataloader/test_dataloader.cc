#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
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
                                       size_t, size_t, size_t, size_t, size_t,
                                       DistributedTailMode>);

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

namespace {
void VerifyFullCoverageAndDisjoint(size_t dataset_size, size_t batch_size,
                                   size_t world_size,
                                   DistributedTailMode mode) {
  const auto dataset = std::make_shared<IndexDataset>(dataset_size);
  std::vector<int64_t> all_seen;
  all_seen.reserve(dataset_size);
  size_t expected_batches = 0;

  for (size_t rank = 0; rank < world_size; ++rank) {
    DistributedDataLoader loader(dataset, batch_size, rank, world_size, mode);
    if (rank == 0) {
      expected_batches = loader.num_batches();
    } else {
      EXPECT_EQ(loader.num_batches(), expected_batches);
    }

    size_t step_count = 0;
    for (auto it = loader.begin(); it != loader.end(); ++it) {
      const auto [start_idx, end_idx] = it.SampleRange();
      const auto values = TensorValues((*it).first);
      EXPECT_EQ(values.size(), end_idx - start_idx);
      EXPECT_GE(values.size(), 1u);
      EXPECT_LE(values.size(), batch_size);
      for (size_t i = 0; i < values.size(); ++i) {
        EXPECT_EQ(values[i], static_cast<int64_t>(start_idx + i));
      }
      all_seen.insert(all_seen.end(), values.begin(), values.end());
      ++step_count;
    }
    EXPECT_EQ(step_count, expected_batches);
  }

  ASSERT_EQ(all_seen.size(), dataset_size);
  std::sort(all_seen.begin(), all_seen.end());
  std::vector<int64_t> expected(dataset_size);
  std::iota(expected.begin(), expected.end(), 0);
  EXPECT_EQ(all_seen, expected);
}
}  // namespace

TEST(DataLoaderTest, DistributedContiguousShardCoversAllSamplesWithoutOverlap) {
  VerifyFullCoverageAndDisjoint(/*dataset_size=*/500, /*batch_size=*/128,
                                /*world_size=*/2,
                                DistributedTailMode::kContiguousShard);
  VerifyFullCoverageAndDisjoint(/*dataset_size=*/257, /*batch_size=*/128,
                                /*world_size=*/2,
                                DistributedTailMode::kContiguousShard);
  VerifyFullCoverageAndDisjoint(/*dataset_size=*/13, /*batch_size=*/2,
                                /*world_size=*/3,
                                DistributedTailMode::kContiguousShard);

  // CIFAR-10 exact geometry: 50,000 samples, bs=128/rank, world_size=2.
  const auto cifar = std::make_shared<IndexDataset>(50000);
  DistributedDataLoader r0(cifar, 128, 0, 2,
                           DistributedTailMode::kContiguousShard);
  DistributedDataLoader r1(cifar, 128, 1, 2,
                           DistributedTailMode::kContiguousShard);
  EXPECT_EQ(r0.num_batches(), 196u);
  EXPECT_EQ(r1.num_batches(), 196u);
  auto it0 = r0.begin();
  auto it1 = r1.begin();
  EXPECT_EQ(it0.SampleRange(), (std::pair<size_t, size_t>{0u, 128u}));
  EXPECT_EQ(it1.SampleRange(), (std::pair<size_t, size_t>{25000u, 25128u}));
  for (size_t i = 0; i < 195; ++i) {
    ++it0;
    ++it1;
  }
  EXPECT_EQ(it0.SampleRange(), (std::pair<size_t, size_t>{24960u, 25000u}));
  EXPECT_EQ(it1.SampleRange(), (std::pair<size_t, size_t>{49960u, 50000u}));
}

TEST(DataLoaderTest,
     DistributedInterleavedTailSplitCoversAllSamplesWithoutOverlap) {
  VerifyFullCoverageAndDisjoint(/*dataset_size=*/500, /*batch_size=*/128,
                                /*world_size=*/2,
                                DistributedTailMode::kInterleavedTailSplit);
  VerifyFullCoverageAndDisjoint(/*dataset_size=*/257, /*batch_size=*/128,
                                /*world_size=*/2,
                                DistributedTailMode::kInterleavedTailSplit);
  VerifyFullCoverageAndDisjoint(/*dataset_size=*/13, /*batch_size=*/2,
                                /*world_size=*/3,
                                DistributedTailMode::kInterleavedTailSplit);

  // CIFAR-10 exact geometry: 50,000 samples, bs=128/rank, world_size=2.
  const auto cifar = std::make_shared<IndexDataset>(50000);
  DistributedDataLoader r0(cifar, 128, 0, 2,
                           DistributedTailMode::kInterleavedTailSplit);
  DistributedDataLoader r1(cifar, 128, 1, 2,
                           DistributedTailMode::kInterleavedTailSplit);
  EXPECT_EQ(r0.num_batches(), 196u);
  EXPECT_EQ(r1.num_batches(), 196u);
  auto it0 = r0.begin();
  auto it1 = r1.begin();
  EXPECT_EQ(it0.SampleRange(), (std::pair<size_t, size_t>{0u, 128u}));
  EXPECT_EQ(it1.SampleRange(), (std::pair<size_t, size_t>{128u, 256u}));
  for (size_t i = 0; i < 195; ++i) {
    ++it0;
    ++it1;
  }
  EXPECT_EQ(it0.SampleRange(), (std::pair<size_t, size_t>{49920u, 49960u}));
  EXPECT_EQ(it1.SampleRange(), (std::pair<size_t, size_t>{49960u, 50000u}));
}
