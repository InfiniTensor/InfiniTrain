#include <algorithm>
#include <cstddef>
#include <iterator>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "example/cifar10/data.h"

namespace {
TEST(CifarSampler, TwoRanksCoverEveryRecordIncludingTail) {
  const auto order = cifar10::EpochOrder(50000, 314, 7, true);
  ASSERT_EQ(order, cifar10::EpochOrder(50000, 314, 7, true));
  EXPECT_NE(order, cifar10::EpochOrder(50000, 314, 8, true));
  std::set<size_t> all;
  size_t steps = 0;
  std::vector<size_t> last;
  for (size_t start = 0; start < order.size(); start += 128) {
    ++steps;
    for (int rank = 0; rank < 2; ++rank) {
      last = cifar10::RankBatch(order, start, 128, rank, 2);
      for (size_t id : last) ASSERT_TRUE(all.insert(id).second);
    }
  }
  EXPECT_EQ(steps, 391u);
  EXPECT_EQ(last.size(), 40u);
  EXPECT_EQ(all.size(), 50000u);
  EXPECT_EQ(*all.begin(), 0u);
  EXPECT_EQ(*all.rbegin(), 49999u);
}
TEST(CifarSampler, ResumeAndEvaluationOrder) {
  const auto order = cifar10::EpochOrder(10000, 42, 1, false);
  EXPECT_EQ(
      cifar10::RankBatch(order, 9984, 128, 1, 2),
      (std::vector<size_t>{9985, 9987, 9989, 9991, 9993, 9995, 9997, 9999}));
  EXPECT_THROW(cifar10::RankBatch(order, 10000, 128, 0, 2),
               std::invalid_argument);
  EXPECT_THROW(cifar10::RankBatch(order, 0, 127, 0, 2), std::invalid_argument);
}
}  // namespace
