#include <stddef.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/tensor_layout.h"

namespace infini_train {
namespace {

TEST(TensorLayoutTest, DenseLayoutTracksShapeStridesAndCapacity) {
  const TensorLayout layout({2, 3, 4});
  EXPECT_EQ(layout.Sizes(), (std::vector<int64_t>{2, 3, 4}));
  EXPECT_EQ(layout.Strides(), (std::vector<int64_t>{12, 4, 1}));
  EXPECT_EQ(layout.NumElements(), 24);
  EXPECT_EQ(layout.StorageOffset(), 0);
  EXPECT_EQ(layout.RequiredStorageElements(), 24);
  EXPECT_TRUE(layout.IsContiguous());
  for (size_t i = 0; i < 24; ++i) {
    EXPECT_EQ(layout.StorageIndex(i), i);
  }
}

TEST(TensorLayoutTest, ScalarHasOneElement) {
  const TensorLayout scalar(std::vector<int64_t>{});
  EXPECT_TRUE(scalar.Strides().empty());
  EXPECT_EQ(scalar.NumElements(), 1);
  EXPECT_EQ(scalar.RequiredStorageElements(), 1);
  EXPECT_EQ(scalar.StorageIndex(0), 0);
  EXPECT_TRUE(scalar.IsContiguous());
}

TEST(TensorLayoutTest, DefaultLayoutIsUninitialized) {
  const TensorLayout layout;
  EXPECT_TRUE(layout.Sizes().empty());
  EXPECT_EQ(layout.NumElements(), 0);
  EXPECT_EQ(layout.RequiredStorageElements(), 0);
  EXPECT_THROW(layout.StorageIndex(0), std::out_of_range);
}

TEST(TensorLayoutTest, EmptyLayoutsDoNotAccessStorage) {
  const TensorLayout dense({2, 0, 3});
  EXPECT_EQ(dense.Strides(), (std::vector<int64_t>{3, 3, 1}));
  EXPECT_EQ(dense.NumElements(), 0);
  EXPECT_TRUE(dense.IsContiguous());
  const TensorLayout empty({0, 3}, {99, 5}, 12);
  EXPECT_EQ(empty.RequiredStorageElements(), 12);
  EXPECT_TRUE(empty.IsContiguous());
  EXPECT_THROW(empty.StorageIndex(0), std::out_of_range);
}

TEST(TensorLayoutTest, SingletonStridesDoNotAffectContiguity) {
  const TensorLayout layout({2, 1, 3}, {3, 999, 1}, 7);
  EXPECT_TRUE(layout.IsContiguous());
  EXPECT_EQ(layout.RequiredStorageElements(), 13);
  EXPECT_EQ(layout.StorageIndex(5), 12);
  EXPECT_TRUE(TensorLayout({1}, {0}, 0).IsContiguous());
}

TEST(TensorLayoutTest, TransposeUsesLogicalOrder) {
  const TensorLayout layout({3, 2}, {1, 3}, 0);
  EXPECT_FALSE(layout.IsContiguous());
  EXPECT_EQ(layout.RequiredStorageElements(), 6);
  const std::vector<size_t> expected{0, 3, 1, 4, 2, 5};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(layout.StorageIndex(i), expected[i]);
  }
}

TEST(TensorLayoutTest, SteppedSliceIncludesOffsetAndHoles) {
  const TensorLayout layout({2, 2}, {6, 2}, 1);
  EXPECT_EQ(layout.NumElements(), 4);
  EXPECT_EQ(layout.RequiredStorageElements(), 10);
  EXPECT_FALSE(layout.IsContiguous());
  EXPECT_EQ(layout.StorageIndex(0), 1);
  EXPECT_EQ(layout.StorageIndex(1), 3);
  EXPECT_EQ(layout.StorageIndex(2), 7);
  EXPECT_EQ(layout.StorageIndex(3), 9);
}

TEST(TensorLayoutTest, ExpandedLayoutSharesStorageIndices) {
  const TensorLayout layout({4, 3}, {0, 1}, 2);
  EXPECT_EQ(layout.NumElements(), 12);
  EXPECT_EQ(layout.RequiredStorageElements(), 5);
  EXPECT_FALSE(layout.IsContiguous());
  for (size_t i = 0; i < 12; ++i) {
    EXPECT_EQ(layout.StorageIndex(i), 2 + i % 3);
  }
}

TEST(TensorLayoutTest, OffsetAloneDoesNotMakeLayoutNoncontiguous) {
  const TensorLayout layout({2, 3}, {3, 1}, 5);
  EXPECT_TRUE(layout.IsContiguous());
  EXPECT_EQ(layout.RequiredStorageElements(), 11);
}

TEST(TensorLayoutTest, RejectsInvalidShapeAndStride) {
  EXPECT_THROW(TensorLayout({-1, 3}), std::invalid_argument);
  EXPECT_THROW(TensorLayout({2, 3}, {1}, 0), std::invalid_argument);
  EXPECT_THROW(TensorLayout({2}, {-1}, 0), std::invalid_argument);
  EXPECT_THROW(TensorLayout({0, -1}, {1, 1}, 0), std::invalid_argument);
  EXPECT_THROW(TensorLayout({0}, {-1}, 0), std::invalid_argument);
}

TEST(TensorLayoutTest, RejectsArithmeticOverflowBeforeUse) {
  constexpr auto max_index = std::numeric_limits<int64_t>::max();
  EXPECT_THROW(TensorLayout({max_index, 2}), std::overflow_error);
  EXPECT_THROW(TensorLayout({3}, {max_index}, 0), std::overflow_error);
  EXPECT_THROW(TensorLayout({1}, {1}, max_index), std::overflow_error);
  EXPECT_THROW(TensorLayout({0}, {1}, std::numeric_limits<size_t>::max()),
               std::overflow_error);
}

TEST(TensorLayoutTest, RejectsIndexOutsideLogicalShape) {
  const TensorLayout layout({2, 3});
  EXPECT_THROW(layout.StorageIndex(6), std::out_of_range);
  EXPECT_THROW(layout.StorageIndex(std::numeric_limits<size_t>::max()),
               std::out_of_range);
}

}  // namespace
}  // namespace infini_train
