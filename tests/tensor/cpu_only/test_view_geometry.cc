#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/layout.h"

#include "infini_train/src/view_geometry.h"

namespace infini_train::layout {
namespace {

using Shape = std::vector<int64_t>;

TEST(ViewGeometry, OffsetUnitsAndOriginsAreDistinct) {
  static_assert(sizeof(ByteOffset) == sizeof(size_t));
  static_assert(sizeof(StorageElementOffset) == sizeof(size_t));
  static_assert(sizeof(RelativeElementOffset) == sizeof(size_t));
  static_assert(sizeof(LogicalElementOffset) == sizeof(size_t));
  static_assert(!std::is_convertible_v<size_t, RelativeElementOffset>);
  static_assert(!std::is_convertible_v<StorageElementOffset, ByteOffset>);
  static_assert(
      !std::is_convertible_v<StorageElementOffset, RelativeElementOffset>);
  static_assert(
      !std::is_convertible_v<LogicalElementOffset, RelativeElementOffset>);
  constexpr StorageElementOffset storage{7};
  constexpr LogicalElementOffset logical{3};
  static_assert(storage.ToBytes(4) == ByteOffset{28});
  static_assert(logical.FromDenseOrigin() == RelativeElementOffset{3});
  static_assert(ByteOffset{} < storage.ToBytes(4));
  static_assert(StorageElementOffset{} < storage);
  static_assert(RelativeElementOffset{} < logical.FromDenseOrigin());
  static_assert(LogicalElementOffset{} < logical);
}

TEST(ViewGeometry, BroadcastRejectsIncompatibleAndNegativeDimensions) {
  EXPECT_THROW(layout::BroadcastShape({2, 3}, {4}), std::invalid_argument);
  EXPECT_THROW(layout::BroadcastShape({-1}, {1}), std::invalid_argument);
  EXPECT_THROW(layout::BroadcastShape({}, {-1, 2}), std::invalid_argument);
  EXPECT_EQ(layout::BroadcastShape({0, 3}, {1, 3}), (Shape{0, 3}));
}

TEST(ViewGeometry, InfersExactlyOneUnambiguousAxis) {
  EXPECT_EQ(InferShape({3, -1, 2}, 24), (Shape{3, 4, 2}));
  EXPECT_EQ(InferShape({-1, 2}, 0), (Shape{0, 2}));
  EXPECT_THROW(InferShape({-1, 0}, 0), std::invalid_argument);
  EXPECT_THROW(InferShape({-1, -1}, 4), std::invalid_argument);
  EXPECT_THROW(InferShape({-1, 2}, 3), std::invalid_argument);
}

TEST(ViewGeometry, ReshapesOnlyWithinContiguousSubspaces) {
  EXPECT_EQ(ViewStrides({2, 3}, {6, 2}, {6}), (Shape{2}));
  EXPECT_EQ(ViewStrides({2, 1, 3}, {3, 90, 1}, {6}), (Shape{1}));
  EXPECT_EQ(ViewStrides({2, 3}, {1, 2}, {6}), std::nullopt);
  EXPECT_EQ(ViewStrides({3, 4}, {0, 1}, {3, 2, 2}), (Shape{0, 2, 1}));
  EXPECT_EQ(ViewStrides({3, 4}, {0, 1}, {12}), std::nullopt);
  EXPECT_EQ(ViewStrides({3, 4}, {0, 0}, {12}), (Shape{0}));
  EXPECT_EQ(ViewStrides({0, 3}, {1, 9}, {0, 3}), (Shape{1, 9}));
  EXPECT_EQ(ViewStrides({0, 3}, {1, 9}, {0, 1}), (Shape{1, 1}));
  EXPECT_EQ(ViewStrides({}, {}, {1, 1}), (Shape{1, 1}));
}

TEST(ViewGeometry, ChecksLargeStridesWhenInsertingSingletonAxes) {
  constexpr int64_t stride = int64_t{1} << 61;
  const Shape strides{0, stride};
  EXPECT_EQ(ViewStrides({2, 3}, strides, {2, 3}), strides);
  EXPECT_EQ(ViewStrides({2, 3}, strides, {6}), std::nullopt);
  EXPECT_EQ(ViewStrides({2, 3}, strides, {2, 1, 3}),
            (Shape{0, 3 * stride, stride}));

  // Only inserting the singleton requires storing the product 3 * 2^62.
  const Shape larger{0, int64_t{1} << 62};
  EXPECT_EQ(ViewStrides({2, 3}, larger, {2, 3}), larger);
  EXPECT_EQ(ViewStrides({2, 3}, larger, {6}), std::nullopt);
  EXPECT_THROW(ViewStrides({2, 3}, larger, {2, 1, 3}), std::overflow_error);
}

}  // namespace
}  // namespace infini_train::layout
