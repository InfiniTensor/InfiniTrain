#include <memory>
#include <stdexcept>
#include <utility>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {

TEST(StorageLegacyTest, CopiesHostDataAndRetainsStorageAcrossValueTransfers) {
  Tensor survivor({1}, DataType::kFLOAT32);
  {
    float source[] = {1, 2, 3, 4};
    Tensor original(source, {2, 2}, DataType::kFLOAT32);
    EXPECT_EQ(original.SizeInBytes(), sizeof(source));
    source[1] = -1;
    const Tensor copy(original);
    ASSERT_EQ(copy.DataPtr(), original.DataPtr());
    EXPECT_EQ(static_cast<const float *>(copy.DataPtr())[1], 2);

    Tensor assigned;
    assigned = copy;
    Tensor moved(std::move(assigned));
    survivor = std::move(moved);
    EXPECT_EQ(survivor.DataPtr(), copy.DataPtr());
    static_cast<float *>(original.DataPtr())[3] = 42;
  }
  ASSERT_EQ(survivor.NumElements(), 4);
  EXPECT_EQ(static_cast<const float *>(survivor.DataPtr())[3], 42);
}

TEST(StorageLegacyTest, NestedByteOffsetsAndRebindingKeepOldAliases) {
  const float values[] = {0, 1, 2, 3, 4, 5};
  Tensor root(values, {6}, DataType::kFLOAT32);
  Tensor parent(root, sizeof(float), {4});
  const Tensor child(parent, sizeof(float), {2});
  auto *base = static_cast<float *>(root.DataPtr());
  ASSERT_EQ(child.DataPtr(), base + 2);
  EXPECT_EQ(static_cast<const float *>(child.DataPtr())[1], 3);

  const float initial[] = {8, 9};
  Tensor target(initial, {2}, DataType::kFLOAT32);
  const Tensor old(target);
  target.SetData(parent, sizeof(float), true);
  ASSERT_EQ(target.DataPtr(), child.DataPtr());
  EXPECT_EQ(base[1], 1);
  EXPECT_EQ(base[2], 8);
  EXPECT_EQ(base[3], 9);
  EXPECT_EQ(base[4], 4);
  base[2] = 7;
  EXPECT_EQ(static_cast<const float *>(old.DataPtr())[0], 8);
  target.SetData(parent, 0);
  EXPECT_EQ(target.DataPtr(), base + 1);
  EXPECT_EQ(base[1], 1);
}

TEST(StorageLegacyTest, RejectsMisalignmentAndEscapeFromParentBeforeRebinding) {
  Tensor root({8}, DataType::kFLOAT32);
  Tensor parent(root, sizeof(float), {2});
  Tensor target({1}, DataType::kFLOAT32);
  const auto *before = target.DataPtr();
  // All regions fit in root. The parent is the narrower bound.
  EXPECT_THROW(Tensor(parent, 1, {1}), std::invalid_argument);
  EXPECT_THROW(Tensor(parent, sizeof(float), {2}), std::out_of_range);
  EXPECT_THROW(target.SetData(parent, parent.SizeInBytes()), std::out_of_range);
  EXPECT_EQ(target.DataPtr(), before);
}

TEST(StorageLegacyTest, EmptyStorageAndEndSliceHaveNoLogicalAddress) {
  Tensor empty({2, 0, 3}, DataType::kFLOAT32);
  EXPECT_EQ(empty.NumElements(), 0);
  EXPECT_EQ(empty.DataPtr(), nullptr);
  Tensor parent({3}, DataType::kFLOAT32);
  const Tensor tail(parent, parent.SizeInBytes(), {0});
  EXPECT_EQ(tail.SizeInBytes(), 0);
  EXPECT_EQ(tail.DataPtr(), nullptr);
}

}  // namespace
}  // namespace infini_train
