#include <stddef.h>
#include <stdint.h>

#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class LayoutBoundsTest : public InfiniTrainTest {};

TEST_P(LayoutBoundsTest, RejectsOverflowBeforeAllocatingStorage) {
  // The element count fits int64_t. Its byte count wraps to zero on 64-bit.
  const std::vector<int64_t> shape{int64_t{1} << 62};
  EXPECT_THROW(Tensor(shape, DataType::kFLOAT32, GetDevice()),
               std::overflow_error);
}

TEST_P(LayoutBoundsTest, NestedOffsetsCannotWrapBackIntoStorage) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  auto view = base->Narrow(0, 1, 2);
  const auto offset = std::numeric_limits<size_t>::max() - sizeof(float) + 1;
  EXPECT_THROW(Tensor(*view, offset, {1}), std::out_of_range);

  auto target = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kFLOAT32, GetDevice());
  target->Fill(7.f);
  EXPECT_THROW(target->SetData(*view, offset, true), std::out_of_range);
  EXPECT_FALSE(target->SharesStorage(*base));
  ExpectTensorFloatEqual(target, 7.f);
}

TEST_P(LayoutBoundsTest, RebindingValidatesAlignmentBeforeReplacingStorage) {
  const float source[]{1, 2, 3, 4};
  auto base = std::make_shared<Tensor>(source, std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                         DataType::kFLOAT32, GetDevice());
  target->Fill(9.f);
  EXPECT_THROW(target->SetData(*base, 1), std::out_of_range);
  ASSERT_FALSE(target->SharesStorage(*base));
  target->SetData(*base->Narrow(0, 1, 3), sizeof(float), true);
  EXPECT_EQ(target->StorageOffset(), 2);
  ExpectTensorFloatEqual(base, {1, 2, 9, 4});
}

TEST_P(LayoutBoundsTest, InvalidSliceAxisIsRecoverable) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_THROW(x->Slice(-3, 0, 1), std::out_of_range);
  EXPECT_THROW(x->Slice(2, 0, 1), std::out_of_range);
  EXPECT_TRUE(x->Slice(-2, 0, 1)->SharesStorage(*x));
}

TEST_P(LayoutBoundsTest, FlattenChecksBothAxesAndSupportsScalars) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_THROW(x->Flatten(0, 2), std::out_of_range);
  EXPECT_THROW(x->Flatten(1, 0), std::invalid_argument);
  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, GetDevice());
  auto flat = scalar->Flatten();
  EXPECT_EQ(flat->Dims(), (std::vector<int64_t>{1}));
  EXPECT_TRUE(flat->SharesStorage(*scalar));
}

TEST_P(LayoutBoundsTest, ExpansionChecksLogicalSizeAndLeadingStride) {
  auto one = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                      DataType::kFLOAT32, GetDevice());
  EXPECT_THROW(one->Expand({int64_t{1} << 62}), std::overflow_error);
  // The empty view has no last reachable element. Adding a singleton axis
  // must still check the synthesized stride before multiplying it.
  auto empty = one->Alias({2, 0}, {std::numeric_limits<int64_t>::max(), 1});
  EXPECT_THROW(empty->Expand({1, 2, 0}), std::invalid_argument);
}

INFINI_TRAIN_REGISTER_TEST(LayoutBoundsTest);
}  // namespace
}  // namespace infini_train::test
