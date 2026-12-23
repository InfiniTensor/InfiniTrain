#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/view_mode.h"

#include "tests/common/test_utils.h"
#include "tests/view/view_test_utils.h"

using namespace infini_train;
using infini_train::test::MakeTensor;

class TensorLayoutTest : public infini_train::test::InfiniTrainTest {};

using Shape = std::vector<int64_t>;

TEST_P(TensorLayoutTest, ContiguousStridesFollowRowMajorOrder) {
  EXPECT_EQ(layout::ContiguousStrides({2, 3, 4}), (Shape{12, 4, 1}));
  EXPECT_EQ(layout::ContiguousStrides({}), (Shape{}));
  EXPECT_EQ(layout::ContiguousStrides({5}), (Shape{1}));
  EXPECT_EQ(layout::ContiguousStrides({2, 0, 3}), (Shape{3, 3, 1}));
}

TEST_P(TensorLayoutTest, IsContiguousUsesPyTorchRules) {
  EXPECT_TRUE(layout::IsContiguous({2, 3, 4}, {12, 4, 1}));
  EXPECT_FALSE(layout::IsContiguous({3, 2}, {1, 3}));  // transposed
  // Size-1 dimensions may carry any stride.
  EXPECT_TRUE(layout::IsContiguous({2, 1, 4}, {4, 99, 1}));
  // Zero-element tensors are contiguous.
  EXPECT_TRUE(layout::IsContiguous({2, 0, 4}, {7, 5, 3}));
  // Sliced rows (step 2) are not contiguous.
  EXPECT_FALSE(layout::IsContiguous({2, 6}, {12, 1}));
}

TEST_P(TensorLayoutTest, DenseAndOverlapClassification) {
  EXPECT_TRUE(layout::IsNonOverlappingAndDense({3, 2}, {1, 3}));
  EXPECT_FALSE(layout::IsNonOverlappingAndDense({2, 6}, {12, 1}));
  EXPECT_TRUE(layout::HasInternalOverlap({2, 3}, {0, 1}));  // expanded
  EXPECT_FALSE(layout::HasInternalOverlap({2, 6}, {12, 1}));
  EXPECT_FALSE(layout::HasInternalOverlap({3, 2}, {1, 3}));
  EXPECT_EQ(layout::StorageSpan({2, 6}, {12, 1}), 18);
  EXPECT_EQ(layout::StorageSpan({2, 0}, {12, 1}), 0);
}

TEST_P(TensorLayoutTest, ComputeViewStridesMatchesPyTorch) {
  // Contiguous input: any reshape is a view.
  auto s = layout::ComputeViewStrides({2, 3, 4}, {12, 4, 1}, {6, 4});
  ASSERT_TRUE(s.has_value());
  EXPECT_EQ(*s, (Shape{4, 1}));
  // Transposed [3,2] (strides [1,3]) cannot be flattened without a copy.
  EXPECT_FALSE(layout::ComputeViewStrides({3, 2}, {1, 3}, {6}).has_value());
  // Row-sliced [2,6] (strides [12,1]) can split the inner dim...
  s = layout::ComputeViewStrides({2, 6}, {12, 1}, {2, 2, 3});
  ASSERT_TRUE(s.has_value());
  EXPECT_EQ(*s, (Shape{12, 3, 1}));
  // ...but cannot merge the two rows.
  EXPECT_FALSE(layout::ComputeViewStrides({2, 6}, {12, 1}, {12}).has_value());
  // Inserting size-1 dims always works.
  s = layout::ComputeViewStrides({3, 2}, {1, 3}, {3, 1, 2});
  ASSERT_TRUE(s.has_value());
  EXPECT_EQ((*s)[0], 1);
  EXPECT_EQ((*s)[2], 3);
}

TEST_P(TensorLayoutTest, InferSizeResolvesMinusOne) {
  EXPECT_EQ(layout::InferSize({-1, 4}, 24), (Shape{6, 4}));
  EXPECT_EQ(layout::InferSize({2, 3, 4}, 24), (Shape{2, 3, 4}));
}

TEST_P(TensorLayoutTest, NormalizeSliceMatchesPythonSemantics) {
  auto r = layout::NormalizeSlice(7, -5, -1, 2);  // [-5:-1:2] -> {2, 4}
  EXPECT_EQ(r.start, 2);
  EXPECT_EQ(r.length, 2);
  r = layout::NormalizeSlice(7, -100, 100, 3);  // -> {0, 3, 6}
  EXPECT_EQ(r.start, 0);
  EXPECT_EQ(r.length, 3);
  r = layout::NormalizeSlice(7, 5, 2, 2);  // empty
  EXPECT_EQ(r.length, 0);
  EXPECT_EQ(r.start, 5);
  r = layout::NormalizeSlice(7, 1, std::numeric_limits<int64_t>::max(), 1);
  EXPECT_EQ(r.start, 1);
  EXPECT_EQ(r.length, 6);
}

TEST_P(TensorLayoutTest, CoalesceDimsMergesCompatibleRuns) {
  // Contiguous [2,3,4] copy collapses to one run of 24.
  auto c = layout::CoalesceDims({2, 3, 4}, {{12, 4, 1}, {12, 4, 1}});
  EXPECT_EQ(c.sizes, (Shape{24}));
  // A row-sliced source keeps two runs of 6.
  c = layout::CoalesceDims({2, 6}, {{6, 1}, {12, 1}});
  EXPECT_EQ(c.sizes, (Shape{2, 6}));
  EXPECT_EQ(c.strides[1], (Shape{12, 1}));
}

TEST_P(TensorLayoutTest, SlicePermutePlanForTransposedSlice) {
  // Transposed [4,6] -> [6,4] (strides [1,6]), then rows 1..4 step 2.
  auto plan = layout::PlanSlicePermute({2, 4}, {2, 6}, 1, 24);
  ASSERT_TRUE(plan.has_value());
  EXPECT_EQ(plan->perm, (Shape{1, 0}));
  EXPECT_EQ(plan->base_sizes, (Shape{4, 6}));
  EXPECT_EQ(plan->starts, (Shape{0, 1}));
  EXPECT_EQ(plan->steps, (Shape{1, 2}));
  EXPECT_FALSE(plan->identity_slice);
  const auto swaps = layout::PermutationToTransposes(plan->perm);
  ASSERT_EQ(swaps.size(), 1u);
  EXPECT_EQ(swaps[0], (std::pair<int64_t, int64_t>{0, 1}));
  // Broadcast strides cannot be decomposed.
  EXPECT_FALSE(layout::PlanSlicePermute({2, 3}, {0, 1}, 0, 3).has_value());
}

TEST_P(TensorLayoutTest, NewTensorsCarryContiguousMetadata) {
  auto t =
      std::make_shared<Tensor>(Shape{2, 3, 4}, DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(t->Strides(), (Shape{12, 4, 1}));
  EXPECT_EQ(t->StorageOffset(), 0);
  EXPECT_TRUE(t->IsContiguous());
  EXPECT_FALSE(t->IsView());
  EXPECT_EQ(t->StorageNbytes(), 24 * sizeof(float));

  // Legacy byte-offset alias constructor: contiguous sub-block.
  auto sub = std::make_shared<Tensor>(*t, 4 * sizeof(float), Shape{5});
  EXPECT_EQ(sub->StorageOffset(), 4);
  EXPECT_EQ(sub->Strides(), (Shape{1}));
  EXPECT_TRUE(sub->IsView());
  EXPECT_TRUE(sub->SharesStorage(*t));
  EXPECT_EQ(static_cast<const char *>(sub->DataPtr()),
            static_cast<const char *>(t->DataPtr()) + 4 * sizeof(float));
}

TEST_P(TensorLayoutTest, AsStridedInternalAliasesStorage) {
  auto t = MakeTensor(infini_train::test::Iota(12), {3, 4}, GetDevice());
  auto v = t->AsStridedInternal({4, 3}, {1, 4}, 0);
  EXPECT_TRUE(v->SharesStorage(*t));
  EXPECT_FALSE(v->IsContiguous());
  EXPECT_EQ(v->DataPtr(), t->DataPtr());
  infini_train::test::ExpectValues(v, {0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11});
}

TEST_P(TensorLayoutTest, DetachPreservesGeometry) {
  auto t = MakeTensor(infini_train::test::Iota(6), {2, 3}, GetDevice());
  auto v = t->AsStridedInternal({3, 2}, {1, 3}, 0);
  auto d = v->Detach();
  EXPECT_EQ(d->Strides(), v->Strides());
  EXPECT_EQ(d->StorageOffset(), v->StorageOffset());
  EXPECT_TRUE(d->SharesStorage(*t));
  EXPECT_FALSE(d->requires_grad());
}

TEST_P(TensorLayoutTest, ViewModeGuardRestoresPreviousMode) {
  const ViewMode before = GetViewMode();
  {
    ViewModeGuard guard(ViewMode::kStrided);
    EXPECT_TRUE(IsStridedViewMode());
    {
      ViewModeGuard inner(ViewMode::kLegacy);
      EXPECT_FALSE(IsStridedViewMode());
    }
    EXPECT_TRUE(IsStridedViewMode());
  }
  EXPECT_EQ(GetViewMode(), before);
}

TEST_P(TensorLayoutTest, AsStridedInternalRejectsOutOfBoundsViews) {
  ONLY_CPU();
  auto t = std::make_shared<Tensor>(Shape{4}, DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH(t->AsStridedInternal({3}, {2}, 0), "exceeds storage bounds");
  // Overflow guard: offset = (1<<62)-1 must not wrap byte-size check.
  EXPECT_DEATH(t->AsStridedInternal({1}, {1}, (int64_t{1} << 62) - 1),
               "exceeds storage bounds");
  // Empty views must still reject offsets beyond storage capacity.
  EXPECT_DEATH(t->AsStridedInternal({0}, {1}, 5), "exceeds storage bounds");
  // SetData must reject unaligned byte offsets even when preserve_data=false.
  auto p = std::make_shared<Tensor>(Shape{1}, DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH(p->SetData(*t, 1, /*preserve_data=*/false),
               "multiple of the element size");
}

TEST_P(TensorLayoutTest, ExpandedLogicalBytesCannotWrapDuringRebind) {
  ONLY_CPU();
  auto one = MakeTensor({1}, {1}, GetDevice());
  auto huge = one->Expand({(int64_t{1} << 62) + 1});
  EXPECT_EQ(huge->StorageNbytes(), sizeof(float));
  EXPECT_DEATH(huge->SizeInBytes(), "logical byte size overflow");
  EXPECT_DEATH(huge->SetData(*one, 0, false), "logical byte size overflow");
  auto two = one->Expand({2});
  EXPECT_DEATH(two->SetData(*one, 0, false), "exceeds source extent");
}

TEST_P(TensorLayoutTest, FlattenChecksProductEvenWhenOuterAxisIsEmpty) {
  ONLY_CPU();
  auto one = MakeTensor({1}, {1}, GetDevice());
  auto empty = one->Expand({0, int64_t{1} << 62, 4});
  ASSERT_EQ(empty->NumElements(), 0u);
  EXPECT_DEATH(empty->Flatten(1, 2), "Flatten dimension product overflow");
}

INFINI_TRAIN_REGISTER_TEST(TensorLayoutTest);
