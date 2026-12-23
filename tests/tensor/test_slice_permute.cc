#include <stdint.h>

#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class SlicePermuteTest : public test::InfiniTrainTest {
 protected:
  using Shape = std::vector<int64_t>;
  using Ptr = std::shared_ptr<Tensor>;
  static constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

  static std::vector<float> Sequence() {
    std::vector<float> values(72);
    std::iota(values.begin(), values.end(), 0.f);
    return values;
  }

  Ptr Range() { return Make(Sequence(), {3, 4, 6}); }

  static Ptr Chain(const Ptr &base) {
    return base->Slice({0, 0, -5}, {3, -1, 6}, {1, 2, 2})
        ->Narrow(-3, -2, 2)
        ->Transpose(-2, 0)
        ->Permute({-1, 0, 1});
  }

  static void CheckView(const Ptr &view, const Ptr &base, const Shape &shape,
                        const Shape &strides, int64_t offset) {
    EXPECT_TRUE(view->SharesStorageWith(*base));
    EXPECT_EQ(view->Dtype(), base->Dtype());
    EXPECT_EQ(view->GetDevice(), base->GetDevice());
    EXPECT_EQ(view->Dims(), shape);
    EXPECT_EQ(view->Strides(), strides);
    EXPECT_EQ(view->StorageOffset(), offset);
  }

  static void CheckValues(const Ptr &tensor, const std::vector<float> &values) {
    ASSERT_TRUE(tensor);
    test::ExpectTensorNear(tensor, values, 0.f);
  }

  Ptr Make(const std::vector<float> &values, const Shape &shape) {
    return std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32,
                                    GetDevice());
  }
};

TEST_P(SlicePermuteTest, EmptySliceClampsOnlyTheComposedOffset) {
  LayoutGuard guard({true, false, nullptr, true});
  auto base = Make({0, 1, 2, 3, 4, 5}, {2, 3})->RequiresGrad();
  auto empty = base->Slice({2, 1}, {2, 3}, {1, 1});
  EXPECT_EQ(empty->Dims(), (Shape{0, 2}));
  EXPECT_EQ(empty->Strides(), (Shape{3, 1}));
  EXPECT_EQ(empty->StorageOffset(), 6);
  EXPECT_TRUE(empty->SharesStorageWith(*base));
  EXPECT_TRUE(empty->IsContiguous());
  EXPECT_EQ(empty->ReadLayout().data, nullptr);
  empty->Backward(Make({}, {0, 2}));
  test::ExpectTensorFloatEqual(base->grad(), 0.f);
}

TEST_P(SlicePermuteTest, SingletonStepNeedNotFitDenseGradientStride) {
  LayoutGuard guard({true, false, nullptr, true});
  auto base = Make({0, 1, 2, 3, 4, 5}, {2, 3})->RequiresGrad();
  auto one = base->Transpose(0, 1)->Slice(0, -2, 3, kMax);
  EXPECT_EQ(one->Dims(), (Shape{1, 2}));
  EXPECT_EQ(one->Strides(), (Shape{kMax, 3}));
  one->Backward(Make({7, 9}, {1, 2}));
  test::ExpectTensorFloatEqual(base->grad(), {0, 7, 0, 0, 9, 0});
}

TEST_P(SlicePermuteTest, ChainedLayoutsAndExplicitMaterialization) {
  auto base = Range();
  auto log = std::make_shared<Feedback>(16);
  LayoutGuard guard({true, true, log, true});
  const auto before = CurrentLayoutCounts();
  auto slice = base->Slice({0, 0, -5}, {3, -1, 6}, {1, 2, 2});
  auto narrow = slice->Narrow(-3, -2, 2);
  auto transposed = narrow->Transpose(-2, 0);
  auto permuted = transposed->Permute({-1, 0, 1});
  auto tail = permuted->Slice(0, 1, 3);
  const auto after = CurrentLayoutCounts();
  EXPECT_EQ(after.copies, before.copies);
  EXPECT_EQ(after.bytes, before.bytes);
  for (const auto &record : log->records) EXPECT_TRUE(record.copies.empty());

  CheckView(slice, base, {3, 2, 3}, {24, 12, 2}, 1);
  CheckView(narrow, base, {2, 2, 3}, {24, 12, 2}, 25);
  CheckView(transposed, base, {2, 2, 3}, {12, 24, 2}, 25);
  CheckView(permuted, base, {3, 2, 2}, {2, 12, 24}, 25);
  CheckView(tail, base, {2, 2, 2}, {2, 12, 24}, 27);

  auto packed = tail->Contiguous();
  EXPECT_FALSE(packed->SharesStorageWith(*base));
  EXPECT_EQ(packed->Contiguous().get(), packed.get());
  EXPECT_EQ(CurrentLayoutCounts().copies, after.copies + 1);
  EXPECT_EQ(CurrentLayoutCounts().bytes, after.bytes + 8 * sizeof(float));
  ASSERT_FALSE(log->records.empty());
  const auto &copy = log->records.back();
  EXPECT_EQ(copy.op, "Contiguous");
  EXPECT_EQ(copy.path, LayoutPath::kMaterialize);
  ASSERT_EQ(copy.copies.size(), 1);
  EXPECT_EQ(copy.copies[0].kind, CopyKind::kGather);

  CheckValues(slice, {1, 3, 5, 13, 15, 17, 25, 27, 29, 37, 39, 41, 49, 51, 53,
                      61, 63, 65});
  CheckValues(narrow, {25, 27, 29, 37, 39, 41, 49, 51, 53, 61, 63, 65});
  CheckValues(transposed, {25, 27, 29, 49, 51, 53, 37, 39, 41, 61, 63, 65});
  CheckValues(permuted, {25, 49, 37, 61, 27, 51, 39, 63, 29, 53, 41, 65});
  CheckValues(packed, {27, 51, 39, 63, 29, 53, 41, 65});
}

TEST_P(SlicePermuteTest, WriteThroughBothWaysAndOutliveBase) {
  LayoutGuard guard({true, false, nullptr, true});
  auto base = Range();
  std::weak_ptr<Tensor> owner = base;
  auto view = Chain(base);
  ASSERT_FALSE(base->requires_grad());
  ASSERT_FALSE(view->requires_grad());
  const auto version = base->StorageVersion();
  view->CopyFrom(
      Make({-1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12}, view->Dims()));
  auto expected = Sequence();
  int value = 0;
  for (int index : {25, 49, 37, 61, 27, 51, 39, 63, 29, 53, 41, 65})
    expected[index] = --value;
  CheckValues(base, expected);
  EXPECT_EQ(base->StorageVersion(), version + 1);
  base->Narrow(0, 2, 1)->Fill(42.f);
  EXPECT_EQ(view->StorageVersion(), version + 2);
  base.reset();
  EXPECT_TRUE(owner.expired());
  CheckValues(view, {-1, 42, -3, 42, -5, 42, -7, 42, -9, 42, -11, 42});
  view->Fill(7.f);
  CheckValues(view, std::vector<float>(12, 7.f));
}

TEST_P(SlicePermuteTest, InverseCycleAndScatterWithStridedSeed) {
  auto base = Range()->RequiresGrad();
  Ptr result, seed;
  {
    LayoutGuard guard({true, false, nullptr, true});
    result = Chain(base);
    seed = Range()->Narrow(0, 0, 3)->Slice(1, 0, 4, 2)->Slice(2, 1, 6, 3);
    ASSERT_FALSE(seed->IsContiguous());
    ASSERT_EQ(seed->StorageOffset(), 1);
  }
  result->Backward(seed);
  ASSERT_TRUE(base->grad());
  EXPECT_EQ(base->grad()->Dims(), base->Dims());
  EXPECT_FALSE(base->grad()->SharesStorageWith(*base));
  EXPECT_FALSE(base->grad()->SharesStorageWith(*seed));
  std::vector<float> expected(72);
  // Output (k,i,j) reads X[1+j,2*i,1+2*k]. The seed reads S[k,2*i,1+3*j].
  for (int k = 0; k < 3; ++k)
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        expected[24 * (1 + j) + 12 * i + 1 + 2 * k] =
            24 * k + 12 * i + 1 + 3 * j;
  CheckValues(base->grad(), expected);
  CheckValues(seed, {1, 4, 13, 16, 25, 28, 37, 40, 49, 52, 61, 64});
  CheckValues(base, Sequence());
}

TEST_P(SlicePermuteTest, EmptyParentAndInteriorEmptyKeepTheirOffsets) {
  LayoutGuard guard({true, false, nullptr, true});
  auto base = Make({0, 1, 2, 3, 4, 5}, {2, 3})->RequiresGrad();
  auto empty = base->Narrow(-1, -1, 0)->Permute({1, 0});
  CheckView(empty, base, {0, 2}, {1, 3}, 2);
  const auto version = base->StorageVersion();
  empty->Detach()->Fill(1.f);
  EXPECT_EQ(base->StorageVersion(), version);
  empty->Backward(Make({}, {0, 2}));
  CheckValues(base->grad(), std::vector<float>(6, 0.f));

  auto zero = Make({}, {0, 3})->RequiresGrad();
  auto tail = zero->Narrow(1, 1, 2)->Transpose(0, 1)->Narrow(0, 2, 0);
  CheckView(tail, zero, {0, 0}, {1, 3}, 0);
  tail->Backward(Make({}, {0, 0}));
  ASSERT_TRUE(zero->grad());
  EXPECT_EQ(zero->grad()->Dims(), zero->Dims());
  EXPECT_EQ(zero->grad()->NumElements(), 0);
}

TEST_P(SlicePermuteTest, IdentityAxesAndScalarKeepDistinctGraphEdges) {
  LayoutGuard guard({true, false, nullptr, true});
  auto base = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto same = base->Transpose(-1, 1)->Permute({-2, -1});
  CheckView(same, base, {2, 2}, {2, 1}, 0);
  EXPECT_NE(same.get(), base.get());
  EXPECT_TRUE(base->is_leaf());
  same->Backward(Make({4, 3, 2, 1}, {2, 2}));
  CheckValues(base->grad(), {4, 3, 2, 1});

  auto scalar = Make({3}, {})->RequiresGrad();
  auto result = scalar->Slice(Shape{}, Shape{}, Shape{})->Permute({});
  CheckView(result, scalar, {}, {}, 0);
  result->Backward();
  CheckValues(scalar->grad(), {1});
  EXPECT_THROW(scalar->Narrow(0, 0, 0), std::out_of_range);
  EXPECT_THROW(scalar->Transpose(0, 0), std::out_of_range);
}

TEST_P(SlicePermuteTest, RejectInvalidAxesIntervalsAndOverflowBeforeWriting) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Range();
  const auto version = x->StorageVersion();
  const auto before = CurrentLayoutCounts();
  EXPECT_THROW(x->Slice({0, 0}, {1, 2}, {1, 1}), std::invalid_argument);
  EXPECT_THROW(x->Slice(0, -4, 2), std::invalid_argument);
  EXPECT_THROW(x->Slice(1, 2, -3), std::invalid_argument);
  EXPECT_THROW(x->Slice(1, 0, 5), std::invalid_argument);
  EXPECT_THROW(x->Slice({3, 0, 0}, {3, 4, 6}, {1, 0, 1}),
               std::invalid_argument);
  EXPECT_THROW(x->Slice(-1, 0, 6, -2), std::invalid_argument);
  EXPECT_THROW(x->Slice(1, 0, 4, kMax), std::overflow_error);
  EXPECT_THROW(x->Slice(-4, 0, 0), std::out_of_range);
  EXPECT_THROW(x->Narrow(3, 0, 0), std::out_of_range);
  EXPECT_THROW(x->Narrow(-1, -7, 1), std::invalid_argument);
  EXPECT_THROW(x->Narrow(0, 0, -1), std::invalid_argument);
  EXPECT_THROW(x->Narrow(0, 1, kMax), std::invalid_argument);
  EXPECT_THROW(x->Narrow(1, 4, 1), std::invalid_argument);
  EXPECT_THROW(x->Transpose(kMax, 1), std::out_of_range);
  EXPECT_THROW(x->Permute({0, 1}), std::invalid_argument);
  EXPECT_THROW(x->Permute({0, 1, -2}), std::invalid_argument);
  EXPECT_THROW(x->Permute({0, 1, 3}), std::out_of_range);
  EXPECT_THROW(x->Permute({0, -4, 1}), std::out_of_range);
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  EXPECT_EQ(x->StorageVersion(), version);
  CheckValues(x, Sequence());
}

TEST_P(SlicePermuteTest, LegacyValidatesBeforeDispatchAndKeepsCopies) {
  LayoutGuard legacy({.shared_views = false});
  auto base = Make({0, 1, 2, 3, 4, 5}, {2, 3})->RequiresGrad();
  EXPECT_THROW(base->Narrow(1, 0, 1), std::logic_error);
  EXPECT_THROW(base->Permute({1, 0}), std::logic_error);
  EXPECT_THROW(base->Transpose(-3, 0), std::out_of_range);
  EXPECT_THROW(base->Slice(1, 0, 1, 0), std::invalid_argument);
  EXPECT_THROW(base->Slice(0, 0, 1, -1), std::invalid_argument);
  EXPECT_THROW(base->Slice(-1, 0, 4), std::invalid_argument);
  auto copy = base->Slice(-1, -2, 3, kMax);
  EXPECT_FALSE(copy->SharesStorageWith(*base));
  CheckValues(copy, {1, 4});
  copy->Backward(Make({7, 8}, {2, 1}));
  CheckValues(base->grad(), {0, 7, 0, 0, 8, 0});
  auto scalar = Make({3}, {})->RequiresGrad();
  auto scalar_copy = scalar->Slice(Shape{}, Shape{}, Shape{});
  EXPECT_FALSE(scalar_copy->SharesStorageWith(*scalar));
  scalar_copy->Backward();
  CheckValues(scalar->grad(), {1});
  auto other = Make({0, 1}, {1, 2})->RequiresGrad();
  auto empty = other->Slice(1, 2, 2)->Transpose(0, 1);
  EXPECT_FALSE(empty->SharesStorageWith(*other));
  EXPECT_EQ(empty->Dims(), (Shape{0, 1}));
  empty->Backward(Make({}, {0, 1}));
  CheckValues(other->grad(), {0, 0});
}

TEST_P(SlicePermuteTest,
       ApplyNormalizesAgainstEachInputWithoutMutatingArguments) {
  LayoutGuard guard({true, false, nullptr, true});
  auto line = Make({1, 2, 3}, {3});
  auto invalid =
      std::make_shared<autograd::Slice>(Shape{-4}, Shape{2}, Shape{1});
  EXPECT_THROW(invalid->Apply({line}), std::invalid_argument);
  EXPECT_THROW(invalid->Apply({line}), std::invalid_argument);

  auto swap = std::make_shared<autograd::Transpose>(-1, 0);
  auto matrix = Make({1, 2, 3, 4}, {2, 2});
  CheckView(swap->Apply({matrix})[0], matrix, {2, 2}, {1, 2}, 0);
  auto cube = Range();
  CheckView(swap->Apply({cube})[0], cube, {6, 4, 3}, {1, 6, 24}, 0);
}

TEST_P(SlicePermuteTest, RejectUnsupportedLayoutsBeforeKernelDispatch) {
  LayoutGuard legacy({.shared_views = false});
  auto wide =
      std::make_shared<Tensor>(Shape(9, 1), DataType::kFLOAT32, GetDevice());
  auto half =
      std::make_shared<Tensor>(Shape{2, 2}, DataType::kBFLOAT16, GetDevice());
  if (IsAccelerator()) {
    EXPECT_THROW(wide->Transpose(0, 8), std::invalid_argument);
  } else {
    EXPECT_THROW(half->Slice(0, 0, 1), std::invalid_argument);
    EXPECT_THROW(half->Transpose(0, 1), std::invalid_argument);
  }
  LayoutGuard guard({true, false, nullptr, true});
  CheckView(half->Narrow(0, 0, 1), half, {1, 2}, {2, 1}, 0);
  CheckView(half->Permute({1, 0}), half, {2, 2}, {1, 2}, 0);
  auto indices = std::make_shared<Tensor>(Shape{2, 2}, DataType::kINT64,
                                          GetDevice(), true);
  EXPECT_THROW(indices->Narrow(0, 0, 1), std::invalid_argument);
  EXPECT_THROW(indices->Permute({1, 0}), std::invalid_argument);
  if (IsAccelerator()) {
    EXPECT_THROW(wide->Permute({0, 1, 2, 3, 4, 5, 6, 7, 8}),
                 std::invalid_argument);
    EXPECT_THROW(wide->Slice(0, 0, 1), std::invalid_argument);
  }
}

TEST_P(SlicePermuteTest, NestedPartitionsPreserveFlattenedParity) {
  for (bool reshape : {false, true}) {
    auto log = std::make_shared<Feedback>(128);
    LayoutGuard guard({true, false, log, true});
    auto leaf = Make({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4})->RequiresGrad();
    auto parent = leaf->View({1, 2, 4});
    // Each singleton column spans two different rows of the projection.
    auto branch = [&](int offset, float weight) {
      auto column = parent->Slice(-1, offset, offset + 1);
      auto head =
          reshape ? column->Reshape({1, 1, 1, 2}) : column->View({1, 1, 1, 2});
      auto even = head->Slice(-1, 0, 2, 2);
      auto odd = head->Slice(-1, 1, 2, 2);
      return even->Add(even)->Add(odd->Mul(weight));
    };
    auto q = branch(0, 3);
    auto k = branch(1, 4);
    auto v = parent->Slice(-1, 2, 4)->Mul(5.f)->View({1, 1, 1, 1, 4})->Sum(-1);
    q->Add(k)->Add(v)->Backward(Make({1}, {1, 1, 1, 1}));
    CheckValues(leaf->grad(), {2, 2, 5, 5, 3, 4, 5, 5});
    int fused = 0;
    for (const auto &record : log->records) {
      if (record.kernel != "QkvMerge") continue;
      ++fused;
      EXPECT_TRUE(record.backward);
      EXPECT_EQ(record.copies.size(), 5u);
      for (const auto &copy : record.copies)
        EXPECT_EQ(copy.kind, CopyKind::kScatter);
    }
    EXPECT_EQ(log->dropped, 0u);
    EXPECT_EQ(fused, !reshape && GetDevice().IsCUDA() ? 1 : 0);
  }
}

TEST_P(SlicePermuteTest, OverlapAndHoleDoNotFormAPartition) {
  auto log = std::make_shared<Feedback>(64);
  LayoutGuard guard({true, false, log, true});
  auto leaf = Make({1, 2, 3, 4}, {4})->RequiresGrad();
  auto parent = leaf->View({1, 4});
  auto left = parent->Slice(-1, 0, 2);
  auto right = parent->Slice(-1, 1, 3);
  left->Mul(2.f)->Add(right->Mul(3.f))->Backward(Make({1, -2}, {1, 2}));
  CheckValues(leaf->grad(), {2, -1, -6, 0});
  for (const auto &record : log->records)
    EXPECT_NE(record.kernel, "SliceMerge");
}

// Reuse an already consumed sibling before its inverse is replayed. A
// hook would disable merging, so trigger reentry from a normal backward.
namespace {
class ReuseSlice final : public autograd::Function {
 public:
  using Ptr = std::shared_ptr<Tensor>;
  ReuseSlice(const Ptr &first, const Ptr &nested)
      : Function("ReuseSlice", StrideSupport::kSharedViews),
        first_(first),
        nested_(nested) {}
  std::vector<Ptr> Forward(const std::vector<Ptr> &inputs) override {
    return {inputs[0]->Detach()};
  }
  std::vector<Ptr> Backward(const std::vector<Ptr> &seeds) override {
    auto other = std::make_shared<Tensor>(
        std::vector<int64_t>{1, 8}, DataType::kFLOAT32, seeds[0]->GetDevice());
    other->Fill(1.f);
    {
      LayoutGuard legacy({true, false, nullptr, false});
      first_->grad_fn()->Apply({other});
    }
    nested_->Backward(seeds[0]);
    return seeds;
  }

 private:
  Ptr first_;
  Ptr nested_;
};
}  // namespace

TEST_P(SlicePermuteTest, ReentryReplaysOriginalSliceAfterReuse) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Make({0, 0, 0, 0}, {4})->RequiresGrad();
  auto parent = x->View({1, 4});
  auto even = parent->Slice(-1, 0, 4, 2);
  auto odd = parent->Slice(-1, 1, 4, 2);
  auto other = Make({1, 1}, {1, 2})->RequiresGrad();
  auto right =
      std::make_shared<ReuseSlice>(even, other->Add(other))->Apply({odd})[0];
  even->Mul(3.f)->Add(right)->Backward(Make({1, 2}, {1, 2}));
  CheckValues(x->grad(), {3, 1, 6, 2});
  CheckValues(other->grad(), {2, 4});
}

INFINI_TRAIN_REGISTER_TEST(SlicePermuteTest);
}  // namespace infini_train
