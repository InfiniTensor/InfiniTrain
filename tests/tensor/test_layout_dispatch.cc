#include <stddef.h>
#include <stdint.h>

#include <array>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"
#include "tests/common/test_utils.h"

namespace infini_train {
class LayoutDispatchTest : public test::InfiniTrainTest {
 protected:
  using Shape = std::vector<int64_t>;
  using Ptr = std::shared_ptr<Tensor>;

  Ptr Make(const std::vector<float> &values, const Shape &dims) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }

  static Ptr Alias(const Ptr &base, const Shape &dims, const Shape &strides,
                   int64_t offset) {
    return base->MakeAlias(dims, strides, offset);
  }

  Ptr Transposed() {
    return Alias(Make({0, 1, 2, 3, 4, 5, 6, 7, 8}, {3, 3}), {3, 2}, {1, 3}, 3);
  }
};

TEST_P(LayoutDispatchTest, MultiplyBothGradientsWithStridedSeed) {
  for (bool legacy : {false, true}) {
    auto a = Transposed()->RequiresGrad();
    auto b = Make({1, 2, 3, 4, 5, 6}, {3, 2})->RequiresGrad();
    auto log = std::make_shared<Feedback>(8);
    Ptr product;
    {
      LayoutGuard guard({true, legacy, log, false});
      product = a->Mul(b);
    }
    // Backward must retain the policy and receiver of this forward.
    product->Backward(Transposed());
    test::ExpectTensorFloatEqual(product, {3, 12, 12, 28, 25, 48});
    test::ExpectTensorFloatEqual(a->grad(), {3, 12, 12, 28, 25, 48});
    test::ExpectTensorFloatEqual(b->grad(), {9, 36, 16, 49, 25, 64});
    EXPECT_FALSE(a->HasExternalWriter());
    EXPECT_FALSE(b->HasExternalWriter());
    EXPECT_EQ(a->StorageVersion(), 0);
    ASSERT_GE(log->records.size(), 2);
    const auto &fwd = log->records.front();
    const auto &bwd = log->records.back();
    const bool direct = !legacy && !IsAccelerator();
    const auto path = legacy   ? LayoutPath::kLegacy
                      : direct ? LayoutPath::kDirect
                               : LayoutPath::kMaterialize;
    for (auto *r : {&fwd, &bwd}) {
      EXPECT_EQ(r->op, "Mul");
      EXPECT_EQ(r->device, GetDevice());
      EXPECT_EQ(r->force_legacy, legacy);
      EXPECT_EQ(r->path, path);
      EXPECT_EQ(r->supports_layout, direct);
      EXPECT_EQ(r->reason, legacy   ? "forced_legacy"
                           : direct ? "stride_supported"
                                    : "layout_unsupported");
      EXPECT_EQ(r->status, IsAccelerator() ? LayoutStatus::kSubmitted
                                           : LayoutStatus::kCompleted);
      ASSERT_GE(r->arguments.size(), 3);
      const auto &x = r->arguments.front();
      EXPECT_EQ(x.role, LayoutRole::kRead);
      EXPECT_EQ(x.dtype, DataType::kFLOAT32);
      EXPECT_EQ(x.sizes, (Shape{3, 2}));
      EXPECT_EQ(x.strides, (Shape{1, 3}));
      EXPECT_EQ(x.offset, 3);
      EXPECT_FALSE(x.contiguous);
      EXPECT_FALSE(x.overlapping);
      EXPECT_EQ(x.storage, fwd.arguments.front().storage);
      EXPECT_EQ(r->arguments.back().role, LayoutRole::kWrite);
      EXPECT_TRUE(r->arguments.back().contiguous);
      EXPECT_NE(x.storage, r->arguments.back().storage);
      for (const auto &copy : r->copies) {
        EXPECT_EQ(copy.kind, CopyKind::kGather);
        EXPECT_EQ(copy.bytes, 24);
      }
    }
    EXPECT_FALSE(fwd.backward);
    EXPECT_TRUE(bwd.backward);
    EXPECT_EQ(fwd.kernel, direct ? "StridedMulForward" : "MulForward");
    EXPECT_EQ(bwd.kernel, direct ? "StridedMulBackward" : "MulBackward");
    ASSERT_EQ(fwd.copies.size(), direct ? 0 : 1);
    ASSERT_EQ(bwd.copies.size(), direct ? 0 : 2);
    if (!direct) {
      EXPECT_EQ(fwd.copies[0].argument, 0);
      EXPECT_EQ(bwd.copies[1].argument, 2);
    }
    for (const auto &r : log->records) {
      if (r.op == "Fill") EXPECT_EQ(r.parent, bwd.id);
    }
  }
}

TEST_P(LayoutDispatchTest, LinearCastPacksSourceOnce) {
  auto x = Transposed();
  auto log = std::make_shared<Feedback>(2);
  Tensor converted;
  {
    LayoutGuard guard({true, true, log});
    converted = x->To(DataType::kINT64);
    EXPECT_TRUE(x->To(x->Dtype()).SharesStorageWith(*x));
  }
  ASSERT_EQ(log->records.size(), 1);
  const auto &event = log->records.front();
  EXPECT_EQ(event.op, "Cast");
  EXPECT_EQ(event.path, LayoutPath::kLegacy);
  EXPECT_EQ(event.kernel, "Cast");
  EXPECT_EQ(event.reason, "forced_legacy");
  ASSERT_EQ(event.copies.size(), 1);
  EXPECT_EQ(event.copies[0].kind, CopyKind::kGather);
  EXPECT_EQ(event.copies[0].bytes, 24);
  ASSERT_EQ(event.arguments.size(), 2);
  EXPECT_EQ(event.arguments[1].dtype, DataType::kINT64);
  EXPECT_FALSE(converted.SharesStorageWith(*x));
  const auto cpu = converted.To(Device());
  auto data = static_cast<const int64_t *>(cpu.DataPtr());
  EXPECT_EQ(Shape(data, data + 6), (Shape{3, 6, 4, 7, 5, 8}));
}

TEST_P(LayoutDispatchTest, ContiguousUsesOriginalKernelWithoutPacking) {
  auto a = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto b = Make({5, 6, 7, 8}, {2, 2});
  auto log = std::make_shared<Feedback>(8);
  auto seed = Make({4, 3, 2, 1}, {2, 2});
  Ptr output;
  {
    LayoutGuard guard({true, false, log, false});
    output = a->Mul(b);
    output->Backward(seed);
  }
  test::ExpectTensorFloatEqual(output, {5, 12, 21, 32});
  test::ExpectTensorFloatEqual(a->grad(), {20, 18, 14, 8});
  ASSERT_GE(log->records.size(), 2);
  EXPECT_EQ(log->records.front().kernel, "MulForward");
  EXPECT_EQ(log->records.back().kernel, "MulBackward");
  for (const auto &r : log->records) {
    EXPECT_EQ(r.path, LayoutPath::kDirect);
    EXPECT_TRUE(r.copies.empty());
  }
}

TEST_P(LayoutDispatchTest, AliasedInputsAndBroadcastSeedUseDistinctOffsets) {
  LayoutGuard legacy({.shared_views = false});
  auto base = Make({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {3, 4});
  auto a = Alias(base, {2, 2}, {1, 4}, 6)->RequiresGrad();
  auto b = Alias(base, {2, 2}, {4, 1}, 1)->RequiresGrad();
  auto dy = Alias(base, {2, 2}, {0, 1}, 3);
  auto output = a->Mul(b);
  output->Backward(dy);
  test::ExpectTensorFloatEqual(output, {6, 20, 35, 66});
  test::ExpectTensorFloatEqual(a->grad(), {3, 8, 15, 24});
  test::ExpectTensorFloatEqual(b->grad(), {18, 40, 21, 44});
  EXPECT_EQ(base->StorageVersion(), 0);
}

TEST_P(LayoutDispatchTest, PreserveTargetAndPadding) {
  auto base = Make({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {10});
  auto dst = Alias(base, {2, 3}, {5, 1}, 1);
  dst->Fill(42.0f);
  test::ExpectTensorFloatEqual(base, {0, 42, 42, 42, 4, 5, 42, 42, 42, 9});
  EXPECT_EQ(base->StorageVersion(), 1);
  dst->CopyFrom(Make({6, 5, 4, 3, 2, 1}, {2, 3}));
  test::ExpectTensorFloatEqual(base, {0, 6, 5, 4, 4, 5, 3, 2, 1, 9});
  EXPECT_EQ(base->StorageVersion(), 2);
  EXPECT_TRUE(dst->SharesStorageWith(*base));
  EXPECT_EQ(dst->StorageOffset(), 1);
  EXPECT_EQ(dst->Strides(), (Shape{5, 1}));
}

TEST_P(LayoutDispatchTest, AccumulateIntoStridedGrad) {
  auto base = Make({0, 1, 2, 3, 4, 5, 6, 7}, {8});
  auto grad = Alias(base, {4}, {2}, 1);
  auto leaf = Make({1, 2, 3, 4}, {4})->RequiresGrad();
  leaf->set_grad(grad);
  auto log = std::make_shared<Feedback>(4);
  {
    LayoutGuard guard({true, false, log});
    leaf->Backward(Make({4, 5, 6, 7}, {4}));
  }
  ASSERT_FALSE(log->records.empty());
  const auto &r = log->records.back();
  EXPECT_EQ(r.op, "AccumulateGrad");
  EXPECT_EQ(r.path, LayoutPath::kMaterialize);
  ASSERT_EQ(r.arguments.size(), 2);
  EXPECT_EQ(r.arguments[1].role, LayoutRole::kReadWrite);
  ASSERT_EQ(r.copies.size(), 2);
  EXPECT_EQ(r.copies[0].kind, CopyKind::kGather);
  EXPECT_EQ(r.copies[1].kind, CopyKind::kScatter);
  for (const auto &copy : r.copies) {
    EXPECT_EQ(copy.argument, 1);
    EXPECT_EQ(copy.bytes, 16);
  }
  EXPECT_EQ(leaf->grad().get(), grad.get());
  test::ExpectTensorFloatEqual(base, {0, 5, 2, 8, 4, 11, 6, 14});
  EXPECT_EQ(base->StorageVersion(), 1);
}

TEST_P(LayoutDispatchTest, LegacyFillScattersAndCopyWritesLogicalOrder) {
  auto base = Make(std::vector<float>(24, 0), {4, 6});
  auto target = Alias(base, {3, 2}, {2, 6}, 7);
  auto original = target->Detach();
  auto log = std::make_shared<Feedback>(2);
  {
    LayoutGuard guard({true, true, log});
    target->Fill(7.0f);
  }
  test::ExpectTensorFloatEqual(base, {0, 0, 0, 0, 0, 0, 0, 7, 0, 7, 0, 7,
                                      0, 7, 0, 7, 0, 7, 0, 0, 0, 0, 0, 0});
  {
    LayoutGuard guard({true, false, log});
    target->CopyFrom(Make({1, 2, 3, 4, 5, 6}, {3, 2}));
  }
  test::ExpectTensorFloatEqual(base, {0, 0, 0, 0, 0, 0, 0, 1, 0, 3, 0, 5,
                                      0, 2, 0, 4, 0, 6, 0, 0, 0, 0, 0, 0});
  EXPECT_EQ(target->Strides(), original->Strides());
  EXPECT_EQ(target->StorageOffset(), 7);
  EXPECT_TRUE(target->SharesStorageWith(*original));
  EXPECT_EQ(base->StorageVersion(), 2);
  ASSERT_EQ(log->records.size(), 2);
  const auto &fill = log->records.front();
  const auto &copy = log->records.back();
  EXPECT_EQ(fill.kernel, "Fill");
  EXPECT_EQ(fill.path, LayoutPath::kLegacy);
  EXPECT_EQ(fill.reason, "forced_legacy");
  EXPECT_EQ(copy.op, "CopyFrom");
  EXPECT_EQ(copy.path, LayoutPath::kMaterialize);
  for (const auto &r : log->records) {
    ASSERT_EQ(r.copies.size(), 1);
    EXPECT_EQ(r.copies[0].kind, CopyKind::kScatter);
    EXPECT_EQ(r.copies[0].bytes, 24);
    ASSERT_FALSE(r.arguments.empty());
    EXPECT_EQ(r.arguments.back().role, LayoutRole::kWrite);
    EXPECT_EQ(r.arguments.back().storage, fill.arguments.back().storage);
  }
}

TEST_P(LayoutDispatchTest, RejectOverlappingWritesBeforeAnyChange) {
  auto base = Make({2, -1}, {1, 2});
  auto target = Alias(base, {3, 2}, {0, 1}, 0);
  auto log = std::make_shared<Feedback>(4);
  {
    LayoutGuard guard({true, true, log});
    EXPECT_THROW(target->Fill(7.0f), std::logic_error);
    EXPECT_THROW(target->CopyFrom(Transposed()), std::logic_error);
    auto leaf = Make({1, 2, 3, 4, 5, 6}, {3, 2})->RequiresGrad();
    EXPECT_THROW(leaf->set_grad(target), std::logic_error);
    EXPECT_FALSE(leaf->grad());
    EXPECT_THROW(AccumulateGradient(Transposed(), 1.0f, target),
                 std::logic_error);
  }
  ASSERT_EQ(log->records.size(), 3);
  for (const auto &r : log->records) {
    EXPECT_EQ(r.path, LayoutPath::kReject);
    EXPECT_EQ(r.reason, "overlapping_write");
    EXPECT_EQ(r.status, LayoutStatus::kRejected);
    EXPECT_TRUE(r.copies.empty());
    ASSERT_FALSE(r.arguments.empty());
    EXPECT_TRUE(r.arguments.back().overlapping);
  }
  EXPECT_EQ(base->StorageVersion(), 0);
  test::ExpectTensorFloatEqual(base, {2, -1});
}

TEST_P(LayoutDispatchTest, DisabledDiagnosticsRetainGuardsAndSummaryIsBounded) {
  auto a = Transposed();
  auto b = Make({1, 2, 3, 4, 5, 6}, {3, 2});
  auto overlap = Alias(b, {3, 2}, {0, 1}, 0);
  auto log = std::make_shared<Feedback>(1);
  const auto before = CurrentLayoutCounts();
  Ptr out;
  {
    LayoutGuard disabled({false, true, log});
    out = a->Mul(b);
    EXPECT_THROW(overlap->Fill(0.0f), std::logic_error);
  }
  EXPECT_TRUE(log->records.empty());
  EXPECT_EQ(before.calls, CurrentLayoutCounts().calls);
  EXPECT_EQ(before.bytes, CurrentLayoutCounts().bytes);
  EXPECT_EQ(b->StorageVersion(), 0);
  test::ExpectTensorFloatEqual(out, {3, 12, 12, 28, 25, 48});
  const auto summary = CurrentLayoutCounts();
  b->Fill(1.0f);
  EXPECT_EQ(
      CurrentLayoutCounts().calls[static_cast<size_t>(LayoutPath::kDirect)],
      summary.calls[static_cast<size_t>(LayoutPath::kDirect)] + 1);
  {
    LayoutGuard enabled({true, false, log});
    b->Fill(2.0f);
    b->Fill(3.0f);
  }
  EXPECT_EQ(log->records.size(), 1);
  EXPECT_EQ(log->dropped, 1);
  test::ExpectTensorFloatEqual(b, 3.0f);
}

TEST_P(LayoutDispatchTest, IntersectingCopyTakesOneSnapshot) {
  auto base = Make({1, 2, 3, 4, 5, 6}, {6});
  auto src = Alias(base, {3}, {1}, 0);
  auto dst = Alias(base, {3}, {2}, 1);
  auto log = std::make_shared<Feedback>(1);
  {
    LayoutGuard guard({true, false, log});
    dst->CopyFrom(src);
  }
  test::ExpectTensorFloatEqual(base, {1, 1, 3, 2, 5, 3});
  EXPECT_EQ(base->StorageVersion(), 1);
  ASSERT_EQ(log->records.size(), 1);
  const auto &r = log->records[0];
  ASSERT_EQ(r.copies.size(), 2);
  EXPECT_EQ(r.copies[0].kind, CopyKind::kSnapshot);
  EXPECT_EQ(r.copies[1].kind, CopyKind::kScatter);
  EXPECT_EQ(r.copies[0].bytes, 12);
  EXPECT_EQ(r.copies[1].bytes, 12);
}

TEST_P(LayoutDispatchTest, InvalidInputsAndStaleSavedAliasFailClosed) {
  auto view = Transposed()->RequiresGrad();
  auto other = Make({1, 2, 3, 4, 5, 6}, {3, 2});
  auto log = std::make_shared<Feedback>(8);
  {
    LayoutGuard guard({true, true, log, false});
    EXPECT_THROW(view->Mul(Make({1, 2, 3}, {3})), std::logic_error);
    EXPECT_THROW(view->DataPtr(), std::logic_error);
    ASSERT_EQ(log->records.size(), 2);
    EXPECT_EQ(log->records.back().reason, "unknown_consumer");
    auto product = view->Mul(other);
    EXPECT_THROW(view->Fill(9.0f), std::logic_error);
    EXPECT_EQ(view->StorageVersion(), 0);
    view->Detach()->Fill(8.0f);
    EXPECT_THROW(product->Backward(Transposed()), std::logic_error);
  }
  EXPECT_FALSE(view->grad());
  ASSERT_FALSE(log->records.empty());
  EXPECT_EQ(log->records.back().path, LayoutPath::kReject);
  EXPECT_EQ(log->records.back().reason, "version_mismatch");
}

TEST_P(LayoutDispatchTest, GradMustNotOverlapParameter) {
  auto parameter = Transposed()->RequiresGrad();
  EXPECT_THROW(parameter->set_grad(parameter->Detach()), std::logic_error);
  EXPECT_FALSE(parameter->grad());
}

TEST_P(LayoutDispatchTest, EmptyCastDoesNotCopyOrLaunch) {
  auto empty = Make({}, {2, 0});
  auto converted = empty->To(DataType::kINT64);
  EXPECT_EQ(converted.Dtype(), DataType::kINT64);
  EXPECT_EQ(converted.NumElements(), 0);
  EXPECT_EQ(converted.Dims(), empty->Dims());
}

TEST_P(LayoutDispatchTest, SavedDenseInputSharesWriteVersion) {
  auto a = Make({2, 3}, {2})->RequiresGrad();
  auto product = a->Mul(a);
  a->Detach()->Fill(9.0f);
  EXPECT_THROW(product->Backward(Make({1, 1}, {2})), std::logic_error);
  EXPECT_FALSE(a->grad());
}

TEST_P(LayoutDispatchTest, EscapedWriteAddressBlocksStridedSave) {
  auto a = Transposed()->RequiresGrad();
  auto b = Make({1, 2, 3, 4, 5, 6}, {3, 2});
  ASSERT_NE(b->DataPtr(), nullptr);
  EXPECT_THROW(a->Mul(b), std::logic_error);
}

TEST_P(LayoutDispatchTest, UnknownConsumerCannotTreatHolesAsDense) {
  auto view = Transposed();
  auto log = std::make_shared<Feedback>(1);
  {
    LayoutGuard guard({true, false, log, false});
    EXPECT_THROW(view->Mul(2.0f), std::logic_error);
  }
  ASSERT_EQ(log->records.size(), 1);
  EXPECT_EQ(log->records[0].path, LayoutPath::kReject);
  EXPECT_EQ(log->records[0].reason, "unknown_consumer");
  EXPECT_EQ(view->StorageVersion(), 0);
}

TEST_P(LayoutDispatchTest, ReadWriteAliasRejectedBeforeCommit) {
  auto base = Make({1, 2, 3, 4, 5, 6}, {6});
  auto source = Alias(base, {3}, {1}, 0);
  auto target = Alias(base, {3}, {2}, 1);
  auto log = std::make_shared<Feedback>(1);
  {
    LayoutGuard guard({true, false, log});
    EXPECT_THROW(AccumulateGradient(source, 1.0f, target), std::logic_error);
  }
  ASSERT_EQ(log->records.size(), 1);
  EXPECT_EQ(log->records.front().reason, "aliased_update");
  EXPECT_TRUE(log->records.front().copies.empty());
  test::ExpectTensorFloatEqual(base, {1, 2, 3, 4, 5, 6});
  EXPECT_EQ(base->StorageVersion(), 0);
}

TEST_P(LayoutDispatchTest, ExplicitPackAndBroadcastCopyCountEachTransfer) {
  auto source = Alias(Make({1, 2}, {2}), {3, 2}, {0, 1}, 0);
  auto dst = Transposed();
  auto log = std::make_shared<Feedback>(2);
  Ptr packed;
  {
    LayoutGuard guard({true, false, log});
    packed = source->Contiguous();
    dst->CopyFrom(source);
  }
  ASSERT_EQ(log->records.size(), 2);
  const auto &pack = log->records.front();
  EXPECT_EQ(pack.path, LayoutPath::kMaterialize);
  EXPECT_EQ(pack.reason, "explicit_request");
  ASSERT_EQ(pack.copies.size(), 1);
  EXPECT_EQ(pack.copies[0].bytes, 24);
  const auto &copy = log->records.back();
  ASSERT_EQ(copy.copies.size(), 2);
  EXPECT_EQ(copy.copies[0].kind, CopyKind::kGather);
  EXPECT_EQ(copy.copies[1].kind, CopyKind::kScatter);
  test::ExpectTensorFloatEqual(packed, {1, 2, 1, 2, 1, 2});
  test::ExpectTensorFloatEqual(dst, {1, 2, 1, 2, 1, 2});
  EXPECT_EQ(source->StorageVersion(), 0);
  EXPECT_EQ(dst->StorageVersion(), 1);
}

TEST_P(LayoutDispatchTest, UnsupportedKernelAndLateOutputFailBeforeWrites) {
  auto first = Make({1, 2, 3, 4}, {2, 2});
  auto second = Alias(Make({5, 6}, {2}), {2, 2}, {0, 1}, 0);
  auto log = std::make_shared<Feedback>(2);
  {
    LayoutGuard guard({true, false, log});
    LayoutPlan missing("unregistered");
    EXPECT_THROW(
        missing.PlanLayout({{*first, LayoutRole::kRead}}, "NoSuchKernel"),
        std::logic_error);
  }
  {
    LayoutGuard guard({true, false, log});
    LayoutPlan multi("two_outputs");
    EXPECT_THROW(multi.PlanLayout({{*first, LayoutRole::kWrite},
                                   {*second, LayoutRole::kWrite}},
                                  nullptr),
                 std::logic_error);
  }
  ASSERT_EQ(log->records.size(), 2);
  EXPECT_EQ(log->records.front().reason, "missing_kernel");
  EXPECT_EQ(log->records.back().reason, "overlapping_write");
  EXPECT_EQ(first->StorageVersion(), 0);
  EXPECT_EQ(second->StorageVersion(), 0);
  test::ExpectTensorFloatEqual(first, {1, 2, 3, 4});
  test::ExpectTensorFloatEqual(second, {5, 6, 5, 6});
}

TEST_P(LayoutDispatchTest, PreservePromotedGradientUntilLeafAccumulation) {
  LayoutGuard legacy({.shared_views = false});
  auto leaf =
      std::make_shared<Tensor>(Make({2, 3}, {2})->To(DataType::kBFLOAT16));
  leaf->RequiresGrad();
  auto weights = Make({4, 5}, {2});
  if (!IsAccelerator()) {
    EXPECT_THROW(leaf->Mul(weights), std::logic_error);
    return;
  }
  auto intermediate = leaf->View({2});
  bool observed = false;
  auto hook = intermediate->grad_fn()->RegisterBackwardPreHook(
      [&](autograd::Function *, const std::vector<Ptr> &incoming) {
        observed = true;
        EXPECT_EQ(incoming.at(0)->Dtype(), DataType::kFLOAT32);
      });
  auto result = intermediate->Mul(weights);
  result->Backward(Make({2, 3}, {2}));
  EXPECT_TRUE(observed);
  test::ExpectTensorFloatEqual(result, {8, 15});
  ASSERT_TRUE(leaf->grad());
  EXPECT_EQ(leaf->grad()->Dtype(), DataType::kBFLOAT16);
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(leaf->grad()->To(DataType::kFLOAT32)), {8, 15});
}

INFINI_TRAIN_REGISTER_TEST(LayoutDispatchTest);
}  // namespace infini_train
