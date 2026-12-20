#include <stdint.h>

#include <bit>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class CastFillViewsTest : public test::InfiniTrainTest {
 protected:
  using Ptr = std::shared_ptr<Tensor>;
  using Shape = std::vector<int64_t>;
  using Values = std::vector<float>;

  Ptr Make(const Values &data, const Shape &dims) {
    return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }

  static Ptr Window(const Ptr &base) {
    return base->Slice({1, 1}, {3, 6}, {1, 2})->Permute({1, 0});
  }

  static Values Sequence() {
    Values data(24);
    std::iota(data.begin(), data.end(), 1.f);
    return data;
  }

  static void Check(const Ptr &x, const Values &expected) {
    ASSERT_TRUE(x);
    auto fp32 = std::make_shared<Tensor>(x->To(DataType::kFLOAT32));
    test::ExpectTensorNear(fp32, expected, 0.f);
  }
};

TEST_P(CastFillViewsTest, FillWritesThroughOnlySelectedAddresses) {
  for (bool legacy : {false, true}) {
    auto base = Make(Values(24, 0), {4, 6});
    auto log = std::make_shared<Feedback>(2);
    auto expected = Values(24, 0);
    for (int i : {7, 9, 11, 13, 15, 17}) expected[i] = 7;
    {
      LayoutGuard guard({true, legacy, log, true});
      auto dst = Window(base);
      dst->Fill(7);
      EXPECT_TRUE(dst->SharesStorageWith(*base));
      EXPECT_EQ(dst->StorageOffset(), 7);
      EXPECT_EQ(dst->Strides(), (Shape{2, 6}));
    }
    Check(base, expected);
    EXPECT_EQ(base->StorageVersion(), 1);
    EXPECT_FALSE(base->HasExternalWriter());
    ASSERT_EQ(log->records.size(), 1);
    const auto &event = log->records.front();
    EXPECT_EQ(event.path, legacy ? LayoutPath::kLegacy : LayoutPath::kDirect);
    EXPECT_EQ(event.kernel, legacy ? "Fill" : "FillStrided");
    ASSERT_EQ(event.copies.size(), legacy ? 1 : 0);
    if (legacy) {
      EXPECT_EQ(event.copies.front().kind, CopyKind::kScatter);
      EXPECT_EQ(event.copies.front().bytes, 24);
    }
  }
}

TEST_P(CastFillViewsTest, CastReadsLogicalPositions) {
  for (bool legacy : {false, true}) {
    auto base = Make(Sequence(), {4, 6});
    auto log = std::make_shared<Feedback>(2);
    Ptr converted;
    {
      LayoutGuard guard({true, legacy, log, true});
      converted = std::make_shared<Tensor>(Window(base)->To(DataType::kINT64));
    }
    EXPECT_EQ(converted->Dtype(), DataType::kINT64);
    EXPECT_FALSE(converted->SharesStorageWith(*base));
    Check(converted, {8, 14, 10, 16, 12, 18});
    Check(base, Sequence());
    EXPECT_EQ(base->StorageVersion(), 0);
    ASSERT_EQ(log->records.size(), 1);
    const auto &event = log->records.front();
    EXPECT_EQ(event.path, legacy ? LayoutPath::kLegacy : LayoutPath::kDirect);
    EXPECT_EQ(event.kernel, legacy ? "Cast" : "CastStrided");
    ASSERT_EQ(event.copies.size(), legacy ? 1 : 0);
    if (legacy) EXPECT_EQ(event.copies.front().kind, CopyKind::kGather);
  }
}

TEST_P(CastFillViewsTest, ReducedPrecisionDestination) {
  LayoutGuard guard({true, false, nullptr, true});
  auto base = std::make_shared<Tensor>(
      Make(Sequence(), {4, 6})->To(DataType::kBFLOAT16));
  auto expected = Sequence();
  for (int i : {7, 9, 11, 13, 15, 17}) expected[i] = -2.5f;
  Window(base)->Fill(-2.5f);
  Check(base, expected);
}

TEST_P(CastFillViewsTest, CastIntoIndependentStrides) {
  for (bool legacy : {false, true}) {
    LayoutGuard views({true, legacy, nullptr, true});
    auto source = Make(Sequence(), {4, 6});
    auto x = source->Slice({0, 1}, {3, 6}, {1, 3});
    ASSERT_EQ(x->Strides(), (Shape{6, 3}));
    for (auto type :
         {DataType::kFLOAT32, DataType::kINT64, DataType::kFLOAT16}) {
      auto base =
          std::make_shared<Tensor>(Make(Values(24, -50), {4, 6})->To(type));
      auto dst = Window(base);
      const auto version = base->StorageVersion();
      auto log = std::make_shared<Feedback>(1);
      {
        LayoutGuard guard({true, legacy, log, true});
        dst->CastFrom(*x);
      }
      Check(base, {-50, -50, -50, -50, -50, -50, -50, 2,   -50, 8,   -50, 14,
                   -50, 5,   -50, 11,  -50, 17,  -50, -50, -50, -50, -50, -50});
      Check(source, Sequence());
      EXPECT_EQ(source->StorageVersion(), 0);
      EXPECT_EQ(base->StorageVersion(), version + 1);
      EXPECT_TRUE(dst->SharesStorageWith(*base));
      EXPECT_EQ(dst->Strides(), (Shape{2, 6}));
      EXPECT_EQ(dst->StorageOffset(), 7);
      ASSERT_EQ(log->records.size(), 1);
      const auto &r = log->records.front();
      EXPECT_EQ(r.op, "CastFrom");
      EXPECT_EQ(r.path, legacy ? LayoutPath::kLegacy : LayoutPath::kDirect);
      EXPECT_EQ(r.reason, legacy ? "forced_legacy" : "stride_supported");
      ASSERT_EQ(r.arguments.size(), 2);
      EXPECT_EQ(r.arguments[0].role, LayoutRole::kRead);
      EXPECT_EQ(r.arguments[1].role, LayoutRole::kWrite);
      EXPECT_EQ(r.arguments[1].version, version);
      ASSERT_EQ(r.copies.size(), legacy ? 2 : 0);
      if (legacy) {
        EXPECT_EQ(r.copies[0].kind, CopyKind::kGather);
        EXPECT_EQ(r.copies[0].bytes, x->SizeInBytes());
        EXPECT_EQ(r.copies[1].kind, CopyKind::kScatter);
        EXPECT_EQ(r.copies[1].bytes, dst->SizeInBytes());
      }
    }
  }
}

TEST_P(CastFillViewsTest, NumericAndLogicalTypes) {
  for (bool legacy : {false, true}) {
    LayoutGuard guard({true, legacy, nullptr, true});
    for (auto type :
         {DataType::kBOOL, DataType::kINT8, DataType::kUINT8, DataType::kINT16,
          DataType::kUINT16, DataType::kINT32, DataType::kUINT32,
          DataType::kINT64, DataType::kUINT64, DataType::kFLOAT16,
          DataType::kBFLOAT16, DataType::kFLOAT32, DataType::kFLOAT64}) {
      const bool logical = type == DataType::kBOOL;
      auto base = Make(Sequence(), {4, 6})->Cast(type);
      auto dst = Window(base);
      EXPECT_EQ(dst->Cast(type).get(), dst.get());
      auto out = dst->Cast(DataType::kFLOAT32);
      Check(out, logical ? Values(6, 1) : Values{8, 14, 10, 16, 12, 18});
      auto expected = logical ? Values(24, 1) : Sequence();
      const auto before = base->StorageVersion();
      if (logical) {
        EXPECT_THROW(dst->Fill(0), std::logic_error);
      } else {
        dst->Fill(99);
        for (int i : {7, 9, 11, 13, 15, 17}) expected[i] = 99;
      }
      EXPECT_EQ(base->StorageVersion(), before + !logical);
      Check(base, expected);
    }
  }
}

TEST_P(CastFillViewsTest, FloatingCastBackwardReadsStridedSeed) {
  for (bool legacy : {false, true}) {
    LayoutGuard views({true, legacy, nullptr, true});
    auto base = Make(Sequence(), {4, 6})->RequiresGrad();
    auto x = Window(base);
    auto seed = Make(Sequence(), {4, 6})->Cast(DataType::kBFLOAT16);
    auto dy = seed->Slice({0, 1}, {3, 6}, {1, 3});
    auto log = std::make_shared<Feedback>(16);
    Ptr out;
    {
      LayoutGuard guard({true, legacy, log, true});
      out = x->Cast(DataType::kBFLOAT16);
    }
    ASSERT_TRUE(out->grad_fn());
    out->Backward(dy);
    Check(base->grad(), {0, 0, 0, 0,  0, 0,  0, 2, 0, 8, 0, 14,
                         0, 5, 0, 11, 0, 17, 0, 0, 0, 0, 0, 0});
    Check(seed, Sequence());
    Check(base, Sequence());
    int casts = 0;
    for (const auto &r : log->records) {
      if (r.op != "Cast") continue;
      EXPECT_EQ(r.backward, casts == 1);
      EXPECT_EQ(r.path, legacy ? LayoutPath::kLegacy : LayoutPath::kDirect);
      ASSERT_EQ(r.copies.size(), legacy ? 1 : 0);
      if (legacy) EXPECT_EQ(r.copies[0].bytes, r.backward ? 12 : 24);
      ++casts;
    }
    EXPECT_EQ(casts, 2);
  }
}

TEST_P(CastFillViewsTest, CastBranchesAccumulateInLeafDtype) {
  for (bool shared : {false, true}) {
    LayoutGuard guard({true, false, nullptr, shared});
    for (auto type :
         {DataType::kBFLOAT16, DataType::kFLOAT16, DataType::kFLOAT64}) {
      auto leaf = Make({1, 2, 3, 4}, {4})->Cast(type)->RequiresGrad();
      auto seed = Make({1, -3, 2, 5}, {4});
      auto left = leaf->Cast(DataType::kFLOAT32);
      auto right = leaf->Cast(DataType::kFLOAT32);
      left->Add(right)->Backward(seed);
      ASSERT_TRUE(leaf->grad());
      EXPECT_EQ(leaf->grad()->Dtype(), type);
      Check(leaf->grad(), {2, -6, 4, 10});
      // A fresh graph must add to the existing leaf gradient as well.
      leaf->Cast(DataType::kFLOAT32)->Backward(seed);
      Check(leaf->grad(), {3, -9, 6, 15});
      Check(seed, {1, -3, 2, 5});
      Check(leaf, {1, 2, 3, 4});
    }
    // Verify FP64 leaf accumulation preserves precision beyond FP32 mantissa.
    const std::vector<double> hi_prec{1.0 + std::ldexp(1.0, -33),
                                      -2.0 - std::ldexp(1.0, -31), 0.25,
                                      1.0 + std::ldexp(1.0, -37)};
    auto fp64_leaf =
        Make({1, 2, 3, 4}, {4})->Cast(DataType::kFLOAT64)->RequiresGrad();
    auto prebound =
        std::make_shared<Tensor>(Shape{4}, DataType::kFLOAT64, GetDevice());
    prebound->CopyFromHost(hi_prec.data(), hi_prec.size() * sizeof(double));
    fp64_leaf->set_grad(prebound);
    auto seed = Make({1, -3, 2, 5}, {4});
    auto a = fp64_leaf->Cast(DataType::kFLOAT32);
    auto b = fp64_leaf->Cast(DataType::kFLOAT32);
    a->Add(b)->Backward(seed);
    auto host_grad = fp64_leaf->grad()->Detach()->Contiguous()->To(Device());
    const auto *got = static_cast<const double *>(host_grad.DataPtr());
    const double deltas[4] = {2.0, -6.0, 4.0, 10.0};
    for (int i = 0; i < 4; ++i)
      EXPECT_DOUBLE_EQ(got[i], hi_prec[i] + deltas[i]);
  }
}

TEST_P(CastFillViewsTest, RoundingAndNonDifferentiableCasts) {
  for (bool legacy : {false, true}) {
    LayoutGuard guard({true, legacy, nullptr, true});
    auto x = Make({0, 1.00390625f, 0, 1.01171875f, 0, -2.75f, 0, 0}, {8})
                 ->RequiresGrad()
                 ->Slice(0, 1, 8, 2);
    Check(x->Cast(DataType::kBFLOAT16), {1, 1.015625f, -2.75f, 0});
    for (auto dtype : {DataType::kINT32, DataType::kBOOL}) {
      auto out = x->Cast(dtype);
      EXPECT_FALSE(out->requires_grad());
      EXPECT_FALSE(out->grad_fn());
      EXPECT_THROW(out->Backward(), std::logic_error);
      auto back = out->Cast(DataType::kFLOAT32);
      EXPECT_FALSE(back->requires_grad());
      Check(back, dtype == DataType::kBOOL ? Values{1, 1, 1, 0}
                                           : Values{1, 1, -2, 0});
      EXPECT_FALSE(x->To(dtype).requires_grad());
    }
  }
}

TEST_P(CastFillViewsTest, EmptyWritesDoNotBumpVersionsOrLaunch) {
  for (bool legacy : {false, true}) {
    auto base = Make(Sequence(), {4, 6});
    auto log = std::make_shared<Feedback>(3);
    {
      LayoutGuard guard({true, legacy, log, true});
      auto empty = Window(base)->Narrow(0, 1, 0);
      empty->Fill(5);
      auto src = empty->Cast(DataType::kFLOAT64);
      EXPECT_EQ(src->Dims(), (Shape{0, 2}));
      EXPECT_FALSE(src->SharesStorageWith(*base));
      empty->CastFrom(*src);
    }
    ASSERT_EQ(log->records.size(), 3);
    for (const auto &r : log->records) {
      EXPECT_EQ(r.reason, "empty");
      EXPECT_TRUE(r.kernel.empty());
      EXPECT_TRUE(r.copies.empty());
    }
    Check(base, Sequence());
    EXPECT_EQ(base->StorageVersion(), 0);
  }
}

TEST_P(CastFillViewsTest, RejectBeforeWritingOrPacking) {
  for (bool legacy : {false, true}) {
    LayoutGuard views({true, legacy, nullptr, true});
    auto base = Make(Sequence(), {4, 6});
    auto dst = Window(base);
    auto repeated = dst->Narrow(0, 0, 1)->Expand({3, 2});
    auto source = Make(Sequence(), {4, 6});
    auto x = Window(source);
    Check(repeated->Cast(DataType::kINT32), {8, 14, 8, 14, 8, 14});
    auto log = std::make_shared<Feedback>(6);
    {
      LayoutGuard guard({true, legacy, log, true});
      EXPECT_THROW(repeated->Fill(0), std::logic_error);
      EXPECT_THROW(repeated->CastFrom(*x), std::logic_error);
      EXPECT_THROW(dst->CastFrom(*x->Transpose(0, 1)), std::logic_error);
      {
        auto read = base->ReadLayout();
        EXPECT_THROW(dst->CastFrom(*x), std::logic_error);
      }
      auto active = Window(base->RequiresGrad());
      EXPECT_THROW(active->CastFrom(*x), std::logic_error);
      EXPECT_THROW(active->Fill(1), std::logic_error);
    }
    ASSERT_EQ(log->records.size(), 6);
    for (const auto &r : log->records) {
      EXPECT_EQ(r.path, LayoutPath::kReject);
      EXPECT_TRUE(r.kernel.empty());
      EXPECT_TRUE(r.copies.empty());
    }
    EXPECT_EQ(log->records[0].reason, "overlapping_write");
    EXPECT_EQ(log->records[1].reason, "overlapping_write");
    EXPECT_EQ(log->records[2].reason, "shape_mismatch");
    EXPECT_EQ(log->records[3].reason, "storage_borrowed");
    EXPECT_EQ(log->records[4].reason, "active_autograd_write");
    EXPECT_EQ(log->records[5].reason, "active_autograd_write");
    if (IsAccelerator()) {
      auto cpu_src = std::make_shared<Tensor>(Sequence().data(), Shape{3, 2},
                                              DataType::kFLOAT32, Device());
      auto dev_log = std::make_shared<Feedback>(1);
      {
        LayoutGuard dev_guard({true, legacy, dev_log, true});
        EXPECT_THROW(dst->CastFrom(*cpu_src), std::logic_error);
      }
      ASSERT_EQ(dev_log->records.size(), 1);
      EXPECT_EQ(dev_log->records.front().path, LayoutPath::kReject);
      EXPECT_EQ(dev_log->records.front().reason, "device_mismatch");
      EXPECT_TRUE(dev_log->records.front().copies.empty());
    }
    Check(base, Sequence());
    Check(source, Sequence());
    EXPECT_EQ(base->StorageVersion(), 0);
    EXPECT_EQ(source->StorageVersion(), 0);
  }
}

TEST_P(CastFillViewsTest, SameStorageUsesSnapshotOrIdentity) {
  LayoutGuard views({true, false, nullptr, true});
  auto base = Make(Sequence(), {4, 6});
  auto x = base->Slice({0, 1}, {3, 6}, {1, 2});
  auto dst = base->Slice({1, 1}, {4, 6}, {1, 2});
  auto log = std::make_shared<Feedback>(2);
  {
    LayoutGuard guard({true, false, log, true});
    dst->CastFrom(*dst);
    EXPECT_EQ(base->StorageVersion(), 0);
    dst->CastFrom(*x);
  }
  EXPECT_EQ(base->StorageVersion(), 1);
  Check(base, {1,  2, 3,  4,  5,  6,  7,  2,  9,  4,  11, 6,
               13, 8, 15, 10, 17, 12, 19, 14, 21, 16, 23, 18});
  ASSERT_EQ(log->records.size(), 2);
  EXPECT_EQ(log->records.front().reason, "no_op");
  const auto &r = log->records.back();
  ASSERT_EQ(r.copies.size(), 2);
  EXPECT_EQ(r.copies[0].kind, CopyKind::kSnapshot);
  EXPECT_EQ(r.copies[1].kind, CopyKind::kScatter);
}

TEST_P(CastFillViewsTest, ContiguousOffsetFastPathAndSavedConflict) {
  LayoutGuard views({true, false, nullptr, true});
  // Contiguous non-zero offset subview uses fast path with zero layout copies.
  auto base = Make(Sequence(), {4, 6});
  auto sub = base->Narrow(0, 1, 2);
  ASSERT_TRUE(sub->IsContiguous());
  ASSERT_EQ(sub->StorageOffset(), 6);
  auto src_base = Make(Sequence(), {4, 6});
  auto src_sub = src_base->Narrow(0, 2, 2);
  auto log = std::make_shared<Feedback>(4);
  Ptr casted;
  {
    LayoutGuard guard({true, false, log, true});
    sub->Fill(-3.0f);
    casted = sub->Cast(DataType::kINT32);
    sub->CastFrom(*src_sub);
  }
  Check(casted, Values(12, -3.0f));
  ASSERT_EQ(log->records.size(), 3);
  for (const auto &r : log->records) {
    EXPECT_EQ(r.path, LayoutPath::kDirect);
    EXPECT_EQ(r.reason, "contiguous");
    EXPECT_TRUE(r.copies.empty());
  }
  Values expected = Sequence();
  for (int i = 0; i < 12; ++i) expected[6 + i] = expected[12 + i];
  Check(base, expected);
  Check(src_base, Sequence());
  EXPECT_EQ(base->StorageVersion(), 2);

  // Reading an expanded (zero-stride) source into a strided sentinel view is
  // allowed; only writing to an overlapping target is rejected.
  auto rep_base = Make({10, 20, 30, 40}, {2, 2});
  auto rep_src = rep_base->Narrow(0, 1, 1)->Expand({3, 2});
  auto dst_base = Make(Values(24, -5), {4, 6});
  Window(dst_base)->CastFrom(*rep_src);
  Values rep_expected(24, -5);
  for (int i : {7, 9, 11}) rep_expected[i] = 30;
  for (int i : {13, 15, 17}) rep_expected[i] = 40;
  Check(dst_base, rep_expected);

  // Empty floating Cast backward produces zero parent grad without kernel work.
  auto empty_leaf = Make(Sequence(), {4, 6})->RequiresGrad();
  auto empty_out =
      Window(empty_leaf)->Narrow(0, 1, 0)->Cast(DataType::kBFLOAT16);
  auto empty_dy =
      std::make_shared<Tensor>(Shape{0, 2}, DataType::kBFLOAT16, GetDevice());
  empty_out->Backward(empty_dy);
  ASSERT_TRUE(empty_leaf->grad());
  Check(empty_leaf->grad(), Values(24, 0));

  // Detached strided Fill and CastFrom bump StorageVersion and trip
  // saved-tensor checks.
  for (bool use_cast_from : {false, true}) {
    auto p = Make({1, 2, 3, 4}, {4})->RequiresGrad();
    auto loss = p->Mul(p)->Sum(0);
    auto alias = p->Detach()->Slice(0, 0, 4, 2);
    ASSERT_FALSE(alias->IsContiguous());
    if (use_cast_from) {
      auto patch = Make({9, 9}, {2});
      alias->CastFrom(*patch);
    } else {
      alias->Fill(9.0f);
    }
    EXPECT_THROW(loss->Backward(), std::logic_error);
    EXPECT_FALSE(p->grad());
  }
}

TEST_P(CastFillViewsTest, InverseReshapeAccumulatesBothLeaves) {
  for (bool legacy : {false, true}) {
    LayoutGuard guard({true, legacy, nullptr, true});
    auto check = [&](DataType type, const Shape &shape) {
      auto x = Make(Values(6, 1), shape)->Cast(type)->RequiresGrad();
      auto r = Make(Values(6, 7), {3, 2})->RequiresGrad();
      auto pad = Make(Values(12, 0), {3, 4});
      pad->Fill(11);
      auto bound = pad->Slice(1, 1, 4, 2);
      r->set_grad(bound);
      const auto version = pad->StorageVersion();
      auto seed = Make({1, 3, -4, 2, 0.25f, 7}, {3, 2});
      auto y =
          x->View({2, 3})->Transpose(0, 1)->Cast(DataType::kFLOAT32)->Add(r);
      EXPECT_NO_THROW(y->Backward(seed));
      EXPECT_EQ(r->grad().get(), bound.get());
      Check(r->grad(), {12, 14, 7, 13, 11.25f, 18});
      Check(pad, {11, 12, 11, 14, 11, 7, 11, 13, 11, 11.25f, 11, 18});
      EXPECT_EQ(pad->StorageVersion(), version + 1);
      Check(seed, {1, 3, -4, 2, 0.25f, 7});
      ASSERT_TRUE(x->grad());
      EXPECT_EQ(x->grad()->Dims(), shape);
      EXPECT_EQ(x->grad()->Dtype(), type);
      Check(x->grad(), {1, -4, 0.25f, 3, 2, 7});
    };
    for (auto type :
         {DataType::kBFLOAT16, DataType::kFLOAT16, DataType::kFLOAT64})
      check(type, {6});
    // Only the compact result exceeds the CUDA strided rank limit.
    check(DataType::kFLOAT32, {1, 1, 1, 1, 1, 1, 1, 1, 6});
  }
}

TEST_P(CastFillViewsTest, IdentityToPreservesActiveWriteProtection) {
  for (bool legacy : {false, true}) {
    LayoutGuard views({true, legacy, nullptr, true});
    for (bool by_device : {false, true}) {
      auto p = Make(Sequence(), {4, 6})->RequiresGrad();
      auto y = p->Narrow(0, 1, 2);
      auto alias = by_device ? y->To(GetDevice()) : y->To(y->Dtype());
      ASSERT_TRUE(alias.requires_grad());
      ASSERT_TRUE(alias.SharesStorageWith(*p));
      auto src = Make(Values(12, -1), {2, 6});
      Tensor from_leaf;
      {
        autograd::NoGradGuard no_grad;
        from_leaf = p->To(GetDevice());
      }
      auto log = std::make_shared<Feedback>(4);
      {
        LayoutGuard guard({true, legacy, log, true});
        EXPECT_THROW(from_leaf.Fill(0), std::logic_error);
        EXPECT_THROW(alias.Fill(-91), std::logic_error);
        EXPECT_THROW(alias.CastFrom(*src), std::logic_error);
        EXPECT_THROW(alias.To(GetDevice()).CopyFrom(*src), std::logic_error);
      }
      Check(p, Sequence());
      EXPECT_EQ(p->StorageVersion(), 0);
      ASSERT_EQ(log->records.size(), 4);
      for (const auto &r : log->records) {
        EXPECT_EQ(r.path, LayoutPath::kReject);
        EXPECT_EQ(r.reason, "active_autograd_write");
        EXPECT_TRUE(r.kernel.empty());
        EXPECT_TRUE(r.copies.empty());
      }
      alias.Detach()->Fill(-1);
      auto expected = Sequence();
      for (int i = 6; i < 18; ++i) expected[i] = -1;
      Check(p, expected);
      EXPECT_EQ(p->StorageVersion(), 1);
    }
  }
}

TEST_P(CastFillViewsTest, BackwardIgnoresUnusedFloatingBranch) {
  for (bool legacy : {false, true}) {
    LayoutGuard guard({true, legacy, nullptr, false});
    for (bool keep : {false, true}) {
      auto x = Make({1, 2, 3, 4}, {4})->RequiresGrad();
      auto first = x->Cast(DataType::kFLOAT64);
      auto second = x->Cast(DataType::kFLOAT16);
      if (!keep) second.reset();
      auto seed = Make({1, 3, -4, 2}, {4});
      first->Backward(seed->Cast(DataType::kFLOAT64));
      Check(x->grad(), {1, 3, -4, 2});
      if (keep) {
        second->Backward(seed->Cast(DataType::kFLOAT16));
        Check(x->grad(), {2, 6, -8, 4});
      }
      Check(seed, {1, 3, -4, 2});
    }
    auto leaf = Make({1, 2, 3, 4}, {4})->RequiresGrad();
    auto intermediate = leaf->Mul(2.f);
    auto used = intermediate->Cast(DataType::kFLOAT64);
    auto unused = intermediate->Cast(DataType::kFLOAT16);
    used->Backward(Make({1, 3, -4, 2}, {4})->Cast(DataType::kFLOAT64));
    Check(leaf->grad(), {2, 6, -8, 4});
    EXPECT_FALSE(unused->grad());
  }
}

TEST_P(CastFillViewsTest, SingletonStrideDoesNotInvalidateSavedValues) {
  for (bool legacy : {false, true}) {
    LayoutGuard guard({true, legacy, nullptr, true});
    auto p = Make(Sequence(), {3, 8})->RequiresGrad();
    auto loss = p->Mul(p)->Sum(1)->Sum(0);
    auto a = p->Detach()->Slice({1, 1}, {2, 8}, {1, 2});
    auto b = p->Detach()->Slice({1, 1}, {2, 8}, {2, 2});
    ASSERT_EQ(a->Strides(), (Shape{8, 2}));
    ASSERT_EQ(b->Strides(), (Shape{16, 2}));
    auto log = std::make_shared<Feedback>(2);
    {
      LayoutGuard events({true, legacy, log, true});
      b->CastFrom(*a);
      a->CopyFrom(*b);
    }
    Check(p, Sequence());
    EXPECT_EQ(p->StorageVersion(), 0);
    ASSERT_EQ(log->records.size(), 2);
    for (const auto &r : log->records) {
      EXPECT_EQ(r.reason, "no_op");
      EXPECT_TRUE(r.copies.empty());
      EXPECT_TRUE(r.kernel.empty());
    }
    EXPECT_NO_THROW(loss->Backward());
    auto expected = Sequence();
    for (auto &v : expected) v *= 2;
    Check(p->grad(), expected);
  }
}

TEST_P(CastFillViewsTest, BFloat16PreservesNonFiniteValues) {
  Values data;
  for (uint32_t bits : {0x7fffffffu, 0xffffffffu, 0x7f800001u, 0xff800001u,
                        0x7fc00000u, 0xffc00000u, 0x7f800000u, 0xff800000u}) {
    data.push_back(3);
    data.push_back(std::bit_cast<float>(bits));
  }
  for (bool legacy : {false, true}) {
    LayoutGuard guard({true, legacy, nullptr, true});
    auto src = Make(data, {16})->Slice(0, 1, 16, 2);
    auto out = Make(Values(16, 0), {16})
                   ->Cast(DataType::kBFLOAT16)
                   ->Slice(0, 1, 16, 2);
    out->CastFrom(*src);
    auto leaf =
        Make(Values(8, 1), {8})->Cast(DataType::kBFLOAT16)->RequiresGrad();
    leaf->Cast(DataType::kFLOAT32)->Backward(src);
    ASSERT_TRUE(leaf->grad());
    for (auto t : {src->Cast(DataType::kBFLOAT16), out, leaf->grad()}) {
      ASSERT_EQ(t->Dtype(), DataType::kBFLOAT16);
      auto host = t->Detach()->Contiguous()->To(Device());
      ASSERT_EQ(host.NumElements(), 8);
      const auto *bits = static_cast<const uint16_t *>(host.DataPtr());
      for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(bits[i] & 0x7f80, 0x7f80);
        EXPECT_NE(bits[i] & 0x007f, 0);
      }
      EXPECT_EQ(bits[6], 0x7f80);
      EXPECT_EQ(bits[7], 0xff80);
    }
  }
}

TEST_P(CastFillViewsTest, IdentityToFollowsLaterGraphBindings) {
  for (bool shared : {false, true}) {
    LayoutGuard guard({true, false, nullptr, shared});
    auto p = Make({1, 2, 3, 4}, {4})->RequiresGrad();
    auto alias = std::make_shared<Tensor>(p->To(GetDevice()).To(p->Dtype()));
    alias->Fill(2);
    auto version = p->StorageVersion();
    auto loss = p->Mul(p)->Sum(0);
    EXPECT_THROW(alias->Fill(-1), std::logic_error);
    EXPECT_EQ(p->StorageVersion(), version);
    Check(p, {2, 2, 2, 2});
    EXPECT_NO_THROW(loss->Backward());
    Check(p->grad(), {4, 4, 4, 4});
    auto cast = alias->Cast(DataType::kFLOAT64);
    EXPECT_THROW(p->Fill(0), std::logic_error);
    cast->Backward(Make(Values(4, 1), {4})->Cast(DataType::kFLOAT64));
    Check(alias->grad(), Values(4, 1));
    EXPECT_EQ(p->StorageVersion(), version);
    alias->Fill(3);
    Check(p, Values(4, 3));
  }
}

TEST_P(CastFillViewsTest, DefaultSplitWaitsForBothBackwardRoots) {
  for (bool legacy : {false, true}) {
    LayoutGuard guard({true, legacy, nullptr, false});
    auto x = Make({1, 2, 3, 4}, {4})->RequiresGrad();
    auto parts = x->Split(2);
    auto a = parts[0]->Cast(DataType::kFLOAT64);
    auto b = parts[1]->Cast(DataType::kFLOAT16);
    a->Backward(Make({17, 18}, {2})->Cast(a->Dtype()));
    EXPECT_FALSE(x->grad());
    b->Backward(Make({21, 22}, {2})->Cast(b->Dtype()));
    Check(x->grad(), {17, 18, 21, 22});
  }
}

TEST_P(CastFillViewsTest, ReentrantBackwardKeepsOuterContributions) {
  for (bool shared : {false, true}) {
    LayoutGuard guard({true, false, nullptr, shared});
    auto p = Make({2, 3}, {2})->RequiresGrad();
    auto x = Make({10, 11}, {2})->RequiresGrad();
    auto inner = utils::checkpoint::Checkpoint(
                     [p](const std::vector<Ptr> &inputs) {
                       return std::vector<Ptr>{inputs.front()->Mul(p)};
                     },
                     {x}, /*use_reentrant=*/true)
                     .front();
    p->Mul(3.f)->Add(inner)->Add(p->Mul(5.f))->Backward(Make({1, 2}, {2}));
    Check(p->grad(), {18, 38});
    Check(x->grad(), {2, 6});
  }
}

TEST_P(CastFillViewsTest, RejectedBackwardLeavesNoPendingEdges) {
  Ptr strided;
  {
    LayoutGuard views({true, false, nullptr, true});
    strided = Make({1, 2, 3, 4}, {2, 2})->Transpose(0, 1);
  }
  LayoutGuard guard({true, false, nullptr, false});
  auto x = Make({1, 2, 3, 4}, {4})->RequiresGrad();
  auto view = x->View({2, 2});
  EXPECT_THROW(view->Backward(strided), std::logic_error);
  EXPECT_FALSE(x->grad());
  view->Backward(strided->Contiguous());
  Check(x->grad(), {1, 3, 2, 4});

  auto leaf = Make({1, 2, 3, 4}, {4})->RequiresGrad();
  auto broken = leaf->Cast(DataType::kFLOAT64);
  auto good = leaf->Cast(DataType::kFLOAT16);
  auto hook = broken->grad_fn()->RegisterBackwardPreHook(
      [](autograd::Function *, const std::vector<Ptr> &) {
        throw std::logic_error("reject backward");
      });
  EXPECT_THROW(
      broken->Backward(Make(Values(4, 99), {4})->Cast(broken->Dtype())),
      std::logic_error);
  EXPECT_FALSE(leaf->grad());
  good->Backward(Make({2, 3, 4, 5}, {4})->Cast(good->Dtype()));
  Check(leaf->grad(), {2, 3, 4, 5});
}

INFINI_TRAIN_REGISTER_TEST(CastFillViewsTest);
}  // namespace infini_train
