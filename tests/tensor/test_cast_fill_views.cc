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
#include "infini_train/include/nn/functional.h"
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

  Ptr MakeInt64(const std::vector<int64_t> &data, const Shape &dims) {
    auto t = std::make_shared<Tensor>(dims, DataType::kINT64, GetDevice());
    if (!data.empty()) {
      t->CopyFromHost(data.data(), data.size() * sizeof(int64_t));
    }
    return t;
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

TEST_P(CastFillViewsTest, ReviewFloatingViewOperators) {
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    LayoutGuard guard({true, legacy, nullptr, true});
    for (auto dtype :
         {DataType::kFLOAT16, DataType::kBFLOAT16, DataType::kFLOAT64}) {
      SCOPED_TRACE(static_cast<int>(dtype));
      auto x = Make({1, 2, 3, 4, 5, 6}, {2, 3})->Cast(dtype);
      auto t = x->Transpose(0, 1);
      auto w = Make({1, 2, 3}, {3, 1})->Cast(dtype);
      EXPECT_NO_THROW(EXPECT_TRUE(t->View({3, 2, 1})->SharesStorageWith(*x)));
      EXPECT_NO_THROW(Check(t->Reshape({6}), {1, 4, 2, 5, 3, 6}));
      EXPECT_NO_THROW(Check(t->Split(1)[1], {2, 5}));
      EXPECT_NO_THROW(Check(t->Split({1, 2})[1], {2, 5, 3, 6}));
      EXPECT_NO_THROW(Check(t->Chunk(2)[1], {3, 6}));
      EXPECT_NO_THROW(Check(w->Expand({3, 2}), {1, 1, 2, 2, 3, 3}));
      EXPECT_NO_THROW(Check(t->Add(w), {2, 5, 4, 7, 6, 9}));
      EXPECT_NO_THROW(Check(t->Mul(w), {1, 4, 4, 10, 9, 18}));
      EXPECT_NO_THROW(Check(t->Sum(-1), {5, 7, 9}));
      EXPECT_NO_THROW(Check(t->Mean(-1), {2.5f, 3.5f, 4.5f}));
    }
  }
}

TEST_P(CastFillViewsTest, ReviewBFloat16SharedViews) {
  LayoutGuard guard({true, false, nullptr, true});
  const auto dtype = DataType::kBFLOAT16;
  auto b = Make({7}, {1})->Cast(dtype)->RequiresGrad();
  auto expanded = b->Expand({2});
  EXPECT_TRUE(expanded->SharesStorageWith(*b));
  Check(expanded, {7, 7});
  expanded->Backward(Make({2, 3}, {2})->Cast(dtype));
  Check(b->grad(), {5});
  for (int i = 0; i < 3; ++i) {
    auto x = Make({1, 2}, {2})->Cast(dtype)->RequiresGrad();
    auto parts = i == 0 ? x->Split(1) : i == 1 ? x->Chunk(2) : x->Split({1, 1});
    ASSERT_EQ(parts.size(), 2);
    for (auto &part : parts) EXPECT_TRUE(part->SharesStorageWith(*x));
    Check(parts[0], {1});
    Check(parts[1], {2});
    parts[1]->Backward(Make({9}, {1})->Cast(dtype));
    Check(x->grad(), {0, 9});
  }
  auto empty = Make({}, {0})->Cast(dtype)->RequiresGrad();
  EXPECT_TRUE(empty->Split({}).empty());
  auto part = empty->Split(1).at(0);
  EXPECT_TRUE(part->SharesStorageWith(*empty));
  part->Backward(Make({}, {0})->Cast(dtype));
  ASSERT_TRUE(empty->grad());
  EXPECT_EQ(empty->grad()->Dims(), Shape{0});
  EXPECT_EQ(empty->grad()->Dtype(), dtype);
}

TEST_P(CastFillViewsTest, ReviewFloatingViewGradients) {
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    LayoutGuard guard({true, legacy, nullptr, true});
    for (auto dtype :
         {DataType::kFLOAT16, DataType::kBFLOAT16, DataType::kFLOAT64}) {
      SCOPED_TRACE(static_cast<int>(dtype));
      auto x = Make({1, 2, 3, 4, 5, 6}, {2, 3})->Cast(dtype)->RequiresGrad();
      auto w = Make({1, 2, 3}, {3, 1})->Cast(dtype)->RequiresGrad();
      auto b = Make({2, -1}, {1, 2})->Cast(dtype)->RequiresGrad();
      auto t = x->Transpose(0, 1);
      auto y = t->Mul(w->Expand({3, 2}))->Add(b)->Mean(-1);
      EXPECT_EQ(y->Dtype(), dtype);
      Check(y, {3, 7.5f, 14});
      y->Backward(Make({2, 4, 6}, {3})->Cast(dtype));
      Check(x->grad(), {1, 4, 9, 1, 4, 9});
      Check(w->grad(), {5, 14, 27});
      Check(b->grad(), {6, 6});
      for (auto leaf : {x, w, b}) {
        ASSERT_TRUE(leaf->grad());
        EXPECT_EQ(leaf->grad()->Dtype(), dtype);
        EXPECT_EQ(leaf->grad()->Dims(), leaf->Dims());
      }
      auto p = Make({1, 2, 3, 4, 5, 6}, {2, 3})->Cast(dtype)->RequiresGrad();
      auto z = p->Transpose(0, 1)
                   ->View({3, 2, 1})
                   ->Reshape({6})
                   ->Chunk(2)[1]
                   ->Split({1, 2})[1]
                   ->Sum(-1);
      Check(z, {9});
      z->Backward(Make({7}, {})->Cast(dtype));
      Check(p->grad(), {0, 0, 7, 0, 0, 7});
    }
  }
}

TEST_P(CastFillViewsTest, ReviewStridedUnaryAndWideBroadcast) {
  LayoutGuard guard({true, false, nullptr, true});
  for (auto dtype :
       {DataType::kFLOAT16, DataType::kBFLOAT16, DataType::kFLOAT64}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    auto x = Make({1, 2, 3, 4}, {2, 2})->Cast(dtype)->RequiresGrad();
    auto y = x->Transpose(0, 1)->Neg()->Mul(2.f);
    Check(y, {-2, -6, -4, -8});
    y->Backward(Make({1, 2, 3, 4}, {2, 2})->Cast(dtype)->Transpose(0, 1));
    Check(x->grad(), {-2, -4, -6, -8});
    // Incrementing a 16-bit accumulator by 1 would stall at 256 or 2048.
    auto bias = Make({1}, {1})->Cast(dtype)->RequiresGrad();
    auto ones = Make(Values(4096, 1), {4096})->Cast(dtype);
    auto z = ones->Add(bias);
    Check(z->Mean(0), {2});
    z->Backward(ones);
    Check(bias->grad(), {4096});
  }
}

TEST_P(CastFillViewsTest, ReviewDoublePower) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Make({1, 2, 3, 4}, {2, 2})->Cast(DataType::kFLOAT64)->RequiresGrad();
  auto y = nn::function::Pow(2.f, x->Transpose(0, 1));
  y->Backward(Make({1, 3, 2, 4}, {2, 2})->Cast(DataType::kFLOAT64));
  ASSERT_TRUE(x->grad());
  const auto grad = x->grad()->To(Device());
  const auto *data = static_cast<const double *>(grad.DataPtr());
  for (int i = 1; i <= 4; ++i)
    EXPECT_DOUBLE_EQ(data[i - 1], i * std::exp2(i) * std::log(2.0));
}

TEST_P(CastFillViewsTest, ReviewDoublePrecisionStridedArithmetic) {
  LayoutGuard guard({true, false, nullptr, true});
  const double delta = std::ldexp(1., -33);
  const std::vector<double> values{1. + delta, 2., -1., -2. + delta};
  auto x =
      std::make_shared<Tensor>(Shape{2, 2}, DataType::kFLOAT64, GetDevice());
  x->CopyFromHost(values.data(), values.size() * sizeof(double));
  x->RequiresGrad();
  auto scale = Make({2}, {1})->Cast(DataType::kFLOAT64)->RequiresGrad();
  auto y = x->Transpose(0, 1)->Mul(scale)->Sum(-1)->Mean(0);
  const auto host = y->To(Device());
  EXPECT_DOUBLE_EQ(*static_cast<const double *>(host.DataPtr()), 2. * delta);
  y->Backward(Make({1}, {})->Cast(DataType::kFLOAT64));
  ASSERT_TRUE(scale->grad());
  const auto grad = scale->grad()->To(Device());
  EXPECT_DOUBLE_EQ(*static_cast<const double *>(grad.DataPtr()), delta);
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

TEST_P(CastFillViewsTest, ReviewMixedDtypeBinarySharedViews) {
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    LayoutGuard guard({true, legacy, nullptr, true});

    // RoPE pattern: strided BF16 * strided FP32 -> FP32.
    {
      auto x = Make({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4})
                   ->Cast(DataType::kBFLOAT16)
                   ->RequiresGrad();
      auto left = x->Slice(-1, 0, 2);
      auto cos_base =
          Make({2, 10, 3, 20, 4, 30, 5, 40}, {2, 4})->RequiresGrad();
      auto cos = cos_base->Slice(-1, 0, 4, 2);
      auto prod = left->Mul(cos);
      EXPECT_EQ(prod->Dtype(), DataType::kFLOAT32);
      Check(prod, {2, 6, 20, 30});
      prod->Backward(Make({1, 2, 3, 4}, {2, 2}));
      ASSERT_TRUE(x->grad());
      ASSERT_TRUE(cos_base->grad());
      EXPECT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
      EXPECT_EQ(cos_base->grad()->Dtype(), DataType::kFLOAT32);
      Check(x->grad(), {2, 6, 0, 0, 12, 20, 0, 0});
      Check(cos_base->grad(), {1, 0, 4, 0, 15, 0, 24, 0});
      for (const auto &t : {x, cos_base, prod, x->grad(), cos_base->grad()}) {
        EXPECT_FALSE(t->HasExternalWriter());
      }
    }

    // Residual/GELU pattern: strided FP32 + BF16 -> FP32.
    {
      auto a = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
      auto b =
          Make({5, 6, 7, 8}, {2, 2})->Cast(DataType::kBFLOAT16)->RequiresGrad();
      auto sum = a->Transpose(0, 1)->Add(b);
      EXPECT_EQ(sum->Dtype(), DataType::kFLOAT32);
      Check(sum, {6, 9, 9, 12});
      sum->Backward(Make({2, 3, 4, 5}, {2, 2}));
      ASSERT_TRUE(a->grad());
      ASSERT_TRUE(b->grad());
      EXPECT_EQ(a->grad()->Dtype(), DataType::kFLOAT32);
      EXPECT_EQ(b->grad()->Dtype(), DataType::kBFLOAT16);
      Check(a->grad(), {2, 4, 3, 5});
      Check(b->grad(), {2, 3, 4, 5});
      for (const auto &t : {a, b, sum, a->grad(), b->grad()}) {
        EXPECT_FALSE(t->HasExternalWriter());
      }
    }

    // Broadcast FP16 * FP32 -> FP32.
    {
      auto p =
          Make({2, 4, 6, 8}, {2, 2})->Cast(DataType::kFLOAT16)->RequiresGrad();
      auto q = Make({3, 5}, {1, 2})->RequiresGrad();
      auto y = p->Transpose(0, 1)->Mul(q);
      EXPECT_EQ(y->Dtype(), DataType::kFLOAT32);
      Check(y, {6, 30, 12, 40});
      y->Backward(Make({1, 2, 3, 4}, {2, 2}));
      ASSERT_TRUE(p->grad());
      ASSERT_TRUE(q->grad());
      EXPECT_EQ(p->grad()->Dtype(), DataType::kFLOAT16);
      EXPECT_EQ(q->grad()->Dtype(), DataType::kFLOAT32);
      Check(p->grad(), {3, 9, 10, 20});
      Check(q->grad(), {14, 44});
    }

    // Broadcast FP16 + BF16 -> FP32.
    {
      auto p =
          Make({1, 2, 3, 4}, {2, 2})->Cast(DataType::kFLOAT16)->RequiresGrad();
      auto q = Make({5, 6}, {2, 1})->Cast(DataType::kBFLOAT16)->RequiresGrad();
      auto y = p->Add(q);
      EXPECT_EQ(y->Dtype(), DataType::kFLOAT32);
      Check(y, {6, 7, 9, 10});
      y->Backward(Make({1, 2, 3, 4}, {2, 2}));
      ASSERT_TRUE(p->grad());
      ASSERT_TRUE(q->grad());
      EXPECT_EQ(p->grad()->Dtype(), DataType::kFLOAT16);
      EXPECT_EQ(q->grad()->Dtype(), DataType::kBFLOAT16);
      Check(p->grad(), {1, 2, 3, 4});
      Check(q->grad(), {3, 7});
    }

    // Broadcast Sub (BF16 - FP32 -> FP32).
    {
      auto p = Make({10, 20, 30, 40}, {2, 2})
                   ->Cast(DataType::kBFLOAT16)
                   ->RequiresGrad();
      auto q = Make({1, 2}, {1, 2})->RequiresGrad();
      auto y = p->Sub(q);
      EXPECT_EQ(y->Dtype(), DataType::kFLOAT32);
      Check(y, {9, 18, 29, 38});
      y->Backward(Make({1, 2, 3, 4}, {2, 2}));
      ASSERT_TRUE(p->grad());
      ASSERT_TRUE(q->grad());
      EXPECT_EQ(p->grad()->Dtype(), DataType::kBFLOAT16);
      EXPECT_EQ(q->grad()->Dtype(), DataType::kFLOAT32);
      Check(p->grad(), {1, 2, 3, 4});
      Check(q->grad(), {-4, -6});
    }

    // Broadcast Div (FP32 / BF16 -> FP32).
    {
      auto p = Make({8, 12, 16, 20}, {2, 2})->RequiresGrad();
      auto q = Make({2, 4}, {1, 2})->Cast(DataType::kBFLOAT16)->RequiresGrad();
      auto y = p->Div(q);
      EXPECT_EQ(y->Dtype(), DataType::kFLOAT32);
      Check(y, {4, 3, 8, 5});
      y->Backward(Make({4, 8, 2, 16}, {2, 2}));
      ASSERT_TRUE(p->grad());
      ASSERT_TRUE(q->grad());
      EXPECT_EQ(p->grad()->Dtype(), DataType::kFLOAT32);
      EXPECT_EQ(q->grad()->Dtype(), DataType::kBFLOAT16);
      Check(p->grad(), {2, 2, 1, 4});
      Check(q->grad(), {-16, -26});
    }

    // FP32 * FP64 -> FP64 preserving >FP32 precision.
    {
      const double delta = std::ldexp(1., -33);
      const std::vector<double> hi{1. + delta, -2. + delta};
      auto d =
          std::make_shared<Tensor>(Shape{2}, DataType::kFLOAT64, GetDevice());
      d->CopyFromHost(hi.data(), hi.size() * sizeof(double));
      d->RequiresGrad();
      auto f = Make({2, 2}, {2})->RequiresGrad();
      auto y = f->Mul(d);
      EXPECT_EQ(y->Dtype(), DataType::kFLOAT64);
      const auto y_host = y->Detach()->Contiguous()->To(Device());
      const auto *y_ptr = static_cast<const double *>(y_host.DataPtr());
      EXPECT_DOUBLE_EQ(y_ptr[0], 2. * (1. + delta));
      EXPECT_DOUBLE_EQ(y_ptr[1], 2. * (-2. + delta));

      const std::vector<double> seed_vals{1., 1.};
      auto dy =
          std::make_shared<Tensor>(Shape{2}, DataType::kFLOAT64, GetDevice());
      dy->CopyFromHost(seed_vals.data(), seed_vals.size() * sizeof(double));
      y->Backward(dy);
      ASSERT_TRUE(f->grad());
      ASSERT_TRUE(d->grad());
      EXPECT_EQ(f->grad()->Dtype(), DataType::kFLOAT32);
      EXPECT_EQ(d->grad()->Dtype(), DataType::kFLOAT64);
      Check(f->grad(), {1.f, -2.f});
      const auto d_host = d->grad()->Detach()->Contiguous()->To(Device());
      const auto *d_ptr = static_cast<const double *>(d_host.DataPtr());
      EXPECT_DOUBLE_EQ(d_ptr[0], 2.0);
      EXPECT_DOUBLE_EQ(d_ptr[1], 2.0);
      EXPECT_FALSE(d->HasExternalWriter());
      EXPECT_FALSE(f->HasExternalWriter());
      EXPECT_FALSE(y->HasExternalWriter());
    }
  }
}

TEST_P(CastFillViewsTest, ReviewInt64ComparisonsSharedViews) {
  constexpr int64_t kLarge = 16777216;  // 2^24: kLarge + 1 collides in FP32.
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    LayoutGuard guard({true, legacy, nullptr, true});

    auto check_mask = [&](const Ptr &out, const Values &expected) {
      ASSERT_TRUE(out);
      EXPECT_FALSE(out->requires_grad());
      EXPECT_FALSE(out->HasExternalWriter());
      Check(out, expected);
    };

    auto a = MakeInt64({kLarge, kLarge + 1, 2, 5}, {2, 2});
    auto b = MakeInt64({kLarge, kLarge, 3, 5}, {2, 2});
    check_mask(a->Equals(b), {1, 0, 0, 1});
    check_mask(a < b, {0, 0, 1, 0});
    check_mask(a <= b, {1, 0, 1, 1});
    check_mask(a > b, {0, 1, 0, 0});
    check_mask(a >= b, {1, 1, 0, 1});

    auto at = a->Transpose(0, 1);
    auto bt = b->Transpose(0, 1);
    check_mask(at->Equals(bt), {1, 0, 0, 1});
    check_mask(at < bt, {0, 1, 0, 0});
    check_mask(at <= bt, {1, 1, 0, 1});
    check_mask(at > bt, {0, 0, 1, 0});
    check_mask(at >= bt, {1, 0, 1, 1});

    // VocabParallelCrossEntropy-style scalar comparison + logical mask on a
    // strided INT64 view.
    auto ids_base = MakeInt64({99, 0, 99, 1, 99, 2, 99, 3, 99, 4, 99, 5}, {12});
    auto ids = ids_base->Slice(0, 1, 12, 2);
    check_mask(ids->Equals(3.f), {0, 0, 0, 1, 0, 0});
    check_mask(ids < 2.f, {1, 1, 0, 0, 0, 0});
    check_mask(ids <= 2.f, {1, 1, 1, 0, 0, 0});
    check_mask(ids > 3.f, {0, 0, 0, 0, 1, 1});
    check_mask(ids >= 4.f, {0, 0, 0, 0, 1, 1});
    check_mask((ids < 2.f) | (ids >= 4.f), {1, 1, 0, 0, 1, 1});
    check_mask((ids >= 1.f) & (ids < 4.f), {0, 1, 1, 1, 0, 0});

    EXPECT_FALSE(a->HasExternalWriter());
    EXPECT_FALSE(b->HasExternalWriter());
    EXPECT_FALSE(ids_base->HasExternalWriter());
  }
}

TEST_P(CastFillViewsTest, ReviewStridedUnaryOpsAndEmptyBroadcast) {
  auto check_tol = [&](const Ptr &t, DataType dtype,
                       const std::vector<double> &expected) {
    ASSERT_TRUE(t);
    EXPECT_EQ(t->Dtype(), dtype);
    EXPECT_FALSE(t->HasExternalWriter());
    if (dtype == DataType::kFLOAT64) {
      const auto host = t->Detach()->Contiguous()->To(Device());
      ASSERT_EQ(host.NumElements(), expected.size());
      const auto *ptr = static_cast<const double *>(host.DataPtr());
      for (int i = 0; i < static_cast<int>(expected.size()); ++i) {
        EXPECT_NEAR(ptr[i], expected[i], 1e-12) << "index " << i;
      }
      return;
    }
    const float tol = dtype == DataType::kFLOAT16 ? 5e-3f : 3e-2f;
    Values expected_f32;
    expected_f32.reserve(expected.size());
    for (double v : expected) expected_f32.push_back(static_cast<float>(v));
    test::ExpectTensorNear(std::make_shared<Tensor>(t->To(DataType::kFLOAT32)),
                           expected_f32, tol);
  };

  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    LayoutGuard guard({true, legacy, nullptr, true});
    for (auto dtype :
         {DataType::kFLOAT16, DataType::kBFLOAT16, DataType::kFLOAT64}) {
      SCOPED_TRACE(static_cast<int>(dtype));

      // (a) Empty-broadcast backward across Add/Sub/Mul/Div.
      for (int op = 0; op < 4; ++op) {
        auto a = Make({1, 2, 3}, {1, 3})->Cast(dtype)->RequiresGrad();
        auto b = Make({}, {0, 3})->Cast(dtype)->RequiresGrad();
        Ptr y;
        if (op == 0) {
          y = a->Add(b);
        } else if (op == 1) {
          y = a->Sub(b);
        } else if (op == 2) {
          y = a->Mul(b);
        } else {
          y = a->Div(b);
        }
        EXPECT_EQ(y->Dims(), (Shape{0, 3}));
        EXPECT_EQ(y->Dtype(), dtype);
        y->Backward(Make({}, {0, 3})->Cast(dtype));
        ASSERT_TRUE(a->grad());
        ASSERT_TRUE(b->grad());
        EXPECT_EQ(a->grad()->Dims(), (Shape{1, 3}));
        EXPECT_EQ(a->grad()->Dtype(), dtype);
        EXPECT_EQ(b->grad()->Dims(), (Shape{0, 3}));
        EXPECT_EQ(b->grad()->Dtype(), dtype);
        Check(a->grad(), {0, 0, 0});
        EXPECT_FALSE(a->HasExternalWriter());
        EXPECT_FALSE(b->HasExternalWriter());
        EXPECT_FALSE(y->HasExternalWriter());
      }

      // (b) Strided exact binary / scalar / reciprocal / rsqrt ops.
      {
        auto a = Make({10, 8, 6, 4}, {2, 2})->Cast(dtype)->RequiresGrad();
        auto b = Make({1, 2, 3, 4}, {2, 2})->Cast(dtype)->RequiresGrad();
        auto y = a->Transpose(0, 1)->Sub(b);
        Check(y, {9, 4, 5, 0});
        y->Backward(Make({1, 2, 3, 4}, {2, 2})->Cast(dtype));
        Check(a->grad(), {1, 3, 2, 4});
        Check(b->grad(), {-1, -2, -3, -4});
      }
      {
        auto a = Make({8, 12, 16, 20}, {2, 2})->Cast(dtype)->RequiresGrad();
        auto b = Make({2, 4, 2, 4}, {2, 2})->Cast(dtype)->RequiresGrad();
        auto y = a->Transpose(0, 1)->Div(b);
        Check(y, {4, 4, 6, 5});
        y->Backward(Make({4, 16, 4, 16}, {2, 2})->Cast(dtype));
        Check(a->grad(), {2, 2, 4, 4});
        Check(b->grad(), {-8, -16, -12, -20});
      }
      {
        auto x = Make({1, 2, 4, 8}, {2, 2})->Cast(dtype)->RequiresGrad();
        auto y = x->Transpose(0, 1)->Reciprocal();
        Check(y, {1, 0.25f, 0.5f, 0.125f});
        y->Backward(Make({1, 16, 4, 64}, {2, 2})->Cast(dtype));
        Check(x->grad(), {-1, -1, -1, -1});
      }
      {
        auto x = Make({1, 2, 3, 4}, {2, 2})->Cast(dtype)->RequiresGrad();
        auto y = x->Transpose(0, 1)->Add(3.f);
        Check(y, {4, 6, 5, 7});
        y->Backward(Make({2, 3, 4, 5}, {2, 2})->Cast(dtype));
        Check(x->grad(), {2, 4, 3, 5});
      }
      {
        auto x = Make({1, 2, 3, 4}, {2, 2})->Cast(dtype)->RequiresGrad();
        auto y = x->Transpose(0, 1)->Mul(2.f);
        Check(y, {2, 6, 4, 8});
        y->Backward(Make({2, 3, 4, 5}, {2, 2})->Cast(dtype));
        Check(x->grad(), {4, 8, 6, 10});
      }
      {
        auto x = Make({1, 4, 1, 4}, {2, 2})->Cast(dtype)->RequiresGrad();
        auto y = x->Transpose(0, 1)->Rsqrt();
        check_tol(y, dtype, {1.0, 1.0, 0.5, 0.5});
        y->Backward(Make({2, 2, 16, 16}, {2, 2})->Cast(dtype));
        check_tol(x->grad(), dtype, {-1.0, -1.0, -1.0, -1.0});
      }

      // (c) Strided transcendental unary ops: Sin, Cos, Tanh, Exp, Log,
      // Sigmoid.
      const Values in_vals{0.5f, 0.75f, 1.0f, 1.25f};
      const double xt[4] = {0.5, 1.0, 0.75, 1.25};
      const Values seed_vals{1.0f, -0.5f, 0.5f, 0.5f};
      const double s[4] = {1.0, -0.5, 0.5, 0.5};
      auto run_unary = [&](auto fn, auto fwd_ref, auto bwd_ref) {
        auto x = Make(in_vals, {2, 2})->Cast(dtype)->RequiresGrad();
        auto y = fn(x->Transpose(0, 1));
        std::vector<double> exp_y(4);
        std::vector<double> exp_dxt(4);
        for (int i = 0; i < 4; ++i) {
          exp_y[i] = fwd_ref(xt[i]);
          exp_dxt[i] = s[i] * bwd_ref(xt[i]);
        }
        check_tol(y, dtype, exp_y);
        y->Backward(Make(seed_vals, {2, 2})->Cast(dtype));
        ASSERT_TRUE(x->grad());
        check_tol(x->grad(), dtype,
                  {exp_dxt[0], exp_dxt[2], exp_dxt[1], exp_dxt[3]});
      };

      run_unary([](const Ptr &t) { return t->Sin(); },
                [](double v) { return std::sin(v); },
                [](double v) { return std::cos(v); });
      run_unary([](const Ptr &t) { return t->Cos(); },
                [](double v) { return std::cos(v); },
                [](double v) { return -std::sin(v); });
      run_unary([](const Ptr &t) { return t->Tanh(); },
                [](double v) { return std::tanh(v); },
                [](double v) {
                  const double th = std::tanh(v);
                  return 1.0 - th * th;
                });
      run_unary([](const Ptr &t) { return t->Exp(); },
                [](double v) { return std::exp(v); },
                [](double v) { return std::exp(v); });
      run_unary([](const Ptr &t) { return t->Log(); },
                [](double v) { return std::log(v); },
                [](double v) { return 1.0 / v; });
      run_unary([](const Ptr &t) { return nn::function::Sigmoid(t); },
                [](double v) { return 1.0 / (1.0 + std::exp(-v)); },
                [](double v) {
                  const double sig = 1.0 / (1.0 + std::exp(-v));
                  return sig * (1.0 - sig);
                });
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(CastFillViewsTest);
}  // namespace infini_train
