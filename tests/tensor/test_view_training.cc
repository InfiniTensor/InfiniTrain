#include <stdint.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
class ViewTrainingTest : public test::InfiniTrainTest {
 protected:
  using Ptr = std::shared_ptr<Tensor>;
  using Shape = std::vector<int64_t>;

  Ptr Make(const std::vector<float> &values, const Shape &dims) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }

  Ptr Parameter(const Shape &dims = {4, 3}) {
    return Make({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, dims)->RequiresGrad();
  }

  // Observe dense results directly. All oracle values are exact FP32 dyadics.
  static void ExpectDense(const Ptr &tensor,
                          const std::vector<float> &expected) {
    ASSERT_TRUE(tensor);
    ASSERT_EQ(tensor->Dtype(), DataType::kFLOAT32);
    ASSERT_TRUE(tensor->IsContiguous());
    ASSERT_EQ(tensor->NumElements(), expected.size());
    const auto host = tensor->Detach()->To(Device());
    const auto *data = static_cast<const float *>(host.DataPtr());
    EXPECT_EQ(std::vector<float>(data, data + expected.size()), expected);
  }

  void Train(bool legacy) {
    auto p = Parameter();
    auto w = Make({1, 2, 3, 4, 5, 6}, {3, 2});
    optimizers::SGD optimizer(NamedParameterList{{"p", p}}, 0.125f);
    const auto base = static_cast<const float *>(p->ReadLayout().data);
    const auto version = p->StorageVersion();
    auto log = std::make_shared<Feedback>(32);
    Ptr v, product, loss;
    {
      LayoutGuard guard({true, legacy, log, true});
      const auto before = CurrentLayoutCounts();
      auto u = p->Slice(0, 1, 3);
      v = u->Transpose(0, 1);
      const auto after = CurrentLayoutCounts();
      EXPECT_EQ(after.copies, before.copies);
      EXPECT_EQ(after.bytes, before.bytes);
      ASSERT_TRUE(u->SharesStorageWith(*p));
      ASSERT_TRUE(v->SharesStorageWith(*p));
      EXPECT_EQ(u->Dims(), (Shape{2, 3}));
      EXPECT_EQ(u->Strides(), (Shape{3, 1}));
      EXPECT_EQ(u->StorageOffset(), 3);
      EXPECT_TRUE(u->IsContiguous());
      EXPECT_EQ(u->ReadLayout().data, base + 3);
      EXPECT_EQ(v->Dims(), (Shape{3, 2}));
      EXPECT_EQ(v->Strides(), (Shape{1, 3}));
      EXPECT_EQ(v->StorageOffset(), 3);
      EXPECT_FALSE(v->IsContiguous());
      EXPECT_EQ(v->ReadLayout().data, base + 3);
      product = v->Mul(w);
      loss = product->Sum(-1)->Sum(-1);
    }
    ASSERT_TRUE(loss->Dims().empty());
    ExpectDense(product, {3, 12, 12, 28, 25, 48});
    ExpectDense(loss, {128});
    // Backward must use the forward policy after the guard has expired.
    loss->Backward();
    ASSERT_TRUE(p->grad());
    EXPECT_EQ(p->grad()->Dims(), p->Dims());
    ExpectDense(p->grad(), {0, 0, 0, 1, 3, 5, 2, 4, 6, 0, 0, 0});
    EXPECT_FALSE(w->grad());

    EXPECT_EQ(log->dropped, 0);
    int calls = 0;
    for (const auto &record : log->records) {
      if (record.op != "Mul") continue;
      EXPECT_EQ(record.backward, calls == 1);
      ++calls;
      EXPECT_EQ(record.path,
                legacy ? LayoutPath::kLegacy : LayoutPath::kDirect);
      EXPECT_EQ(record.kernel, std::string("Mul") +
                                   (record.backward ? "Backward" : "Forward"));
      ASSERT_EQ(record.copies.size(), legacy ? 1 : 0);
      if (legacy) {
        EXPECT_EQ(record.copies.front().kind, CopyKind::kGather);
        EXPECT_EQ(record.copies.front().bytes, 24);
      }
    }
    EXPECT_EQ(calls, 2);

    const auto params = optimizer.NamedParameters();
    ASSERT_EQ(params.size(), 1);
    EXPECT_EQ(params.front().second.get(), p.get());
    EXPECT_EQ(p->StorageVersion(), version);
    ExpectDense(p, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    test::ExpectTensorFloatEqual(v, {3, 6, 4, 7, 5, 8});
    optimizer.Step();
    EXPECT_EQ(p->StorageVersion(), version + 1);
    EXPECT_EQ(p->ReadLayout().data, base);
    EXPECT_TRUE(v->SharesStorageWith(*p));
    ExpectDense(
        p, {0, 1, 2, 2.875f, 3.625f, 4.375f, 5.75f, 6.5f, 7.25f, 9, 10, 11});
    test::ExpectTensorFloatEqual(v,
                                 {2.875f, 5.75f, 3.625f, 6.5f, 4.375f, 7.25f});
  }
};

TEST_P(ViewTrainingTest, Minimal) { Train(false); }

TEST_P(ViewTrainingTest, ForcedLegacyMulPreservesAliases) { Train(true); }

TEST_P(ViewTrainingTest, DefaultTransformsStillCopy) {
  auto p = Parameter();
  auto u = p->Slice(0, 1, 3);
  auto v = u->Transpose(0, 1);
  EXPECT_FALSE(u->SharesStorageWith(*p));
  EXPECT_FALSE(v->SharesStorageWith(*u));
  ExpectDense(v, {3, 6, 4, 7, 5, 8});
}

TEST_P(ViewTrainingTest, RejectUnknownReadAndActiveWrites) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Parameter();
  auto v = p->Slice(0, 1, 3)->Transpose(0, 1);
  const auto version = p->StorageVersion();
  EXPECT_THROW(v->DataPtr(), std::logic_error);
  ExpectDense(v->Mul(2.0f), {6, 12, 8, 14, 10, 16});
  ExpectDense(v->Matmul(Make({1, 2}, {2, 1})), {15, 18, 21});
  ExpectDense(v->Mean(0), {4, 7});
  EXPECT_THROW(v->Min(0), std::logic_error);
  EXPECT_THROW(v->Max(0), std::logic_error);
  EXPECT_THROW(v->Fill(99.0f), std::logic_error);
  EXPECT_EQ(p->StorageVersion(), version);
  ExpectDense(p, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
}

TEST_P(ViewTrainingTest, SavedViewDetectsDetachedBaseWrite) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Parameter();
  auto v = p->Slice(0, 1, 3)->Transpose(0, 1);
  auto w = Make({1, 2, 3, 4, 5, 6}, {3, 2})->RequiresGrad();
  auto loss = v->Mul(w)->Sum(-1)->Sum(-1);
  p->Detach()->Fill(99.0f);
  EXPECT_THROW(loss->Backward(), std::logic_error);
  EXPECT_FALSE(p->grad());
  EXPECT_FALSE(w->grad());
}

TEST_P(ViewTrainingTest, UnusedBranchDoesNotBlockScatter) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Parameter();
  auto u = p->Slice(0, 1, 3);
  auto unused = u->Transpose(0, 1);
  auto used = u->Transpose(0, 1);
  auto seed = Make({1, 2, 3, 4, 5, 6}, {3, 2});
  used->Backward(seed);
  ExpectDense(p->grad(), {0, 0, 0, 1, 3, 5, 2, 4, 6, 0, 0, 0});
  ExpectDense(seed, {1, 2, 3, 4, 5, 6});
  EXPECT_FALSE(unused->grad());
}

TEST_P(ViewTrainingTest, OverlappingSlicesAccumulateBeforeOneStep) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({0, 1, 2, 3}, {4})->RequiresGrad();
  auto left = p->Slice(0, 0, 3);
  auto right = p->Slice(0, 1, 4);
  ASSERT_TRUE(left->SharesStorageWith(*right));
  auto twice = right->Mul(Make({2, 2, 2}, {3}));
  left->Add(twice)->Sum(-1)->Backward();
  ExpectDense(p->grad(), {1, 3, 3, 2});
  const auto version = p->StorageVersion();
  optimizers::SGD optimizer(NamedParameterList{{"p", p}}, 0.125f);
  optimizer.Step();
  EXPECT_EQ(p->StorageVersion(), version + 1);
  ExpectDense(p, {-0.125f, 0.625f, 1.625f, 2.75f});
}

TEST_P(ViewTrainingTest, AttentionOutputMergesHeadsAfterOnePack) {
  // CausalSelfAttention::Forward after att->Matmul(v), before c_proj.
  LayoutGuard guard({true, false, nullptr, true});
  auto pv = Parameter({1, 2, 3, 2});
  const auto before = CurrentLayoutCounts();
  auto heads = pv->Transpose(1, 2);
  const auto after = CurrentLayoutCounts();
  EXPECT_EQ(before.copies, after.copies);
  EXPECT_EQ(before.bytes, after.bytes);
  EXPECT_TRUE(heads->SharesStorageWith(*pv));
  EXPECT_EQ(heads->Dims(), (Shape{1, 3, 2, 2}));
  EXPECT_EQ(heads->Strides(), (Shape{12, 2, 6, 1}));
  EXPECT_EQ(heads->StorageOffset(), 0);
  auto packed = heads->Contiguous();
  auto merged = packed->View({1, 3, 4});
  const auto end = CurrentLayoutCounts();
  EXPECT_EQ(end.copies - after.copies, 1);
  EXPECT_EQ(end.bytes - after.bytes, 48);
  EXPECT_FALSE(packed->SharesStorageWith(*pv));
  EXPECT_TRUE(merged->SharesStorageWith(*packed));
  ExpectDense(merged, {0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11});
  auto weights = Make({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {1, 3, 4});
  merged->Mul(weights)->Sum(-1)->Sum(-1)->Sum(-1)->Backward();
  ExpectDense(pv->grad(), {1, 2, 5, 6, 9, 10, 3, 4, 7, 8, 11, 12});
}

TEST_P(ViewTrainingTest, ProtectActiveAliasesAndPolicy) {
  auto p = Parameter();
  Ptr u;
  {
    LayoutGuard guard({false, false, nullptr, true});
    u = p->Slice(0, 1, 3);
    EXPECT_THROW(u->BeginWrite(), std::logic_error);
    const float zeros[6] = {};
    EXPECT_THROW(u->CopyFromHost(zeros, sizeof(zeros)), std::logic_error);
    EXPECT_THROW(p->BeginWrite(), std::logic_error);
    EXPECT_EQ(p->StorageVersion(), 0);
    EXPECT_THROW(u->Sum(0), std::invalid_argument);
  }
  EXPECT_THROW(u->Transpose(0, 1), std::logic_error);
}

TEST_P(ViewTrainingTest, ZeroGradRejectsCrossLeafAliasBeforeClearing) {
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  auto dp = Make({5, 6}, {2});
  p->set_grad(dp);
  q->set_grad(p->Detach());
  optimizers::SGD optimizer(NamedParameterList{{"p", p}, {"q", q}}, 0.125f);

  EXPECT_THROW(optimizer.ZeroGrad(false), std::logic_error);
  ExpectDense(p, {1, 2});
  ExpectDense(dp, {5, 6});
  EXPECT_EQ(p->StorageVersion(), 0);
  EXPECT_EQ(dp->StorageVersion(), 0);

  // Dropping references is safe even for an invalid write target.
  optimizer.ZeroGrad();
  EXPECT_FALSE(p->grad());
  EXPECT_FALSE(q->grad());
  ExpectDense(p, {1, 2});
}

TEST_P(ViewTrainingTest, ZeroGradChecksLastWriteBeforeFirstFill) {
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  auto dp = Make({5, 6}, {2});
  auto dq = Make({7, 8}, {2});
  p->set_grad(dp);
  auto leaf = Make({9, 10}, {2})->RequiresGrad();
  q->set_grad(leaf->Mul(dq));
  optimizers::SGD optimizer(NamedParameterList{{"p", p}, {"q", q}}, 0.125f);

  EXPECT_THROW(optimizer.ZeroGrad(false), std::logic_error);
  ExpectDense(dp, {5, 6});
  EXPECT_EQ(dp->StorageVersion(), 0);
  ExpectDense(q->grad(), {63, 80});

  q->set_grad(dq);
  optimizer.ZeroGrad(false);
  EXPECT_EQ(p->grad().get(), dp.get());
  EXPECT_EQ(q->grad().get(), dq.get());
  ExpectDense(dp, {0, 0});
  ExpectDense(dq, {0, 0});
  EXPECT_EQ(dp->StorageVersion(), 1);
  EXPECT_EQ(dq->StorageVersion(), 1);
}

TEST_P(ViewTrainingTest, StepChecksWholeBatchAndDeduplicates) {
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  p->set_grad(Make({1, 2}, {2}));
  q->set_grad(p->Detach());
  optimizers::SGD optimizer(NamedParameterList{{"p", p}, {"p", p}, {"q", q}},
                            0.125f);
  ASSERT_EQ(optimizer.NamedParameters().size(), 2);
  EXPECT_THROW(optimizer.Step(), std::logic_error);
  ExpectDense(p, {1, 2});
  EXPECT_EQ(p->StorageVersion(), 0);
  q->set_grad(Make({3, 4}, {2}));
  {
    auto read = q->ReadLayout();
    EXPECT_THROW(optimizer.Step(), std::logic_error);
    EXPECT_EQ(p->StorageVersion(), 0);
  }
  optimizer.Step();
  ExpectDense(p, {0.875f, 1.75f});
  ExpectDense(q, {2.625f, 3.5f});
  EXPECT_EQ(p->StorageVersion(), 1);
  EXPECT_EQ(q->StorageVersion(), 1);
}

TEST_P(ViewTrainingTest, ChainedSliceUsesLogicalOffsetsInBothDirections) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Parameter();
  auto v = p->Slice(0, 1, -1)->Slice(-1, 0, 3, 2)->Transpose(-2, -1);
  ASSERT_TRUE(v->SharesStorageWith(*p));
  EXPECT_EQ(v->StorageOffset(), 3);
  EXPECT_EQ(v->Dims(), (Shape{2, 2}));
  EXPECT_EQ(v->Strides(), (Shape{2, 3}));
  ExpectDense(v->Contiguous(), {3, 6, 5, 8});
  auto seed = Make({1, 2, 3, 4}, {2, 2});
  v->Backward(seed);
  ExpectDense(p->grad(), {0, 0, 0, 1, 0, 3, 2, 0, 4, 0, 0, 0});
  EXPECT_THROW(v->Backward(seed), std::logic_error);
  EXPECT_THROW(p->Slice(0, 0, 5), std::invalid_argument);
  EXPECT_THROW(p->Slice(1, 0, 1, 0), std::invalid_argument);
  EXPECT_THROW(p->Slice(1, 0, 3, -1), std::invalid_argument);
  EXPECT_THROW(p->Slice(2, 0, 1), std::out_of_range);
  EXPECT_THROW(p->Transpose(-3, 0), std::out_of_range);
}

TEST_P(ViewTrainingTest, RepeatedEdgeAndCallerSeedStayIndependent) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({0, 1, 2, 3}, {2, 2})->RequiresGrad();
  auto v = p->Transpose(0, 1);
  auto seed = Make({2, 3, 4, 5}, {2, 2});
  v->Mul(v)->Backward(seed);
  ExpectDense(p->grad(), {0, 8, 12, 30});
  p->ZeroGrad(false);
  ExpectDense(seed, {2, 3, 4, 5});
  p->ZeroGrad();
  auto transposed = p->Transpose(0, 1);
  transposed->Backward(seed);
  ExpectDense(p->grad(), {2, 4, 3, 5});
  EXPECT_FALSE(p->grad()->SharesStorageWith(*seed));
  p->ZeroGrad(false);
  ExpectDense(seed, {2, 3, 4, 5});
}

TEST_P(ViewTrainingTest, PreflightSavedValuesBeforePublishingOtherBranch) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Parameter();
  auto v = p->Slice(0, 1, 3)->Transpose(0, 1);
  auto w = Make({1, 2, 3, 4, 5, 6}, {3, 2})->RequiresGrad();
  auto loss =
      w->Add(v->Mul(Make({1, 1, 1, 1, 1, 1}, {3, 2})))->Sum(-1)->Sum(-1);
  p->Detach()->Fill(99.0f);
  EXPECT_THROW(loss->Backward(), std::logic_error);
  EXPECT_FALSE(w->grad());
  EXPECT_FALSE(p->grad());
}

TEST_P(ViewTrainingTest, LeafCannotMixLiveGraphPolicies) {
  auto p = Make({0, 1, 2, 3}, {4})->RequiresGrad();
  Ptr trial;
  {
    LayoutGuard guard({true, false, nullptr, true});
    auto left = p->Slice(0, 0, 3);
    trial = left->Add(p->Slice(0, 1, 4))->Sum(-1);
  }
  EXPECT_THROW(p->Sum(-1), std::logic_error);
  trial->Backward();
  ExpectDense(p->grad(), {1, 2, 2, 1});
  p->ZeroGrad();
  auto original = p->Sum(-1);
  {
    LayoutGuard guard({true, false, nullptr, true});
    EXPECT_THROW(p->Slice(0, 1, 3), std::logic_error);
  }
  original->Backward();
  ExpectDense(p->grad(), {1, 1, 1, 1});
}

TEST_P(ViewTrainingTest, RejectCrossLeafGradBeforeScatter) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  p->set_grad(q->Detach());
  auto loss = p->Slice(0, 0, 2)->Add(q->Slice(0, 0, 2))->Sum(-1);
  EXPECT_THROW(loss->Backward(), std::logic_error);
  EXPECT_EQ(q->StorageVersion(), 0);
  ExpectDense(q, {3, 4});
  EXPECT_FALSE(q->grad());
}

TEST_P(ViewTrainingTest, RejectBeforeLegacyTransformDispatch) {
  Ptr v;
  {
    LayoutGuard guard({true, false, nullptr, true});
    auto p = Parameter()->Detach();
    v = p->Transpose(0, 1);
    EXPECT_THROW(p->Add(Make({1, 2}, {2})), std::logic_error);
  }
  auto log = std::make_shared<Feedback>(4);
  LayoutGuard guard({true, false, log});
  EXPECT_THROW(v->Transpose(0, 1), std::logic_error);
  EXPECT_THROW(v->Slice(0, 0, 2), std::logic_error);
  ASSERT_EQ(log->records.size(), 2);
  EXPECT_EQ(log->records[0].op, "TransposeFunction");
  EXPECT_EQ(log->records[1].op, "SliceFunction");
}

INFINI_TRAIN_REGISTER_TEST(ViewTrainingTest);
}  // namespace infini_train
