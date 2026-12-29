#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"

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

TEST_P(ViewTrainingTest, AutocastViewBranchesAccumulateBeforeRounding) {
  SKIP_CPU();
  LayoutGuard guard({true, false, nullptr, true});
  for (int mode : {0, 1, 2, 3}) {
    SCOPED_TRACE(mode);
    auto x = Make({1}, {1})->Cast(DataType::kBFLOAT16)->RequiresGrad();
    Ptr y;
    {
      AutocastGuard autocast(GetDevice().type(), DataType::kBFLOAT16);
      if (mode == 0) y = x->View({1, 1});
      if (mode == 1) y = x->Unsqueeze(0);
      if (mode == 2) y = x->Expand({1, 1});
      if (mode == 3) y = x->View({1, 1, 1})->Squeeze(0);
    }
    // Both consumers are outside autocast. BF16 would round 257 to 256.
    auto a = y->Mul(Make({257}, {1, 1}));
    auto b = y->Mul(Make({-256}, {1, 1}));
    a->Add(b)->Backward(Make({1}, {1, 1}));
    ASSERT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
    ExpectDense(x->grad()->Cast(DataType::kFLOAT32), {1});
  }
}

TEST_P(ViewTrainingTest, AutocastTransformerGradientsAccumulateBeforeRounding) {
  SKIP_CPU();
  LayoutGuard guard({true, false, nullptr, true});
  for (const std::string op : {"Add", "ReduceFromTP", "SwiGLU", "Cast"}) {
    SCOPED_TRACE(op);
    auto x = Make({0, 2}, {1, 2})->Cast(DataType::kBFLOAT16)->RequiresGrad();
    Ptr y, other;
    {
      AutocastGuard autocast(GetDevice().type(), DataType::kBFLOAT16);
      auto v = x->View({1, 2});
      if (op == "Add") y = v->Add(v->Detach());
      if (op == "ReduceFromTP")
        y = nn::parallel::ReduceFromTPRegionFunc(v).front();
      if (op == "SwiGLU") y = nn::SwiGLU().Forward({v}).front();
      if (op == "Cast") {
        y = v->Cast(DataType::kFLOAT32);
        other = v;
      }
    }
    ASSERT_TRUE(y);
    const auto dims = y->Dims();
    const auto n = y->NumElements();
    auto positive = y->Mul(Make(std::vector<float>(n, 257.f), dims));
    auto negative =
        (other ? other : y)->Mul(Make(std::vector<float>(n, -256.f), dims));
    positive->Add(negative)->Backward(Make(std::vector<float>(n, 1.f), dims));
    ASSERT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
    // At gate=0 and up=2 the gate derivative is 2*sigmoid(0) and dUp is zero.
    ExpectDense(x->grad()->Cast(DataType::kFLOAT32),
                {1.f, op == "SwiGLU" ? 0.f : 1.f});
  }
}

TEST_P(ViewTrainingTest, AutocastMixedSliceGradients) {
  SKIP_CPU();
  for (bool shared : {true, false}) {
    SCOPED_TRACE(shared);
    LayoutGuard guard({.shared_views = shared});
    for (bool overlap : {false, true}) {
      SCOPED_TRACE(overlap);
      for (bool reverse : {false, true}) {
        SCOPED_TRACE(reverse);
        auto x = Make({1, 2, 3, 4}, {1, 1, 4})
                     ->Cast(DataType::kBFLOAT16)
                     ->RequiresGrad();
        auto y = Make({1, 1, 1, 1}, {1, 1, 4})
                     ->Cast(DataType::kBFLOAT16)
                     ->RequiresGrad();
        Ptr loss;
        {
          AutocastGuard amp(GetDevice().type(), DataType::kBFLOAT16);
          auto packed = x->Add(y);
          auto left = packed->Slice(2, 0, 2);
          auto right =
              overlap ? packed->Slice(2, 0, 2) : packed->Slice(2, 2, 4);
          EXPECT_EQ(left->SharesStorageWith(*packed), shared);
          // A cast on just one branch must not narrow its gradient before
          // the two slices meet. BF16 would round 257 to 256.
          auto a =
              left->Cast(DataType::kFLOAT32)->Mul(Make({257, 3}, {1, 1, 2}));
          auto b = right->Mul(Make({-256, 5}, {1, 1, 2}));
          loss = reverse ? b->Add(a) : a->Add(b);
        }
        loss->Backward(Make({1, 1}, {1, 1, 2}));
        for (const auto &leaf : {x, y}) {
          ASSERT_TRUE(leaf->grad());
          EXPECT_EQ(leaf->grad()->Dtype(), DataType::kBFLOAT16);
          ExpectDense(leaf->grad()->Cast(DataType::kFLOAT32),
                      overlap ? std::vector<float>{1, 8, 0, 0}
                              : std::vector<float>{256, 3, -256, 5});
        }
      }
    }
  }
}

TEST_P(ViewTrainingTest, AutocastBranchMeetsUnpromotedGradient) {
  SKIP_CPU();
  for (bool shared : {false, true}) {
    LayoutGuard guard({.shared_views = shared});
    for (bool direct : {false, true}) {
      for (bool reverse : {false, true}) {
        auto leaf = Make({1}, {1})->Cast(DataType::kBFLOAT16)->RequiresGrad();
        auto x = direct ? leaf : leaf->Add(leaf->Detach());
        Ptr y;
        {
          AutocastGuard amp(GetDevice().type(), DataType::kBFLOAT16);
          y = x->Add(x->Detach());
        }
        // Both consumers run after autocast ends. Only y opted into FP32.
        auto a = y->Cast(DataType::kFLOAT32);
        auto b = x->Cast(DataType::kFLOAT32);
        auto output = reverse ? b->Add(a) : a->Add(b);
        output->Backward(Make({1}, {1}));
        ASSERT_TRUE(leaf->grad());
        EXPECT_EQ(leaf->grad()->Dtype(), DataType::kBFLOAT16);
        ExpectDense(leaf->grad()->Cast(DataType::kFLOAT32), {2});
      }
    }
  }
}

TEST_P(ViewTrainingTest, AutocastRepeatedHeadsAccumulateBeforeRounding) {
  SKIP_CPU();
  for (bool shared : {false, true}) {
    SCOPED_TRACE(shared);
    LayoutGuard guard({.shared_views = shared});
    auto x = Make({1}, {1, 1, 1, 1})->Cast(DataType::kBFLOAT16)->RequiresGrad();
    Ptr output;
    {
      AutocastGuard amp(GetDevice().type(), DataType::kBFLOAT16);
      output = RepeatKVHeads(x, 4)->Cast(DataType::kFLOAT32);
    }
    // GQA must reduce the repeated heads in FP32 before writing the BF16 leaf.
    output->Backward(Make({257, -256, 0, 0}, {1, 4, 1, 1}));
    ASSERT_TRUE(x->grad());
    EXPECT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
    ExpectDense(x->grad()->Cast(DataType::kFLOAT32), {1});
  }
}

TEST_P(ViewTrainingTest, AutocastRespectsReductionGradientDtype) {
  SKIP_CPU();
  for (bool shared : {false, true}) {
    SCOPED_TRACE(shared);
    LayoutGuard guard({.shared_views = shared});
    for (bool maximum : {false, true}) {
      SCOPED_TRACE(maximum);
      auto x =
          Make({1, 3, 4, 2}, {2, 2})->Cast(DataType::kBFLOAT16)->RequiresGrad();
      auto y = maximum ? x->Max(1) : x->Min(1);
      // The reduction indexes saved BF16 values using its gradient dtype.
      auto hook = y->grad_fn()->RegisterBackwardPreHook(
          [](autograd::Function *, const std::vector<Ptr> &grads) {
            if (grads.at(0)->Dtype() != DataType::kBFLOAT16)
              throw std::runtime_error("unexpected reduction gradient dtype");
          });
      Ptr output;
      {
        AutocastGuard amp(GetDevice().type(), DataType::kBFLOAT16);
        output = y->Add(y->Detach())->Cast(DataType::kFLOAT32);
      }
      ASSERT_NO_THROW(output->Backward(Make({1, 1}, output->Dims())));
      ASSERT_TRUE(x->grad());
      ExpectDense(x->grad()->Cast(DataType::kFLOAT32),
                  maximum ? std::vector<float>{0, 1, 1, 0}
                          : std::vector<float>{1, 0, 0, 1});
    }
  }
}

TEST_P(ViewTrainingTest, AutocastCopyModeRoundsAfterAccumulation) {
  SKIP_CPU();
  LayoutGuard guard({.shared_views = false});
  for (bool amp : {false, true}) {
    SCOPED_TRACE(amp);
    for (bool multiply : {false, true}) {
      SCOPED_TRACE(multiply);
      auto x = Make({1}, {1})->Cast(DataType::kBFLOAT16)->RequiresGrad();
      Ptr y;
      {
        AutocastGuard policy(
            AutocastContext{.enabled = amp,
                            .device_type = GetDevice().type(),
                            .autocast_dtype = DataType::kBFLOAT16});
        y = multiply ? x->Mul(x->Detach()) : x->Add(x->Detach());
      }
      // Mul expects BF16, Add can accept FP32. In either case, rounding
      // both branches individually would turn 257 - 256 into zero.
      auto a = y->Mul(Make({257}, {1}));
      auto b = y->Mul(Make({-256}, {1}));
      a->Add(b)->Backward(Make({1}, {1}));
      ASSERT_TRUE(x->grad());
      EXPECT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
      ExpectDense(x->grad()->Cast(DataType::kFLOAT32), {1});
    }
  }
}

TEST_P(ViewTrainingTest, AutocastCastPacksStridedGradientForSwiGLU) {
  SKIP_CPU();
  LayoutGuard guard({true, false, nullptr, true});
  auto source = Make({9, 1, 9, 2}, {1, 4});
  auto seed = source->Slice(1, 1, 4, 2);
  ASSERT_FALSE(seed->IsContiguous());
  for (bool shared : {true, false}) {
    SCOPED_TRACE(shared);
    LayoutGuard policy({.shared_views = shared});
    auto x =
        Make({0, 0, 2, 2}, {1, 4})->Cast(DataType::kBFLOAT16)->RequiresGrad();
    Ptr y;
    {
      AutocastGuard autocast(GetDevice().type(), DataType::kBFLOAT16);
      y = nn::SwiGLU().Forward({x}).front()->Cast(DataType::kFLOAT32);
    }
    y->Backward(seed);
    ExpectDense(x->grad()->Cast(DataType::kFLOAT32), {1, 2, 0, 0});
    ExpectDense(source, {9, 1, 9, 2});
  }
}

TEST_P(ViewTrainingTest, AutocastInverseViewPacksGradientForSwiGLU) {
  SKIP_CPU();
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Make({0, 0, 2, 2, 0, 0, 2, 2}, {2, 4})
               ->Cast(DataType::kBFLOAT16)
               ->RequiresGrad();
  Ptr y;
  {
    AutocastGuard autocast(GetDevice().type(), DataType::kBFLOAT16);
    y = nn::SwiGLU().Forward({x}).front()->Transpose(0, 1)->Cast(
        DataType::kFLOAT32);
  }
  y->Backward(Make({1, 2, 3, 4}, {2, 2}));
  ExpectDense(x->grad()->Cast(DataType::kFLOAT32), {1, 3, 0, 0, 2, 4, 0, 0});
}

TEST_P(ViewTrainingTest, AutocastGeluAccumulatesBeforeRounding) {
  SKIP_CPU();
  LayoutGuard guard({true, false, nullptr, true});
  auto gelu = std::make_shared<nn::NewGELU>();
  std::vector<float> values(65);
  for (int i = 0; i < 65; ++i) values[i] = (i - 32) / 16.f;
  auto x = Make(values, {1, 1, 65})->Cast(DataType::kBFLOAT16)->RequiresGrad();
  auto ref = Make(values, {1, 1, 65})->RequiresGrad();
  auto seed = Make(std::vector<float>(65, 1.f), {1, 1, 65});
  (*gelu)({ref})[0]->Backward(seed);
  Ptr out;
  {
    AutocastGuard autocast(GetDevice().type(), DataType::kBFLOAT16);
    out = (*gelu)({x->View({1, 1, 65})})[0];
  }
  ASSERT_EQ(out->Dtype(), DataType::kFLOAT32);
  out->Backward(seed);
  ASSERT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
  const auto expected = ref->grad()
                            ->Cast(DataType::kBFLOAT16)
                            ->Cast(DataType::kFLOAT32)
                            ->To(Device());
  const auto *data = static_cast<const float *>(expected.DataPtr());
  ExpectDense(x->grad()->Cast(DataType::kFLOAT32), {data, data + 65});
}

TEST_P(ViewTrainingTest, Minimal) { Train(false); }

TEST_P(ViewTrainingTest, ForcedLegacyMulPreservesAliases) { Train(true); }

TEST_P(ViewTrainingTest, SharedViewsAreTheThreadDefault) {
  EXPECT_TRUE(LayoutOptions{}.shared_views);
  EXPECT_TRUE(CurrentLayoutOptions().shared_views);
  {
    LayoutGuard legacy({.shared_views = false});
    EXPECT_FALSE(CurrentLayoutOptions().shared_views);
    bool child_shared = false;
    std::thread child(
        [&] { child_shared = CurrentLayoutOptions().shared_views; });
    child.join();
    EXPECT_TRUE(child_shared);
    EXPECT_FALSE(CurrentLayoutOptions().shared_views);
  }
  EXPECT_TRUE(CurrentLayoutOptions().shared_views);

  auto p = Parameter();
  const auto before = CurrentLayoutCounts();
  auto u = p->Slice(0, 1, 3);
  auto v = u->Transpose(0, 1);
  EXPECT_TRUE(u->SharesStorageWith(*p));
  EXPECT_TRUE(v->SharesStorageWith(*p));
  EXPECT_EQ(CurrentLayoutCounts().copies, before.copies);
  ExpectDense(v->Contiguous(), {3, 6, 4, 7, 5, 8});
  v->Backward(Make({1, 2, 3, 4, 5, 6}, {3, 2}));
  ExpectDense(p->grad(), {0, 0, 0, 1, 3, 5, 2, 4, 6, 0, 0, 0});
}

TEST_P(ViewTrainingTest, ExplicitOptOutKeepsTransformCopies) {
  auto p = Parameter();
  Ptr v;
  {
    LayoutGuard legacy({.shared_views = false});
    auto u = p->Slice(0, 1, 3);
    v = u->Transpose(0, 1);
    EXPECT_FALSE(u->SharesStorageWith(*p));
    EXPECT_FALSE(v->SharesStorageWith(*u));
    ExpectDense(v, {3, 6, 4, 7, 5, 8});
  }
  // Backward must use the policy captured during forward.
  EXPECT_TRUE(CurrentLayoutOptions().shared_views);
  v->Backward(Make({1, 2, 3, 4, 5, 6}, {3, 2}));
  ExpectDense(p->grad(), {0, 0, 0, 1, 3, 5, 2, 4, 6, 0, 0, 0});
  EXPECT_TRUE(CurrentLayoutOptions().shared_views);
}

TEST_P(ViewTrainingTest, RepeatBackwardAcceptsInverseTranspose) {
  auto p = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto repeated = p->RepeatInterleave(2, 1);
  auto v = repeated->Transpose(0, 1);
  EXPECT_TRUE(v->SharesStorageWith(*repeated));
  v->Backward(Make({1, 2, 3, 4, 5, 6, 7, 8}, {4, 2}));
  ExpectDense(p->grad(), {4, 12, 6, 14});
}

TEST_P(ViewTrainingTest, DefaultCheckpointRespectsViewPolicy) {
  for (bool shared : {false, true}) {
    LayoutGuard policy({.shared_views = shared});
    auto p = Make({1, 2, 3}, {3})->RequiresGrad();
    auto y = utils::checkpoint::Checkpoint(
                 [](const std::vector<Ptr> &in) {
                   return std::vector<Ptr>{in[0]->Mul(in[0])};
                 },
                 {p})
                 .at(0);
    ASSERT_TRUE(y->grad_fn());
    EXPECT_EQ(y->grad_fn()->type() == "Checkpoint", shared);
    y->Backward(Make({1, 2, 3}, {3}));
    ExpectDense(p->grad(), {2, 8, 18});
  }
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
  LayoutGuard legacy({.shared_views = false});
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
  LayoutGuard legacy({.shared_views = false});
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
  LayoutGuard guard({true, false, log, false});
  EXPECT_THROW(v->Transpose(0, 1), std::logic_error);
  EXPECT_THROW(v->Slice(0, 0, 2), std::logic_error);
  ASSERT_EQ(log->records.size(), 2);
  EXPECT_EQ(log->records[0].op, "TransposeFunction");
  EXPECT_EQ(log->records[1].op, "SliceFunction");
}

TEST_P(ViewTrainingTest, GradientCannotOverwriteAnotherBranchSavedInput) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto x = Make({3, 4}, {2})->RequiresGrad();
  auto w = Make({5, 7}, {2});
  p->set_grad(w->Detach());
  // The direct leaf is visited before Mul reads the saved constant.
  auto root = p->Add(x->Mul(w));
  auto seed = Make({2, -3}, {2});
  EXPECT_THROW(root->Backward(seed), std::logic_error);
  EXPECT_EQ(w->StorageVersion(), 0);
  ExpectDense(w, {5, 7});
  EXPECT_FALSE(x->grad());

  // Rejection must leave the graph intact for a valid destination.
  p->ZeroGrad();
  root->Backward(seed);
  ExpectDense(p->grad(), {2, -3});
  ExpectDense(x->grad(), {10, -21});
}

TEST_P(ViewTrainingTest, SavedStridedConstantOutlivesItsBase) {
  LayoutGuard guard({true, false, nullptr, true});
  auto x = Make({1, 2, 3, 4, 5, 6}, {2, 3})->RequiresGrad();
  std::weak_ptr<Tensor> owner, saved;
  Ptr y;
  {
    auto base = Make({1, 2, 3, 4, 5, 6, 7, 8, 9}, {3, 3});
    auto w = base->Slice(1, 1, 3)->Transpose(0, 1);
    ASSERT_TRUE(w->SharesStorageWith(*base));
    ASSERT_FALSE(w->IsContiguous());
    owner = base;
    saved = w;
    y = x->Mul(w);
    EXPECT_THROW(w->SetData(*x, 0), std::logic_error);
  }
  EXPECT_TRUE(owner.expired());
  y->Backward(Make({1, -2, 3, -4, 5, -6}, {2, 3}));
  ASSERT_TRUE(x->grad());
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  ExpectDense(x->grad(), {2, -10, 24, -12, 30, -54});
  EXPECT_TRUE(saved.expired());
}

TEST_P(ViewTrainingTest, RestoringBytesDoesNotRestoreSavedVersion) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4}, {4})->RequiresGrad();
  auto stale = p->Mul(p)->Sum(0);
  auto middle = p->Detach()->Narrow(0, 1, 2);
  ASSERT_TRUE(middle->SharesStorageWith(*p));
  middle->Fill(9.0f);
  ExpectDense(p, {1, 9, 9, 4});
  middle->CopyFrom(Make({2, 3}, {2}));
  ExpectDense(p, {1, 2, 3, 4});
  EXPECT_EQ(p->StorageVersion(), 2);

  // An unreachable stale branch must not invalidate this new forward.
  auto fresh = p->Mul(p)->Sum(0);
  ExpectDense(fresh, {30});
  fresh->Backward();
  ExpectDense(p->grad(), {2, 4, 6, 8});
  ASSERT_TRUE(p->grad());
  const auto version = p->grad()->StorageVersion();
  EXPECT_THROW(stale->Backward(), std::logic_error);
  EXPECT_EQ(p->grad()->StorageVersion(), version);
  ExpectDense(p->grad(), {2, 4, 6, 8});
}

TEST_P(ViewTrainingTest, PackedSavedValueIsIndependentOfSourceWrites) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4, 5, 6}, {2, 3})->RequiresGrad();
  auto packed = p->Transpose(0, 1)->Contiguous();
  ASSERT_FALSE(packed->SharesStorageWith(*p));
  auto y = packed->Mul(packed);
  const auto version = packed->StorageVersion();
  p->Detach()->Fill(9.0f);
  EXPECT_EQ(packed->StorageVersion(), version);
  ExpectDense(packed, {1, 4, 2, 5, 3, 6});
  y->Backward(Make({1, 2, 3, 4, 5, 6}, {3, 2}));
  ExpectDense(p->grad(), {2, 12, 30, 16, 40, 72});
}

TEST_P(ViewTrainingTest, BorrowedSavedInputRejectsBeforeFirstLeaf) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto x = Make({3, 4}, {2})->RequiresGrad();
  auto w = Make({5, 7}, {2});
  auto root = p->Add(x->Mul(w));
  auto seed = Make({2, -3}, {2});
  {
    auto read = w->ReadLayout();
    EXPECT_THROW(root->Backward(seed), std::logic_error);
    EXPECT_FALSE(p->grad());
    EXPECT_FALSE(x->grad());
  }
  root->Backward(seed);
  ExpectDense(p->grad(), {2, -3});
  ExpectDense(x->grad(), {10, -21});
}

TEST_P(ViewTrainingTest, AdamUpdatesOriginalOnceAndAllowsNextForward) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4}, {4})->RequiresGrad();
  auto left = p->Slice(0, 0, 3);
  auto right = p->Slice(0, 1, 4);
  auto seed = Make({1, -2, 3}, {3});
  left->Add(right)->Backward(seed);
  ExpectDense(p->grad(), {1, -1, 1, 3});
  auto unused = Make({9}, {1})->RequiresGrad();
  optimizers::Adam adam(NamedParameterList{{"p", p}, {"p", p}, {"q", unused}},
                        .125f, .5f, .5f);
  EXPECT_EQ(adam.NamedParameters().size(), 2);
  const auto state = adam.StateDict();
  ASSERT_EQ(state.size(), 5);
  EXPECT_EQ(state.at("adam.m.q")->Dims(), unused->Dims());
  EXPECT_EQ(state.at("adam.v.q")->Dims(), unused->Dims());
  EXPECT_THROW(optimizers::Adam(NamedParameterList{{"p", p}, {"q", p}}),
               std::invalid_argument);
  EXPECT_THROW(optimizers::Adam(NamedParameterList{{"p", p}, {"p", unused}}),
               std::invalid_argument);
  adam.Step();
  EXPECT_EQ(p->StorageVersion(), 1);
  EXPECT_FALSE(p->HasExternalWriter());
  ExpectDense(p, {.875f, 2.125f, 2.875f, 3.875f});
  ExpectDense(unused, {9});
  EXPECT_EQ(unused->StorageVersion(), 0);
  ExpectDense(state.at("adam.m.q"), {0});
  ExpectDense(state.at("adam.v.q"), {0});
  ExpectDense(state.at("adam.m.p"), {.5f, -.5f, .5f, 1.5f});
  ExpectDense(state.at("adam.v.p"), {.5f, .5f, .5f, 4.5f});
  adam.ZeroGrad();
  p->Mul(p)->Sum(0)->Backward();
  ExpectDense(p->grad(), {1.75f, 4.25f, 5.75f, 7.75f});
}

TEST_P(ViewTrainingTest, AdamChecksAllStateAndGradientsBeforeStep) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  optimizers::Adam adam(std::vector<Ptr>{p, q, q}, .125f, .5f, .5f);
  EXPECT_EQ(adam.NamedParameters().size(), 2);
  auto state = adam.StateDict();
  auto step = [&]() {
    return *static_cast<const int64_t *>(
        adam.StateDict().at("adam.t")->ReadLayout().data);
  };
  p->set_grad(Make({1, -2}, {2}));
  q->set_grad(state.at("adam.m.0")->Detach());
  EXPECT_THROW(adam.Step(), std::logic_error);
  EXPECT_EQ(step(), 0);
  ExpectDense(p, {1, 2});
  ExpectDense(state.at("adam.m.0"), {0, 0});
  auto bucket = Make({99, -3, 99, 4}, {4});
  q->set_grad(bucket->Slice(0, 1, 4, 2));
  {
    auto read = state.at("adam.v.1")->ReadLayout();
    EXPECT_THROW(adam.Step(), std::logic_error);
  }
  EXPECT_EQ(step(), 0);
  EXPECT_EQ(p->StorageVersion(), 0);
  ExpectDense(state.at("adam.v.0"), {0, 0});
  adam.Step();
  EXPECT_EQ(step(), 1);
  ExpectDense(p, {.875f, 2.125f});
  ExpectDense(q, {3.125f, 3.875f});
  ExpectDense(state.at("adam.m.1"), {-1.5f, 2});
  ExpectDense(state.at("adam.v.1"), {4.5f, 8});
  ExpectDense(bucket, {99, -3, 99, 4});
}

TEST_P(ViewTrainingTest, OverlappingBranchesWithPackedReshapeAndPartialSplit) {
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    for (bool scalar : {false, true}) {
      SCOPED_TRACE(scalar);
      LayoutGuard guard({true, legacy, nullptr, true});
      auto p = Make({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, {5, 3})
                   ->RequiresGrad();
      auto b = Make({2, -1, 3}, {1, 3})->RequiresGrad();
      auto unused = Make({11}, {1})->RequiresGrad();
      optimizers::SGD opt(
          NamedParameterList{{"p", p}, {"b", b}, {"p", p}, {"unused", unused}},
          .125f);
      const auto p_data = p->ReadLayout().data;
      const auto b_data = b->ReadLayout().data;
      auto t = p->Slice(0, 1, 3)->Transpose(0, 1);
      auto a = t->Reshape({2, 3});
      auto parts = p->Split(2);
      auto r = parts.at(1);
      auto ignored = parts.at(2)->Mul(unused->Expand({1, 3}));
      auto scale = b->Expand({2, 3});
      ASSERT_TRUE(t->SharesStorageWith(*p));
      ASSERT_FALSE(a->SharesStorageWith(*p));
      ASSERT_TRUE(r->SharesStorageWith(*p));
      ASSERT_TRUE(scale->SharesStorageWith(*b));
      auto y = a->Mul(scale)->Add(r->Mul(r));
      ExpectDense(y, {42, 43, 76, 95, 95, 145});
      auto weights = Make({99, 99, 1, 4, -2, 5, 3, -6}, {4, 2});
      auto seed = weights->Slice(0, 1, 4)->Transpose(0, 1);
      ASSERT_FALSE(seed->IsContiguous());
      if (scalar) {
        auto loss = y->Mul(seed)->Sum(-1)->Sum(-1);
        ExpectDense(loss, {169});
        loss->Backward();
      } else {
        y->Backward(seed);
      }

      // Row 2 receives [2,8,-18] through a and [12,-28,48] through r.
      auto dp = p->grad();
      auto db = b->grad();
      ASSERT_TRUE(dp);
      ASSERT_TRUE(db);
      EXPECT_EQ(dp->Dims(), p->Dims());
      EXPECT_EQ(db->Dims(), b->Dims());
      ExpectDense(dp, {0, 0, 0, 2, 9, -5, 14, -20, 30, 72, 100, -132, 0, 0, 0});
      ExpectDense(db, {31, 13, -36});
      EXPECT_FALSE(unused->grad());
      EXPECT_FALSE(ignored->grad());
      ExpectDense(p, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14});
      ExpectDense(b, {2, -1, 3});
      EXPECT_EQ(p->StorageVersion(), 0);
      EXPECT_EQ(b->StorageVersion(), 0);
      opt.Step();
      EXPECT_EQ(p->ReadLayout().data, p_data);
      EXPECT_EQ(b->ReadLayout().data, b_data);
      EXPECT_EQ(p->StorageVersion(), 1);
      EXPECT_EQ(b->StorageVersion(), 1);
      ExpectDense(p, {0, 1, 2, 2.75f, 2.875f, 5.625f, 4.25f, 9.5f, 4.25f, 0,
                      -2.5f, 27.5f, 12, 13, 14});
      ExpectDense(b, {-1.875f, -2.625f, 7.5f});
      ExpectDense(r, {4.25f, 9.5f, 4.25f, 0, -2.5f, 27.5f});
      ExpectDense(a, {3, 6, 4, 7, 5, 8});
      EXPECT_EQ(unused->StorageVersion(), 0);
      ExpectDense(unused, {11});
      opt.ZeroGrad(false);
      EXPECT_EQ(p->grad(), dp);
      EXPECT_EQ(b->grad(), db);
      ExpectDense(dp, std::vector<float>(15));
      ExpectDense(db, {0, 0, 0});
      EXPECT_FALSE(unused->grad());
      opt.ZeroGrad();
      EXPECT_FALSE(p->grad());
      EXPECT_FALSE(b->grad());
      ExpectDense(weights, {99, 99, 1, 4, -2, 5, 3, -6});
    }
  }
}

TEST_P(ViewTrainingTest, AdamRejectsStateAliasBeforeZeroingGradients) {
  auto p = Make({1, 2}, {2})->RequiresGrad();
  optimizers::Adam adam(std::vector<Ptr>{p});
  auto m = adam.StateDict().at("adam.m.0");
  m->Fill(3);
  p->set_grad(m->Detach());
  EXPECT_THROW(adam.ZeroGrad(false), std::logic_error);
  adam.ZeroGrad();
  EXPECT_FALSE(p->grad());
  ExpectDense(m, {3, 3});
}

TEST_P(ViewTrainingTest, AdamDistinguishesCancellationFromMissingGradient) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({1, 2}, {2})->RequiresGrad();
  auto empty =
      std::make_shared<Tensor>(Shape{0}, DataType::kFLOAT32, GetDevice())
          ->RequiresGrad();
  optimizers::Adam adam(std::vector<Ptr>{p, q, empty}, .125f, .5f, .5f);
  auto state = adam.StateDict();
  p->Add(q)->Backward(Make({2, -4}, {2}));
  adam.Step();
  adam.ZeroGrad();
  p->Expand({2, 2})->Backward(Make({1, -3, -1, 3}, {2, 2}));
  empty->Backward(
      std::make_shared<Tensor>(Shape{0}, DataType::kFLOAT32, GetDevice()));
  ExpectDense(p->grad(), {0, 0});
  EXPECT_FALSE(q->grad());
  ASSERT_TRUE(empty->grad());
  EXPECT_EQ(empty->grad()->Dims(), empty->Dims());
  adam.Step();
  ExpectDense(state.at("adam.m.0"), {.5f, -1});
  ExpectDense(state.at("adam.m.1"), {1, -2});
  ExpectDense(q, {.875f, 2.125f});
  EXPECT_EQ(p->StorageVersion(), 2);
  EXPECT_EQ(q->StorageVersion(), 1);
  EXPECT_EQ(empty->StorageVersion(), 0);
}

TEST_P(ViewTrainingTest, AdamChecksDtypeBeforeUpdatingEarlierParameter) {
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->Cast(DataType::kFLOAT16)->RequiresGrad();
  optimizers::Adam adam(std::vector<Ptr>{p, q}, .125f, .5f, .5f);
  auto step = [&]() {
    return *static_cast<const int64_t *>(
        adam.StateDict().at("adam.t")->ReadLayout().data);
  };
  p->set_grad(Make({2, -4}, {2}));
  q->set_grad(Make({1, -1}, {2})->Cast(DataType::kFLOAT16));
  if (IsAccelerator()) {
    adam.Step();
    EXPECT_EQ(step(), 1);
    ExpectDense(p, {.875f, 2.125f});
    ExpectDense(q->Cast(DataType::kFLOAT32), {2.875f, 4.125f});
  } else {
    EXPECT_THROW(adam.Step(), std::logic_error);
    EXPECT_EQ(step(), 0);
    EXPECT_EQ(p->StorageVersion(), 0);
    ExpectDense(p, {1, 2});
    ExpectDense(adam.StateDict().at("adam.m.0"), {0, 0});
  }
}

TEST_P(ViewTrainingTest, BorrowedSeedRejectsBeforeConsumingViewGraph) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto y = p->Transpose(0, 1);
  auto seed = Make({5, -6, 7, -8}, {2, 2});
  {
    auto read = seed->ReadLayout();
    EXPECT_THROW(y->Backward(seed), std::logic_error);
    EXPECT_FALSE(p->grad());
  }
  y->Backward(seed);
  ASSERT_TRUE(p->grad());
  ExpectDense(p->grad(), {5, 7, -6, -8});
}

TEST_P(ViewTrainingTest, AdamRejectsNonContiguousAndInvalidSkippedParameter) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto base = Make({5, 6, 7, 8}, {2, 2});
  auto noncontig = base->Transpose(0, 1)->Detach()->RequiresGrad();
  ASSERT_FALSE(noncontig->IsContiguous());
  optimizers::Adam adam(std::vector<Ptr>{p, noncontig}, .125f, .5f, .5f);
  auto step = [&]() {
    return *static_cast<const int64_t *>(
        adam.StateDict().at("adam.t")->ReadLayout().data);
  };
  p->set_grad(Make({2, -4, 6, -8}, {2, 2}));
  EXPECT_FALSE(noncontig->grad());
  EXPECT_THROW(adam.Step(), std::logic_error);
  EXPECT_EQ(step(), 0);
  EXPECT_EQ(p->StorageVersion(), 0);
  ExpectDense(p, {1, 2, 3, 4});
  ExpectDense(adam.StateDict().at("adam.m.0"), {0, 0, 0, 0});

  // A skipped parameter with unsupported dtype must also fail preflight on CPU.
  auto half = Make({3, 4}, {2})->Cast(DataType::kFLOAT16)->RequiresGrad();
  const auto half_version = half->StorageVersion();
  auto p2 = Make({1, 2}, {2})->RequiresGrad();
  optimizers::Adam mixed(std::vector<Ptr>{p2, half}, .125f, .5f, .5f);
  auto mixed_step = [&]() {
    return *static_cast<const int64_t *>(
        mixed.StateDict().at("adam.t")->ReadLayout().data);
  };
  p2->set_grad(Make({2, -4}, {2}));
  EXPECT_FALSE(half->grad());
  if (IsAccelerator()) {
    mixed.Step();
    EXPECT_EQ(mixed_step(), 1);
    ExpectDense(p2, {.875f, 2.125f});
    EXPECT_EQ(half->StorageVersion(), half_version);
    ExpectDense(half->Cast(DataType::kFLOAT32), {3, 4});
  } else {
    EXPECT_THROW(mixed.Step(), std::logic_error);
    EXPECT_EQ(mixed_step(), 0);
    EXPECT_EQ(p2->StorageVersion(), 0);
    ExpectDense(p2, {1, 2});
  }
}

namespace {
class ScaledPairFunction final : public autograd::Function {
 public:
  ScaledPairFunction() : Function("ScaledPair", StrideSupport::kAlways) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {inputs[0]->Mul(2.0f), inputs[0]->Mul(3.0f)};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    return {grad_outputs[0]->Mul(2.0f)->Add(grad_outputs[1]->Mul(3.0f))};
  }
};
}  // namespace

TEST_P(ViewTrainingTest, SharedViewsValidatesMultiOutputFunctionSlots) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3}, {3})->RequiresGrad();
  auto outs = std::make_shared<ScaledPairFunction>()->Apply({p});
  auto w0 = Make({1, -2, 4}, {3});
  auto w1 = Make({-3, 5, 2}, {3});
  auto loss = outs[0]->Mul(w0)->Add(outs[1]->Mul(w1))->Sum(-1);
  loss->Backward();
  // dL/dp = 2 * w0 + 3 * w1 = [2 - 9, -4 + 15, 8 + 6] = [-7, 11, 14].
  ExpectDense(p->grad(), {-7, 11, 14});

  // Using only slot 0 (even twice) leaves slot 1 missing and must be rejected
  // before modifying p->grad().
  auto outs2 = std::make_shared<ScaledPairFunction>()->Apply({p});
  auto partial = outs2[0]->Add(outs2[0])->Sum(-1);
  EXPECT_THROW(partial->Backward(), std::logic_error);
  ExpectDense(p->grad(), {-7, 11, 14});
}

TEST_P(ViewTrainingTest, SavedOutputCastFromAndExternalWriterAreProtected) {
  LayoutGuard guard({true, false, nullptr, true});
  auto seed = Make({2, -3}, {2});

  // Saved output (Tanh saves its output tensor) detects detached alias write.
  {
    auto p = Make({1, 2}, {2})->RequiresGrad();
    auto x = Make({0.5f, -0.5f}, {2})->RequiresGrad();
    auto t = x->Tanh();
    auto root = p->Add(t);
    t->Detach()->Fill(0.25f);
    EXPECT_THROW(root->Backward(seed), std::logic_error);
    EXPECT_FALSE(p->grad());
    EXPECT_FALSE(x->grad());
  }

  // CastFrom on a detached alias bumps version and rejects before first leaf.
  {
    auto p = Make({1, 2}, {2})->RequiresGrad();
    auto x = Make({3, 4}, {2})->RequiresGrad();
    auto w = Make({5, 7}, {2});
    auto root = p->Add(x->Mul(w));
    w->Detach()->CastFrom(*Make({6, 8}, {2}));
    EXPECT_THROW(root->Backward(seed), std::logic_error);
    EXPECT_FALSE(p->grad());
    EXPECT_FALSE(x->grad());
  }

  // Mutable DataPtr() after forward marks external writer without version bump.
  {
    auto p = Make({1, 2}, {2})->RequiresGrad();
    auto x = Make({3, 4}, {2})->RequiresGrad();
    auto w = Make({5, 7}, {2});
    auto root = p->Add(x->Mul(w));
    EXPECT_EQ(w->StorageVersion(), 0);
    (void)w->DataPtr();
    EXPECT_EQ(w->StorageVersion(), 0);
    EXPECT_TRUE(w->HasExternalWriter());
    EXPECT_THROW(root->Backward(seed), std::logic_error);
    EXPECT_FALSE(p->grad());
    EXPECT_FALSE(x->grad());
  }

  // Copying Reshape produces an independent buffer unaffected by source writes.
  {
    auto p = Make({1, 2, 3, 4, 5, 6}, {2, 3})->RequiresGrad();
    auto packed = p->Transpose(0, 1)->Reshape({2, 3});
    ASSERT_FALSE(packed->SharesStorageWith(*p));
    auto y = packed->Mul(packed);
    p->Detach()->Fill(9.0f);
    y->Backward(Make({1, 2, 3, 4, 5, 6}, {2, 3}));
    ExpectDense(p->grad(), {2, 12, 30, 16, 40, 72});
  }
}

TEST_P(ViewTrainingTest, ReviewMaskProtectsSavedValue) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto mask = Make({1, 0, 0, 1}, {2, 2});
  auto seed = Make({1, 2, 3, 4}, {2, 2});
  auto y = p->MaskedFill(mask, 0);
  mask->Detach()->Fill(0);
  EXPECT_THROW(y->Backward(seed), std::logic_error);
  EXPECT_FALSE(p->grad());

  auto fresh = p->MaskedFill(mask, 0);
  fresh->Backward(seed);
  ExpectDense(p->grad(), {1, 2, 3, 4});
}

TEST_P(ViewTrainingTest, ReviewCheckpointProtectsSavedSlice) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4}, {4})->RequiresGrad();
  auto y = utils::checkpoint::Checkpoint(
               [](const std::vector<Ptr> &in) {
                 return std::vector<Ptr>{in[0]->Mul(in[0])};
               },
               {p->Slice(0, 1, 3)}, true)
               .at(0);
  p->Detach()->Fill(0);
  EXPECT_THROW(y->Backward(Make({2, 3}, {2})), std::logic_error);
  EXPECT_FALSE(p->grad());
}

TEST_P(ViewTrainingTest, ReviewCheckpointChecksSiblingGradAlias) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  auto w = Make({5, 7}, {2});
  auto y = utils::checkpoint::Checkpoint(
               [](const std::vector<Ptr> &in) {
                 return std::vector<Ptr>{in[0]->Mul(in[1])};
               },
               {p, w}, true)
               .at(0);
  auto root = q->Add(y);
  auto seed = Make({2, -3}, {2});
  q->set_grad(w->Detach());
  ASSERT_THROW(root->Backward(seed), std::logic_error);
  EXPECT_FALSE(p->grad());
  EXPECT_EQ(w->StorageVersion(), 0);
  ExpectDense(w, {5, 7});
  q->ZeroGrad();
  root->Backward(seed);
  ExpectDense(p->grad(), {10, -21});
  ExpectDense(q->grad(), {2, -3});
}

TEST_P(ViewTrainingTest, ReviewRuntimeFailureLeavesGradientsUntouched) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto q = Make({5, 6, 7, 8}, {2, 2})->RequiresGrad();
  auto seed = Make({1, -2, 3, -4}, {2, 2});
  auto dp = Make({4, 3, 2, 1}, {2, 2});
  p->set_grad(dp);
  auto root = p->Add(nn::function::Tril(q, 0)->Transpose(0, 1));
  EXPECT_THROW(root->Backward(seed), std::logic_error);
  EXPECT_EQ(p->grad(), dp);
  EXPECT_EQ(dp->StorageVersion(), 0);
  ExpectDense(dp, {4, 3, 2, 1});
  EXPECT_FALSE(q->grad());
}

TEST_P(ViewTrainingTest, ReviewNestedFailureRestoresPendingContribution) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto q = Make({5, 6, 7, 8}, {2, 2})->RequiresGrad();
  auto seed = Make({1, -2, 3, -4}, {2, 2});
  auto inner = p->Add(nn::function::Tril(q, 0)->Transpose(0, 1));
  auto twice = p->Mul(2.0f);
  auto hook = twice->grad_fn()->RegisterBackwardPreHook(
      [&](autograd::Function *, const std::vector<Ptr> &) {
        // The outer root already contributed one edge to p.
        EXPECT_THROW(inner->Backward(seed), std::logic_error);
        EXPECT_FALSE(p->grad());
      });
  p->Add(twice)->Backward(seed);
  ExpectDense(p->grad(), {3, -6, 9, -12});
  EXPECT_FALSE(q->grad());
  ExpectDense(seed, {1, -2, 3, -4});
}

TEST_P(ViewTrainingTest, ReviewLeafRootRejectsGradAliasingSeed) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto seed = Make({3, 4}, {2});
  p->set_grad(seed->Detach());
  EXPECT_THROW(p->Backward(seed), std::logic_error);
  EXPECT_EQ(seed->StorageVersion(), 0);
  ExpectDense(seed, {3, 4});
}

TEST_P(ViewTrainingTest, ReviewReentrantLeafPublishesOnlyOnce) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  const auto y = utils::checkpoint::Checkpoint(
                     [p](const std::vector<Ptr> &in) {
                       return std::vector<Ptr>{p->Mul(in[0])};
                     },
                     {q}, true)
                     .at(0);
  auto seed = Make({2, -3}, {2});
  p->Add(y)->Backward(seed);
  ExpectDense(p->grad(), {8, -15});
  ExpectDense(q->grad(), {2, -6});
  ExpectDense(seed, {2, -3});
}

TEST_P(ViewTrainingTest, ReviewRuntimeMissingSlotRejectsBeforeLeafUpdates) {
  LayoutGuard guard({true, false, nullptr, true});
  for (int used : {0, 1}) {
    auto p = Make({1, 2}, {2})->RequiresGrad();
    auto q = Make({3, 4}, {2})->RequiresGrad();
    auto outputs = std::make_shared<ScaledPairFunction>()->Apply({p});
    auto y = utils::checkpoint::Checkpoint(
                 [used](const std::vector<Ptr> &in) {
                   return std::vector<Ptr>{in[used]->Mul(3.f)};
                 },
                 outputs, true)
                 .at(0);
    auto root = q->Add(y);
    EXPECT_THROW(root->Backward(Make({2, -3}, {2})), std::logic_error);
    EXPECT_FALSE(p->grad());
    EXPECT_FALSE(q->grad());
    q->Mul(2.f)->Backward(Make({1, -2}, {2}));
    ExpectDense(q->grad(), {2, -4});
  }
}

TEST_P(ViewTrainingTest, ReviewReentrantCapturedLeafWaitsForOuterGraph) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto q = Make({5, 6, 7, 8}, {2, 2})->RequiresGrad();
  auto r = Make({2, 3, 4, 5}, {2, 2})->RequiresGrad();
  auto seed = Make({1, -2, 3, -4}, {2, 2});
  auto branch = [&]() {
    return utils::checkpoint::Checkpoint(
               [p](const std::vector<Ptr> &in) {
                 return std::vector<Ptr>{p->Mul(in[0])};
               },
               {q}, true)
        .at(0);
  };
  auto root = branch()->Add(nn::function::Tril(r, 0)->Transpose(0, 1));
  EXPECT_THROW(root->Backward(seed), std::logic_error);
  EXPECT_FALSE(p->grad());
  EXPECT_FALSE(q->grad());
  EXPECT_FALSE(r->grad());
  branch()->Add(branch())->Backward(seed);
  ExpectDense(p->grad(), {10, -24, 42, -64});
  ExpectDense(q->grad(), {2, -8, 18, -32});
}

TEST_P(ViewTrainingTest, ReviewCapturedGradientCannotOverwriteOuterSavedValue) {
  LayoutGuard guard({true, false, nullptr, true});
  for (bool first : {false, true}) {
    auto p = Make({1, 2}, {2})->RequiresGrad();
    auto q = Make({3, 4}, {2})->RequiresGrad();
    auto r = Make({5, 6}, {2})->RequiresGrad();
    auto w = Make({7, 8}, {2});
    p->set_grad(w->Detach());
    auto y = utils::checkpoint::Checkpoint(
                 [p](const std::vector<Ptr> &in) {
                   return std::vector<Ptr>{p->Mul(in[0])};
                 },
                 {q}, true)
                 .at(0);
    auto z = r->Mul(w);
    auto root = first ? y->Add(z) : z->Add(y);
    EXPECT_THROW(root->Backward(Make({2, -3}, {2})), std::logic_error);
    EXPECT_EQ(w->StorageVersion(), 0);
    ExpectDense(w, {7, 8});
    EXPECT_FALSE(q->grad());
    EXPECT_FALSE(r->grad());
  }
}

TEST_P(ViewTrainingTest, StagingPreservesLeafCompletionOrder) {
  class Record final : public autograd::PostAccumulateGradHook {
   public:
    Record(std::vector<int> &order, int id) : order_(order), id_(id) {}
    void operator()(const Ptr &) override { order_.push_back(id_); }

   private:
    std::vector<int> &order_;
    int id_;
  };
  LayoutGuard guard({true, false, nullptr, true});
  std::vector<int> order;
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  p->RegisterPostAccumulateGradHook(std::make_shared<Record>(order, 1));
  q->RegisterPostAccumulateGradHook(std::make_shared<Record>(order, 2));
  auto seed = Make({2, -3}, {2});
  p->Add(q)->Backward(seed);
  EXPECT_EQ(order, (std::vector<int>{1, 2}));
  order.clear();
  // Direct leaves are ready before contributions via non-leaf edges.
  p->Mul(2.f)->Add(q)->Backward(seed);
  EXPECT_EQ(order, (std::vector<int>{2, 1}));
  order.clear();
  // The last contribution to p, not its first visit, makes p ready.
  p->Add(p->Add(q))->Backward(seed);
  EXPECT_EQ(order, (std::vector<int>{1, 2}));
  ExpectDense(p->grad(), {10, -15});
  ExpectDense(q->grad(), {6, -9});
}

TEST_P(ViewTrainingTest, ReviewMutablePreHookIsolatedFromSiblingAndSeed) {
  class FillHook final : public autograd::PreAccumulateGradHook {
   public:
    void operator()(const std::shared_ptr<Tensor> &grad) override {
      grad->Fill(9);
    }
  };
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  auto seed = Make({5, 6}, {2});
  p->RegisterPreAccumulateGradHook(std::make_shared<FillHook>());
  p->Add(q)->Backward(seed);
  ExpectDense(p->grad(), {9, 9});
  ExpectDense(q->grad(), {5, 6});
  EXPECT_EQ(seed->StorageVersion(), 0);
  ExpectDense(seed, {5, 6});
}

TEST_P(ViewTrainingTest, ReviewBypassPreHookIsolatedFromSiblingAndSeed) {
  class BypassFillHook final : public autograd::PreAccumulateGradHook {
   public:
    bool TryBypassAccumulate(const std::shared_ptr<Tensor> &,
                             const std::shared_ptr<Tensor> &grad, bool,
                             float) override {
      grad->Fill(9);
      captured = grad;
      return true;
    }

    void operator()(const std::shared_ptr<Tensor> &) override {
      ADD_FAILURE() << "operator() must not run when bypassed";
    }

    Ptr captured;
  };
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto q = Make({3, 4}, {2})->RequiresGrad();
  auto seed = Make({5, 6}, {2});
  auto hook = std::make_shared<BypassFillHook>();
  p->RegisterPreAccumulateGradHook(hook);
  p->Add(q)->Backward(seed);
  EXPECT_FALSE(p->grad());
  ExpectDense(hook->captured, {9, 9});
  ExpectDense(q->grad(), {5, 6});
  EXPECT_EQ(seed->StorageVersion(), 0);
  ExpectDense(seed, {5, 6});
}

TEST_P(ViewTrainingTest, ReviewLeafRootRejectsBorrowedSeed) {
  LayoutGuard guard({true, false, nullptr, true});
  auto p = Make({1, 2}, {2})->RequiresGrad();
  auto seed = Make({3, 4}, {2});
  {
    auto borrowed = seed->ReadLayout();
    EXPECT_THROW(p->Backward(seed), std::logic_error);
  }
  EXPECT_FALSE(p->grad());
  p->Backward(seed);
  ExpectDense(p->grad(), {3, 4});
}

TEST_P(ViewTrainingTest, ReviewMaskSiblingAliasAndReleaseAfterBackward) {
  LayoutGuard guard({true, false, nullptr, true});
  {
    auto p = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
    auto q = Make({5, 6, 7, 8}, {2, 2})->RequiresGrad();
    auto mask = Make({1, 0, 0, 1}, {2, 2});
    auto root = q->Add(p->MaskedFill(mask, 0));
    auto seed = Make({2, 3, 4, 5}, {2, 2});
    q->set_grad(mask->Detach());
    ASSERT_THROW(root->Backward(seed), std::logic_error);
    EXPECT_FALSE(p->grad());
    EXPECT_EQ(mask->StorageVersion(), 0);
    ExpectDense(mask, {1, 0, 0, 1});
    q->ZeroGrad();
    root->Backward(seed);
    ExpectDense(p->grad(), {0, 3, 4, 0});
    ExpectDense(q->grad(), {2, 3, 4, 5});
  }
  {
    auto p = Make({1, 2, 3, 4}, {2, 2})->RequiresGrad();
    auto mask = Make({1, 0, 0, 1}, {2, 2});
    auto y = p->MaskedFill(mask, 0);
    std::weak_ptr<Tensor> weak_mask = mask;
    mask.reset();
    ASSERT_FALSE(weak_mask.expired());
    y->Backward(Make({2, 3, 4, 5}, {2, 2}));
    ExpectDense(p->grad(), {0, 3, 4, 0});
    EXPECT_TRUE(weak_mask.expired());
  }
}

TEST_P(ViewTrainingTest, ReviewCheckpointUnusedInputPreservesSibling) {
  for (bool shared_views : {false, true}) {
    for (bool first : {false, true}) {
      SCOPED_TRACE(shared_views ? (first ? "shared/first" : "shared/second")
                                : (first ? "legacy/first" : "legacy/second"));
      LayoutGuard guard({shared_views, false, nullptr, shared_views});
      auto p = Make({1, 2}, {2})->RequiresGrad();
      auto q = Make({3, 4}, {2})->RequiresGrad();
      auto unused = Make({5, 6}, {2})->RequiresGrad();
      auto branch = q->Mul(2.f);
      auto dead_q = q->Mul(5.f);
      auto dead_unused = unused->Mul(4.f);
      auto second_graph = q->Mul(3.f);
      auto y = utils::checkpoint::Checkpoint(
                   [](const std::vector<Ptr> &in) {
                     return std::vector<Ptr>{in[0]->Mul(3.f)};
                   },
                   {p, q, branch, dead_q, unused, dead_unused}, true)
                   .at(0);
      auto other = q->Add(branch);
      auto root = first ? y->Add(other) : other->Add(y);
      root->Backward(Make({2, -3}, {2}));
      ExpectDense(p->grad(), {6, -9});
      ExpectDense(q->grad(), {6, -9});
      EXPECT_FALSE(unused->grad());

      // A live sibling graph sharing q's accumulator must not see stale state.
      q->ZeroGrad(true);
      second_graph->Backward(Make({1, -2}, {2}));
      ExpectDense(q->grad(), {3, -6});
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(ViewTrainingTest);
}  // namespace infini_train
