#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/comm.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/ddp/reducer.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/view_mode.h"

#include "tests/common/test_utils.h"
#include "tests/view/view_test_utils.h"

using namespace infini_train;
using infini_train::test::ExpectValues;
using infini_train::test::Iota;
using infini_train::test::MakeTensor;
using infini_train::test::ReferenceGather;

namespace {
using Shape = std::vector<int64_t>;

std::shared_ptr<Tensor> Leaf(const std::vector<float> &values,
                             const Shape &dims, Device device) {
  auto t = MakeTensor(values, dims, device);
  t->RequiresGrad();
  return t;
}
}  // namespace

class ViewBackwardTest : public infini_train::test::InfiniTrainTest {
 protected:
  void SetUp() override { LayoutFeedback::Instance().Reset(); }
  ViewModeGuard mode_{ViewMode::kStrided};
};

TEST_P(ViewBackwardTest, LinearBiasKeepsFullPrecisionBeforeGradientCast) {
  const auto device = GetDevice();
  const bool low_precision = device.IsPrivateUse1();
  auto make_leaf = [&](const std::vector<float> &values, const Shape &shape) {
    auto t = MakeTensor(values, shape, device);
    if (low_precision) {
      t = std::make_shared<Tensor>(t->To(DataType::kBFLOAT16));
    }
    return t->RequiresGrad();
  };
  auto x = make_leaf({1, 0, 0, 1}, {2, 2});
  auto w = make_leaf({1, 0, 0, 1}, {2, 2});
  auto b = make_leaf({0, 0}, {2});
  auto linear = std::make_shared<autograd::Linear>();
  auto y = linear->Apply({x, w, b})[0];
  ASSERT_TRUE(y->requires_grad());
  // 1 + 2^-10 rounds to 1 in BF16. Bias still receives the original dY.
  constexpr float kEps = 1.f / 1024.f;
  auto dy = MakeTensor({1.f + kEps, 2, -1, 3}, {2, 2}, device);
  auto grads = linear->Backward({dy});
  ASSERT_EQ(grads.size(), 3);
  const float dx = low_precision ? 1.f : 1.f + kEps;
  ExpectValues(grads[0], {dx, 2, -1, 3});
  ExpectValues(grads[1], {dx, -1, 2, 3});
  ExpectValues(grads[2], {kEps, 5});
  ExpectValues(dy, {1.f + kEps, 2, -1, 3});
}

namespace {
bool ReplayEnabled(Device device, int bit) {
  const char *value = std::getenv("INFINITRAIN_MACA_SAVED_REPLAY");
  return device.IsPrivateUse1() &&
         core::GetPrivateUse1BackendName() == "maca" && value &&
         value[0] >= '1' && value[0] <= '7' && !value[1] &&
         ((value[0] - '0') & bit);
}
}  // namespace

TEST_P(ViewBackwardTest, SavedReplayWeightPreservesGradient) {
  const auto device = GetDevice();
  const bool bf16 =
      device.IsPrivateUse1() && core::GetPrivateUse1BackendName() == "maca";
  const float offset = bf16 ? 1.f / 1024.f : 0.f;
  auto x = Leaf({1, 2, 3, 4}, {2, 2}, device);
  auto w = Leaf({1 + offset, -1, 2, 0}, {2, 2}, device);
  AutocastGuard autocast(device.type(),
                         bf16 ? DataType::kBFLOAT16 : DataType::kFLOAT32);
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
  autocast.Disable();
  auto dy = MakeTensor({1, 2, -1, 3}, {2, 2}, device);
  if (bf16) {
    dy = std::make_shared<Tensor>(dy->To(DataType::kBFLOAT16));
  }
  y->Backward(dy);
  ASSERT_TRUE(x->grad());
  ASSERT_TRUE(w->grad());
  ExpectValues(x->grad(), {5, -1, 5, 1});
  ExpectValues(w->grad(), {-2, -2, 11, 16});
  ExpectValues(w, {1 + offset, -1, 2, 0});
}

TEST_P(ViewBackwardTest, SavedReplaySwiGLUReleasesActivation) {
  const auto device = GetDevice();
  auto x = Leaf({0, 0, 2, 4, 0, 0, -2, 6}, {2, 4}, device);
  auto w = Leaf({1, 0, 0, 1}, {2, 2}, device);
  auto gate = std::make_shared<autograd::SwiGLU>()->Apply({x})[0];
  std::weak_ptr<Tensor> previous = gate;
  auto y = std::make_shared<autograd::Linear>()->Apply({gate, w})[0];
  gate.reset();
  EXPECT_EQ(previous.expired(), ReplayEnabled(device, 2));
  y->Backward(MakeTensor({1, 1, 1, 1}, {2, 2}, device));
  ASSERT_TRUE(x->grad());
  ASSERT_TRUE(w->grad());
  ExpectValues(x->grad(), {1, 2, 0, 0, -1, 3, 0, 0});
  ExpectValues(w->grad(), {0, 0, 0, 0});
}

TEST_P(ViewBackwardTest, SavedReplayBroadcastProductUsesOriginalScales) {
  const auto device = GetDevice();
  auto x = Leaf({1, 2, 3, 4}, {2, 2}, device);
  auto scale = Leaf({2, 3}, {2, 1}, device);
  auto w = Leaf({1, 4}, {1, 2}, device);
  auto normalized = std::make_shared<autograd::Mul>()->Apply({x, scale})[0];
  std::weak_ptr<Tensor> previous = normalized;
  auto y = std::make_shared<autograd::Mul>()->Apply({normalized, w})[0];
  normalized.reset();
  EXPECT_EQ(previous.expired(), ReplayEnabled(device, 4));
  ExpectValues(y, {2, 16, 9, 48});
  y->Backward(MakeTensor({1, 1, 1, 1}, {2, 2}, device));
  ASSERT_TRUE(x->grad());
  ASSERT_TRUE(w->grad());
  ASSERT_TRUE(scale->grad());
  ExpectValues(x->grad(), {2, 8, 3, 12});
  ExpectValues(scale->grad(), {9, 19});
  ExpectValues(w->grad(), {11, 16});
}

TEST_P(ViewBackwardTest, SavedReplayRespectsCustomHooks) {
  const auto device = GetDevice();
  auto x = Leaf({1, 2, 3, 4}, {2, 2}, device);
  auto scale = Leaf({2, 3}, {2, 1}, device);
  auto w = Leaf({1, 4}, {1, 2}, device);
  auto normalized = std::make_shared<autograd::Mul>()->Apply({x, scale})[0];
  int packed = 0, unpacked = 0;
  std::shared_ptr<Tensor> y;
  {
    autograd::FunctionCtx::SavedTensorHooksGuard guard(
        {[&](const std::shared_ptr<Tensor> &t) -> std::shared_ptr<void> {
           ++packed;
           return t;
         },
         [&](const std::shared_ptr<void> &p) {
           ++unpacked;
           return std::static_pointer_cast<Tensor>(p);
         }});
    y = std::make_shared<autograd::Mul>()->Apply({normalized, w})[0];
  }
  EXPECT_EQ(packed, 2);
  y->Backward(MakeTensor({1, 1, 1, 1}, {2, 2}, device));
  EXPECT_EQ(unpacked, 2);
  ASSERT_TRUE(w->grad());
  ExpectValues(w->grad(), {11, 16});
}

TEST_P(ViewBackwardTest, PackedPathPreservesAttentionRowsAndGradients) {
  const auto device = GetDevice();
  auto run = [&](int mode) {
    auto x = Leaf(Iota(144, -64.0f), {2, 3, 24}, device);
    std::vector<std::shared_ptr<Tensor>> parts;
    if (mode == 0) {
      for (int i = 0; i < 3; ++i) {
        parts.push_back(x->Slice(2, 8 * i, 8 * i + 8)->View({2, 3, 2, 4}));
      }
    } else {
      auto pack = x->View({6, 3, 8})->Transpose(0, 1)->Contiguous()->View(
          {3, 2, 3, 2, 4});
      if (mode == 2) pack = pack->Transpose(2, 3)->Contiguous();
      parts = pack->Unbind(0);
    }
    if (mode != 2) {
      for (auto &p : parts) p = p->Transpose(1, 2);
    }
    auto z = parts[0]->Add(parts[1]->Mul(2.0f))->Add(parts[2]->Mul(3.0f));
    auto dy = MakeTensor(Iota(48, -4.0f), {2, 2, 3, 4}, device);
    z->Backward(dy);
    EXPECT_TRUE(x->grad());
    return std::pair{test::HostValues(z), test::HostValues(x->grad())};
  };
  const auto expected = run(0);
  EXPECT_EQ(run(1), expected);
  EXPECT_EQ(run(2), expected);
}

TEST_P(ViewBackwardTest, PackedPathReducesDuplicateTokensWithoutMixingRows) {
  const auto device = GetDevice();
  auto ids = std::make_shared<Tensor>(
      MakeTensor({2, 0, 2, 1, 2, 4, 0, 4, 1}, {3, 3}, device)
          ->To(DataType::kINT64));
  auto weight = Leaf(Iota(12), {6, 2}, device);
  auto grad = MakeTensor(Iota(18, 1.0f), {3, 3, 2}, device);
  auto y = std::make_shared<autograd::Embedding>()->Apply({ids, weight})[0];
  y->Backward(grad);
  ASSERT_TRUE(weight->grad());
  ExpectValues(weight->grad(), {16, 18, 24, 26, 15, 18, 0, 0, 26, 28, 0, 0});
  ExpectValues(grad, Iota(18, 1.0f));
}

TEST_P(ViewBackwardTest, PackedPathKeepsSuffixBroadcastShapeAndIdentity) {
  const auto device = GetDevice();
  for (const auto &shape : std::vector<Shape>{{2, 2}, {1, 2, 2}, {2}}) {
    auto x = Leaf(Iota(12), {3, 2, 2}, device);
    auto b = Leaf(Iota(shape.size() == 1 ? 2 : 4), shape, device);
    auto dy = MakeTensor(Iota(12, 1.0f), {3, 2, 2}, device);
    x->Add(b)->Backward(dy);
    ASSERT_TRUE(x->grad());
    ASSERT_TRUE(b->grad());
    EXPECT_EQ(b->grad()->Dims(), shape);
    ExpectValues(x->grad(), Iota(12, 1.0f));
    ExpectValues(dy, Iota(12, 1.0f));
    if (shape.size() == 1)
      ExpectValues(b->grad(), {36, 42});
    else
      ExpectValues(b->grad(), {15, 18, 21, 24});
  }
}

TEST_P(ViewBackwardTest,
       SavedReplayMacaCrossEntropyPreservesObservedGradients) {
  const auto device = GetDevice();
  if (!device.IsPrivateUse1() || core::GetPrivateUse1BackendName() != "maca") {
    GTEST_SKIP() << "Requires MACA BF16 autocast";
  }
  const auto *flag = std::getenv("INFINITRAIN_MACA_COMPACT_CE");
  const bool active = flag && std::string(flag) == "1";
  const auto labels = std::make_shared<Tensor>(
      MakeTensor({0, 2}, {2}, device)->To(DataType::kINT64));
  enum class Variant { kPlain, kBias, kInspect, kShared, kFractional };
  auto run = [&](Variant mode, bool use_module) {
    auto x = Leaf({1, 2, -1, 0, 3, 1}, {2, 3}, device);
    auto w = Leaf({1, 0, -1, 0, 1, 0, -1, 0, 1}, {3, 3}, device);
    auto b = Leaf({0.125f, -0.25f, 0.0625f}, {3}, device);
    std::vector<std::shared_ptr<Tensor>> args{x, w};
    if (mode == Variant::kBias) args.push_back(b);
    AutocastGuard guard(device.type(), DataType::kBFLOAT16);
    auto linear = std::make_shared<autograd::Linear>();
    auto logits = linear->Apply(args)[0];
    EXPECT_EQ(autograd::CompactCrossEntropy::Supports(*logits, *labels),
              active);
    bool hooked = false;
    if (mode == Variant::kInspect) {
      linear->RegisterBackwardPreHook([&](auto *, const auto &grads) {
        hooked = true;
        EXPECT_EQ(grads.at(0)->Dtype(), DataType::kFLOAT32);
      });
    }
    auto compute = [&]() {
      if (use_module) {
        return std::make_shared<nn::CrossEntropyLoss>()->Forward(
            {logits, labels})[0];
      }
      return std::make_shared<autograd::CrossEntropy>()->Apply(
          {logits, labels})[0];
    };
    auto loss = compute();
    if (mode == Variant::kShared) loss = loss + compute();
    guard.Disable();
    const float scale = mode == Variant::kFractional ? 0.33333334f : 1.f;
    loss->Backward(MakeTensor({scale}, {}, device));
    EXPECT_EQ(hooked, mode == Variant::kInspect);
    std::vector<std::vector<float>> result{test::HostValues(loss)};
    for (const auto &input : args) {
      if (!input->grad()) {
        ADD_FAILURE() << "Missing parameter or input gradient";
        return std::vector<std::vector<float>>{};
      }
      result.push_back(test::HostValues(input->grad()));
    }
    return result;
  };
  for (auto kind : {Variant::kPlain, Variant::kBias, Variant::kInspect,
                    Variant::kShared, Variant::kFractional}) {
    SCOPED_TRACE(static_cast<int>(kind));
    const auto expected = run(kind, false);
    const auto actual = run(kind, true);
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_FALSE(actual.empty());
    ASSERT_EQ(actual[0].size(), 1);
    EXPECT_NEAR(expected[0][0], actual[0][0], 1e-6f);
    for (size_t j = 1; j < expected.size(); ++j)
      EXPECT_EQ(expected[j], actual[j]);
  }
}

TEST_P(ViewBackwardTest, SavedReplayLossOddRowsAndOffsets) {
  const auto device = GetDevice();
  if (!device.IsPrivateUse1() || core::GetPrivateUse1BackendName() != "maca") {
    GTEST_SKIP() << "Requires MACA BF16 autocast";
  }
  auto targets = std::make_shared<Tensor>(
      MakeTensor({0, 2, 1, 0}, {4}, device)->To(DataType::kINT64));
  const auto labels = targets->AsStridedInternal({3}, {1}, 1);
  auto run = [&](bool module) {
    auto full = std::make_shared<Tensor>(
        MakeTensor({4, -2, 3, -1, 2, 0, 3, -1, 2, 0, 1, 2}, {4, 3}, device)
            ->To(DataType::kBFLOAT16));
    auto logits = full->AsStridedInternal({3, 3}, {3, 1}, 3);
    logits->RequiresGrad();
    AutocastGuard guard(device.type(), DataType::kBFLOAT16);
    auto loss = module ? std::make_shared<nn::CrossEntropyLoss>()->Forward(
                             {logits, labels})[0]
                       : std::make_shared<autograd::CrossEntropy>()->Apply(
                             {logits, labels})[0];
    guard.Disable();
    loss->Backward(MakeTensor({1}, {}, device));
    EXPECT_TRUE(logits->grad());
    return std::pair{test::HostValues(loss),
                     logits->grad()
                         ? test::HostValues(std::make_shared<Tensor>(
                               logits->grad()->To(DataType::kFLOAT32)))
                         : std::vector<float>{}};
  };
  const auto expected = run(false);
  const auto actual = run(true);
  ASSERT_EQ(expected.first.size(), 1);
  ASSERT_EQ(actual.first.size(), 1);
  EXPECT_NEAR(expected.first[0], actual.first[0], 1e-6f);
  ASSERT_EQ(expected.second.size(), 9);
  EXPECT_EQ(expected.second, actual.second);
}

TEST_P(ViewBackwardTest, TransposeBackwardIsTransposedGradient) {
  auto x = Leaf(Iota(6), {2, 3}, GetDevice());
  auto y = x->Transpose(0, 1);
  ASSERT_NE(y->grad_fn(), nullptr);
  auto g = MakeTensor({1, 2, 3, 4, 5, 6}, {3, 2}, GetDevice());
  y->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), (Shape{2, 3}));
  ExpectValues(x->grad(), {1, 3, 5, 2, 4, 6});
}

TEST_P(ViewBackwardTest, SteppedSliceBackwardScattersIntoZeros) {
  auto x = Leaf(Iota(24), {4, 6}, GetDevice());
  auto y = x->Slice(1, 1, 6, 2);  // columns 1,3,5 -> [4,3]
  y->Backward(MakeTensor(Iota(12, 1.0f), {4, 3}, GetDevice()));
  std::vector<float> expected(24, 0.0f);
  float v = 1.0f;
  for (int r = 0; r < 4; ++r) {
    for (int c = 1; c < 6; c += 2) {
      expected[r * 6 + c] = v++;
    }
  }
  ExpectValues(x->grad(), expected);
}

TEST_P(ViewBackwardTest, EmptyNarrowBackwardGivesZeros) {
  auto x = Leaf(Iota(6), {2, 3}, GetDevice());
  auto y = x->Narrow(1, 3, 0);
  EXPECT_EQ(y->NumElements(), 0u);
  y->Backward(
      std::make_shared<Tensor>(Shape{2, 0}, DataType::kFLOAT32, GetDevice()));
  ExpectValues(x->grad(), std::vector<float>(6, 0.0f));
}

TEST_P(ViewBackwardTest, ViewAndPermuteBackward) {
  auto x = Leaf(Iota(24), {2, 3, 4}, GetDevice());
  auto y = x->Permute({1, 2, 0});  // [3,4,2]
  const auto g_data = Iota(24, 10.0f);
  y->Backward(MakeTensor(g_data, {3, 4, 2}, GetDevice()));
  // grad_x[i,j,k] = g[j,k,i]
  ExpectValues(x->grad(), ReferenceGather(g_data, {2, 3, 4}, {1, 8, 2}, 0));

  auto a = Leaf(Iota(6), {2, 3}, GetDevice());
  auto b = a->View({3, 2});
  b->Backward(MakeTensor(Iota(6, 1.0f), {3, 2}, GetDevice()));
  ExpectValues(a->grad(), Iota(6, 1.0f));
}

TEST_P(ViewBackwardTest, ExpandBackwardSumsBroadcastAxes) {
  auto x = Leaf({1, 2}, {2, 1}, GetDevice());
  auto y = x->Expand({3, 2, 4});
  y->Backward(MakeTensor(std::vector<float>(24, 1.0f), {3, 2, 4}, GetDevice()));
  ExpectValues(x->grad(), {12, 12});
}

TEST_P(ViewBackwardTest, Bfloat16ExpandBackwardAccumulatesInFp32) {
  // Axis-by-axis BF16 reduction of [[256,1],[1,-256]] gives 1 (256+1 rounds
  // to 256 in BF16); a single FP32 accumulation gives the exact 2.
  auto x32 = MakeTensor({0.0f}, {1, 1}, GetDevice());
  auto x = std::make_shared<Tensor>(x32->To(DataType::kBFLOAT16));
  x->RequiresGrad();
  auto y = x->Expand({2, 2});
  auto g32 = MakeTensor({256, 1, 1, -256}, {2, 2}, GetDevice());
  auto g = std::make_shared<Tensor>(g32->To(DataType::kBFLOAT16));
  y->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
  auto grad32 = std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32));
  ExpectValues(grad32, {2.0f});
}

TEST_P(ViewBackwardTest, SplitBackwardConcatenatesGradients) {
  auto x = Leaf(Iota(6), {6}, GetDevice());
  auto parts = x->Chunk(3);
  ASSERT_EQ(parts.size(), 3u);
  auto loss = parts[0]
                  ->Mul(1.0f)
                  ->Add(parts[1]->Mul(2.0f))
                  ->Add(parts[2]->Mul(3.0f))
                  ->Sum(0);
  loss->Backward();
  ExpectValues(x->grad(), {1, 1, 2, 2, 3, 3});
}

TEST_P(ViewBackwardTest, PartialMultiOutputChunkAndUnbindBackward) {
  // Using only a subset of Chunk/Unbind outputs must still execute
  // backward and zero-fill unused slots instead of silently dropping grads.
  auto x = Leaf(Iota(6), {6}, GetDevice());
  auto parts = x->Chunk(2);
  auto unused_branch = parts[1]->Mul(5.0f);  // intentionally unused in loss
  (void)unused_branch;
  parts[0]->Sum(0)->Backward();
  ASSERT_NE(x->grad(), nullptr);
  ExpectValues(x->grad(), {1, 1, 1, 0, 0, 0});

  auto m = Leaf(Iota(6), {2, 3}, GetDevice());
  auto cols = m->Unbind(1);
  cols[1]->Sum(0)->Backward();
  ASSERT_NE(m->grad(), nullptr);
  ExpectValues(m->grad(), {0, 1, 0, 0, 1, 0});
}

TEST_P(ViewBackwardTest, UnbindBackwardStacksGradients) {
  auto x = Leaf(Iota(6), {2, 3}, GetDevice());
  auto cols = x->Unbind(1);
  ASSERT_EQ(cols.size(), 3u);
  auto loss = cols[0]
                  ->Mul(1.0f)
                  ->Add(cols[1]->Mul(2.0f))
                  ->Add(cols[2]->Mul(3.0f))
                  ->Sum(0);
  loss->Backward();
  ExpectValues(x->grad(), {1, 2, 3, 1, 2, 3});
}

TEST_P(ViewBackwardTest, ZeroGradDoesNotMutateCallerUpstreamGradient) {
  // AccumulateGrad owns private gradient storage on first install.
  auto x = Leaf(Iota(6), {2, 3}, GetDevice());
  auto y = x->View({3, 2});
  auto g = MakeTensor({1, 2, 3, 4, 5, 6}, {3, 2}, GetDevice());
  y->Backward(g);
  x->ZeroGrad(/*set_to_none=*/false);
  ExpectValues(x->grad(), {0, 0, 0, 0, 0, 0});
  ExpectValues(g, {1, 2, 3, 4, 5, 6});
}

TEST_P(ViewBackwardTest, RepeatedBfloat16ExpandAccumulationIsSafe) {
  // Two successive BF16 backward passes onto the same leaf exercise
  // BF16 AccumulateGrad on both CPU and MACA without 4-byte OOB access.
  auto x32 = MakeTensor({0.0f}, {1, 1}, GetDevice());
  auto x = std::make_shared<Tensor>(x32->To(DataType::kBFLOAT16));
  x->RequiresGrad();
  auto g32 = MakeTensor({1, 2, 3, 4}, {2, 2}, GetDevice());
  auto g = std::make_shared<Tensor>(g32->To(DataType::kBFLOAT16));
  x->Expand({2, 2})->Backward(g);
  x->Expand({2, 2})->Backward(g);
  ASSERT_NE(x->grad(), nullptr);
  auto grad32 = std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32));
  ExpectValues(grad32, {20.0f});
}

TEST_P(ViewBackwardTest, AbandonedGraphReleasesWeakAccumulatorCycle) {
  // Weak_ptr grad_accumulator_ must not leak a leaf when its
  // forward graph is dropped without calling Backward().
  std::weak_ptr<Tensor> weak_leaf;
  {
    auto leaf = Leaf(Iota(4), {4}, GetDevice());
    weak_leaf = leaf;
    auto y = leaf->Transpose(0, 0)->Mul(2.0f);
    (void)y;
  }
  EXPECT_TRUE(weak_leaf.expired());
}

TEST_P(ViewBackwardTest, ChainedViewsWithReshapeCopy) {
  // x[4,6] -> x^T [6,4] -> rows 1..4 [4,4] (strided) -> reshape [16] (copy)
  const auto x_data = Iota(24);
  auto x = Leaf(x_data, {4, 6}, GetDevice());
  auto y = x->Transpose(0, 1)->Narrow(0, 1, 4)->Reshape({16});
  ExpectValues(y, ReferenceGather(x_data, {4, 4}, {1, 6}, 1));
  y->Backward(MakeTensor(Iota(16, 1.0f), {16}, GetDevice()));
  // grad_x[r, c] = g[(c-1)*4 + r] for c in 1..4, else 0.
  std::vector<float> expected(24, 0.0f);
  for (int r = 0; r < 4; ++r) {
    for (int c = 1; c <= 4; ++c) {
      expected[r * 6 + c] = static_cast<float>((c - 1) * 4 + r + 1);
    }
  }
  ExpectValues(x->grad(), expected);
}

TEST_P(ViewBackwardTest, GradientsFromViewAndBaseAccumulate) {
  auto x = Leaf(Iota(6), {2, 3}, GetDevice());
  auto z = x->Transpose(0, 1)->Transpose(0, 1)->Add(x);
  auto g = MakeTensor(std::vector<float>(6, 1.0f), {2, 3}, GetDevice());
  auto g_alias = g->Detach();
  z->Backward(g);
  ExpectValues(x->grad(), std::vector<float>(6, 2.0f));
  // Detached storage alias of caller upstream gradient must stay untouched.
  ExpectValues(g_alias, std::vector<float>(6, 1.0f));
}

TEST_P(ViewBackwardTest, ElementwiseThroughTransposeBackward) {
  // z = x^T * w  ->  dz/dx = w^T (exercises the kernel guard in backward).
  auto x = Leaf(Iota(6), {2, 3}, GetDevice());
  auto w = MakeTensor({1, 2, 3, 4, 5, 6}, {3, 2}, GetDevice());
  auto z = x->Transpose(0, 1)->Mul(w);
  z->Backward(MakeTensor(std::vector<float>(6, 1.0f), {3, 2}, GetDevice()));
  ExpectValues(x->grad(), {1, 3, 5, 2, 4, 6});
}

TEST_P(ViewBackwardTest, PartialSplitHandlesEachOutputInBothModes) {
  for (auto mode : {ViewMode::kLegacy, ViewMode::kStrided}) {
    ViewModeGuard guard(mode);
    SCOPED_TRACE(ViewModeName(mode));
    for (int slot = 0; slot < 3; ++slot) {
      SCOPED_TRACE(slot);
      auto x = Leaf(Iota(10), {2, 5}, GetDevice());
      auto parts = x->Split(2, 1);
      ASSERT_EQ(parts.size(), 3u);
      const int width = slot == 2 ? 1 : 2;
      const auto data = Iota(2 * width, 1.0f);
      parts[slot]->Backward(MakeTensor(data, {2, width}, GetDevice()));
      std::vector<float> expected(10, 0.0f);
      for (int i = 0; i < 2 * width; ++i) {
        expected[(i / width) * 5 + 2 * slot + i % width] = data[i];
      }
      ASSERT_NE(x->grad(), nullptr);
      EXPECT_EQ(x->grad()->Dims(), x->Dims());
      ExpectValues(x->grad(), expected);
    }
  }
}

TEST_P(ViewBackwardTest, LegacySplitRejectsAllUndefinedGradients) {
  ONLY_CPU();
  autograd::Split split(2, 0);
  EXPECT_DEATH(split.Backward({nullptr, nullptr}), "one defined gradient");
}

TEST_P(ViewBackwardTest, PartialCollectiveGradientsUseEachOutputMetadata) {
  auto g = MakeTensor({3, 4}, {2}, GetDevice());
  autograd::comm::CollectiveGradients metadata;
  metadata.Save(
      {std::make_shared<Tensor>(Shape{1, 3}, DataType::kBFLOAT16, GetDevice()),
       g, MakeTensor({}, {0, 2}, GetDevice())});
  auto grads = metadata.Complete({nullptr, g, nullptr});
  ASSERT_EQ(grads.size(), 3u);
  EXPECT_EQ(grads[0]->GetDevice(), GetDevice());
  EXPECT_EQ(grads[0]->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(grads[0]->Dims(), (Shape{1, 3}));
  ExpectValues(std::make_shared<Tensor>(grads[0]->To(DataType::kFLOAT32)),
               {0, 0, 0});
  EXPECT_EQ(grads[1].get(), g.get());
  EXPECT_EQ(grads[2]->Dims(), (Shape{0, 2}));
}

TEST_P(ViewBackwardTest, EmptyBinaryBackwardZerosBroadcastOperand) {
  auto a = Leaf({}, {2, 0}, GetDevice());
  auto b = Leaf({}, {1, 0}, GetDevice());
  a->Add(b)->Backward(MakeTensor({}, {2, 0}, GetDevice()));
  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(b->grad(), nullptr);
  EXPECT_EQ(a->grad()->Dims(), a->Dims());
  EXPECT_EQ(b->grad()->Dims(), b->Dims());

  for (int op = 0; op < 4; ++op) {
    SCOPED_TRACE(op);
    auto x = Leaf({}, {0, 3}, GetDevice());
    auto row = Leaf({1, 2, 4}, {1, 3}, GetDevice());
    auto y = op == 0   ? x->Mul(row)
             : op == 1 ? x->Div(row)
             : op == 2 ? x->Add(row)
                       : x->Sub(row);
    y->Backward(MakeTensor({}, {0, 3}, GetDevice()));
    ASSERT_NE(x->grad(), nullptr);
    ASSERT_NE(row->grad(), nullptr);
    EXPECT_EQ(x->grad()->Dims(), x->Dims());
    EXPECT_EQ(row->grad()->Dims(), row->Dims());
    EXPECT_EQ(row->grad()->Dtype(), row->Dtype());
    EXPECT_EQ(row->grad()->GetDevice(), GetDevice());
    ExpectValues(row->grad(), {0, 0, 0});
  }
}

TEST_P(ViewBackwardTest, Bfloat16MulAndScalarRepeatedBackward) {
  auto x = std::make_shared<Tensor>(
      MakeTensor({-2, 1, 4}, {3}, GetDevice())->To(DataType::kBFLOAT16));
  x->RequiresGrad();
  auto fp32 = [](const std::shared_ptr<Tensor> &t) {
    return std::make_shared<Tensor>(t->To(DataType::kFLOAT32));
  };
  const auto dtype =
      GetDevice().IsCPU() ? DataType::kFLOAT32 : DataType::kBFLOAT16;
  auto g = std::make_shared<Tensor>(
      MakeTensor({1, 2, 3}, {3}, GetDevice())->To(dtype));
  for (int pass = 1; pass <= 2; ++pass) {
    auto square = x->Mul(x);
    EXPECT_EQ(square->Dtype(), dtype);
    ExpectValues(fp32(square), {4, 1, 16});
    square->Backward(g);
    ASSERT_NE(x->grad(), nullptr);
    EXPECT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
    ExpectValues(fp32(x->grad()), {-4.0f * pass, 4.0f * pass, 24.0f * pass});
  }
  x->ZeroGrad(true);
  auto scaled = x->Mul(1.5f);
  EXPECT_EQ(scaled->Dtype(), dtype);
  ExpectValues(fp32(scaled), {-3, 1.5f, 6});
  scaled->Backward(g);
  ExpectValues(fp32(x->grad()), {1.5f, 3, 4.5f});
}

TEST_P(ViewBackwardTest, CpuBackwardUsesIndependentOperandAndGradientDtypes) {
  ONLY_CPU();
  const auto type = GetDevice().type();
  auto x = std::make_shared<Tensor>(
      MakeTensor({2, 4, 6, 8}, {2, 2}, GetDevice())->To(DataType::kBFLOAT16));
  auto row = MakeTensor({2, 4}, {1, 2}, GetDevice());
  auto g = std::make_shared<Tensor>(
      MakeTensor({1, 2, 3, 4}, {2, 2}, GetDevice())->To(DataType::kBFLOAT16));
  const auto &dispatcher = Dispatcher::Instance();
  using Grads = std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;
  auto [dx, dy] = dispatcher.Call<Grads>({type, "MulBackward"}, g, x, row);
  ExpectValues(dx, {2, 8, 6, 16});
  ExpectValues(dy, {20, 40});
  auto [da, db] = dispatcher.Call<Grads>({type, "DivBackward"}, g, x, row);
  ExpectValues(da, {0.5f, 0.5f, 1.5f, 1});
  ExpectValues(db, {-5, -2.5f});
  auto [add_a, add_b] =
      dispatcher.Call<Grads>({type, "AddBackward"}, g, x->Dims(), row->Dims());
  ExpectValues(add_a, {1, 2, 3, 4});
  ExpectValues(add_b, {4, 6});
  auto [sub_a, sub_b] =
      dispatcher.Call<Grads>({type, "SubBackward"}, g, x->Dims(), row->Dims());
  ExpectValues(sub_a, {1, 2, 3, 4});
  ExpectValues(sub_b, {-4, -6});
  ExpectValues(x->Add(2.0f), {4, 6, 8, 10});
  ExpectValues(x - 2.0f, {0, 2, 4, 6});
  ExpectValues(x / 2.0f, {1, 2, 3, 4});
  ExpectValues(x->Neg(), {-2, -4, -6, -8});
  ExpectValues(dispatcher.Call<std::shared_ptr<Tensor>>(
                   {type, "MulScalarBackward"}, g, 2.0f),
               {2, 4, 6, 8});
  ExpectValues(dispatcher.Call<std::shared_ptr<Tensor>>({type, "PowBackward"},
                                                        g, x, 2.0f, false),
               {4, 16, 36, 64});
}

TEST_P(ViewBackwardTest, BackwardGuardsHooksAndRestoresCallingDevice) {
  const auto device = GetDevice();
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto x = Leaf({1, 2}, {2}, device);
  auto y = x->Mul(x);
  auto g = MakeTensor({1, 1}, {2}, device);
  auto caller = device;
  if (!device.IsCPU() && impl->DeviceCount() > 1) {
    caller = Device(device.type(), device.index() == 0 ? 1 : 0);
    auto other_grad = MakeTensor({1, 1}, {2}, caller);
    EXPECT_DEATH(y->Backward(other_grad),
                 "gradient must be on the output device");
  }
  core::DeviceGuard caller_guard(caller);
  int calls = 0;
  auto pre = y->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &) {
    EXPECT_EQ(impl->GetDevice(), device);
    ++calls;
  });
  auto post = y->grad_fn()->RegisterBackwardPostHook(
      [&](auto *, const auto &, const auto &) {
        EXPECT_EQ(impl->GetDevice(), device);
        ++calls;
      });
  y->Backward(g);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(impl->GetDevice(), caller);
  ExpectValues(x->grad(), {2, 4});
}

TEST_P(ViewBackwardTest, CollectiveGradientsMaterializesNoncontiguousGrad) {
  const auto device = GetDevice();
  auto out0 = MakeTensor({1, 2, 3, 4}, {2, 2}, device);
  auto out1 = MakeTensor({5, 6, 7, 8}, {2, 2}, device);
  autograd::comm::CollectiveGradients cg;
  cg.Save({out0, out1});

  // Expanded scalar gradient (stride 0, noncontiguous) on output 1; null on 0.
  auto scalar = MakeTensor({3.5f}, {1, 1}, device);
  auto expanded_grad = scalar->Expand({2, 2});
  ASSERT_FALSE(expanded_grad->IsContiguous());
  auto completed = cg.Complete({nullptr, expanded_grad});
  ASSERT_EQ(completed.size(), 2u);
  EXPECT_TRUE(completed[0]->IsContiguous());
  EXPECT_TRUE(completed[1]->IsContiguous());
  ExpectValues(completed[0], {0, 0, 0, 0});
  ExpectValues(completed[1], {3.5f, 3.5f, 3.5f, 3.5f});
}

TEST_P(ViewBackwardTest, CollectiveGradientsCastEachDefinedSlot) {
  const auto device = GetDevice();
  auto floats = MakeTensor({1, 2, 3, 4}, {2, 2}, device);
  auto bf16 = std::make_shared<Tensor>(floats->To(DataType::kBFLOAT16));
  autograd::comm::CollectiveGradients gradients;
  gradients.Save({bf16, floats, MakeTensor({}, {0}, device)});
  auto grads = gradients.Complete(
      {floats->Transpose(0, 1), bf16->Transpose(0, 1),
       std::make_shared<Tensor>(Shape{0}, DataType::kBFLOAT16, device)});
  ASSERT_EQ(grads.size(), 3u);
  EXPECT_EQ(grads[0]->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(grads[1]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(grads[2]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(grads[2]->NumElements(), 0u);
  ExpectValues(std::make_shared<Tensor>(grads[0]->To(DataType::kFLOAT32)),
               {1, 3, 2, 4});
  ExpectValues(grads[1], {1, 3, 2, 4});
  ExpectValues(gradients.Complete({})[1], {0, 0, 0, 0});
}

namespace {
// Exercise the autograd boundary without registering a global backend.
class LocalProcessGroup final : public nn::parallel::ProcessGroup {
 public:
  LocalProcessGroup() : ProcessGroup(1, "local") {}

  std::shared_ptr<Tensor> Gather(
      const std::vector<std::shared_ptr<Tensor>> &inputs, Device destination,
      int64_t dim) const override {
    EXPECT_EQ(inputs.size(), 1u);
    EXPECT_EQ(inputs[0]->GetDevice(), destination);
    EXPECT_TRUE(inputs[0]->IsContiguous());
    gather_dim = dim;
    return layout::CloneContiguous(inputs[0]);
  }

  std::vector<std::shared_ptr<Tensor>> Scatter_(
      const std::shared_ptr<Tensor> &input, std::vector<Device> devices,
      int64_t dim) const override {
    EXPECT_EQ(devices, std::vector<Device>{input->GetDevice()});
    EXPECT_TRUE(input->IsContiguous());
    scatter_dim = dim;
    return {layout::CloneContiguous(input)};
  }

  mutable int64_t gather_dim = -1;
  mutable int64_t scatter_dim = -1;
};
}  // namespace

TEST_P(ViewBackwardTest, GatherBackwardUsesOriginalGroupAndNormalizedDim) {
  const auto device = GetDevice();
  LocalProcessGroup group;
  auto x = Leaf({1, 2, 3, 4}, {2, 2}, device);
  auto gather = std::make_shared<autograd::comm::Gather>(device, -1, &group);
  auto y = gather->Apply({x->Transpose(0, 1)})[0];
  EXPECT_EQ(group.gather_dim, 1);
  ExpectValues(y, {1, 3, 2, 4});
  y->Backward(MakeTensor({5, 6, 7, 8}, {2, 2}, device)->Transpose(0, 1));
  EXPECT_EQ(group.scatter_dim, 1);
  ASSERT_NE(x->grad(), nullptr);
  ExpectValues(x->grad(), {5, 6, 7, 8});

  autograd::comm::Scatter scatter({device}, -2, &group);
  scatter.Forward({x});
  EXPECT_EQ(group.scatter_dim, 0);
}

TEST_P(ViewBackwardTest, GatherScalarsRestoresScalarGradients) {
  const auto device = GetDevice();
  LocalProcessGroup group;
  auto scalar = Leaf({7}, {}, device);
  auto gather = std::make_shared<autograd::comm::Gather>(device, 0, &group);
  auto y = gather->Apply({scalar})[0];
  EXPECT_EQ(y->Dims(), (Shape{1}));
  ExpectValues(y, {7});
  y->Backward(MakeTensor({3}, {1}, device));
  ASSERT_NE(scalar->grad(), nullptr);
  EXPECT_TRUE(scalar->grad()->Dims().empty());
  ExpectValues(scalar->grad(), {3});
  auto missing = gather->Backward({nullptr});
  ASSERT_EQ(missing.size(), 1u);
  EXPECT_TRUE(missing[0]->Dims().empty());
  ExpectValues(missing[0], {0});
}

TEST_P(ViewBackwardTest, CollectiveLayoutChecksPrecedeCommunication) {
  ONLY_CPU();
  LocalProcessGroup group;
  const auto device = GetDevice();
  auto x = MakeTensor(Iota(4), {2, 2}, device);
  auto view = x->Transpose(0, 1);
  auto scalar = MakeTensor({1}, {}, device);
  using autograd::comm::Gather;
  using autograd::comm::Scatter;
  EXPECT_DEATH(Gather(device, -3, &group).Forward({x}),
               "dimension out of range");
  EXPECT_DEATH(Scatter({device}, 2, &group).Forward({x}),
               "dimension out of range");
  EXPECT_DEATH(Gather(device, -1, &group).Forward({x, x}), "singleton outer");
  EXPECT_DEATH(Scatter({device, device}, -1, &group).Forward({x}),
               "singleton outer");
  EXPECT_DEATH(Gather(device, 0, &group).Forward({scalar, x}), "rank mismatch");
  EXPECT_DEATH(group.AllGather(view, x), "output tensor must be contiguous");
  EXPECT_DEATH(group.ReduceScatter(view, x),
               "output tensor must be contiguous");
  EXPECT_DEATH(group.AlltoAll(view, x), "output tensor must be contiguous");
  EXPECT_DEATH(
      group.AllReduce(view, nn::parallel::comm::ReduceOpType::kSum, true),
      "output tensor must be contiguous");
  EXPECT_DEATH(group.AllReduce(scalar->Expand({2, 2})), "internal overlap");
}

TEST_P(ViewBackwardTest, WorkRetainsStagingBufferUntilDestruction) {
  const auto device = GetDevice();
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  std::weak_ptr<Tensor> buffer;
  {
    nn::parallel::Work work(device);
    auto tensor = MakeTensor({1}, {1}, device);
    buffer = tensor;
    work.RetainTensor(std::move(tensor));
    impl->EventRecord(work.done_event(), impl->GetStream(device));
    work.WaitNonBlocking();
    EXPECT_FALSE(buffer.expired());
  }
  EXPECT_TRUE(buffer.expired());
}

TEST_P(ViewBackwardTest, ReducerCopiesLogicalGradientIntoAndOutOfBucket) {
  ONLY_CPU();
  class BucketGroup final : public nn::parallel::ProcessGroup {
   public:
    BucketGroup() : ProcessGroup(1, "bucket") {}

    std::shared_ptr<nn::parallel::Work> AllReduce(
        const std::shared_ptr<Tensor> &bucket, nn::parallel::comm::ReduceOpType,
        bool) const override {
      ExpectValues(bucket, {1, 2, 3, 4});
      bucket->CopyFrom(MakeTensor({5, 6, 7, 8}, {4}, bucket->GetDevice()));
      return std::make_shared<nn::parallel::Work>(bucket->GetDevice());
    }
  } group;
  auto param = Leaf(Iota(4), {2, 2}, GetDevice());
  auto storage = MakeTensor({1, 2, -1, 3, 4, -1}, {2, 3}, GetDevice());
  param->set_grad(storage->Narrow(1, 0, 2));
  nn::parallel::DistributedDataParallelConfig config;
  config.gradient_as_bucket_view = false;
  auto reducer = std::make_shared<nn::parallel::Reducer>(
      std::vector<std::shared_ptr<Tensor>>{param},
      std::vector<std::vector<size_t>>{{0}}, config, &group, 1.0f);
  reducer->AttachHooksToParameters();
  reducer->PrepareForBackward();
  ASSERT_NE(param->post_accumulate_grad_hook(), nullptr);
  (*param->post_accumulate_grad_hook())(param->grad());
  ExpectValues(storage, {5, 6, -1, 7, 8, -1});
}

TEST_P(ViewBackwardTest, TwoDeviceCollectivesUseLogicalTensorOrder) {
  SKIP_CPU();
  REQUIRE_MIN_DEVICES(2);
  const auto type = GetDevice().type();
  if (!core::CclImplRegistry::Instance().Has(type) ||
      nn::parallel::global::GetNnodes() != 1 ||
      nn::parallel::global::GetNprocPerNode() != 1) {
    GTEST_SKIP() << "Requires a single process with a collective backend";
  }

  // Use explicit device indices without changing the default group or the
  // test runner's global thread count.
  nn::parallel::ProcessGroup group(type, "view_collectives", {0, 1});
  const std::vector<Device> devices{Device(type, 0), Device(type, 1)};
  std::mutex barrier_mu;
  std::condition_variable barrier_cv;
  int barrier_arrived = 0;
  int barrier_gen = 0;
  auto sync_ranks = [&] {
    std::unique_lock<std::mutex> lock(barrier_mu);
    const int gen = barrier_gen;
    if (++barrier_arrived == 2) {
      barrier_arrived = 0;
      ++barrier_gen;
      barrier_cv.notify_all();
    } else {
      barrier_cv.wait(lock, [&] { return barrier_gen != gen; });
    }
  };
  auto run_rank = [&](int rank) {
    const auto device = devices[rank];
    core::DeviceGuard guard(device);
    auto x = MakeTensor(Iota(4, 1 + 4 * rank), {2, 2}, device)->Transpose(0, 1);
    auto gathered = std::make_shared<Tensor>(Shape{4, 2}, x->Dtype(), device);
    auto reduced = std::make_shared<Tensor>(Shape{1, 2}, x->Dtype(), device);
    auto exchanged = std::make_shared<Tensor>(x->Dims(), x->Dtype(), device);
    auto work = group.AllGather(gathered, x, true);
    group.ReduceScatter(reduced, x);
    if (type == Device::DeviceType::kCUDA) {
      // Optional backend collective (not implemented by all CCL backends).
      group.AlltoAll(exchanged, x);
    }
    work->WaitNonBlocking();

    auto received = std::make_shared<Tensor>(x->Dims(), x->Dtype(), device);
    std::vector<std::shared_ptr<Tensor>> sends;
    if (rank == 0) {
      sends = {x, MakeTensor(Iota(4, 5), {2, 2}, device)->Transpose(0, 1)};
    }
    group.Scatter({received}, sends, 0, true)->WaitNonBlocking();
    ExpectValues(received, rank == 0 ? std::vector<float>{1, 3, 2, 4}
                                     : std::vector<float>{5, 7, 6, 8});
    sync_ranks();
    group.AllReduce(x);
    auto broadcast =
        rank == 0 ? received->Transpose(0, 1)
                  : MakeTensor(Iota(8), {2, 4}, device)->Slice(1, 0, 4, 2);
    group.Broadcast({broadcast}, 0);

    ExpectValues(gathered, {1, 3, 2, 4, 5, 7, 6, 8});
    ExpectValues(reduced, rank == 0 ? std::vector<float>{6, 10}
                                    : std::vector<float>{8, 12});
    if (type == Device::DeviceType::kCUDA) {
      ExpectValues(exchanged, rank == 0 ? std::vector<float>{1, 3, 5, 7}
                                        : std::vector<float>{2, 4, 6, 8});
    }
    ExpectValues(x, {6, 10, 8, 12});
    ExpectValues(broadcast, {1, 2, 3, 4});
    sync_ranks();

    // Direct contiguous collective writes must bump saved versions and
    // overlapping aliases, while non-writing ranks (e.g. Broadcast root) must
    // not spuriously bump.
    auto vbase = MakeTensor({2, 2, 2, 2}, {4}, device);
    auto vsub = vbase->Narrow(0, 0, 2);
    const auto base_v0 = vbase->Version();
    const auto sub_v0 = vsub->Version();
    sync_ranks();
    group.AllReduce(vsub);
    EXPECT_EQ(vsub->Version(), sub_v0 + 1);
    EXPECT_EQ(vbase->Version(), base_v0 + 1);
    ExpectValues(vsub, {4, 4});
    sync_ranks();

    auto ag_out = std::make_shared<Tensor>(Shape{4}, vsub->Dtype(), device);
    const auto ag_v0 = ag_out->Version();
    group.AllGather(ag_out, vsub);
    EXPECT_EQ(ag_out->Version(), ag_v0 + 1);

    auto rs_out = std::make_shared<Tensor>(Shape{2}, ag_out->Dtype(), device);
    const auto rs_v0 = rs_out->Version();
    group.ReduceScatter(rs_out, ag_out);
    EXPECT_EQ(rs_out->Version(), rs_v0 + 1);

    auto bcast_buf = MakeTensor({rank == 0 ? 7.f : 1.f, 2.f}, {2}, device);
    const auto bcast_v0 = bcast_buf->Version();
    sync_ranks();
    group.Broadcast({bcast_buf}, 0);
    EXPECT_EQ(bcast_buf->Version(), rank == 0 ? bcast_v0 : bcast_v0 + 1);
    ExpectValues(bcast_buf, {7, 2});
    sync_ranks();

    // Root Scatter output aliasing a pending remote input ({a, b} -> {b}) must
    // stage overlapping sources before overwriting root's output.
    if (rank == 0) {
      auto alias_buf = MakeTensor({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4}, device);
      auto a = alias_buf->Narrow(0, 0, 1);
      auto b = alias_buf->Narrow(0, 1, 1);
      const auto b_v0 = b->Version();
      sync_ranks();
      group.Scatter({b}, {a, b}, 0, true)->WaitNonBlocking();
      EXPECT_EQ(b->Version(), b_v0 + 1);
      ExpectValues(b, {1, 2, 3, 4});
    } else {
      auto peer_recv =
          std::make_shared<Tensor>(Shape{1, 4}, x->Dtype(), device);
      const auto pr_v0 = peer_recv->Version();
      sync_ranks();
      group.Scatter({peer_recv}, {}, 0, true)->WaitNonBlocking();
      EXPECT_EQ(peer_recv->Version(), pr_v0 + 1);
      ExpectValues(peer_recv, {5, 6, 7, 8});
    }
  };
  std::thread peer(run_rank, 1);
  run_rank(0);
  peer.join();

  // Prepare saved-tensor backward rejection checks after direct contiguous and
  // transposed collective writes under NoGradGuard; run the death checks after
  // all collective operations finish so forked children do not disturb MCCL.
  auto saved_contig = MakeTensor({2, 2}, {2}, devices[0])->RequiresGrad();
  auto saved_trans =
      MakeTensor({1, 2, 3, 4}, {2, 2}, devices[0])->RequiresGrad();
  auto w2 = MakeTensor({1, 1}, {2}, devices[0]);
  auto w4 = MakeTensor({1, 1, 1, 1}, {2, 2}, devices[0]);
  auto y_contig = saved_contig->Mul(w2);
  auto y_trans = saved_trans->Mul(w4);
  auto dy2 = MakeTensor({1, 1}, {2}, devices[0]);
  auto dy4 = MakeTensor({1, 1, 1, 1}, {2, 2}, devices[0]);
  const auto sc_v0 = saved_contig->Version();
  const auto st_v0 = saved_trans->Version();
  {
    auto peer_c = MakeTensor({3, 3}, {2}, devices[1]);
    auto peer_t = MakeTensor({5, 6, 7, 8}, {2, 2}, devices[1]);
    autograd::NoGradGuard ng;
    std::thread t_peer([&] {
      core::DeviceGuard g(devices[1]);
      group.AllReduce(peer_c);
      group.AllReduce(peer_t);
    });
    {
      core::DeviceGuard g(devices[0]);
      group.AllReduce(saved_contig);
      group.AllReduce(saved_trans->Transpose(0, 1));
    }
    t_peer.join();
  }
  EXPECT_EQ(saved_contig->Version(), sc_v0 + 1);
  EXPECT_EQ(saved_trans->Version(), st_v0 + 1);

  auto x = MakeTensor(Iota(20), {4, 5}, devices[0])->Transpose(0, 1);
  auto shards = group.Scatter_(x, devices, -2);
  ASSERT_EQ(shards.size(), 2u);
  EXPECT_EQ(shards[0]->Dims(), (Shape{3, 4}));
  EXPECT_EQ(shards[1]->Dims(), (Shape{2, 4}));
  ExpectValues(group.Gather(shards, devices[0], -2),
               ReferenceGather(Iota(20), {5, 4}, {1, 5}, 0));

  auto scatter = std::make_shared<autograd::comm::Scatter>(devices, -2, &group);
  scatter->Apply({x});
  auto grad = std::make_shared<Tensor>(
      MakeTensor(Iota(8, 1), {4, 2}, devices[1])->To(DataType::kBFLOAT16));
  auto dx = scatter->Backward({nullptr, grad->Transpose(0, 1)})[0];
  EXPECT_EQ(dx->Dims(), x->Dims());
  ExpectValues(dx,
               {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3, 5, 7, 2, 4, 6, 8});

  auto gather =
      std::make_shared<autograd::comm::Gather>(devices[0], -2, &group);
  auto joined = gather->Apply(
      {MakeTensor(Iota(6), {2, 3}, devices[0])->Transpose(0, 1),
       MakeTensor(Iota(4, 6), {2, 2}, devices[1])->Transpose(0, 1)})[0];
  ExpectValues(joined, {0, 3, 1, 4, 2, 5, 6, 8, 7, 9});
  auto grads = gather->Backward({joined});
  ASSERT_EQ(grads.size(), 2u);
  ExpectValues(grads[0], {0, 3, 1, 4, 2, 5});
  ExpectValues(grads[1], {6, 8, 7, 9});

  // A gather can receive a shorter first shard than a balanced scatter would
  // produce. Its backward must preserve the original boundaries.
  auto uneven = std::make_shared<autograd::comm::Gather>(devices[0], 0, &group);
  auto values = uneven->Apply({MakeTensor({1}, {1}, devices[0]),
                               MakeTensor({2, 3, 4}, {3}, devices[1])})[0];
  auto pieces = uneven->Backward({values});
  ASSERT_EQ(pieces.size(), 2u);
  ExpectValues(pieces[0], {1});
  ExpectValues(pieces[1], {2, 3, 4});

  auto broadcast = std::make_shared<autograd::comm::Broadcast>(devices, &group);
  auto weights = std::make_shared<Tensor>(
      MakeTensor(Iota(8, 1), {4, 2}, devices[0])->To(DataType::kBFLOAT16));
  auto replicas = broadcast->Apply({x, weights});
  ASSERT_EQ(replicas.size(), 4u);
  ExpectValues(replicas[2], ReferenceGather(Iota(20), {5, 4}, {1, 5}, 0));
  auto sums = broadcast->Backward({nullptr, nullptr, replicas[2],
                                   MakeTensor(Iota(8, 1), {4, 2}, devices[1])});
  ASSERT_EQ(sums.size(), 2u);
  ExpectValues(sums[0], ReferenceGather(Iota(20), {5, 4}, {1, 5}, 0));
  ExpectValues(std::make_shared<Tensor>(sums[1]->To(DataType::kFLOAT32)),
               Iota(8, 1));

  // Symmetric Scatter -> Gather when target set excludes source device,
  // non-zero source rank, and uneven shard with an empty tail.
  {
    auto src0 = MakeTensor(Iota(6), {2, 3}, devices[0])->RequiresGrad();
    auto sc_remote = std::make_shared<autograd::comm::Scatter>(
        std::vector<Device>{devices[1]}, 0, &group);
    auto out_remote = sc_remote->Apply({src0});
    ASSERT_EQ(out_remote.size(), 1u);
    EXPECT_EQ(out_remote[0]->GetDevice(), devices[1]);
    ExpectValues(out_remote[0], Iota(6));
    auto grad_remote = MakeTensor(Iota(6, 10), {2, 3}, devices[1]);
    auto dx_remote = sc_remote->Backward({grad_remote})[0];
    EXPECT_EQ(dx_remote->GetDevice(), devices[0]);
    ExpectValues(dx_remote, Iota(6, 10));

    // Distinct non-zero source rank (device 1) scattering uneven [5, 4].
    auto src1 = MakeTensor(Iota(20), {4, 5}, devices[1])->Transpose(0, 1);
    auto sc1 = std::make_shared<autograd::comm::Scatter>(devices, -2, &group);
    auto shards1 = sc1->Apply({src1});
    ASSERT_EQ(shards1.size(), 2u);
    EXPECT_EQ(shards1[0]->Dims(), (Shape{3, 4}));
    EXPECT_EQ(shards1[1]->Dims(), (Shape{2, 4}));
    auto dx1 = sc1->Backward(shards1)[0];
    EXPECT_EQ(dx1->GetDevice(), devices[1]);
    ExpectValues(dx1, ReferenceGather(Iota(20), {5, 4}, {1, 5}, 0));

    // Uneven tail producing an empty shard on device 1.
    auto tiny = MakeTensor({7, 8, 9, 10}, {1, 4}, devices[0]);
    auto sc_tiny =
        std::make_shared<autograd::comm::Scatter>(devices, 0, &group);
    auto tiny_shards = sc_tiny->Apply({tiny});
    ASSERT_EQ(tiny_shards.size(), 2u);
    EXPECT_EQ(tiny_shards[0]->Dims(), (Shape{1, 4}));
    EXPECT_EQ(tiny_shards[1]->Dims(), (Shape{0, 4}));
    ExpectValues(sc_tiny->Backward(tiny_shards)[0], {7, 8, 9, 10});
  }
  EXPECT_DEATH(y_contig->grad_fn()->Backward({dy2}),
               "modified by an inplace operation");
  EXPECT_DEATH(y_trans->grad_fn()->Backward({dy4}),
               "modified by an inplace operation");
}

TEST_P(ViewBackwardTest, ExpandMiddleAxisBackwardMatchesReference) {
  auto x = Leaf(Iota(8, 0.5f), {2, 1, 4}, GetDevice());
  auto w = MakeTensor(Iota(40, 1.0f), {2, 5, 4}, GetDevice());
  auto y = x->Expand({2, 5, 4})->Mul(w);
  auto ones = MakeTensor(std::vector<float>(40, 1.0f), {2, 5, 4}, GetDevice());
  y->Backward(ones);
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dims(), (Shape{2, 1, 4}));
  // Each (n, c) sums w[n, r, c] over r = 0..4 with stride 4.
  std::vector<float> expected(8, 0.0f);
  for (int n = 0; n < 2; ++n) {
    for (int r = 0; r < 5; ++r) {
      for (int c = 0; c < 4; ++c) {
        expected[n * 4 + c] += 1.0f + static_cast<float>((n * 5 + r) * 4 + c);
      }
    }
  }
  ExpectValues(x->grad(), expected);
}

INFINI_TRAIN_REGISTER_TEST(ViewBackwardTest);
