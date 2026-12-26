#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/tensor/strided_ops_test_common.h"

using namespace infini_train;
using namespace infini_train::test;

namespace {
class CountUpdates final : public autograd::PostAccumulateGradHook {
 public:
  void operator()(const TensorPtr &grad) override {
    ++calls;
    observed = grad.get();
  }
  int calls = 0;
  Tensor *observed = nullptr;
};

class BypassUpdate final : public autograd::PreAccumulateGradHook {
 public:
  bool TryBypassAccumulate(const TensorPtr &, const TensorPtr &grad, bool,
                           float) override {
    received = grad;
    return true;
  }
  void operator()(const TensorPtr &) override { FAIL(); }
  TensorPtr received;
};
}  // namespace

TEST_P(StridedOpsTest, EmbeddingReusesExistingGradAndRunsPostHookOnce) {
  REQUIRE_LAYOUT_SUPPORT(
      {"EmbeddingForward", Writes("EmbeddingBackwardAccumulate", 2)});
  LayoutConfigGuard guard(false, false);
  const auto device = GetDevice();
  const auto ids = BinaryOperand({3}, {1, 0, 1}, device, DataType::kINT64);
  const auto weight =
      BinaryOperand({2, 2}, {1, 2, 3, 4}, device, DataType::kFLOAT32)
          ->RequiresGrad();
  const auto grad =
      BinaryOperand({2, 2}, {10, 20, 30, 40}, device, DataType::kFLOAT32);
  weight->set_grad(grad);
  const auto hook = std::make_shared<CountUpdates>();
  weight->RegisterPostAccumulateGradHook(hook);
  const auto accumulator = weight->grad_accumulator();
  const auto output =
      std::make_shared<autograd::Embedding>()->Apply({ids, weight})[0];
  const auto dy =
      BinaryOperand({3, 2}, {1, 2, 3, 4, 5, 6}, device, DataType::kFLOAT32);
  const auto version = grad->Version();
  const auto *address = grad->DataPtr();
  const auto before = TensorBuffer::AllocationCount();
  output->Backward(dy);
  EXPECT_EQ(TensorBuffer::AllocationCount(), before);
  EXPECT_EQ(weight->grad()->DataPtr(), address);
  EXPECT_EQ(grad->Version(), version + 1);
  EXPECT_EQ(hook->calls, 1);
  EXPECT_EQ(hook->observed, grad.get());
  EXPECT_NE(weight->grad_accumulator(), accumulator);
  ExpectExactValues(grad, {13, 24, 36, 48});
}

TEST_P(StridedOpsTest, TiedLinearEmbeddingReusesPendingGradForBothZeroModes) {
  REQUIRE_LAYOUT_SUPPORT({"EmbeddingForward", "EmbeddingBackward",
                          "LinearForward", "LinearBackwardInput",
                          "LinearBackwardWeight",
                          Writes("EmbeddingBackwardAccumulate", 2)});
  const auto device = GetDevice();
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    // CPU Linear and EmbeddingForward currently only implement FP32.
    if (device.IsCPU() && dtype == DataType::kBFLOAT16) continue;
    for (bool set_to_none : {true, false}) {
      SCOPED_TRACE(set_to_none);
      SCOPED_TRACE(static_cast<int>(dtype));
      TensorPtr reference;
      for (bool forced : {true, false}) {
        LayoutConfigGuard guard(forced, false);
        auto ids = BinaryOperand({3}, {1, 0, 1}, device, DataType::kINT64);
        auto w = BinaryOperand({3, 2}, {1, 2, 3, 4, 5, 6}, device, dtype)
                     ->RequiresGrad();
        w->set_grad(BinaryOperand({3, 2}, {8, 8, 8, 8, 8, 8}, device, dtype));
        w->ZeroGrad(set_to_none);
        const auto previous = w->grad();
        auto hook = std::make_shared<CountUpdates>();
        w->RegisterPostAccumulateGradHook(hook);
        auto embedding = std::make_shared<autograd::Embedding>();
        auto head = std::make_shared<autograd::Linear>();
        auto x = embedding->Apply({ids, w})[0];
        auto y = head->Apply({x, w})[0];
        auto dy =
            BinaryOperand({3, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1}, device, dtype);
        std::weak_ptr<Tensor> head_grad;
        head->RegisterBackwardPostHook(
            [&](auto *, const auto &grads, const auto &) {
              head_grad = grads[1];
            });
        uint64_t before = 0;
        embedding->RegisterBackwardPreHook([&](auto *, const auto &grads) {
          ASSERT_FALSE(head_grad.expired());
          EXPECT_EQ(head_grad.lock()->Dtype(), grads[0]->Dtype());
          EXPECT_EQ(w->grad().get(), previous.get());
          EXPECT_EQ(hook->calls, 0);
          before = TensorBuffer::AllocationCount();
        });
        y->Backward(dy);
        ASSERT_NE(before, 0u);
        // BF16 Linear produces FP32 dW. Only the final leaf cast allocates.
        const auto casts = dtype == DataType::kBFLOAT16 ? 1u : 0u;
        EXPECT_EQ(TensorBuffer::AllocationCount() - before, casts + forced);
        ASSERT_NE(w->grad(), nullptr);
        EXPECT_EQ(hook->calls, 1);
        EXPECT_EQ(hook->observed, w->grad().get());
        if (!set_to_none) EXPECT_EQ(w->grad().get(), previous.get());
        if (set_to_none && dtype == DataType::kFLOAT32)
          EXPECT_EQ(w->grad().get(), head_grad.lock().get());
        ExpectExactValues(w->grad(), {6, 8, 7, 10, 3, 4});
        if (forced)
          reference = w->grad();
        else
          ExpectSameBits(w->grad(), reference);
      }
    }
  }
}

TEST_P(StridedOpsTest, EmbeddingAccumulationStableRunsAndInvalidIds) {
  REQUIRE_LAYOUT_SUPPORT({StridedRead("EmbeddingBackwardAccumulate", 0),
                          StridedRead("EmbeddingBackwardAccumulate", 1),
                          Writes("EmbeddingBackwardAccumulate", 2)});
  LayoutConfigGuard guard(false, false);
  const auto device = GetDevice();
  const auto &kernel = Dispatcher::Instance().GetKernel(
      {device.type(), "EmbeddingBackwardAccumulate"});
  // Logical IDs are [1, -1, 1, 4, 1, 0, 1, 2]. The cancellation in column
  // zero distinguishes token order. Column one catches per-token rounding.
  // Column two must round a halfway sum before adding it to -1.
  auto ids =
      BinaryOperand({4, 2}, {1, 1, -1, 0, 1, 1, 4, 2}, device, DataType::kINT64)
          ->Transpose(0, 1);
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    const float large = dtype == DataType::kFLOAT16 ? 4096.f : 16777216.f;
    const float half_ulp = dtype == DataType::kFLOAT16 ? 1.f / 2048 : 1.f / 256;
    auto dy = BinaryOperand({3, 2, 4}, {large, 8, 1,        8, -large, 2, 1, 3,
                                        1,     8, 1,        8, 1,      4, 0, 5,
                                        1,     8, half_ulp, 8, 0,      0, 0, 0},
                            device, dtype)
                  ->Permute({1, 2, 0});
    TensorPtr previous;
    for (int trial = 0; trial < 3; ++trial) {
      auto grad = BinaryOperand({3, 3}, {10, 20, 0, 0, 256, -1, 30, 40, 0},
                                device, dtype);
      const auto version = grad->Version();
      const auto before = TensorBuffer::AllocationCount();
      kernel.Call<void>(ids, dy, grad);
      EXPECT_EQ(TensorBuffer::AllocationCount(), before);
      EXPECT_EQ(grad->Version(), version + 1);
      ExpectExactValues(
          grad, {12, 24, 0, dtype == DataType::kFLOAT16 ? 2.f : 1.f,
                 dtype == DataType::kBFLOAT16 ? 260.f : 259.f,
                 dtype == DataType::kFLOAT32 ? half_ulp : 0.f, 33, 45, 0});
      if (previous) ExpectSameBits(grad, previous);
      previous = grad;
    }
  }
}

TEST_P(StridedOpsTest, EmbeddingAccumulationPreservesFP64) {
  REQUIRE_LAYOUT_SUPPORT({Writes("EmbeddingBackwardAccumulate", 2)},
                         DataType::kFLOAT64);
  const auto device = GetDevice();
  auto ids = BinaryOperand({2}, {0, 0}, device, DataType::kINT64);
  // The first column needs FP64 in the run sum, the second in the final add.
  auto dy =
      BinaryOperand({2, 2}, {16777216, 1, 1, 0}, device, DataType::kFLOAT64);
  auto grad = BinaryOperand({1, 2}, {0, 16777216}, device, DataType::kFLOAT64);
  Dispatcher::Instance().Call<void>(
      {device.type(), "EmbeddingBackwardAccumulate"}, ids, dy, grad);
  const auto host = grad->To(Device());
  const auto *values = static_cast<const double *>(host.DataPtr());
  EXPECT_EQ(values[0], 16777217.0);
  EXPECT_EQ(values[1], 16777217.0);
}

TEST_P(StridedOpsTest, EmbeddingAccumulationRejectsAliasesAndSkipsEmptyInput) {
  REQUIRE_LAYOUT_SUPPORT({Writes("EmbeddingBackwardAccumulate", 2)});
  const auto device = GetDevice();
  const auto &kernel = Dispatcher::Instance().GetKernel(
      {device.type(), "EmbeddingBackwardAccumulate"});
  auto grad = BinaryOperand({2, 2}, {1, 2, 3, 4}, device, DataType::kFLOAT32);
  auto ids = BinaryOperand({2}, {1, 0}, device, DataType::kINT64);
  const auto version = grad->Version();
  EXPECT_THROW(kernel.Call<void>(ids, grad->Detach(), grad),
               std::invalid_argument);
  auto dy = BinaryOperand({2, 2}, {5, 6, 7, 8}, device, DataType::kFLOAT32);
  EXPECT_THROW(kernel.Call<void>(ids, dy, grad->Transpose(0, 1)),
               std::invalid_argument);
  EXPECT_THROW(
      kernel.Call<void>(ids, dy, grad->Narrow(0, 0, 1)->Expand({2, 2})),
      std::invalid_argument);
  EXPECT_THROW(kernel.Call<void>(dy, dy, grad), std::invalid_argument);
  auto empty_ids = std::make_shared<Tensor>(std::vector<int64_t>{0},
                                            DataType::kINT64, device);
  auto empty_dy = std::make_shared<Tensor>(std::vector<int64_t>{0, 2},
                                           DataType::kFLOAT32, device);
  EXPECT_THROW(kernel.Call<void>(ids, empty_dy, grad), std::invalid_argument);
  kernel.Call<void>(empty_ids, empty_dy, grad);
  EXPECT_EQ(grad->Version(), version);
  ExpectExactValues(grad, {1, 2, 3, 4});
}

TEST_P(StridedOpsTest, EmbeddingFallsBackForHooksOverwriteLayoutsAndAliasing) {
  REQUIRE_LAYOUT_SUPPORT({"EmbeddingForward", "EmbeddingBackward",
                          "AccumulateGrad",
                          Writes("EmbeddingBackwardAccumulate", 2)});
  enum class Mode {
    kPreHook,
    kPostHook,
    kOverwrite,
    kForced,
    kLegacy,
    kAlias,
    kExpanded,
    kNonLeaf
  };
  const auto device = GetDevice();
  auto ids = BinaryOperand({2}, {1, 0}, device, DataType::kINT64);
  for (auto mode :
       {Mode::kPreHook, Mode::kPostHook, Mode::kOverwrite, Mode::kForced,
        Mode::kLegacy, Mode::kAlias, Mode::kExpanded, Mode::kNonLeaf}) {
    SCOPED_TRACE(static_cast<int>(mode));
    LayoutConfigGuard guard(mode == Mode::kForced, mode == Mode::kLegacy);
    auto w = BinaryOperand({2, 2}, {1, 2, 3, 4}, device, DataType::kFLOAT32)
                 ->RequiresGrad();
    auto grad =
        BinaryOperand({2, 2}, {10, 20, 30, 40}, device, DataType::kFLOAT32);
    w->set_grad(grad);
    auto dy = BinaryOperand({2, 2}, {1, 2, 3, 4}, device, DataType::kFLOAT32);
    auto pre = std::make_shared<BypassUpdate>();
    if (mode == Mode::kPreHook) w->RegisterPreAccumulateGradHook(pre);
    if (mode == Mode::kOverwrite) w->MarkGradOverwriteOnNextAccum();
    if (mode == Mode::kAlias) dy = grad->Detach();
    if (mode == Mode::kExpanded) dy = dy->Narrow(0, 0, 1)->Expand({2, 2});
    auto fn = std::make_shared<autograd::Embedding>();
    auto output =
        fn->Apply({ids, mode == Mode::kNonLeaf ? w->Transpose(0, 1) : w})[0];
    TensorPtr observed;
    if (mode == Mode::kPostHook)
      fn->RegisterBackwardPostHook([&](auto *, const auto &grads,
                                       const auto &) { observed = grads[1]; });
    const auto before = TensorBuffer::AllocationCount();
    output->Backward(dy);
    EXPECT_GT(TensorBuffer::AllocationCount(), before);
    EXPECT_FALSE(w->HasGradOverwriteFlag());
    if (mode == Mode::kPreHook) {
      ExpectExactValues(pre->received, {3, 4, 1, 2});
      ExpectExactValues(grad, {10, 20, 30, 40});
    } else if (mode == Mode::kOverwrite) {
      ExpectExactValues(grad, {3, 4, 1, 2});
    } else if (mode == Mode::kAlias) {
      ExpectExactValues(grad, {40, 60, 40, 60});
    } else if (mode == Mode::kExpanded) {
      ExpectExactValues(grad, {11, 22, 31, 42});
    } else if (mode == Mode::kNonLeaf) {
      ExpectExactValues(grad, {13, 21, 34, 42});
    } else {
      if (mode == Mode::kPostHook) ExpectExactValues(observed, {3, 4, 1, 2});
      ExpectExactValues(grad, {13, 24, 31, 42});
    }
  }
}

TEST_P(StridedOpsTest, EmbeddingStandaloneBackwardLeavesLeafUntouched) {
  REQUIRE_LAYOUT_SUPPORT({"EmbeddingForward", "EmbeddingBackward"});
  const auto device = GetDevice();
  auto ids = BinaryOperand({2}, {1, 0}, device, DataType::kINT64);
  auto w =
      BinaryOperand({2, 1}, {1, 2}, device, DataType::kFLOAT32)->RequiresGrad();
  auto grad = BinaryOperand({2, 1}, {10, 20}, device, DataType::kFLOAT32);
  w->set_grad(grad);
  auto dy = BinaryOperand({2, 1}, {3, 4}, device, DataType::kFLOAT32);
  auto fn = std::make_shared<autograd::Embedding>();
  fn->Apply({ids, w});
  const auto version = grad->Version();
  auto result = fn->Backward({dy});
  EXPECT_EQ(grad->Version(), version);
  ExpectExactValues(result[1], {4, 3});
  ExpectExactValues(grad, {10, 20});
}

TEST_P(StridedOpsTest, EmbeddingExplicitBackwardInPreHookDoesNotAccumulate) {
  REQUIRE_LAYOUT_SUPPORT({"EmbeddingForward", "EmbeddingBackward",
                          Writes("EmbeddingBackwardAccumulate", 2)});
  LayoutConfigGuard guard(false, false);
  const auto device = GetDevice();
  auto ids = BinaryOperand({2}, {1, 0}, device, DataType::kINT64);
  auto w =
      BinaryOperand({2, 1}, {1, 2}, device, DataType::kFLOAT32)->RequiresGrad();
  auto grad = BinaryOperand({2, 1}, {10, 20}, device, DataType::kFLOAT32);
  w->set_grad(grad);
  auto output = std::make_shared<autograd::Embedding>()->Apply({ids, w})[0];
  const auto version = grad->Version();
  TensorPtr explicit_grad;
  output->grad_fn()->RegisterBackwardPreHook([&](auto *fn, const auto &gs) {
    explicit_grad = fn->Backward(gs)[1];
    EXPECT_EQ(grad->Version(), version);
  });
  output->Backward(BinaryOperand({2, 1}, {3, 4}, device, DataType::kFLOAT32));
  ExpectExactValues(explicit_grad, {4, 3});
  EXPECT_EQ(grad->Version(), version + 1);
  ExpectExactValues(grad, {14, 23});
}

TEST_P(StridedOpsTest, EmbeddingDoesNotMutateSharedPendingGrad) {
  REQUIRE_LAYOUT_SUPPORT({"EmbeddingForward", "EmbeddingBackward",
                          "LinearForward", "LinearBackwardInput",
                          "LinearBackwardWeight"});
  LayoutConfigGuard guard(false, false);
  const auto device = GetDevice();
  for (bool alias : {false, true}) {
    auto ids = BinaryOperand({2}, {1, 1}, device, DataType::kINT64);
    auto w = BinaryOperand({2, 1}, {1, 2}, device, DataType::kFLOAT32)
                 ->RequiresGrad();
    auto x = std::make_shared<autograd::Embedding>()->Apply({ids, w})[0];
    auto head = std::make_shared<autograd::Linear>();
    auto y = head->Apply({x, w})[0];
    TensorPtr retained;
    head->RegisterBackwardPostHook(
        [&](auto *, const auto &grads, const auto &) {
          retained = alias ? grads[1]->Detach() : grads[1];
        });
    y->Backward(
        BinaryOperand({2, 2}, {1, 0, 0, 1}, device, DataType::kFLOAT32));
    ExpectExactValues(retained, {2, 2});
    ExpectExactValues(w->grad(), {2, 5});
  }
}

TEST_P(StridedOpsTest, ExplicitLeafSelfAccumulationStillAdds) {
  REQUIRE_LAYOUT_SUPPORT({"AccumulateGrad"});
  auto w = BinaryOperand({2}, {1, 2}, GetDevice(), DataType::kFLOAT32)
               ->RequiresGrad();
  w->set_grad(BinaryOperand({2}, {3, 4}, GetDevice(), DataType::kFLOAT32));
  w->Backward(w->grad());
  ExpectExactValues(w->grad(), {6, 8});
}

TEST_P(StridedOpsTest, EmbeddingWaitsForLastLeafDependency) {
  REQUIRE_LAYOUT_SUPPORT({"EmbeddingForward", "EmbeddingBackward", "AddForward",
                          "AddBackward", "AccumulateGrad"});
  const auto device = GetDevice();
  auto ids = BinaryOperand({2}, {1, 1}, device, DataType::kINT64);
  auto w =
      BinaryOperand({2, 1}, {1, 2}, device, DataType::kFLOAT32)->RequiresGrad();
  auto grad = BinaryOperand({2, 1}, {10, 20}, device, DataType::kFLOAT32);
  w->set_grad(grad);
  const auto version = grad->Version();
  auto a = std::make_shared<autograd::Embedding>()->Apply({ids, w})[0];
  auto b = std::make_shared<autograd::Embedding>()->Apply({ids, w})[0];
  bool observed = false;
  b->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &) {
    observed = true;
    EXPECT_EQ(grad->Version(), version);
  });
  a->Add(b)->Backward(
      BinaryOperand({2, 1}, {1, 2}, device, DataType::kFLOAT32));
  EXPECT_TRUE(observed);
  EXPECT_EQ(grad->Version(), version + 1);
  ExpectExactValues(grad, {10, 26});
}

TEST_P(StridedOpsTest, EmbeddingFailedBackwardDiscardsPendingHeadGrad) {
  REQUIRE_LAYOUT_SUPPORT({"EmbeddingForward", "EmbeddingBackward",
                          "LinearForward", "LinearBackwardInput",
                          "LinearBackwardWeight"});
  const auto device = GetDevice();
  auto ids = BinaryOperand({2}, {1, 1}, device, DataType::kINT64);
  auto w =
      BinaryOperand({2, 1}, {1, 2}, device, DataType::kFLOAT32)->RequiresGrad();
  auto leaf = w->grad_accumulator();
  auto x = std::make_shared<autograd::Embedding>()->Apply({ids, w})[0];
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
  ids->Fill(0);
  auto dy = BinaryOperand({2, 2}, {1, 0, 0, 1}, device, DataType::kFLOAT32);
  EXPECT_THROW(y->Backward(dy), std::runtime_error);
  EXPECT_EQ(w->grad(), nullptr);
  auto seed = BinaryOperand({2, 1}, {3, 4}, device, DataType::kFLOAT32);
  leaf->BackwardPartial(seed, 0);
  EXPECT_EQ(w->grad(), nullptr);
  leaf->BackwardPartial(seed, 0);
  ExpectExactValues(w->grad(), {6, 8});
}
