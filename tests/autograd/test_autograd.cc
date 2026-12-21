#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/accumulate.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/common/hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"

#include "infini_train/src/tensor_access.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

// ============================================================================
// Forward / Backward — CPU + CUDA
// ============================================================================

class AutogradForwardTest : public infini_train::test::InfiniTrainTest {};
class AutogradBackwardTest : public infini_train::test::InfiniTrainTest {};

class ThrowOnBackwardFunction : public autograd::Function {
 public:
  ThrowOnBackwardFunction() : Function("ThrowOnBackwardFunction") {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    const auto &input = inputs[0];
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                           input->GetDevice());
    output->CopyFrom(input);
    return {output};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &) override {
    throw std::runtime_error("aborted backward");
  }
};

class SaveOutputForBackwardFunction : public autograd::Function {
 public:
  static constexpr char kType[] = "SaveOutputForBackwardFunction";

  SaveOutputForBackwardFunction() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    const auto &input = input_tensors[0];
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                           input->GetDevice());
    output->CopyFrom(input);
    return {output};
  }

  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override {
    ctx_.SaveForBackward({output_tensors[0]});
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    return {grad_outputs[0]};
  }

  std::shared_ptr<Tensor> GetSavedTensor() const {
    return ctx_.GetSavedTensors()[0];
  }
};

class NeedsInputGradFunction : public autograd::Function {
 public:
  static constexpr char kType[] = "NeedsInputGradFunction";

  NeedsInputGradFunction() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    const auto &input = input_tensors[0];
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                           input->GetDevice());
    output->CopyFrom(input);
    return {output};
  }

  void SetupContext(const std::vector<std::shared_ptr<Tensor>> &input_tensors,
                    const std::vector<std::shared_ptr<Tensor>> &) override {
    observed_needs_input_grad_ = ctx_.needs_input_grad();
    ctx_.SaveForBackward({input_tensors[0]});
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    return {grad_outputs[0], nullptr};
  }

  const std::vector<bool> &observed_needs_input_grad() const {
    return observed_needs_input_grad_;
  }
  std::shared_ptr<Tensor> GetSavedTensor() const {
    return ctx_.GetSavedTensors()[0];
  }

 private:
  std::vector<bool> observed_needs_input_grad_;
};

class MarkNonDifferentiableFunction : public autograd::Function {
 public:
  static constexpr char kType[] = "MarkNonDifferentiableFunction";

  MarkNonDifferentiableFunction() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    const auto &input = input_tensors[0];
    auto differentiable = std::make_shared<Tensor>(
        input->Dims(), input->Dtype(), input->GetDevice());
    auto non_differentiable = std::make_shared<Tensor>(
        input->Dims(), input->Dtype(), input->GetDevice());
    differentiable->CopyFrom(input);
    non_differentiable->CopyFrom(input);
    return {differentiable, non_differentiable};
  }

  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override {
    ctx_.MarkNonDifferentiable({output_tensors[1]});
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    return {grad_outputs[0]};
  }
};

class ObserveAutocastContextFunction : public autograd::Function {
 public:
  static constexpr char kType[] = "ObserveAutocastContextFunction";

  ObserveAutocastContextFunction() : autograd::Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    const auto &input = input_tensors[0];
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                           input->GetDevice());
    output->CopyFrom(input);
    return {output};
  }

  void SetupContext(const std::vector<std::shared_ptr<Tensor>> &input_tensors,
                    const std::vector<std::shared_ptr<Tensor>> &) override {
    ctx_.SaveForBackward({input_tensors[0]});
    observed_forward_context_ = ctx_.forward_autocast_context();
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    return {grad_outputs[0]};
  }

  const AutocastContext &ObservedForwardContext() const {
    return observed_forward_context_;
  }
  const AutocastContext &ForwardAutocastContext() const {
    return ctx_.forward_autocast_context();
  }

  AutocastContext SnapshotWithForwardAutocastContextRestored() const {
    AutocastGuard guard(ctx_.forward_autocast_context());
    return GetCurrentAutocastContext();
  }

 private:
  AutocastContext observed_forward_context_;
};

TEST(AutogradTensorTest, DefaultTensorHasNoStorage) {
  Tensor uninit;
  EXPECT_EQ(uninit.DataPtr(), nullptr);
  EXPECT_EQ(uninit.Storage(), nullptr);
  EXPECT_EQ(uninit.NumElements(), 0u);
  EXPECT_EQ(uninit.Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(uninit.StorageOffset(), 0u);
  EXPECT_THROW(uninit.GetDevice(), std::runtime_error);
  EXPECT_THROW(uninit.Version(), std::runtime_error);
}

TEST_P(AutogradForwardTest, SavedOutputIsPackedWithoutAutogradMeta) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);

  auto fn = std::make_shared<SaveOutputForBackwardFunction>();
  auto outputs = fn->Apply({input});

  ASSERT_EQ(outputs.size(), 1);
  ASSERT_NE(fn->GetSavedTensor(), nullptr);
  EXPECT_NE(fn->GetSavedTensor().get(), outputs[0].get());
  EXPECT_EQ(fn->GetSavedTensor()->DataPtr(), outputs[0]->DataPtr());
  EXPECT_FALSE(fn->GetSavedTensor()->requires_grad());
  EXPECT_EQ(fn->GetSavedTensor()->grad_fn(), nullptr);
}

TEST_P(AutogradBackwardTest, GradAccumulatorHookLifetimeAndCycleFree) {
  const auto make_leaf = [this] {
    auto leaf = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, GetDevice(), true);
    leaf->Fill(2.0f);
    return leaf;
  };
  auto x = make_leaf();
  auto removed = x->grad_accumulator()->RegisterBackwardPreHook(
      [](auto *, const auto &) { ADD_FAILURE() << "removed hook ran"; });
  removed->Remove();
  int calls = 0;
  x->grad_accumulator()->RegisterBackwardPreHook(
      [&](auto *, const auto &) { ++calls; });
  auto handle = x->grad_accumulator()->RegisterBackwardPostHook(
      [](auto *, const auto &, const auto &) {});
  const std::weak_ptr accumulator = x->grad_accumulator();
  x->Mul(3.0f)->Backward();
  EXPECT_EQ(calls, 1);
  test::ExpectTensorFloatEqual(x->grad(), 3.0f);
  EXPECT_TRUE(accumulator.expired());
  handle->Remove();
  handle->Remove();

  handle = x->grad_accumulator()->RegisterBackwardPreHook(
      [](auto *, const auto &) {});
  x->ResetAccumulator();
  handle->Remove();
  auto y = x->Neg();
  handle = y->grad_fn()->RegisterBackwardPreHook([](auto *, const auto &) {});
  const std::weak_ptr fn = y->grad_fn();
  y.reset();
  EXPECT_TRUE(fn.expired());
  handle->Remove();
  handle = x->grad_accumulator()->RegisterBackwardPreHook(
      [](auto *, const auto &) {});
  x.reset();
  handle->Remove();

  auto z = make_leaf();
  z->grad_accumulator()->RegisterBackwardPreHook([](auto *, const auto &) {});
  auto unused = z->Mul(2.0f);
  const auto storage = TensorAccess::WeakStorage(*z);
  z.reset();
  EXPECT_FALSE(storage.expired());
  unused.reset();
  EXPECT_TRUE(storage.expired());

  auto p = make_leaf();
  // Two abandoned edges would leave a direct call waiting for a second seed.
  p->Add(p);
  auto seed = std::make_shared<Tensor>(p->Dims(), p->Dtype(), GetDevice());
  seed->Fill(1.0f);
  p->grad_accumulator()->BackwardPartial(seed, 0);
  test::ExpectTensorFloatEqual(p->grad(), 1.0f);
}

TEST_P(AutogradBackwardTest, OlderGraphPreservesNewAccumulatorHook) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  auto a = x->Mul(2.0f);
  auto b = x->Mul(3.0f);
  a->Backward();
  int calls = 0;
  x->grad_accumulator()->RegisterBackwardPreHook(
      [&](auto *, const auto &) { ++calls; });
  b->Backward();
  EXPECT_EQ(calls, 0);
  x->Mul(4.0f)->Backward();
  EXPECT_EQ(calls, 1);
  test::ExpectTensorFloatEqual(x->grad(), 9.0f);
}

TEST_P(AutogradBackwardTest, AbandonedIdentityCheckpointReleasesStorage) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  const auto storage = TensorAccess::WeakStorage(*x);
  auto outputs = utils::checkpoint::Checkpoint(
      [](const auto &xs) { return xs; }, {x}, /*use_reentrant=*/true);
  ASSERT_EQ(outputs.size(), 1u);
  ASSERT_EQ(outputs[0], x);
  ASSERT_NE(x->grad_fn(), nullptr);
  x.reset();
  EXPECT_FALSE(storage.expired());
  outputs[0].reset();
  EXPECT_TRUE(storage.expired());
}

TEST_P(AutogradBackwardTest,
       AbandonedMultiInputIdentityCheckpointReleasesStorage) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  const auto storage = TensorAccess::WeakStorage(*x);
  auto outputs = utils::checkpoint::Checkpoint(
      [](const auto &xs) {
        return std::vector<std::shared_ptr<Tensor>>{xs[0]};
      },
      {x, x->Neg(), x->Pow(2)}, /*use_reentrant=*/true);
  ASSERT_EQ(outputs.size(), 1u);
  ASSERT_EQ(outputs[0], x);
  ASSERT_NE(x->grad_fn(), nullptr);
  x.reset();
  outputs.clear();
  EXPECT_TRUE(storage.expired());
}

TEST_P(AutogradBackwardTest, FailedBackwardDiscardsPartialLeafGradient) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{3}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  auto bad = std::make_shared<ThrowOnBackwardFunction>()->Apply({x})[0];
  auto loss1 = x->Add(bad)->Sum(0);
  // Add sends its leaf gradient before the other branch throws.
  const std::weak_ptr accumulator = x->grad_accumulator();
  EXPECT_THROW(loss1->Backward(), std::runtime_error);
  EXPECT_EQ(x->grad(), nullptr);
  // Sum released its context before the other branch threw.
  EXPECT_THROW(loss1->grad_fn()->PrepareBackward(), std::runtime_error);

  // Keep loss1 alive so the new graph reuses the same accumulator.
  auto loss2 = x->Mul(5.0f)->Sum(0);
  ASSERT_EQ(x->grad_accumulator(), accumulator.lock());
  loss2->Backward();
  test::ExpectTensorNear(x->grad(), {5.0f, 5.0f, 5.0f}, 0.0f);
}

TEST_P(AutogradBackwardTest, DirectBackwardPartialClearsFailedSibling) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  auto bad = std::make_shared<ThrowOnBackwardFunction>()->Apply({x})[0];
  auto fn = x->Add(bad)->grad_fn();
  auto seed = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
  seed->Fill(1.0f);
  auto leaf = x->grad_accumulator();
  EXPECT_THROW(fn->BackwardPartial(seed, 0), std::runtime_error);
  // Without another PrepareBackward, the leaf must still wait for two edges.
  leaf->BackwardPartial(seed, 0);
  EXPECT_EQ(x->grad(), nullptr);
  leaf->BackwardPartial(seed, 0);
  test::ExpectTensorFloatEqual(x->grad(), 2.0f);
}

TEST_P(AutogradBackwardTest, DirectBackwardPartialDropsSiblingBeforeArrival) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  auto v = x->Neg();
  auto b1 = v->Mul(3.0f);
  auto b2 = v->Mul(4.0f);
  auto seed = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
  seed->Fill(1.0f);
  b1->grad_fn()->RegisterBackwardPreHook(
      [&](auto *, const auto &) { b2.reset(); });
  b1->grad_fn()->BackwardPartial(seed, 0);
  test::ExpectTensorFloatEqual(x->grad(), -3.0f);
}

TEST_P(AutogradBackwardTest, PrepreparedInnerDroppedInOuterDirectBackward) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  auto v = x->Neg();
  auto inner = v->Mul(5.0f);
  auto outer = v->Add(v);
  auto one = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
  one->Fill(1.0f);
  inner->grad_fn()->PrepareBackward();
  outer->grad_fn()->RegisterBackwardPreHook(
      [&](auto *, const auto &) { inner.reset(); });
  outer->grad_fn()->BackwardPartial(one, 0);
  test::ExpectTensorFloatEqual(x->grad(), -2.0f);
}

TEST_P(AutogradBackwardTest, DirectBackwardPartialDrainsAfterSiblingDrop) {
  for (bool nested : {false, true}) {
    SCOPED_TRACE(nested);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{},
                                      DataType::kFLOAT32, GetDevice(), true);
    x->Fill(2.0f);
    auto v = x->Neg();
    auto a = v->Mul(3.0f);
    auto b2 = v->Mul(4.0f);
    auto y = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice(), true);
    y->Fill(1.0f);
    auto c = y->Neg();
    auto root = a->Add(c);
    auto seed = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
    seed->Fill(1.0f);
    int visits = 0;
    v->grad_fn()->RegisterBackwardPreHook(
        [&](auto *, const auto &) { ++visits; });
    const std::weak_ptr pending = v->grad_fn();
    v.reset();  // Only the graph edges now own the waiting node.
    // The inner pass consumes one counted edge to x and drops another.
    auto inner = nested ? x->Mul(5.0f) : nullptr;
    auto unused = nested ? x->Mul(7.0f) : nullptr;
    if (nested) {
      inner->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &) {
        b2.reset();
        unused.reset();
      });
    }
    c->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &) {
      // a has delivered its gradient, but v is still waiting for b2.
      EXPECT_EQ(visits, 0);
      EXPECT_EQ(x->grad(), nullptr);
      if (nested) {
        inner->Backward();
        test::ExpectTensorFloatEqual(x->grad(), 5.0f);
      } else {
        b2.reset();
      }
    });
    root->grad_fn()->BackwardPartial(seed, 0);
    EXPECT_EQ(visits, 1);
    EXPECT_TRUE(pending.expired());
    test::ExpectTensorFloatEqual(x->grad(), nested ? 2.0f : -3.0f);
    test::ExpectTensorFloatEqual(y->grad(), -1.0f);
  }
}

TEST_P(AutogradBackwardTest,
       DirectBackwardPartialPinsWaitingLeafForExternalGrad) {
  struct CountUpdates final : autograd::PostAccumulateGradHook {
    void operator()(const std::shared_ptr<Tensor> &) override { ++calls; }
    int calls = 0;
  };
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  auto g = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
  g->Fill(0.0f);
  x->set_grad(g);
  auto hook = std::make_shared<CountUpdates>();
  x->RegisterPostAccumulateGradHook(hook);
  auto z = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice(), true);
  z->Fill(1.0f);
  auto a = x->Neg();
  auto b = x->Neg();
  auto c = z->Neg();
  auto root = a->Add(c);
  auto one = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
  one->Fill(1.0f);
  c->grad_fn()->RegisterBackwardPreHook(
      [&](auto *, const auto &) { b.reset(); });
  x.reset();
  root->grad_fn()->BackwardPartial(one, 0);
  test::ExpectTensorFloatEqual(g, -1.0f);
  EXPECT_EQ(hook->calls, 1);
}

TEST_P(AutogradBackwardTest, NestedFailureRestoresPendingOuterLeafGradient) {
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  w->Fill(4.0f);
  auto branch = w->Mul(2.0f);
  branch->grad_fn()->RegisterBackwardPreHook([w](auto *, const auto &) {
    auto bad = std::make_shared<ThrowOnBackwardFunction>()->Apply({w})[0];
    EXPECT_THROW(w->Add(bad)->Backward(), std::runtime_error);
    EXPECT_EQ(w->grad(), nullptr);
  });
  w->Add(branch)->Backward();
  test::ExpectTensorFloatEqual(w->grad(), 3.0f);
}

TEST_P(AutogradBackwardTest,
       NestedBackwardConsumingIndependentLeafRestoresRemainingCount) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  auto z = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice(), true);
  z->Fill(1.0f);
  auto a = x->Mul(2.0f);
  auto b = x->Mul(3.0f);
  auto outer = z->Neg();
  auto one = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
  one->Fill(1.0f);
  outer->grad_fn()->RegisterBackwardPreHook(
      [&](auto *, const auto &) { a->Backward(); });
  outer->Backward();
  test::ExpectTensorFloatEqual(x->grad(), 2.0f);
  b->grad_fn()->BackwardPartial(one, 0);
  test::ExpectTensorFloatEqual(x->grad(), 5.0f);
}

TEST_P(AutogradBackwardTest, PrebuiltNestedBackwardRestoresOuterDependencies) {
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  w->Fill(4.0f);
  auto inner = w->Mul(5.0f);
  auto branch = w->Mul(2.0f);
  const std::weak_ptr accumulator = w->grad_accumulator();
  auto z = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  z->Fill(2.0f);
  auto other_node = z->Neg();
  auto b1 = other_node->Mul(3.0f);
  auto b2 = other_node->Mul(4.0f);
  std::shared_ptr<Tensor> outlived;
  branch->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &) {
    inner->Backward();
    EXPECT_EQ(w->grad_accumulator(), accumulator.lock());
    // Discarding a temporary branch must not subtract an outer dependency.
    w->Mul(7.0f);
    outlived = other_node->Mul(7.0f);
  });
  w->Add(branch)->Backward();
  test::ExpectTensorFloatEqual(w->grad(), 8.0f);

  outlived.reset();
  auto seed = std::make_shared<Tensor>(z->Dims(), z->Dtype(), GetDevice());
  seed->Fill(1.0f);
  b1->grad_fn()->BackwardPartial(seed, 0);
  EXPECT_EQ(z->grad(), nullptr);
  b2->grad_fn()->BackwardPartial(seed, 0);
  test::ExpectTensorFloatEqual(z->grad(), -7.0f);
}

TEST_P(AutogradBackwardTest, PrepreparedInnerRestoresPendingOuterLeafGradient) {
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  w->Fill(4.0f);
  auto inner = w->Mul(5.0f);
  auto branch = w->Mul(2.0f);
  auto outer = w->Add(branch);
  auto seed = std::make_shared<Tensor>(w->Dims(), w->Dtype(), GetDevice());
  seed->Fill(1.0f);
  inner->grad_fn()->PrepareBackward();
  branch->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &) {
    // Add has already sent its first contribution to the shared leaf.
    EXPECT_EQ(w->grad(), nullptr);
    inner->grad_fn()->BackwardPartial(seed, 0);
    test::ExpectTensorFloatEqual(w->grad(), 5.0f);
  });
  outer->Backward();
  test::ExpectTensorFloatEqual(w->grad(), 8.0f);
}

TEST_P(AutogradBackwardTest, NestedBackwardRejectsActiveSharedNonLeaf) {
  enum class Entry { kBackward, kDirect, kPreprepared };
  for (auto entry : {Entry::kBackward, Entry::kDirect, Entry::kPreprepared}) {
    SCOPED_TRACE(static_cast<int>(entry));
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{},
                                      DataType::kFLOAT32, GetDevice(), true);
    x->Fill(2.0f);
    auto v = x->Neg();
    auto inner = v->Mul(5.0f);
    auto outer = v->Mul(2.0f);
    auto seed = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
    seed->Fill(1.0f);
    int visits = 0;
    bool rejected = false;
    if (entry == Entry::kPreprepared) inner->grad_fn()->PrepareBackward();
    v->grad_fn()->RegisterBackwardPreHook(
        [&](auto *, const auto &) { ++visits; });
    outer->grad_fn()->RegisterBackwardPreHook([&](auto *, const auto &grads) {
      try {
        if (entry == Entry::kBackward)
          inner->Backward();
        else
          inner->grad_fn()->BackwardPartial(seed, 0);
      } catch (const std::runtime_error &error) {
        rejected = true;
        const std::string_view message(error.what());
        EXPECT_TRUE(
            message.ends_with("currently active in an enclosing backward pass"))
            << message;
      }
      EXPECT_EQ(visits, 0);
      EXPECT_EQ(x->grad(), nullptr);
      ASSERT_EQ(grads.size(), 1u);
      test::ExpectTensorFloatEqual(grads[0], 1.0f);
    });
    // Also invoke the hook from a recursive engine step.
    (entry == Entry::kDirect ? outer->Mul(1.0f) : outer)->Backward();
    EXPECT_TRUE(rejected);
    EXPECT_EQ(visits, 1);
    test::ExpectTensorFloatEqual(x->grad(), -2.0f);
  }
}

TEST_P(AutogradBackwardTest, BackwardPartialRejectsInvalidOutputIndices) {
  ONLY_CPU();
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(1.0f);
  auto fn = x->Neg()->grad_fn();
  EXPECT_DEATH(fn->BackwardPartial(nullptr, 1), "grad_output_idx");
  EXPECT_DEATH(x->grad_accumulator()->BackwardPartial(nullptr, 1),
               "grad_output_idx");
}

TEST_P(AutogradForwardTest, EmptyViewsAvoidUnrepresentableOffsetsAndStrides) {
  ONLY_CPU();
  LayoutConfigGuard guard(false, false);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{0, 1, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto expanded = x->Expand({0, 1LL << 62, 4});
  auto flat = expanded->Flatten(1, 1);
  EXPECT_EQ(flat->Storage(), x->Storage());
  EXPECT_EQ(flat->Dims(), expanded->Dims());
  EXPECT_EQ(flat->Strides(), expanded->Strides());

  Tensor bytes({0, 4}, DataType::kUINT8, GetDevice());
  auto empty = TensorAccess::Alias(bytes, {0, 4}, {0, 1LL << 62});
  EXPECT_EQ(empty->Slice(1, 4, 4)->StorageOffset(), 0u);
  EXPECT_EQ(empty->Split({4, 0}, 1)[1]->StorageOffset(), 0u);
}

TEST_P(AutogradBackwardTest, SetDataPreservesSourceGraph) {
  auto source = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kFLOAT32, GetDevice(), true);
  source->Fill(3.0f);
  auto loss = source->Pow(2)->Sum(0);
  Tensor target(source->Dims(), source->Dtype(), GetDevice());
  const auto version = source->Version();
  target.SetData(*source, 0, false);
  EXPECT_EQ(source->Version(), version);
  loss->Backward();
  test::ExpectTensorFloatEqual(source->grad(), {6.0f, 6.0f});
}

TEST_P(AutogradBackwardTest, SavedTensorDetectsReboundOffset) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                       DataType::kFLOAT32, GetDevice());
  base->Fill(2.0f);
  auto view = std::make_shared<Tensor>(*base, 0, std::vector<int64_t>{1});
  view->set_requires_grad(true);
  auto loss = view->Pow(2)->Sum(0);
  const auto version = base->Version();
  view->SetData(*base, sizeof(float), false);
  EXPECT_EQ(view->Version(), version);
  EXPECT_THROW(loss->Backward(), std::runtime_error);
}

TEST_P(AutogradBackwardTest, ViewsRejectReboundParentBeforeAccumulating) {
  if (!Dispatcher::Instance().SupportsLayoutViews(GetDevice().type()))
    GTEST_SKIP() << "Backend has no layout views";
  test::StrideFeedbackGuard feedback;
  LayoutConfig::SetLegacyViews(false);
  auto check = [this](auto make_view) {
    for (bool offset_only : {false, true}) {
      SCOPED_TRACE(offset_only ? "new offset" : "new storage");
      auto base = std::make_shared<Tensor>(std::vector<int64_t>{4, 2},
                                           DataType::kFLOAT32, GetDevice());
      base->Fill(2.0f);
      auto x = base->Narrow(0, 0, 2)->RequiresGrad();
      auto view = make_view(x);
      ASSERT_EQ(view->Storage(), x->Storage());
      auto loss = view->Pow(2)->Sum(1)->Sum(0);
      if (offset_only) {
        x->SetData(*base, 4 * sizeof(float), false);
      } else {
        auto other =
            std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
        other->Fill(0.0f);
        x->SetData(*other, 0, false);
      }
      ASSERT_EQ(view->Version(), x->Version());
      EXPECT_THROW(loss->Backward(), std::runtime_error);
      EXPECT_EQ(x->grad(), nullptr);
    }
  };
  check([](const auto &x) { return x->Narrow(0, 0, 1); });
  check([](const auto &x) { return x->Transpose(0, 1); });
  check([](const auto &x) { return x->Split(1, 0)[1]; });
}

TEST_P(AutogradBackwardTest, ReboundViewFailsBeforeUpdatingLeaves) {
  LayoutConfigGuard guard(false, false);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  for (bool drop : {false, true}) {
    SCOPED_TRACE(drop);
    auto v = x->Narrow(0, 0, 1);
    v->SetData(*x, sizeof(float), false);
    auto loss = v->Pow(2)->Sum(0);
    if (drop) v.reset();
    EXPECT_THROW(loss->Backward(), std::runtime_error);
    EXPECT_EQ(x->grad(), nullptr);
  }

  // Sum does not save its input. Only the edge to the view survives.
  auto v = x->Narrow(0, 0, 1);
  v->SetData(*x, sizeof(float), false);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{}, x->Dtype(),
                                       GetDevice(), true);
  bias->Fill(1.0f);
  auto loss = bias->Add(v->Sum(0));
  std::weak_ptr<Tensor> dropped = v;
  v.reset();
  ASSERT_TRUE(dropped.expired());
  EXPECT_THROW(loss->Backward(), std::runtime_error);
  EXPECT_EQ(bias->grad(), nullptr);
  EXPECT_EQ(x->grad(), nullptr);
}

TEST_P(AutogradBackwardTest, SplitRejectsOnlyTheReboundOutput) {
  LayoutConfigGuard guard(false, false);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  auto chunks = x->Split(1, 0);
  chunks[1]->SetData(*x, 0, false);
  auto seed = chunks[0]->Detach();
  ASSERT_THROW(chunks[1]->Backward(seed), std::runtime_error);
  ASSERT_THROW(chunks[1]->grad_fn()->BackwardPartial(seed, 1),
               std::runtime_error);
  EXPECT_EQ(x->grad(), nullptr);
  chunks[0]->Backward(seed);
  test::ExpectTensorFloatEqual(x->grad(), {2.0f, 0.0f});
}

TEST_P(AutogradBackwardTest, ViewRejectsChangedParentVersionDomain) {
  if (!Dispatcher::Instance().SupportsLayoutViews(GetDevice().type()))
    GTEST_SKIP() << "Backend has no layout views";
  LayoutConfigGuard guard(false, false);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32,
                                    GetDevice(), true);
  x->Fill(2.0f);
  auto loss = x->Narrow(0, 0, 1)->Sum(0);
  TensorAccess::ForkVersionDomain(*x);
  EXPECT_THROW(loss->Backward(), std::runtime_error);
  EXPECT_EQ(x->grad(), nullptr);
}

TEST_P(AutogradBackwardTest, ReusingReleasedViewFailsBeforeUpdatingLeaves) {
  test::StrideFeedbackGuard feedback;
  LayoutConfig::SetLegacyViews(false);
  const auto dims = std::vector<int64_t>{2, 3};
  auto x =
      std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice(), true);
  x->Fill(1.0f);
  auto transpose = x->Transpose(0, 1);
  auto loss = transpose->Sum(1)->Sum(0);
  loss->Backward();
  test::ExpectTensorFloatEqual(x->grad(), {1, 1, 1, 1, 1, 1});

  auto bias = std::make_shared<Tensor>(transpose->Dims(), x->Dtype(),
                                       GetDevice(), true);
  bias->Fill(0.0f);
  auto second = transpose->Add(bias)->Sum(1)->Sum(0);
  EXPECT_THROW(second->Backward(), std::runtime_error);
  EXPECT_EQ(bias->grad(), nullptr);
  EXPECT_THROW(loss->Backward(), std::runtime_error);
  test::ExpectTensorFloatEqual(x->grad(), {1, 1, 1, 1, 1, 1});

  // Fresh views still accumulate into the original leaf normally.
  x->Transpose(0, 1)->Sum(1)->Sum(0)->Backward();
  test::ExpectTensorFloatEqual(x->grad(), {2, 2, 2, 2, 2, 2});
}

TEST_P(AutogradBackwardTest, ChecksSavedBindingBeforeAndAfterUnpack) {
  for (bool mutate_in_hook : {false, true}) {
    SCOPED_TRACE(mutate_in_hook);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                      DataType::kFLOAT32, GetDevice(), true);
    x->Fill(2.0f);
    int calls = 0;
    std::shared_ptr<Tensor> loss;
    {
      autograd::FunctionCtx::SavedTensorHooksGuard guard(
          {[](const auto &t) { return t; },
           [&](const std::shared_ptr<void> &state) {
             ++calls;
             if (mutate_in_hook) x->Fill(4.0f);
             return std::static_pointer_cast<Tensor>(state);
           }});
      loss = x->Pow(2)->Sum(0);
    }
    if (!mutate_in_hook) x->Fill(3.0f);
    EXPECT_THROW(loss->Backward(), std::runtime_error);
    EXPECT_EQ(calls, mutate_in_hook ? 1 : 0);
    EXPECT_EQ(x->grad(), nullptr);
  }
}

TEST_P(AutogradBackwardTest, LaterUnpackCannotChangeEarlierSavedTensor) {
  for (bool offload : {false, true}) {
    SCOPED_TRACE(offload);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{},
                                      DataType::kFLOAT32, GetDevice(), true);
    auto y = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice(), true);
    x->Fill(2.0f);
    y->Fill(3.0f);
    std::shared_ptr<Tensor> first, loss;
    int calls = 0;
    {
      autograd::FunctionCtx::SavedTensorHooksGuard guard(
          {[](const auto &t) { return t; },
           [&](const std::shared_ptr<void> &state) {
             auto saved = std::static_pointer_cast<Tensor>(state);
             if (++calls == 1) {
               first = saved;
               if (offload) {
                 first = std::make_shared<Tensor>(x->Dims(), x->Dtype(),
                                                  GetDevice());
                 first->CopyFrom(*saved);
               }
               return first;
             }
             if (offload)
               first->SetData(*saved, 0, false);
             else
               first->Fill(4.0f);
             return saved;
           }});
      loss = x->Mul(y);
    }
    EXPECT_THROW(loss->Backward(), std::runtime_error);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(x->grad(), nullptr);
    EXPECT_EQ(y->grad(), nullptr);
  }
}

TEST_P(AutogradBackwardTest, SavedOutputDetectsStorageRebind) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(0.0f);
  auto output = input->Exp();
  auto loss = output->Sum(0);
  output->SetData(*input, 0, false);
  EXPECT_THROW(loss->Backward(), std::runtime_error);
}

TEST_P(AutogradBackwardTest, SavedTensorHooksDetectInPlaceMutationOnBackward) {
  test::StrideFeedbackGuard feedback;
  LayoutConfig::SetLegacyViews(false);
  const auto device = GetDevice();
  auto make_tensor = [device](float value, bool requires_grad = true) {
    auto t = std::make_shared<Tensor>(
        std::vector<int64_t>{2}, DataType::kFLOAT32, device, requires_grad);
    t->Fill(value);
    return t;
  };
  auto backward = [](const std::shared_ptr<Tensor> &loss) {
    try {
      loss->Backward();
    } catch (const std::runtime_error &error) {
      EXPECT_NE(std::string_view(error.what()).find("modified in-place"),
                std::string_view::npos)
          << error.what();
      throw;
    }
  };

  const autograd::FunctionCtx::SavedTensorHooks identity{
      [](const std::shared_ptr<Tensor> &t) { return t; },
      [](const std::shared_ptr<void> &state) {
        return std::static_pointer_cast<Tensor>(state);
      }};
  const autograd::FunctionCtx::SavedTensorHooks offload{
      [device](const std::shared_ptr<Tensor> &t) {
        auto copy = std::make_shared<Tensor>(t->Dims(), t->Dtype(), Device());
        copy->CopyFrom(*t);
        auto *impl = core::GetDeviceGuardImpl(device.type());
        impl->SynchronizeStream(impl->GetStream(device));
        return copy;
      },
      [device](const std::shared_ptr<void> &state) {
        auto cpu_copy = std::static_pointer_cast<Tensor>(state);
        return std::make_shared<Tensor>(cpu_copy->To(device));
      }};

  for (bool use_offload : {false, true}) {
    SCOPED_TRACE(use_offload ? "CPU copy" : "identity");
    const auto &hooks = use_offload ? offload : identity;
    auto pow_loss = [&](const std::shared_ptr<Tensor> &x) {
      autograd::FunctionCtx::SavedTensorHooksGuard guard(hooks);
      return x->Pow(2)->Sum(0);
    };
    auto exp_loss = [&](const std::shared_ptr<Tensor> &x) {
      autograd::FunctionCtx::SavedTensorHooksGuard guard(hooks);
      auto out = x->Exp();
      return std::make_pair(out, out->Sum(0));
    };

    {
      auto x = make_tensor(3.0f);
      auto loss = pow_loss(x);
      loss->Backward();
      test::ExpectTensorFloatEqual(x->grad(), {6.0f, 6.0f});
    }
    {
      auto x = make_tensor(0.0f);
      auto loss = exp_loss(x).second;
      loss->Backward();
      test::ExpectTensorFloatEqual(x->grad(), {1.0f, 1.0f});
    }

    {
      SCOPED_TRACE("Fill on a Pow input alias");
      auto x = make_tensor(3.0f);
      auto loss = pow_loss(x);
      {
        autograd::NoGradGuard no_grad;
        auto alias = x->Narrow(0, 0, 1);
        alias->Fill(use_offload ? 9.0f : 0.0f);
      }
      EXPECT_THROW(backward(loss), std::runtime_error);
    }
    {
      SCOPED_TRACE("CopyFrom on a Pow input alias");
      auto x = make_tensor(3.0f);
      auto loss = pow_loss(x);
      {
        autograd::NoGradGuard no_grad;
        auto src = make_tensor(0.0f, false)->Narrow(0, 0, 1);
        x->Narrow(0, 0, 1)->CopyFrom(*src);
      }
      EXPECT_THROW(backward(loss), std::runtime_error);
    }
    {
      SCOPED_TRACE("Fill on an Exp output alias");
      auto x = make_tensor(0.0f);
      auto [out, loss] = exp_loss(x);
      {
        autograd::NoGradGuard no_grad;
        out->Narrow(0, 0, 1)->Fill(0.0f);
      }
      EXPECT_THROW(backward(loss), std::runtime_error);
    }

    // Keep versions equal so a version-only check cannot detect rebinding.
    {
      SCOPED_TRACE("SetData on a Pow input");
      auto x = make_tensor(3.0f);
      auto other = make_tensor(4.0f, false);
      auto loss = pow_loss(x);
      ASSERT_EQ(x->Version(), other->Version());
      x->SetData(*other, 0, false);
      EXPECT_THROW(loss->Backward(), std::runtime_error);
    }
    {
      SCOPED_TRACE("SetData changing only the offset of a Pow input");
      auto base = make_tensor(3.0f, false);
      auto view = base->Narrow(0, 0, 1)->RequiresGrad();
      auto loss = pow_loss(view);
      ASSERT_EQ(view->Storage(), base->Storage());
      ASSERT_EQ(view->StorageOffset(), 0u);
      view->SetData(*base, sizeof(float), false);
      ASSERT_EQ(view->StorageOffset(), 1u);
      EXPECT_THROW(loss->Backward(), std::runtime_error);
    }
    {
      SCOPED_TRACE("SetData on an Exp output");
      auto x = make_tensor(0.0f);
      auto [out, loss] = exp_loss(x);
      const float data[] = {4.0f, 4.0f};
      auto other =
          std::make_shared<Tensor>(data, out->Dims(), out->Dtype(), device);
      ASSERT_EQ(out->Version(), other->Version());
      out->SetData(*other, 0, false);
      EXPECT_THROW(loss->Backward(), std::runtime_error);
    }
  }
}

TEST_P(AutogradForwardTest, FunctionCtxNeedsInputGradAndSaveForBackward) {
  auto requires_grad_input = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 2}, DataType::kFLOAT32, GetDevice(), true);
  auto no_grad_input = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 2}, DataType::kFLOAT32, GetDevice(), false);
  requires_grad_input->Fill(1.0f);
  no_grad_input->Fill(2.0f);

  auto fn = std::make_shared<NeedsInputGradFunction>();
  auto outputs = fn->Apply({requires_grad_input, no_grad_input});

  ASSERT_EQ(outputs.size(), 1);
  ASSERT_EQ(fn->observed_needs_input_grad().size(), 2);
  EXPECT_TRUE(fn->observed_needs_input_grad()[0]);
  EXPECT_FALSE(fn->observed_needs_input_grad()[1]);
  EXPECT_EQ(fn->GetSavedTensor().get(), requires_grad_input.get());
}

TEST_P(AutogradForwardTest, MarkNonDifferentiableOutput) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);

  auto outputs =
      std::make_shared<MarkNonDifferentiableFunction>()->Apply({input});

  ASSERT_EQ(outputs.size(), 2);
  EXPECT_TRUE(outputs[0]->requires_grad());
  EXPECT_NE(outputs[0]->grad_fn(), nullptr);
  EXPECT_FALSE(outputs[1]->requires_grad());
  EXPECT_EQ(outputs[1]->grad_fn(), nullptr);
  EXPECT_TRUE(outputs[1]->is_leaf());
}

TEST_P(AutogradForwardTest, FunctionCtxSavedTensorHooksPackAndUnpack) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);

  int pack_calls = 0;
  int unpack_calls = 0;
  std::shared_ptr<Tensor> packed_tensor;

  autograd::FunctionCtx::SavedTensorHooks hooks;
  hooks.pack =
      [&](const std::shared_ptr<Tensor> &tensor) -> std::shared_ptr<void> {
    ++pack_calls;
    packed_tensor = tensor;
    EXPECT_NE(tensor, nullptr);
    EXPECT_FALSE(tensor->requires_grad());
    EXPECT_EQ(tensor->grad_fn(), nullptr);
    return std::static_pointer_cast<void>(tensor);
  };
  hooks.unpack =
      [&](const std::shared_ptr<void> &state) -> std::shared_ptr<Tensor> {
    ++unpack_calls;
    return std::static_pointer_cast<Tensor>(state);
  };

  auto fn = std::make_shared<SaveOutputForBackwardFunction>();
  std::vector<std::shared_ptr<Tensor>> outputs;
  {
    autograd::FunctionCtx::SavedTensorHooksGuard guard(std::move(hooks));
    outputs = fn->Apply({input});
  }

  ASSERT_EQ(outputs.size(), 1);
  EXPECT_EQ(pack_calls, 1);
  EXPECT_EQ(unpack_calls, 0);
  ASSERT_NE(packed_tensor, nullptr);
  EXPECT_NE(packed_tensor.get(), outputs[0].get());
  EXPECT_EQ(packed_tensor->DataPtr(), outputs[0]->DataPtr());

  auto saved = fn->GetSavedTensor();
  EXPECT_EQ(unpack_calls, 1);
  EXPECT_EQ(saved.get(), packed_tensor.get());
}

TEST_P(AutogradForwardTest, FunctionCtxRecordsForwardAutocastContext) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);

  auto fn = std::make_shared<ObserveAutocastContextFunction>();
  const auto forward_dtype = GetDefaultAutocastDtype(GetDevice().type());
  {
    AutocastGuard autocast_guard(GetDevice().type(), forward_dtype);
    auto outputs = fn->Apply({input});
    ASSERT_EQ(outputs.size(), 1);
  }

  const auto &state = fn->ObservedForwardContext();
  EXPECT_TRUE(state.enabled);
  EXPECT_EQ(state.device_type, GetDevice().type());
  EXPECT_EQ(state.autocast_dtype, forward_dtype);
}

TEST_P(AutogradForwardTest,
       FunctionCtxRestoresForwardAutocastContextForRecompute) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);

  auto fn = std::make_shared<ObserveAutocastContextFunction>();
  const auto forward_dtype = GetDefaultAutocastDtype(GetDevice().type());
  {
    AutocastGuard autocast_guard(GetDevice().type(), forward_dtype);
    auto outputs = fn->Apply({input});
    ASSERT_EQ(outputs.size(), 1);
  }

  EXPECT_FALSE(GetCurrentAutocastContext().enabled);
  const auto restored = fn->SnapshotWithForwardAutocastContextRestored();
  EXPECT_TRUE(restored.enabled);
  EXPECT_EQ(restored.device_type, GetDevice().type());
  EXPECT_EQ(restored.autocast_dtype, forward_dtype);
  EXPECT_FALSE(GetCurrentAutocastContext().enabled);
}

TEST_P(AutogradForwardTest,
       AutocastGuardRestoresCallerContextAfterForwardAutocastContext) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);

  auto fn = std::make_shared<ObserveAutocastContextFunction>();
  const auto forward_dtype = GetDefaultAutocastDtype(GetDevice().type());
  {
    AutocastGuard autocast_guard(GetDevice().type(), forward_dtype);
    auto outputs = fn->Apply({input});
    ASSERT_EQ(outputs.size(), 1);
  }

  const auto backward_dtype = DataType::kFLOAT32;
  AutocastGuard backward_autocast_guard(GetDevice().type(), backward_dtype);
  {
    AutocastGuard restore_guard(fn->ForwardAutocastContext());
    const auto restored = GetCurrentAutocastContext();
    EXPECT_TRUE(restored.enabled);
    EXPECT_EQ(restored.device_type, GetDevice().type());
    EXPECT_EQ(restored.autocast_dtype, forward_dtype);
  }

  const auto current = GetCurrentAutocastContext();
  EXPECT_TRUE(current.enabled);
  EXPECT_EQ(current.device_type, GetDevice().type());
  EXPECT_EQ(current.autocast_dtype, backward_dtype);
}

TEST_P(AutogradForwardTest, AddForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto result = std::make_shared<autograd::Add>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 3}));
}

TEST_P(AutogradForwardTest, SubForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto result = std::make_shared<autograd::Sub>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, MulForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto result = std::make_shared<autograd::Mul>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, DivForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(6.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto result = std::make_shared<autograd::Div>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, NegForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto result = std::make_shared<autograd::Neg>()->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, SinForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto result = std::make_shared<autograd::Sin>()->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, CosForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto result = std::make_shared<autograd::Cos>()->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, TanhForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto result = std::make_shared<autograd::Tanh>()->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, ExpForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Exp>()->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, LogForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto result = std::make_shared<autograd::Log>()->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, ReciprocalForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto result = std::make_shared<autograd::Reciprocal>()->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, PowForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto result = std::make_shared<autograd::Pow>(2.0f)->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, RsqrtForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(4.0f);
  auto result = std::make_shared<autograd::Rsqrt>()->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, SigmoidForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto result = std::make_shared<autograd::Sigmoid>()->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, MatmulForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto result = std::make_shared<autograd::Matmul>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 4}));
}

TEST_P(AutogradForwardTest, SumForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Sum>(1, false)->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, MeanForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Mean>(1, false)->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, MaxForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Max>(1, false)->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, MinForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Min>(1, false)->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, SoftmaxForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Softmax>(1)->Apply({a});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 3}));
}

TEST_P(AutogradForwardTest, LayerNormForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto result =
      std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({a, weight, bias});
  EXPECT_EQ(result.size(), 3);
  EXPECT_FALSE(result[1]->requires_grad());
  EXPECT_EQ(result[1]->grad_fn(), nullptr);
  EXPECT_FALSE(result[2]->requires_grad());
  EXPECT_EQ(result[2]->grad_fn(), nullptr);
}

TEST_P(AutogradForwardTest, LinearForward) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto result =
      std::make_shared<autograd::Linear>()->Apply({input, weight, bias});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 4}));
}

TEST_P(AutogradForwardTest, TransposeForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Transpose>(0, 1)->Apply({a});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{3, 2}));
}

TEST_P(AutogradForwardTest, SliceForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Slice>(std::vector<int64_t>{1, 1},
                                                  std::vector<int64_t>{3, 3},
                                                  std::vector<int64_t>{1, 1})
                    ->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, SplitForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Split>(2, 0)->Apply({a});
  EXPECT_EQ(result.size(), 2);
}

TEST_P(AutogradForwardTest, ConcatForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto result = std::make_shared<autograd::Concat>(0)->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{4, 2}));
}

TEST_P(AutogradForwardTest, StackForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto result = std::make_shared<autograd::Stack>(0)->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 2, 3}));
}

TEST_P(AutogradForwardTest, TrilForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Tril>(0)->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, TriuForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::Triu>(0)->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, OuterForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3}, DataType::kFLOAT32,
                                    GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{4}, DataType::kFLOAT32,
                                    GetDevice(), true);
  b->Fill(1.0f);
  auto result = std::make_shared<autograd::Outer>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{3, 4}));
}

TEST_P(AutogradForwardTest, AddScalarForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result = std::make_shared<autograd::AddScalar>(2.0f)->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, MulScalarForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto result = std::make_shared<autograd::MulScalar>(3.0f)->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, LtForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto result = std::make_shared<autograd::Lt>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, LeForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(3.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto result = std::make_shared<autograd::Le>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, GtForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(5.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto result = std::make_shared<autograd::Gt>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, GeForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(3.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto result = std::make_shared<autograd::Ge>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, EqualsForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(3.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto result = std::make_shared<autograd::Equals>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, AndForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto result = std::make_shared<autograd::And>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, OrForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(0.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(1.0f);
  auto result = std::make_shared<autograd::Or>()->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradForwardTest, NoOpForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto result =
      std::make_shared<autograd::NoOp>(std::vector<int64_t>{2, 3})->Apply({a});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 3}));
}

TEST_P(AutogradBackwardTest, AddBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto add_fn = std::make_shared<autograd::Add>();
  auto result = add_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = add_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradBackwardTest, MulBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(2.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(3.0f);
  auto mul_fn = std::make_shared<autograd::Mul>();
  auto result = mul_fn->Apply({a, b});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = mul_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

INFINI_TRAIN_REGISTER_TEST(AutogradForwardTest);

INFINI_TRAIN_REGISTER_TEST(AutogradBackwardTest);
