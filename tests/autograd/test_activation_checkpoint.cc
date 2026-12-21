#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"

#include "infini_train/src/tensor_access.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

namespace {
// A custom Function may implement its forward using other autograd Functions.
// Both saved tensors are needed to detect a shifted pack/unpack sequence.
class NestedSquare : public autograd::Function {
 public:
  explicit NestedSquare(bool nested_setup = false)
      : Function("NestedSquare"), nested_setup_(nested_setup) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {inputs[0] * inputs[0]};
  }

  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override {
    auto square = nested_setup_ ? inputs[0] * inputs[0] : outputs[0];
    ctx_.SaveForBackward({inputs[0], square});
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override {
    auto saved = ctx_.GetSavedTensors();
    // Test inputs are nonzero. This equals 2*x and uses both saved tensors.
    return {grads[0] * (saved[1] / saved[0]) * 2.0f};
  }

 private:
  bool nested_setup_;
};

class SaveScalarAndNull : public autograd::Function {
 public:
  SaveScalarAndNull() : Function("SaveScalarAndNull") {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    auto out = std::make_shared<Tensor>(inputs[0]->Dims(), inputs[0]->Dtype(),
                                        inputs[0]->GetDevice());
    out->CopyFrom(inputs[0]);
    return {out};
  }

  void SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                    const std::vector<std::shared_ptr<Tensor>> &) override {
    ctx_.SaveForBackward({nullptr, inputs[0], nullptr});
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override {
    auto saved = ctx_.GetSavedTensors();
    EXPECT_EQ(saved.size(), 3);
    EXPECT_EQ(saved.at(0), nullptr);
    EXPECT_EQ(saved.at(2), nullptr);
    EXPECT_TRUE(saved.at(1)->Dims().empty());
    test::ExpectTensorFloatEqual(saved.at(1), 3.0f);
    return {grads[0]};
  }
};
}  // namespace

class ActivationCheckpointTest : public test::InfiniTrainTest {};

TEST_P(ActivationCheckpointTest,
       ActivationCheckpointWorksAndDetectsInputMutationWithoutPinningBuffers) {
  test::StrideFeedbackGuard guard;
  LayoutConfig::SetLegacyViews(false);
  auto make_input = [this] {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                      DataType::kFLOAT32, GetDevice());
    x->Fill(2.0f);
    return x->RequiresGrad();
  };
  {
    auto x = make_input();
    ASSERT_GT(x->Version(), 0u);
    std::weak_ptr<const TensorBuffer> weak_h;
    auto forward_fn = [&weak_h](const auto &inputs) {
      auto h = inputs[0] + 1.0f;
      weak_h = TensorAccess::WeakStorage(*h);
      EXPECT_FALSE(weak_h.expired());
      return std::vector<std::shared_ptr<Tensor>>{h->Pow(2)->Sum(0)};
    };
    auto outputs = utils::checkpoint::Checkpoint(
        forward_fn, {x}, /*use_reentrant=*/false, /*preserve_rng_state=*/false);
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_TRUE(weak_h.expired());
    outputs[0]->Backward();
    test::ExpectTensorFloatEqual(x->grad(), {6.0f, 6.0f});
  }

  for (bool rebind : {false, true}) {
    SCOPED_TRACE(rebind ? "SetData" : "Narrow + Fill");
    auto x = make_input();
    auto square = [](const auto &inputs) {
      return std::vector<std::shared_ptr<Tensor>>{inputs[0]->Pow(2)->Sum(0)};
    };
    auto outputs = utils::checkpoint::Checkpoint(
        square, {x}, /*use_reentrant=*/false, /*preserve_rng_state=*/false);
    ASSERT_EQ(outputs.size(), 1u);
    {
      autograd::NoGradGuard no_grad;
      if (rebind) {
        auto other =
            std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
        other->Fill(0.0f);
        ASSERT_EQ(other->Version(), x->Version());
        x->SetData(*other, 0, false);
      } else {
        x->Narrow(0, 0, 1)->Fill(0.0f);
      }
    }
    auto backward = [&] {
      try {
        outputs[0]->Backward();
      } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string_view(error.what()).find("modified in-place"),
                  std::string_view::npos)
            << error.what();
        throw;
      }
    };
    EXPECT_THROW(backward(), std::runtime_error);
  }
}

TEST_P(ActivationCheckpointTest, ReentrantCheckpointPreservesOuterLeafGrads) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32,
                                    GetDevice(), true);
  auto w = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice(), true);
  x->Fill(3.0f);
  w->Fill(4.0f);
  auto forward = [w](const auto &inputs) {
    return std::vector<std::shared_ptr<Tensor>>{inputs[0]->Mul(w)};
  };
  auto c = utils::checkpoint::Checkpoint(forward, {x}, /*use_reentrant=*/true,
                                         /*preserve_rng_state=*/false)[0];
  // The outer accumulator receives one edge before recomputation and one
  // after it. The checkpoint contributes x in its own backward pass.
  w->Add(c->Add(w->Mul(2.0f)))->Backward();
  test::ExpectTensorFloatEqual(w->grad(), 6.0f);
  test::ExpectTensorFloatEqual(x->grad(), 4.0f);
}

TEST_P(ActivationCheckpointTest, ReentrantCheckpointUsesOnlyMiddleShard) {
  if (!Dispatcher::Instance().SupportsLayoutViews(GetDevice().type()))
    GTEST_SKIP() << "Backend has no layout views";
  LayoutConfigGuard guard(false, false);
  const float values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto forward = [](const auto &inputs) {
    auto square = inputs[1]->Mul(inputs[1]);
    return std::vector<std::shared_ptr<Tensor>>{square->Sum(0)->Sum(0)};
  };
  for (bool chunk : {false, true}) {
    for (int dim : {0, 1}) {
      SCOPED_TRACE(::testing::Message() << "chunk=" << chunk << " dim=" << dim);
      auto x = std::make_shared<Tensor>(values, std::vector<int64_t>{3, 3},
                                        DataType::kFLOAT32, GetDevice());
      x->RequiresGrad();
      auto parts = chunk ? x->Chunk(3, dim) : x->Split(1, dim);
      ASSERT_EQ(parts.size(), 3u);
      ASSERT_EQ(parts[0]->Storage(), x->Storage());
      ASSERT_NE(parts[0]->grad_fn(), nullptr);
      ASSERT_EQ(parts[0]->grad_fn(), parts[1]->grad_fn());
      // The first edge returns null. The third shard has no edge at all.
      auto outputs = utils::checkpoint::Checkpoint(
          forward, {parts[0], parts[1]}, /*use_reentrant=*/true,
          /*preserve_rng_state=*/false);
      ASSERT_EQ(outputs.size(), 1u);
      ASSERT_NO_THROW(outputs[0]->Backward());
      ASSERT_NE(x->grad(), nullptr);
      EXPECT_EQ(x->grad()->Dims(), x->Dims());
      const auto expected =
          dim == 0 ? std::vector<float>{0, 0, 0, 8, 10, 12, 0, 0, 0}
                   : std::vector<float>{0, 4, 0, 0, 10, 0, 0, 16, 0};
      test::ExpectTensorNear(x->grad(), expected, 0.0f);
    }
  }
}

TEST_P(ActivationCheckpointTest, ReentrantCheckpointSkipsAllNullSplitGrads) {
  if (!Dispatcher::Instance().SupportsLayoutViews(GetDevice().type()))
    GTEST_SKIP() << "Backend has no layout views";
  LayoutConfigGuard guard(false, false);
  auto forward = [](const auto &inputs) {
    return std::vector<std::shared_ptr<Tensor>>{inputs[2]->Mul(3.0f)->Sum(0)};
  };
  for (bool chunk : {false, true}) {
    SCOPED_TRACE(chunk);
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                      DataType::kFLOAT32, GetDevice(), true);
    x->Fill(1.0f);
    auto parts = chunk ? x->Chunk(3, 1) : x->Split(1, 1);
    ASSERT_EQ(parts.size(), 3u);
    ASSERT_EQ(parts[0]->Storage(), x->Storage());
    ASSERT_NE(parts[0]->grad_fn(), nullptr);
    ASSERT_EQ(parts[0]->grad_fn(), parts[1]->grad_fn());
    auto other_leaf = std::make_shared<Tensor>(
        std::vector<int64_t>{2}, DataType::kFLOAT32, GetDevice(), true);
    other_leaf->Fill(2.0f);
    auto outputs = utils::checkpoint::Checkpoint(
        forward, {parts[0], parts[1], other_leaf}, /*use_reentrant=*/true,
        /*preserve_rng_state=*/false);
    ASSERT_EQ(outputs.size(), 1u);
    ASSERT_NO_THROW(outputs[0]->Backward());
    EXPECT_EQ(x->grad(), nullptr);
    test::ExpectTensorNear(other_leaf->grad(), {3.0f, 3.0f}, 0.0f);
  }
}

TEST_P(ActivationCheckpointTest, ChecksOriginalInputsBeforeRecomputing) {
  // Only the intermediate is saved for backward. Its version cannot reveal a
  // change to the input that would be used to recreate it.
  for (bool reentrant : {false, true}) {
    for (bool rebind : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "reentrant=" << reentrant << " rebind=" << rebind);
      auto x = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice());
      x->Fill(2.0f);
      x->RequiresGrad();
      int calls = 0;
      auto forward = [&calls](const auto &inputs) {
        ++calls;
        auto h = inputs[0] + 1.0f;
        return std::vector<std::shared_ptr<Tensor>>{h->Pow(2)->Sum(0)};
      };
      auto outputs = utils::checkpoint::Checkpoint(forward, {x}, reentrant);
      ASSERT_EQ(calls, 1);
      {
        autograd::NoGradGuard no_grad;
        if (rebind) {
          auto other =
              std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
          other->Fill(0.0f);
          ASSERT_EQ(x->Version(), other->Version());
          x->SetData(*other, 0, false);
        } else {
          x->Narrow(0, 0, 1)->Fill(0.0f);
        }
      }
      EXPECT_THROW(outputs[0]->Backward(), std::runtime_error);
      EXPECT_EQ(calls, 1);
      EXPECT_EQ(x->grad(), nullptr);
    }
  }
}

TEST_P(ActivationCheckpointTest,
       NestedFunctionsPreserveSavedTensorsAndGradients) {
  for (bool nested_setup : {false, true}) {
    for (bool early_stop : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "nested_setup=" << nested_setup
                                        << " early_stop=" << early_stop);
      const float data[] = {2.0f, 3.0f};
      auto input = std::make_shared<Tensor>(data, std::vector<int64_t>{2},
                                            DataType::kFLOAT32, GetDevice());
      input->RequiresGrad();
      auto forward = [nested_setup](const auto &inputs) {
        return std::make_shared<NestedSquare>(nested_setup)->Apply(inputs);
      };
      auto outputs = utils::checkpoint::Checkpoint(forward, {input}, false,
                                                   false, true, early_stop);
      test::ExpectTensorFloatEqual(outputs[0], {4.0f, 9.0f});
      auto gradient = std::make_shared<Tensor>(input->Dims(),
                                               DataType::kFLOAT32, GetDevice());
      gradient->Fill(1.0f);
      outputs[0]->Backward(gradient);
      test::ExpectTensorNear(input->grad(), {4.0f, 6.0f}, 1e-6f);
      EXPECT_TRUE(autograd::GradMode::IsEnabled());
      EXPECT_FALSE(autograd::GradMode::PropagateRequiresGrad());
    }
  }
}

TEST_P(ActivationCheckpointTest, ScalarAndNullSavedEntriesRemainDistinct) {
  for (bool determinism_check : {false, true}) {
    auto input = std::make_shared<Tensor>(
        std::vector<int64_t>{}, DataType::kFLOAT32, GetDevice(), true);
    input->Fill(3.0f);
    auto forward = [](const auto &inputs) {
      return std::make_shared<SaveScalarAndNull>()->Apply(inputs);
    };
    auto outputs = utils::checkpoint::Checkpoint(forward, {input}, false, false,
                                                 determinism_check);
    outputs[0]->Backward();
    test::ExpectTensorFloatEqual(input->grad(), 1.0f);
  }
}

TEST_P(ActivationCheckpointTest, PropagationDoesNotLeakIntoNestedFunctions) {
  for (bool grad_enabled : {false, true}) {
    for (bool propagate : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "grad_enabled=" << grad_enabled
                                        << " propagate=" << propagate);
      auto input = std::make_shared<Tensor>(
          std::vector<int64_t>{2}, DataType::kFLOAT32, GetDevice(), true);
      input->Fill(2.0f);
      size_t packed = 0;
      autograd::FunctionCtx::SavedTensorHooks hooks;
      hooks.pack = [&packed](const auto &tensor) -> std::shared_ptr<void> {
        ++packed;
        return tensor;
      };
      hooks.unpack = [](const auto &state) {
        return std::static_pointer_cast<Tensor>(state);
      };
      autograd::FunctionCtx::SavedTensorHooksGuard hooks_guard(
          std::move(hooks));
      autograd::NoGradGuard no_grad;
      autograd::GradMode::SetEnabled(grad_enabled);
      autograd::PropagateRequiresGradGuard propagation(propagate);
      auto outputs = std::make_shared<NestedSquare>(true)->Apply({input});
      EXPECT_EQ(packed, grad_enabled || propagate ? 2 : 0);
      EXPECT_EQ(outputs[0]->requires_grad(), grad_enabled || propagate);
      EXPECT_EQ(outputs[0]->grad_fn() != nullptr, grad_enabled);
    }
  }
}

TEST(ActivationCheckpointGuardTest, RestoresPropagationAfterException) {
  EXPECT_FALSE(autograd::GradMode::PropagateRequiresGrad());
  {
    autograd::PropagateRequiresGradGuard enabled;
    try {
      autograd::PropagateRequiresGradGuard disabled(false);
      EXPECT_FALSE(autograd::GradMode::PropagateRequiresGrad());
      throw std::runtime_error("test");
    } catch (const std::runtime_error &) {
    }
    EXPECT_TRUE(autograd::GradMode::PropagateRequiresGrad());
  }
  EXPECT_FALSE(autograd::GradMode::PropagateRequiresGrad());
}

INFINI_TRAIN_REGISTER_TEST(ActivationCheckpointTest);
