#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/scatter.h"
#include "infini_train/include/autograd/scatter_add.h"
#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/autograd/topk.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/dataset.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/transformer/moe/moe_utils.h"
#include "infini_train/include/nn/modules/transformer/moe/token_dispatcher.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/ddp/param_and_grad_buffer.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"
#include "infini_train/include/utils/precision_checker.h"

#if defined(USE_CUDA) && defined(USE_NCCL)
#include <string>

#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#endif

#include "tests/common/test_utils.h"

using namespace infini_train;

// ============================================================================
// Forward / Backward — CPU + CUDA
// ============================================================================

class AutogradForwardTest : public infini_train::test::InfiniTrainTest {};
class AutogradBackwardTest : public infini_train::test::InfiniTrainTest {};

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

TEST_P(AutogradForwardTest, SavedOutputIsPackedWithoutAutogradMeta) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);

  auto fn = std::make_shared<SaveOutputForBackwardFunction>();
  auto outputs = fn->Apply({input});

  ASSERT_EQ(outputs.size(), 1);
  ASSERT_NE(fn->GetSavedTensor(), nullptr);
  EXPECT_NE(fn->GetSavedTensor().get(), outputs[0].get());
  EXPECT_EQ(std::as_const(*fn->GetSavedTensor()).DataPtr(),
            std::as_const(*outputs[0]).DataPtr());
  EXPECT_FALSE(fn->GetSavedTensor()->requires_grad());
  EXPECT_EQ(fn->GetSavedTensor()->grad_fn(), nullptr);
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
  LayoutGuard legacy({.shared_views = false});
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

namespace {
using TensorPtr = std::shared_ptr<Tensor>;

class SharedKernelTest : public test::InfiniTrainTest {
 protected:
  TensorPtr Matrix(const std::vector<float> &values) {
    return std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice());
  }

  TensorPtr TensorFrom(const std::vector<float> &values,
                       const std::vector<int64_t> &dims) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }

  TensorPtr Int64Tensor(const std::vector<int64_t> &values,
                        const std::vector<int64_t> &dims) {
    auto result = std::make_shared<Tensor>(dims, DataType::kINT64, GetDevice());
    if (!values.empty()) {
      result->CopyFromHost(values.data(), values.size() * sizeof(int64_t));
    }
    return result;
  }

  TensorPtr Indices() { return Int64Tensor({1, 0}, {2}); }

  static void CheckInt64(const TensorPtr &t,
                         const std::vector<int64_t> &expected) {
    ASSERT_NE(t, nullptr);
    ASSERT_EQ(t->Dtype(), DataType::kINT64);
    const auto host = t->Detach()->Contiguous()->To(Device());
    ASSERT_EQ(host.NumElements(), expected.size());
    const auto *data = static_cast<const int64_t *>(host.DataPtr());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(data[i], expected[i]) << "Mismatch at flat index " << i;
    }
  }

  static void Check(const TensorPtr &x, const TensorPtr &y,
                    const TensorPtr &seed, const std::vector<float> &expected) {
    EXPECT_FALSE(x->HasExternalWriter());
    EXPECT_FALSE(y->HasExternalWriter());
    y->Backward(seed);
    ASSERT_TRUE(x->grad());
    EXPECT_EQ(x->grad()->Dims(), x->Dims());
    test::ExpectTensorFloatEqual(x->grad(), expected);
    EXPECT_FALSE(x->HasExternalWriter());
    EXPECT_FALSE(y->HasExternalWriter());
    EXPECT_FALSE(x->grad()->HasExternalWriter());
    if (seed) EXPECT_FALSE(seed->HasExternalWriter());
  }

  static void CheckCasted(const TensorPtr &x, const TensorPtr &y,
                          const TensorPtr &seed,
                          const std::vector<float> &expected) {
    EXPECT_FALSE(x->HasExternalWriter());
    EXPECT_FALSE(y->HasExternalWriter());
    y->Backward(seed);
    ASSERT_TRUE(x->grad());
    EXPECT_EQ(x->grad()->Dims(), x->Dims());
    EXPECT_EQ(x->grad()->Dtype(), x->Dtype());
    test::ExpectTensorFloatEqual(x->grad()->Cast(DataType::kFLOAT32), expected);
    EXPECT_FALSE(x->HasExternalWriter());
    EXPECT_FALSE(y->HasExternalWriter());
    EXPECT_FALSE(x->grad()->HasExternalWriter());
    if (seed) EXPECT_FALSE(seed->HasExternalWriter());
  }

  LayoutGuard guard_{{true, false, nullptr, true}};
};

TEST_P(SharedKernelTest, ReviewSoftmax) {
  auto x = Matrix({1, 1, 2, 2})->RequiresGrad();
  auto y = std::make_shared<autograd::Softmax>(-1)->Apply({x})[0];
  Check(x, y, Matrix({1, 3, 6, 2}), {-.5f, .5f, 1, -1});
}

TEST_P(SharedKernelTest, ReviewCrossEntropy) {
  auto x = Matrix({0, 0, 1, 1})->RequiresGrad();
  auto labels = Indices();
  auto y = std::make_shared<autograd::CrossEntropy>()->Apply({x, labels})[0];
  Check(x, y, nullptr, {.25f, -.25f, -.25f, .25f});
  EXPECT_FALSE(labels->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewEmbedding) {
  auto x = Matrix({2, 3, 5, 7})->RequiresGrad();
  auto indices = Indices();
  auto y = std::make_shared<autograd::Embedding>()->Apply({indices, x})[0];
  Check(x, y, Matrix({1, 3, 6, 2}), {6, 2, 1, 3});
  EXPECT_FALSE(indices->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewSwiGLU) {
  auto x = Matrix({0, 3, 0, 5})->RequiresGrad();
  auto y = std::make_shared<autograd::SwiGLU>()->Apply({x})[0];
  Check(x, y->Sum(-1)->Sum(-1), nullptr, {1.5f, 0, 2.5f, 0});
  EXPECT_FALSE(y->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewMaskProduct) {
  auto x = Matrix({2, 3, 5, 7})->RequiresGrad();
  auto mask = Matrix({1, 0, 0, 1});
  auto y = x->MaskedFill(mask, 0.f)->Mul(Matrix({1, 3, 6, 2}));
  Check(x, y, Matrix({1, 2, 3, 4}), {0, 6, 18, 0});
  EXPECT_FALSE(mask->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewExtrema) {
  for (bool maximum : {false, true}) {
    auto x = Matrix({1, 4, 3, 2})->RequiresGrad();
    auto y = maximum ? x->Max(-1) : x->Min(-1);
    Check(x, y->Sum(-1), nullptr,
          maximum ? std::vector<float>{0, 1, 1, 0}
                  : std::vector<float>{1, 0, 0, 1});
  }
}

TEST_P(SharedKernelTest, ReviewOuter) {
  auto x = Matrix({1, 2, 3, 4})->Sum(-1)->RequiresGrad();
  auto other = Matrix({1, 1, 2, 3})->Sum(-1)->RequiresGrad();
  auto y = x->Outer(other);
  Check(x, y, Matrix({1, 2, 3, 4}), {12, 26});
  test::ExpectTensorFloatEqual(other->grad(), {24, 34});
  EXPECT_FALSE(other->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewDenseKernelDtypes) {
  auto x = Matrix({1, 1, 2, 2})->Cast(DataType::kFLOAT64)->RequiresGrad();
  auto indices = Indices();
  if (IsAccelerator()) {
    // BF16-supported CUDA dense kernels: Softmax, SwiGLU, Outer.
    {
      auto s = Matrix({1, 1, 2, 2})->Cast(DataType::kBFLOAT16)->RequiresGrad();
      auto y = std::make_shared<autograd::Softmax>(-1)->Apply({s})[0];
      test::ExpectTensorFloatEqual(y->Cast(DataType::kFLOAT32), .5f);
      CheckCasted(s, y, Matrix({1, 3, 6, 2})->Cast(DataType::kBFLOAT16),
                  {-.5f, .5f, 1, -1});
    }
    {
      auto sg = Matrix({0, 3, 0, 5})->Cast(DataType::kBFLOAT16)->RequiresGrad();
      auto y = std::make_shared<autograd::SwiGLU>()->Apply({sg})[0];
      CheckCasted(sg, y->Sum(-1)->Sum(-1), nullptr, {1.5f, 0, 2.5f, 0});
      EXPECT_FALSE(y->HasExternalWriter());
    }
    {
      auto o1 =
          TensorFrom({3, 7}, {2})->Cast(DataType::kBFLOAT16)->RequiresGrad();
      auto o2 =
          TensorFrom({2, 5}, {2})->Cast(DataType::kBFLOAT16)->RequiresGrad();
      auto y = o1->Outer(o2);
      test::ExpectTensorFloatEqual(y->Cast(DataType::kFLOAT32),
                                   {6, 15, 14, 35});
      CheckCasted(o1, y, Matrix({1, 2, 3, 4})->Cast(DataType::kBFLOAT16),
                  {12, 26});
      ASSERT_TRUE(o2->grad());
      EXPECT_EQ(o2->grad()->Dtype(), DataType::kBFLOAT16);
      test::ExpectTensorFloatEqual(o2->grad()->Cast(DataType::kFLOAT32),
                                   {24, 34});
      EXPECT_FALSE(o2->HasExternalWriter());
      EXPECT_FALSE(o2->grad()->HasExternalWriter());
    }
    // BF16 + FP16-supported CUDA dense kernels.
    for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
      SCOPED_TRACE(static_cast<int>(dtype));
      {
        auto ce = Matrix({0, 0, 1, 1})->Cast(dtype)->RequiresGrad();
        auto y =
            std::make_shared<autograd::CrossEntropy>()->Apply({ce, indices})[0];
        CheckCasted(ce, y, nullptr, {.25f, -.25f, -.25f, .25f});
        EXPECT_FALSE(indices->HasExternalWriter());
      }
      {
        auto w = Matrix({2, 3, 5, 7})->Cast(dtype)->RequiresGrad();
        auto y =
            std::make_shared<autograd::Embedding>()->Apply({indices, w})[0];
        test::ExpectTensorFloatEqual(y->Cast(DataType::kFLOAT32), {5, 7, 2, 3});
        CheckCasted(w, y, Matrix({1, 3, 6, 2})->Cast(dtype), {6, 2, 1, 3});
        EXPECT_FALSE(indices->HasExternalWriter());
      }
      {
        auto mx = Matrix({2, 3, 5, 7})->Cast(dtype)->RequiresGrad();
        auto mask = Matrix({1, 0, 0, 1})->Cast(dtype);
        auto y = mx->MaskedFill(mask, 0.f);
        test::ExpectTensorFloatEqual(y->Cast(DataType::kFLOAT32), {0, 3, 5, 0});
        CheckCasted(mx, y, Matrix({1, 2, 3, 4})->Cast(dtype), {0, 2, 3, 0});
        EXPECT_FALSE(mask->HasExternalWriter());
      }
      for (bool maximum : {false, true}) {
        auto ex = Matrix({1, 4, 3, 2})->Cast(dtype)->RequiresGrad();
        auto y = maximum ? ex->Max(-1) : ex->Min(-1);
        CheckCasted(ex, y->Sum(-1), nullptr,
                    maximum ? std::vector<float>{0, 1, 1, 0}
                            : std::vector<float>{1, 0, 0, 1});
        EXPECT_FALSE(y->HasExternalWriter());
      }
      {
        auto tx = Matrix({1, 2, 3, 4})->Cast(dtype)->RequiresGrad();
        auto y = nn::function::Tril(tx, 0);
        test::ExpectTensorFloatEqual(y->Cast(DataType::kFLOAT32), {1, 0, 3, 4});
        CheckCasted(tx, y, Matrix({2, 3, 5, 7})->Cast(dtype), {2, 0, 5, 7});
      }
      {
        auto ux = Matrix({1, 2, 3, 4})->Cast(dtype)->RequiresGrad();
        auto y = nn::function::Triu(ux, 0);
        test::ExpectTensorFloatEqual(y->Cast(DataType::kFLOAT32), {1, 2, 0, 4});
        CheckCasted(ux, y, Matrix({2, 3, 5, 7})->Cast(dtype), {2, 3, 0, 7});
      }
      {
        auto rx = Matrix({1, 2, 3, 4})->Cast(dtype)->RequiresGrad();
        auto y = rx->RepeatInterleave(2, 1);
        test::ExpectTensorFloatEqual(y->Cast(DataType::kFLOAT32),
                                     {1, 1, 2, 2, 3, 3, 4, 4});
        CheckCasted(rx, y,
                    TensorFrom({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4})->Cast(dtype),
                    {3, 7, 11, 15});
      }
    }
    return;
  }
  EXPECT_THROW(std::make_shared<autograd::Softmax>(-1)->Apply({x}),
               std::invalid_argument);
  EXPECT_THROW(std::make_shared<autograd::CrossEntropy>()->Apply({x, indices}),
               std::invalid_argument);
  EXPECT_THROW(std::make_shared<autograd::Embedding>()->Apply({indices, x}),
               std::invalid_argument);
  EXPECT_THROW(x->MaskedFill(x, 0.f), std::invalid_argument);
  EXPECT_THROW(std::make_shared<autograd::SwiGLU>()->Apply({x}),
               std::invalid_argument);
}

TEST_P(SharedKernelTest, ReviewGather) {
  auto x = TensorFrom({1, 2, 3, 4, 5, 6}, {2, 3})->RequiresGrad();
  auto index = Int64Tensor({2, 0, 1, 1}, {2, 2});
  auto y = x->Gather(1, index);
  test::ExpectTensorFloatEqual(y, {3, 1, 5, 5});
  Check(x, y, TensorFrom({10, 20, 30, 40}, {2, 2}), {20, 0, 10, 0, 70, 0});
  EXPECT_FALSE(index->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewScatter) {
  auto values = TensorFrom({1, 2, 3, 4}, {2, 2})->RequiresGrad();
  auto indices = Int64Tensor({2, 0, 1, 2}, {2, 2});
  auto y = std::make_shared<autograd::Scatter>(std::vector<int64_t>{2, 3})
               ->Apply({values, indices})[0];
  test::ExpectTensorFloatEqual(y, {2, 0, 1, 0, 3, 4});
  Check(values, y, TensorFrom({10, 20, 30, 40, 50, 60}, {2, 3}),
        {30, 10, 50, 60});
  EXPECT_FALSE(indices->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewScatterAdd) {
  auto values = TensorFrom({1, 2, 3, 4, 5, 6}, {3, 2})->RequiresGrad();
  auto indices = Int64Tensor({1, 1, 0, 0, 1, 1}, {3, 2});
  auto y = std::make_shared<autograd::ScatterAdd>(0, std::vector<int64_t>{2, 2})
               ->Apply({values, indices})[0];
  test::ExpectTensorFloatEqual(y, {3, 4, 6, 8});
  Check(values, y, TensorFrom({10, 20, 30, 40}, {2, 2}),
        {30, 40, 10, 20, 30, 40});
  EXPECT_FALSE(indices->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewTopK) {
  auto x = TensorFrom({1, 5, 2, 4, 3, 0}, {2, 3})->RequiresGrad();
  auto outputs =
      std::make_shared<autograd::TopK>(2, -1, true, true)->Apply({x});
  ASSERT_EQ(outputs.size(), 2);
  const auto &values = outputs[0];
  const auto &indices = outputs[1];
  test::ExpectTensorFloatEqual(values, {5, 2, 4, 3});
  CheckInt64(indices, {1, 2, 0, 1});
  EXPECT_FALSE(indices->HasExternalWriter());
  Check(x, values, TensorFrom({10, 20, 30, 40}, {2, 2}),
        {0, 10, 20, 30, 40, 0});
  EXPECT_FALSE(indices->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewVocabParallelCrossEntropy) {
  SKIP_CPU();
  auto x = Matrix({0, 0, 1, 1})->RequiresGrad();
  auto labels = Indices();
  auto loss = nn::parallel::VocabParallelCrossEntropyLoss(2, 0.f).Forward(
      {x, labels})[0];
  test::ExpectTensorNear(loss, std::log(2.f), 1e-5f);
  EXPECT_FALSE(x->HasExternalWriter());
  EXPECT_FALSE(labels->HasExternalWriter());
  EXPECT_FALSE(loss->HasExternalWriter());
  loss->Backward();
  ASSERT_TRUE(x->grad());
  EXPECT_EQ(x->grad()->Dims(), x->Dims());
  test::ExpectTensorNear(x->grad(), {.25f, -.25f, -.25f, .25f}, 1e-5f);
  EXPECT_FALSE(x->HasExternalWriter());
  EXPECT_FALSE(labels->HasExternalWriter());
  EXPECT_FALSE(loss->HasExternalWriter());
  EXPECT_FALSE(x->grad()->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewCrossBoundaryLegacyOutputsTrackInSharedViews) {
  TensorPtr stack_a;
  TensorPtr stack_b;
  TensorPtr stacked;
  TensorPtr cat_a;
  TensorPtr cat_b;
  TensorPtr concat;
  TensorPtr tril_in;
  TensorPtr tril;
  TensorPtr sin_in;
  TensorPtr sined;
  TensorPtr slice_in;
  TensorPtr sliced;
  TensorPtr split_in;
  std::vector<TensorPtr> split_parts;
  TensorPtr transpose_in;
  TensorPtr transposed;
  TensorPtr a_stack_bwd;
  TensorPtr b_stack_bwd;
  TensorPtr a_cat_bwd;
  TensorPtr b_cat_bwd;
  {
    LayoutGuard legacy({false, false, nullptr, false});
    stack_a = Matrix({1, 2, 3, 4});
    stack_b = Matrix({5, 6, 7, 8});
    stacked = nn::function::Stack({stack_a, stack_b}, -1);

    cat_a = Matrix({1, 2, 3, 4});
    cat_b = Matrix({5, 6, 7, 8});
    concat = nn::function::Concat({cat_a, cat_b}, 0);

    tril_in = Matrix({1, 1, 1, 1});
    tril = nn::function::Tril(tril_in, 0);

    sin_in = Matrix({1, 2, 3, 4});
    sined = nn::function::Sin(sin_in);

    slice_in = Matrix({1, 2, 3, 4});
    sliced = nn::function::Slice(slice_in, {0, 0}, {2, 2}, {1, 1});

    split_in = Matrix({1, 2, 3, 4});
    split_parts = split_in->Split(1, 0);

    transpose_in = Matrix({1, 2, 3, 4});
    transposed = transpose_in->Transpose(0, 1);

    a_stack_bwd = Matrix({1, 2, 3, 4})->RequiresGrad();
    b_stack_bwd = Matrix({5, 6, 7, 8})->RequiresGrad();
    nn::function::Stack({a_stack_bwd, b_stack_bwd}, -1)
        ->Backward(TensorFrom({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2}));

    a_cat_bwd = Matrix({1, 2, 3, 4})->RequiresGrad();
    b_cat_bwd = Matrix({5, 6, 7, 8})->RequiresGrad();
    nn::function::Concat({a_cat_bwd, b_cat_bwd}, 0)
        ->Backward(TensorFrom({1, 2, 3, 4, 5, 6, 7, 8}, {4, 2}));
  }

  ASSERT_EQ(split_parts.size(), 2);
  ASSERT_TRUE(a_stack_bwd->grad());
  ASSERT_TRUE(b_stack_bwd->grad());
  ASSERT_TRUE(a_cat_bwd->grad());
  ASSERT_TRUE(b_cat_bwd->grad());
  for (const auto &t : {stack_a,
                        stack_b,
                        stacked,
                        cat_a,
                        cat_b,
                        concat,
                        tril_in,
                        tril,
                        sin_in,
                        sined,
                        slice_in,
                        sliced,
                        split_in,
                        split_parts[0],
                        split_parts[1],
                        transpose_in,
                        transposed,
                        a_stack_bwd->grad(),
                        b_stack_bwd->grad(),
                        a_cat_bwd->grad(),
                        b_cat_bwd->grad()}) {
    EXPECT_FALSE(t->HasExternalWriter());
  }

  test::ExpectTensorFloatEqual(a_stack_bwd->grad(), {1, 3, 5, 7});
  test::ExpectTensorFloatEqual(b_stack_bwd->grad(), {2, 4, 6, 8});
  test::ExpectTensorFloatEqual(a_cat_bwd->grad(), {1, 2, 3, 4});
  test::ExpectTensorFloatEqual(b_cat_bwd->grad(), {5, 6, 7, 8});

  // RoPE + causal-mask consumer pattern under shared_views=true.
  auto cos = stacked->Slice(-1, 0, 1)->Squeeze(-1);
  auto p = Matrix({2, 3, 5, 7})->RequiresGrad();
  auto mask = Matrix({1, 1, 1, 1})->Sub(tril);
  auto y = p->Mul(cos)->MaskedFill(mask, 0.f);
  test::ExpectTensorFloatEqual(y, {2, 0, 15, 28});
  Check(p, y, Matrix({1, 1, 1, 1}), {1, 0, 3, 4});
}

TEST_P(SharedKernelTest, ReviewDataLoaderNoPollution) {
  ONLY_CPU();
  class CleanDataset : public Dataset {
   public:
    CleanDataset() {
      const int64_t xs[2][2] = {{1, 0}, {0, 1}};
      const int64_t ys[2][2] = {{0, 1}, {1, 0}};
      for (int i = 0; i < 2; ++i) {
        auto x = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                          DataType::kINT64, Device());
        auto y = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                          DataType::kINT64, Device());
        x->CopyFromHost(xs[i], sizeof(xs[i]));
        y->CopyFromHost(ys[i], sizeof(ys[i]));
        samples_.emplace_back(std::move(x), std::move(y));
      }
    }

    std::pair<TensorPtr, TensorPtr> operator[](size_t idx) const override {
      return samples_.at(idx);
    }

    size_t Size() const override { return samples_.size(); }

    const std::vector<std::pair<TensorPtr, TensorPtr>> &samples() const {
      return samples_;
    }

   private:
    std::vector<std::pair<TensorPtr, TensorPtr>> samples_;
  };

  auto dataset = std::make_shared<CleanDataset>();
  DataLoader loader(dataset, /*batch_size=*/2);
  auto [batch_x, batch_y] = *loader.begin();
  for (const auto &[sx, sy] : dataset->samples()) {
    EXPECT_FALSE(sx->HasExternalWriter());
    EXPECT_FALSE(sy->HasExternalWriter());
  }
  EXPECT_FALSE(batch_x->HasExternalWriter());
  EXPECT_FALSE(batch_y->HasExternalWriter());

  auto weight = Matrix({0, 0, 1, 1})->RequiresGrad();
  auto embedded =
      std::make_shared<autograd::Embedding>()->Apply({batch_x, weight})[0];
  auto loss =
      std::make_shared<autograd::CrossEntropy>()->Apply({embedded, batch_y})[0];
  Check(weight, loss, nullptr, {.25f, -.25f, -.25f, .25f});
  EXPECT_FALSE(batch_x->HasExternalWriter());
  EXPECT_FALSE(batch_y->HasExternalWriter());
}

TEST_P(SharedKernelTest, ReviewPrecisionCheckerHookNoPollution) {
  struct PrecisionCheckGuard {
    std::filesystem::path dir;
    explicit PrecisionCheckGuard(std::filesystem::path path)
        : dir(std::move(path)) {
      std::filesystem::remove_all(dir);
    }
    ~PrecisionCheckGuard() {
      utils::PrecisionCheckEnv::Instance().Init(utils::PrecisionCheckConfig{});
      std::filesystem::remove_all(dir);
    }
  };

  PrecisionCheckGuard env_guard(std::filesystem::temp_directory_path() /
                                "infinitrain_b1_precision_check");
  struct Case {
    const char *format;
    double md5_tolerance;
  };
  for (const auto &tc :
       {Case{"simple", 0.0}, Case{"md5", 0.0}, Case{"md5", 1e-3}}) {
    SCOPED_TRACE(tc.format);
    utils::PrecisionCheckConfig cfg;
    cfg.level = utils::PrecisionCheckLevel::kFunction;
    cfg.output_path = env_guard.dir.string();
    cfg.format = tc.format;
    cfg.save_tensors = false;
    cfg.md5_tolerance = tc.md5_tolerance;
    utils::PrecisionCheckEnv::Instance().Init(cfg);

    auto p = Matrix({1, 2, 3, 4})->RequiresGrad();
    auto q = Matrix({5, 6, 7, 8});
    auto fn = std::make_shared<autograd::Mul>();
    utils::PrecisionChecker::RegisterForFunction(fn.get(), "ReviewMul");
    auto y = fn->Apply({p, q})[0];
    Check(p, y, Matrix({2, 3, 4, 5}), {10, 18, 28, 40});
    EXPECT_FALSE(q->HasExternalWriter());
  }
}

TEST_P(SharedKernelTest, ReviewMoERoutingAndPermuteNoPollution) {
  auto tokens = TensorFrom({1, 2, 3, 4, 5, 6}, {3, 2})->RequiresGrad();
  auto logits = TensorFrom({3, 1, 0, 0, 2, 4, 5, 2, 1}, {3, 3})->RequiresGrad();
  auto routing = nn::moe::TopkRoutingWithScoreFunction(
      logits, /*topk=*/2, /*use_pre_softmax=*/true, std::nullopt,
      nn::MoEConfig::RouterScoreFunction::kSoftmax);
  ASSERT_EQ(routing.size(), 2);
  const auto &routing_probs = routing[0];
  const auto &routing_map = routing[1];

  auto perm = nn::moe::Permute(tokens, routing_probs, routing_map);
  auto weighted = perm.permuted_input->Mul(perm.permuted_probs->Unsqueeze(-1));
  auto restored = nn::moe::Unpermute(weighted, perm.metadata, tokens->Dims());
  auto loss = restored->Sum(-1)->Sum(-1);

  CheckInt64(perm.metadata.tokens_per_expert, {2, 3, 1});
  for (const auto &t :
       {tokens, logits, routing_probs, routing_map, perm.permuted_input,
        perm.permuted_probs, perm.metadata.sorted_indices,
        perm.metadata.expanded_sorted_indices,
        perm.metadata.selected_probs_indices, perm.metadata.tokens_per_expert,
        weighted, restored, loss}) {
    EXPECT_FALSE(t->HasExternalWriter());
  }

  loss->Backward();
  ASSERT_TRUE(tokens->grad());
  ASSERT_TRUE(logits->grad());

  const float raw_logits[3][3] = {
      {3.f, 1.f, 0.f}, {0.f, 2.f, 4.f}, {5.f, 2.f, 1.f}};
  const bool in_topk[3][3] = {
      {true, true, false}, {false, true, true}, {true, true, false}};
  const float row_sums[3] = {3.f, 7.f, 11.f};
  std::vector<float> expected_token_grad;
  std::vector<float> expected_logit_grad;
  for (int r = 0; r < 3; ++r) {
    float exp_vals[3] = {std::exp(raw_logits[r][0]), std::exp(raw_logits[r][1]),
                         std::exp(raw_logits[r][2])};
    float denom = exp_vals[0] + exp_vals[1] + exp_vals[2];
    float probs[3] = {exp_vals[0] / denom, exp_vals[1] / denom,
                      exp_vals[2] / denom};
    float top_sum = 0.f;
    for (int c = 0; c < 3; ++c) {
      if (in_topk[r][c]) top_sum += probs[c];
    }
    expected_token_grad.push_back(top_sum);
    expected_token_grad.push_back(top_sum);
    for (int c = 0; c < 3; ++c) {
      expected_logit_grad.push_back(row_sums[r] * probs[c] *
                                    ((in_topk[r][c] ? 1.f : 0.f) - top_sum));
    }
  }
  test::ExpectTensorNear(tokens->grad(), expected_token_grad, 1e-5f);
  test::ExpectTensorNear(logits->grad(), expected_logit_grad, 1e-5f);

  for (const auto &t : {tokens, logits, tokens->grad(), logits->grad(),
                        routing_probs, routing_map, restored, loss}) {
    EXPECT_FALSE(t->HasExternalWriter());
  }
}

TEST_P(SharedKernelTest, MoELocalExpertColumns) {
  // Use the post-AllGather layout, with the last two experts on this rank.
  nn::TransformerConfig config;
  config.moe_config = nn::MoEConfig{};
  config.moe_config->num_experts = 4;
  nn::moe::MoEAllGatherTokenDispatcher dispatcher(2, {2, 3}, config, nullptr);
  auto tokens = TensorFrom({1, 2, 3, 4, 5, 6}, {3, 2})->RequiresGrad();
  auto probs =
      TensorFrom({0, 0, .25f, .75f, .5f, 0, 0, .5f, 0, .25f, .75f, 0}, {3, 4})
          ->RequiresGrad();
  auto map = TensorFrom({0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0}, {3, 4})
                 ->Cast(DataType::kUINT8);
  auto pre = dispatcher.DispatchPreprocess(tokens, map, probs);
  auto perm = dispatcher.DispatchPostprocess(pre[0], pre[1]);
  CheckInt64(perm.metadata.tokens_per_expert, {2, 2});
  CheckInt64(perm.metadata.sorted_indices, {0, 2, 0, 1});
  test::ExpectTensorFloatEqual(perm.permuted_probs, {.25f, .75f, .75f, .5f});

  auto weighted = perm.permuted_input->Mul(perm.permuted_probs->Unsqueeze(-1));
  auto combined = dispatcher.CombinePreprocess(weighted);
  ASSERT_TRUE(combined->IsContiguous());
  test::ExpectTensorFloatEqual(combined, {1, 2, 1.5f, 2, 3.75f, 4.5f});
  combined->Sum(-1)->Sum(-1)->Backward();
  test::ExpectTensorFloatEqual(tokens->grad(), {1, 1, .5f, .5f, .75f, .75f});
  test::ExpectTensorFloatEqual(probs->grad(),
                               {0, 0, 3, 3, 0, 0, 0, 7, 0, 0, 11, 0});
}

TEST_P(SharedKernelTest, MoEAllGatherInputsAreContiguous) {
  nn::TransformerConfig config;
  config.moe_config = nn::MoEConfig{};
  config.moe_config->num_experts = 2;
  nn::moe::MoEAllGatherTokenDispatcher dispatcher(1, {1}, config, nullptr);
  auto tokens = TensorFrom({0, 1, 2, 0, 3, 4}, {1, 2, 3})->Slice(2, 1, 3);
  auto probs = TensorFrom({0, 1, 0, 0, 0, 1}, {2, 3})->Slice(1, 1, 3);
  auto pre = dispatcher.DispatchPreprocess(tokens, probs->Cast(DataType::kBOOL),
                                           probs);
  ASSERT_TRUE(pre[0]->IsContiguous());
  ASSERT_TRUE(pre[1]->IsContiguous());
  EXPECT_EQ(pre[0]->Dims(), (std::vector<int64_t>{2, 2}));
  test::ExpectTensorFloatEqual(pre[0], {1, 2, 3, 4});
  test::ExpectTensorFloatEqual(pre[1], {1, 0, 0, 1});
}

TEST_P(SharedKernelTest, MoEEmptyLocalExpertColumns) {
  nn::TransformerConfig config;
  config.moe_config = nn::MoEConfig{};
  config.moe_config->num_experts = 2;
  nn::moe::MoEAllGatherTokenDispatcher dispatcher(1, {1}, config, nullptr);
  auto tokens = Matrix({1, 2, 3, 4})->RequiresGrad();
  auto probs = Matrix({1, 0, 1, 0})->RequiresGrad();
  auto map = probs->Detach()->Cast(DataType::kUINT8);
  auto pre = dispatcher.DispatchPreprocess(tokens, map, probs);
  auto perm = dispatcher.DispatchPostprocess(pre[0], pre[1]);
  CheckInt64(perm.metadata.tokens_per_expert, {0});
  auto combined = dispatcher.CombinePreprocess(perm.permuted_input);
  ASSERT_TRUE(combined->IsContiguous());
  test::ExpectTensorFloatEqual(combined, {0, 0, 0, 0});
  combined->Sum(-1)->Sum(-1)->Backward();
  test::ExpectTensorFloatEqual(tokens->grad(), {0, 0, 0, 0});
  test::ExpectTensorFloatEqual(probs->grad(), {0, 0, 0, 0});
}

TEST_P(SharedKernelTest, MoESingleExpertColumn) {
  auto tokens = Matrix({1, 2, 3, 4});
  auto probs = Matrix({.75f, .25f, 1, 0})->RequiresGrad();
  auto map = Matrix({1, 1, 1, 0})->Cast(DataType::kBOOL)->Slice(1, 1, 2);
  auto perm = nn::moe::Permute(tokens, probs->Slice(1, 1, 2), map);
  CheckInt64(perm.metadata.tokens_per_expert, {1});
  test::ExpectTensorFloatEqual(perm.permuted_probs, std::vector<float>{.25f});
  perm.permuted_probs->Sum(-1)->Backward();
  test::ExpectTensorFloatEqual(probs->grad(), {0, 1, 0, 0});
}

TEST_P(SharedKernelTest, ReviewDDPBucketAndCommNoPollution) {
  // (a) ZeRO-1 ParamAndGradBuffer + ParamAndGradBucket::ScaleGradients.
  {
    auto p1 = Matrix({1, 2, 3, 4})->RequiresGrad();
    nn::parallel::DistributedDataParallelConfig z1_cfg;
    z1_cfg.zero_stage = 1;
    DataType param_dtype = DataType::kFLOAT32;
    DataType grad_dtype = DataType::kFLOAT32;
    nn::parallel::ParamAndGradBuffer z1_buf({p1}, param_dtype, grad_dtype,
                                            /*ddp_pg=*/nullptr,
                                            /*gradient_scaling_factor=*/0.5f,
                                            z1_cfg);
    ASSERT_TRUE(z1_buf.param_buffer());
    ASSERT_TRUE(z1_buf.grad_buffer());
    ASSERT_EQ(z1_buf.buckets().size(), 1);
    z1_buf.grad_buffer()->Fill(4.0f);
    z1_buf.buckets()[0]->ScaleGradients(0.5f);
    EXPECT_FALSE(z1_buf.param_buffer()->HasExternalWriter());
    EXPECT_FALSE(z1_buf.grad_buffer()->HasExternalWriter());
    EXPECT_FALSE(p1->HasExternalWriter());
    ASSERT_TRUE(p1->grad());
    EXPECT_FALSE(p1->grad()->HasExternalWriter());
    test::ExpectTensorFloatEqual(p1->grad(), {2, 2, 2, 2});
  }

  // (b) ZeRO-2 ParamAndGradBucketGroup AccumulateParamGrad + StartGradSync.
  {
    auto p2 = TensorFrom({1, 2, 3, 4}, {4})->RequiresGrad();
    auto param_buf = TensorFrom({1, 2, 3, 4}, {4});
    auto bucket = std::make_shared<nn::parallel::ParamAndGradBucket>(
        std::vector<TensorPtr>{p2}, param_buf, DataType::kFLOAT32,
        /*grad_data=*/nullptr, DataType::kFLOAT32, /*offset=*/0,
        /*num_elements_unpadded=*/4, /*gradient_scaling_factor=*/0.5f,
        /*bucket_id=*/0);
    nn::parallel::DistributedDataParallelConfig z2_cfg;
    z2_cfg.zero_stage = 2;
    z2_cfg.overlap_grad_reduce = false;
    nn::parallel::ParamAndGradBucketGroup group({bucket},
                                                /*collective_pg=*/nullptr,
                                                /*process_group_size=*/1,
                                                z2_cfg);
    auto g1 = TensorFrom({2, 4, 6, 8}, {4});
    auto g2 = TensorFrom({4, 6, 8, 10}, {4});
    group.AccumulateParamGrad(p2, g1, /*overwrite=*/true,
                              /*learning_rate=*/1.0f);
    group.AccumulateParamGrad(p2, g2, /*overwrite=*/false,
                              /*learning_rate=*/1.0f);
    group.StartGradSync();
    auto shard = group.GetLocalGradShardBuffer(0);
    ASSERT_TRUE(shard);
    EXPECT_FALSE(g1->HasExternalWriter());
    EXPECT_FALSE(g2->HasExternalWriter());
    EXPECT_FALSE(shard->HasExternalWriter());
    test::ExpectTensorFloatEqual(shard, {3, 5, 7, 9});
  }

  // (c) CUDA ReduceAddCoalesced kernel via Dispatcher.
  if (IsAccelerator()) {
    auto a = Matrix({1, 2, 3, 4});
    auto b = Matrix({5, 6, 7, 8});
    std::vector<std::vector<TensorPtr>> grads = {{a}, {b}};
    auto out =
        Dispatcher::Instance()
            .Call<std::vector<TensorPtr>,
                  const std::vector<std::vector<TensorPtr>> &, Device>(
                {GetDevice().type(), "ReduceAddCoalesced"}, grads, GetDevice());
    ASSERT_EQ(out.size(), 1);
    EXPECT_FALSE(a->HasExternalWriter());
    EXPECT_FALSE(b->HasExternalWriter());
    EXPECT_FALSE(out[0]->HasExternalWriter());
    test::ExpectTensorFloatEqual(out[0], {6, 8, 10, 12});
  }

#if defined(USE_CUDA) && defined(USE_NCCL)
  // (d) Single-GPU NCCL ProcessGroup collectives.
  if (IsAccelerator()) {
    nn::parallel::ProcessGroup pg(Device::DeviceType::kCUDA, "b1_review_pg",
                                  {GetDevice().index()});

    auto ar = Matrix({1, 2, 3, 4});
    pg.AllReduce(ar, nn::parallel::comm::ReduceOpType::kSum, false);
    EXPECT_FALSE(ar->HasExternalWriter());
    test::ExpectTensorFloatEqual(ar, {1, 2, 3, 4});

    auto red_in = Matrix({2, 3, 4, 5});
    auto red_out = Matrix({0, 0, 0, 0});
    pg.Reduce(red_out, red_in, 0, nn::parallel::comm::ReduceOpType::kSum,
              false);
    EXPECT_FALSE(red_in->HasExternalWriter());
    EXPECT_FALSE(red_out->HasExternalWriter());
    test::ExpectTensorFloatEqual(red_out, {2, 3, 4, 5});

    auto ag_in = Matrix({3, 4, 5, 6});
    auto ag_out = Matrix({0, 0, 0, 0});
    pg.AllGather(ag_out, ag_in, false);
    EXPECT_FALSE(ag_in->HasExternalWriter());
    EXPECT_FALSE(ag_out->HasExternalWriter());
    test::ExpectTensorFloatEqual(ag_out, {3, 4, 5, 6});

    auto rs_in = Matrix({4, 5, 6, 7});
    auto rs_out = Matrix({0, 0, 0, 0});
    pg.ReduceScatter(rs_out, rs_in, nn::parallel::comm::ReduceOpType::kSum,
                     false);
    EXPECT_FALSE(rs_in->HasExternalWriter());
    EXPECT_FALSE(rs_out->HasExternalWriter());
    test::ExpectTensorFloatEqual(rs_out, {4, 5, 6, 7});

    auto bc = Matrix({5, 6, 7, 8});
    pg.Broadcast({bc}, 0, false);
    EXPECT_FALSE(bc->HasExternalWriter());
    test::ExpectTensorFloatEqual(bc, {5, 6, 7, 8});

    auto sc_in = Matrix({6, 7, 8, 9});
    auto sc_out = Matrix({0, 0, 0, 0});
    pg.Scatter({sc_out}, {sc_in}, 0, false);
    EXPECT_FALSE(sc_in->HasExternalWriter());
    EXPECT_FALSE(sc_out->HasExternalWriter());
    test::ExpectTensorFloatEqual(sc_out, {6, 7, 8, 9});

    auto a2a_in = Matrix({7, 8, 9, 10});
    auto a2a_out = Matrix({0, 0, 0, 0});
    pg.AlltoAll(a2a_out, a2a_in, false);
    EXPECT_FALSE(a2a_in->HasExternalWriter());
    EXPECT_FALSE(a2a_out->HasExternalWriter());
    test::ExpectTensorFloatEqual(a2a_out, {7, 8, 9, 10});

    // Collective output must remain usable in shared_views=true autograd.
    auto p = Matrix({1, 2, 3, 4})->RequiresGrad();
    auto y = p->Mul(ag_out);
    Check(p, y, Matrix({1, 1, 1, 1}), {3, 4, 5, 6});
    pg.Close();
    EXPECT_NO_THROW(pg.Close());
    EXPECT_EQ(pg.GetGroupSize(), 0);
    EXPECT_THROW(pg.AllGather(ag_out, ag_in, false), std::out_of_range);
    EXPECT_THROW(pg.AlltoAll(a2a_out, a2a_in, false), std::out_of_range);
    EXPECT_THROW(pg.Broadcast({bc}, 0, false), std::out_of_range);
    EXPECT_THROW(pg.Scatter({sc_out}, {sc_in}, 0, false), std::out_of_range);
    EXPECT_THROW(pg.Reduce(red_out, red_in, 0,
                           nn::parallel::comm::ReduceOpType::kSum, false),
                 std::out_of_range);
  }
#endif
}
INFINI_TRAIN_REGISTER_TEST(SharedKernelTest);
}  // namespace
