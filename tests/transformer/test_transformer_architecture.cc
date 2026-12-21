#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/topk.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_config.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/sparse.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/mlp.h"
#include "infini_train/include/nn/modules/transformer/moe/experts.h"
#include "infini_train/include/nn/modules/transformer/moe/moe_layer.h"
#include "infini_train/include/nn/modules/transformer/moe/moe_utils.h"
#include "infini_train/include/nn/modules/transformer/moe/router.h"
#include "infini_train/include/nn/modules/transformer/moe/token_dispatcher.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/shard_spec.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"

#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

class TransformerModuleTest : public infini_train::test::InfiniTrainTest {
 private:
  test::StrideFeedbackGuard feedback_;
};

TEST(TransformerConfigTest, MLPDefaultsFFNHiddenSizeToFourTimesHiddenSize) {
  nn::TransformerConfig config;
  config.n_embd = 64;
  config.activation_type = nn::MLPType::kGELU;

  auto state = nn::MLP(config).StateDict();
  EXPECT_EQ(state.at("c_fc.weight")->Dims(),
            (std::vector<int64_t>{256, config.n_embd}));
  EXPECT_EQ(state.at("c_proj.weight")->Dims(),
            (std::vector<int64_t>{config.n_embd, 256}));
}

TEST(TransformerConfigTest, MLPUsesConfiguredFFNHiddenSize) {
  nn::TransformerConfig config;
  config.n_embd = 64;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.ffn_hidden_size = 96;
  config.add_bias_linear = false;

  auto state = nn::MLP(config).StateDict();
  EXPECT_EQ(state.at("c_fc.weight")->Dims(),
            (std::vector<int64_t>{192, config.n_embd}));
  EXPECT_EQ(state.at("c_proj.weight")->Dims(),
            (std::vector<int64_t>{config.n_embd, 96}));
}

TEST_P(TransformerModuleTest, Embedding) {
  SKIP_CPU();
  auto embedding = std::make_shared<nn::Embedding>(1000, 128, GetDevice());
  EXPECT_EQ(embedding->Parameters().size(), 1);

  auto weight = embedding->parameter(nn::Embedding::kParamWeightName);
  EXPECT_EQ(weight->Dims(), (std::vector<int64_t>{1000, 128}));

  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 16},
                                        DataType::kINT64, GetDevice());
  input->Fill(1);
  auto output = (*embedding)({input});
  EXPECT_EQ(output.size(), 1);
  EXPECT_EQ(output[0]->Dims(), (std::vector<int64_t>{2, 16, 128}));
}

TEST_P(TransformerModuleTest, LayerNorm) {
  SKIP_CPU();
  auto layernorm = std::make_shared<nn::LayerNorm>(std::vector<int64_t>{64});
  layernorm->To(GetDevice());
  EXPECT_EQ(layernorm->Parameters().size(), 2);

  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 8, 64},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(0.125f);
  auto output = (*layernorm)({input});
  EXPECT_EQ(output[0]->Dims(), input->Dims());
}

TEST_P(TransformerModuleTest, RMSNorm) {
  SKIP_CPU();
  auto rmsnorm = std::make_shared<nn::RMSNorm>(64);
  rmsnorm->To(GetDevice());
  EXPECT_EQ(rmsnorm->Parameters().size(), 1);

  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 8, 64},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(0.125f);
  auto output = (*rmsnorm)({input});
  EXPECT_EQ(output[0]->Dims(), input->Dims());
}

TEST_P(TransformerModuleTest, GPT2MLP) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.n_embd = 64;
  config.activation_type = nn::MLPType::kGELU;
  config.add_bias_linear = true;

  auto mlp = std::make_shared<nn::MLP>(config);
  mlp->To(GetDevice());
  EXPECT_EQ(mlp->Parameters().size(), 4);
  auto state = mlp->StateDict();
  EXPECT_EQ(state.at("c_fc.weight")->Dims(),
            (std::vector<int64_t>{256, config.n_embd}));
  EXPECT_EQ(state.at("c_proj.weight")->Dims(),
            (std::vector<int64_t>{config.n_embd, 256}));

  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 8, 64},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(0.125f);
  auto output = (*mlp)({input});
  EXPECT_EQ(output[0]->Dims()[2], 64);
}

TEST_P(TransformerModuleTest, SwiGLUMLP) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.n_embd = 64;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.add_bias_linear = false;
  config.ffn_hidden_size = 256;

  auto mlp = std::make_shared<nn::MLP>(config);
  mlp->To(GetDevice());
  EXPECT_EQ(mlp->Parameters().size(), 2);
  auto state = mlp->StateDict();
  ASSERT_TRUE(state.contains("c_fc.weight"));
  EXPECT_FALSE(state.contains("c_fc2.weight"));
  EXPECT_EQ(state.at("c_fc.weight")->Dims(),
            (std::vector<int64_t>{512, config.n_embd}));

  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 8, 64},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(0.125f);
  auto output = (*mlp)({input});
  EXPECT_EQ(output[0]->Dims()[2], 64);
}

TEST_P(TransformerModuleTest, StandardAttention) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.n_embd = 64;
  config.n_head = 4;
  config.n_kv_head = 4;
  config.position_embedding_type = nn::PositionEmbeddingType::kLearnedAbsolute;
  config.add_bias_linear = true;

  auto attn = std::make_shared<nn::CausalSelfAttention>(config);
  attn->To(GetDevice());
  EXPECT_EQ(attn->Parameters().size(), 4);

  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 8, 64},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(0.125f);
  auto output = (*attn)({input});
  EXPECT_EQ(output[0]->Dims(), input->Dims());
}

namespace {

void ExpectTransformerNear(const std::shared_ptr<Tensor> &actual,
                           const std::shared_ptr<Tensor> &expected) {
  ASSERT_NE(actual, nullptr);
  ASSERT_NE(expected, nullptr);
  ASSERT_EQ(actual->Dims(), expected->Dims());
  ASSERT_EQ(expected->Dtype(), DataType::kFLOAT32);
  const auto device = expected->GetDevice();
  ASSERT_EQ(actual->GetDevice(), device);
  auto result = std::make_shared<Tensor>(actual->To(Device()));
  auto host = expected->Contiguous()->To(Device());
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  runtime->SynchronizeStream(runtime->GetStream(device));
  const auto *values = static_cast<const float *>(host.DataPtr());
  test::ExpectTensorNear(
      result, std::vector<float>(values, values + host.NumElements()), 1e-5f);
}

void CheckGQANear(const std::shared_ptr<Tensor> &actual,
                  const std::shared_ptr<Tensor> &reference, bool bf16) {
  ASSERT_NE(actual, nullptr);
  ASSERT_NE(reference, nullptr);
  ASSERT_EQ(actual->Dims(), reference->Dims());
  ASSERT_EQ(actual->Dtype(), reference->Dtype());
  const auto device = actual->GetDevice();
  core::DeviceGuard guard(device);
  auto a = actual->To(DataType::kFLOAT32).To(Device());
  auto b = reference->To(DataType::kFLOAT32).To(Device());
  auto *impl = core::GetDeviceGuardImpl(device.type());
  impl->SynchronizeStream(impl->GetStream(device));
  float max_reference = 0;
  for (size_t i = 0; i < a.NumElements(); ++i) {
    const auto expected =
        static_cast<const float *>(b.DataPtr())[b.ElementOffset(i)];
    max_reference = std::max(max_reference, std::abs(expected));
    EXPECT_NEAR(static_cast<const float *>(a.DataPtr())[a.ElementOffset(i)],
                expected, bf16 ? 0.004f + 0.015f * std::abs(expected) : 1e-5f)
        << "flat index " << i;
  }
  // A disconnected Q, K or V branch must be distinguishable from the reference.
  EXPECT_GT(max_reference, 0.01f);
}

constexpr std::initializer_list<test::LayoutKernel> kRotaryTableKernels{
    "PowForward", "ReciprocalForward", "MulScalarForward", "OuterForward",
    "SinForward", "CosForward",        "StackForward",     "ConcatForward"};

constexpr std::initializer_list<test::LayoutKernel> kRotaryKernels{
    "Cast",          "Fill",
    "MulForward",    "MulBackward",
    "AddForward",    "AddBackward",
    "SubForward",    "SubBackward",
    "StackBackward", test::Writes("AccumulateGrad", 2)};

constexpr std::initializer_list<test::LayoutKernel> kAttentionKernels{
    "Cast",
    "Fill",
    "MulForward",
    "MulBackward",
    "AddForward",
    "AddBackward",
    "MatmulForward",
    "MatmulBackwardInput",
    "MatmulBackwardOther",
    "LinearForward",
    "LinearBackwardInput",
    "LinearBackwardWeight",
    "SoftmaxForward",
    "SoftmaxBackward",
    "MulScalarForward",
    "MulScalarBackward",
    "MaskForward",
    "MaskBackward",
    "TriuForward",
    test::Writes("AccumulateGrad", 2)};

enum class GqaCase { kFp32, kBf16Broadcast, kBf16Folded };

void CheckCompactGQA(Device device, GqaCase test_case) {
  const bool bf16 = test_case != GqaCase::kFp32;
  const bool folded = test_case == GqaCase::kBf16Folded;
  constexpr int64_t B = 2, T = 4, D = 8, heads = 8, kv_heads = 2;
  constexpr int64_t repeats = heads / kv_heads;
  nn::TransformerConfig config;
  config.n_embd = heads * D;
  config.n_head = heads;
  config.n_kv_head = kv_heads;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  config.rotary_interleaved = true;
  config.add_bias_linear = false;
  auto attn = std::make_shared<nn::CausalSelfAttention>(config);
  std::mt19937 samples(18);
  auto fill = [&](const std::shared_ptr<Tensor> &tensor, float scale) {
    auto *data = static_cast<float *>(tensor->DataPtr());
    for (size_t i = 0; i < tensor->NumElements(); ++i)
      data[i] = (static_cast<int>(samples() % 31) - 15) * scale;
  };
  for (const auto &weight : attn->Parameters()) fill(weight, 1.f / 128);
  attn->To(device);
  auto state = attn->StateDict();
  auto qkv = state.at("c_attn.weight");
  auto proj = state.at("c_proj.weight");

  const std::vector<int64_t> input_shape{B, T, config.n_embd};
  auto sample = [&] {
    auto cpu = std::make_shared<Tensor>(input_shape, DataType::kFLOAT32);
    fill(cpu, 1.f / 16);
    return std::make_shared<Tensor>(cpu->To(device));
  };
  auto input = sample()->RequiresGrad();
  auto upstream = sample();
  auto rows = nn::RotaryCoefficientRows(
      PrecomputeFreqsCis(D, T, 10000.f, false, device));
  // BF16 coefficient rows leave Q strided after its transpose. FP32
  // coefficients require an autocast, producing foldable dense queries.
  if (test_case == GqaCase::kBf16Broadcast)
    rows = std::make_shared<Tensor>(rows->To(DataType::kBFLOAT16));
  auto ones = std::make_shared<Tensor>(nn::function::Ones({T, T})->To(device));
  auto mask = nn::function::Triu(ones, 1);

  uint64_t allocations[2]{};
  auto run = [&](bool expanded) {
    LayoutConfig::SetForceContiguous(expanded);
    std::vector<int64_t> key_shape{B, kv_heads, repeats, D, T};
    if (expanded)
      key_shape = {B, heads, D, T};
    else if (folded)
      key_shape = {B, kv_heads, D, T};
    int saved_keys = 0;
    std::shared_ptr<Tensor> output;
    {
      std::optional<AutocastGuard> autocast;
      if (bf16) autocast.emplace(device.type(), DataType::kBFLOAT16);
      autograd::FunctionCtx::SavedTensorHooksGuard observe(
          {[&](const std::shared_ptr<Tensor> &saved) {
             if (saved->Dims() == key_shape) {
               ++saved_keys;
               if (!expanded && !folded) {
                 EXPECT_EQ(saved->Strides()[2], 0);
               }
               if (bf16) {
                 EXPECT_EQ(saved->Dtype(), DataType::kBFLOAT16);
                 const auto physical_heads = expanded ? heads : kv_heads;
                 EXPECT_EQ(saved->Storage()->Size(),
                           B * physical_heads * D * T * sizeof(BF16));
               }
             }
             return saved;
           },
           [](const std::shared_ptr<void> &state) {
             return std::static_pointer_cast<Tensor>(state);
           }});
      auto before = TensorBuffer::AllocationCount();
      output = (*attn)({input, rows, nullptr, mask})[0];
      allocations[expanded] = TensorBuffer::AllocationCount() - before;
    }
    EXPECT_EQ(saved_keys, 1);
    output->Backward(std::make_shared<Tensor>(upstream->To(output->Dtype())));
    return output;
  };

  auto actual = run(false);
  auto input_grad = input->grad(), qkv_grad = qkv->grad(),
       proj_grad = proj->grad();
  input->ZeroGrad();
  qkv->ZeroGrad();
  proj->ZeroGrad();
  auto reference = run(true);
  if (bf16) {
    EXPECT_LT(allocations[0], allocations[1]);
  }
  CheckGQANear(actual, reference, bf16);
  CheckGQANear(input_grad, input->grad(), bf16);
  CheckGQANear(proj_grad, proj->grad(), bf16);
  ASSERT_NE(qkv_grad, nullptr);
  ASSERT_NE(qkv->grad(), nullptr);
  int64_t start = 0;
  for (int64_t count : {heads, kv_heads, kv_heads}) {
    const auto end = start + count * D;
    SCOPED_TRACE("c_attn.weight rows starting at " + std::to_string(start));
    CheckGQANear(qkv_grad->Slice(0, start, end),
                 qkv->grad()->Slice(0, start, end), bf16);
    start = end;
  }
}

}  // namespace

TEST_P(TransformerModuleTest, FiveDimensionalGQAMatchesExpandedRoPE) {
  REQUIRE_LAYOUT_SUPPORT(kRotaryTableKernels);
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels);
  if (IsAccelerator()) {
    REQUIRE_LAYOUT_SUPPORT({"GroupedGemm"});
  }
  CheckCompactGQA(GetDevice(), GqaCase::kFp32);
}

TEST_P(TransformerModuleTest, ValueCompactionMatchesAcrossCheckpointRecompute) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(kRotaryTableKernels);
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels);
  LayoutConfigGuard layout(false, false);
  // Saving only V releases just over 32 MiB of QKV storage. Keep T small
  // so the attention scores occupy less than 2 MiB.
  constexpr int64_t B = 3641, T = 4, D = 64;
  nn::TransformerConfig config;
  config.n_head = 8;
  config.n_kv_head = 1;
  config.n_embd = config.n_head * D;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  config.rotary_interleaved = true;
  config.add_bias_linear = false;
  auto attn = std::make_shared<nn::CausalSelfAttention>(config);
  attn->To(device);
  auto input = std::make_shared<Tensor>(
      std::vector<int64_t>{B, T, config.n_embd}, DataType::kFLOAT32, device);
  input->Uniform(-0.5f, 0.5f)->RequiresGrad();
  auto rows = nn::RotaryCoefficientRows(
      PrecomputeFreqsCis(D, T, config.rope_theta, false, device));
  auto ones = std::make_shared<Tensor>(nn::function::Ones({T, T})->To(device));
  auto mask = nn::function::Triu(ones, 1);
  const std::vector<std::shared_ptr<Tensor>> inputs{input, rows, nullptr, mask};
  const auto forward = [attn](const auto &args) { return (*attn)(args); };
  const std::vector<int64_t> value_shape{B, 1, 8, T, D};
  const std::vector<int64_t> value_strides{T * D, T * D, 0, D, 1};
  auto observe_forward = [&] {
    int saved_values = 0;
    autograd::FunctionCtx::SavedTensorHooksGuard observe(
        {[&](const std::shared_ptr<Tensor> &saved) {
           // Q has the same shape. Only V broadcasts the replica axis.
           if (saved->Dims() == value_shape && saved->Strides()[2] == 0) {
             ++saved_values;
             EXPECT_EQ(saved->Storage()->Size(), B * T * D * sizeof(float));
             EXPECT_EQ(saved->Strides(), value_strides);
           }
           return saved;
         },
         [](const std::shared_ptr<void> &state) {
           return std::static_pointer_cast<Tensor>(state);
         }});
    auto output = forward(inputs)[0];
    EXPECT_EQ(saved_values, 1);
    return output;
  };

  ASSERT_TRUE(autograd::GradMode::IsEnabled());
  auto reference = observe_forward();
  auto upstream =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
  upstream->Fill(0.125f);
  reference->Backward(upstream);
  auto input_grad = input->grad();
  input->ZeroGrad(true);
  const auto parameters = attn->Parameters();
  std::vector<std::shared_ptr<Tensor>> parameter_grads;
  for (const auto &param : parameters) {
    parameter_grads.push_back(param->grad());
    param->ZeroGrad(true);
  }
  auto output = utils::checkpoint::Checkpoint(forward, inputs,
                                              /*use_reentrant=*/false)[0];
  output->Backward(upstream);
  ExpectTransformerNear(output, reference);
  ExpectTransformerNear(input->grad(), input_grad);
  for (size_t i = 0; i < parameters.size(); ++i) {
    SCOPED_TRACE(i);
    ExpectTransformerNear(parameters[i]->grad(), parameter_grads[i]);
  }

  // Replay with the same metadata-only mode as non-reentrant checkpoint.
  uint64_t replay_allocations;
  {
    autograd::NoGradGuard no_grad;
    autograd::PropagateRequiresGradGuard propagate;
    const auto before = TensorBuffer::AllocationCount();
    observe_forward();
    replay_allocations = TensorBuffer::AllocationCount() - before;
  }
  ASSERT_TRUE(autograd::GradMode::IsEnabled());
  input->set_requires_grad(false);
  for (const auto &param : parameters) param->set_requires_grad(false);
  const auto before = TensorBuffer::AllocationCount();
  forward(inputs);
  EXPECT_EQ(TensorBuffer::AllocationCount() - before + 1, replay_allocations);
}

TEST_P(TransformerModuleTest, BF16FiveDimensionalGQASavesCompactKeys) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(kRotaryTableKernels);
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels);
  if (IsAccelerator()) {
    REQUIRE_LAYOUT_SUPPORT({"GroupedGemm"});
  }
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels, DataType::kBFLOAT16);
  CheckCompactGQA(GetDevice(), GqaCase::kBf16Broadcast);
}

TEST_P(TransformerModuleTest, BF16FoldedGQASavesCompactKeys) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(kRotaryTableKernels);
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels);
  if (IsAccelerator()) {
    REQUIRE_LAYOUT_SUPPORT({"GroupedGemm"});
  }
  REQUIRE_LAYOUT_SUPPORT(kAttentionKernels, DataType::kBFLOAT16);
  CheckCompactGQA(GetDevice(), GqaCase::kBf16Folded);
}

TEST_P(TransformerModuleTest, GPT2TransformerLayer) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.n_embd = 64;
  config.n_head = 4;
  config.n_kv_head = 4;
  config.n_layer = 1;

  auto layer = std::make_shared<nn::TransformerLayer>(config);
  layer->To(GetDevice());
  EXPECT_FALSE(layer->Parameters().empty());

  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 8, 64},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(0.125f);
  auto output = (*layer)({input});
  EXPECT_EQ(output[0]->Dims(), input->Dims());
}

TEST_P(TransformerModuleTest, GPT2Model) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.n_layer = 2;
  config.n_head = 4;
  config.n_kv_head = 4;
  config.n_embd = 64;

  auto model = std::make_shared<nn::TransformerModel>(config);
  model->To(GetDevice());
  EXPECT_FALSE(model->Parameters().empty());
}

TEST_P(TransformerModuleTest, LLaMA3Model) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.n_layer = 2;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 64;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.norm_type = nn::NormType::kRMSNorm;
  config.add_bias_linear = false;
  config.tie_weights = false;

  auto model = std::make_shared<nn::TransformerModel>(config);
  model->To(GetDevice());
  EXPECT_FALSE(model->Parameters().empty());
  const auto sharded_state = model->BuildShardedStateDict();
  std::unordered_set<const Tensor *> sharded_tensors;
  for (const auto &[key, info] : sharded_state.tensors) {
    if (info.local_tensor != nullptr) {
      sharded_tensors.insert(info.local_tensor);
    }
  }

  for (const auto &[name, parameter] : model->NamedParameters()) {
    EXPECT_TRUE(sharded_tensors.contains(parameter.get()))
        << "Missing shard metadata for parameter: " << name;
  }
}

TEST_P(TransformerModuleTest, RoPEUtils) {
  auto freqs_cis = PrecomputeFreqsCis(64, 128);
  EXPECT_EQ(freqs_cis->Dims().size(), 3);
  EXPECT_EQ(freqs_cis->Dims()[0], 128);
  EXPECT_EQ(freqs_cis->Dims()[1], 32);
  EXPECT_EQ(freqs_cis->Dims()[2], 2);
}

TEST_P(TransformerModuleTest, RotaryCoefficientRowsStayDenseAfterSlicingTime) {
  REQUIRE_LAYOUT_SUPPORT(kRotaryTableKernels);
  auto rows = nn::RotaryCoefficientRows(
      PrecomputeFreqsCis(8, 6, 10000.f, false, GetDevice()));
  ASSERT_EQ(rows->Dims(), (std::vector<int64_t>{4, 6, 4, 2}));
  EXPECT_TRUE(rows->IsContiguous());
  for (const auto &times : {rows, rows->Slice(1, 0, 3), rows->Slice(1, 2, 5)}) {
    for (int r = 0; r < 4; ++r) {
      auto row = times->Slice(0, r, r + 1);
      EXPECT_EQ(row->Storage(), rows->Storage());
      EXPECT_TRUE(row->IsContiguous());
    }
  }
}

namespace {

void ExpectRotaryBits(const std::shared_ptr<Tensor> &actual,
                      const std::shared_ptr<Tensor> &reference) {
  ASSERT_NE(actual, nullptr);
  ASSERT_NE(reference, nullptr);
  ASSERT_EQ(actual->Dims(), reference->Dims());
  ASSERT_EQ(actual->Dtype(), reference->Dtype());
  const auto device = actual->GetDevice();
  auto a = actual->To(Device());
  auto b = reference->To(Device());
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  ASSERT_TRUE(a.IsContiguous());
  ASSERT_TRUE(b.IsContiguous());
  const auto *bytes = static_cast<const unsigned char *>(a.DataPtr());
  EXPECT_TRUE(std::equal(bytes, bytes + a.SizeInBytes(),
                         static_cast<const unsigned char *>(b.DataPtr())));
}

void CheckRotaryCoefficientTables(Device device, DataType dtype, int64_t T) {
  constexpr int64_t B = 2, D = 8, Hq = 4, Hk = 2;
  auto freqs = PrecomputeFreqsCis(D, T, 10000.f, false, device);
  auto rows = nn::RotaryCoefficientRows(freqs);
  ASSERT_EQ(freqs->Dims(), (std::vector<int64_t>{T, D / 2, 2}));
  ASSERT_EQ(rows->Dims(), (std::vector<int64_t>{4, T, D / 2, 2}));

  auto sample = [&](const std::vector<int64_t> &dims) {
    Tensor host(dims, DataType::kFLOAT32);
    auto *data = static_cast<float *>(host.DataPtr());
    for (size_t i = 0; i < host.NumElements(); ++i)
      data[i] = static_cast<float>(1 + (i * 7) % 29) / 31;
    return std::make_shared<Tensor>(host.To(device));
  };
  auto qkv =
      std::make_shared<Tensor>(sample({B, T, Hq + 2 * Hk, D})->To(dtype));
  auto dq = sample({B, Hq, T, D})->Transpose(1, 2);
  auto dk = sample({B, Hk, T, D})->Transpose(1, 2);
  ASSERT_FALSE(dq->IsContiguous());
  ASSERT_FALSE(dk->IsContiguous());
  auto run = [&](const std::shared_ptr<Tensor> &table) {
    auto q = qkv->Slice(2, 0, Hq)->RequiresGrad();
    auto k = qkv->Slice(2, Hq, Hq + Hk)->RequiresGrad();
    const bool count_casts =
        dtype == DataType::kBFLOAT16 && table.get() == rows.get();
    StrideFeedback::Reset();
    StrideFeedback::Enable(count_casts);
    auto [out_q, out_k] = ApplyRotaryEmbedding(q, k, table, true);
    StrideFeedback::Enable(false);
    if (count_casts) {
      std::vector<std::vector<int64_t>> cast_shapes;
      for (const auto &event : StrideFeedback::Events()) {
        EXPECT_EQ(event.materialized_bytes, 0u) << event.op;
        if (event.op == "Cast") cast_shapes.push_back(event.sizes);
      }
      EXPECT_EQ(cast_shapes,
                (std::vector<std::vector<int64_t>>{q->Dims(), k->Dims()}));
    }
    out_q->Backward(dq);
    out_k->Backward(dk);
    return std::vector<std::shared_ptr<Tensor>>{out_q, out_k, q->grad(),
                                                k->grad()};
  };
  const auto reference = run(freqs);
  const auto result = run(rows);
  for (size_t i = 0; i < result.size(); ++i) {
    SCOPED_TRACE(i);
    ExpectRotaryBits(result[i], reference[i]);
  }
}

}  // namespace

TEST_P(TransformerModuleTest, RotaryCoefficientTablesMatchFrequencies) {
  REQUIRE_LAYOUT_SUPPORT(kRotaryTableKernels);
  REQUIRE_LAYOUT_SUPPORT(kRotaryKernels);
  for (int64_t t : {4, 6}) {
    SCOPED_TRACE(t);
    CheckRotaryCoefficientTables(GetDevice(), DataType::kFLOAT32, t);
  }
}

TEST_P(TransformerModuleTest, RotaryCacheOnlyExpandsRequestedPositions) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(kRotaryTableKernels);
  REQUIRE_LAYOUT_SUPPORT({"Fill", "LinearForward", "MatmulForward",
                          "AddForward", "MulForward", "MaskForward",
                          "SoftmaxForward", "TriuForward", "LayerNormForward",
                          "AddScalarForward", "TanhForward", "SubForward"});
  constexpr int64_t kHeadDim = 8;
  nn::TransformerConfig config;
  config.block_size = 256;
  config.n_head = 2;
  config.n_kv_head = 1;
  config.n_embd = kHeadDim * config.n_head;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  config.rotary_interleaved = true;
  auto chunk = std::make_shared<nn::TransformerChunk>(config, 0, 1);
  chunk->To(device);

  // Observe what Q and K actually save. Checking the logical shape alone
  // would miss a short view holding the entire 2 * block_size table alive.
  auto forward = [&](int64_t length) {
    const std::vector<int64_t> shape{4, length, kHeadDim / 2, 2};
    std::shared_ptr<Tensor> table;
    int saves = 0;
    autograd::FunctionCtx::SavedTensorHooksGuard observe(
        {[&](const std::shared_ptr<Tensor> &saved) {
           if (saved->Dims() == shape) {
             if (table) EXPECT_EQ(table->Storage(), saved->Storage());
             table = saved;
             ++saves;
           }
           return saved;
         },
         [](const std::shared_ptr<void> &state) {
           return std::static_pointer_cast<Tensor>(state);
         }});
    auto input =
        std::make_shared<Tensor>(std::vector<int64_t>{1, length, config.n_embd},
                                 DataType::kFLOAT32, device);
    input->Fill(0.25f);
    (*chunk)({input->RequiresGrad()});
    EXPECT_EQ(saves, 2);
    return table;
  };
  auto first = forward(3);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->Storage()->Size(), first->SizeInBytes());
  auto longer = forward(7);
  ASSERT_NE(longer, nullptr);
  EXPECT_EQ(longer->Storage()->Size(), longer->SizeInBytes());
  ExpectRotaryBits(longer->Slice(1, 0, 3)->Contiguous(), first->Contiguous());

  auto shorter = forward(2);
  ASSERT_NE(shorter, nullptr);
  EXPECT_EQ(shorter->Storage(), longer->Storage());
  auto buffers = chunk->Buffers();
  ASSERT_EQ(buffers.size(), 1u);
  auto &source = buffers.front();
  EXPECT_EQ(source->Dims()[0], 2 * config.block_size);
  source->Fill(0.5f);
  auto updated = forward(2);
  ASSERT_NE(updated, nullptr);
  EXPECT_NE(updated->Storage(), shorter->Storage());
  ExpectRotaryBits(updated->Contiguous(),
                   nn::RotaryCoefficientRows(source->Narrow(0, 0, 2)));
}

TEST_P(TransformerModuleTest, RotaryCacheReleasesDeviceStorageOnToCpu) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "asserts exact CUDA memory-pool accounting in MiB";
  }
  LayoutConfigGuard layout(false, false);
  autograd::NoGradGuard no_grad;
  nn::TransformerConfig config;
  config.block_size = 8192;
  config.n_head = 2;
  config.n_kv_head = 1;
  config.n_embd = 256;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  config.rotary_interleaved = true;
  auto *runtime = core::GetDeviceGuardImpl(device.type());
  auto used_mb = [&] {
    runtime->SynchronizeStream(runtime->GetStream(device));
    runtime->ResetMemPoolHighWatermarks(device);
    return runtime->GetMemPoolPeakMB(device).first;
  };
  auto check_buffer = [](const std::shared_ptr<nn::TransformerChunk> &chunk,
                         Device where) {
    const auto buffers = chunk->Buffers();
    ASSERT_EQ(buffers.size(), 1u);
    ASSERT_NE(buffers.front(), nullptr);
    EXPECT_EQ(buffers.front()->GetDevice(), where);
  };
  // Drop input and output before sampling the pool, including when a
  // zero-layer chunk returns its input directly.
  auto forward = [&](const std::shared_ptr<nn::TransformerChunk> &chunk,
                     Device where, int64_t length) {
    auto input =
        std::make_shared<Tensor>(std::vector<int64_t>{1, length, config.n_embd},
                                 DataType::kFLOAT32, where);
    input->Fill(0.25f);
    auto output = (*chunk)({input})[0];
    EXPECT_EQ(output->Dims(), input->Dims());
    EXPECT_EQ(output->GetDevice(), where);
    check_buffer(chunk, where);
  };

  const auto baseline_mb = used_mb();
  auto chunk = std::make_shared<nn::TransformerChunk>(config, 0, 1);
  chunk->To(device);
  forward(chunk, device, 4096);
  // The full frequency buffer and four rows for 4096 positions use 8 MiB each.
  EXPECT_GE(used_mb(), baseline_mb + 16);
  chunk->To(Device());
  EXPECT_EQ(used_mb(), baseline_mb);
  check_buffer(chunk, Device());
  forward(chunk, Device(), 4);
  chunk->To(device);
  forward(chunk, device, 4096);
  EXPECT_GE(used_mb(), baseline_mb + 16);
  chunk.reset();
  ASSERT_EQ(used_mb(), baseline_mb);

  // No prior To(device). The module still reports CPU after a CUDA forward.
  auto zero_layer_chunk = std::make_shared<nn::TransformerChunk>(config, 0, 0);
  forward(zero_layer_chunk, device, 4096);
  EXPECT_GE(used_mb(), baseline_mb + 16);
  zero_layer_chunk->To(Device());
  EXPECT_EQ(used_mb(), baseline_mb);
  check_buffer(zero_layer_chunk, Device());

  // Even a same-dtype To drops the derived rows. Rebuild a shorter table,
  // then switch devices through the input alone.
  forward(zero_layer_chunk, device, 4096);
  zero_layer_chunk->To(DataType::kFLOAT32);
  EXPECT_EQ(used_mb(), baseline_mb + 8);
  forward(zero_layer_chunk, device, 1024);
  EXPECT_GE(used_mb(), baseline_mb + 10);
  forward(zero_layer_chunk, Device(), 4);
  EXPECT_EQ(used_mb(), baseline_mb);
}

TEST_P(TransformerModuleTest, BF16RotaryCastsEachQKVSliceOnce) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(kRotaryTableKernels);
  REQUIRE_LAYOUT_SUPPORT(kRotaryKernels);
  REQUIRE_LAYOUT_SUPPORT({"Cast", "Fill"}, DataType::kBFLOAT16);
  for (int64_t t : {4, 6}) {
    SCOPED_TRACE(t);
    CheckRotaryCoefficientTables(GetDevice(), DataType::kBFLOAT16, t);
  }
}

TEST_P(TransformerModuleTest,
       RotaryTableRejectsAmbiguousLegacyLayoutAndMatchesFourByFour) {
  REQUIRE_LAYOUT_SUPPORT(kRotaryTableKernels);
  REQUIRE_LAYOUT_SUPPORT(kRotaryKernels);

  // At T == D / 2 == 4, both layouts have shape {4, 4, 4, 2}.
  CheckRotaryCoefficientTables(GetDevice(), DataType::kFLOAT32, 4);

  auto freqs6 = PrecomputeFreqsCis(8, 6, 10000.f, false, GetDevice());
  auto legacy_6x4 =
      nn::RotaryCoefficientRows(freqs6)->Permute({1, 2, 0, 3})->Contiguous();
  ASSERT_EQ(legacy_6x4->Dims(), (std::vector<int64_t>{6, 4, 4, 2}));
  auto qk6 = std::make_shared<Tensor>(std::vector<int64_t>{1, 6, 3, 8},
                                      DataType::kFLOAT32, GetDevice());
  qk6->Fill(1.f);
  auto q6 = qk6->Slice(2, 0, 2);
  auto k6 = qk6->Slice(2, 2, 3);
  EXPECT_THROW(ApplyRotaryEmbedding(q6, k6, legacy_6x4, true),
               std::invalid_argument);

  auto invalid = legacy_6x4->Slice(0, 0, 1);
  ASSERT_EQ(invalid->Dims(), (std::vector<int64_t>{1, 4, 4, 2}));
  EXPECT_THROW(ApplyRotaryEmbedding(q6, k6, invalid, true),
               std::invalid_argument);
}

TEST_P(TransformerModuleTest, StateDict) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.n_layer = 1;
  config.n_head = 2;
  config.n_kv_head = 2;
  config.n_embd = 32;
  config.vocab_size = 1000;
  config.position_embedding_type = nn::PositionEmbeddingType::kLearnedAbsolute;
  config.activation_type = nn::MLPType::kGELU;
  config.norm_type = nn::NormType::kLayerNorm;
  config.add_bias_linear = true;

  auto model = std::make_shared<nn::TransformerModel>(config);
  model->To(GetDevice());
  auto state_dict = model->StateDict();
  auto params = model->Parameters();
  auto buffers = model->Buffers();

  EXPECT_FALSE(state_dict.empty());
  EXPECT_GE(state_dict.size(), params.size());
}

TEST_P(TransformerModuleTest, TokenDispatcherFlattensTransposedTokens) {
  ONLY_CPU();
  nn::TransformerConfig config;
  config.moe_config = nn::MoEConfig{};
  config.moe_config->num_experts = 1;
  nn::moe::MoEAllGatherTokenDispatcher dispatcher(1, {0}, config, nullptr);
  const std::vector<float> values{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  auto tokens =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 3, 2},
                               DataType::kFLOAT32, GetDevice());
  auto hidden_states = tokens->Transpose(0, 1);
  ASSERT_FALSE(hidden_states->IsContiguous());
  auto probs = std::make_shared<Tensor>(std::vector<int64_t>{6, 1},
                                        DataType::kFLOAT32, GetDevice());
  probs->Fill(1.f);
  auto routing_map = std::make_shared<Tensor>(probs->To(DataType::kBOOL));
  auto inputs =
      dispatcher.DispatchPreprocess(hidden_states, routing_map, probs);
  auto dispatched = dispatcher.TokenDispatch(inputs[0], inputs[1]);
  auto result = dispatcher.DispatchPostprocess(dispatched[0], dispatched[1]);
  EXPECT_EQ(result.permuted_input->Dims(), (std::vector<int64_t>{6, 2}));
  test::ExpectTensorFloatEqual(result.permuted_input,
                               {1, 2, 7, 8, 3, 4, 9, 10, 5, 6, 11, 12});
}

TEST_P(TransformerModuleTest, ExpertPermutationAndGradientsMatchLegacyViews) {
  const auto device = GetDevice();
  REQUIRE_LAYOUT_SUPPORT({"Fill",
                          "Cast",
                          "AccumulateGrad",
                          "LinearForward",
                          "LinearBackwardInput",
                          "LinearBackwardWeight",
                          "LinearBackwardBias",
                          "GatherForward",
                          "GatherBackward",
                          "SwiGLUForward",
                          "SwiGLUBackward",
                          "MulForward",
                          "MulBackward",
                          "ConcatForward",
                          "ConcatBackward",
                          "SplitForward",
                          "SplitBackward",
                          "TransposeForward",
                          "TransposeBackward",
                          "RepeatInterleaveForward"});
  REQUIRE_LAYOUT_SUPPORT({"GatherForward", "GatherBackward"}, DataType::kINT64);
  nn::TransformerConfig config;
  config.n_embd = 2;
  config.ffn_type = nn::FFNType::kMoE;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.add_bias_linear = false;
  config.moe_config = nn::MoEConfig{};
  config.moe_config->num_experts = 3;
  config.moe_config->moe_ffn_hidden_size = 4;
  auto experts = std::make_shared<nn::moe::SequentialMLP>(3, config);
  int seed = 1;
  for (const auto &p : experts->Parameters()) p->Fill(seed++ / 16.f);
  experts->To(device);
  const auto tensor = [&](const std::vector<float> &v, int width) {
    return std::make_shared<Tensor>(v.data(), std::vector<int64_t>{2, width},
                                    DataType::kFLOAT32, device);
  };
  auto upstream = tensor({0.5f, 1.f, 1.f, -0.25f}, 2);
  // No active experts, just the last expert, and two nonadjacent experts.
  for (const std::vector<float> &assignments :
       {std::vector<float>{0, 0, 0, 0, 0, 0},
        {0, 0, 1, 0, 0, 1},
        {1, 0, 1, 0, 0, 1}}) {
    auto map =
        std::make_shared<Tensor>(tensor(assignments, 3)->To(DataType::kBOOL));
    auto run = [&](bool legacy) {
      for (const auto &p : experts->Parameters()) p->ZeroGrad();
      auto x = tensor({-1.f, 2.f, 1.f, 0.5f}, 2)->RequiresGrad();
      auto probs = tensor({0.25f, 0, 0.75f, 0, 0, 1}, 3)->RequiresGrad();
      LayoutConfig::SetLegacyViews(legacy);
      StrideFeedback::Enable(true);
      StrideFeedback::Reset();
      auto batch = nn::moe::Permute(x, probs, map);
      const auto &metadata = batch.metadata;
      if (!legacy) {
        EXPECT_EQ(metadata.sorted_indices->Storage(),
                  metadata.expanded_sorted_indices->Storage());
      }
      auto out = (*experts)({batch.permuted_input, metadata.tokens_per_expert,
                             batch.permuted_probs})[0];
      auto restored = nn::moe::Unpermute(out, metadata, x->Dims());
      std::map<std::string, std::shared_ptr<Tensor>> results{
          {"permuted", batch.permuted_input},
          {"probs", batch.permuted_probs},
          {"expert_output", out},
          {"restored", restored}};
      if (out->NumElements()) {
        restored->Backward(upstream);
        results["input_grad"] = x->grad();
        results["probs_grad"] = probs->grad();
        for (const auto &[name, p] : experts->NamedParameters())
          if (p->grad()) results[name] = p->grad();
      } else {
        auto host = std::make_shared<Tensor>(restored->To(Device()));
        auto *runtime = core::GetDeviceGuardImpl(device.type());
        runtime->SynchronizeStream(runtime->GetStream(device));
        test::ExpectTensorFloatEqual(host, 0.f);
      }
      if (!legacy) {
        for (const auto &event : StrideFeedback::Events()) {
          EXPECT_NE(event.op, "RepeatInterleaveForward");
          if (event.op == "GatherForward" || event.op == "GatherBackward")
            EXPECT_EQ(event.materialized_bytes, 0u);
        }
      }
      return results;
    };
    auto reference = run(true);
    auto actual = run(false);
    ASSERT_EQ(actual.size(), reference.size());
    for (const auto &[name, t] : reference) {
      SCOPED_TRACE(name);
      ASSERT_NE(t, nullptr);
      auto result = actual.at(name);
      ASSERT_NE(result, nullptr);
      ASSERT_EQ(t->Dims(), result->Dims());
      auto cpu = t->To(Device());
      auto actual_cpu = std::make_shared<Tensor>(result->To(Device()));
      auto *runtime = core::GetDeviceGuardImpl(device.type());
      runtime->SynchronizeStream(runtime->GetStream(device));
      std::vector<float> values(cpu.NumElements());
      for (size_t i = 0; i < values.size(); ++i)
        values[i] =
            static_cast<const float *>(cpu.DataPtr())[cpu.ElementOffset(i)];
      test::ExpectTensorNear(actual_cpu, values, 1e-5f);
    }
  }
}

TEST_P(TransformerModuleTest, MoELayerTop1) {
  nn::TransformerConfig config;
  config.n_embd = 32;
  config.n_head = 2;
  config.n_kv_head = 2;
  config.activation_type = nn::MLPType::kGELU;
  config.add_bias_linear = true;
  config.ffn_type = nn::FFNType::kMoE;
  config.moe_config = nn::MoEConfig{};
  config.moe_config->num_experts = 2;
  config.moe_config->router_topk = 1;
  config.moe_config->router_pre_softmax = true;
  config.moe_config->moe_ffn_hidden_size = 64;

  auto moe = std::make_shared<nn::moe::MoELayer>(config);
  moe->To(GetDevice());
  auto input =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 4, config.n_embd},
                               DataType::kFLOAT32, GetDevice());
  input->Uniform();

  auto output = (*moe)({input});
  ASSERT_EQ(output.size(), 1);
  EXPECT_EQ(output[0]->Dims(), input->Dims());
  EXPECT_FALSE(moe->Parameters().empty());
}

TEST_P(TransformerModuleTest, MoELayerTop2SwiGLU) {
  nn::TransformerConfig config;
  config.n_embd = 32;
  config.n_head = 2;
  config.n_kv_head = 2;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.add_bias_linear = false;
  config.ffn_type = nn::FFNType::kMoE;
  config.moe_config = nn::MoEConfig{};
  config.moe_config->num_experts = 4;
  config.moe_config->router_topk = 2;
  config.moe_config->moe_ffn_hidden_size = 48;

  auto moe = std::make_shared<nn::moe::MoELayer>(config);
  moe->To(GetDevice());
  auto input =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 4, config.n_embd},
                               DataType::kFLOAT32, GetDevice());
  input->Uniform();

  auto output = (*moe)({input});
  ASSERT_EQ(output.size(), 1);
  EXPECT_EQ(output[0]->Dims(), input->Dims());

  auto state = moe->StateDict();
  ASSERT_TRUE(state.contains("experts.expert_0.c_fc.weight"));
  EXPECT_FALSE(state.contains("experts.expert_0.c_fc2.weight"));
  ASSERT_TRUE(state.contains("experts.expert_0.c_proj.weight"));
  EXPECT_EQ(state.at("experts.expert_0.c_fc.weight")->Dims(),
            (std::vector<int64_t>{96, config.n_embd}));
  EXPECT_EQ(state.at("experts.expert_0.c_proj.weight")->Dims(),
            (std::vector<int64_t>{config.n_embd, 48}));
}

TEST_P(TransformerModuleTest, TopKRouterMegatronOutputs) {
  nn::TransformerConfig config;
  config.n_embd = 32;
  config.add_bias_linear = false;
  config.ffn_type = nn::FFNType::kMoE;
  config.moe_config = nn::MoEConfig{};
  config.moe_config->num_experts = 4;
  config.moe_config->router_topk = 2;

  auto router = std::make_shared<nn::moe::TopKRouter>(config);
  router->To(GetDevice());
  auto input =
      std::make_shared<Tensor>(std::vector<int64_t>{2, 4, config.n_embd},
                               DataType::kFLOAT32, GetDevice());
  input->Uniform();

  auto output = (*router)({input});
  ASSERT_EQ(output.size(), 2);
  EXPECT_EQ(output[0]->Dims(), (std::vector<int64_t>{2, 4, 4}));
  EXPECT_EQ(output[1]->Dims(), (std::vector<int64_t>{2, 4, 4}));
  EXPECT_EQ(output[0]->Dtype(), DataType::kFLOAT32);
  EXPECT_EQ(output[1]->Dtype(), DataType::kBOOL);
}

TEST_P(TransformerModuleTest, TopKTorchInterface) {
  ONLY_CPU();
  const float data[] = {1.0f, 5.0f, 2.0f, 4.0f, 3.0f, 0.0f};
  auto input = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32);

  auto largest_topk = std::make_shared<autograd::TopK>(2, 1, true, true);
  auto largest_output = largest_topk->Apply({input});
  ASSERT_EQ(largest_output.size(), 2);
  auto largest_values = largest_output[0];
  auto largest_indices = largest_output[1];
  ASSERT_EQ(largest_values->Dims(), (std::vector<int64_t>{2, 2}));
  ASSERT_EQ(largest_indices->Dims(), (std::vector<int64_t>{2, 2}));
  const auto *largest_values_ptr =
      static_cast<const float *>(largest_values->DataPtr());
  const auto *largest_indices_ptr =
      static_cast<const int64_t *>(largest_indices->DataPtr());
  EXPECT_FLOAT_EQ(largest_values_ptr[0], 5.0f);
  EXPECT_FLOAT_EQ(largest_values_ptr[1], 2.0f);
  EXPECT_FLOAT_EQ(largest_values_ptr[2], 4.0f);
  EXPECT_FLOAT_EQ(largest_values_ptr[3], 3.0f);
  EXPECT_EQ(largest_indices_ptr[0], 1);
  EXPECT_EQ(largest_indices_ptr[1], 2);
  EXPECT_EQ(largest_indices_ptr[2], 0);
  EXPECT_EQ(largest_indices_ptr[3], 1);

  auto smallest_topk = std::make_shared<autograd::TopK>(1, 0, false, true);
  auto smallest_output = smallest_topk->Apply({input});
  ASSERT_EQ(smallest_output.size(), 2);
  auto smallest_values = smallest_output[0];
  auto smallest_indices = smallest_output[1];
  ASSERT_EQ(smallest_values->Dims(), (std::vector<int64_t>{1, 3}));
  ASSERT_EQ(smallest_indices->Dims(), (std::vector<int64_t>{1, 3}));
  const auto *smallest_values_ptr =
      static_cast<const float *>(smallest_values->DataPtr());
  const auto *smallest_indices_ptr =
      static_cast<const int64_t *>(smallest_indices->DataPtr());
  EXPECT_FLOAT_EQ(smallest_values_ptr[0], 1.0f);
  EXPECT_FLOAT_EQ(smallest_values_ptr[1], 3.0f);
  EXPECT_FLOAT_EQ(smallest_values_ptr[2], 0.0f);
  EXPECT_EQ(smallest_indices_ptr[0], 0);
  EXPECT_EQ(smallest_indices_ptr[1], 1);
  EXPECT_EQ(smallest_indices_ptr[2], 1);
}

TEST_P(TransformerModuleTest, TopKRouterNormalization) {
  ONLY_CPU();
  auto make_router = [](nn::MoEConfig::RouterScoreFunction score_function,
                        bool pre_softmax) {
    nn::TransformerConfig config;
    config.n_embd = 2;
    config.add_bias_linear = false;
    config.ffn_type = nn::FFNType::kMoE;
    config.moe_config = nn::MoEConfig{};
    config.moe_config->num_experts = 3;
    config.moe_config->router_topk = 2;
    config.moe_config->router_score_function = score_function;
    config.moe_config->router_pre_softmax = pre_softmax;
    auto router = std::make_shared<nn::moe::TopKRouter>(config);
    auto weight = router->parameter(nn::moe::TopKRouter::kParamWeightName);
    auto *weight_ptr = static_cast<float *>(weight->DataPtr());
    weight_ptr[0] = 1.0f;
    weight_ptr[1] = 0.0f;
    weight_ptr[2] = 2.0f;
    weight_ptr[3] = 0.0f;
    weight_ptr[4] = 0.0f;
    weight_ptr[5] = 0.0f;
    return router;
  };

  const float input_data[] = {1.0f, 1.0f};
  auto input = std::make_shared<Tensor>(
      input_data, std::vector<int64_t>{1, 1, 2}, DataType::kFLOAT32);

  auto softmax_router =
      make_router(nn::MoEConfig::RouterScoreFunction::kSoftmax, false);
  auto softmax_output = (*softmax_router)({input});
  const auto *softmax_probs =
      static_cast<const float *>(softmax_output[0]->DataPtr());
  EXPECT_NEAR(softmax_probs[0] + softmax_probs[1] + softmax_probs[2], 1.0f,
              1e-5f);
  EXPECT_GT(softmax_probs[1], softmax_probs[0]);
  EXPECT_FLOAT_EQ(softmax_probs[2], 0.0f);

  auto sigmoid_router =
      make_router(nn::MoEConfig::RouterScoreFunction::kSigmoid, true);
  auto sigmoid_output = (*sigmoid_router)({input});
  const auto *sigmoid_probs =
      static_cast<const float *>(sigmoid_output[0]->DataPtr());
  EXPECT_NEAR(sigmoid_probs[0] + sigmoid_probs[1] + sigmoid_probs[2], 1.0f,
              1e-5f);
  EXPECT_GT(sigmoid_probs[1], sigmoid_probs[0]);
  EXPECT_FLOAT_EQ(sigmoid_probs[2], 0.0f);
}

INFINI_TRAIN_REGISTER_TEST(TransformerModuleTest);
