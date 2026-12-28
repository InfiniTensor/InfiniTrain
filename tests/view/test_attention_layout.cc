#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/attention_ultra.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/common/hook.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/lora/lora_config.h"
#include "infini_train/include/nn/lora/lora_utils.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"
#include "infini_train/include/utils/global_module_hook_registry.h"
#include "infini_train/include/view_mode.h"

#include "tests/common/test_utils.h"
#include "tests/view/view_test_utils.h"

using namespace infini_train;

namespace {
using Ptr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
using Tensors = std::vector<Ptr>;

class ScopedEnv {
 public:
  ScopedEnv(const char *name, const char *value) : name_(name) {
    if (const char *previous = std::getenv(name)) {
      previous_ = previous;
    }
    EXPECT_EQ(setenv(name, value, 1), 0);
  }

  ~ScopedEnv() {
    if (previous_) {
      setenv(name_, previous_->c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }

 private:
  const char *name_;
  std::optional<std::string> previous_;
};

Ptr Sample(const Shape &dims, Device device, int seed, float amplitude = 0.25f,
           float center = 0.f) {
  std::vector<float> values(layout::NumElements(dims));
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = center + amplitude * std::sin((i + 1) * (0.37f + seed * 0.17f));
  }
  return test::MakeTensor(values, dims, device);
}

Ptr Convert(const Ptr &x, DataType dtype) {
  return x->Dtype() == dtype ? x : std::make_shared<Tensor>(x->To(dtype));
}

void ExpectClose(const Ptr &actual, const Ptr &expected, float tolerance) {
  ASSERT_TRUE(actual);
  ASSERT_TRUE(expected);
  ASSERT_EQ(actual->Dims(), expected->Dims());
  auto a = test::HostValues(Convert(actual, DataType::kFLOAT32));
  auto b = test::HostValues(Convert(expected, DataType::kFLOAT32));
  for (size_t i = 0; i < a.size(); ++i) {
    ASSERT_NEAR(a[i], b[i], tolerance) << "flat index " << i;
  }
}

nn::TransformerConfig Llama() {
  nn::TransformerConfig config;
  config.block_size = 16;
  config.n_layer = 2;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 16;
  config.ffn_hidden_size = 32;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  config.activation_type = nn::MLPType::kSwiGLU;
  config.norm_type = nn::NormType::kRMSNorm;
  config.add_bias_linear = false;
  config.rotary_interleaved = true;
  return config;
}

void CompareChunk(const nn::TransformerConfig &config, Device device,
                  bool bf16 = false, bool expect_ultra = true,
                  int64_t batch_size = 2, int64_t seq_len = 5) {
  const float tolerance = bf16 ? 1e-2f : 1e-4f;
  SCOPED_TRACE(bf16 ? "BF16" : "FP32");
  auto chunk =
      std::make_shared<nn::TransformerChunk>(config, 0, config.n_layer);
  chunk->To(device);
  const auto parameters = chunk->NamedParameters();
  ASSERT_FALSE(parameters.empty());
  bool q_norm = false, k_norm = false, qkv_bias = false;
  int seed = 0;
  for (const auto &[name, p] : parameters) {
    const bool norm = p->Dims().size() == 1 && name.ends_with("weight");
    p->CopyFrom(Sample(p->Dims(), device, ++seed, 0.08f, norm ? 1.f : 0.f));
    q_norm |= name.ends_with("q_norm.weight");
    k_norm |= name.ends_with("k_norm.weight");
    qkv_bias |= name.ends_with("c_attn.bias");
  }
  ASSERT_EQ(q_norm, config.qk_layernorm);
  ASSERT_EQ(k_norm, config.qk_layernorm);
  ASSERT_EQ(qkv_bias, config.add_bias_linear);
  auto x =
      Sample({batch_size, seq_len, config.n_embd}, device, 11)->RequiresGrad();
  auto grad = Sample(x->Dims(), device, 12, 0.1f);
  auto run = [&](ViewMode mode) {
    ViewModeGuard guard(mode);
    Ptr out;
    {
      AutocastGuard autocast(
          AutocastContext{bf16, device.type(), DataType::kBFLOAT16});
      out = (*chunk)({x})[0];
    }
    EXPECT_FALSE(autograd::GetChunkUltraContext().active);
    EXPECT_EQ(out->grad_fn()->type() == autograd::ChunkLayoutTranspose::kType,
              mode == ViewMode::kStrided && expect_ultra);
    out->Backward(grad);
    EXPECT_FALSE(autograd::GetChunkUltraContext().active);
    return out;
  };
  auto expected = run(ViewMode::kLegacy);
  const auto dx = x->grad();
  x->ZeroGrad();
  Tensors grads;
  for (const auto &[name, p] : parameters) {
    ASSERT_TRUE(p->grad()) << name;
    grads.push_back(p->grad());
    p->ZeroGrad();
  }
  LayoutFeedback::Instance().Reset();
  auto actual = run(ViewMode::kStrided);
  if (expect_ultra) {
    EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
  }
  ExpectClose(actual, expected, tolerance);
  ExpectClose(x->grad(), dx, tolerance);
  for (size_t i = 0; i < parameters.size(); ++i) {
    SCOPED_TRACE(parameters[i].first);
    ExpectClose(parameters[i].second->grad(), grads[i], tolerance);
  }
}
}  // namespace

class AttentionLayoutTest : public test::InfiniTrainTest {
 protected:
  void SetUp() override {
    if (!Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
      GTEST_SKIP() << "No Gemm kernel registered on this device";
    }
    if (!autograd::IsPathAUltraEnabled()) {
      GTEST_SKIP() << "Path A-Ultra disabled by environment";
    }
  }
  ViewModeGuard guard_{ViewMode::kStrided};
};

TEST_P(AttentionLayoutTest, SplitQKVLinearMatchesPackedLinearForwardBackward) {
  auto device = GetDevice();
  for (bool bias : {false, true}) {
    const int64_t h = bias ? 3 : 4, g = bias ? 3 : 2;
    const int64_t c = h * 4, total = (h + 2 * g) * 4;
    // Exercise both the full accumulation and missing Q/V gradients.
    for (bool only_key : {false, true}) {
      Tensors inputs{Sample({5, 2, c}, device, 1)->RequiresGrad(),
                     Sample({total, c}, device, 2)->RequiresGrad()};
      if (bias) {
        inputs.push_back(Sample({total}, device, 3)->RequiresGrad());
      }
      Tensors reference;
      for (auto &p : inputs) {
        reference.push_back(p->Detach()->RequiresGrad());
      }
      auto split =
          std::make_shared<autograd::SplitQKVLinear>(h, g, 4)->Apply(inputs);
      ASSERT_EQ(split.size(), 3);
      Tensors slices;
      {
        ViewModeGuard legacy(ViewMode::kLegacy);
        auto packed = std::make_shared<autograd::Linear>()->Apply(reference)[0];
        int64_t start = 0;
        for (auto heads : {h, g, g}) {
          slices.push_back(packed->Slice(2, start, start + heads * 4)
                               ->View({5, 2, heads, 4}));
          start += heads * 4;
        }
      }
      for (int s = 0; s < 3; ++s) {
        EXPECT_TRUE(split[s]->IsContiguous());
        ExpectClose(split[s], slices[s], 1e-5f);
      }
      auto join = [&](const Tensors &parts) {
        return only_key ? parts[1] : nn::function::Concat(parts, 2);
      };
      auto y = join(split);
      auto dy = Sample(y->Dims(), device, 4);
      y->Backward(dy);
      {
        ViewModeGuard legacy(ViewMode::kLegacy);
        join(slices)->Backward(dy);
      }
      for (size_t i = 0; i < inputs.size(); ++i) {
        ExpectClose(inputs[i]->grad(), reference[i]->grad(), 1e-4f);
      }
    }
  }
}

TEST_P(AttentionLayoutTest,
       BatchedTRoPEMatchesReferenceInterleavedAndHalfSplit) {
  const auto device = GetDevice();
  for (int64_t t : {1, 5}) {
    for (bool interleaved : {true, false}) {
      auto freqs = PrecomputeFreqsCis(8, t, 10000.f, false, device);
      auto [rf, rb] = autograd::GetOrBuildRoPEMatrices(
          freqs, t, 8, 10000.f, false, interleaved, device);
      for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const auto tolerance = dtype == DataType::kFLOAT32 ? 1e-5f : 1e-2f;
        auto q =
            Convert(Sample({t, 2, 4, 8}, device, 1), dtype)->RequiresGrad();
        auto k =
            Convert(Sample({t, 2, 2, 8}, device, 2), dtype)->RequiresGrad();
        auto result =
            std::make_shared<autograd::BatchedTRoPE>(rf, rb)->Apply({q, k});
        ASSERT_EQ(result[0]->Dtype(), dtype);
        ASSERT_EQ(result[1]->Dtype(), dtype);
        auto grad = Convert(Sample({t, 2, 6, 8}, device, 3), dtype);
        nn::function::Concat(result, 2)->Backward(grad);
        ViewModeGuard legacy(ViewMode::kLegacy);
        auto ref_q = Convert(q->Detach(), DataType::kFLOAT32)->RequiresGrad();
        auto ref_k = Convert(k->Detach(), DataType::kFLOAT32)->RequiresGrad();
        auto [rq, rk] = ApplyRotaryEmbedding(
            ref_q->Transpose(0, 1), ref_k->Transpose(0, 1), freqs, interleaved);
        rq = rq->Transpose(0, 1);
        rk = rk->Transpose(0, 1);
        ExpectClose(result[0], rq, tolerance);
        ExpectClose(result[1], rk, tolerance);
        nn::function::Concat({rq, rk}, 2)
            ->Backward(Convert(grad, DataType::kFLOAT32));
        ExpectClose(q->grad(), ref_q->grad(), tolerance);
        ExpectClose(k->grad(), ref_k->grad(), tolerance);
      }
    }
  }
}

TEST_P(AttentionLayoutTest, SplitQKVLinearReducesBiasBeforeBf16Rounding) {
  const auto device = GetDevice();
  auto linear = std::make_shared<autograd::SplitQKVLinear>(1, 1, 2);
  auto x = Convert(Sample({3, 1, 2}, device, 1), DataType::kBFLOAT16);
  auto w = Convert(Sample({6, 2}, device, 2), DataType::kBFLOAT16);
  auto b = Convert(Sample({6}, device, 3), DataType::kBFLOAT16);
  linear->Apply({x->RequiresGrad(), w, b->RequiresGrad()});
  // The second column loses its unit residual if 257 is rounded to BF16.
  auto dy =
      test::MakeTensor({256, 257, 1, 0, -256, -256}, {3, 1, 1, 2}, device);
  const auto grads = linear->Backward({dy, nullptr, dy});
  ASSERT_TRUE(grads[2]);
  EXPECT_EQ(grads[2]->Dtype(), DataType::kFLOAT32);
  test::ExpectValues(grads[2], {1, 1, 0, 0, 1, 1});
}

TEST_P(AttentionLayoutTest, BiasReductionWritesOnlyItsDestinationView) {
  const auto device = GetDevice();
  if (device.type() != Device::DeviceType::kCUDA) {
    GTEST_SKIP() << "Direct bias reduction requires CUDA";
  }
  auto &dispatcher = Dispatcher::Instance();
  ASSERT_TRUE(dispatcher.HasKernel({device.type(), "LinearBackwardBiasOut"}));
  constexpr int64_t c = 37;
  for (int64_t rows : {0, 3, 1025}) {
    SCOPED_TRACE(rows);
    auto data = test::Iota(rows * c);
    for (auto &v : data) {
      v = std::sin(.037f * v);
    }
    auto dy = test::MakeTensor(data, {rows, c}, device);
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      auto input = Convert(dy, dtype);
      auto expected =
          test::HostValues(autograd::linear::BackwardBias(input, c));
      const auto input_version = input->Version();
      for (int64_t stride : {1, 2}) {
        auto values = std::vector<float>(stride * c + 2, -7.f);
        auto base = test::MakeTensor(values, {stride * c + 2}, device);
        auto dst = base->Slice(0, 1, 1 + stride * c, stride);
        const auto version = base->Version();
        dispatcher.Call<void>({device.type(), "LinearBackwardBiasOut"}, input,
                              dst);
        EXPECT_EQ(input->Version(), input_version);
        EXPECT_EQ(base->Version(), version + 1);
        for (int64_t j = 0; j < c; ++j) {
          values[1 + j * stride] = expected[j];
        }
        EXPECT_EQ(test::HostValues(base), values);
      }
    }
  }

  // A direct caller can provide overlapping read and write views. The
  // writable contract must stage the original gradient before reduction.
  auto base = test::MakeTensor(test::Iota(9), {9}, device);
  auto src = base->View({3, 3});
  auto dst = base->Narrow(0, 2, 3);
  dispatcher.Call<void>({device.type(), "LinearBackwardBiasOut"}, src, dst);
  test::ExpectValues(base, {0, 1, 9, 12, 15, 5, 6, 7, 8});
}

TEST_P(AttentionLayoutTest, FastRoPEUsesAdjointOfRoundedCoefficients) {
  const auto device = GetDevice();
  auto freqs = test::MakeTensor({0.6f, 0.8f}, {1, 1, 2}, device);
  auto [rf, rb] = autograd::GetOrBuildRoPEMatrices(freqs, 1, 2, 10000.f, false,
                                                   true, device);
  auto rope = std::make_shared<autograd::BatchedTRoPE>(rf, rb);
  // A basis vector makes the forward product exact in BF16. Inspect the
  // FP32 adjoint before leaf gradient accumulation rounds it again.
  auto x = Convert(test::MakeTensor({1, 0}, {1, 1, 1, 2}, device),
                   DataType::kBFLOAT16)
               ->RequiresGrad();
  Tensors y;
  {
    ScopedEnv fast("INFINITRAIN_ROPE_FP32", "0");
    y = rope->Apply({x, x});
  }
  auto dy = test::MakeTensor({1, 1}, x->Dims(), device);
  auto dx = rope->Backward({dy, nullptr});
  const auto rx = test::HostValues(Convert(y[0], DataType::kFLOAT32));
  const auto adjoint = test::HostValues(dx[0]);
  EXPECT_FLOAT_EQ(adjoint[0], rx[0] + rx[1]);
  EXPECT_FLOAT_EQ(adjoint[1], rx[0] - rx[1]);
  EXPECT_FALSE(dx[1]);
}

TEST_P(AttentionLayoutTest,
       InterleavedGqaAttentionMatchesLegacyLlamaForwardBackward) {
  CompareChunk(Llama(), GetDevice());
  CompareChunk(Llama(), GetDevice(), true);
}

TEST_P(AttentionLayoutTest, PathAUltraPreservesQwen3QKNorm) {
  auto config = Llama();
  config.n_layer = 1;
  config.qk_layernorm = true;
  config.rotary_interleaved = false;
  CompareChunk(config, GetDevice());
  CompareChunk(config, GetDevice(), true);
}

TEST_P(AttentionLayoutTest, PathAUltraMatchesLegacyGPT2WithBias) {
  nn::TransformerConfig config;
  config.n_layer = 2;
  config.n_head = config.n_kv_head = 3;
  config.n_embd = 12;
  config.block_size = 16;
  config.position_embedding_type = nn::PositionEmbeddingType::kLearnedAbsolute;
  config.add_bias_linear = true;
  config.norm_type = nn::NormType::kLayerNorm;
  config.activation_type = nn::MLPType::kGELU;
  CompareChunk(config, GetDevice());
  // Small-batch biased BF16 MHA (B * T <= 512) intentionally falls back to the
  // standard strided path for exact BF16 parity; larger batches use Ultra.
  CompareChunk(config, GetDevice(), /*bf16=*/true, /*expect_ultra=*/false);
  CompareChunk(config, GetDevice(), /*bf16=*/true, /*expect_ultra=*/true,
               /*batch_size=*/36, /*seq_len=*/16);
}

TEST_P(AttentionLayoutTest, PathAUltraWorksWithActivationRecompute) {
  using Method = nn::ActivationRecomputeMethod;
  for (auto method : {Method::kNone, Method::kUniform, Method::kBlock}) {
    auto config = Llama();
    config.recompute_granularity = nn::ActivationRecomputeGranularity::kFull;
    config.recompute_method = method;
    config.recompute_num_layers = method == Method::kUniform ? 2 : 1;
    CompareChunk(config, GetDevice());
  }
}

TEST_P(AttentionLayoutTest, StridedMatmulZeroCopyViaGemm) {
  auto device = GetDevice();
  for (bool transpose_a : {false, true}) {
    auto a = Sample(transpose_a ? Shape{2, 4, 5} : Shape{2, 5, 4}, device, 1)
                 ->RequiresGrad();
    auto b = Sample({2, 3, 4}, device, 2)->RequiresGrad();
    auto grad = Sample({2, 5, 3}, device, 3);
    auto run = [&] {
      auto x = transpose_a ? a->Transpose(-2, -1) : a;
      auto result = x->Matmul(b->Transpose(-2, -1));
      result->Backward(grad);
      return result;
    };
    Ptr expected;
    {
      ViewModeGuard legacy(ViewMode::kLegacy);
      expected = run();
    }
    auto da = a->grad(), db = b->grad();
    a->ZeroGrad();
    b->ZeroGrad();
    LayoutFeedback::Instance().Reset();
    auto actual = run();
    EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
    ExpectClose(actual, expected, 1e-5f);
    ExpectClose(a->grad(), da, 1e-5f);
    ExpectClose(b->grad(), db, 1e-5f);
  }
}

INFINI_TRAIN_REGISTER_TEST(AttentionLayoutTest);

class ChunkLayoutTest : public test::InfiniTrainTest {};

TEST_P(ChunkLayoutTest, PackedLoRAKeepsBothGradientsAndProjectionHooks) {
  ScopedEnv enabled("INFINITRAIN_PATH_A_ULTRA", "1");
  ViewModeGuard strided(ViewMode::kStrided);
  const auto device = GetDevice();
  auto config = Llama();
  config.n_layer = 1;
  auto chunk = std::make_shared<nn::TransformerChunk>(config, 0, 1);
  chunk->To(device);
  int seed = 0;
  for (const auto &[name, p] : chunk->NamedParameters()) {
    const bool norm = p->Dims().size() == 1 && name.ends_with("weight");
    p->CopyFrom(Sample(p->Dims(), device, ++seed, 0.08f, norm ? 1.f : 0.f));
  }
  const nn::lora::LoRAConfig adapter{4, 6.f, 0.f, {"c_attn"}};
  auto model = nn::lora::GetLoRAModel(chunk, adapter);
  auto params = nn::lora::GetLoRAParameters(model);
  ASSERT_EQ(params.size(), 2U);
  for (auto &p : params) {
    p->CopyFrom(Sample(p->Dims(), device, ++seed, 0.16f));
  }
  auto x = Sample({2, 5, config.n_embd}, device, 11)->RequiresGrad();
  auto gradient = Sample(x->Dims(), device, 12, 0.1f);
  auto run = [&](const char *option, bool packed) {
    ScopedEnv setting("INFINITRAIN_PACKED_LORA", option);
    auto result = (*model)({x})[0];
    EXPECT_EQ(
        result->grad_fn()->type() == autograd::ChunkLayoutTranspose::kType,
        packed);
    result->Backward(gradient);
    return result;
  };
  const auto baseline = run("0", false);
  params.push_back(x);
  Tensors gradients;
  for (auto &p : params) {
    ASSERT_TRUE(p->grad());
    gradients.push_back(p->grad());
    float magnitude = 0;
    for (float value : test::HostValues(p->grad())) {
      magnitude += std::abs(value);
    }
    EXPECT_GT(magnitude, 0.f);
    p->ZeroGrad();
  }
  const bool gemm = Dispatcher::Instance().HasKernel({device.type(), "Gemm"});
  const auto output = run("1", gemm);
  ExpectClose(output, baseline, 1e-4f);
  for (size_t i = 0; i < params.size(); ++i) {
    ExpectClose(params[i]->grad(), gradients[i], 1e-4f);
    params[i]->ZeroGrad();
  }
  auto projection =
      chunk->mutable_module(nn::TransformerChunk::kHLayerName)
          ->mutable_module("0")
          ->mutable_module(nn::TransformerLayer::kAttnLayerName)
          ->mutable_module(nn::CausalSelfAttention::kCAttnLayerName);
  int calls = 0;
  auto hook = projection->RegisterForwardPreHook(
      [&](nn::Module *, const Tensors &inputs) {
        ++calls;
        EXPECT_FALSE(autograd::GetChunkUltraContext().active);
        EXPECT_EQ(inputs[0]->Dims(), x->Dims());
      });
  ExpectClose(run("1", false), baseline, 1e-4f);
  EXPECT_EQ(calls, 1);
}

TEST_P(ChunkLayoutTest, RestoresContextAndMaterializesTranspose) {
  ViewModeGuard strided(ViewMode::kStrided);
  auto device = GetDevice();
  auto x = test::MakeTensor(test::Iota(6), {2, 3, 1}, device)->RequiresGrad();
  auto y = std::make_shared<autograd::ChunkLayoutTranspose>()->Apply({x})[0];
  EXPECT_TRUE(y->IsContiguous());
  EXPECT_FALSE(y->SharesStorage(*x));
  EXPECT_EQ(y->Dims(), (Shape{3, 2, 1}));
  test::ExpectValues(y, {0, 3, 1, 4, 2, 5});
  y->Backward(test::MakeTensor(test::Iota(6), y->Dims(), device));
  test::ExpectValues(x->grad(), {0, 2, 4, 1, 3, 5});
  EXPECT_FALSE(autograd::GetChunkUltraContext().active);
  {
    autograd::ChunkUltraContext context;
    context.active = true;
    context.seq_len = 3;
    autograd::ChunkUltraContextGuard outer(context);
    {
      autograd::ChunkUltraContextGuard inner(autograd::ChunkUltraContext{});
      EXPECT_FALSE(autograd::GetChunkUltraContext().active);
    }
    EXPECT_EQ(autograd::GetChunkUltraContext().seq_len, 3);
  }
  EXPECT_FALSE(autograd::GetChunkUltraContext().active);
}

TEST_P(ChunkLayoutTest, CacheUsesOnlyRequestedPrefixAndEvictsOldest) {
  auto device = GetDevice();
  auto mask = autograd::GetOrBuildCausalMask(3, device);
  EXPECT_EQ(mask->Dims(), (Shape{1, 1, 3, 3}));
  test::ExpectValues(mask, {0, 1, 1, 0, 0, 1, 0, 0, 0});
  auto ones = autograd::GetOrBuildOnesVector(4, DataType::kFLOAT32, device);
  EXPECT_EQ(ones->Dims(), (Shape{4}));
  test::ExpectValues(ones, {1, 1, 1, 1});
  auto freqs = test::MakeTensor({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2}, device);
  for (bool interleaved : {true, false}) {
    auto build = [&](float theta) {
      return autograd::GetOrBuildRoPEMatrices(freqs, 1, 4, theta, false,
                                              interleaved, device);
    };
    auto [rf, rb] = build(12345.f);
    EXPECT_EQ(rf->Dims(), (Shape{1, 4, 4}));
    EXPECT_EQ(rb->Dtype(), DataType::kBFLOAT16);
    auto [rf_hit, rb_hit] = build(12345.f);
    EXPECT_EQ(rf->GetStorage(), rf_hit->GetStorage());
    EXPECT_EQ(rb->GetStorage(), rb_hit->GetStorage());
    EXPECT_NE(rf.get(), rf_hit.get());
    EXPECT_NE(rb.get(), rb_hit.get());
    if (interleaved) {
      test::ExpectValues(rf,
                         {1, 2, 0, 0, -2, 1, 0, 0, 0, 0, 3, 4, 0, 0, -4, 3});
    } else {
      test::ExpectValues(rf,
                         {1, 0, 2, 0, 0, 3, 0, 4, -2, 0, 1, 0, 0, -4, 0, 3});
    }
    ExpectClose(rb, rf, 0.f);
    for (int i = 1; i <= 9; ++i) {
      (void)build(12345.f + static_cast<float>(i));
    }
    EXPECT_NE(rf->GetStorage(), build(12345.f).first->GetStorage());
  }
}

TEST_P(ChunkLayoutTest, Qwen3StridedFallbackMatchesLegacy) {
  ScopedEnv fallback("INFINITRAIN_PATH_A_ULTRA", "0");
  auto config = Llama();
  config.n_layer = 1;
  config.qk_layernorm = true;
  config.rotary_interleaved = false;
  CompareChunk(config, GetDevice(), /*bf16=*/false, /*expect_ultra=*/false);
}

TEST_P(ChunkLayoutTest, ProjectionHooksRunWithUltraEnabled) {
  ScopedEnv enabled("INFINITRAIN_PATH_A_ULTRA", "1");
  ViewModeGuard strided(ViewMode::kStrided);
  auto config = Llama();
  auto chunk = std::make_shared<nn::TransformerChunk>(config, 0, 1);
  chunk->To(GetDevice());
  auto projection =
      chunk->mutable_module(nn::TransformerChunk::kHLayerName)
          ->mutable_module("0")
          ->mutable_module(nn::TransformerLayer::kAttnLayerName)
          ->mutable_module(nn::CausalSelfAttention::kCAttnLayerName);
  int calls = 0;
  auto hook = projection->RegisterForwardPreHook(
      [&](nn::Module *, const Tensors &inputs) {
        ++calls;
        EXPECT_FALSE(autograd::GetChunkUltraContext().active);
        EXPECT_EQ(inputs[0]->Dims(), (Shape{2, 5, config.n_embd}));
      });
  auto x = Sample({2, 5, config.n_embd}, GetDevice(), 1)->RequiresGrad();
  auto y = (*chunk)({x})[0];
  EXPECT_NE(y->grad_fn()->type(), autograd::ChunkLayoutTranspose::kType);
  EXPECT_EQ(calls, 1);
}

TEST_P(ChunkLayoutTest, LocalHooksPreserveBatchMajorInputsAndOutputs) {
  ViewModeGuard strided(ViewMode::kStrided);
  const auto config = Llama();
  const auto device = GetDevice();
  auto chunk = std::make_shared<nn::TransformerChunk>(config, 0, 1);
  chunk->To(device);
  int seed = 0;
  for (const auto &p : chunk->Parameters()) {
    p->CopyFrom(Sample(p->Dims(), device, ++seed, 0.08f, 0.1f));
  }
  auto x = Sample({2, 5, config.n_embd}, device, 29)->RequiresGrad();
  auto layer = chunk->mutable_module(nn::TransformerChunk::kHLayerName)
                   ->mutable_module("0");
  auto norm = layer->mutable_module(nn::TransformerLayer::kLn1LayerName);
  auto run = [&](const char *flag) {
    ScopedEnv setting("INFINITRAIN_PATH_A_ULTRA", flag);
    return (*chunk)({x})[0];
  };
  for (const auto &target : {layer, norm}) {
    SCOPED_TRACE(target->type());
    Tensors inputs;
    Tensors outputs;
    auto pre =
        target->RegisterForwardPreHook([&](nn::Module *, const Tensors &args) {
          EXPECT_FALSE(autograd::GetChunkUltraContext().active);
          inputs.push_back(args.at(0));
        });
    auto post = target->RegisterForwardPostHook(
        [&](nn::Module *, const Tensors &, const Tensors &results) {
          EXPECT_FALSE(autograd::GetChunkUltraContext().active);
          outputs.push_back(results.at(0));
        });
    ASSERT_TRUE(layer->HasHooksInSubtree());
    auto reference = run("0");
    ExpectClose(run("1"), reference, 1e-5f);
    ASSERT_EQ(inputs.size(), 2U);
    ASSERT_EQ(outputs.size(), 2U);
    for (const auto &input : inputs) {
      ExpectClose(input, x, 0.f);
    }
    EXPECT_EQ(outputs[0]->Dims(), x->Dims());
    ExpectClose(outputs[1], outputs[0], 1e-5f);
    post->Remove();
    ASSERT_TRUE(layer->HasHooksInSubtree());
    ExpectClose(run("1"), reference, 1e-5f);
    ASSERT_EQ(inputs.size(), 3U);
    ExpectClose(inputs.back(), x, 0.f);
    pre->Remove();
    EXPECT_FALSE(layer->HasHooksInSubtree());
    auto restored = run("1");
    EXPECT_EQ(
        restored->grad_fn()->type() == autograd::ChunkLayoutTranspose::kType,
        Dispatcher::Instance().HasKernel({device.type(), "Gemm"}));
    EXPECT_EQ(inputs.size(), 3U);
    EXPECT_EQ(outputs.size(), 2U);
  }
}

TEST_P(ChunkLayoutTest, RoPECacheTracksStorageOffsetAndVersion) {
  ViewModeGuard strided(ViewMode::kStrided);
  const auto device = GetDevice();
  auto build = [&](const Ptr &freqs) {
    return autograd::GetOrBuildRoPEMatrices(freqs, 1, 2, 10000.f, false, true,
                                            device)
        .first;
  };
  auto table = test::MakeTensor({1, 0, 0, 1}, {2, 1, 2}, device);
  auto first = build(table);
  auto second = build(table->Detach());
  EXPECT_EQ(first->GetStorage(), second->GetStorage());
  EXPECT_TRUE(first->IsReadOnly());
  test::ExpectValues(first, {1, 0, 0, 1});
  test::ExpectValues(build(table->Narrow(0, 1, 1)), {0, 1, -1, 0});
  auto other = test::MakeTensor({-1, 0}, {1, 1, 2}, device);
  test::ExpectValues(build(other), {-1, 0, 0, -1});
  table->Narrow(0, 0, 1)->CopyFrom(other);
  auto updated = build(table);
  test::ExpectValues(updated, {-1, 0, 0, -1});
  if (Dispatcher::Instance().HasKernel({device.type(), "Gemm"})) {
    auto x = test::MakeTensor({3, 4}, {1, 1, 1, 2}, device);
    auto rope = std::make_shared<autograd::BatchedTRoPE>(updated, nullptr);
    test::ExpectValues(rope->Apply({x, x})[0], {-3, -4});
  }
  if (device.IsCPU()) {
    // Cached RoPE matrices are immutable even under NoGradGuard.
    auto bad_fill = [&] {
      autograd::NoGradGuard ng;
      first->Fill(0.f);
    };
    EXPECT_DEATH(bad_fill(), "read-only");
    auto bad_rebind = [&] {
      autograd::NoGradGuard ng;
      first->SetData(*test::MakeTensor({0, 0, 0, 0}, {1, 2, 2}, device), 0,
                     false);
    };
    EXPECT_DEATH(bad_rebind(), "read-only");
  }
}

TEST_P(ChunkLayoutTest, BatchedTRoPERejectsMutatedAndReboundCustomMatrices) {
  if (!Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
    GTEST_SKIP() << "Device does not provide Gemm";
  }
  ViewModeGuard strided(ViewMode::kStrided);
  const auto device = GetDevice();
  for (bool fast_bf16 : {false, true}) {
    for (bool rebind : {false, true}) {
      SCOPED_TRACE(fast_bf16);
      SCOPED_TRACE(rebind);
      ScopedEnv rope_env("INFINITRAIN_ROPE_FP32", fast_bf16 ? "0" : "1");
      auto r_f32 = test::MakeTensor({1, 0, 0, 1}, {1, 2, 2}, device);
      auto r_bf16 = Convert(r_f32, DataType::kBFLOAT16);
      auto q_base = test::MakeTensor({2, 3}, {1, 1, 1, 2}, device);
      auto q = (fast_bf16 ? Convert(q_base, DataType::kBFLOAT16) : q_base)
                   ->RequiresGrad();
      auto k = q->Detach()->RequiresGrad();
      auto outs = std::make_shared<autograd::BatchedTRoPE>(r_f32, r_bf16)
                      ->Apply({q, k});
      auto &target_rot = fast_bf16 ? r_bf16 : r_f32;
      {
        autograd::NoGradGuard ng;
        if (rebind) {
          auto replacement = test::MakeTensor({0, 1, -1, 0}, {1, 2, 2}, device);
          if (fast_bf16) {
            replacement = Convert(replacement, DataType::kBFLOAT16);
          }
          target_rot->SetData(*replacement, 0, false);
        } else {
          target_rot->Fill(0.f);
        }
      }
      auto dy = test::MakeTensor({1, 1}, {1, 1, 1, 2}, device);
      if (fast_bf16) {
        dy = Convert(dy, DataType::kBFLOAT16);
      }
      EXPECT_DEATH(outs[0]->Backward(dy), "modified by an inplace operation");
    }
  }
}

TEST_P(ChunkLayoutTest, GlobalHooksDisableChunkUltraAndRestoreWhenRemoved) {
  if (!Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
    GTEST_SKIP() << "Device does not provide Gemm";
  }
  ViewModeGuard strided(ViewMode::kStrided);
  const auto config = Llama();
  auto chunk = std::make_shared<nn::TransformerChunk>(config, 0, 1);
  chunk->To(GetDevice());
  int global_calls = 0;
  auto handle =
      utils::GlobalModuleHookRegistry::Instance().RegisterModuleForwardHook(
          [&](nn::Module *, const Tensors &inputs, const Tensors &) {
            ++global_calls;
            EXPECT_FALSE(autograd::GetChunkUltraContext().active);
          });
  auto x = Sample({2, 5, config.n_embd}, GetDevice(), 1)->RequiresGrad();
  auto y = (*chunk)({x})[0];
  EXPECT_NE(y->grad_fn()->type(), autograd::ChunkLayoutTranspose::kType);
  EXPECT_GT(global_calls, 0);
  handle->Remove();
  auto y2 = (*chunk)({x})[0];
  EXPECT_EQ(y2->grad_fn()->type(), autograd::ChunkLayoutTranspose::kType);
}

TEST_P(ChunkLayoutTest, RoPECacheValidatesFrequencyTableBeforeLookup) {
  ONLY_CPU();
  auto freqs = test::MakeTensor({1, 0}, {1, 1, 2}, GetDevice());
  auto build = [&](const Ptr &table) {
    return autograd::GetOrBuildRoPEMatrices(table, 1, 2, 10000.f, false, true,
                                            GetDevice());
  };
  ASSERT_TRUE(build(freqs).first);
  EXPECT_DEATH(build(nullptr), "freqs_cis");
  EXPECT_DEATH(build(freqs->View({1, 2})), "Dims");
  EXPECT_DEATH(build(Convert(freqs, DataType::kBFLOAT16)), "FLOAT32");
}

TEST_P(ChunkLayoutTest, FallsBackWhenGemmIsUnavailable) {
  if (Dispatcher::Instance().HasKernel({GetDevice().type(), "Gemm"})) {
    GTEST_SKIP() << "Device provides Gemm";
  }
  CompareChunk(Llama(), GetDevice(), false, false);
}

TEST_P(ChunkLayoutTest, FrequencyInitializationMatchesLegacyWithoutPacking) {
  auto device = GetDevice();
  ViewModeGuard legacy(ViewMode::kLegacy);
  EXPECT_FALSE(autograd::IsPathAUltraEnabled());
  auto expected = PrecomputeFreqsCis(8, 10, 10000.f, false, device);
  ViewModeGuard strided(ViewMode::kStrided);
  autograd::ChunkUltraContext context;
  context.active = true;
  autograd::ChunkUltraContextGuard guard(context);
  LayoutFeedback::Instance().Reset();
  auto actual = PrecomputeFreqsCis(8, 10, 10000.f, false, device);
  EXPECT_EQ(LayoutFeedback::Instance().TotalCount(), 0);
  ExpectClose(actual, expected, 0.f);
}

TEST_P(ChunkLayoutTest, BiasSlicesRespectBaseStorageOffsets) {
  auto device = GetDevice();
  ViewModeGuard strided(ViewMode::kStrided);
  auto x = Sample({5, 2, 12}, device, 1);
  auto weight = Sample({38, 12}, device, 2)->Narrow(0, 2, 36);
  auto bias = Sample({37}, device, 3)->Narrow(0, 1, 36);
  auto parts = std::make_shared<autograd::SplitQKVLinear>(3, 3, 4)->Apply(
      {x, weight, bias});
  auto packed = autograd::linear::Forward(x, weight, true, bias);
  for (int s = 0; s < 3; ++s) {
    EXPECT_TRUE(parts[s]->IsContiguous());
    ExpectClose(parts[s]->View({5, 2, 12}), packed->Narrow(2, s * 12, 12),
                1e-5f);
  }
}

TEST_P(ChunkLayoutTest, FusedBatchedTRoPEMatchesReferenceAndChecksVersion) {
  const auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "Gemm"}) &&
      !Dispatcher::Instance().HasKernel(
          {device.type(), "BatchedTRoPEForward"})) {
    GTEST_SKIP() << "Device provides neither Gemm nor BatchedTRoPEForward";
  }
  ViewModeGuard strided(ViewMode::kStrided);
  const int64_t B = 2, T = 5, H = 4, KV = 2, D = 8;
  auto freqs_full = PrecomputeFreqsCis(D, 16, 10000.f, false, device);
  auto freqs_ref = freqs_full->Slice(0, 0, T, 1);

  std::vector<DataType> dtypes{DataType::kFLOAT32};
  if (!device.IsCPU()) {
    dtypes.push_back(DataType::kBFLOAT16);
  }
  for (bool interleaved : {true, false}) {
    auto [r_f32, r_bf16] = autograd::GetOrBuildRoPEMatrices(
        freqs_full, T, D, 10000.f, false, interleaved, device);
    for (DataType dt : dtypes) {
      SCOPED_TRACE(interleaved);
      SCOPED_TRACE(static_cast<int>(dt));
      const float tol = dt == DataType::kBFLOAT16 ? 2e-2f : 1e-5f;

      auto q_bt = Convert(Sample({B, T, H, D}, device, 11), dt);
      auto k_bt = Convert(Sample({B, T, KV, D}, device, 13), dt);
      auto dq_bt = Convert(Sample({B, T, H, D}, device, 17), dt);
      auto dk_bt = Convert(Sample({B, T, KV, D}, device, 19), dt);

      auto q_ref = q_bt->Detach()->RequiresGrad();
      auto k_ref = k_bt->Detach()->RequiresGrad();
      auto [qr_ref, kr_ref] =
          ApplyRotaryEmbedding(q_ref, k_ref, freqs_ref, interleaved);
      auto loss_ref = (qr_ref * dq_bt)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) +
                      (kr_ref * dk_bt)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1);
      loss_ref->Backward();

      auto q_tb = q_bt->Transpose(0, 1)->Contiguous()->Detach()->RequiresGrad();
      auto k_tb = k_bt->Transpose(0, 1)->Contiguous()->Detach()->RequiresGrad();
      auto outs = std::make_shared<autograd::BatchedTRoPE>(
                      r_f32, r_bf16, freqs_full, interleaved)
                      ->Apply({q_tb, k_tb});
      ExpectClose(outs[0]->Transpose(0, 1)->Contiguous(), qr_ref, tol);
      ExpectClose(outs[1]->Transpose(0, 1)->Contiguous(), kr_ref, tol);

      auto dq_tb = dq_bt->Transpose(0, 1)->Contiguous();
      auto dk_tb = dk_bt->Transpose(0, 1)->Contiguous();
      auto loss_fused = (outs[0] * dq_tb)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) +
                        (outs[1] * dk_tb)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1);
      loss_fused->Backward();
      ExpectClose(q_tb->grad()->Transpose(0, 1)->Contiguous(), q_ref->grad(),
                  tol);
      ExpectClose(k_tb->grad()->Transpose(0, 1)->Contiguous(), k_ref->grad(),
                  tol);
    }
  }

  // Verify freqs_cis mutation between forward and backward is rejected when
  // fused BatchedTRoPE is active.
  if (Dispatcher::Instance().HasKernel(
          {device.type(), "BatchedTRoPEForward"})) {
    auto freqs_mut = PrecomputeFreqsCis(D, 8, 10000.f, false, device);
    auto q = Sample({T, B, H, D}, device, 23)->RequiresGrad();
    auto k = Sample({T, B, KV, D}, device, 29)->RequiresGrad();
    auto outs = std::make_shared<autograd::BatchedTRoPE>(nullptr, nullptr,
                                                         freqs_mut, true)
                    ->Apply({q, k});
    {
      autograd::NoGradGuard ng;
      freqs_mut->Fill(0.f);
    }
    auto dy = Sample({T, B, H, D}, device, 31);
    EXPECT_DEATH(outs[0]->Backward(dy), "modified by an inplace operation");
  }
}

TEST_P(ChunkLayoutTest, CachedPositionIdsAndGqaBf16PrecisionParity) {
  const Device device = GetDevice();

  // 1. TransformerFirstStage cached position IDs: exact parity across varying
  //    sequence lengths and zero extra keys in Buffers()/StateDict().
  {
    nn::TransformerConfig cfg;
    cfg.block_size = 32;
    cfg.vocab_size = 48;
    cfg.original_vocab_size = 48;
    cfg.n_layer = 1;
    cfg.n_head = 4;
    cfg.n_kv_head = 4;
    cfg.n_embd = 32;
    cfg.position_embedding_type = nn::PositionEmbeddingType::kLearnedAbsolute;

    auto stage = std::make_shared<nn::TransformerFirstStage>(cfg);
    stage->To(device);
    const size_t initial_state_size = stage->StateDict().size();
    EXPECT_TRUE(stage->Buffers().empty());

    auto wte = stage->mutable_module(nn::TransformerFirstStage::kWTELayerName);
    auto wpe = stage->mutable_module(nn::TransformerFirstStage::kWPELayerName);
    // VocabParallelEmbedding allocates its table without loading weights.
    // Different finite patterns keep token and position errors observable.
    for (const auto &table : {wte, wpe}) {
      auto weight = table->parameter("weight");
      ASSERT_TRUE(weight);
      weight->CopyFrom(Sample(weight->Dims(), device, table == wte ? 43 : 47));
    }
    for (int64_t seq_len : {int64_t{4}, int64_t{11}, int64_t{6}, int64_t{11}}) {
      auto x_cpu = std::make_shared<Tensor>(Shape{2, seq_len}, DataType::kINT64,
                                            Device());
      auto *x_ptr = static_cast<int64_t *>(x_cpu->DataPtr());
      for (int64_t i = 0; i < 2 * seq_len; ++i) {
        x_ptr[i] = (i * 5 + 1) % cfg.vocab_size;
      }
      auto x = std::make_shared<Tensor>(x_cpu->To(device));

      auto pos_cpu =
          std::make_shared<Tensor>(Shape{seq_len}, DataType::kINT64, Device());
      auto *p_ptr = static_cast<int64_t *>(pos_cpu->DataPtr());
      for (int64_t t = 0; t < seq_len; ++t) {
        p_ptr[t] = t;
      }
      auto pos = std::make_shared<Tensor>(pos_cpu->To(device));

      auto out = (*stage)({x})[0];
      auto ref = (*wte)({x})[0] + (*wpe)({pos})[0];
      ExpectClose(out, ref, 1e-5f);
      EXPECT_TRUE(stage->Buffers().empty());
      EXPECT_EQ(stage->StateDict().size(), initial_state_size);

      auto dy = Sample({2, seq_len, cfg.n_embd}, device, 41);
      out->Backward(dy);
      for (auto &param : stage->Parameters()) {
        ASSERT_TRUE(param->grad() != nullptr);
        param->ZeroGrad(true);
      }
    }
  }

  // 2. InterleavedGqaQK/PV 4:1 GQA reduction parity in FP32 and BF16 (guards
  //    against mixed-precision beta=1 epilogue drift on CUDA).
  if (Dispatcher::Instance().HasKernel({device.type(), "Gemm"})) {
    const int64_t B = 2, T = 8, H = 8, KV = 2, D = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<DataType> dtypes{DataType::kFLOAT32};
    if (!device.IsCPU()) {
      dtypes.push_back(DataType::kBFLOAT16);
    }
    for (DataType dt : dtypes) {
      const float tol = dt == DataType::kBFLOAT16 ? 1e-2f : 1e-4f;
      auto q_bt = Convert(Sample({B, T, H, D}, device, 51), dt);
      auto k_bt = Convert(Sample({B, T, KV, D}, device, 53), dt);
      auto v_bt = Convert(Sample({B, T, KV, D}, device, 57), dt);
      auto dy_bt = Convert(Sample({B, T, H, D}, device, 59), dt);

      // Reference path: standard RepeatInterleave + Matmul.
      auto q_r = q_bt->Detach()->RequiresGrad();
      auto k_r = k_bt->Detach()->RequiresGrad();
      auto v_r = v_bt->Detach()->RequiresGrad();
      auto q_bh = q_r->Transpose(1, 2);
      auto k_bh = k_r->Transpose(1, 2)->RepeatInterleave(H / KV, 1);
      auto v_bh = v_r->Transpose(1, 2)->RepeatInterleave(H / KV, 1);
      auto att_r = nn::function::Softmax(
          q_bh->Matmul(k_bh->Transpose(-2, -1)) * scale, -1);
      auto y_r = att_r->Matmul(v_bh)->Transpose(1, 2)->Contiguous();
      y_r->Backward(dy_bt);

      // Ultra path: InterleavedGqaQK + InterleavedGqaPV.
      auto q_u = q_bt->Transpose(0, 1)->Contiguous()->Detach()->RequiresGrad();
      auto k_u = k_bt->Transpose(0, 1)->Contiguous()->Detach()->RequiresGrad();
      auto v_u = v_bt->Transpose(0, 1)->Contiguous()->Detach()->RequiresGrad();
      auto s_u = std::make_shared<autograd::InterleavedGqaQK>(scale)->Apply(
          {q_u, k_u})[0];
      auto p_u = nn::function::Softmax(s_u, -1);
      auto y_u = std::make_shared<autograd::InterleavedGqaPV>(B, H)->Apply(
          {p_u, v_u})[0];
      auto dy_tb = dy_bt->Transpose(0, 1)->Contiguous();
      y_u->Backward(dy_tb);

      ExpectClose(y_u->Transpose(0, 1)->Contiguous(), y_r, tol);
      ExpectClose(q_u->grad()->Transpose(0, 1)->Contiguous(), q_r->grad(), tol);
      ExpectClose(k_u->grad()->Transpose(0, 1)->Contiguous(), k_r->grad(), tol);
      ExpectClose(v_u->grad()->Transpose(0, 1)->Contiguous(), v_r->grad(), tol);
    }

    // 3. SplitQKVLinear with bias (exercises CUDA linear::BackwardBias path).
    const int64_t C = H * D;
    const int64_t total = (H + 2 * KV) * D;
    for (DataType dt : dtypes) {
      const float tol = dt == DataType::kBFLOAT16 ? 2e-2f : 1e-4f;
      auto x = Convert(Sample({T, B, C}, device, 61), dt);
      auto w = Convert(Sample({total, C}, device, 63), dt);
      auto b = Convert(Sample({total}, device, 67), dt);
      auto dq = Convert(Sample({T, B, H, D}, device, 71), dt);
      auto dk = Convert(Sample({T, B, KV, D}, device, 73), dt);
      auto dv = Convert(Sample({T, B, KV, D}, device, 79), dt);

      auto x_r = x->Detach()->RequiresGrad();
      auto w_r = w->Detach()->RequiresGrad();
      auto b_r = b->Detach()->RequiresGrad();
      auto qkv_r =
          std::make_shared<autograd::Linear>()->Apply({x_r, w_r, b_r})[0];
      auto q_r = qkv_r->Slice(2, 0, H * D)->View({T, B, H, D});
      auto k_r = qkv_r->Slice(2, H * D, (H + KV) * D)->View({T, B, KV, D});
      auto v_r = qkv_r->Slice(2, (H + KV) * D, total)->View({T, B, KV, D});
      auto loss_r = (q_r * dq)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) +
                    (k_r * dk)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) +
                    (v_r * dv)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1);
      loss_r->Backward();

      auto x_u = x->Detach()->RequiresGrad();
      auto w_u = w->Detach()->RequiresGrad();
      auto b_u = b->Detach()->RequiresGrad();
      auto outs = std::make_shared<autograd::SplitQKVLinear>(H, KV, D)->Apply(
          {x_u, w_u, b_u});
      auto loss_u = (outs[0] * dq)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) +
                    (outs[1] * dk)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1) +
                    (outs[2] * dv)->Sum(-1)->Sum(-1)->Sum(-1)->Sum(-1);
      loss_u->Backward();

      ExpectClose(outs[0], q_r, tol);
      ExpectClose(outs[1], k_r, tol);
      ExpectClose(outs[2], v_r, tol);
      ExpectClose(x_u->grad(), x_r->grad(), tol);
      ExpectClose(w_u->grad(), w_r->grad(), tol);
      ExpectClose(b_u->grad(), b_r->grad(), tol);
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(ChunkLayoutTest);
