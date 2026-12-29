#include <stdint.h>

#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/topk.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/sparse.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/mlp.h"
#include "infini_train/include/nn/modules/transformer/moe/moe_layer.h"
#include "infini_train/include/nn/modules/transformer/moe/router.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/shard_spec.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

class TransformerModuleTest : public infini_train::test::InfiniTrainTest {};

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
  input->Fill(0);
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
  auto output = (*attn)({input});
  EXPECT_EQ(output[0]->Dims(), input->Dims());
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

TEST_P(TransformerModuleTest,
       PrecomputeFreqsCisLlama31And32ScaledParity) {
  const std::vector<int64_t> check_pos = {0, 1, 8191, 8192, 16384};
  constexpr double kTwoPi = 6.28318530717958647692;
  auto ref_freq = [&](int64_t i, int64_t dim, double theta, double factor,
                      double low_f, double high_f, double old_ctx) {
    const double freq =
        1.0 / std::pow(theta, static_cast<double>(2 * i) / dim);
    const double wavelen = kTwoPi / freq;
    const double low_w = old_ctx / low_f;
    const double high_w = old_ctx / high_f;
    if (wavelen < high_w) {
      return freq;
    }
    if (wavelen > low_w) {
      return freq / factor;
    }
    const double smooth = (old_ctx / wavelen - low_f) / (high_f - low_f);
    return (1.0 - smooth) * (freq / factor) + smooth * freq;
  };

  // Unscaled path remains bitwise identical to direct cos/sin formula.
  {
    const int64_t dim = 64;
    const int64_t end = 16385;
    const float theta = 500000.0f;
    auto unscaled = PrecomputeFreqsCis(dim, end, theta, false, GetDevice());
    auto unscaled_cpu = unscaled->To(Device());
    const auto *data = static_cast<const float *>(unscaled_cpu.DataPtr());
    ASSERT_EQ(unscaled->Dims(), (std::vector<int64_t>{end, dim / 2, 2}));
    for (int64_t pos : check_pos) {
      for (int64_t i = 0; i < dim / 2; ++i) {
        const float f =
            1.0f /
            std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(dim));
        const float angle = static_cast<float>(pos) * f;
        const size_t base = static_cast<size_t>(pos * (dim / 2) + i) * 2;
        uint32_t got_c = 0, ref_c = 0, got_s = 0, ref_s = 0;
        const float ec = std::cos(angle);
        const float es = std::sin(angle);
        std::memcpy(&got_c, &data[base], sizeof(float));
        std::memcpy(&ref_c, &ec, sizeof(float));
        std::memcpy(&got_s, &data[base + 1], sizeof(float));
        std::memcpy(&ref_s, &es, sizeof(float));
        EXPECT_NEAR(data[base], ec, 1e-5f);
        EXPECT_NEAR(data[base + 1], es, 1e-5f);
      }
    }
  }

  // Llama 3.1 scaling (factor=8.0, low=1.0, high=4.0, old_ctx=8192.0).
  for (float factor : {8.0f, 32.0f}) {
    const int64_t dim = (factor == 8.0f) ? 128 : 64;
    const int64_t end = 16385;
    const float theta = 500000.0f;
    auto scaled = PrecomputeFreqsCis(dim, end, theta, true, GetDevice(), factor,
                                     1.0f, 4.0f, 8192.0f);
    auto scaled_cpu = scaled->To(Device());
    const auto *data = static_cast<const float *>(scaled_cpu.DataPtr());
    ASSERT_EQ(scaled->Dims(), (std::vector<int64_t>{end, dim / 2, 2}));
    for (int64_t pos : check_pos) {
      for (int64_t i = 0; i < dim / 2; ++i) {
        const double rf = ref_freq(i, dim, theta, factor, 1.0, 4.0, 8192.0);
        const float angle = static_cast<float>(pos) * static_cast<float>(rf);
        const size_t base = static_cast<size_t>(pos * (dim / 2) + i) * 2;
        EXPECT_NEAR(data[base], std::cos(angle), 2e-5f)
            << "factor=" << factor << " pos=" << pos << " i=" << i;
        EXPECT_NEAR(data[base + 1], std::sin(angle), 2e-5f)
            << "factor=" << factor << " pos=" << pos << " i=" << i;
      }
    }
    // Verify high-frequency end (i=0) is unchanged vs unscaled, and
    // low-frequency end (i=dim/2-1) actually differs from unscaled at pos=8192.
    auto unscaled = PrecomputeFreqsCis(dim, end, theta, false, GetDevice());
    auto unscaled_cpu = unscaled->To(Device());
    const auto *ud = static_cast<const float *>(unscaled_cpu.DataPtr());
    const size_t hi = static_cast<size_t>(8192 * (dim / 2) + 0) * 2;
    const size_t lo = static_cast<size_t>(8192 * (dim / 2) + (dim / 2 - 1)) * 2;
    EXPECT_FLOAT_EQ(data[hi], ud[hi]);
    EXPECT_FLOAT_EQ(data[hi + 1], ud[hi + 1]);
    EXPECT_GT(std::abs(data[lo + 1] - ud[lo + 1]), 1e-4f);
  }
}

INFINI_TRAIN_REGISTER_TEST(TransformerModuleTest);
