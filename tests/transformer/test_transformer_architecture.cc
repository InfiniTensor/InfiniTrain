#include <stddef.h>
#include <stdint.h>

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
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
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

TEST_P(TransformerModuleTest, RmsNormMatchesUnfusedForwardAndGradient) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "RMSNormViewForward"}))
    GTEST_SKIP();
  constexpr int64_t width = 259;
  const std::vector<int64_t> dims{2, 3, width};
  std::vector<float> values(6 * width), grad(values.size()), weight(width);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = (static_cast<int>((i * 59) % 251) - 125) * 0.0037f;
    grad[i] = (static_cast<int>((i * 17) % 43) - 21) * 0.0121f;
  }
  for (int64_t i = 0; i < width; ++i) weight[i] = (i % 13 - 5) * 0.11f;
  auto input =
      std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, device)
          ->RequiresGrad();
  auto ref_input =
      std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, device)
          ->RequiresGrad();
  auto w = std::make_shared<Tensor>(weight.data(), std::vector<int64_t>{width},
                                    DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto dy =
      std::make_shared<Tensor>(grad.data(), dims, DataType::kFLOAT32, device);
  const float eps = 1e-5f;
  auto norm = std::make_shared<nn::RMSNorm>(width, eps);
  norm->To(device);
  auto param = norm->parameter(nn::RMSNorm::kParamWeightName);
  param->CopyFrom(*w);
  auto fused = (*norm)({input})[0];
  auto reference =
      (ref_input *
       nn::function::Rsqrt(
           nn::function::Mean(nn::function::Pow(ref_input, 2), -1, true) +
           eps)) *
      w;
  fused->Backward(dy);
  reference->Backward(dy);
  auto compare = [](const std::shared_ptr<Tensor> &got,
                    const std::shared_ptr<Tensor> &want) {
    ASSERT_TRUE(got && want);
    ASSERT_EQ(got->Dims(), want->Dims());
    auto a = got->To(Device()), b = want->To(Device());
    const auto *x = static_cast<const float *>(a.DataPtr()),
               *y = static_cast<const float *>(b.DataPtr());
    for (size_t i = 0; i < got->NumElements(); ++i)
      EXPECT_NEAR(x[i], y[i], 1e-5f) << i;
  };
  compare(fused, reference);
  compare(input->grad(), ref_input->grad());
  compare(param->grad(), w->grad());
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

namespace {
Tensor ReadOnHost(const std::shared_ptr<Tensor> &tensor) {
  auto host = tensor->To(Device());
  auto device = tensor->GetDevice();
  if (device.type() != Device::DeviceType::kCPU) {
    auto *guard = core::GetDeviceGuardImpl(device.type());
    guard->SynchronizeStream(guard->GetStream(device));
  }
  return host;
}
}  // namespace

TEST_P(TransformerModuleTest, TopKTorchInterface) {
  const float data[] = {1.0f, 5.0f, 2.0f, 4.0f, 3.0f, 0.0f};
  auto input = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());

  auto largest_topk = std::make_shared<autograd::TopK>(2, 1, true, true);
  auto largest_output = largest_topk->Apply({input});
  ASSERT_EQ(largest_output.size(), 2);
  auto largest_values = largest_output[0];
  auto largest_indices = largest_output[1];
  ASSERT_EQ(largest_values->Dims(), (std::vector<int64_t>{2, 2}));
  ASSERT_EQ(largest_indices->Dims(), (std::vector<int64_t>{2, 2}));
  ASSERT_EQ(largest_values->GetDevice(), GetDevice());
  ASSERT_EQ(largest_indices->GetDevice(), GetDevice());
  auto largest_values_host = ReadOnHost(largest_values);
  auto largest_indices_host = ReadOnHost(largest_indices);
  const auto *largest_values_ptr =
      static_cast<const float *>(largest_values_host.DataPtr());
  const auto *largest_indices_ptr =
      static_cast<const int64_t *>(largest_indices_host.DataPtr());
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
  auto smallest_values_host = ReadOnHost(smallest_values);
  auto smallest_indices_host = ReadOnHost(smallest_indices);
  const auto *smallest_values_ptr =
      static_cast<const float *>(smallest_values_host.DataPtr());
  const auto *smallest_indices_ptr =
      static_cast<const int64_t *>(smallest_indices_host.DataPtr());
  EXPECT_FLOAT_EQ(smallest_values_ptr[0], 1.0f);
  EXPECT_FLOAT_EQ(smallest_values_ptr[1], 3.0f);
  EXPECT_FLOAT_EQ(smallest_values_ptr[2], 0.0f);
  EXPECT_EQ(smallest_indices_ptr[0], 0);
  EXPECT_EQ(smallest_indices_ptr[1], 1);
  EXPECT_EQ(smallest_indices_ptr[2], 1);
}

TEST_P(TransformerModuleTest, TopKRouterNormalization) {
  auto make_router = [this](nn::MoEConfig::RouterScoreFunction score_function,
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
    router->To(GetDevice());
    auto weight = router->parameter(nn::moe::TopKRouter::kParamWeightName);
    static constexpr float values[] = {1, 0, 2, 0, 0, 0};
    auto fixture = std::make_shared<Tensor>(values, weight->Dims(),
                                            DataType::kFLOAT32, GetDevice());
    weight->CopyFrom(fixture);
    return router;
  };

  const float input_data[] = {1.0f, 1.0f};
  auto input =
      std::make_shared<Tensor>(input_data, std::vector<int64_t>{1, 1, 2},
                               DataType::kFLOAT32, GetDevice());

  auto softmax_router =
      make_router(nn::MoEConfig::RouterScoreFunction::kSoftmax, false);
  auto softmax_output = (*softmax_router)({input});
  ASSERT_EQ(softmax_output[0]->GetDevice(), GetDevice());
  auto softmax_host = ReadOnHost(softmax_output[0]);
  const auto *softmax_probs =
      static_cast<const float *>(softmax_host.DataPtr());
  EXPECT_NEAR(softmax_probs[0] + softmax_probs[1] + softmax_probs[2], 1.0f,
              1e-5f);
  EXPECT_GT(softmax_probs[1], softmax_probs[0]);
  EXPECT_FLOAT_EQ(softmax_probs[2], 0.0f);

  auto sigmoid_router =
      make_router(nn::MoEConfig::RouterScoreFunction::kSigmoid, true);
  auto sigmoid_output = (*sigmoid_router)({input});
  ASSERT_EQ(sigmoid_output[0]->GetDevice(), GetDevice());
  auto sigmoid_host = ReadOnHost(sigmoid_output[0]);
  const auto *sigmoid_probs =
      static_cast<const float *>(sigmoid_host.DataPtr());
  EXPECT_NEAR(sigmoid_probs[0] + sigmoid_probs[1] + sigmoid_probs[2], 1.0f,
              1e-5f);
  EXPECT_GT(sigmoid_probs[1], sigmoid_probs[0]);
  EXPECT_FLOAT_EQ(sigmoid_probs[2], 0.0f);
}

TEST_P(TransformerModuleTest, TopKOnStridedInputScattersGradientToBase) {
  const float values[] = {9, 1, 8, 5, 7, 2, 6, 4, 5, 3, 4, 0};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 6},
                                       DataType::kFLOAT32, GetDevice());
  base->RequiresGrad();
  auto view = base->Slice(1, 1, 6, 2);
  ASSERT_FALSE(view->IsContiguous());
  auto output =
      std::make_shared<autograd::TopK>(2, -1, true, true)->Apply({view});
  ASSERT_EQ(output[0]->GetDevice(), GetDevice());
  test::ExpectTensorFloatEqual(output[0], {5, 2, 4, 3});
  const float gradient[] = {1, -2, 3, 4};
  auto dy = std::make_shared<Tensor>(gradient, output[0]->Dims(),
                                     DataType::kFLOAT32, GetDevice());
  output[0]->Backward(dy);
  ASSERT_NE(base->grad(), nullptr);
  test::ExpectTensorFloatEqual(base->grad(),
                               {0, 0, 0, 1, 0, -2, 0, 3, 0, 4, 0, 0});
}

INFINI_TRAIN_REGISTER_TEST(TransformerModuleTest);
