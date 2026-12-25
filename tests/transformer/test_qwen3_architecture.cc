#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

class Qwen3ArchitectureTest : public infini_train::test::InfiniTrainTest {};

namespace {
void CheckTinyTraining(Device device, int model_kind, DataType dtype) {
  nn::TransformerConfig config;
  config.block_size = 8;
  config.vocab_size = 32;
  config.original_vocab_size = 32;
  config.n_layer = 1;
  config.n_head = 4;
  config.n_kv_head = model_kind == 0 ? 4 : 2;
  config.n_embd = 16;
  config.ffn_hidden_size = 32;
  if (model_kind != 0) {
    config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
    config.activation_type = nn::MLPType::kSwiGLU;
    config.norm_type = nn::NormType::kRMSNorm;
    config.add_bias_linear = false;
    config.tie_weights = false;
    config.rotary_interleaved = model_kind == 1;
    config.qk_layernorm = model_kind == 2;
    config.use_scaled_rope = false;
  }
  if (model_kind == 3) {
    config.ffn_type = nn::FFNType::kMoE;
    nn::MoEConfig moe;
    moe.num_experts = 2;
    moe.router_topk = 2;
    moe.moe_ffn_hidden_size = 32;
    config.moe_config = moe;
  }
  auto model = std::make_shared<nn::TransformerModel>(config);
  const auto parameter_count = model->Parameters().size();
  for (const auto &[name, param] : model->NamedParameters()) {
    std::vector<float> values(param->NumElements());
    size_t seed = 0;
    for (unsigned char ch : name) seed += ch;
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = param->Dims().size() == 1
                      ? (name.ends_with("weight") ? 1.0f : 0.0f)
                      : 0.02f * std::sin(0.13f * ((i + seed) % 101));
    }
    param->CopyFrom(Tensor(values.data(), param->Dims(), DataType::kFLOAT32));
  }
  model->To(device);
  ASSERT_EQ(model->Parameters().size(), parameter_count);
  const int64_t tokens[] = {0, 1, 2, 3, 4, 5, 6, 7};
  const int64_t labels[] = {1, 2, 3, 4, 5, 6, 7, 8};
  Tensor cpu_input({2, 4}, DataType::kINT64);
  Tensor cpu_target({2, 4}, DataType::kINT64);
  for (size_t i = 0; i < 8; ++i) {
    static_cast<int64_t *>(cpu_input.DataPtr())[i] = tokens[i];
    static_cast<int64_t *>(cpu_target.DataPtr())[i] = labels[i];
  }
  auto input = std::make_shared<Tensor>(cpu_input.To(device));
  auto target = std::make_shared<Tensor>(cpu_target.To(device));
  auto params = model->Parameters();
  ASSERT_FALSE(params.empty());
  auto read = [device](const std::shared_ptr<Tensor> &tensor) {
    auto cpu = tensor->Contiguous()->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    const auto *data = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(data, data + cpu.NumElements());
  };
  std::vector<std::vector<float>> before;
  for (const auto &param : params) before.push_back(read(param));
  optimizers::Adam optimizer(params, 1e-3f);
  nn::CrossEntropyLoss criterion;
  criterion.To(device);
  for (int step = 0; step < 2; ++step) {
    optimizer.ZeroGrad();
    AutocastGuard autocast(device.type(), dtype);
    auto logits = (*model)({input, target})[0];
    ASSERT_EQ(logits->Dims(), (std::vector<int64_t>{2, 4, 32}));
    auto loss = criterion({logits, target})[0];
    autocast.Disable();
    loss->Backward();
    const auto loss_values = read(loss);
    for (float value : loss_values) ASSERT_TRUE(std::isfinite(value));
    ::testing::Test::RecordProperty("loss_step_" + std::to_string(step),
                                    std::to_string(loss_values[0]));
    size_t gradients = 0;
    double gradient_squared_norm = 0;
    for (const auto &param : params) {
      if (!param->grad()) continue;
      ++gradients;
      for (float value : read(param->grad())) {
        ASSERT_TRUE(std::isfinite(value));
        gradient_squared_norm += static_cast<double>(value) * value;
      }
    }
    ASSERT_GT(gradients, 0);
    ::testing::Test::RecordProperty(
        "gradient_squared_norm_" + std::to_string(step),
        std::to_string(gradient_squared_norm));
    optimizer.Step();
  }
  bool changed = false;
  for (size_t i = 0; i < params.size(); ++i) {
    const auto values = read(params[i]);
    for (size_t j = 0; j < values.size(); ++j) {
      ASSERT_TRUE(std::isfinite(values[j]));
      changed |= values[j] != before[i][j];
    }
  }
  EXPECT_TRUE(changed);
}
}  // namespace

TEST_P(Qwen3ArchitectureTest, TinyGPT2TrainingFloat32) {
  CheckTinyTraining(GetDevice(), 0, DataType::kFLOAT32);
}
TEST_P(Qwen3ArchitectureTest, TinyLlamaTrainingFloat32) {
  CheckTinyTraining(GetDevice(), 1, DataType::kFLOAT32);
}
TEST_P(Qwen3ArchitectureTest, TinyQwenTrainingFloat32) {
  CheckTinyTraining(GetDevice(), 2, DataType::kFLOAT32);
}
TEST_P(Qwen3ArchitectureTest, TinyGPT2TrainingBfloat16) {
  SKIP_CPU();
  CheckTinyTraining(GetDevice(), 0, DataType::kBFLOAT16);
}
TEST_P(Qwen3ArchitectureTest, TinyLlamaTrainingBfloat16) {
  SKIP_CPU();
  CheckTinyTraining(GetDevice(), 1, DataType::kBFLOAT16);
}
TEST_P(Qwen3ArchitectureTest, TinyQwenTrainingBfloat16) {
  SKIP_CPU();
  CheckTinyTraining(GetDevice(), 2, DataType::kBFLOAT16);
}
TEST_P(Qwen3ArchitectureTest, TinyMixtralTrainingFloat32) {
  CheckTinyTraining(GetDevice(), 3, DataType::kFLOAT32);
}
TEST_P(Qwen3ArchitectureTest, TinyMixtralTrainingBfloat16) {
  SKIP_CPU();
  CheckTinyTraining(GetDevice(), 3, DataType::kBFLOAT16);
}

TEST_P(Qwen3ArchitectureTest, AttentionRegistersQKNormParameters) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.block_size = 16;
  config.vocab_size = 128;
  config.n_layer = 1;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 32;
  config.qk_layernorm = true;

  auto attention = std::make_shared<nn::CausalSelfAttention>(config);
  attention->To(GetDevice());
  auto state_dict = attention->StateDict();

  EXPECT_TRUE(state_dict.contains(
      std::string(nn::CausalSelfAttention::kQNormLayerName) + "." +
      nn::RMSNorm::kParamWeightName));
  EXPECT_TRUE(state_dict.contains(
      std::string(nn::CausalSelfAttention::kKNormLayerName) + "." +
      nn::RMSNorm::kParamWeightName));
  EXPECT_EQ(attention->Parameters().size(), 6);
}

TEST_P(Qwen3ArchitectureTest, QwenStyleModelForward) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.block_size = 16;
  config.vocab_size = 128;
  config.n_layer = 1;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 32;

  auto model = std::make_shared<nn::TransformerModel>(config);
  model->To(GetDevice());
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                        DataType::kINT64, GetDevice());
  input->Fill(0);

  auto output = (*model)({input});
  ASSERT_EQ(output.size(), 1);
  EXPECT_EQ(output[0]->Dims(), (std::vector<int64_t>{2, 4, config.vocab_size}));
}

TEST_P(Qwen3ArchitectureTest, RotaryEmbeddingSupportsInterleavedAndHalfSplit) {
  const float q_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  const float k_data[] = {9.0f,  10.0f, 11.0f, 12.0f,
                          13.0f, 14.0f, 15.0f, 16.0f};
  const float freqs_data[] = {1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f};
  const std::vector<int64_t> shape = {1, 2, 1, 4};

  auto q =
      std::make_shared<Tensor>(q_data, shape, DataType::kFLOAT32, GetDevice());
  auto k =
      std::make_shared<Tensor>(k_data, shape, DataType::kFLOAT32, GetDevice());
  auto freqs =
      std::make_shared<Tensor>(freqs_data, std::vector<int64_t>{2, 2, 2},
                               DataType::kFLOAT32, GetDevice());

  auto [interleaved_q, interleaved_k] = ApplyRotaryEmbedding(q, k, freqs, true);
  test::ExpectTensorFloatEqual(
      interleaved_q, {1.0f, 2.0f, 3.0f, 4.0f, -6.0f, 5.0f, -8.0f, 7.0f});
  test::ExpectTensorFloatEqual(
      interleaved_k, {9.0f, 10.0f, 11.0f, 12.0f, -14.0f, 13.0f, -16.0f, 15.0f});

  auto [half_split_q, half_split_k] = ApplyRotaryEmbedding(q, k, freqs, false);
  test::ExpectTensorFloatEqual(
      half_split_q, {1.0f, 2.0f, 3.0f, 4.0f, -7.0f, -8.0f, 5.0f, 6.0f});
  test::ExpectTensorFloatEqual(
      half_split_k, {9.0f, 10.0f, 11.0f, 12.0f, -15.0f, -16.0f, 13.0f, 14.0f});
}

INFINI_TRAIN_REGISTER_TEST(Qwen3ArchitectureTest);
