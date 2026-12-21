#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

class Qwen3ArchitectureTest : public infini_train::test::InfiniTrainTest {};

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

TEST_P(Qwen3ArchitectureTest, SharedRepeatTransposedKVHeads) {
  LayoutGuard guard({true, false, nullptr, true});
  const float data[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const float weights[] = {1, 2,  3,  4,  5,  6,  7,  8,
                           9, 10, 11, 12, 13, 14, 15, 16};
  const std::vector<int64_t> shape{1, 2, 2, 2};
  const std::vector<int64_t> repeated_shape{1, 4, 2, 2};
  auto x =
      std::make_shared<Tensor>(data, shape, DataType::kFLOAT32, GetDevice())
          ->RequiresGrad();
  auto heads = x->Transpose(1, 2);
  ASSERT_FALSE(heads->IsContiguous());
  auto repeated = RepeatKVHeads(heads, 2);
  ASSERT_EQ(repeated->Dims(), repeated_shape);
  test::ExpectTensorNear(repeated,
                         {1, 2, 5, 6, 1, 2, 5, 6, 3, 4, 7, 8, 3, 4, 7, 8}, 0.f);
  repeated->Backward(std::make_shared<Tensor>(weights, repeated_shape,
                                              DataType::kFLOAT32, GetDevice()));
  ASSERT_TRUE(x->grad());
  EXPECT_EQ(x->grad()->Dims(), shape);
  test::ExpectTensorNear(x->grad(), {6, 8, 22, 24, 10, 12, 26, 28}, 0.f);
}

TEST_P(Qwen3ArchitectureTest, SharedRotaryEmbeddingTransposedGradient) {
  LayoutGuard guard({true, false, nullptr, true});
  const float data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  // Identity at position zero and a quarter turn at position one.
  const float rotations[] = {1, 0, 1, 0, 0, 1, 0, 1};
  const std::vector<int64_t> shape{1, 2, 2, 4};
  auto freqs =
      std::make_shared<Tensor>(rotations, std::vector<int64_t>{2, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  for (bool interleaved : {true, false}) {
    SCOPED_TRACE(interleaved);
    auto q =
        std::make_shared<Tensor>(data, shape, DataType::kFLOAT32, GetDevice())
            ->RequiresGrad();
    auto k = q->Detach();
    auto [rotated, unused] = ApplyRotaryEmbedding(q, k, freqs, interleaved);
    ASSERT_EQ(rotated->Dims(), shape);
    const std::vector<float> expected =
        interleaved ? std::vector<float>{1,   2, 3,   4,  5,   6,  7,   8,
                                         -10, 9, -12, 11, -14, 13, -16, 15}
                    : std::vector<float>{1,   2,   3, 4,  5,   6,   7,  8,
                                         -11, -12, 9, 10, -15, -16, 13, 14};
    test::ExpectTensorNear(rotated, expected, 0.f);
    auto seed =
        std::make_shared<Tensor>(data, shape, DataType::kFLOAT32, GetDevice());
    EXPECT_NO_THROW(rotated->Transpose(1, 2)->Backward(seed));
    if (!q->grad()) {
      ADD_FAILURE() << "Missing query gradient";
      continue;
    }
    EXPECT_EQ(q->grad()->Dims(), shape);
    const std::vector<float> gradient =
        interleaved ? std::vector<float>{1, 2,  3, 4,  9,  10,  11, 12,
                                         6, -5, 8, -7, 14, -13, 16, -15}
                    : std::vector<float>{1, 2, 3,  4,  9,  10, 11,  12,
                                         7, 8, -5, -6, 15, 16, -13, -14};
    test::ExpectTensorNear(q->grad(), gradient, 0.f);
  }
}

INFINI_TRAIN_REGISTER_TEST(Qwen3ArchitectureTest);
