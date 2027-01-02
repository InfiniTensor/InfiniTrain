#include <stdint.h>

#include <cstdlib>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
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

TEST_P(Qwen3ArchitectureTest, RotaryBackwardWithTransposedGradient) {
  const float freqs_data[] = {1, 0, 1, 0, 0, 1, 0, 1};
  const float seed[] = {1, 5, 2, 6, 3, 7, 4, 8};
  auto freqs =
      std::make_shared<Tensor>(freqs_data, std::vector<int64_t>{2, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  auto grad = std::make_shared<Tensor>(seed, std::vector<int64_t>{1, 4, 1, 2},
                                       DataType::kFLOAT32, GetDevice())
                  ->Transpose(1, 3);
  for (bool interleaved : {true, false}) {
    auto packed = std::make_shared<Tensor>(
        std::vector<int64_t>{1, 2, 12}, DataType::kFLOAT32, GetDevice(), true);
    packed->Fill(1.0f);
    auto parts = packed->SplitWithSizes({4, 4, 4}, -1);
    auto [q, k] =
        ApplyRotaryEmbedding(parts[0]->View({1, 2, 1, 4}),
                             parts[1]->View({1, 2, 1, 4}), freqs, interleaved);
    (q + k)->Backward(grad);
    const std::vector<float> rotated = interleaved
                                           ? std::vector<float>{6, -5, 8, -7}
                                           : std::vector<float>{7, 8, -5, -6};
    std::vector<float> expected{1, 2, 3, 4, 1, 2, 3, 4, 0, 0, 0, 0};
    expected.insert(expected.end(), rotated.begin(), rotated.end());
    expected.insert(expected.end(), rotated.begin(), rotated.end());
    expected.resize(24, 0);
    test::ExpectTensorFloatEqual(packed->grad(), expected);
  }
}

TEST_P(Qwen3ArchitectureTest, RotaryDecisionsAndTrainableFrequencyGradient) {
  const float data[] = {2, 3};
  const float table[] = {1, 0};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{1, 1, 1, 2},
                                    DataType::kFLOAT32, GetDevice());
  auto freqs = std::make_shared<Tensor>(table, std::vector<int64_t>{1, 1, 2},
                                        DataType::kFLOAT32, GetDevice());
  auto &stats = feedback::StrideFeedback::Instance();
  const bool enabled = stats.enabled();
  stats.SetEnabled(true);
  stats.Reset();
  auto [q, k] = ApplyRotaryEmbedding(x, x, freqs, false);
  const char *expected =
      !Dispatcher::Instance().HasKernel({GetDevice().type(), "RotaryPairs"}) &&
              !(GetDevice().IsPrivateUse1() &&
                Dispatcher::Instance().HasKernel(
                    {GetDevice().type(), "StridedRotaryPairs"}))
          ? "backend kernel unavailable"
          : "fused";
  if (std::getenv("INFINI_TRAIN_DISABLE_FUSED_ROPE")) {
    expected = "disabled by environment";
  }
  EXPECT_EQ(stats.Decisions()[std::string("ApplyRotaryEmbedding: ") + expected],
            1u)
      << stats.Report();
  auto [ref, unused] = ApplyRotaryEmbedding(x, x, freqs->RequiresGrad(), false);
  EXPECT_EQ(stats.Decisions()["ApplyRotaryEmbedding: trainable frequencies"],
            1u)
      << stats.Report();
  stats.Reset();
  stats.SetEnabled(enabled);
  test::ExpectTensorFloatEqual(q, {2, 3});
  auto seed =
      std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32, GetDevice());
  seed->Fill(1.0f);
  ref->Backward(seed);
  test::ExpectTensorFloatEqual(freqs->grad(), {5, -1});
}

TEST_P(Qwen3ArchitectureTest, RotaryAndRowScaleJoinAtBFloat16Leaf) {
  SKIP_CPU();
  // Identity rotation: dx = dy + 2 * dy. The rotation contributes FP32,
  // while row-scale backward produces BF16. Exercise both delivery orders.
  const std::vector<int64_t> shape{1, 2, 2, 32};
  std::vector<float> table(64, 0);
  for (size_t i = 0; i < table.size(); i += 2) {
    table[i] = 1.0f;
  }
  auto freqs =
      std::make_shared<Tensor>(table.data(), std::vector<int64_t>{2, 16, 2},
                               DataType::kFLOAT32, GetDevice());
  for (bool rotation_first : {false, true}) {
    auto x =
        std::make_shared<Tensor>(shape, DataType::kBFLOAT16, GetDevice(), true);
    auto scale =
        std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 2, 1},
                                 DataType::kBFLOAT16, GetDevice(), true);
    x->Fill(1.0f);
    scale->Fill(2.0f);
    auto [q, k] = ApplyRotaryEmbedding(x, x, freqs, true);
    auto scaled = x * scale;
    auto sum = rotation_first ? q + scaled : scaled + q;
    auto seed =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, GetDevice());
    seed->Fill(1.0f);
    sum->Backward(seed);
    ASSERT_NE(x->grad(), nullptr);
    ASSERT_NE(scale->grad(), nullptr);
    EXPECT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(x->grad()->To(DataType::kFLOAT32)), 3.0f);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(scale->grad()->To(DataType::kFLOAT32)), 32.0f);
    test::ExpectTensorFloatEqual(seed, 1.0f);
  }
}

TEST_P(Qwen3ArchitectureTest, RotaryReadsStridedInputsAndConstantFrequencies) {
  SKIP_CPU();
  // Nonzero offset, strided channels and frequency pairs. A trainable table
  // forces the original graph and provides a reference for both directions.
  const std::vector<int64_t> shape{2, 3, 2, 12};
  std::vector<float> data(2 * 3 * 2 * 12);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = (static_cast<int>(i % 31) - 14) / 8.0f;
  }
  auto raw = std::make_shared<Tensor>(data.data(), shape, DataType::kFLOAT32,
                                      GetDevice());
  auto freqs =
      raw->View({2, 3, 3, 8})->Slice(0, 0, 1)->Squeeze(0)->Slice(2, 1, 5, 2);
  auto seed = raw->Slice(-1, 0, 12, 2);
  for (bool interleaved : {true, false}) {
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      auto source = std::make_shared<Tensor>(raw->To(dtype))->RequiresGrad();
      auto ref_source =
          std::make_shared<Tensor>(raw->To(dtype))->RequiresGrad();
      auto x = source->Slice(-1, 1, 12, 2);
      auto ref = ref_source->Slice(-1, 1, 12, 2)->Contiguous();
      ASSERT_FALSE(x->is_leaf());
      ASSERT_FALSE(ref->is_leaf());
      auto trainable = freqs->Contiguous()->RequiresGrad();
      auto [q, k] = ApplyRotaryEmbedding(x, x, freqs, interleaved);
      auto [expected, unused] =
          ApplyRotaryEmbedding(ref, ref, trainable, interleaved);
      auto check = [](const std::shared_ptr<Tensor> &actual,
                      const std::shared_ptr<Tensor> &reference) {
        ASSERT_NE(actual, nullptr);
        ASSERT_NE(reference, nullptr);
        ASSERT_EQ(actual->Dims(), reference->Dims());
        ASSERT_EQ(actual->Dtype(), reference->Dtype());
        auto host = test::ToFlatHostTensor(
            std::make_shared<Tensor>(reference->To(DataType::kFLOAT32)));
        const auto *ptr = static_cast<const float *>(host->DataPtr());
        test::ExpectTensorFloatEqual(
            std::make_shared<Tensor>(actual->To(DataType::kFLOAT32)),
            std::vector<float>(ptr, ptr + host->NumElements()));
      };
      check(q, expected);
      check(k, expected);
      q->Backward(seed);
      expected->Backward(seed);
      // Scatter to the original leaf, including the untouched even channels.
      ASSERT_NE(source->grad(), nullptr);
      ASSERT_EQ(source->grad()->Dtype(), dtype);
      check(source->grad(), ref_source->grad());
      EXPECT_NE(trainable->grad(), nullptr);
    }
  }
}

TEST_P(Qwen3ArchitectureTest, GroupedAttentionMatchesTorchWithDistinctQKNorm) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.n_head = 4;
  config.n_kv_head = 1;
  config.n_embd = 16;
  config.qk_layernorm = true;
  config.norm_eps = 1e-6f;
  config.add_bias_linear = false;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  config.rotary_interleaved = false;
  auto attention = std::make_shared<nn::CausalSelfAttention>(config);
  attention->To(GetDevice());
  auto state = attention->StateDict();
  auto tensor = [&](const std::vector<float> &values,
                    const std::vector<int64_t> &dims) {
    return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  };
  // One-hot tokens select the first two columns of the packed weight.
  // Their gradients are exactly the two tokens' Q, K and V gradients.
  std::vector<float> x(32), packed(24 * 16), projection(16 * 16), seed(32);
  x[0] = x[17] = 1.0f;
  for (int i = 0; i < 16; ++i) {
    projection[i * 16 + i] = 1.0f;
  }
  for (int i = 0; i < 48; ++i) {
    packed[(i % 24) * 16 + i / 24] = (i * 5 % 17 - 8) / 8.0f;
  }
  for (int i = 0; i < 32; ++i) {
    seed[i] = (i % 9 - 4) / 8.0f;
  }
  auto w = state.at("c_attn.weight");
  auto qw = state.at("q_norm.weight");
  auto kw = state.at("k_norm.weight");
  w->CopyFrom(tensor(packed, {24, 16}));
  state.at("c_proj.weight")->CopyFrom(tensor(projection, {16, 16}));
  qw->CopyFrom(tensor({0.5f, 1.25f, 0.75f, 1.5f}, {4}));
  kw->CopyFrom(tensor({1.5f, 0.75f, 1.25f, 0.5f}, {4}));
  auto freqs = tensor({1, 0, 1, 0, 0, 1, 0.6f, 0.8f}, {2, 2, 2});
  auto mask = tensor({0, 1, 0, 0}, {1, 1, 2, 2});
  auto y = (*attention)({tensor(x, {1, 2, 16}), freqs, nullptr, mask})[0];
  // PyTorch FP32: rms_norm over D, half-split rotation, causal attention
  // with K/V repeated four times, then an identity output projection.
  constexpr float tol = 1e-5f;
  test::ExpectTensorNear(
      y, {0.87500000f,  -0.62500000f, 0.00000000f,  0.62500000f,  0.87500000f,
          -0.62500000f, 0.00000000f,  0.62500000f,  0.87500000f,  -0.62500000f,
          0.00000000f,  0.62500000f,  0.87500000f,  -0.62500000f, 0.00000000f,
          0.62500000f,  0.90106314f,  -0.59893680f, 0.02606319f,  0.65106314f,
          0.95343375f,  -0.54656619f, 0.07843380f,  0.70343375f,  0.92271352f,
          -0.57728648f, 0.04771354f,  0.67271358f,  0.92013812f,  -0.57986188f,
          0.04513815f,  0.67013812f},
      tol);
  y->Backward(tensor(seed, {1, 2, 16}));
  ASSERT_NE(w->grad(), nullptr);
  test::ExpectTensorNear(
      w->grad()->Narrow(1, 0, 2)->Transpose(0, 1),
      {0.00000000f,  0.00000000f,  0.00000000f,  0.00000000f,  0.00000000f,
       0.00000000f,  0.00000000f,  0.00000000f,  0.00000000f,  0.00000000f,
       0.00000000f,  0.00000000f,  0.00000000f,  0.00000000f,  0.00000000f,
       0.00000000f,  -0.00993509f, -0.00210732f, 0.00020610f,  0.01174992f,
       -0.00633457f, -0.32868332f, -0.41646317f, -0.30939007f, 0.00000000f,
       0.00000000f,  0.00000000f,  0.00000000f,  -0.00875889f, 0.00456246f,
       -0.00123651f, 0.00536318f,  0.01775773f,  -0.00743091f, 0.00193576f,
       -0.02098907f, -0.02590338f, 0.00448752f,  -0.00407888f, 0.02345952f,
       -0.01120167f, -0.00737343f, -0.01022981f, -0.00535500f, -0.11866540f,
       0.07868328f,  0.04146324f,  -0.19060992f},
      tol);
  test::ExpectTensorNear(
      qw->grad(), {-0.00893349f, 0.00552820f, -0.00563026f, 0.00094581f}, tol);
  test::ExpectTensorNear(
      kw->grad(), {-0.00695289f, 0.00876783f, 0.00139192f, 0.00350620f}, tol);
}

INFINI_TRAIN_REGISTER_TEST(Qwen3ArchitectureTest);

TEST_P(Qwen3ArchitectureTest, ExternalRotaryPromotionSharesForwardCasts) {
  const auto device = GetDevice();
  if (!device.IsPrivateUse1() ||
      Dispatcher::Instance().HasKernel({device.type(), "StridedCopy"})) {
    GTEST_SKIP() << "Requires the legacy external dense backend";
  }
  const bool native =
      std::getenv("INFINI_TRAIN_DISABLE_FUSED_ROPE") == nullptr &&
      Dispatcher::Instance().HasKernel({device.type(), "StridedRotaryPairs"});
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3, 2, 8},
                                    DataType::kBFLOAT16, device);
  x->Fill(0.25f);
  auto freqs = PrecomputeFreqsCis(8, 3, 10000.0f, false, device);
  auto &stats = feedback::StrideFeedback::Instance();
  const bool enabled = stats.enabled();
  stats.SetEnabled(true);
  for (bool interleaved : {false, true}) {
    stats.Reset();
    auto [q, k] = ApplyRotaryEmbedding(x, x, freqs, interleaved);
    uint64_t shared_casts = 0;
    for (const auto &record : stats.Snapshot()) {
      if (record.op == "Cast") {
        shared_casts = record.calls;
      }
    }
    EXPECT_EQ(
        stats.Decisions()["ApplyRotaryEmbedding: reuse FP32 rotary components"],
        native ? 0u : 2u);
    if (native) {
      EXPECT_EQ(stats.Decisions()["ApplyRotaryEmbedding: fused"], 1u);
      for (const auto &record : stats.Snapshot()) {
        EXPECT_EQ(record.copies, 0u) << record.op;
        EXPECT_EQ(record.violation, 0u) << record.op;
      }
    }
    stats.Reset();
    auto trainable = freqs->Detach()->RequiresGrad();
    auto [ref_q, ref_k] = ApplyRotaryEmbedding(x, x, trainable, interleaved);
    uint64_t original_casts = 0;
    for (const auto &record : stats.Snapshot()) {
      if (record.op == "Cast") {
        original_casts = record.calls;
      }
    }
    EXPECT_EQ(shared_casts, native ? 0u : 4u);
    EXPECT_EQ(original_casts, 8u);
    EXPECT_EQ(stats.Decisions().count(
                  "ApplyRotaryEmbedding: reuse FP32 rotary components"),
              0u);
    EXPECT_EQ(q->Dtype(), DataType::kFLOAT32);
    EXPECT_EQ(k->Dtype(), ref_k->Dtype());
    auto host = test::ToFlatHostTensor(ref_q);
    const auto *ptr = static_cast<const float *>(host->DataPtr());
    test::ExpectTensorFloatEqual(
        q, std::vector<float>(ptr, ptr + host->NumElements()));
  }
  stats.Reset();
  stats.SetEnabled(enabled);
}

TEST_P(Qwen3ArchitectureTest, ExternalRotaryPromotionPreservesJointGradients) {
  const auto device = GetDevice();
  if (!device.IsPrivateUse1() ||
      Dispatcher::Instance().HasKernel({device.type(), "StridedCopy"})) {
    GTEST_SKIP() << "Requires the legacy external dense backend";
  }
  const std::vector<int64_t> shape{2, 3, 48};
  std::vector<float> values(2 * 3 * 48);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = (static_cast<int>(i % 41) - 19) / 16.0f;
  }
  auto raw = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32,
                                      device);
  auto table = PrecomputeFreqsCis(8, 3, 10000.0f, false, device);
  for (bool interleaved : {false, true}) {
    for (bool only_q : {false, true}) {
      std::vector<std::shared_ptr<Tensor>> outputs;
      std::vector<std::shared_ptr<Tensor>> gradients;
      for (bool reference : {false, true}) {
        auto leaf = std::make_shared<Tensor>(raw->To(DataType::kBFLOAT16))
                        ->RequiresGrad();
        auto x = leaf->Slice(-1, 1, 48, 2);
        auto parts = x->SplitWithSizes({16, 8}, -1);
        auto freqs = reference ? table->Detach()->RequiresGrad() : table;
        auto [q, k] = ApplyRotaryEmbedding(parts[0]->View({2, 3, 2, 8}),
                                           parts[1]->View({2, 3, 1, 8}), freqs,
                                           interleaved);
        auto loss = q->Flatten(0)->Sum(0);
        if (!only_q) {
          loss = loss + (k * 0.375f)->Flatten(0)->Sum(0);
        }
        loss->Backward();
        ASSERT_NE(leaf->grad(), nullptr);
        EXPECT_EQ(leaf->grad()->Dtype(), DataType::kBFLOAT16);
        outputs.push_back(q);
        gradients.push_back(
            std::make_shared<Tensor>(leaf->grad()->To(DataType::kFLOAT32)));
      }
      for (const auto &pair : {outputs, gradients}) {
        auto host = test::ToFlatHostTensor(pair[1]);
        const auto *ptr = static_cast<const float *>(host->DataPtr());
        test::ExpectTensorFloatEqual(
            pair[0], std::vector<float>(ptr, ptr + host->NumElements()));
      }
    }
  }
}
