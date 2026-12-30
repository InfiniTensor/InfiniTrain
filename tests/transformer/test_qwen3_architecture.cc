#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

class Qwen3ArchitectureTest : public infini_train::test::InfiniTrainTest {};

namespace {
struct RotaryFeedbackGuard {
  utils::StrideFeedback &feedback = utils::StrideFeedback::Instance();
  utils::StrideFallbackMode mode = feedback.fallback_mode();
  std::unordered_set<std::string> ops = feedback.fallback_ops();
  ~RotaryFeedbackGuard() {
    feedback.SetFallbackMode(mode);
    feedback.SetFallbackOps(std::move(ops));
  }
};
}  // namespace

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

TEST_P(Qwen3ArchitectureTest, RotaryEmbeddingBackwardOnStridedHeads) {
  // Identity at the first token, a quarter turn at the second.
  constexpr float freqs_data[] = {1, 0, 1, 0, 0, 1, 0, 1};
  constexpr float grad_data[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const auto freqs =
      std::make_shared<Tensor>(freqs_data, std::vector<int64_t>{2, 2, 2},
                               DataType::kFLOAT32, GetDevice());
  const auto grad =
      std::make_shared<Tensor>(grad_data, std::vector<int64_t>{1, 2, 1, 4},
                               DataType::kFLOAT32, GetDevice());

  const auto check = [&](bool interleaved, const std::vector<float> &expected) {
    const auto heads =
        std::make_shared<Tensor>(std::vector<int64_t>{1, 2, 3, 4},
                                 DataType::kFLOAT32, GetDevice(), true);
    heads->Fill(1.0f);
    const auto q = heads->Narrow(2, 1, 1);
    const auto k = heads->Narrow(2, 2, 1);
    ASSERT_FALSE(q->IsContiguous());
    ASSERT_FALSE(k->IsContiguous());

    auto [rotated_q, rotated_k] =
        ApplyRotaryEmbedding(q, k, freqs, interleaved);
    rotated_q->Sub(rotated_k)->Backward(grad);

    // Head 0 is unused. Q and K receive opposite inverse rotations.
    ASSERT_NE(heads->grad(), nullptr);
    EXPECT_EQ(heads->grad()->Dims(), heads->Dims());
    test::ExpectTensorFloatEqual(heads->grad(), expected);
  };
  check(true, {0, 0, 0, 0, 1, 2,  3, 4,  -1, -2, -3, -4,
               0, 0, 0, 0, 6, -5, 8, -7, -6, 5,  -8, 7});
  check(false, {0, 0, 0, 0, 1, 2, 3,  4,  -1, -2, -3, -4,
                0, 0, 0, 0, 7, 8, -5, -6, -7, -8, 5,  6});
}

TEST_P(Qwen3ArchitectureTest, InterleavedRotaryReadsPaddedHeadsAndGradient) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Checks the CUDA BF16 pair reader";
  }
  RotaryFeedbackGuard guard;
  guard.feedback.SetFallbackMode(utils::StrideFallbackMode::kNone);
  guard.feedback.SetFallbackOps({});
  constexpr int64_t batch = 2, time = 3, heads = 5, width = 10;
  std::vector<float> data(batch * time * (heads + 1) * width);
  std::vector<float> table((time + 1) * width);
  for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
    data[i] = static_cast<float>(i % 31 - 13) / 8;
  }
  for (int64_t i = 0; i < static_cast<int64_t>(table.size()); ++i) {
    table[i] = static_cast<float>(i % 19 - 7) / 17;
  }
  auto values = std::make_shared<Tensor>(
      data.data(), std::vector<int64_t>{batch, time, heads + 1, width},
      DataType::kFLOAT32, device);
  auto packed = std::make_shared<Tensor>(values->To(DataType::kBFLOAT16));
  auto q = packed->Narrow(2, 1, heads)->Detach()->RequiresGrad();
  auto k = packed->Narrow(2, 0, 1);
  auto freqs = std::make_shared<Tensor>(
                   table.data(), std::vector<int64_t>{time + 1, width / 2, 2},
                   DataType::kFLOAT32, device)
                   ->Narrow(0, 1, time);
  auto dy = std::make_shared<Tensor>(
                data.data(), std::vector<int64_t>{batch, heads, time, width},
                DataType::kFLOAT32, device)
                ->Transpose(1, 2);
  auto y = std::get<0>(ApplyRotaryEmbedding(q, k, freqs, true));
  ASSERT_EQ(y->Dtype(), DataType::kFLOAT32);
  ASSERT_NE(y->grad_fn(), nullptr);
  // A differentiable frequency table must keep the decomposed autograd graph.
  auto trainable = freqs->Detach()->RequiresGrad();
  auto reference = std::get<0>(ApplyRotaryEmbedding(q, k, trainable, true));
  ASSERT_NE(reference->grad_fn(), nullptr);
  EXPECT_NE(reference->grad_fn()->type(), "InterleavedRotaryFunction");
  ASSERT_EQ(y->grad_fn()->type(), "InterleavedRotaryFunction");
  const auto grads = y->grad_fn()->Backward({dy});
  ASSERT_EQ(grads.size(), 2);
  ASSERT_EQ(grads[1], nullptr);
  ASSERT_EQ(grads[0]->Dtype(), DataType::kFLOAT32);
  std::vector<float> expected, grad;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      for (int64_t h = 0; h < heads; ++h) {
        for (int64_t j = 0; j < width; j += 2) {
          const auto x = ((b * time + t) * (heads + 1) + h + 1) * width + j;
          const auto g = ((b * heads + h) * time + t) * width + j;
          const auto f = (t + 1) * width + j;
          const float c = table[f], s = table[f + 1];
          // Keep the same intermediate rounding as separate Mul operations.
          volatile float ac = data[x] * c, bs = data[x + 1] * s;
          volatile float as = data[x] * s, bc = data[x + 1] * c;
          volatile float uc = data[g] * c, vs = data[g + 1] * s;
          volatile float us = data[g] * s, vc = data[g + 1] * c;
          expected.push_back(ac - bs);
          expected.push_back(as + bc);
          grad.push_back(uc + vs);
          grad.push_back(vc - us);
        }
      }
    }
  }
  test::ExpectTensorNear(y, expected, 0.0f);
  test::ExpectTensorNear(reference, expected, 0.0f);
  test::ExpectTensorNear(grads[0], grad, 0.0f);
}

TEST_P(Qwen3ArchitectureTest, RotarySharedHeadsRespectFallbackAndAutograd) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA BF16 fusion and the decomposed graph";
  }
  RotaryFeedbackGuard guard;
  using Mode = utils::StrideFallbackMode;
  auto check = [&](Mode mode, const std::string &op, bool trainable,
                   bool fused) {
    SCOPED_TRACE(op);
    guard.feedback.SetFallbackMode(mode);
    std::unordered_set<std::string> ops;
    if (!op.empty()) {
      ops.insert(op);
    }
    guard.feedback.SetFallbackOps(std::move(ops));
    // Head 0 is unused. Two query heads share one broadcast key head.
    constexpr float data[] = {0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 1, 2, 3, 4, 5, 6};
    constexpr float pairs[] = {1, 0, 0, 1};
    auto values =
        std::make_shared<Tensor>(data, std::vector<int64_t>{1, 2, 4, 2},
                                 DataType::kFLOAT32, GetDevice());
    auto heads = std::make_shared<Tensor>(values->To(DataType::kBFLOAT16));
    heads->set_requires_grad(true);
    auto freqs = std::make_shared<Tensor>(pairs, std::vector<int64_t>{2, 1, 2},
                                          DataType::kFLOAT32, GetDevice());
    freqs->set_requires_grad(trainable);
    const auto q = heads->Narrow(2, 1, 2);
    const auto k = heads->Narrow(2, 3, 1);
    auto [rq, rk] = ApplyRotaryEmbedding(q, k, freqs, true);
    ASSERT_NE(rq->grad_fn(), nullptr);
    ASSERT_NE(rk->grad_fn(), nullptr);
    EXPECT_EQ(rq->grad_fn()->type() == "InterleavedRotaryFunction", fused);
    EXPECT_EQ(rk->grad_fn()->type() == "InterleavedRotaryFunction", fused);
    auto out = rq->Add(rk);
    test::ExpectTensorNear(out, {6, 8, 8, 10, -8, 6, -10, 8}, 0.0f);
    auto dy =
        std::make_shared<Tensor>(out->Dims(), DataType::kFLOAT32, GetDevice());
    dy->Fill(1.0f);
    out->Backward(dy);
    ASSERT_NE(heads->grad(), nullptr);
    auto dx = std::make_shared<Tensor>(heads->grad()->To(DataType::kFLOAT32));
    test::ExpectTensorNear(
        dx, {0, 0, 1, 1, 1, 1, 2, 2, 0, 0, 1, -1, 1, -1, 2, -2}, 0.0f);
    if (trainable) {
      ASSERT_NE(freqs->grad(), nullptr);
      test::ExpectTensorNear(freqs->grad(), {32, -4, 32, -4}, 0.0f);
    } else {
      EXPECT_EQ(freqs->grad(), nullptr);
    }
  };
  check(Mode::kNone, "", false, true);
  check(Mode::kNone, "LinearFunction", false, true);
  check(Mode::kNone, "", true, false);
  check(Mode::kAll, "", false, false);
  check(Mode::kOpsOnly, "", false, false);
  for (const auto *op : {"InterleavedRotaryFunction", "MulFunction",
                         "SplitFunction", "SliceFunction", "StackFunction",
                         "AddFunction", "SubFunction", "NoOpFunction"}) {
    check(Mode::kNone, op, false, false);
  }
}

INFINI_TRAIN_REGISTER_TEST(Qwen3ArchitectureTest);
