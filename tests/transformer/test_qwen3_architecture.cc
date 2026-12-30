#include <stdint.h>

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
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

TEST_P(Qwen3ArchitectureTest, GroupedQueryScoresMatchRepeatedKeys) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA BF16 grouped attention scores";
  }
  auto &feedback = utils::StrideFeedback::Instance();
  const auto forced = feedback.fallback_ops();
  const bool native =
      feedback.fallback_mode() == utils::StrideFallbackMode::kNone &&
      !forced.contains("FoldQueryHeadsFunction") &&
      !forced.contains("GroupedQueryScores") &&
      !forced.contains("MatmulFunction") &&
      !forced.contains("RepeatInterleaveFunction") &&
      !forced.contains("NoOpFunction") && !forced.contains("TransposeFunction");
  using Ptr = std::shared_ptr<Tensor>;
  constexpr int64_t batch = 2, time = 16, groups = 2, width = 24;
  auto sync = [&] {
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  };
  auto make = [&](int64_t length, int64_t rows, int64_t cols, int64_t seed) {
    std::vector<float> data(batch * length * rows * cols);
    // Products and all partial sums fit exactly in FP32, including the
    // reduction across repeated heads in the reference key gradient.
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
      data[i] = static_cast<float>((i * 7 + seed) % 19 - 9) / 8.0f;
    }
    auto x = std::make_shared<Tensor>(
        data.data(), std::vector<int64_t>{batch, length, rows, cols},
        DataType::kFLOAT32, device);
    sync();
    return x;
  };
  auto compare = [&](const Ptr &actual, const Ptr &expected,
                     const std::vector<int64_t> &shape) {
    ASSERT_TRUE(actual && expected);
    ASSERT_EQ(actual->Dims(), shape);
    ASSERT_EQ(expected->Dims(), shape);
    ASSERT_EQ(actual->Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(expected->Dtype(), DataType::kFLOAT32);
    const auto a = actual->To(Device());
    const auto b = expected->To(Device());
    sync();
    const auto *values = static_cast<const float *>(a.DataPtr());
    EXPECT_TRUE(std::equal(values, values + a.NumElements(),
                           static_cast<const float *>(b.DataPtr())));
  };
  for (int64_t n_rep : {1, 2, 3, 4}) {
    SCOPED_TRACE(n_rep);
    const int64_t heads = groups * n_rep;
    const int64_t keys = n_rep == 3 ? 23 : 24;
    auto q =
        make(time, heads, width, 3)->Transpose(1, 2)->Detach()->RequiresGrad();
    auto k =
        make(keys, groups, width, 5)->Transpose(1, 2)->Detach()->RequiresGrad();
    if (native) {
      ASSERT_FALSE(q->IsContiguous());
      ASSERT_FALSE(k->IsContiguous());
    }
    auto ref_q = q->Detach()->RequiresGrad();
    auto ref_k = k->Detach()->RequiresGrad();
    auto dy = std::make_shared<Tensor>(
                  make(time, heads, keys, 11)->To(DataType::kBFLOAT16))
                  ->Transpose(1, 2);
    Ptr scores, reference;
    {
      AutocastGuard guard(device.type(), DataType::kBFLOAT16);
      reference = ref_q->Matmul(RepeatKVHeads(ref_k, n_rep)->Transpose(-2, -1));
      feedback.ResetStats();
      scores = QueryKeyScores(q, k, n_rep);
    }
    if (feedback.enabled()) {
      const auto records = feedback.SnapshotRecords();
      const bool folded =
          std::any_of(records.begin(), records.end(), [](const auto &r) {
            return r.op_type == "GroupedQueryScores" &&
                   r.reason == "fold_query_heads";
          });
      EXPECT_EQ(folded, native && n_rep > 1 && keys % 8 == 0);
    }
    ASSERT_EQ(scores->Dtype(), DataType::kBFLOAT16);
    ASSERT_EQ(reference->Dtype(), DataType::kBFLOAT16);
    compare(std::make_shared<Tensor>(scores->To(DataType::kFLOAT32)),
            std::make_shared<Tensor>(reference->To(DataType::kFLOAT32)),
            {batch, heads, time, keys});
    reference->Backward(dy);
    scores->Backward(dy);
    compare(q->grad(), ref_q->grad(), q->Dims());
    compare(k->grad(), ref_k->grad(), k->Dims());
  }
}

TEST_P(Qwen3ArchitectureTest, SharedValuesMatchRepeatedValuesAndGradients) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA BF16 value sharing";
  }
  RotaryFeedbackGuard guard;
  auto &feedback = guard.feedback;
  feedback.SetFallbackMode(utils::StrideFallbackMode::kNone);
  feedback.SetFallbackOps({});
  using Ptr = std::shared_ptr<Tensor>;
  using Shape = std::vector<int64_t>;
  constexpr int64_t batch = 2, groups = 2, time = 16, width = 24;
  const auto sync = [&] {
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
  };
  const auto make = [&](const Shape &dims, int seed) {
    int64_t count = 1;
    for (const auto d : dims) {
      count *= d;
    }
    std::vector<float> values(count);
    for (int64_t i = 0; i < count; ++i) {
      values[i] = static_cast<float>((i * 7 + seed) % 19 - 9) / 8.0f;
    }
    auto fp32 = std::make_shared<Tensor>(values.data(), dims,
                                         DataType::kFLOAT32, device);
    sync();
    return std::make_shared<Tensor>(fp32->To(DataType::kBFLOAT16));
  };
  const auto compare = [&](const Ptr &x, const Ptr &ref) {
    ASSERT_TRUE(x && ref);
    ASSERT_EQ(x->Dims(), ref->Dims());
    ASSERT_EQ(x->Dtype(), ref->Dtype());
    const auto a = x->To(Device());
    const auto b = ref->To(Device());
    sync();
    const auto *data = static_cast<const uint16_t *>(a.DataPtr());
    EXPECT_TRUE(std::equal(data, data + a.NumElements(),
                           static_cast<const uint16_t *>(b.DataPtr())));
  };
  for (int64_t replicas : {1, 2, 3, 4}) {
    SCOPED_TRACE(replicas);
    const int64_t heads = groups * replicas;
    const int64_t keys = replicas == 3 ? 23 : 32;
    // Use distinct matrices, a nonzero probability offset and a V slice
    // with gaps between consecutive tokens, as in a packed QKV projection.
    auto prob = make({batch + 1, heads, time, keys}, 11)
                    ->Narrow(0, 1, batch)
                    ->Detach()
                    ->RequiresGrad();
    auto v = make({batch, keys, heads + 2 * groups, width}, 5)
                 ->Narrow(2, heads + groups, groups)
                 ->Transpose(1, 2)
                 ->Detach()
                 ->RequiresGrad();
    auto p0 = prob->Detach()->RequiresGrad();
    auto v0 = v->Detach()->RequiresGrad();
    auto dy = make({batch, heads, time, width}, 3)->Transpose(1, 2);
    Ptr out, ref;
    {
      AutocastGuard autocast(device.type(), DataType::kBFLOAT16);
      ref = p0->Matmul(RepeatKVHeads(v0, replicas))
                ->Transpose(1, 2)
                ->Contiguous();
      feedback.ResetStats();
      out = AttentionValues(prob, v, replicas);
    }
    ASSERT_TRUE(out->IsContiguous());
    ASSERT_EQ(out->Dims(), (Shape{batch, time, heads, width}));
    ASSERT_EQ(out->Dtype(), DataType::kBFLOAT16);
    if (feedback.enabled()) {
      const auto records = feedback.SnapshotRecords();
      const bool shared = std::any_of(
          records.begin(), records.end(),
          [](const auto &r) { return r.reason == "shared_value_heads"; });
      EXPECT_EQ(shared, replicas > 1 && keys % 8 == 0);
    }
    compare(out, ref);
    ref->Backward(dy);
    out->Backward(dy);
    compare(prob->grad(), p0->grad());
    compare(v->grad(), v0->grad());
    feedback.SetFallbackOps({"GroupedAttentionValues"});
    feedback.ResetStats();
    {
      AutocastGuard autocast(device.type(), DataType::kBFLOAT16);
      compare(AttentionValues(prob->Detach(), v->Detach(), replicas), ref);
    }
    for (const auto &r : feedback.SnapshotRecords()) {
      EXPECT_NE(r.reason, "shared_value_heads");
    }
    feedback.SetFallbackOps({});
  }
}

TEST_P(Qwen3ArchitectureTest, ScaledMaskedSoftmaxMatchesExplicitStages) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "Checks CUDA BF16 scaled masked softmax";
  }
  RotaryFeedbackGuard guard;
  auto &feedback = guard.feedback;
  feedback.SetFallbackMode(utils::StrideFallbackMode::kNone);
  feedback.SetFallbackOps({});
  using Ptr = std::shared_ptr<Tensor>;
  constexpr int64_t batch = 2, heads = 3, time = 64, keys = 64;
  const std::vector<int64_t> shape{batch, heads, time, keys};
  // The forward scalar rounds to BF16, but its FP32 derivative must not.
  constexpr float scale = 0.137f;
  constexpr int64_t count = batch * heads * time * keys;
  std::vector<float> logits(count), gradients(count);
  for (int64_t i = 0; i < count; ++i) {
    logits[i] = static_cast<float>((i * 7) % 137 - 68) / 5.0f;
    gradients[i] = static_cast<float>((i * 17) % 97 - 48) / 11.0f;
  }
  // Every other column is padding. The last row has all keys visible.
  std::vector<float> masks(time * keys * 2, 1.0f);
  for (int64_t i = 0; i < time * keys; ++i) {
    masks[2 * i + 1] = i % keys > i / keys ? 1.0f : 0.0f;
  }
  auto x = std::make_shared<Tensor>(logits.data(), shape, DataType::kFLOAT32,
                                    device);
  auto scores = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
  scores->set_requires_grad(true);
  auto dy = std::make_shared<Tensor>(gradients.data(), shape,
                                     DataType::kFLOAT32, device);
  auto padded = std::make_shared<Tensor>(
      masks.data(), std::vector<int64_t>{1, 1, time, 2 * keys},
      DataType::kFLOAT32, device);
  auto strided = padded->Slice(3, 1, 2 * keys, 2);
  ASSERT_FALSE(strided->IsContiguous());
  ASSERT_EQ(strided->StorageOffset(), 1);
  auto compare = [&](const Ptr &actual, const Ptr &expected, DataType dtype) {
    ASSERT_TRUE(actual && expected);
    ASSERT_EQ(actual->Dims(), shape);
    ASSERT_EQ(expected->Dims(), shape);
    ASSERT_EQ(actual->Dtype(), dtype);
    ASSERT_EQ(expected->Dtype(), dtype);
    auto as_float = [](const Ptr &t) {
      return t->Dtype() == DataType::kFLOAT32
                 ? t
                 : std::make_shared<Tensor>(t->To(DataType::kFLOAT32));
    };
    const auto got = as_float(actual);
    const auto want = as_float(expected);
    const auto a = got->To(Device());
    const auto b = want->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    const auto *values = static_cast<const float *>(a.DataPtr());
    const auto *reference = static_cast<const float *>(b.DataPtr());
    for (int64_t i = 0; i < count; ++i) {
      ASSERT_EQ(values[i], reference[i]) << "index " << i;
      if (i % keys > (i / keys) % time) {
        ASSERT_EQ(values[i], 0.0f) << "masked index " << i;
      }
    }
  };
  for (const auto &mask : {strided, strided->Contiguous()}) {
    SCOPED_TRACE(mask->IsContiguous());
    feedback.SetFallbackOps({});
    auto scaled = scores * scale;
    auto masked =
        scaled->MaskedFill(mask, std::numeric_limits<float>::lowest());
    auto ref = nn::function::Softmax(masked, -1);
    auto out = ScaledMaskedSoftmax(scores, mask, scale);
    ASSERT_NE(out->grad_fn(), nullptr);
    ASSERT_EQ(out->grad_fn()->type(), "ScaledMaskedSoftmaxFunction");
    compare(out, ref, DataType::kBFLOAT16);
    // Follow the three original backward nodes to inspect the FP32 gradient
    // before the BF16 leaf accumulator rounds it.
    auto dy_bf16 = std::make_shared<Tensor>(dy->To(DataType::kBFLOAT16));
    for (const auto &grad : {dy, dy_bf16}) {
      auto dm = ref->grad_fn()->Backward({grad}).at(0);
      auto ds = masked->grad_fn()->Backward({dm}).at(0);
      auto dx = scaled->grad_fn()->Backward({ds}).at(0);
      const auto grads = out->grad_fn()->Backward({grad});
      ASSERT_EQ(grads.size(), 2);
      EXPECT_EQ(grads[1], nullptr);
      compare(grads[0], dx, grad->Dtype());
    }
    for (const auto *op : {"ScaledMaskedSoftmaxFunction", "MulScalarFunction",
                           "MaskFunction", "SoftmaxFunction"}) {
      SCOPED_TRACE(op);
      feedback.SetFallbackOps({op});
      auto fallback = ScaledMaskedSoftmax(scores, mask, scale);
      ASSERT_NE(fallback->grad_fn(), nullptr);
      EXPECT_EQ(fallback->grad_fn()->type(), "SoftmaxFunction");
      compare(fallback, ref, DataType::kBFLOAT16);
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(Qwen3ArchitectureTest);
