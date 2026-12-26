#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/rotary_layout.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {
class RotaryLayoutTest : public test::InfiniTrainTest {};

TEST_P(RotaryLayoutTest, StridedForwardAndThreeOutputBackward) {
  auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "RotaryHeadForward"}))
    GTEST_SKIP();
  constexpr int64_t b = 2, t = 3, g = 2, d = 4;
  for (int64_t h : {2, 6}) {
    const int64_t channels = (h + 2 * g) * d;
    std::vector<float> raw(b * t * channels * 2);
    for (size_t i = 0; i < raw.size(); ++i)
      raw[i] = (static_cast<int>(i % 23) - 11) * .25f;
    std::vector<float> freq(t * d * 2);
    for (size_t i = 0; i < freq.size(); ++i)
      freq[i] = (static_cast<int>(i % 13) - 6) * .125f;
    auto f =
        std::make_shared<Tensor>(freq.data(), std::vector<int64_t>{t, d / 2, 4},
                                 DataType::kFLOAT32, device)
            ->Slice(2, 1, 4, 2);
    for (bool interleave : {false, true}) {
      for (bool bf16 : {false, true}) {
        auto storage = std::make_shared<Tensor>(
            raw.data(), std::vector<int64_t>{b, t, channels * 2},
            DataType::kFLOAT32, device);
        if (bf16)
          storage = std::make_shared<Tensor>(storage->To(DataType::kBFLOAT16));
        storage->RequiresGrad();
        auto x = storage->Slice(2, 1, 2 * channels, 2);
        ASSERT_FALSE(x->IsContiguous());
        ASSERT_FALSE(f->IsContiguous());
        AutocastGuard amp(device.type(), DataType::kBFLOAT16);
        if (!bf16) amp.Disable();
        auto y = nn::TryRotaryHeadLayout(x, f, {b, t, h, g, d, interleave});
        ASSERT_EQ(y.size(), 3);
        std::vector<std::vector<float>> ref(3), upstream(3);
        for (int j = 0; j < 3; ++j) {
          ref[j].resize(y[j]->NumElements());
          upstream[j].resize(ref[j].size());
          for (size_t i = 0; i < ref[j].size(); ++i)
            upstream[j][i] = (static_cast<int>((i + j) % 9) - 4) * .5f;
        }
        std::vector<float> input_grad(raw.size(), 0.f);
        for (int64_t n = 0; n < b; ++n)
          for (int64_t s = 0; s < t; ++s)
            for (int64_t head = 0; head < h + 2 * g; ++head)
              for (int64_t pair = 0; pair < d / 2; ++pair) {
                const int j = head < h ? 0 : (head < h + g ? 1 : 2);
                const int64_t local =
                    j == 0 ? head : (j == 1 ? head - h : head - h - g);
                auto index = [&](int64_t feature) {
                  if (j == 1) return ((n * g + local) * d + feature) * t + s;
                  return ((n * (j == 0 ? h : g) + local) * t + s) * d + feature;
                };
                const int64_t left = interleave ? 2 * pair : pair;
                const int64_t right = left + (interleave ? 1 : d / 2);
                const auto xl =
                    ((n * t + s) * channels + head * d + left) * 2 + 1;
                const auto xr =
                    ((n * t + s) * channels + head * d + right) * 2 + 1;
                const auto yl = index(left), yr = index(right);
                const auto fi = (s * (d / 2) + pair) * 4;
                const float cos = j == 2 ? 1.f : freq[fi + 1];
                const float sin = j == 2 ? 0.f : freq[fi + 3];
                ref[j][yl] = raw[xl] * cos - raw[xr] * sin;
                ref[j][yr] = raw[xl] * sin + raw[xr] * cos;
                input_grad[xl] = upstream[j][yl] * cos + upstream[j][yr] * sin;
                input_grad[xr] = upstream[j][yr] * cos - upstream[j][yl] * sin;
              }
        for (int j = 0; j < 3; ++j) {
          EXPECT_EQ(y[j]->Dtype(),
                    bf16 ? DataType::kBFLOAT16 : DataType::kFLOAT32);
          auto fp = std::make_shared<Tensor>(y[j]->To(DataType::kFLOAT32));
          test::ExpectTensorFloatEqual(fp, ref[j]);
          auto dy = std::make_shared<Tensor>(upstream[j].data(), y[j]->Dims(),
                                             DataType::kFLOAT32, device);
          if (bf16) dy = std::make_shared<Tensor>(dy->To(DataType::kBFLOAT16));
          y[j]->Backward(dy);
        }
        ASSERT_NE(storage->grad(), nullptr);
        test::ExpectTensorFloatEqual(
            std::make_shared<Tensor>(storage->grad()->To(DataType::kFLOAT32)),
            input_grad);
      }
    }
  }
}

// Q and K are zero. Each row attends uniformly to its pair of adjacent
// tokens. V selects the first two heads, and each is shared by two queries.
// The closed-form gradient checks both the token axis and the repeated heads.
TEST_P(RotaryLayoutTest, GroupedAttentionAccumulatesSharedValueGradients) {
  const auto device = GetDevice();
  if (!Dispatcher::Instance().HasKernel({device.type(), "RotaryHeadForward"}))
    GTEST_SKIP();
  using Shape = std::vector<int64_t>;
  constexpr int64_t b = 2, t = 4, h = 4, kv = 2, d = 8, c = h * d;
  nn::TransformerConfig config;
  config.n_embd = c;
  config.n_head = h;
  config.n_kv_head = kv;
  config.add_bias_linear = false;
  config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
  auto tensor = [&](const std::vector<float>& data, const Shape& shape) {
    return std::make_shared<Tensor>(data.data(), shape, DataType::kFLOAT32,
                                    device);
  };
  std::vector<float> qkv((c + 2 * kv * d) * c), proj(c * c);
  for (int64_t i = 0; i < kv * d; ++i) qkv[(c + kv * d + i) * c + i] = 1;
  for (int64_t i = 0; i < c; ++i) proj[i * c + i] = 1;
  std::vector<float> freq(t * d), mask(t * t);
  for (int64_t i = 0; i < t * d; i += 2) freq[i] = 1;
  for (int64_t i = 0; i < t * t; ++i)
    mask[i] = (i / t) / 2 == (i % t) / 2 ? 1.f : 0.f;
  auto f = tensor(freq, {t, d / 2, 2});
  auto blocked = tensor(mask, {1, 1, t, t}) == 0.f;
  const Shape shape{b, t, c};
  std::vector<float> raw(b * t * c), dy(raw.size()), expected(raw.size()),
      dx(raw.size());
  for (int64_t i = 0; i < b * t * c; ++i) {
    raw[i] = (i * 3) % 17 - 8;
    dy[i] = (i * 7) % 13 - 6;
  }
  for (int64_t i = 0; i < b * t * c; ++i) {
    const auto feature = (i % c) / d / (h / kv) * d + i % d;
    const auto row = i / c;
    for (auto token : {row, row ^ 1}) {
      const auto j = token * c + feature;
      expected[i] += raw[j] * .5f;
      dx[j] += dy[i] * .5f;
    }
  }
  for (auto type : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto attention = std::make_shared<nn::CausalSelfAttention>(config);
    attention->To(device);
    auto state = attention->StateDict();
    state.at("c_attn.weight")->CopyFrom(tensor(qkv, {c + 2 * kv * d, c}));
    state.at("c_proj.weight")->CopyFrom(tensor(proj, {c, c}));
    auto input = tensor(raw, shape)->RequiresGrad();
    AutocastGuard amp(device.type(), type);
    if (type == DataType::kFLOAT32) amp.Disable();
    auto output = (*attention)({input, f, nullptr, blocked}).at(0);
    ASSERT_EQ(output->Dims(), shape);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(output->To(DataType::kFLOAT32)), expected);
    output->Backward(std::make_shared<Tensor>(tensor(dy, shape)->To(type)));
    ASSERT_NE(input->grad(), nullptr);
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(input->grad()->To(DataType::kFLOAT32)), dx);
  }
}

INFINI_TRAIN_REGISTER_TEST(RotaryLayoutTest);
}  // namespace
}  // namespace infini_train
