#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <limits>
#include <memory>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"

namespace infini_train {
namespace {
constexpr double kTwoPi = 6.28318530717958647692;

// Llama 3 frequency scaling (matches Meta `apply_scaling` / HF
// `_compute_llama3_parameters`) and cos/sin table generation in fp64 on CPU.
// Computing cos/sin in fp64 on host avoids CUDA fast-math __cosf/__sinf range-
// reduction error at large positions (e.g. pos >= 8192) and guarantees exact
// cross-device parity; runs once at initialization.
std::shared_ptr<Tensor> BuildScaledFreqsCis(int64_t dim, int64_t end,
                                            float theta, float scale_factor,
                                            float low_freq_factor,
                                            float high_freq_factor,
                                            float old_context_len,
                                            Device device) {
  CHECK_GE(end, 0) << "PrecomputeFreqsCis requires non-negative end";
  CHECK_EQ(dim % 2, 0) << "PrecomputeFreqsCis requires even head dim";
  CHECK_GT(theta, 0.0f) << "rope_theta must be positive";
  CHECK_GT(scale_factor, 0.0f) << "rope scale_factor must be positive";
  CHECK_GT(old_context_len, 0.0f) << "rope old_context_len must be positive";
  CHECK_GT(low_freq_factor, 0.0f) << "rope low_freq_factor must be positive";
  CHECK_GT(high_freq_factor, low_freq_factor)
      << "rope high_freq_factor must be greater than low_freq_factor";

  const double low_freq_wavelen =
      static_cast<double>(old_context_len) / low_freq_factor;
  const double high_freq_wavelen =
      static_cast<double>(old_context_len) / high_freq_factor;
  const double factor = static_cast<double>(scale_factor);
  const double old_ctx = static_cast<double>(old_context_len);
  const double low_f = static_cast<double>(low_freq_factor);
  const double high_f = static_cast<double>(high_freq_factor);
  const double base = static_cast<double>(theta);

  const int64_t n_freq = dim / 2;
  std::vector<double> scaled_freqs(n_freq);
  for (int64_t i = 0; i < n_freq; ++i) {
    const double exponent = static_cast<double>(2 * i) / dim;
    const double freq = 1.0 / std::pow(base, exponent);
    const double wavelen = kTwoPi / freq;
    double out_freq = freq;
    if (wavelen < high_freq_wavelen) {
      out_freq = freq;
    } else if (wavelen > low_freq_wavelen) {
      out_freq = freq / factor;
    } else {
      const double smooth = (old_ctx / wavelen - low_f) / (high_f - low_f);
      out_freq = (1.0 - smooth) * (freq / factor) + smooth * freq;
    }
    scaled_freqs[i] = out_freq;
  }

  std::vector<float> table(static_cast<size_t>(end * n_freq) * 2);
  for (int64_t pos = 0; pos < end; ++pos) {
    const double p = static_cast<double>(pos);
    const size_t row_base = static_cast<size_t>(pos * n_freq) * 2;
    for (int64_t i = 0; i < n_freq; ++i) {
      const double angle = p * scaled_freqs[i];
      table[row_base + static_cast<size_t>(i) * 2] =
          static_cast<float>(std::cos(angle));
      table[row_base + static_cast<size_t>(i) * 2 + 1] =
          static_cast<float>(std::sin(angle));
    }
  }

  auto freqs_cis_cpu = std::make_shared<Tensor>(
      table.data(), std::vector<int64_t>{end, n_freq, 2}, DataType::kFLOAT32);
  if (device.type() == Device::DeviceType::kCPU) {
    return freqs_cis_cpu;
  }
  return std::make_shared<Tensor>(freqs_cis_cpu->To(device));
}
}  // namespace

std::shared_ptr<Tensor> PrecomputeFreqsCis(
    int64_t dim, int64_t end, float theta, bool use_scaled, Device device,
    float scale_factor, float low_freq_factor, float high_freq_factor,
    float old_context_len) {
  auto dtype = DataType::kFLOAT32;
  CHECK_GE(dim, 2) << "dim must be >= 2 for slicing";

  if (use_scaled) {
    return BuildScaledFreqsCis(dim, end, theta, scale_factor, low_freq_factor,
                               high_freq_factor, old_context_len, device);
  }
  auto arange = nn::init::Arange(0, dim, dtype, device)->Slice(0, 0, dim, 2);
  auto freqs = 1.0f / nn::function::Pow(theta, arange / float(dim));
  auto t = nn::init::Arange(0, end, dtype, device);
  // (end, dim / 2)
  auto freqs_outer = t->Outer(freqs);
  auto cos = nn::function::Cos(freqs_outer);
  auto sin = nn::function::Sin(freqs_outer);
  // NOTE(zbl): torch script uses cis expression, here use stack
  // (end, dim / 2, 2)
  auto freqs_cis =
      nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{cos, sin}, -1)
          ->Contiguous();

  return freqs_cis;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbedding(const std::shared_ptr<Tensor> &xq,
                     const std::shared_ptr<Tensor> &xk,
                     const std::shared_ptr<Tensor> &freqs_cis,
                     bool rotary_interleaved) {
  const auto &x_shape = xq->Dims();  // (B, T, H, D)
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
  auto cos_sin = freqs_cis->View(target_shape);  // -> (1, T, 1, D/2, 2)

  auto cos = cos_sin->Slice(-1, 0, 1, 1)->Squeeze(-1);  // (1, T, 1, D/2)
  auto sin = cos_sin->Slice(-1, 1, 2, 1)->Squeeze(-1);  // (1, T, 1, D/2)

  auto slice_pair = [rotary_interleaved](const std::shared_ptr<Tensor> &x) {
    const auto dim = x->Dims().back();
    if (rotary_interleaved) {
      return std::make_pair(x->Slice(-1, 0, dim, 2), x->Slice(-1, 1, dim, 2));
    }
    return std::make_pair(x->Slice(-1, 0, dim / 2), x->Slice(-1, dim / 2, dim));
  };

  auto rotate = [&](const std::shared_ptr<Tensor> &x) {
    auto [left, right] = slice_pair(x);
    auto rotated_left = left * cos - right * sin;
    auto rotated_right = left * sin + right * cos;
    if (rotary_interleaved) {
      return nn::function::Stack(
                 std::vector<std::shared_ptr<Tensor>>{rotated_left,
                                                      rotated_right},
                 -1)
          ->Flatten(-2);
    }
    return nn::function::Concat(
        std::vector<std::shared_ptr<Tensor>>{rotated_left, rotated_right}, -1);
  };

  return {rotate(xq), rotate(xk)};
}

std::shared_ptr<Tensor> RepeatKVHeads(const std::shared_ptr<Tensor> &x,
                                      int64_t n_rep) {
  if (n_rep == 1) {
    return x;
  }

  const auto &shape = x->Dims();
  const int64_t B = shape[0], H = shape[1], T = shape[2], D = shape[3];
  return x->View({B, H, 1, T, D})
      ->RepeatInterleave(n_rep, 2)
      ->Contiguous()
      ->View({B, H * n_rep, T, D});
}

std::shared_ptr<Tensor> ScaledDotProductAttention(
    const std::shared_ptr<Tensor> &q, const std::shared_ptr<Tensor> &k,
    const std::shared_ptr<Tensor> &v, int64_t num_gqa_groups,
    const std::shared_ptr<Tensor> &mask) {
  const int64_t num_q_heads = q->Dims()[1];
  CHECK_EQ(k->Dims()[1], num_gqa_groups);
  CHECK_EQ(v->Dims()[1], num_gqa_groups);
  CHECK_EQ(num_q_heads % num_gqa_groups, 0);
  const int64_t n_rep = num_q_heads / num_gqa_groups;
  // TODO(zbl): Replace the materialized GQA repeat with a kernel that consumes
  //            KV heads directly.
  auto k_for_attn = RepeatKVHeads(k, n_rep);
  auto v_for_attn = RepeatKVHeads(v, n_rep);
  const float scale = static_cast<float>(
      1.0 / std::sqrt(static_cast<double>(q->Dims().back())));
  auto scores = q->Matmul(k_for_attn->Transpose(-2, -1)) * scale;
  if (mask) {
    scores = scores->MaskedFill(mask, std::numeric_limits<float>::lowest());
  }
  auto probs = nn::function::Softmax(scores, -1);
  return probs->Matmul(v_for_attn);
}
}  // namespace infini_train
