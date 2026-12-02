#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <initializer_list>
#include <limits>
#include <memory>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"

namespace infini_train {
namespace {
using TensorList = std::vector<std::shared_ptr<Tensor>>;

class RotaryEmbedding : public autograd::Function {
 public:
  explicit RotaryEmbedding(bool interleaved)
      : Function("RotaryEmbeddingFunction"), interleaved_(interleaved) {}

  TensorList Forward(const TensorList &inputs) override {
    return {Rotate(inputs.at(0), inputs.at(1), false)};
  }
  void SetupContext(const TensorList &inputs, const TensorList &) override {
    ctx_.SaveForBackward({inputs.at(1)});
  }
  TensorList Backward(const TensorList &grads) override {
    return {Rotate(grads.at(0), ctx_.GetSavedTensors().at(0), true), nullptr};
  }

 private:
  std::shared_ptr<Tensor> Rotate(const std::shared_ptr<Tensor> &input,
                                 const std::shared_ptr<Tensor> &freqs,
                                 bool inverse) const {
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {input->GetDevice().type(), "Rotary"}, input, freqs, interleaved_,
        inverse);
  }
  bool interleaved_;
};
class SplitQKV final : public autograd::Function {
 public:
  SplitQKV(int64_t heads, int64_t kv, int64_t dim)
      : Function("SplitQKVFunction"), heads_(heads), kv_(kv), dim_(dim) {}
  TensorList Forward(const TensorList &inputs) override {
    const auto &input = inputs.at(0);
    CHECK_EQ(input->Dims().at(2), (heads_ + 2 * kv_) * dim_);
    TensorList outputs;
    int64_t start = 0;
    for (auto count : {heads_, kv_, kv_}) {
      const auto end = start + count * dim_;
      outputs.push_back(
          input->Slice(2, start, end)
              ->View({input->Dims()[0], input->Dims()[1], count, dim_}));
      start = end;
    }
    return outputs;
  }
  TensorList Backward(const TensorList &grads) override {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {Device::DeviceType::kCUDA, "ConcatQKV"}, grads, heads_, kv_, dim_)};
  }

 private:
  bool AcceptsMissingOutputGrads() const override { return true; }
  int64_t heads_, kv_, dim_;
};
}  // namespace
std::vector<std::shared_ptr<Tensor>> SplitAttentionQKV(
    const std::shared_ptr<Tensor> &input, int64_t heads, int64_t groups,
    int64_t dim) {
  auto split = std::make_shared<SplitQKV>(heads, groups, dim);
  if (input->GetDevice().type() == Device::DeviceType::kCUDA &&
      (input->Dtype() == DataType::kFLOAT32 ||
       input->Dtype() == DataType::kBFLOAT16))
    return split->Apply({input});
  return split->Forward({input});
}
std::shared_ptr<Tensor> PrecomputeFreqsCis(int64_t dim, int64_t end,
                                           float theta, bool use_scaled,
                                           Device device) {
  auto dtype = DataType::kFLOAT32;
  CHECK_GE(dim, 2) << "dim must be >= 2 for slicing";

  auto arange = nn::init::Arange(0, dim, dtype, device)->Slice(0, 0, dim, 2);
  auto freqs = 1.0f / nn::function::Pow(theta, arange / float(dim));
  // TODO(zbl): use_scaled
  // if (use_scaled) {
  //     freqs = ApplyScaling(freqs, 8192.0f);
  // }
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
  if (xq->GetDevice().type() == Device::DeviceType::kCUDA &&
      freqs_cis->Dtype() == DataType::kFLOAT32 && !freqs_cis->requires_grad()) {
    auto rotate = [&](const auto &input) {
      return std::make_shared<RotaryEmbedding>(rotary_interleaved)
          ->Apply({input, freqs_cis})[0];
    };
    return {rotate(xq), rotate(xk)};
  }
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
