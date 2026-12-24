#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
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
using TensorPtr = std::shared_ptr<Tensor>;

TensorPtr RotatePairs(const TensorPtr &input, const TensorPtr &freq,
                      bool inverse) {
  return Dispatcher::Instance()
      .GetKernel({input->GetDevice().type(), "InterleavedRotary"})
      .Call<TensorPtr, const TensorPtr &, const TensorPtr &, bool>(input, freq,
                                                                   inverse);
}

class InterleavedRotary : public autograd::Function {
 public:
  explicit InterleavedRotary(bool project)
      : Function("InterleavedRotaryFunction"), project_(project) {}
  bool SupportsStridedInput(const Tensor &) const override { return true; }
  bool SupportsStridedGradOutput(const Tensor &) const override { return true; }

  std::vector<TensorPtr> Forward(const std::vector<TensorPtr> &args) override {
    if (project_)
      return {Dispatcher::Instance().Call<TensorPtr>(
          {args[0]->GetDevice().type(), "RotaryForMatmul"}, args[0], args[1])};
    return {RotatePairs(args[0], args[1], false)};
  }

  void SetupContext(const std::vector<TensorPtr> &args,
                    const std::vector<TensorPtr> &) override {
    ctx_.SaveForBackward({args[1]});
  }

  std::vector<TensorPtr> Backward(
      const std::vector<TensorPtr> &grads) override {
    auto dy = grads.at(0);
    if (dy->Dtype() != DataType::kFLOAT32 && dy->Dtype() != DataType::kBFLOAT16)
      dy = std::make_shared<Tensor>(dy->ToData(DataType::kFLOAT32));
    return {RotatePairs(dy, ctx_.GetSavedTensors().at(0), true), nullptr};
  }

 private:
  bool project_;
};
}  // namespace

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
                     bool rotary_interleaved, bool project) {
  const auto &x_shape = xq->Dims();  // (B, T, H, D)
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
  auto cos_sin = freqs_cis->View(target_shape);  // -> (1, T, 1, D/2, 2)

  const std::vector<int64_t> frequency_shape{1, T, 1, D / 2};
  const auto compatible = [&](const TensorPtr &x) {
    return x->GetDevice() == freqs_cis->GetDevice() && x->Dims().size() == 4 &&
           x->Dims()[1] == T && x->Dims()[3] == D && x->NumElements() > 0 &&
           (x->Dtype() == DataType::kBFLOAT16 ||
            x->Dtype() == DataType::kFLOAT32);
  };
  if (rotary_interleaved && xq->GetDevice().IsCUDA() && D % 2 == 0 &&
      freqs_cis->IsContiguous() && freqs_cis->Dtype() == DataType::kFLOAT32 &&
      !freqs_cis->requires_grad() && compatible(xq) && compatible(xk)) {
    auto rotate = [&](const TensorPtr &x) {
      return std::make_shared<InterleavedRotary>(project)->Apply(
          {x, freqs_cis})[0];
    };
    return {rotate(xq), rotate(xk)};
  }
  auto cos = cos_sin->Slice(-1, 0, 1)->View(frequency_shape);
  auto sin = cos_sin->Slice(-1, 1, 2)->View(frequency_shape);

  auto slice_pair = [rotary_interleaved](const std::shared_ptr<Tensor> &x) {
    const auto dim = x->Dims().back();
    if (rotary_interleaved) {
      auto pairs = x->Dims();
      pairs.back() = dim / 2;
      pairs.push_back(2);
      auto parts = x->View(pairs)->Split(1, -1);
      return std::make_pair(parts[0]->Squeeze(-1), parts[1]->Squeeze(-1));
    }
    auto parts = x->Split({dim / 2, dim - dim / 2}, -1);
    return std::make_pair(parts[0], parts[1]);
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
