#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

namespace infini_train {
namespace {

class AttentionSoftmax final : public autograd::Function {
 public:
  using Tensors = std::vector<std::shared_ptr<Tensor>>;
  static constexpr char kType[] = "ScaledMaskedSoftmaxFunction";

  explicit AttentionSoftmax(float scale) : Function(kType), scale_(scale) {}

  Tensors Forward(const Tensors &inputs) override {
    const auto device = inputs[0]->GetDevice().type();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "ScaledMaskedSoftmaxForward"}, inputs[0], inputs[1], scale_)};
  }

  void SetupContext(const Tensors &inputs, const Tensors &outputs) override {
    ctx_.SaveForBackward({outputs[0], inputs[1]});
  }

  Tensors Backward(const Tensors &grads) override {
    const auto saved = ctx_.GetSavedTensors();
    auto dy = grads.at(0);
    const auto device = dy->GetDevice().type();
    if (!dy->IsContiguous()) {
      dy = dy->Detach()->Contiguous();
    }
    auto &dispatch = Dispatcher::Instance();
    if (dy->Dtype() == DataType::kFLOAT32) {
      return {dispatch.Call<std::shared_ptr<Tensor>>(
                  {device, "ScaledMaskedSoftmaxBackward"}, dy, saved[0],
                  saved[1], scale_),
              nullptr};
    }
    // A BF16 upstream gradient needs the original rounding at every node.
    auto dmask = dispatch.Call<std::shared_ptr<Tensor>>(
        {device, "SoftmaxBackward"}, dy, saved[0], int64_t{-1});
    auto mask =
        saved[1]->IsContiguous() ? saved[1] : saved[1]->Detach()->Contiguous();
    auto dx = dispatch.Call<std::shared_ptr<Tensor>>({device, "MaskBackward"},
                                                     dmask, mask);
    return {dispatch.Call<std::shared_ptr<Tensor>>(
                {device, "MulScalarBackward"}, dx, scale_),
            nullptr};
  }

 private:
  float scale_;
};

// Matmul saves just the needed operands. The first is a folded probability
// view [B,G,R*T,S], the second is the compact value tensor [B,G,S,D].
// The forward kernel writes projection order. Backward restores head order
// and computes dP and dV using the existing BF16/FP32 matmul implementation.
class GroupedValueProduct final : public autograd::Matmul {
 public:
  using Tensors = std::vector<std::shared_ptr<Tensor>>;
  explicit GroupedValueProduct(int64_t replicas) : replicas_(replicas) {}

  Tensors Forward(const Tensors &inputs) override {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {inputs[0]->GetDevice().type(), "GroupedValueForward"}, inputs[0],
        inputs[1], replicas_)};
  }

  Tensors Backward(const Tensors &grads) override {
    auto dy = grads.at(0)->Transpose(1, 2);
    // Cast the strided view directly, before folding the head and time axes.
    if (dy->Dtype() != DataType::kBFLOAT16) {
      dy = std::make_shared<Tensor>(dy->To(DataType::kBFLOAT16));
    }
    const auto &s = dy->Dims();
    auto folded = dy->Reshape({s[0], s[1] / replicas_, s[2] * replicas_, s[3]});
    return autograd::Matmul::Backward({folded});
  }

 private:
  int64_t replicas_;
};

// A transposed query cannot generally merge head and time axes. Move the
// existing matmul autocast before this view so that no FP32 pack is needed.
// The input is FP32 and its gradient from CUDA BF16 matmul is also FP32.
class FoldQueryHeads final : public autograd::Function {
 public:
  static constexpr char kType[] = "FoldQueryHeadsFunction";
  using Tensors = std::vector<std::shared_ptr<Tensor>>;

  explicit FoldQueryHeads(int64_t replicas)
      : Function(kType), replicas_(replicas) {}

  Tensors Forward(const Tensors &inputs) override {
    auto query = inputs.at(0);
    original_ = query->Dims();
    GetCurrentAutocastContext().Autocast("Matmul", query);
    CHECK(query->Dtype() == DataType::kBFLOAT16 && query->IsContiguous());
    return {query->View({original_[0], original_[1] / replicas_,
                         original_[2] * replicas_, original_[3]})};
  }

  Tensors Backward(const Tensors &grads) override {
    return {grads.at(0)->Reshape(original_)};
  }

 private:
  int64_t replicas_;
  std::vector<int64_t> original_;
};

// The two channels are views into an interleaved Q or K head. Widen them
// while reading, instead of casting each component once for each product.
class InterleavedRotary final : public autograd::Function {
 public:
  static constexpr char kType[] = "InterleavedRotaryFunction";
  using Tensors = std::vector<std::shared_ptr<Tensor>>;

  InterleavedRotary() : Function(kType) {}

  Tensors Forward(const Tensors &inputs) override {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {inputs[0]->GetDevice().type(), "InterleavedRotary"}, inputs[0],
        inputs[1], false)};
  }

  void SetupContext(const Tensors &inputs, const Tensors &) override {
    // The input gradient only uses the rotation. Do not pin QKV storage.
    ctx_.SaveForBackward({inputs[1]});
  }

  Tensors Backward(const Tensors &grads) override {
    auto grad = grads.at(0);
    if (grad->Dtype() != DataType::kFLOAT32 &&
        grad->Dtype() != DataType::kBFLOAT16) {
      grad = std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
    }
    const auto saved = ctx_.GetSavedTensors();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {grad->GetDevice().type(), "InterleavedRotary"}, grad,
                saved.at(0), true),
            nullptr};
  }
};

bool CanRotatePairs(const Tensor &x, const Tensor &freqs) {
  const auto &s = x.Dims();
  const auto &f = freqs.Dims();
  return x.GetDevice().IsCUDA() && x.GetDevice() == freqs.GetDevice() &&
         x.Dtype() == DataType::kBFLOAT16 &&
         freqs.Dtype() == DataType::kFLOAT32 && !freqs.requires_grad() &&
         freqs.IsContiguous() && s.size() == 4 && f.size() == 3 && s[0] > 0 &&
         s[0] <= 65535 && s[1] > 0 && s[1] <= 65535 && s[2] > 0 && s[3] > 0 &&
         s[3] % 2 == 0 && s[2] <= std::numeric_limits<int>::max() / s[3] &&
         f[0] == s[1] && f[1] == s[3] / 2 && f[2] == 2;
}

bool AllowRotaryFusion(Device::DeviceType device) {
  const auto &feedback = utils::StrideFeedback::Instance();
  if (!feedback.AcceptsStridedForward(InterleavedRotary::kType, device) ||
      !feedback.AcceptsStridedBackward(InterleavedRotary::kType, device) ||
      !feedback.AcceptsStridedForward("MulFunction", device)) {
    return false;
  }
  // A request to inspect an operation in the original graph must not be
  // hidden by fusion. Unrelated per-operator overrides can stay active.
  const auto forced = feedback.fallback_ops();
  return forced.empty() ||
         (!forced.contains("AddFunction") && !forced.contains("SubFunction") &&
          !forced.contains("StackFunction") &&
          !forced.contains("NoOpFunction") &&
          !forced.contains("SplitFunction") &&
          !forced.contains("SliceFunction"));
}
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
                     bool rotary_interleaved) {
  if (rotary_interleaved && CanRotatePairs(*xq, *freqs_cis) &&
      CanRotatePairs(*xk, *freqs_cis) &&
      AllowRotaryFusion(xq->GetDevice().type())) {
    auto rotate_pairs = [&](const std::shared_ptr<Tensor> &x) {
      return std::make_shared<InterleavedRotary>()->Apply({x, freqs_cis})[0];
    };
    return {rotate_pairs(xq), rotate_pairs(xk)};
  }
  const auto &x_shape = xq->Dims();  // (B, T, H, D)
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
  auto cos_sin = freqs_cis->View(target_shape);  // -> (1, T, 1, D/2, 2)

  auto cos = cos_sin->Slice(-1, 0, 1, 1)->Squeeze(-1);  // (1, T, 1, D/2)
  auto sin = cos_sin->Slice(-1, 1, 2, 1)->Squeeze(-1);  // (1, T, 1, D/2)

  auto slice_pair = [rotary_interleaved](const std::shared_ptr<Tensor> &x) {
    CHECK_EQ(x->Dims().back() % 2, 0) << "RoPE needs pairs of channels";
    // Split both components in one view operation so backward can write
    // each element once instead of summing two zero-padded slice gradients.
    if (rotary_interleaved) {
      auto shape = x->Dims();
      shape.back() /= 2;
      shape.push_back(2);
      auto pair = x->View(shape)->Chunk(2, -1);
      return std::make_pair(pair[0]->Squeeze(-1), pair[1]->Squeeze(-1));
    }
    auto halves = x->Chunk(2, -1);
    return std::make_pair(halves[0], halves[1]);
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
      ->View({B, H * n_rep, T, D});
}

std::shared_ptr<Tensor> QueryKeyScores(const std::shared_ptr<Tensor> &q,
                                       const std::shared_ptr<Tensor> &k,
                                       int64_t n_rep) {
  const auto &x = q->Dims();
  const auto &y = k->Dims();
  CHECK_EQ(x.size(), 4);
  CHECK_EQ(y.size(), 4);
  CHECK_GT(n_rep, 0);
  CHECK_EQ(x[0], y[0]);
  CHECK_EQ(x[3], y[3]);
  CHECK_EQ(x[1] % n_rep, 0);
  CHECK_EQ(x[1] / n_rep, y[1]);
  const auto device = q->GetDevice();
  const auto cast = GetCurrentAutocastContext();
  auto &feedback = utils::StrideFeedback::Instance();
  if (n_rep > 1 && device.IsCUDA() && k->GetDevice() == device &&
      cast.enabled && cast.device_type == device.type() &&
      cast.autocast_dtype == DataType::kBFLOAT16 &&
      q->Dtype() == DataType::kFLOAT32 && k->Dtype() == DataType::kFLOAT32 &&
      x[0] > 0 && x[1] > 0 && x[2] > 0 && y[2] > 0 && x[3] > 0 &&
      x[2] % 8 == 0 && y[2] % 8 == 0 && x[3] % 8 == 0 &&
      x[2] <= std::numeric_limits<int>::max() / n_rep &&
      feedback.AcceptsStridedForward(FoldQueryHeads::kType, device.type()) &&
      feedback.AcceptsStridedBackward(FoldQueryHeads::kType, device.type()) &&
      feedback.AcceptsStridedForward("MatmulFunction", device.type()) &&
      feedback.AcceptsStridedForward("RepeatInterleaveFunction",
                                     device.type()) &&
      !feedback.ShouldUseLegacyViewOp("GroupedQueryScores", device.type()) &&
      !feedback.ShouldUseLegacyViewOp("TransposeFunction", device.type()) &&
      !feedback.ShouldUseLegacyViewOp("NoOpFunction", device.type())) {
    // [B, G*R, T, D] -> [B, G, R*T, D]. The key is cast once per KV
    // head. Its FP32 gradient is accumulated over R*T by the same GEMM.
    auto folded = std::make_shared<FoldQueryHeads>(n_rep)->Apply({q})[0];
    auto scores = folded->Matmul(k->Transpose(-2, -1));
    feedback.Record("GroupedQueryScores", "forward", device.type(),
                    utils::StrideSupportStatus::kDirectStrided,
                    "fold_query_heads", q->Dims(), q->Strides(),
                    q->StorageOffset());
    return scores->View({x[0], x[1], x[2], y[2]});
  }
  return q->Matmul(RepeatKVHeads(k, n_rep)->Transpose(-2, -1));
}

std::shared_ptr<Tensor> AttentionValues(const std::shared_ptr<Tensor> &prob,
                                        const std::shared_ptr<Tensor> &v,
                                        int64_t n_rep) {
  const auto &p = prob->Dims();
  const auto &s = v->Dims();
  CHECK_EQ(p.size(), 4);
  CHECK_EQ(s.size(), 4);
  CHECK_GT(n_rep, 0);
  CHECK_EQ(p[0], s[0]);
  CHECK_EQ(p[1] % n_rep, 0);
  CHECK_EQ(p[1] / n_rep, s[1]);
  CHECK_EQ(p[3], s[2]);
  const auto device = prob->GetDevice();
  const auto cast = GetCurrentAutocastContext();
  auto &feedback = utils::StrideFeedback::Instance();
  constexpr auto kMax = std::numeric_limits<int>::max();
  if (n_rep > 1 && device.IsCUDA() && v->GetDevice() == device &&
      cast.enabled && cast.device_type == device.type() &&
      cast.autocast_dtype == DataType::kBFLOAT16 &&
      prob->Dtype() == DataType::kBFLOAT16 &&
      v->Dtype() == DataType::kBFLOAT16 && prob->IsContiguous() &&
      prob->StorageOffset() % 8 == 0 &&
      (!v->IsContiguous() || v->StorageOffset() % 8 == 0) && p[0] > 0 &&
      p[1] > 0 && p[2] > 0 && p[3] > 0 && s[3] > 0 && p[0] <= kMax / p[1] &&
      p[2] <= kMax / n_rep && p[3] <= kMax && s[3] <= kMax / p[1] &&
      p[2] % 8 == 0 && p[3] % 8 == 0 && s[3] % 8 == 0 &&
      feedback.AcceptsStridedForward("MatmulFunction", device.type()) &&
      feedback.AcceptsStridedBackward("MatmulFunction", device.type()) &&
      feedback.AcceptsStridedForward("RepeatInterleaveFunction",
                                     device.type()) &&
      !feedback.ShouldUseLegacyViewOp("GroupedAttentionValues",
                                      device.type()) &&
      !feedback.ShouldUseLegacyViewOp("TransposeFunction", device.type()) &&
      !feedback.ShouldUseLegacyViewOp("NoOpFunction", device.type()) &&
      !feedback.ShouldUseLegacyViewOp("MakeContiguousFunction",
                                      device.type()) &&
      Dispatcher::Instance().HasKernel(
          {device.type(), "GroupedValueForward"})) {
    auto folded = prob->View({p[0], s[1], n_rep * p[2], p[3]});
    // Compact once per KV head. Saving a slice directly would retain the
    // full QKV allocation throughout backward.
    auto values = v->IsContiguous() ? v : v->Contiguous();
    auto product = std::make_shared<GroupedValueProduct>(n_rep);
    auto output = product->Apply({folded, values})[0];
    feedback.Record("GroupedAttentionValues", "forward", device.type(),
                    utils::StrideSupportStatus::kDirectStrided,
                    "shared_value_heads", values->Dims(), values->Strides(),
                    values->StorageOffset());
    return output;
  }
  return prob->Matmul(RepeatKVHeads(v, n_rep))->Transpose(1, 2)->Contiguous();
}

std::shared_ptr<Tensor> ScaledMaskedSoftmax(
    const std::shared_ptr<Tensor> &scores, const std::shared_ptr<Tensor> &mask,
    float scale) {
  const auto &s = scores->Dims();
  const auto &m = mask->Dims();
  const auto device = scores->GetDevice();
  auto &feedback = utils::StrideFeedback::Instance();
  if (device.IsCUDA() && mask->GetDevice() == device &&
      !mask->requires_grad() && scores->Dtype() == DataType::kBFLOAT16 &&
      mask->Dtype() == DataType::kFLOAT32 && scores->IsContiguous() &&
      s.size() == 4 && s[3] == 64 && m.size() == 4 && m[0] == 1 && m[1] == 1 &&
      m[2] == s[2] && m[3] == s[3] && scores->NumElements() > 0 &&
      scores->NumElements() / 64 <= std::numeric_limits<int>::max() &&
      feedback.AcceptsStridedForward(AttentionSoftmax::kType, device.type()) &&
      feedback.AcceptsStridedForward("MulScalarFunction", device.type()) &&
      !feedback.ShouldUseLegacyViewOp("MaskFunction", device.type()) &&
      !feedback.ShouldUseLegacyViewOp("SoftmaxFunction", device.type()) &&
      Dispatcher::Instance().HasKernel(
          {device.type(), "ScaledMaskedSoftmaxForward"}) &&
      Dispatcher::Instance().HasKernel(
          {device.type(), "ScaledMaskedSoftmaxBackward"})) {
    feedback.Record(AttentionSoftmax::kType, "forward", device.type(),
                    utils::StrideSupportStatus::kDirectStrided,
                    "scaled_mask_direct", mask->Dims(), mask->Strides(),
                    mask->StorageOffset());
    return std::make_shared<AttentionSoftmax>(scale)->Apply({scores, mask})[0];
  }
  auto masked =
      (scores * scale)->MaskedFill(mask, std::numeric_limits<float>::lowest());
  return nn::function::Softmax(masked, -1);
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
