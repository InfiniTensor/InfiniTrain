#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
// The mixed BF16/FP32 products already widen each component to FP32. Share
// that exact conversion between sin and cos consumers. Keep the original
// FP32 compute gradient until its existing leaf boundary.
class RotaryInputPromotion final : public autograd::Function {
 public:
  RotaryInputPromotion()
      : Function("RotaryInputPromotionFunction", GradPolicy::kStrided) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    return {std::make_shared<Tensor>(inputs[0]->To(DataType::kFLOAT32))};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override {
    return grads;
  }
};

// The optional provider advertises a separate capability for this operation.
// Do not change packing for the legacy dense kernels or for other backends.
bool HasStridedRotary(Device device) {
  return device.IsPrivateUse1() && Dispatcher::Instance().HasKernel(
                                       {device.type(), "StridedRotaryPairs"});
}

// For constant frequencies the Jacobian is a block diagonal rotation. Only
// frequencies must be saved, and Q and K may be consumed independently.
class RotaryPairs final : public autograd::Function {
 public:
  explicit RotaryPairs(bool interleaved)
      : Function("RotaryPairsFunction", GradPolicy::kStrided),
        interleaved_(interleaved) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    ctx_.SaveForBackward({inputs[1]});
    return {Run(inputs[0], inputs[1], false)};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override {
    auto grad = grads[0];
    if (grad->Dtype() != DataType::kFLOAT32 &&
        grad->Dtype() != DataType::kBFLOAT16) {
      grad = std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
    }
    return {Run(grad, ctx_.GetSavedTensors().at(0), true), nullptr};
  }

 private:
  std::shared_ptr<Tensor> Run(const std::shared_ptr<Tensor> &x,
                              const std::shared_ptr<Tensor> &freqs,
                              bool backward) const {
    const auto device = x->GetDevice();
    if (HasStridedRotary(device)) {
      // Consume the saved views directly. Dispatcher::Call would pack them
      // when StridedCopy is missing on an older external backend.
      return Dispatcher::Instance()
          .GetKernel({device.type(), "StridedRotaryPairs"})
          .Call<std::shared_ptr<Tensor>>(x, freqs, interleaved_, backward);
    }
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {x->GetDevice().type(), "RotaryPairs"}, x, freqs, interleaved_,
        backward);
  }
  bool interleaved_;
};

bool CanRotate(const Tensor &x, const Tensor &freqs) {
  const auto &d = x.Dims();
  const auto &f = freqs.Dims();
  return d.size() == 4 && d[3] > 0 && d[3] % 2 == 0 && f.size() == 3 &&
         f[0] == d[1] && f[1] == d[3] / 2 && f[2] == 2 &&
         x.GetDevice() == freqs.GetDevice() &&
         (x.Dtype() == DataType::kFLOAT32 || x.Dtype() == DataType::kBFLOAT16);
}

const char *RotaryFallbackReason(const Tensor &q, const Tensor &k,
                                 const Tensor &freqs) {
  if (freqs.requires_grad()) {
    return "trainable frequencies";
  }
  if (freqs.Dtype() != DataType::kFLOAT32) {
    return "frequency dtype is not FP32";
  }
  if (!CanRotate(q, freqs) || !CanRotate(k, freqs)) {
    return "unsupported shape, device or dtype";
  }
  if (std::getenv("INFINI_TRAIN_DISABLE_FUSED_ROPE") != nullptr) {
    return "disabled by environment";
  }
  if (!HasStridedRotary(q.GetDevice()) &&
      !Dispatcher::Instance().HasKernel(
          {q.GetDevice().type(), "RotaryPairs"})) {
    return "backend kernel unavailable";
  }
  return nullptr;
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
  // Trainable frequencies need the full graph to compute their gradient.
  const auto *reason = RotaryFallbackReason(*xq, *xk, *freqs_cis);
  feedback::StrideFeedback::Instance().RecordDecision(
      "ApplyRotaryEmbedding", reason ? reason : "fused");
  if (!reason) {
    auto apply = [&](const std::shared_ptr<Tensor> &x) {
      return std::make_shared<RotaryPairs>(rotary_interleaved)
          ->Apply({x, freqs_cis})[0];
    };
    return {apply(xq), apply(xk)};
  }
  const auto &x_shape = xq->Dims();  // (B, T, H, D)
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
  auto cos_sin = freqs_cis->View(target_shape);  // -> (1, T, 1, D/2, 2)

  auto cos = cos_sin->Slice(-1, 0, 1, 1)->Squeeze(-1);  // (1, T, 1, D/2)
  auto sin = cos_sin->Slice(-1, 1, 2, 1)->Squeeze(-1);  // (1, T, 1, D/2)

  // A dense-only backend would repack these two views for every Q/K product
  // and again in backward. Share differentiable copies within this call.
  const auto device = xq->GetDevice();
  const bool pack_once =
      device.IsPrivateUse1() &&
      !Dispatcher::Instance().HasKernel({device.type(), "StridedCopy"});
  if (pack_once) {
    cos = cos->Contiguous();
    sin = sin->Contiguous();
  }

  auto split_pair = [rotary_interleaved](const std::shared_ptr<Tensor> &x) {
    const auto dim = x->Dims().back();
    CHECK_GT(dim, 0);
    CHECK_EQ(dim % 2, 0);
    if (rotary_interleaved) {
      // Expose the even/odd pair as a dimension. Both halves are views and
      // share one backward node, including on a padded QKV row.
      auto shape = x->Dims();
      shape.back() = dim / 2;
      shape.push_back(2);
      auto parts = x->View(shape)->Split(1, -1);
      return std::make_pair(parts[0]->Squeeze(-1), parts[1]->Squeeze(-1));
    }
    auto parts = x->Split(dim / 2, -1);
    return std::make_pair(parts[0], parts[1]);
  };

  auto rotate = [&](const std::shared_ptr<Tensor> &x) {
    auto [left, right] = split_pair(x);
    if (pack_once) {
      left = left->Contiguous();
      right = right->Contiguous();
    }
    if (pack_once && !freqs_cis->requires_grad() &&
        freqs_cis->Dtype() == DataType::kFLOAT32 &&
        x->Dtype() == DataType::kBFLOAT16) {
      auto promote = [](const std::shared_ptr<Tensor> &input) {
        return std::make_shared<RotaryInputPromotion>()->Apply({input})[0];
      };
      left = promote(left);
      right = promote(right);
      feedback::StrideFeedback::Instance().RecordDecision(
          "ApplyRotaryEmbedding", "reuse FP32 rotary components");
    }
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
