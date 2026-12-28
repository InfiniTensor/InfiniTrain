#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <limits>
#include <memory>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/stride_utils.h"

namespace infini_train {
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
      nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{cos, sin}, -1);

  return freqs_cis;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbedding(const std::shared_ptr<Tensor> &xq,
                     const std::shared_ptr<Tensor> &xk,
                     const std::shared_ptr<Tensor> &freqs_cis,
                     bool rotary_interleaved) {
  return ApplyRotaryEmbedding(xq, xk, freqs_cis, rotary_interleaved,
                              std::nullopt, /*transpose_th=*/false);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbedding(const std::shared_ptr<Tensor> &xq,
                     const std::shared_ptr<Tensor> &xk,
                     const std::shared_ptr<Tensor> &freqs_cis,
                     bool rotary_interleaved, std::optional<DataType> out_dtype,
                     bool transpose_th) {
  const auto &x_shape = xq->Dims();  // (B, T, H, D)
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  auto is_supported_rope_dtype = [](DataType dt) {
    return dt == DataType::kFLOAT32 || dt == DataType::kBFLOAT16 ||
           dt == DataType::kFLOAT16;
  };
  const bool freqs_valid =
      freqs_cis && !freqs_cis->requires_grad() &&
      is_supported_rope_dtype(freqs_cis->Dtype()) && D >= 2 && (D % 2) == 0 &&
      ComputeViewStrides(freqs_cis->Dims(), freqs_cis->Strides(), {T, D / 2, 2})
          .has_value();
  auto can_fuse = [&](const std::shared_ptr<Tensor> &x) {
    if (!freqs_valid || !x) {
      return false;
    }
    const auto dev = x->GetDevice();
    if (!dev.IsCUDA() || freqs_cis->GetDevice() != dev ||
        !is_supported_rope_dtype(x->Dtype())) {
      return false;
    }
    const auto &dims = x->Dims();
    if (dims.size() != 4 || dims[1] != T || dims[3] != D) {
      return false;
    }
    if (out_dtype.has_value() && !is_supported_rope_dtype(*out_dtype)) {
      return false;
    }
    auto &disp = Dispatcher::Instance();
    const bool has_fwd =
        (out_dtype.has_value() || transpose_th)
            ? disp.HasKernel({dev.type(), "RotaryEmbeddingForwardWithOptions"})
            : disp.HasKernel({dev.type(), "RotaryEmbeddingForward"});
    return has_fwd && disp.HasKernel({dev.type(), "RotaryEmbeddingBackward"});
  };

  const bool fuse_q = can_fuse(xq);
  const bool fuse_k = can_fuse(xk);
  if (fuse_q && fuse_k) {
    auto out_q = std::make_shared<autograd::RotaryEmbedding>(
                     rotary_interleaved, out_dtype, transpose_th)
                     ->Apply({xq, freqs_cis})[0];
    auto out_k = std::make_shared<autograd::RotaryEmbedding>(
                     rotary_interleaved, out_dtype, transpose_th)
                     ->Apply({xk, freqs_cis})[0];
    return {std::move(out_q), std::move(out_k)};
  }

  std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
  auto cos_sin = freqs_cis->View(target_shape);  // -> (1, T, 1, D/2, 2)

  auto cos = cos_sin->Slice(-1, 0, 1, 1)->Squeeze(-1);  // (1, T, 1, D/2)
  auto sin = cos_sin->Slice(-1, 1, 2, 1)->Squeeze(-1);  // (1, T, 1, D/2)
  const bool external_backend =
      !xq->GetDevice().IsCPU() && !xq->GetDevice().IsCUDA();
  if (external_backend) {
    cos = cos->Contiguous();
    sin = sin->Contiguous();
  }

  auto slice_pair = [rotary_interleaved](const std::shared_ptr<Tensor> &x) {
    const auto &dims = x->Dims();
    const auto dim = dims.back();
    if (rotary_interleaved) {
      std::vector<int64_t> paired_dims(dims.begin(), dims.end());
      paired_dims.back() = dim / 2;
      paired_dims.push_back(2);
      auto parts = x->View(paired_dims)->Split({1, 1}, -1);
      return std::make_pair(parts[0]->Squeeze(-1), parts[1]->Squeeze(-1));
    }
    auto parts = x->Split({dim / 2, dim / 2}, -1);
    return std::make_pair(parts[0], parts[1]);
  };

  auto rotate_composite = [&](const std::shared_ptr<Tensor> &x) {
    auto [left, right] = slice_pair(x);
    if (external_backend) {
      left = left->Contiguous();
      right = right->Contiguous();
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
  auto finalize_composite = [&](std::shared_ptr<Tensor> t) {
    if (transpose_th) {
      t = t->Transpose(1, 2);
    }
    return t;
  };

  auto out_q = fuse_q ? std::make_shared<autograd::RotaryEmbedding>(
                            rotary_interleaved, out_dtype, transpose_th)
                            ->Apply({xq, freqs_cis})[0]
                      : finalize_composite(rotate_composite(xq));
  auto out_k = fuse_k ? std::make_shared<autograd::RotaryEmbedding>(
                            rotary_interleaved, out_dtype, transpose_th)
                            ->Apply({xk, freqs_cis})[0]
                      : finalize_composite(rotate_composite(xk));
  return {std::move(out_q), std::move(out_k)};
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
  const float scale = static_cast<float>(
      1.0 / std::sqrt(static_cast<double>(q->Dims().back())));
  if (n_rep > 1) {
    const auto &q_dims = q->Dims();
    const int64_t B = q_dims[0];
    const int64_t T_q = q_dims[2];
    const int64_t T_k = k->Dims()[2];
    const int64_t D = q_dims[3];
    auto q_gqa = q->View({B, num_gqa_groups, n_rep, T_q, D});
    auto k_t_gqa = k->Transpose(-2, -1)->Unsqueeze(2)->Expand(
        {B, num_gqa_groups, n_rep, D, T_k});
    auto v_gqa = v->Unsqueeze(2)->Expand({B, num_gqa_groups, n_rep, T_k, D});
    auto scores =
        q_gqa->Matmul(k_t_gqa)->View({B, num_q_heads, T_q, T_k}) * scale;
    if (mask) {
      scores = scores->MaskedFill(mask, std::numeric_limits<float>::lowest());
    }
    auto probs = nn::function::Softmax(scores, -1);
    return probs->View({B, num_gqa_groups, n_rep, T_q, T_k})
        ->Matmul(v_gqa)
        ->View({B, num_q_heads, T_q, D});
  }
  auto scores = q->Matmul(k->Transpose(-2, -1)) * scale;
  if (mask) {
    scores = scores->MaskedFill(mask, std::numeric_limits<float>::lowest());
  }
  auto probs = nn::function::Softmax(scores, -1);
  return probs->Matmul(v);
}
}  // namespace infini_train
