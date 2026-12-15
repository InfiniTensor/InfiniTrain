#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/core/gemm_stride_helper.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"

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
  const int64_t B = x_shape[0];
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  // Cache contiguous cos/sin tables keyed by (freqs_cis storage, offset, B/1,
  // T, H, D, dtype, device). When the materialized table fits comfortably in
  // cache (<= 8M elems, ~16 MB BF16), broadcast along B too so downstream
  // MulForward/Backward hits the vectorized NoBroadcast fast path (~2.1x
  // faster than 2D broadcast); otherwise keep [1, T, H, D/2] for 2D coalescing.
  auto get_cached_trig = [&](int64_t batch_dim, int64_t num_heads,
                             DataType target_dtype) {
    const Device dev = xq->GetDevice();
    const bool expand_batch =
        dev.type() == Device::DeviceType::kPrivateUse1 && batch_dim > 1 &&
        !freqs_cis->requires_grad() &&
        (batch_dim * T * num_heads * (D / 2) <= (8LL << 20));
    const int64_t cached_b = expand_batch ? batch_dim : 1;

    struct TrigKey {
      uint64_t storage_id;
      int64_t storage_offset;
      int64_t b;
      int64_t t;
      int64_t h;
      int64_t d;
      int dtype;
      int dev_type;
      int dev_idx;
      bool operator<(const TrigKey &o) const {
        return std::tie(storage_id, storage_offset, b, t, h, d, dtype, dev_type,
                        dev_idx) <
               std::tie(o.storage_id, o.storage_offset, o.b, o.t, o.h, o.d,
                        o.dtype, o.dev_type, o.dev_idx);
      }
    };
    static auto *mu = new std::mutex();
    static auto *cache = new std::map<
        TrigKey, std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>();

    const TrigKey key{freqs_cis->Storage()->UniqueId(),
                      freqs_cis->StorageOffset(),
                      cached_b,
                      T,
                      num_heads,
                      D,
                      static_cast<int>(target_dtype),
                      static_cast<int>(dev.type()),
                      dev.index()};
    if (!freqs_cis->requires_grad()) {
      std::lock_guard<std::mutex> lock(*mu);
      auto it = cache->find(key);
      if (it != cache->end()) {
        return it->second;
      }
    }

    autograd::NoGradGuard no_grad;
    std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
    auto cos_sin = freqs_cis->View(target_shape);
    auto prep = [&](const std::shared_ptr<Tensor> &raw) {
      auto t = raw->IsContiguous() ? raw : raw->Contiguous();
      if (t->Dtype() != target_dtype) {
        t = std::make_shared<Tensor>(t->To(target_dtype));
      }
      if (num_heads > 1 && dev.type() == Device::DeviceType::kPrivateUse1) {
        t = t->RepeatInterleave(num_heads, 2);
      }
      if (cached_b > 1) {
        t = t->RepeatInterleave(cached_b, 0);
      }
      return t;
    };
    auto c = prep(cos_sin->Slice(-1, 0, 1, 1)->Squeeze(-1));
    auto s = prep(cos_sin->Slice(-1, 1, 2, 1)->Squeeze(-1));
    if (!freqs_cis->requires_grad()) {
      std::lock_guard<std::mutex> lock(*mu);
      if (cache->size() >= 16) {
        cache->clear();
      }
      auto [it, _] = cache->emplace(key, std::make_pair(c, s));
      return it->second;
    }
    return std::make_pair(c, s);
  };

  auto slice_pair = [rotary_interleaved](const std::shared_ptr<Tensor> &x) {
    const auto dim = x->Dims().back();
    if (rotary_interleaved) {
      auto pair_dims = x->Dims();
      pair_dims.back() = dim / 2;
      pair_dims.push_back(2);
      auto chunks = x->View(pair_dims)->Chunk(2, -1);
      auto left = chunks[0]->Squeeze(-1);
      auto right = chunks[1]->Squeeze(-1);
      if (x->GetDevice().type() == Device::DeviceType::kPrivateUse1) {
        if (!left->IsContiguous()) {
          left = left->Contiguous();
        }
        if (!right->IsContiguous()) {
          right = right->Contiguous();
        }
      }
      return std::make_pair(left, right);
    }
    auto chunks = x->Chunk(2, -1);
    return std::make_pair(chunks[0], chunks[1]);
  };

  auto rotate = [&](const std::shared_ptr<Tensor> &x) {
    auto [c, s] = get_cached_trig(B, x->Dims()[2], x->Dtype());
    auto [left, right] = slice_pair(x);
    auto rotated_left = left * c - right * s;
    auto rotated_right = left * s + right * c;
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

namespace {
std::shared_ptr<Tensor> AlignMaskForFoldedGqa(
    const std::shared_ptr<Tensor> &mask, int64_t num_kv_heads, int64_t n_rep) {
  const auto &dims = mask->Dims();
  if (dims.size() == 4) {
    if (dims[1] == num_kv_heads * n_rep) {
      return mask->View({dims[0], num_kv_heads, n_rep, dims[2], dims[3]});
    }
    if (dims[0] > 1) {
      return mask->Unsqueeze(2);
    }
    return mask;
  }
  if (dims.size() == 3) {
    return mask->Unsqueeze(1)->Unsqueeze(1);
  }
  return mask;
}
}  // namespace

std::shared_ptr<Tensor> ScaledDotProductAttention(
    const std::shared_ptr<Tensor> &q, const std::shared_ptr<Tensor> &k,
    const std::shared_ptr<Tensor> &v, int64_t num_gqa_groups,
    const std::shared_ptr<Tensor> &mask, float mask_fill_value) {
  const int64_t B = q->Dims()[0];
  const int64_t num_q_heads = q->Dims()[1];
  const int64_t T_q = q->Dims()[2];
  const int64_t D = q->Dims()[3];
  const int64_t T_k = k->Dims()[2];
  CHECK_EQ(k->Dims()[1], num_gqa_groups);
  CHECK_EQ(v->Dims()[1], num_gqa_groups);
  CHECK_EQ(num_q_heads % num_gqa_groups, 0);
  const int64_t n_rep = num_q_heads / num_gqa_groups;
  const float scale =
      static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
  const bool is_accel = q->GetDevice().type() != Device::DeviceType::kCPU;
  const bool use_direct_strided =
      is_accel &&
      core::ShouldUseDirectStridedAttention(B, num_gqa_groups, n_rep, T_q, T_k,
                                            D, q->Dtype());

  if (use_direct_strided) {
    if (n_rep > 1) {
      // Zero-copy 5D broadcast GQA path: avoids Q->Contiguous(), Expand nodes,
      // and intermediate grad_k/grad_v buffers by using broadcast-reducing
      // Output-Layout-Aware Strided GEMM directly into [B, T, H/KV, D].
      auto q_5d = q->View({B, num_gqa_groups, n_rep, T_q, D});
      auto kt_5d = k->Transpose(-2, -1)->Unsqueeze(2);
      auto scores = q_5d->Matmul(kt_5d) * scale;
      if (mask) {
        auto att_mask = AlignMaskForFoldedGqa(mask, num_gqa_groups, n_rep);
        scores = scores->MaskedFill(att_mask, mask_fill_value);
      }
      auto probs = nn::function::Softmax(scores, -1);
      auto v_5d = v->Unsqueeze(2);
      auto y_5d = std::make_shared<autograd::Matmul>(
                      std::vector<int64_t>{0, 3, 1, 2, 4})
                      ->Apply({probs, v_5d})[0];
      return y_5d->View({B, num_q_heads, T_q, D});
    }

    // Standard MHA (n_rep == 1): zero-copy Q@K^T and Output-Layout-Aware P@V
    // writing directly into [B, T_q, H, D] physical storage.
    auto scores = q->Matmul(k->Transpose(-2, -1)) * scale;
    if (mask) {
      scores = scores->MaskedFill(mask, mask_fill_value);
    }
    auto probs = nn::function::Softmax(scores, -1);
    return std::make_shared<autograd::Matmul>(std::vector<int64_t>{0, 2, 1, 3})
        ->Apply({probs, v})[0];
  }

  const bool use_gqa_fold = n_rep > 1;
  // Fold GQA repeat groups into q's sequence dimension [B, KV, n_rep*T_q, D] so
  // small-batch attention Matmuls minimize launch count while avoiding
  // RepeatKVHeads copies.
  auto q_attn = use_gqa_fold ? (q->IsContiguous() ? q : q->Contiguous())
                                   ->View({B, num_gqa_groups, n_rep * T_q, D})
                             : q;
  auto scores = q_attn->Matmul(k->Transpose(-2, -1)) * scale;
  if (use_gqa_fold) {
    scores = scores->View({B, num_gqa_groups, n_rep, T_q, T_k});
  }
  if (mask) {
    auto att_mask = use_gqa_fold
                        ? AlignMaskForFoldedGqa(mask, num_gqa_groups, n_rep)
                        : mask;
    scores = scores->MaskedFill(att_mask, mask_fill_value);
  }
  auto probs = nn::function::Softmax(scores, -1);
  if (use_gqa_fold) {
    probs = probs->View({B, num_gqa_groups, n_rep * T_q, T_k});
  }
  auto y = probs->Matmul(v);
  return use_gqa_fold ? y->View({B, num_q_heads, T_q, D}) : y;
}
}  // namespace infini_train
