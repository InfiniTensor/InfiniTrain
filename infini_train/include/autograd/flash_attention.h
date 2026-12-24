#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

// Causal BF16 FlashAttention-2 with BTHD output layout.
// Supports two calling conventions:
//   - 3-input: Apply({q, k, v}) where q is [B, H, T, D], k/v are [B, KV, T, D]
//     (arbitrary strides on B/H/T with D stride == 1). Backward returns
//     {dQ [B,H,T,D] BHTD, dK [B,KV,T,D] BHTD, dV [B,KV,T,D] backed by BTHD}.
//   - 1-input (packed QKV): Apply({qkv}) where qkv is [B, T, (H + 2*KV) * D].
//     Backward writes directly into a single contiguous dQKV tensor.
class FlashAttention : public Function {
 public:
  static constexpr char kType[] = "FlashAttentionFunction";

  FlashAttention(int64_t n_head, int64_t n_kv_head, int64_t head_dim,
                 float scale, bool is_causal = true)
      : Function(kType),
        n_head_(n_head),
        n_kv_head_(n_kv_head),
        head_dim_(head_dim),
        scale_(scale),
        is_causal_(is_causal) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 protected:
  std::optional<DataType> RequiredGradOutputDtype(int output_idx,
                                                  int depth) const override;

 private:
  const int64_t n_head_ = 0;
  const int64_t n_kv_head_ = 0;
  const int64_t head_dim_ = 0;
  const float scale_ = 1.0f;
  const bool is_causal_ = true;
  bool packed_qkv_ = false;
  bool input_is_cuda_bf16_ = false;
};

// Fused packed-QKV RoPE (or QK-RMSNorm + RoPE) + causal BF16 FlashAttention-2.
//   - 2-input: Apply({qkv, freqs_cis})
//   - 4-input: Apply({qkv, freqs_cis, qw, kw})
// where qkv is contiguous BF16 [B, T, (H + 2*KV) * D], freqs_cis is contiguous
// FP32 [T, D/2, 2], and qw/kw are contiguous FP32 [D].
// Forward returns {out [B, T, H, D], lse, qk_rot[, rstd_qk]}; backward writes
// dQ, dK, dV directly into a contiguous BF16 dQKV buffer and applies inverse
// RoPE (or RMSNorm+RoPE backward) in place.
class RotaryFlashAttention : public Function {
 public:
  static constexpr char kType[] = "RotaryFlashAttentionFunction";

  RotaryFlashAttention(int64_t n_head, int64_t n_kv_head, int64_t head_dim,
                       float scale, float norm_eps, bool rotary_interleaved,
                       bool is_causal = true)
      : Function(kType),
        n_head_(n_head),
        n_kv_head_(n_kv_head),
        head_dim_(head_dim),
        scale_(scale),
        norm_eps_(norm_eps),
        rotary_interleaved_(rotary_interleaved),
        is_causal_(is_causal) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 protected:
  std::optional<DataType> RequiredGradOutputDtype(int output_idx,
                                                  int depth) const override;

 private:
  const int64_t n_head_ = 0;
  const int64_t n_kv_head_ = 0;
  const int64_t head_dim_ = 0;
  const float scale_ = 1.0f;
  const float norm_eps_ = 1e-6f;
  const bool rotary_interleaved_ = false;
  const bool is_causal_ = true;
  bool has_qk_norm_ = false;
  bool input_is_cuda_bf16_ = false;
};

}  // namespace infini_train::autograd
