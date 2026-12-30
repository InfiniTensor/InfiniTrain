#pragma once

#include <cstdint>
#include <memory>
#include <tuple>

#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
// RoPE helper method
std::shared_ptr<Tensor> PrecomputeFreqsCis(int64_t dim, int64_t end,
                                           float theta = 10000.0f,
                                           bool use_scaled = false,
                                           Device device = Device());

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbedding(const std::shared_ptr<Tensor> &xq,
                     const std::shared_ptr<Tensor> &xk,
                     const std::shared_ptr<Tensor> &freqs_cis,
                     bool rotary_interleaved);

std::shared_ptr<Tensor> RepeatKVHeads(const std::shared_ptr<Tensor> &x,
                                      int64_t n_rep);

// Unscaled [B, H, T, S] scores for query and key tensors in head-major order.
std::shared_ptr<Tensor> QueryKeyScores(const std::shared_ptr<Tensor> &q,
                                       const std::shared_ptr<Tensor> &k,
                                       int64_t n_rep);

// [B, H, T, S] times shared values [B, G, S, D] -> dense [B, T, H, D].
std::shared_ptr<Tensor> AttentionValues(const std::shared_ptr<Tensor> &prob,
                                        const std::shared_ptr<Tensor> &v,
                                        int64_t n_rep);

// Apply an attention scale and a fixed, broadcast mask before the last-axis
// softmax. Unsupported layouts keep the original three autograd operations.
std::shared_ptr<Tensor> ScaledMaskedSoftmax(
    const std::shared_ptr<Tensor> &scores, const std::shared_ptr<Tensor> &mask,
    float scale);

// num_gqa_groups is the number of KV heads/groups.
std::shared_ptr<Tensor> ScaledDotProductAttention(
    const std::shared_ptr<Tensor> &q, const std::shared_ptr<Tensor> &k,
    const std::shared_ptr<Tensor> &v, int64_t num_gqa_groups,
    const std::shared_ptr<Tensor> &mask);
}  // namespace infini_train
