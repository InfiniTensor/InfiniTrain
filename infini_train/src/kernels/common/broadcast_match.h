#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace infini_train::kernels {

inline bool BroadcastMatches(std::span<const int64_t> a,
                             std::span<const int64_t> b,
                             std::span<const int64_t> shape) {
  if (shape.size() != std::max(a.size(), b.size())) return false;
  for (size_t i = 0; i < shape.size(); ++i) {
    const int64_t ae = i < a.size() ? a[a.size() - 1 - i] : 1;
    const int64_t be = i < b.size() ? b[b.size() - 1 - i] : 1;
    if ((ae != be && ae != 1 && be != 1) ||
        shape[shape.size() - 1 - i] != (ae == 1 ? be : ae))
      return false;
  }
  return true;
}

enum class BroadcastKind { kGeneral, kScalar, kInner, kOuter };

// The small operand varies along just the inner or outer collapsed axis.
inline BroadcastKind ClassifyBroadcast(std::span<const int64_t> dims,
                                       std::span<const int64_t> full_strides,
                                       std::span<const int64_t> small_strides) {
  if (dims.size() != 2 || full_strides.size() != 2 ||
      small_strides.size() != 2 || full_strides[0] != dims[1] ||
      full_strides[1] != 1)
    return BroadcastKind::kGeneral;
  if (small_strides[0] == 0 && small_strides[1] == 1)
    return BroadcastKind::kInner;
  if (small_strides[0] == 1 && small_strides[1] == 0)
    return BroadcastKind::kOuter;
  return BroadcastKind::kGeneral;
}

template <typename BinaryLayout>
inline BroadcastKind ClassifyBroadcast(const BinaryLayout &layout,
                                       const int64_t *full,
                                       const int64_t *small)
  requires requires { layout.ndim; }
{
  return ClassifyBroadcast(std::span(layout.dims, layout.ndim),
                           std::span(full, layout.ndim),
                           std::span(small, layout.ndim));
}

inline bool MatchBackwardBroadcast2D(std::span<const int64_t> out_dims,
                                     size_t out_numel, size_t grad_b_numel,
                                     std::span<const int64_t> shape_dims,
                                     std::span<const int64_t> shape_a_strides,
                                     std::span<const int64_t> shape_b_strides,
                                     BroadcastKind &kind, size_t &rows,
                                     size_t &cols) {
  kind = ClassifyBroadcast(shape_dims, shape_a_strides, shape_b_strides);
  if (kind != BroadcastKind::kGeneral) {
    rows = static_cast<size_t>(shape_dims[0]);
    cols = static_cast<size_t>(shape_dims[1]);
    return true;
  }

  // Collapsing singleton axes loses the distinction between [1, N] * [1, 1]
  // and [M, 1] * [1]. Recover the reduction direction from the output shape.
  if (grad_b_numel != 1 || out_dims.empty() || out_numel == 0) return false;
  if (out_dims.back() == 1) {
    kind = BroadcastKind::kInner;
    rows = out_numel;
    cols = 1;
  } else if (static_cast<size_t>(out_dims.back()) == out_numel) {
    kind = BroadcastKind::kOuter;
    rows = 1;
    cols = out_numel;
  } else {
    return false;
  }
  return true;
}

// The dense two-lane operand varies along t and k and is reused along b and
// h. The other operand supplies one value per pair at arbitrary strides.
struct PairBroadcastLayout {
  uint32_t k_pairs, h_bcast, t_mid, b_outer;
  int64_t pair_k_stride, pair_h_stride, pair_t_stride, pair_b_stride;
  int64_t affine_step;
};

// RoPE example after collapsing to [b_outer, t_mid, h_bcast, k_pairs, 2]
//   dimensions      [  2,  3,  4, 5, 2]
//   table strides   [  0, 10,  0, 2, 1]  shared across batches and heads
//   pair strides    [120, 40, 10, 2, 0]  one value reused by both lanes
inline bool MatchPairBroadcast(std::span<const int64_t> dims,
                               std::span<const int64_t> a_strides,
                               std::span<const int64_t> b_strides,
                               bool broadcast_b, PairBroadcastLayout &pairs) {
  const auto pair = broadcast_b ? b_strides : a_strides;
  const auto table = broadcast_b ? a_strides : b_strides;
  if (dims.size() < 2 || dims.size() > 5 || pair.size() != dims.size() ||
      table.size() != dims.size() || dims.back() != 2 || pair.back() != 0 ||
      table.back() != 1)
    return false;

  // MakeCudaLayout removes singleton axes and merges affine neighbors.
  // Each remaining axis must match one of the four roles, in order.
  size_t d = dims.size() - 1;
  const auto consume = [&](int64_t table_stride, uint32_t &extent,
                           int64_t &pair_stride) {
    if (d > 0 && table[d - 1] == table_stride) {
      --d;
      extent = static_cast<uint32_t>(dims[d]);
      pair_stride = pair[d];
    } else {
      extent = 1;
      pair_stride = 0;
    }
  };
  consume(2, pairs.k_pairs, pairs.pair_k_stride);
  consume(0, pairs.h_bcast, pairs.pair_h_stride);
  consume(2LL * pairs.k_pairs, pairs.t_mid, pairs.pair_t_stride);
  consume(0, pairs.b_outer, pairs.pair_b_stride);
  if (d != 0) return false;

  pairs.affine_step = pair[dims.size() - 2];
  for (size_t i = dims.size() - 1; i-- > 0;) {
    if (pair[i] < 0 || dims[i] <= 0 || dims[i] > UINT32_MAX) return false;
    if (i > 0 && pairs.affine_step > 0 &&
        (pair[i] > INT64_MAX / dims[i] || pair[i - 1] != pair[i] * dims[i]))
      pairs.affine_step = 0;
  }
  return true;
}

template <typename BinaryLayout>
inline bool MatchPairBroadcast(const BinaryLayout &layout, bool broadcast_b,
                               PairBroadcastLayout &pairs) {
  return MatchPairBroadcast(std::span(layout.dims, layout.ndim),
                            std::span(layout.a_strides, layout.ndim),
                            std::span(layout.b_strides, layout.ndim),
                            broadcast_b, pairs);
}

}  // namespace infini_train::kernels
