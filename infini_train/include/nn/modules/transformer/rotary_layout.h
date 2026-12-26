#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

namespace infini_train {
class Tensor;
namespace nn {
struct RotaryHeadLayout {
  int64_t batch, tokens, heads, kv_heads, width;
  bool interleaved;
};

// Returns grouped Q, transposed K and V for a local attention calculation.
// Unsupported layouts use the ordinary graph, including gradients for
// frequencies.
std::vector<std::shared_ptr<Tensor>> TryRotaryHeadLayout(
    const std::shared_ptr<Tensor>& packed,
    const std::shared_ptr<Tensor>& frequencies, RotaryHeadLayout layout);
}  // namespace nn
}  // namespace infini_train
