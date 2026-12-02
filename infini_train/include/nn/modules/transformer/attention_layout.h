#pragma once

#include <stdint.h>

#include <memory>

namespace infini_train {
class Tensor;
namespace nn {
// The mask is the learned-position model's keep mask. Its top-left T x T
// window and exact equality to zero match the ordinary attention graph.
std::shared_ptr<Tensor> TryPackedSelfAttention(
    const std::shared_ptr<Tensor>& projection,
    const std::shared_ptr<Tensor>& keep_mask, int64_t heads);
}  // namespace nn
}  // namespace infini_train
