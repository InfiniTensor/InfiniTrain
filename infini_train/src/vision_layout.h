#pragma once

#include <memory>

namespace infini_train {
class Tensor;
namespace detail {
// Internal to kernels and autograd. Logical dimensions stay [N,C,H,W].
// The caller records the inverse conversion on its input edge.
std::shared_ptr<Tensor> MatchImageLayout(const std::shared_ptr<Tensor> &input,
                                         bool nhwc);
}  // namespace detail
}  // namespace infini_train
