#pragma once

#include <memory>

namespace infini_train {
class Tensor;

namespace detail {

// Validate every destination, snapshot the source if necessary, then advance
// the destination versions. Both backends use the same aliasing rules.
std::shared_ptr<Tensor> PrepareGradientUpdate(
    const std::shared_ptr<Tensor>& grad, const std::shared_ptr<Tensor>& target);
std::shared_ptr<Tensor> PrepareAdamUpdate(const std::shared_ptr<Tensor>& grad,
                                          const std::shared_ptr<Tensor>& param,
                                          const std::shared_ptr<Tensor>& m,
                                          const std::shared_ptr<Tensor>& v);

}  // namespace detail
}  // namespace infini_train
