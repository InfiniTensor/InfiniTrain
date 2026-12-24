#pragma once

#include <memory>

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

// Validates non-null input and materializes a contiguous tensor if needed.
std::shared_ptr<Tensor> EnsureContiguous(const std::shared_ptr<Tensor> &tensor,
                                         const char *name);

// Validates a non-null 4-D NCHW tensor and materializes a contiguous tensor if
// needed.
std::shared_ptr<Tensor> EnsureContiguousNCHW(
    const std::shared_ptr<Tensor> &tensor, const char *name);

// Validates that two tensors reside on the same device when rhs is present.
void CheckSameDevice(const std::shared_ptr<Tensor> &lhs,
                     const std::shared_ptr<Tensor> &rhs, const char *lhs_name,
                     const char *rhs_name);

}  // namespace infini_train::autograd
