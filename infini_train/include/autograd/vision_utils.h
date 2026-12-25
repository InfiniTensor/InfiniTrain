#pragma once

#include <memory>

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
// Framework-level NCHW layout & contiguity guard shared by all 2D vision ops.
// Materializes non-contiguous inputs via Tensor::Contiguous() so individual
// backend kernels can assume contiguous NCHW storage.
std::shared_ptr<Tensor> EnsureContiguousNCHW(
    const std::shared_ptr<Tensor> &tensor, const char *op_name);
}  // namespace infini_train::autograd
