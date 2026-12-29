#pragma once

#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

namespace infini_train {
class Tensor;
}

namespace infini_train::kernels::strided {

// Ensures `t` is contiguous; if a materialization copy is required, records a
// fallback event in `utils::StridedFeedback` under (`op_name`, `reason`).
std::shared_ptr<Tensor> EnsureContiguousWithFeedback(
    const std::shared_ptr<Tensor> &t, const std::string &op_name,
    const std::string &reason);

// Returns true when `tensor` contains any broadcast dimension (`dim > 1` with
// `stride == 0`), which aliases multiple logical elements to one slot.
bool HasBroadcastZeroStride(const Tensor &tensor);

// Decodes a row-major logical element index into a strided physical offset.
int64_t ComputeStridedElementOffset(int64_t linear_idx,
                                    const std::vector<int64_t> &dims,
                                    const std::vector<int64_t> &strides);

}  // namespace infini_train::kernels::strided
