#pragma once

#include <memory>

namespace infini_train {

class Tensor;

// Lowers a non-contiguous tensor on an external (non-CPU, non-CUDA) backend to
// a contiguous tensor on the same device using only standard backend primitives
// (SliceForward, TransposeForward, RepeatInterleaveForward) and asynchronous
// device-to-device memcpy. Returns nullptr when the layout cannot be lowered on
// device, signaling the caller to fall back to host staging.
std::shared_ptr<Tensor> LowerToContiguousOnDevice(const Tensor &src);

// Copies src into dst on the same external (non-CPU, non-CUDA) device without
// host staging when dst/src layouts can be satisfied by coalesced async D2D
// slabs or device-side contiguous lowering. Returns false if host staging is
// still required.
bool LowerCopyStridedOnDevice(Tensor &dst, const Tensor &src);

}  // namespace infini_train
