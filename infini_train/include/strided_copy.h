#pragma once

#include <cstdint>
#include <memory>

#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_feedback.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::layout {

constexpr int kMaxFastStridedCopyRank = 8;

// POD descriptor passed by value to optional accelerator StridedCopy kernels.
struct StridedCopyParams {
  void *dst = nullptr;
  const void *src = nullptr;
  DataType dtype = DataType::kFLOAT32;
  int ndim = 0;
  int64_t sizes[kMaxFastStridedCopyRank]{};
  int64_t dst_strides[kMaxFastStridedCopyRank]{};
  int64_t src_strides[kMaxFastStridedCopyRank]{};
  int64_t num_elements = 0;
};

// Materialization engine shared by Tensor::Contiguous(), the kernel layout
// guard and view backward passes.
//
//  * CPU tensors are copied with a coalesced strided loop.
//  * Accelerator tensors (rank <= 8) are rebuilt from a contiguous base block
//    with the SliceForward / TransposeForward kernels that every backend
//    already registers (see PlanSlicePermute). PrivateUse1 can also repeat a
//    dense block across one coalesced broadcast axis with
//    RepeatInterleaveForward. Layouts that cannot be decomposed (e.g. separate
//    broadcast axes, rank > 8, or reconstructed base exceeding storage
//    capacity) fall back to one device memcpy per contiguous run and are
//    reported once as LayoutEvent::kSpanCopyFallback.

// Returns `src` itself when it is already contiguous; otherwise returns a new
// contiguous tensor (fresh storage) holding the same values. Never records
// autograd history. `event`/`kernel`/`arg_index` only label the feedback.
std::shared_ptr<Tensor> MaterializeContiguous(
    const std::shared_ptr<Tensor> &src,
    LayoutEvent event = LayoutEvent::kContiguousCopy,
    const char *kernel = "Contiguous", int arg_index = -1);

// Always returns a tensor with its own fresh contiguous storage.
std::shared_ptr<Tensor> CloneContiguous(const std::shared_ptr<Tensor> &src,
                                        bool record_feedback = true);

// Returns a dense, contiguous CPU tensor containing `src` in logical row-major
// order after synchronizing any device-to-host transfer. Safe for expanded
// (zero-stride), stepped, transposed, offset, empty, and accelerator tensors.
Tensor ContiguousHostSnapshot(const Tensor &src);

// Element-wise copy dst[i] = src[i] for tensors with identical sizes and
// dtype and arbitrary layouts. Source and destination may live on different
// devices (cross-device staging synchronizes streams before host buffers are
// read or released). Overlapping source/destination storage is staged through
// a temporary. Writing into a destination with internal overlap is rejected.
// Returns the number of framework-level dispatches / memcpy runs issued.
// A strided destination records one scatter under LayoutEvent::kViewWrite.
int64_t StridedCopy(Tensor &dst, const Tensor &src);

// Event-labeled variant used by the Stage-A write-back guard so a single
// scatter is attributed to LayoutEvent::kGateWriteBack without double-counting.
int64_t StridedCopyWithEvent(Tensor &dst, const Tensor &src, LayoutEvent event,
                             const char *kernel, int arg_index = -1);

// Test hook: route CPU materialization through the slice/permute kernel
// decomposition so the accelerator algorithm can be validated on CPU.
void SetForceKernelDecomposition(bool enabled);
bool ForceKernelDecomposition();

}  // namespace infini_train::layout
