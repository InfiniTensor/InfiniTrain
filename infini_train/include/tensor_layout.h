#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace infini_train::layout {

// Pure geometry helpers for strided tensors. Every size/stride/offset in this
// header is expressed in elements, never in bytes. These functions are the
// single place where the framework decides whether a (sizes, strides) pair is
// contiguous, viewable, or overlapping, so kernels and autograd never re-derive
// layout facts on their own.

// Overflow-checked non-negative integer arithmetic used by storage/offset/span
// validation so large shapes or offsets cannot wrap past capacity checks.
std::optional<int64_t> CheckedAdd(int64_t a, int64_t b);
std::optional<int64_t> CheckedMul(int64_t a, int64_t b);
std::optional<size_t> CheckedByteSize(int64_t elements, size_t elem_size);

// Row-major (C order) strides for `sizes`. A size-0 or size-1 dimension still
// receives the conventional row-major stride.
std::vector<int64_t> ContiguousStrides(const std::vector<int64_t> &sizes);

int64_t NumElements(const std::vector<int64_t> &sizes);

// Whether the trailing axes of b can be broadcast to the shape of a.
bool IsOneWayBroadcastable(const std::vector<int64_t> &a,
                           const std::vector<int64_t> &b);

// PyTorch definition: walking from the innermost dimension, every dimension
// with size != 1 must have stride == product of the inner sizes. Tensors with
// zero elements are contiguous.
bool IsContiguous(const std::vector<int64_t> &sizes,
                  const std::vector<int64_t> &strides);

// True when the elements occupy a dense, non-overlapping block of memory in
// some dimension order (e.g. a transposed contiguous tensor).
bool IsNonOverlappingAndDense(const std::vector<int64_t> &sizes,
                              const std::vector<int64_t> &strides);

// Conservative check: returns true when two logical indices may map to the
// same storage element (a stride-0 dimension of size > 1 always overlaps).
bool HasInternalOverlap(const std::vector<int64_t> &sizes,
                        const std::vector<int64_t> &strides);

// Largest element index touched relative to the storage offset, plus one.
// Returns 0 for tensors with zero elements; LOG(FATAL) on overflow.
int64_t StorageSpan(const std::vector<int64_t> &sizes,
                    const std::vector<int64_t> &strides);

// Port of PyTorch's computeStride (aten/src/ATen/TensorUtils.cpp, BSD-3):
// returns the strides that let `new_sizes` alias the memory described by
// (old_sizes, old_strides) without copying, or std::nullopt when a copy is
// required. `new_sizes` must not contain -1 (call InferSize first).
std::optional<std::vector<int64_t>> ComputeViewStrides(
    const std::vector<int64_t> &old_sizes,
    const std::vector<int64_t> &old_strides,
    const std::vector<int64_t> &new_sizes);

// Resolves a single -1 entry against `numel`. LOG(FATAL) on invalid shapes or
// overflow.
std::vector<int64_t> InferSize(const std::vector<int64_t> &sizes,
                               int64_t numel);

// Normalizes a possibly negative dim against `rank` (rank 0 accepts -1/0).
int64_t WrapDim(int64_t dim, int64_t rank);

// PyTorch slice semantics for one axis of length `n` with `step > 0`.
struct SliceRange {
  int64_t start = 0;   // normalized start (also used for empty slices)
  int64_t length = 0;  // number of selected elements
  int64_t step = 1;
};
SliceRange NormalizeSlice(int64_t n, int64_t start, int64_t end, int64_t step);

// Drops size-1 dimensions and merges adjacent dimensions that are mergeable
// for every operand (outer stride == inner size * inner stride). Used by copy
// engines to turn a strided copy into the fewest, longest contiguous runs.
struct CoalescedLayout {
  std::vector<int64_t> sizes;
  std::vector<std::vector<int64_t>> strides;  // one stride vector per operand
};
CoalescedLayout CoalesceDims(const std::vector<int64_t> &sizes,
                             const std::vector<std::vector<int64_t>> &strides);

// Describes how a strided view can be rebuilt from a contiguous "base" block
// using only a slice followed by a permutation. This lets the materialization
// engine reuse the unmodified SliceForward / TransposeForward kernels that all
// backends already register, instead of requiring new device kernels.
struct SlicePermutePlan {
  // Contiguous base block (row-major) that starts at storage element 0.
  std::vector<int64_t> base_sizes;
  // Slice applied to the base: sizes of the result are `sorted_sizes`.
  std::vector<int64_t> starts;
  std::vector<int64_t> ends;
  std::vector<int64_t> steps;
  // True when the slice selects the whole base (no slice kernel needed).
  bool identity_slice = false;
  // sorted position k holds original (squeezed) dimension perm[k].
  std::vector<int64_t> perm;
  // Sizes of the non-size-1 dimensions in their original order.
  std::vector<int64_t> squeezed_sizes;
};
// Returns std::nullopt when the layout cannot be expressed this way (e.g.
// stride-0 broadcast dimensions, non-nested strides, or a reconstructed base
// block that exceeds `storage_numel` elements).
std::optional<SlicePermutePlan> PlanSlicePermute(
    const std::vector<int64_t> &sizes, const std::vector<int64_t> &strides,
    int64_t storage_offset, int64_t storage_numel);

// Sequence of dimension swaps that turns the sorted order described by `perm`
// back into the identity order. Each entry is a (dim0, dim1) pair that can be
// fed to TransposeForward on the current (contiguous) tensor.
std::vector<std::pair<int64_t, int64_t>> PermutationToTransposes(
    const std::vector<int64_t> &perm);

}  // namespace infini_train::layout
