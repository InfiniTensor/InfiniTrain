#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/src/kernels/cuda/common/index_math.cuh"

namespace infini_train::kernels::cuda {

constexpr int kMaxCudaDims = 32;

template <typename T, int Width>
struct alignas(sizeof(T) * Width) CudaVector {
  T lanes[Width];
};

struct CudaUnaryLayout {
  int ndim = 0;
  int64_t dims[kMaxCudaDims] = {};
  int64_t out_strides[kMaxCudaDims] = {};
  int64_t in_strides[kMaxCudaDims] = {};
};

struct CudaBinaryLayout {
  int ndim = 0;
  int64_t dims[kMaxCudaDims] = {};
  int64_t out_strides[kMaxCudaDims] = {};
  int64_t a_strides[kMaxCudaDims] = {};
  int64_t b_strides[kMaxCudaDims] = {};
};

struct CudaTernaryLayout {
  int ndim = 0;
  int64_t dims[kMaxCudaDims] = {};
  int64_t out_strides[kMaxCudaDims] = {};
  int64_t a_strides[kMaxCudaDims] = {};
  int64_t b_strides[kMaxCudaDims] = {};
  int64_t c_strides[kMaxCudaDims] = {};
};

// A right-aligned view of strides, including implicit and broadcast dimensions.
// An empty shape/stride pair also represents an unused (scalar) input.
struct BroadcastStrides {
  std::span<const int64_t> dims;
  std::span<const int64_t> strides;
};

inline bool IncludeAllCudaAxes(size_t) { return true; }

template <typename Layout, size_t Inputs,
          typename SelectAxis = decltype(&IncludeAllCudaAxes)>
inline Layout MakeCudaLayout(
    std::span<const int64_t> dims,
    const std::array<BroadcastStrides, Inputs> &inputs,
    const std::array<int64_t (Layout::*)[kMaxCudaDims], Inputs> &fields,
    SelectAxis select_axis = IncludeAllCudaAxes) {
  Layout layout{};
  for (const auto &input : inputs) {
    CHECK_EQ(input.dims.size(), input.strides.size());
    CHECK_LE(input.dims.size(), dims.size());
  }
  for (size_t axis = 0; axis < dims.size(); ++axis) {
    if (!select_axis(axis)) continue;
    const int64_t extent = dims[axis];
    std::array<int64_t, Inputs> strides{};
    bool merge = layout.ndim > 0;
    for (size_t i = 0; i < Inputs; ++i) {
      const auto &input = inputs[i];
      const size_t pad = dims.size() - input.dims.size();
      if (axis >= pad) {
        const int64_t in_extent = input.dims[axis - pad];
        CHECK(in_extent == extent || in_extent == 1);
        if (extent > 1 && in_extent == extent)
          strides[i] = input.strides[axis - pad];
      }
      int64_t expected_stride;
      merge = merge &&
              !__builtin_mul_overflow(extent, strides[i], &expected_stride) &&
              (layout.*fields[i])[layout.ndim - 1] == expected_stride;
    }
    if (extent == 1) continue;
    if (merge) {
      auto &merged = layout.dims[layout.ndim - 1];
      merged = CheckedMulInt64(merged, extent, "MakeCudaLayout merged extent");
    } else {
      CHECK_LT(layout.ndim, kMaxCudaDims)
          << "Collapsed layout rank exceeds kMaxCudaDims";
      layout.dims[layout.ndim++] = extent;
    }
    for (size_t i = 0; i < Inputs; ++i) {
      (layout.*fields[i])[layout.ndim - 1] = strides[i];
    }
  }
  int64_t stride = 1;
  for (int d = layout.ndim - 1; d >= 0; --d) {
    layout.out_strides[d] = stride;
    stride = CheckedMulInt64(stride, layout.dims[d] > 0 ? layout.dims[d] : 1,
                             "MakeCudaLayout output stride");
  }
  return layout;
}

template <typename SelectAxis = decltype(&IncludeAllCudaAxes)>
inline CudaUnaryLayout MakeCudaUnaryLayout(
    std::span<const int64_t> dims, std::span<const int64_t> strides,
    SelectAxis select_axis = IncludeAllCudaAxes) {
  return MakeCudaLayout<CudaUnaryLayout, 1>(
      dims, {{{dims, strides}}}, {&CudaUnaryLayout::in_strides}, select_axis);
}

inline CudaBinaryLayout MakeCudaBinaryBroadcastLayout(
    std::span<const int64_t> dims, BroadcastStrides a, BroadcastStrides b) {
  return MakeCudaLayout<CudaBinaryLayout, 2>(
      dims, {a, b},
      {&CudaBinaryLayout::a_strides, &CudaBinaryLayout::b_strides});
}

inline CudaBinaryLayout MakeCudaBinaryLayout(std::span<const int64_t> dims,
                                             std::span<const int64_t> a,
                                             std::span<const int64_t> b) {
  return MakeCudaBinaryBroadcastLayout(dims, {dims, a}, {dims, b});
}

inline CudaTernaryLayout MakeCudaTernaryBroadcastLayout(
    std::span<const int64_t> dims, BroadcastStrides a, BroadcastStrides b,
    BroadcastStrides c) {
  return MakeCudaLayout<CudaTernaryLayout, 3>(
      dims, {a, b, c},
      {&CudaTernaryLayout::a_strides, &CudaTernaryLayout::b_strides,
       &CudaTernaryLayout::c_strides});
}

inline CudaTernaryLayout MakeCudaTernaryLayout(std::span<const int64_t> dims,
                                               std::span<const int64_t> a,
                                               std::span<const int64_t> b,
                                               std::span<const int64_t> c) {
  return MakeCudaTernaryBroadcastLayout(dims, {dims, a}, {dims, b}, {dims, c});
}

// out_strides are dense (non-increasing). Check the largest divisor as well
// as the index: a small index can belong to a layout exceeding 2^32 elements.
__device__ __forceinline__ bool CudaCoordinatesFit32(
    size_t index, int ndim, const int64_t *out_strides) {
  return index <= UINT32_MAX && (ndim == 0 || out_strides[0] <= UINT32_MAX);
}

template <typename Index>
__device__ __forceinline__ int64_t CudaOffsetImpl(Index rem, int ndim,
                                                  const int64_t *out_strides,
                                                  const int64_t *in_strides) {
  int64_t in_off = 0;
  for (int d = 0; d < ndim; ++d) {
    const Index step = static_cast<Index>(out_strides[d]);
    const Index coord = rem / step;
    rem -= coord * step;
    in_off += static_cast<int64_t>(coord) * in_strides[d];
  }
  return in_off;
}

__device__ __forceinline__ int64_t CudaOffset(size_t index, int ndim,
                                              const int64_t *out_strides,
                                              const int64_t *in_strides) {
  if (CudaCoordinatesFit32(index, ndim, out_strides)) {
    return CudaOffsetImpl(static_cast<uint32_t>(index), ndim, out_strides,
                          in_strides);
  }
  return CudaOffsetImpl(index, ndim, out_strides, in_strides);
}

template <typename Index>
__device__ __forceinline__ void CudaOffsets2Impl(
    Index rem, int ndim, const int64_t *out_strides, const int64_t *a_strides,
    const int64_t *b_strides, int64_t &a_off, int64_t &b_off) {
  a_off = 0;
  b_off = 0;
  for (int d = 0; d < ndim; ++d) {
    const Index step = static_cast<Index>(out_strides[d]);
    const Index coord = rem / step;
    rem -= coord * step;
    a_off += static_cast<int64_t>(coord) * a_strides[d];
    b_off += static_cast<int64_t>(coord) * b_strides[d];
  }
}

__device__ __forceinline__ void CudaOffsets2(size_t index, int ndim,
                                             const int64_t *out_strides,
                                             const int64_t *a_strides,
                                             const int64_t *b_strides,
                                             int64_t &a_off, int64_t &b_off) {
  if (CudaCoordinatesFit32(index, ndim, out_strides)) {
    return CudaOffsets2Impl(static_cast<uint32_t>(index), ndim, out_strides,
                            a_strides, b_strides, a_off, b_off);
  }
  return CudaOffsets2Impl(index, ndim, out_strides, a_strides, b_strides, a_off,
                          b_off);
}

template <typename Index>
__device__ __forceinline__ void CudaOffsets3Impl(
    Index rem, int ndim, const int64_t *out_strides, const int64_t *a_strides,
    const int64_t *b_strides, const int64_t *c_strides, int64_t &a_off,
    int64_t &b_off, int64_t &c_off) {
  a_off = 0;
  b_off = 0;
  c_off = 0;
  for (int d = 0; d < ndim; ++d) {
    const Index step = static_cast<Index>(out_strides[d]);
    const Index coord = rem / step;
    rem -= coord * step;
    a_off += static_cast<int64_t>(coord) * a_strides[d];
    b_off += static_cast<int64_t>(coord) * b_strides[d];
    c_off += static_cast<int64_t>(coord) * c_strides[d];
  }
}

__device__ __forceinline__ void CudaOffsets3(
    size_t index, int ndim, const int64_t *out_strides,
    const int64_t *a_strides, const int64_t *b_strides,
    const int64_t *c_strides, int64_t &a_off, int64_t &b_off, int64_t &c_off) {
  if (CudaCoordinatesFit32(index, ndim, out_strides)) {
    return CudaOffsets3Impl(static_cast<uint32_t>(index), ndim, out_strides,
                            a_strides, b_strides, c_strides, a_off, b_off,
                            c_off);
  }
  return CudaOffsets3Impl(index, ndim, out_strides, a_strides, b_strides,
                          c_strides, a_off, b_off, c_off);
}

}  // namespace infini_train::kernels::cuda
