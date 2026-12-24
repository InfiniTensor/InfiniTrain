#include <algorithm>
#include <cstddef>

#include <cub/warp/warp_reduce.cuh>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/common/strided_layout.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
using namespace infini_train::common::cuda;
constexpr int kLogicalWarpSize = 32;
static_assert(kLogicalWarpSize == 32,
              "BinaryBackwardKernel assumes a 32-lane logical warp");

// Aligned vector type for vectorized loads/stores (128-bit).
template <typename T, int N>
struct __align__(sizeof(T) * N) aligned_vector {
  T val[N];
};

// Elements per vectorized load/store: 128-bit / sizeof(T).
// float → 4, bf16/half → 8, double → 2.
template <typename T>
constexpr int kVecSize = 16 / sizeof(T);

// Maximum number of dimensions supported by the broadcast metadata.
// Real-world tensors in this codebase top out at 4-5 dims, so 8 leaves
// comfortable headroom while keeping the struct under the 4 KB CUDA kernel
// parameter limit.
constexpr int kMaxBroadcastDims = 8;

// POD metadata for strided unary backward (reads grad_output & optional saved
// input `a` with their true strides in a single coordinate-decomposition loop).
struct StridedPairMeta {
  int ndim;
  int64_t out_strides[kMaxBroadcastDims];
  int64_t go_strides[kMaxBroadcastDims];
  int64_t a_strides[kMaxBroadcastDims];
};

// POD metadata for strided binary forward (reads `a` and `b` with their true
// right-aligned, coalesced strides; broadcast/singleton dims carry stride 0).
struct StridedBinaryMeta {
  int ndim;
  int64_t out_strides[kMaxBroadcastDims];
  int64_t a_strides[kMaxBroadcastDims];
  int64_t b_strides[kMaxBroadcastDims];
};

// POD metadata for strided binary backward: separates real input strides
// (`go_strides`, `a_in_strides`, `b_in_strides`) from contiguous output
// reduction strides (`b_out_strides`), passed by value via kernel parameter
// memory (zero per-call cudaMallocAsync / H2D copy).
struct BroadcastMeta {
  int ndim;
  int64_t out_strides[kMaxBroadcastDims];
  int64_t go_strides[kMaxBroadcastDims];
  int64_t a_in_strides[kMaxBroadcastDims];
  int64_t b_in_strides[kMaxBroadcastDims];
  int64_t b_out_strides[kMaxBroadcastDims];
  int64_t b_shape[kMaxBroadcastDims];
};

inline std::vector<int64_t> ComputeBroadcastShape(
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  const size_t ndim = std::max(a_dims.size(), b_dims.size());
  std::vector<int64_t> out_dims(ndim, 1);
  for (size_t i = 0; i < ndim; ++i) {
    const int64_t da =
        (i < ndim - a_dims.size()) ? 1 : a_dims[i - (ndim - a_dims.size())];
    const int64_t db =
        (i < ndim - b_dims.size()) ? 1 : b_dims[i - (ndim - b_dims.size())];
    CHECK(da == db || da == 1 || db == 1)
        << "CUDA elementwise: incompatible broadcast dims " << da << " vs "
        << db;
    out_dims[i] = (da == 0 || db == 0) ? 0 : std::max(da, db);
  }
  return out_dims;
}

inline std::vector<int64_t> RightAlignStrides(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    size_t ndim) {
  std::vector<int64_t> aligned(ndim, 0);
  const size_t pad = ndim - dims.size();
  for (size_t i = 0; i < dims.size(); ++i) {
    aligned[pad + i] = (dims[i] == 1) ? 0 : strides[i];
  }
  return aligned;
}

inline bool TryBuildStridedPairMeta(const std::vector<int64_t> &dims,
                                    const std::vector<int64_t> &go_strides,
                                    const std::vector<int64_t> &a_strides,
                                    StridedPairMeta *meta_out) {
  std::vector<int64_t> eff_dims, eff_go, eff_a;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] == 1) {
      continue;
    }
    if (!eff_dims.empty() &&
        static_cast<__int128>(eff_go.back()) ==
            static_cast<__int128>(go_strides[i]) *
                static_cast<__int128>(dims[i]) &&
        static_cast<__int128>(eff_a.back()) ==
            static_cast<__int128>(a_strides[i]) *
                static_cast<__int128>(dims[i])) {
      eff_dims.back() *= dims[i];
      eff_go.back() = go_strides[i];
      eff_a.back() = a_strides[i];
    } else {
      eff_dims.push_back(dims[i]);
      eff_go.push_back(go_strides[i]);
      eff_a.push_back(a_strides[i]);
    }
  }
  if (eff_dims.empty()) {
    eff_dims.push_back(1);
    eff_go.push_back(0);
    eff_a.push_back(0);
  }
  if (eff_dims.size() > static_cast<size_t>(kMaxBroadcastDims)) {
    return false;
  }
  StridedPairMeta m{};
  m.ndim = static_cast<int>(eff_dims.size());
  const auto out_str = common::ComputeLinearStrides(eff_dims);
  for (int i = 0; i < m.ndim; ++i) {
    m.out_strides[i] = out_str[i];
    m.go_strides[i] = eff_go[i];
    m.a_strides[i] = eff_a[i];
  }
  *meta_out = m;
  return true;
}

inline bool TryBuildStridedBinaryMeta(const std::vector<int64_t> &a_dims,
                                      const std::vector<int64_t> &a_strides,
                                      const std::vector<int64_t> &b_dims,
                                      const std::vector<int64_t> &b_strides,
                                      const std::vector<int64_t> &out_dims,
                                      StridedBinaryMeta *meta_out) {
  const size_t raw_ndim = out_dims.size();
  const auto a_al = RightAlignStrides(a_dims, a_strides, raw_ndim);
  const auto b_al = RightAlignStrides(b_dims, b_strides, raw_ndim);
  std::vector<int64_t> eff_dims, eff_a, eff_b;
  for (size_t i = 0; i < raw_ndim; ++i) {
    if (out_dims[i] == 1) {
      continue;
    }
    if (!eff_dims.empty() &&
        static_cast<__int128>(eff_a.back()) ==
            static_cast<__int128>(a_al[i]) *
                static_cast<__int128>(out_dims[i]) &&
        static_cast<__int128>(eff_b.back()) ==
            static_cast<__int128>(b_al[i]) *
                static_cast<__int128>(out_dims[i])) {
      eff_dims.back() *= out_dims[i];
      eff_a.back() = a_al[i];
      eff_b.back() = b_al[i];
    } else {
      eff_dims.push_back(out_dims[i]);
      eff_a.push_back(a_al[i]);
      eff_b.push_back(b_al[i]);
    }
  }
  if (eff_dims.empty()) {
    eff_dims.push_back(1);
    eff_a.push_back(0);
    eff_b.push_back(0);
  }
  if (eff_dims.size() > static_cast<size_t>(kMaxBroadcastDims)) {
    return false;
  }
  StridedBinaryMeta m{};
  m.ndim = static_cast<int>(eff_dims.size());
  const auto out_str = common::ComputeLinearStrides(eff_dims);
  for (int i = 0; i < m.ndim; ++i) {
    m.out_strides[i] = out_str[i];
    m.a_strides[i] = eff_a[i];
    m.b_strides[i] = eff_b[i];
  }
  *meta_out = m;
  return true;
}

// Build BroadcastMeta for BinaryBackward using true input strides for reading
// (`go_strides`, `a_in_strides`, `b_in_strides`) and contiguous strides for
// reducing/writing into newly allocated `grad_b` (`b_out_strides`).
inline bool TryBuildBroadcastMeta(const std::vector<int64_t> &out_dims,
                                  const std::vector<int64_t> &go_strides,
                                  const std::vector<int64_t> &a_dims,
                                  const std::vector<int64_t> *a_strides,
                                  const std::vector<int64_t> &b_dims,
                                  const std::vector<int64_t> *b_strides,
                                  bool coalesce, BroadcastMeta *meta_out) {
  const size_t raw_ndim = out_dims.size();
  const auto a_in_al =
      a_strides ? RightAlignStrides(a_dims, *a_strides, raw_ndim)
                : std::vector<int64_t>(raw_ndim, 0);
  const auto b_in_al =
      b_strides ? RightAlignStrides(b_dims, *b_strides, raw_ndim)
                : std::vector<int64_t>(raw_ndim, 0);
  const auto b_out_al =
      RightAlignStrides(b_dims, ComputeStrides(b_dims), raw_ndim);
  std::vector<int64_t> b_shape_al(raw_ndim, 1);
  std::copy_backward(b_dims.begin(), b_dims.end(), b_shape_al.end());

  std::vector<int64_t> eff_dims, eff_go, eff_ain, eff_bin, eff_bout, eff_bsh;
  if (coalesce) {
    for (size_t i = 0; i < raw_ndim; ++i) {
      if (out_dims[i] == 1) {
        continue;
      }
      if (!eff_dims.empty() &&
          static_cast<__int128>(eff_go.back()) ==
              static_cast<__int128>(go_strides[i]) *
                  static_cast<__int128>(out_dims[i]) &&
          static_cast<__int128>(eff_ain.back()) ==
              static_cast<__int128>(a_in_al[i]) *
                  static_cast<__int128>(out_dims[i]) &&
          static_cast<__int128>(eff_bin.back()) ==
              static_cast<__int128>(b_in_al[i]) *
                  static_cast<__int128>(out_dims[i]) &&
          static_cast<__int128>(eff_bout.back()) ==
              static_cast<__int128>(b_out_al[i]) *
                  static_cast<__int128>(out_dims[i])) {
        eff_dims.back() *= out_dims[i];
        eff_go.back() = go_strides[i];
        eff_ain.back() = a_in_al[i];
        eff_bin.back() = b_in_al[i];
        eff_bout.back() = b_out_al[i];
        eff_bsh.back() *= b_shape_al[i];
      } else {
        eff_dims.push_back(out_dims[i]);
        eff_go.push_back(go_strides[i]);
        eff_ain.push_back(a_in_al[i]);
        eff_bin.push_back(b_in_al[i]);
        eff_bout.push_back(b_out_al[i]);
        eff_bsh.push_back(b_shape_al[i]);
      }
    }
    if (eff_dims.empty()) {
      eff_dims.push_back(1);
      eff_go.push_back(0);
      eff_ain.push_back(0);
      eff_bin.push_back(0);
      eff_bout.push_back(0);
      eff_bsh.push_back(1);
    }
  } else {
    eff_dims = out_dims;
    eff_go = go_strides;
    eff_ain = a_in_al;
    eff_bin = b_in_al;
    eff_bout = b_out_al;
    eff_bsh = b_shape_al;
  }

  if (eff_dims.size() > static_cast<size_t>(kMaxBroadcastDims)) {
    return false;
  }
  BroadcastMeta m{};
  m.ndim = static_cast<int>(eff_dims.size());
  const auto out_str = common::ComputeLinearStrides(eff_dims);
  for (int i = 0; i < m.ndim; ++i) {
    m.out_strides[i] = out_str[i];
    m.go_strides[i] = eff_go[i];
    m.a_in_strides[i] = eff_ain[i];
    m.b_in_strides[i] = eff_bin[i];
    m.b_out_strides[i] = eff_bout[i];
    m.b_shape[i] = eff_bsh[i];
  }
  *meta_out = m;
  return true;
}

template <typename T, typename Func>
__global__ void UnaryForwardKernel(T *output, Func fn, size_t num_elements,
                                   size_t offset, const T *input) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    output[idx] = fn(input[idx]);
  }
}

template <typename T, typename Func>
__global__ void UnaryForwardStridedKernel(T *__restrict__ output, Func fn,
                                          common::StridedLayoutMeta meta,
                                          const T *__restrict__ input,
                                          size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t src_off = 0;
#pragma unroll
    for (int d = 0; d < common::kMaxStridedDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.linear_strides[d];
        rem %= meta.linear_strides[d];
        src_off += coord * meta.strides[d];
      }
    }
    output[idx] = fn(input[src_off]);
  }
}

template <typename T, typename Func>
__global__ void UnaryBackwardStridedKernel(T *__restrict__ output, Func fn,
                                           StridedPairMeta meta,
                                           size_t num_elements,
                                           const T *__restrict__ grad_output,
                                           const T *__restrict__ input) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t go_off = 0;
    int64_t a_off = 0;
#pragma unroll
    for (int d = 0; d < kMaxBroadcastDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.out_strides[d];
        rem %= meta.out_strides[d];
        go_off += coord * meta.go_strides[d];
        a_off += coord * meta.a_strides[d];
      }
    }
    output[idx] = Mul<T>(grad_output[go_off], fn(input ? input[a_off] : T(0)));
  }
}

inline bool ShapesEqual(const std::vector<int64_t> &a,
                        const std::vector<int64_t> &b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) {
      return false;
    }
  }
  return true;
}

template <typename T, typename Func>
__global__ void BinaryForwardKernel(T *__restrict__ output, Func fn,
                                    StridedBinaryMeta meta,
                                    const T *__restrict__ a,
                                    const T *__restrict__ b,
                                    size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t a_offset = 0;
    int64_t b_offset = 0;
#pragma unroll
    for (int d = 0; d < kMaxBroadcastDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.out_strides[d];
        rem %= meta.out_strides[d];
        a_offset += coord * meta.a_strides[d];
        b_offset += coord * meta.b_strides[d];
      }
    }
    output[idx] = fn(a[a_offset], b[b_offset]);
  }
}

// Fast path: no broadcast, contiguous tensors — skip CalcOffset entirely
template <typename T, typename Func>
__global__ void BinaryForwardKernelNoBroadcast(T *__restrict__ output, Func fn,
                                               const T *__restrict__ a,
                                               const T *__restrict__ b,
                                               size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = fn(a[idx], b[idx]);
  }
}

// Fast path backward: no broadcast, contiguous — skip CalcOffset entirely
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcastFast(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    size_t numel, const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    const T a = inA ? inA[idx] : T(0);
    const T b = inB ? inB[idx] : T(0);
    outA[idx] = Mul<T>(grad_out[idx], fn_a(a, b));
    outB[idx] = Mul<T>(grad_out[idx], fn_b(a, b));
  }
}

// Vectorized fast path backward: no broadcast, contiguous.
// Each thread processes VecSize elements using 128-bit loads/stores.
template <typename T, int VecSize, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcastVectorized(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    size_t numel, const T *__restrict__ grad_out, const T *__restrict__ inA,
    const T *__restrict__ inB) {
  using VecT = aligned_vector<T, VecSize>;
  const size_t num_vecs = numel / VecSize;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const size_t base = vid * VecSize;

    // 128-bit vectorized loads
    VecT g_vec = *reinterpret_cast<const VecT *>(&grad_out[base]);
    VecT a_vec, b_vec;
    if (inA) {
      a_vec = *reinterpret_cast<const VecT *>(&inA[base]);
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        a_vec.val[i] = T(0);
      }
    }
    if (inB) {
      b_vec = *reinterpret_cast<const VecT *>(&inB[base]);
    } else {
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        b_vec.val[i] = T(0);
      }
    }

    // Element-wise computation
    VecT outA_vec, outB_vec;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      outA_vec.val[i] = Mul<T>(g_vec.val[i], fn_a(a_vec.val[i], b_vec.val[i]));
      outB_vec.val[i] = Mul<T>(g_vec.val[i], fn_b(a_vec.val[i], b_vec.val[i]));
    }

    // 128-bit vectorized stores
    *reinterpret_cast<VecT *>(&outA[base]) = outA_vec;
    *reinterpret_cast<VecT *>(&outB[base]) = outB_vec;
  }

  // Handle tail elements (numel % VecSize != 0)
  const size_t tail_start = num_vecs * VecSize;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < numel; idx += grid_stride) {
    const T a = inA ? inA[idx] : T(0);
    const T b = inB ? inB[idx] : T(0);
    outA[idx] = Mul<T>(grad_out[idx], fn_a(a, b));
    outB[idx] = Mul<T>(grad_out[idx], fn_b(a, b));
  }
}

inline dim3 ChooseBlockDims(size_t num_elements) {
  return dim3(ChooseBlockSize(num_elements));
}

// launch the given kernel function with the given output and inputs
template <typename T, typename Kernel, typename... Inputs>
void LaunchKernel(Kernel &&kernel, const std::shared_ptr<Tensor> &output,
                  const Inputs &...inputs) {
  auto extract_ptrs = [](const auto &...ts) {
    return std::make_tuple(static_cast<T *>(ts ? ts->DataPtr() : nullptr)...);
  };
  auto input_ptrs = extract_ptrs(inputs...);

  const size_t num_elements = output->NumElements();
  dim3 block_dims = ChooseBlockDims(num_elements);
  dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
  const size_t step = grid_dims.x * block_dims.x;

  for (size_t offset = 0; offset < num_elements; offset += step) {
    std::apply(
        [&](auto... ptrs) { kernel(grid_dims, block_dims, offset, ptrs...); },
        input_ptrs);
  }
}

// launch a forward elementwise operation given the calculation function,
// output, and the inputs Note: currently only support unary and binary
// operations
template <typename T, typename Func, typename... Inputs>
void LaunchForward(Func func, const std::shared_ptr<Tensor> &output,
                   const Inputs &...inputs) {
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  T *output_ptr = static_cast<T *>(output->DataPtr());

  if constexpr (sizeof...(inputs) == 1) {
    // Unary case
    auto input_tuple = std::make_tuple(inputs...);
    const auto &input = std::get<0>(input_tuple);
    const size_t num_elements = output->NumElements();
    if (num_elements == 0) {
      return;
    }
    if (input->IsContiguous()) {
      LaunchKernel<T>(
          [&](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
            UnaryForwardKernel<<<grid, block, 0, cuda_stream>>>(
                output_ptr, func, num_elements, offset, ptrs...);
          },
          output, inputs...);
    } else {
      std::vector<int64_t> eff_dims, eff_strides;
      common::CollapseStridedDims(input->Dims(), input->Strides(), eff_dims,
                                  eff_strides);
      if (eff_dims.size() <= static_cast<size_t>(common::kMaxStridedDims)) {
        const auto meta = common::MakeStridedLayoutMeta(eff_dims, eff_strides);
        dim3 block_dims = ChooseBlockDims(num_elements);
        dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                                static_cast<size_t>(65535)));
        UnaryForwardStridedKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
            output_ptr, func, meta, static_cast<const T *>(input->DataPtr()),
            num_elements);
      } else {
        auto contig = core::EnsureContiguous(
            input, "CUDA UnaryForward", "elementwise_rank_exceeds_8");
        LaunchKernel<T>(
            [&](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
              UnaryForwardKernel<<<grid, block, 0, cuda_stream>>>(
                  output_ptr, func, num_elements, offset, ptrs...);
            },
            output, contig);
      }
    }
  } else if constexpr (sizeof...(inputs) == 2) {
    // Binary case
    auto input_tuple = std::make_tuple(inputs...);
    const auto &input_a = std::get<0>(input_tuple);
    const auto &input_b = std::get<1>(input_tuple);

    const auto &a_dims = input_a->Dims();
    const auto &b_dims = input_b->Dims();
    const auto &out_dims = output->Dims();
    const size_t num_elements = output->NumElements();
    if (num_elements == 0) {
      return;
    }

    // Fast path: no broadcast, contiguous — skip coordinate decomposition.
    if (ShapesEqual(a_dims, out_dims) && ShapesEqual(b_dims, out_dims) &&
        input_a->IsContiguous() && input_b->IsContiguous()) {
      const T *a_ptr = static_cast<const T *>(input_a->DataPtr());
      const T *b_ptr = static_cast<const T *>(input_b->DataPtr());
      dim3 block_dims = ChooseBlockDims(num_elements);
      dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryForwardKernelNoBroadcast<<<grid_dims, block_dims, 0, cuda_stream>>>(
          output_ptr, func, a_ptr, b_ptr, num_elements);
    } else {
      std::shared_ptr<Tensor> a_eff = input_a;
      std::shared_ptr<Tensor> b_eff = input_b;
      StridedBinaryMeta meta{};
      if (!TryBuildStridedBinaryMeta(a_dims, a_eff->Strides(), b_dims,
                                     b_eff->Strides(), out_dims, &meta)) {
        if (!a_eff->IsContiguous()) {
          a_eff = core::EnsureContiguous(a_eff, "CUDA BinaryForward",
                                         "elementwise_rank_exceeds_8");
        }
        if (!b_eff->IsContiguous()) {
          b_eff = core::EnsureContiguous(b_eff, "CUDA BinaryForward",
                                         "elementwise_rank_exceeds_8");
        }
        CHECK(TryBuildStridedBinaryMeta(a_dims, a_eff->Strides(), b_dims,
                                        b_eff->Strides(), out_dims, &meta))
            << "CUDA BinaryForward: coalesced broadcast rank exceeds "
            << kMaxBroadcastDims;
      }

      dim3 block_dims = ChooseBlockDims(num_elements);
      dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryForwardKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
          output_ptr, func, meta, static_cast<const T *>(a_eff->DataPtr()),
          static_cast<const T *>(b_eff->DataPtr()), num_elements);
    }
  } else {
    static_assert(
        sizeof...(inputs) == 1 || sizeof...(inputs) == 2,
        "LaunchForward currently only supports unary and binary operations.");
  }
}

// Backward kernel for unary operators
template <typename T, typename Func>
__global__ void UnaryBackwardKernel(T *output, Func fn, size_t num_elements,
                                    size_t offset, const T *grad_output,
                                    const T *input) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    output[idx] = Mul<T>(grad_output[idx], fn(input ? input[idx] : T(0)));
  }
}

enum class BF16Path { NoBroadcast, TwoPassHist, BlockReduce };

// Lightweight and stable selector for bf16/half execution paths.
inline BF16Path DecideBF16Path(const std::vector<int64_t> &b_shape,
                               const std::vector<int64_t> &out_shape,
                               size_t b_num_elements) {
  if (ShapesEqual(b_shape, out_shape)) {
    return BF16Path::NoBroadcast;
  }
  const bool varies_last = (b_shape.back() > 1);
  if (varies_last) {
    if (b_num_elements <= 4096) {
      return BF16Path::TwoPassHist;  // shared histogram two-pass path
    }
  }
  return BF16Path::BlockReduce;  // fallback to block reduction kernel otherwise
}

// Each element maps one-to-one to newly allocated contiguous outA[idx] and
// outB[idx], while reading grad_out, inA, and inB with their true strides.
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcast(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    BroadcastMeta meta, size_t numel, const T *__restrict__ grad_out,
    const T *__restrict__ inA, const T *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t go_off = 0, a_off = 0, b_off = 0;
#pragma unroll
    for (int d = 0; d < kMaxBroadcastDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.out_strides[d];
        rem %= meta.out_strides[d];
        go_off += coord * meta.go_strides[d];
        a_off += coord * meta.a_in_strides[d];
        b_off += coord * meta.b_in_strides[d];
      }
    }

    const T a = inA ? inA[a_off] : T(0);
    const T b = inB ? inB[b_off] : T(0);
    const T go = grad_out[go_off];

    outA[idx] = Mul<T>(go, fn_a(a, b));
    outB[idx] = common::cuda::Cast<T>(Mul<T>(go, fn_b(a, b)));
  }
}

// First pass of histogram two-pass strategy: per-block accumulation in shared
// memory.
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardBhistPass1Kernel(
    T *__restrict__ outA, float *__restrict__ work, FuncA fn_a, FuncB fn_b,
    BroadcastMeta meta, size_t numel, int K, const T *__restrict__ grad_out,
    const T *__restrict__ inA, const T *__restrict__ inB) {
  extern __shared__ float s_hist[];  // dynamic shared memory: K bins plus
                                     // padding for every 32 buckets
  const int pad = K >> 5;  // insert one padding slot for every 32 buckets
  const int hist_len = K + pad;

  // Zero the shared histogram buffer.
  for (int t = threadIdx.x; t < hist_len; t += blockDim.x) {
    s_hist[t] = 0.0f;
  }
  __syncthreads();

  const size_t total_threads = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += total_threads) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t go_off = 0, a_in_off = 0, b_in_off = 0, b_out_off = 0;
#pragma unroll
    for (int d = 0; d < kMaxBroadcastDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.out_strides[d];
        rem %= meta.out_strides[d];
        go_off += coord * meta.go_strides[d];
        a_in_off += coord * meta.a_in_strides[d];
        b_in_off += coord * meta.b_in_strides[d];
        b_out_off += coord * meta.b_out_strides[d];
      }
    }
    const int bin = static_cast<int>(b_out_off);  // contiguous bin in [0, K)
    const int pbin = bin + (bin >> 5);            // apply padding mapping

    const T a = inA ? inA[a_in_off] : T(0);
    const T b = inB ? inB[b_in_off] : T(0);
    const T go = grad_out[go_off];

    // A is not broadcast and outA is contiguous, so write directly at idx.
    outA[idx] = Mul<T>(go, fn_a(a, b));

    // Accumulate B's contribution into the shared histogram using float
    // precision.
    const float g = common::cuda::Cast<float>(Mul<T>(go, fn_b(a, b)));
    atomicAdd(&s_hist[pbin], g);
  }
  __syncthreads();

  // Write this block's histogram back to the global workspace: work[block, :].
  float *dst = work + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(K);
  for (int bin = threadIdx.x; bin < K; bin += blockDim.x) {
    const int pbin = bin + (bin >> 5);
    dst[bin] = s_hist[pbin];
  }
}

// Second pass for histogram path: tile the workspace along CTA dimension and
// atomically add into float buffer.
template <typename T>
__global__ void BinaryBackwardBhistPass2Reduce2D(const float *__restrict__ work,
                                                 float *__restrict__ outB_accum,
                                                 size_t numBlocks, int K,
                                                 int tile_height) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= K) {
    return;
  }

  const size_t begin_row =
      static_cast<size_t>(blockIdx.y) * static_cast<size_t>(tile_height);
  const size_t end_row =
      min(begin_row + static_cast<size_t>(tile_height), numBlocks);

  float acc = 0.0f;
  for (size_t row = begin_row; row < end_row; ++row) {
    acc += work[row * static_cast<size_t>(K) + k];
  }

  atomicAdd(outB_accum + k, acc);
}

// Convert the accumulated float buffer back to the target type
// (bf16/half/float).
template <typename T>
__global__ void CastFloatToTBhist(const float *__restrict__ src,
                                  T *__restrict__ dst, int K) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < K) {
    dst[k] = common::cuda::Cast<T>(src[k]);
  }
}

// Legacy single-dimensional reduction fallback for small grids where atomic
// tiling is unnecessary.
template <typename T>
__global__ void BinaryBackwardBhistPass2Reduce1D(const float *__restrict__ work,
                                                 T *__restrict__ outB,
                                                 size_t numBlocks, int K) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= static_cast<size_t>(K)) {
    return;
  }

  float acc = 0.0f;
  for (size_t b = 0; b < numBlocks; ++b) {
    acc += work[b * static_cast<size_t>(K) + k];
  }
  outB[k] = common::cuda::Cast<T>(acc);
}

// Helper that materializes the two-pass histogram path for bf16/half B
// gradients.
template <typename T, typename FuncA, typename FuncB>
void BinaryBackwardBhistLaunch(FuncA fn_a, FuncB fn_b, T *outA, T *outB,
                               const T *grad_out, const BroadcastMeta &meta,
                               size_t numel, int K, const T *inA, const T *inB,
                               cudaStream_t stream) {
  const int kBlockSize = 256;
  int grid = static_cast<int>((numel + kBlockSize - 1) / kBlockSize);
  if (grid < 1) {
    grid = 1;
  }

  // Workspace layout: [grid, K] floats.
  float *work = nullptr;
  CUDA_CHECK(cudaMallocAsync(
      &work, static_cast<size_t>(grid) * static_cast<size_t>(K) * sizeof(float),
      stream));

  // Pass 1: per-block histogram accumulation.
  const size_t smem_bytes = static_cast<size_t>(K + (K >> 5)) * sizeof(float);
  BinaryBackwardBhistPass1Kernel<T, FuncA, FuncB>
      <<<grid, kBlockSize, smem_bytes, stream>>>(outA, work, fn_a, fn_b, meta,
                                                 numel, K, grad_out, inA, inB);
  CUDA_CHECK(cudaGetLastError());

  // Pass 2: choose between 1D and 2D reductions depending on workload shape.
  int dev = 0;
  int sm_count = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));

  const int RED_THREADS = 256;
  const int oneD_blocks = (K + RED_THREADS - 1) / RED_THREADS;

  // Use the 2D path when the 1D kernel underutilizes the SMs and there are many
  // partial histograms to merge.
  const bool use2D = (oneD_blocks < sm_count) && (grid > 4 * sm_count);

  if (!use2D) {
    // Fallback: reuse the legacy 1D kernel without atomics.
    const dim3 rgrid(oneD_blocks);
    const dim3 rblock(RED_THREADS);
    BinaryBackwardBhistPass2Reduce1D<T><<<rgrid, rblock, 0, stream>>>(
        work, outB, static_cast<size_t>(grid), K);
    CUDA_CHECK(cudaGetLastError());
  } else {
    // 2D tiling path: slice the workspace and accumulate using float atomics.
    constexpr int kTileHeight =
        128;  // rows per CTA; tune between 128 and 256 if needed
    float *outB_accum = nullptr;
    CUDA_CHECK(cudaMallocAsync(&outB_accum,
                               static_cast<size_t>(K) * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(outB_accum, 0,
                               static_cast<size_t>(K) * sizeof(float), stream));

    const dim3 rblock(RED_THREADS, 1, 1);
    const dim3 rgrid2((K + RED_THREADS - 1) / RED_THREADS,
                      (grid + kTileHeight - 1) / kTileHeight, 1);

    BinaryBackwardBhistPass2Reduce2D<T><<<rgrid2, rblock, 0, stream>>>(
        work, outB_accum, static_cast<size_t>(grid), K, kTileHeight);
    CUDA_CHECK(cudaGetLastError());

    // Convert accumulated floats back to the target dtype.
    const dim3 cgrid((K + RED_THREADS - 1) / RED_THREADS);
    CastFloatToTBhist<T>
        <<<cgrid, RED_THREADS, 0, stream>>>(outB_accum, outB, K);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFreeAsync(outB_accum, stream));
  }

  CUDA_CHECK(cudaFreeAsync(work, stream));
}

// Backward kernel for binary operators
// TODO(lzm): determining and passing b_is_broadcasted from the caller; optimize
// further
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernel(T *output_a, T *output_b, FuncA fn_a,
                                     FuncB fn_b, BroadcastMeta meta,
                                     size_t num_elements, const T *grad_output,
                                     const T *input_a, const T *input_b) {
  extern __shared__ char shared_memory[];
  const int tid = threadIdx.x;
  const int lane_id = tid % kLogicalWarpSize;
  const int logical_warp_id = tid / kLogicalWarpSize;

  using WarpReduce = cub::WarpReduce<float, kLogicalWarpSize>;
  auto *temp_storage =
      reinterpret_cast<typename WarpReduce::TempStorage *>(shared_memory);

  size_t idx = blockIdx.x * blockDim.x + tid;
  bool in_bounds = (idx < num_elements);

  int64_t b_offset = 0;
  T a_val = T(0), b_val = T(0);
  float grad_val = 0.0f;

  if (in_bounds) {
    int64_t rem = static_cast<int64_t>(idx);
    int64_t go_off = 0, a_in_off = 0, b_in_off = 0;
#pragma unroll
    for (int d = 0; d < kMaxBroadcastDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.out_strides[d];
        rem %= meta.out_strides[d];
        go_off += coord * meta.go_strides[d];
        a_in_off += coord * meta.a_in_strides[d];
        b_in_off += coord * meta.b_in_strides[d];
        b_offset += coord * meta.b_out_strides[d];
      }
    }
    a_val = input_a ? input_a[a_in_off] : T(0);
    b_val = input_b ? input_b[b_in_off] : T(0);
    const T go = grad_output[go_off];
    output_a[idx] = Mul<T>(go, fn_a(a_val, b_val));
    grad_val = common::cuda::Cast<float>(Mul<T>(go, fn_b(a_val, b_val)));
  }

  using WarpMask = decltype(__ballot_sync(~uint64_t{0}, true));
  const WarpMask full_mask = ~WarpMask{0};
  const WarpMask physical_active_mask = __ballot_sync(full_mask, in_bounds);
  const int physical_lane = tid % warpSize;
  const int logical_base =
      (physical_lane / kLogicalWarpSize) * kLogicalWarpSize;
  const WarpMask logical_lane_mask =
      static_cast<WarpMask>(uint64_t{0xffffffff} << logical_base);
  const WarpMask active_mask = physical_active_mask & logical_lane_mask;
  if (active_mask == 0) {
    return;
  }

  const unsigned logical_active_mask =
      static_cast<unsigned>(static_cast<uint64_t>(active_mask) >> logical_base);
  const int leader = __ffs(logical_active_mask) - 1;
  // All lanes in a nonempty logical warp participate, including out-of-bounds
  // lanes with zero gradients. Use the active mask only to select valid offsets
  // so warp_uniform agrees across all lanes before Sum.
  const int64_t common_offset =
      __shfl_sync(logical_lane_mask, b_offset, leader, kLogicalWarpSize);

  bool warp_uniform = true;
  for (int i = 0; i < kLogicalWarpSize; ++i) {
    if (!(logical_active_mask & (unsigned{1} << i))) {
      continue;
    }
    const int64_t offset_i =
        __shfl_sync(logical_lane_mask, b_offset, i, kLogicalWarpSize);
    if (offset_i != common_offset) {
      warp_uniform = false;
      break;
    }
  }

  if (warp_uniform) {
    const float reduced =
        WarpReduce(temp_storage[logical_warp_id]).Sum(grad_val);
    if (lane_id == leader) {
      // FIXME(lzm): atomicAdd is much slower for bf16 and half compared to
      // float, needs further optimization
      atomicAdd(&output_b[common_offset], common::cuda::Cast<T>(reduced));
    }
  } else if (in_bounds) {
    // FIXME(lzm): atomicAdd is much slower for bf16 and half compared to float,
    // needs further optimization
    atomicAdd(&output_b[b_offset], common::cuda::Cast<T>(grad_val));
  }
}

// NOTE(dcj): Specialized BinaryBackwardKernel for low-precision types (__half /
// bfloat16)
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernel(T *output_a, T *output_b, FuncA fn_a,
                                     FuncB fn_b, BroadcastMeta meta,
                                     size_t num_elements, size_t b_num_elements,
                                     const T *grad_output, const T *input_a,
                                     const T *input_b, bool fast_atomics) {
  const int tid = threadIdx.x;
  const int block_threads = blockDim.x;
  const int global_idx = blockIdx.x * blockDim.x + tid;
  bool in_bounds = (global_idx < num_elements);

  // Dynamic shared memory layout: split offsets and gradients into parallel
  // arrays.
  extern __shared__ char shared_memory[];
  int64_t *s_offset = reinterpret_cast<int64_t *>(shared_memory);
  float *s_grad = reinterpret_cast<float *>(s_offset + block_threads +
                                            block_threads / kLogicalWarpSize);

  // Padding: insert one slot per 32 threads to avoid bank conflicts.
  const int padded_tid = tid + (tid >> 5);

  // Each thread calculates its own input offsets and contiguous b_offset
  int64_t b_offset = 0;
  float grad_val = 0.0f;
  T a_val = T(0), b_val = T(0);

  if (in_bounds) {
    int64_t rem = static_cast<int64_t>(global_idx);
    int64_t go_off = 0, a_in_off = 0, b_in_off = 0;
#pragma unroll
    for (int d = 0; d < kMaxBroadcastDims; ++d) {
      if (d < meta.ndim) {
        const int64_t coord = rem / meta.out_strides[d];
        rem %= meta.out_strides[d];
        go_off += coord * meta.go_strides[d];
        a_in_off += coord * meta.a_in_strides[d];
        b_in_off += coord * meta.b_in_strides[d];
        b_offset += coord * meta.b_out_strides[d];
      }
    }

    a_val = input_a ? input_a[a_in_off] : T(0);
    b_val = input_b ? input_b[b_in_off] : T(0);
    const T go = grad_output[go_off];

    // Compute gradient contribution for contiguous output_a
    output_a[global_idx] = Mul<T>(go, fn_a(a_val, b_val));
    // Store gradient contribution for output_b in float for accumulation
    grad_val = common::cuda::Cast<float>(Mul<T>(go, fn_b(a_val, b_val)));
  }

  // Store partial results in shared memory.
  s_offset[padded_tid] = in_bounds ? b_offset : -1;
  s_grad[padded_tid] = grad_val;

  __syncthreads();

  // Perform block-wide reduction with padded indices.
  for (int stride = 1; stride < block_threads; stride *= 2) {
    __syncthreads();
    if ((tid % (2 * stride)) == 0 && (tid + stride) < block_threads) {
      const int p1 = tid + (tid >> 5);
      const int p2 = (tid + stride) + ((tid + stride) >> 5);

      if (s_offset[p1] == s_offset[p2] && s_offset[p1] != -1) {
        s_grad[p1] += s_grad[p2];
        s_offset[p2] = -1;
      }
    }
  }
  __syncthreads();

  // Write final result back to global memory
  if (in_bounds) {
    const int shared_idx = tid + (tid >> 5);
    if (s_offset[shared_idx] != -1) {
      fastAtomicAdd<T, size_t>(output_b, s_offset[shared_idx], b_num_elements,
                               common::cuda::Cast<T>(s_grad[shared_idx]),
                               fast_atomics);
    }
  }
}

// launch unary operator's backward kernel
template <typename T, typename Func, typename... Inputs>
void LaunchBackward(Func func, const std::shared_ptr<Tensor> &output,
                    const std::shared_ptr<Tensor> &grad_output,
                    const Inputs &...inputs) {
  const size_t num_elements = output->NumElements();
  if (num_elements == 0) {
    return;
  }
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  T *output_ptr = static_cast<T *>(output->DataPtr());

  auto input_tuple = std::make_tuple(inputs...);
  const auto &input_a = std::get<0>(input_tuple);
  if (grad_output->IsContiguous() && (!input_a || input_a->IsContiguous())) {
    const T *grad_ptr = static_cast<const T *>(grad_output->DataPtr());
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
          UnaryBackwardKernel<<<grid, block, 0, cuda_stream>>>(
              output_ptr, func, num_elements, offset, grad_ptr, ptrs...);
        },
        output, inputs...);
    return;
  }

  std::shared_ptr<Tensor> go_eff = grad_output;
  std::shared_ptr<Tensor> a_eff = input_a;
  const std::vector<int64_t> zero_strides(output->Dims().size(), 0);
  StridedPairMeta meta{};
  if (!TryBuildStridedPairMeta(output->Dims(), go_eff->Strides(),
                               a_eff ? a_eff->Strides() : zero_strides,
                               &meta)) {
    if (!go_eff->IsContiguous()) {
      go_eff = core::EnsureContiguous(go_eff, "CUDA UnaryBackward",
                                      "elementwise_rank_exceeds_8");
    }
    if (a_eff && !a_eff->IsContiguous()) {
      a_eff = core::EnsureContiguous(a_eff, "CUDA UnaryBackward",
                                     "elementwise_rank_exceeds_8");
    }
    const T *grad_ptr = static_cast<const T *>(go_eff->DataPtr());
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
          UnaryBackwardKernel<<<grid, block, 0, cuda_stream>>>(
              output_ptr, func, num_elements, offset, grad_ptr, ptrs...);
        },
        output, a_eff);
    return;
  }

  dim3 block_dims = ChooseBlockDims(num_elements);
  dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                          static_cast<size_t>(65535)));
  UnaryBackwardStridedKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(
      output_ptr, func, meta, num_elements,
      static_cast<const T *>(go_eff->DataPtr()),
      a_eff ? static_cast<const T *>(a_eff->DataPtr()) : nullptr);
}

// launch binary operator's backward kernel (supports contiguous fast path,
// same-shape strided path, and one-way broadcast `b -> a` with real strides).
template <typename T, typename FuncA, typename FuncB, typename... Inputs>
void LaunchBackward(FuncA fun_a, FuncB fun_b,
                    const std::shared_ptr<Tensor> &output_a,
                    const std::shared_ptr<Tensor> &output_b,
                    const std::vector<int64_t> &a_dims,
                    const std::vector<int64_t> &b_dims,
                    const std::shared_ptr<Tensor> &grad_output,
                    const Inputs &...inputs) {
  auto device = output_a->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();

  T *output_a_ptr = static_cast<T *>(output_a->DataPtr());
  T *output_b_ptr = static_cast<T *>(output_b->DataPtr());

  const auto &out_dims = grad_output->Dims();
  const size_t num_elements = grad_output->NumElements();
  if (num_elements == 0) {
    return;
  }

  auto input_tuple = std::make_tuple(inputs...);
  std::shared_ptr<Tensor> in_a = std::get<0>(input_tuple);
  std::shared_ptr<Tensor> in_b = std::get<1>(input_tuple);
  std::shared_ptr<Tensor> go_eff = grad_output;

  const bool no_broadcast =
      ShapesEqual(a_dims, b_dims) && ShapesEqual(a_dims, out_dims);
  const bool all_contiguous = go_eff->IsContiguous() &&
                              (!in_a || in_a->IsContiguous()) &&
                              (!in_b || in_b->IsContiguous());

  // Fast path: no broadcast, contiguous — 128-bit vectorized loads/stores.
  if (no_broadcast && all_contiguous) {
    const T *grad_output_ptr = static_cast<const T *>(go_eff->DataPtr());
    const T *input_a_ptr =
        in_a ? static_cast<const T *>(in_a->DataPtr()) : nullptr;
    const T *input_b_ptr =
        in_b ? static_cast<const T *>(in_b->DataPtr()) : nullptr;

    constexpr int VecSize = kVecSize<T>;
    const bool can_vectorize =
        (num_elements >= static_cast<size_t>(VecSize)) &&
        (reinterpret_cast<uintptr_t>(output_a_ptr) % (sizeof(T) * VecSize) ==
         0) &&
        (reinterpret_cast<uintptr_t>(output_b_ptr) % (sizeof(T) * VecSize) ==
         0) &&
        (reinterpret_cast<uintptr_t>(grad_output_ptr) % (sizeof(T) * VecSize) ==
         0) &&
        (!input_a_ptr ||
         reinterpret_cast<uintptr_t>(input_a_ptr) % (sizeof(T) * VecSize) ==
             0) &&
        (!input_b_ptr ||
         reinterpret_cast<uintptr_t>(input_b_ptr) % (sizeof(T) * VecSize) == 0);

    if (can_vectorize) {
      const size_t num_vecs = num_elements / VecSize;
      dim3 block_dims(std::min(static_cast<size_t>(256),
                               std::min(num_vecs, static_cast<size_t>(1024))));
      dim3 grid_dims(std::min(CEIL_DIV(num_vecs, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryBackwardKernelNoBroadcastVectorized<T, VecSize>
          <<<grid_dims, block_dims, 0, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, num_elements,
              grad_output_ptr, input_a_ptr, input_b_ptr);
    } else {
      dim3 block_dims = ChooseBlockDims(num_elements);
      dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryBackwardKernelNoBroadcastFast<<<grid_dims, block_dims, 0, stream>>>(
          output_a_ptr, output_b_ptr, fun_a, fun_b, num_elements,
          grad_output_ptr, input_a_ptr, input_b_ptr);
    }
    return;
  }

  // Same-shape strided (no broadcast) path: direct contiguous writes, zero
  // atomics, zero Fill(0), works identically for FP32 and BF16.
  if (no_broadcast) {
    BroadcastMeta meta{};
    if (!TryBuildBroadcastMeta(out_dims, go_eff->Strides(), a_dims,
                               in_a ? &in_a->Strides() : nullptr, b_dims,
                               in_b ? &in_b->Strides() : nullptr,
                               /*coalesce=*/true, &meta)) {
      if (!go_eff->IsContiguous()) {
        go_eff = core::EnsureContiguous(go_eff, "CUDA BinaryBackward",
                                        "elementwise_rank_exceeds_8");
      }
      if (in_a && !in_a->IsContiguous()) {
        in_a = core::EnsureContiguous(in_a, "CUDA BinaryBackward",
                                      "elementwise_rank_exceeds_8");
      }
      if (in_b && !in_b->IsContiguous()) {
        in_b = core::EnsureContiguous(in_b, "CUDA BinaryBackward",
                                      "elementwise_rank_exceeds_8");
      }
      CHECK(TryBuildBroadcastMeta(out_dims, go_eff->Strides(), a_dims,
                                  in_a ? &in_a->Strides() : nullptr, b_dims,
                                  in_b ? &in_b->Strides() : nullptr,
                                  /*coalesce=*/true, &meta));
    }
    dim3 block_dims = ChooseBlockDims(num_elements);
    dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                            static_cast<size_t>(65535)));
    BinaryBackwardKernelNoBroadcast<T, FuncA, FuncB>
        <<<grid_dims, block_dims, 0, stream>>>(
            output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements,
            static_cast<const T *>(go_eff->DataPtr()),
            in_a ? static_cast<const T *>(in_a->DataPtr()) : nullptr,
            in_b ? static_cast<const T *>(in_b->DataPtr()) : nullptr);
    return;
  }

  // Broadcast path (one-way `b -> a`): pass real input strides & contiguous
  // output reduction strides by value via kernel parameter memory.
  BroadcastMeta meta{};
  if (!TryBuildBroadcastMeta(out_dims, go_eff->Strides(), a_dims,
                             in_a ? &in_a->Strides() : nullptr, b_dims,
                             in_b ? &in_b->Strides() : nullptr,
                             /*coalesce=*/false, &meta)) {
    if (!go_eff->IsContiguous()) {
      go_eff = core::EnsureContiguous(go_eff, "CUDA BinaryBackward",
                                      "elementwise_rank_exceeds_8");
    }
    if (in_a && !in_a->IsContiguous()) {
      in_a = core::EnsureContiguous(in_a, "CUDA BinaryBackward",
                                    "elementwise_rank_exceeds_8");
    }
    if (in_b && !in_b->IsContiguous()) {
      in_b = core::EnsureContiguous(in_b, "CUDA BinaryBackward",
                                    "elementwise_rank_exceeds_8");
    }
    CHECK(TryBuildBroadcastMeta(out_dims, go_eff->Strides(), a_dims,
                                in_a ? &in_a->Strides() : nullptr, b_dims,
                                in_b ? &in_b->Strides() : nullptr,
                                /*coalesce=*/true, &meta))
        << "CUDA BinaryBackward: broadcast rank exceeds " << kMaxBroadcastDims;
  }
  const T *grad_output_ptr = static_cast<const T *>(go_eff->DataPtr());

  if constexpr (std::is_same_v<T, float>) {
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t /*offset*/, auto... ptrs) {
          const int block_threads = static_cast<int>(block.x);
          const int num_warps = CEIL_DIV(block_threads, kLogicalWarpSize);
          const size_t smem_size =
              num_warps *
              sizeof(cub::WarpReduce<float, kLogicalWarpSize>::TempStorage);
          BinaryBackwardKernel<<<grid, block, smem_size, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements,
              grad_output_ptr, ptrs...);
        },
        output_a, in_a, in_b);
  } else if constexpr (std::is_same_v<T, __half> ||
                       std::is_same_v<T, __nv_bfloat16>) {
    const int ndim = meta.ndim;
    std::vector<int64_t> b_shape(meta.b_shape, meta.b_shape + ndim);
    const std::vector<int64_t> &out_shape = out_dims;

    size_t b_num_elements = 1;
    for (auto v : b_shape) {
      b_num_elements *= static_cast<size_t>(v);
    }
    const int K_linear = static_cast<int>(b_num_elements);

    const BF16Path path = DecideBF16Path(b_shape, out_shape, b_num_elements);

    if (path == BF16Path::NoBroadcast) {
      LaunchKernel<T>(
          [=](dim3 grid, dim3 block, size_t /*offset*/, auto... ptrs) {
            BinaryBackwardKernelNoBroadcast<T, FuncA, FuncB>
                <<<grid, block, 0, stream>>>(output_a_ptr, output_b_ptr, fun_a,
                                             fun_b, meta, num_elements,
                                             grad_output_ptr, ptrs...);
          },
          output_a, in_a, in_b);
      return;
    }

    if (path == BF16Path::TwoPassHist) {
      LaunchKernel<T>(
          [=](dim3 /*grid*/, dim3 /*block*/, size_t /*offset*/,
              const T *input_a_ptr, const T *input_b_ptr) {
            BinaryBackwardBhistLaunch<T, FuncA, FuncB>(
                fun_a, fun_b, output_a_ptr, output_b_ptr, grad_output_ptr, meta,
                num_elements, K_linear, input_a_ptr, input_b_ptr, stream);
          },
          output_a, in_a, in_b);
      return;
    }

    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t /*offset*/, auto... ptrs) {
          const int block_threads = static_cast<int>(block.x);
          const int padded_block =
              block_threads + block_threads / kLogicalWarpSize;
          const size_t smem_size = static_cast<size_t>(padded_block) *
                                   (sizeof(int64_t) + sizeof(float));
          BinaryBackwardKernel<<<grid, block, smem_size, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements,
              output_b->NumElements(), grad_output_ptr, ptrs...,
              /*fast_atomics=*/true);
        },
        output_a, in_a, in_b);
  }
}

std::shared_ptr<Tensor> ReduceGradToShapeCuda(
    std::shared_ptr<Tensor> grad, const std::vector<int64_t> &target_dims) {
  const auto dev_type = grad->GetDevice().type();
  while (grad->Dims().size() > target_dims.size()) {
    grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {dev_type, "SumForward"}, grad, int64_t{0}, false);
  }
  for (size_t d = 0; d < target_dims.size(); ++d) {
    if (target_dims[d] == 1 && grad->Dims()[d] != 1) {
      grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
          {dev_type, "SumForward"}, grad, static_cast<int64_t>(d), true);
    }
  }
  return grad;
}

template <typename Func>
std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input,
                                     Func unary_fn) {
  auto dtype = input->Dtype();
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());

  switch (dtype) {
    DISPATCH_CASE(WRAP(LaunchForward<float>(unary_fn, output, input);),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP(LaunchForward<nv_bfloat16>(unary_fn, output, input);),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP(LaunchForward<int64_t>(unary_fn, output, input);),
                  DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA unary forward: 'Unsupported data type'");
  }

  return output;
}

template <typename Func>
std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, Func unary_fn) {
  auto dtype = grad_output->Dtype();
  auto a_dtype = a ? a->Dtype() : dtype;
  DataType promoted_type = PromoteDataTypes(dtype, a_dtype);

  auto grad_output_promoted =
      dtype == promoted_type
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(promoted_type));
  auto a_promoted = a_dtype == promoted_type
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto output = std::make_shared<Tensor>(grad_output->Dims(), promoted_type,
                                         grad_output->GetDevice());

  switch (promoted_type) {
    DISPATCH_CASE(WRAP({
                    LaunchBackward<float>(unary_fn, output,
                                          grad_output_promoted, a_promoted);
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP({
                    LaunchBackward<nv_bfloat16>(
                        unary_fn, output, grad_output_promoted, a_promoted);
                  }),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP({
                    LaunchBackward<int64_t>(unary_fn, output,
                                            grad_output_promoted, a_promoted);
                  }),
                  DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA unary backward: 'Unsupported data type'");
  }

  return output;
}

template <typename Func>
std::shared_ptr<Tensor> BinaryForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b,
                                      Func binary_fn) {
  auto a_dtype = a->Dtype();
  auto b_dtype = b->Dtype();

  DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);

  auto a_promoted = a_dtype == promoted_type
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto b_promoted = b_dtype == promoted_type
                        ? b
                        : std::make_shared<Tensor>(b->To(promoted_type));
  // Supports general bidirectional and different-rank broadcasting with real
  // input strides on both `a` and `b`.
  const auto out_dims = ComputeBroadcastShape(a->Dims(), b->Dims());
  auto output =
      std::make_shared<Tensor>(out_dims, promoted_type, a->GetDevice());

  switch (promoted_type) {
    DISPATCH_CASE(
        WRAP(LaunchForward<float>(binary_fn, output, a_promoted, b_promoted);),
        DataType::kFLOAT32)
    DISPATCH_CASE(WRAP(LaunchForward<nv_bfloat16>(binary_fn, output, a_promoted,
                                                  b_promoted);),
                  DataType::kBFLOAT16)
    DISPATCH_CASE(WRAP(LaunchForward<int64_t>(binary_fn, output, a_promoted,
                                              b_promoted);),
                  DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA binary forward: 'Unsupported data type'");
  }

  return output;
}

template <typename FuncA, typename FuncB>
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    FuncA fn_a, FuncB fn_b) {
  const auto out_dims = ComputeBroadcastShape(a_dims, b_dims);
  CHECK(grad_output->Dims() == out_dims);
  const auto a_num_elements = std::accumulate(a_dims.begin(), a_dims.end(),
                                              int64_t{1},
                                              std::multiplies<int64_t>());
  const auto b_num_elements = std::accumulate(b_dims.begin(), b_dims.end(),
                                              int64_t{1},
                                              std::multiplies<int64_t>());

  std::shared_ptr<Tensor> a_promoted = a;
  std::shared_ptr<Tensor> b_promoted = b;
  std::shared_ptr<Tensor> grad_output_promoted = grad_output;

  auto dtype = grad_output_promoted->Dtype();
  auto device = grad_output->GetDevice();

  auto a_dtype = a_promoted ? a_promoted->Dtype() : dtype;
  auto b_dtype = b_promoted ? b_promoted->Dtype() : dtype;
  // Compute dtype determined by saved tensors (forward compute dtype), not
  // grad_output
  DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);

  auto promote_if_needed = [&](std::shared_ptr<Tensor> &t,
                               size_t expected_numel, DataType promoted_type) {
    if (t) {
      CHECK(expected_numel == t->NumElements());
      if (t->Dtype() != promoted_type) {
        t = std::make_shared<Tensor>(t->To(promoted_type));
      }
    }
  };
  promote_if_needed(a_promoted, static_cast<size_t>(a_num_elements),
                    promoted_type);
  promote_if_needed(b_promoted, static_cast<size_t>(b_num_elements),
                    promoted_type);
  if (dtype != promoted_type) {
    grad_output_promoted =
        std::make_shared<Tensor>(grad_output_promoted->To(promoted_type));
  }

  if (grad_output_promoted->NumElements() == 0) {
    auto grad_a = std::make_shared<Tensor>(a_dims, promoted_type, device);
    auto grad_b = std::make_shared<Tensor>(b_dims, promoted_type, device);
    if (grad_a->NumElements() > 0) grad_a->Fill(0.0f);
    if (grad_b->NumElements() > 0) grad_b->Fill(0.0f);
    return {grad_a, grad_b};
  }

  // General bidirectional broadcast (`a_dims != out_dims`): compute full-shape
  // unreduced gradients in one fused strided pass, then sum-reduce along each
  // operand's broadcasted/prepended dimensions via SumForward.
  if (!ShapesEqual(a_dims, out_dims)) {
    auto full_a = std::make_shared<Tensor>(out_dims, promoted_type, device);
    auto full_b = std::make_shared<Tensor>(out_dims, promoted_type, device);
    const auto &stream =
        dynamic_cast<infini_train::core::cuda::CudaStream *>(
            infini_train::core::GetDeviceGuardImpl(device.type())
                ->GetStream(device))
            ->cuda_stream();
    std::shared_ptr<Tensor> go_eff = grad_output_promoted;
    std::shared_ptr<Tensor> a_eff = a_promoted;
    std::shared_ptr<Tensor> b_eff = b_promoted;
    BroadcastMeta meta{};
    if (!TryBuildBroadcastMeta(out_dims, go_eff->Strides(), a_dims,
                               a_eff ? &a_eff->Strides() : nullptr, b_dims,
                               b_eff ? &b_eff->Strides() : nullptr,
                               /*coalesce=*/true, &meta)) {
      if (!go_eff->IsContiguous()) {
        go_eff = core::EnsureContiguous(go_eff, "CUDA BinaryBackward",
                                        "elementwise_rank_exceeds_8");
      }
      if (a_eff && !a_eff->IsContiguous()) {
        a_eff = core::EnsureContiguous(a_eff, "CUDA BinaryBackward",
                                       "elementwise_rank_exceeds_8");
      }
      if (b_eff && !b_eff->IsContiguous()) {
        b_eff = core::EnsureContiguous(b_eff, "CUDA BinaryBackward",
                                       "elementwise_rank_exceeds_8");
      }
      CHECK(TryBuildBroadcastMeta(out_dims, go_eff->Strides(), a_dims,
                                  a_eff ? &a_eff->Strides() : nullptr, b_dims,
                                  b_eff ? &b_eff->Strides() : nullptr,
                                  /*coalesce=*/true, &meta));
    }
    const size_t numel = go_eff->NumElements();
    dim3 block_dims = ChooseBlockDims(numel);
    dim3 grid_dims(
        std::min(CEIL_DIV(numel, block_dims.x), static_cast<size_t>(65535)));
    switch (promoted_type) {
      DISPATCH_CASE(
          WRAP({
            BinaryBackwardKernelNoBroadcast<float, FuncA, FuncB>
                <<<grid_dims, block_dims, 0, stream>>>(
                    static_cast<float *>(full_a->DataPtr()),
                    static_cast<float *>(full_b->DataPtr()), fn_a, fn_b, meta,
                    numel, static_cast<const float *>(go_eff->DataPtr()),
                    a_eff ? static_cast<const float *>(a_eff->DataPtr())
                          : nullptr,
                    b_eff ? static_cast<const float *>(b_eff->DataPtr())
                          : nullptr);
          }),
          DataType::kFLOAT32)
      DISPATCH_CASE(
          WRAP({
            BinaryBackwardKernelNoBroadcast<nv_bfloat16, FuncA, FuncB>
                <<<grid_dims, block_dims, 0, stream>>>(
                    static_cast<nv_bfloat16 *>(full_a->DataPtr()),
                    static_cast<nv_bfloat16 *>(full_b->DataPtr()), fn_a, fn_b,
                    meta, numel,
                    static_cast<const nv_bfloat16 *>(go_eff->DataPtr()),
                    a_eff ? static_cast<const nv_bfloat16 *>(a_eff->DataPtr())
                          : nullptr,
                    b_eff ? static_cast<const nv_bfloat16 *>(b_eff->DataPtr())
                          : nullptr);
          }),
          DataType::kBFLOAT16)
      default:
        LOG_LOC(FATAL, "CUDA binary backward: 'Unsupported data type'");
    }
    return {ReduceGradToShapeCuda(full_a, a_dims),
            ReduceGradToShapeCuda(full_b, b_dims)};
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, promoted_type, device);
  auto grad_b = std::make_shared<Tensor>(b_dims, promoted_type, device);

  // Only Fill(0) grad_b when broadcast is needed (grad_a is written 1-to-1 at
  // idx without atomics, so grad_a never needs Fill(0)!).
  const bool needs_b_broadcast = !ShapesEqual(a_dims, b_dims);

  switch (promoted_type) {
    DISPATCH_CASE(WRAP({
                    if (needs_b_broadcast) {
                      grad_b->Fill(0.0f);
                    }
                    LaunchBackward<float>(fn_a, fn_b, grad_a, grad_b, a_dims,
                                          b_dims, grad_output_promoted,
                                          a_promoted, b_promoted);
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP({
                    if (needs_b_broadcast) {
                      grad_b->Fill(0.0f);
                    }
                    LaunchBackward<nv_bfloat16>(
                        fn_a, fn_b, grad_a, grad_b, a_dims, b_dims,
                        grad_output_promoted, a_promoted, b_promoted);
                  }),
                  DataType::kBFLOAT16)
      // FIXME(zbl): AtomicAdd does not support int64_t
      // DISPATCH_CASE(WRAP({
      //                   grad_a->Fill(0.0);
      //                   grad_b->Fill(0.0);
      //                   LaunchBackward<int64_t>(fn_a, fn_b, grad_a, grad_b,
      //                   a_dims, b_dims, grad_output, a, b);
      //               }),
      //               DataType::kINT64)
    default:
      LOG_LOC(FATAL, "CUDA binary backward: 'Unsupported data type'");
  }

  return {grad_a, grad_b};
}
}  // namespace

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Neg(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> NegBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  DISPATCH(grad_output->Dtype(), return UnaryBackward(grad_output, nullptr,
                                                      [] __device__(auto x) {
                                                        return decltype(x){-1};
                                                      });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ReciprocalForward(
    const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input,
                               [] __device__(auto x) { return Reciprocal(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ReciprocalBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) {
                                  return Div(decltype(x){-1}, Mul(x, x));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Sin(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) { return Cos(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Cos(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) { return Neg(Sin(x)); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Tanh(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(
               grad_output, output,
               [] __device__(auto x) { return decltype(x){1} - Mul(x, x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor> &input,
                                   float scalar, bool scalar_is_base) {
  DISPATCH(input->Dtype(), WRAP({
             if (scalar_is_base) {
               return UnaryForward(input, [scalar] __device__(auto x) {
                 return Pow(static_cast<decltype(x)>(scalar), x);
               });
             } else {
               return UnaryForward(input, [scalar] __device__(auto x) {
                 return Pow(x, static_cast<decltype(x)>(scalar));
               });
             }
           }),
           INFINI_ALL_FLOATING_TYPES);
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    float scalar, bool scalar_is_base) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(
               grad_output, input,
               [scalar, scalar_is_base] __device__(auto x) {
                 auto casted_scalar = common::cuda::Cast<decltype(x)>(scalar);
                 if (scalar_is_base) {
                   return Mul(Log(casted_scalar), Pow(casted_scalar, x));
                 } else {
                   return Mul(casted_scalar,
                              Pow(x, casted_scalar - decltype(x){1}));
                 }
               });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Rsqrt(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> RsqrtBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, input,
                                [] __device__(auto x) {
                                  return Mul(static_cast<decltype(x)>(-0.5),
                                             Mul(Reciprocal(x), Rsqrt(x)));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Exp(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, output,
                                [] __device__(auto y) { return y; });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(input->Dtype(),
           return UnaryForward(input, [] __device__(auto x) { return Log(x); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  DISPATCH(grad_output->Dtype(), return UnaryBackward(grad_output, input,
                                                      [] __device__(auto x) {
                                                        return Reciprocal(x);
                                                      });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x == y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &a,
                                            float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return x == static_cast<decltype(x)>(scalar)
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return x < y ? decltype(x){1}
                                                           : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x < static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x <= y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x <= static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return x > y ? decltype(x){1}
                                                           : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x > static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x >= y) ? decltype(x){1}
                                                              : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  DISPATCH(a->Dtype(),
           return UnaryForward(a,
                               [scalar] __device__(auto x) {
                                 return (x >= static_cast<decltype(x)>(scalar))
                                            ? decltype(x){1}
                                            : decltype(x){0};
                               });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x != decltype(x){0} ||
                                                      y != decltype(y){0})
                                                         ? decltype(x){1}
                                                         : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(), return BinaryForward(a, b,
                                            [] __device__(auto x, auto y) {
                                              return (x != decltype(x){0} &&
                                                      y != decltype(y){0})
                                                         ? decltype(x){1}
                                                         : decltype(x){0};
                                            });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Add(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  auto fn = [] __device__(auto x, auto y) { return decltype(x){1}; };
  return BinaryBackward(grad_output, nullptr, nullptr, a_dims, b_dims, fn, fn);
}

std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  DISPATCH(a->Dtype(), return UnaryForward(
                           a,
                           [scalar] __device__(auto x) {
                             return Add(x, static_cast<decltype(x)>(scalar));
                           });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> AddScalarBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, nullptr,
                                [] __device__(auto x) {
                                  return common::cuda::Cast<decltype(x)>(1);
                                });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Sub(x, y); });
           , INFINI_ALL_NUMERIC_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  auto fn_a = [] __device__(auto x, auto y) { return decltype(x){1}; };
  auto fn_b = [] __device__(auto x, auto y) { return decltype(x){-1}; };
  return BinaryBackward(grad_output, nullptr, nullptr, a_dims, b_dims, fn_a,
                        fn_b);
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Mul(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  DISPATCH_WITH_DEFAULT(
      grad_output->Dtype(), return BinaryBackward(
                                grad_output, a, b, a->Dims(), b->Dims(),
                                [] __device__(auto, auto y) { return y; },
                                [] __device__(auto x, auto) { return x; });
      , WRAP({
        LOG_LOC(FATAL, "CUDA MulBackward: 'Unsupported data type'");
        return {nullptr, nullptr};
      }),
      INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  DISPATCH(a->Dtype(), return UnaryForward(
                           a,
                           [scalar] __device__(auto x) {
                             return Mul(x, static_cast<decltype(x)>(scalar));
                           });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> MulScalarBackward(
    const std::shared_ptr<Tensor> &grad_output, float scalar) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, nullptr,
                                [scalar] __device__(auto x) {
                                  return static_cast<decltype(x)>(scalar);
                                });
           , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  DISPATCH(a->Dtype(),
           return BinaryForward(
               a, b, [] __device__(auto x, auto y) { return Div(x, y); });
           , INFINI_ALL_FLOATING_TYPES)
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  DISPATCH_WITH_DEFAULT(
      grad_output->Dtype(),
      return BinaryBackward(
          grad_output, a, b, a->Dims(), b->Dims(),
          [] __device__(auto, auto y) { return Reciprocal(y); },
          [] __device__(auto x, auto y) { return Div(Neg(x), Mul(y, y)); });
      , WRAP({
        LOG_LOC(FATAL, "CUDA DivBackward: 'Unsupported data type'");
        return {nullptr, nullptr};
      }),
      INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SigmoidForward(const std::shared_ptr<Tensor> &input) {
  DISPATCH(
      input->Dtype(),
      return UnaryForward(input, [] __device__(auto x) { return Sigmoid(x); });
      , INFINI_ALL_FLOATING_TYPES)
}

std::shared_ptr<Tensor> SigmoidBackward(
    const std::shared_ptr<Tensor> &output,
    const std::shared_ptr<Tensor> &grad_output) {
  DISPATCH(grad_output->Dtype(),
           return UnaryBackward(grad_output, output,
                                [] __device__(auto x) {
                                  return Mul(x, Sub(decltype(x){1}, x));
                                });
           , INFINI_ALL_FLOATING_TYPES)
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ELEMENTWISE_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ELEMENTWISE_KERNEL(NegForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(NegBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ReciprocalForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ReciprocalBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SinForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SinBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(CosForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(CosBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(TanhForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(TanhBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(PowForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(PowBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(RsqrtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(RsqrtBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ExpForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(ExpBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LogForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LogBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(EqualsForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(EqualsScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LtScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LeForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(LeScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GtForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GtScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GeForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(GeScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(OrForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AndForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(AddScalarBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SubForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SubBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulScalarForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(MulScalarBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(DivForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(DivBackward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SigmoidForward)
REGISTER_CUDA_ELEMENTWISE_KERNEL(SigmoidBackward)

#undef REGISTER_CUDA_ELEMENTWISE_KERNEL
