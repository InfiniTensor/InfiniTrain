#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <cub/block/block_reduce.cuh>
#include <cub/warp/warp_reduce.cuh>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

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

// POD metadata for broadcast kernels. Passed by value into __global__ kernels
// so the data lives in CUDA kernel parameter memory (constant cache) instead of
// being uploaded via a per-call cudaMallocAsync + cudaMemcpyAsync into global
// memory.
struct BroadcastMeta {
  int ndim;
  bool use_fast_divmod;
  int64_t a_strides[kMaxBroadcastDims];
  int64_t b_strides[kMaxBroadcastDims];
  int64_t a_read_strides[kMaxBroadcastDims];
  int64_t b_read_strides[kMaxBroadcastDims];
  int64_t out_shape[kMaxBroadcastDims];
  int64_t a_shape[kMaxBroadcastDims];
  int64_t b_shape[kMaxBroadcastDims];
  FastDivmod32 out_divmod[kMaxBroadcastDims];
};

// Build a coalesced BroadcastMeta on the host from input/output dim vectors.
// Drops singleton output axes, merges adjacent non-broadcast/broadcast axes
// with compatible strides, and precomputes FastDivmod32 constants so GPU
// kernels decode coordinates in a single pass without 64-bit integer division.
inline BroadcastMeta MakeBroadcastMeta(const std::vector<int64_t> &a_dims,
                                       const std::vector<int64_t> &b_dims,
                                       const std::vector<int64_t> &out_dims,
                                       const Tensor *a, const Tensor *b) {
  BroadcastMeta m{};
  const int raw_ndim = static_cast<int>(out_dims.size());
  CHECK_LE(raw_ndim, kMaxBroadcastDims)
      << "Broadcast ndim exceeds kMaxBroadcastDims (" << kMaxBroadcastDims
      << ")";
  CHECK_LE(a_dims.size(), out_dims.size());
  CHECK_LE(b_dims.size(), out_dims.size());

  std::vector<int64_t> a_shape(raw_ndim, 1), b_shape(raw_ndim, 1);
  std::copy_backward(a_dims.begin(), a_dims.end(), a_shape.end());
  std::copy_backward(b_dims.begin(), b_dims.end(), b_shape.end());

  auto a_str = ComputeStrides(a_shape);
  auto b_str = ComputeStrides(b_shape);
  auto a_read = a_str;
  auto b_read = b_str;
  if (a && !a->IsContiguous()) {
    std::copy_backward(a->Strides().begin(), a->Strides().end(), a_read.end());
  }
  if (b && !b->IsContiguous()) {
    std::copy_backward(b->Strides().begin(), b->Strides().end(), b_read.end());
  }

  auto axis_mergeable = [](int64_t prev_dim, int64_t cur_dim, int64_t prev_out,
                           int64_t cur_out, int64_t prev_s, int64_t cur_s,
                           int64_t prev_rs, int64_t cur_rs) {
    if (prev_dim == 1 && cur_dim == 1) {
      return true;
    }
    if (prev_dim != prev_out || cur_dim != cur_out) {
      return false;
    }
    const bool log_ok =
        (cur_s == 0) ? (prev_s == 0)
                     : (prev_s % cur_out == 0 && prev_s / cur_out == cur_s);
    const bool read_ok =
        (cur_rs == 0) ? (prev_rs == 0)
                      : (prev_rs % cur_out == 0 && prev_rs / cur_out == cur_rs);
    return log_ok && read_ok;
  };

  int collapsed = 0;
  int64_t total_elements = 1;
  for (int i = 0; i < raw_ndim; ++i) {
    const int64_t cur_out = out_dims[i];
    total_elements *= cur_out;
    if (cur_out == 1) {
      continue;
    }
    const int64_t cur_a = a_shape[i];
    const int64_t cur_b = b_shape[i];
    if (collapsed > 0 &&
        axis_mergeable(m.a_shape[collapsed - 1], cur_a,
                       m.out_shape[collapsed - 1], cur_out,
                       m.a_strides[collapsed - 1], a_str[i],
                       m.a_read_strides[collapsed - 1], a_read[i]) &&
        axis_mergeable(m.b_shape[collapsed - 1], cur_b,
                       m.out_shape[collapsed - 1], cur_out,
                       m.b_strides[collapsed - 1], b_str[i],
                       m.b_read_strides[collapsed - 1], b_read[i])) {
      m.out_shape[collapsed - 1] *= cur_out;
      if (m.a_shape[collapsed - 1] != 1) {
        m.a_shape[collapsed - 1] *= cur_a;
        m.a_strides[collapsed - 1] = a_str[i];
        m.a_read_strides[collapsed - 1] = a_read[i];
      }
      if (m.b_shape[collapsed - 1] != 1) {
        m.b_shape[collapsed - 1] *= cur_b;
        m.b_strides[collapsed - 1] = b_str[i];
        m.b_read_strides[collapsed - 1] = b_read[i];
      }
    } else {
      m.out_shape[collapsed] = cur_out;
      m.a_shape[collapsed] = cur_a;
      m.b_shape[collapsed] = cur_b;
      m.a_strides[collapsed] = (cur_a == 1) ? 0 : a_str[i];
      m.b_strides[collapsed] = (cur_b == 1) ? 0 : b_str[i];
      m.a_read_strides[collapsed] = (cur_a == 1) ? 0 : a_read[i];
      m.b_read_strides[collapsed] = (cur_b == 1) ? 0 : b_read[i];
      ++collapsed;
    }
  }

  m.ndim = collapsed;
  bool fast_ok = total_elements <= std::numeric_limits<uint32_t>::max();
  for (int i = 0; i < collapsed; ++i) {
    if (m.out_shape[i] <= 0 ||
        m.out_shape[i] > std::numeric_limits<uint32_t>::max()) {
      fast_ok = false;
    } else {
      m.out_divmod[i].Init(static_cast<uint32_t>(m.out_shape[i]));
    }
  }
  m.use_fast_divmod = fast_ok;
  return m;
}

template <typename T, typename Func>
__global__ void UnaryForwardContiguousKernel(T *__restrict__ output, Func fn,
                                             size_t num_elements, size_t offset,
                                             const T *__restrict__ input) {
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;
  if (idx < num_elements) {
    output[idx] = fn(input[idx]);
  }
}

template <typename T, typename Func>
__global__ void UnaryForwardKernel(T *output, Func fn, size_t num_elements,
                                   size_t offset, const T *input,
                                   StridedIndex input_layout) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    output[idx] = fn(input[input_layout.Offset(static_cast<int64_t>(idx))]);
  }
}

__device__ __forceinline__ void CalcBinaryForwardOffsets(
    int64_t idx, const BroadcastMeta &meta, int64_t &a_read_off,
    int64_t &b_read_off) {
  a_read_off = 0;
  b_read_off = 0;
  if (meta.ndim == 0) {
    return;
  }
  if (meta.use_fast_divmod) {
    uint32_t rem = static_cast<uint32_t>(idx);
    for (int d = meta.ndim - 1; d > 0; --d) {
      uint32_t coord = 0;
      rem = meta.out_divmod[d].Divmod(rem, coord);
      const int64_t c = static_cast<int64_t>(coord);
      a_read_off += c * meta.a_read_strides[d];
      b_read_off += c * meta.b_read_strides[d];
    }
    const int64_t c0 = static_cast<int64_t>(rem);
    a_read_off += c0 * meta.a_read_strides[0];
    b_read_off += c0 * meta.b_read_strides[0];
    return;
  }
  int64_t rem = idx;
  for (int d = meta.ndim - 1; d > 0; --d) {
    const int64_t out_dim = meta.out_shape[d];
    const int64_t coord = rem % out_dim;
    rem /= out_dim;
    a_read_off += coord * meta.a_read_strides[d];
    b_read_off += coord * meta.b_read_strides[d];
  }
  a_read_off += rem * meta.a_read_strides[0];
  b_read_off += rem * meta.b_read_strides[0];
}

__device__ __forceinline__ void CalcBinaryBackwardOffsets(
    int64_t idx, const BroadcastMeta &meta, int64_t &a_off, int64_t &b_off,
    int64_t &a_read_off, int64_t &b_read_off) {
  a_off = 0;
  b_off = 0;
  a_read_off = 0;
  b_read_off = 0;
  if (meta.ndim == 0) {
    return;
  }
  if (meta.use_fast_divmod) {
    uint32_t rem = static_cast<uint32_t>(idx);
    for (int d = meta.ndim - 1; d > 0; --d) {
      uint32_t coord = 0;
      rem = meta.out_divmod[d].Divmod(rem, coord);
      const int64_t c = static_cast<int64_t>(coord);
      a_off += c * meta.a_strides[d];
      a_read_off += c * meta.a_read_strides[d];
      b_off += c * meta.b_strides[d];
      b_read_off += c * meta.b_read_strides[d];
    }
    const int64_t c0 = static_cast<int64_t>(rem);
    a_off += c0 * meta.a_strides[0];
    a_read_off += c0 * meta.a_read_strides[0];
    b_off += c0 * meta.b_strides[0];
    b_read_off += c0 * meta.b_read_strides[0];
    return;
  }
  int64_t rem = idx;
  for (int d = meta.ndim - 1; d > 0; --d) {
    const int64_t out_dim = meta.out_shape[d];
    const int64_t coord = rem % out_dim;
    rem /= out_dim;
    a_off += coord * meta.a_strides[d];
    a_read_off += coord * meta.a_read_strides[d];
    b_off += coord * meta.b_strides[d];
    b_read_off += coord * meta.b_read_strides[d];
  }
  a_off += rem * meta.a_strides[0];
  a_read_off += rem * meta.a_read_strides[0];
  b_off += rem * meta.b_strides[0];
  b_read_off += rem * meta.b_read_strides[0];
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

template <typename T, typename TA, typename TB, typename Func>
__global__ void BinaryForwardKernel(T *output, Func fn, BroadcastMeta meta,
                                    const TA *a, const TB *b,
                                    size_t num_elements) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_elements) {
    return;
  }

  int64_t a_read_off = 0;
  int64_t b_read_off = 0;
  CalcBinaryForwardOffsets(static_cast<int64_t>(idx), meta, a_read_off,
                           b_read_off);
  const T a_val = common::cuda::Cast<T>(a[a_read_off]);
  const T b_val = common::cuda::Cast<T>(b[b_read_off]);
  output[idx] = fn(a_val, b_val);
}

// Fast path: no broadcast, contiguous tensors — skip CalcOffset entirely
template <typename T, typename TA, typename TB, typename Func>
__global__ void BinaryForwardKernelNoBroadcast(T *__restrict__ output, Func fn,
                                               const TA *__restrict__ a,
                                               const TB *__restrict__ b,
                                               size_t num_elements) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] =
        fn(common::cuda::Cast<T>(a[idx]), common::cuda::Cast<T>(b[idx]));
  }
}

// Residual connections often add an FP32 stream and a BF16 projection.
// Widen in registers rather than materializing an FP32 projection first.
template <int N, typename TA, typename TB>
__global__ void MixedResidualAddKernel(float *__restrict__ output,
                                       const TA *__restrict__ a,
                                       const TB *__restrict__ b, size_t count) {
  using VecA = aligned_vector<TA, N>;
  using VecB = aligned_vector<TB, N>;
  using VecOut = aligned_vector<float, N>;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < count / N; i += stride) {
    const auto x = reinterpret_cast<const VecA *>(a)[i];
    const auto y = reinterpret_cast<const VecB *>(b)[i];
    VecOut out;
#pragma unroll
    for (int j = 0; j < N; ++j) {
      out.val[j] = Add(Cast<float>(x.val[j]), Cast<float>(y.val[j]));
    }
    reinterpret_cast<VecOut *>(output)[i] = out;
  }
  if (tid < count % N) {
    const size_t i = count - count % N + tid;
    output[i] = Add(Cast<float>(a[i]), Cast<float>(b[i]));
  }
}

std::shared_ptr<Tensor> TryMixedResidualAdd(const std::shared_ptr<Tensor> &a,
                                            const std::shared_ptr<Tensor> &b) {
  const bool a_fp32 = a->Dtype() == DataType::kFLOAT32;
  if (!(a_fp32 && b->Dtype() == DataType::kBFLOAT16) &&
      !(a->Dtype() == DataType::kBFLOAT16 &&
        b->Dtype() == DataType::kFLOAT32)) {
    return nullptr;
  }
  const auto device = a->GetDevice();
  if (!device.IsCUDA() || b->GetDevice() != device || a->Dims() != b->Dims() ||
      !a->IsContiguous() || !b->IsContiguous()) {
    return nullptr;
  }
  const size_t count = a->NumElements();
  if (count == 0) {
    return std::make_shared<Tensor>(a->Dims(), DataType::kFLOAT32, device);
  }
  auto &feedback = utils::StrideFeedback::Instance();
  if (feedback.fallback_mode() != utils::StrideFallbackMode::kNone ||
      feedback.ShouldUseLegacyViewOp("MixedResidualAdd", device.type()) ||
      feedback.ShouldUseLegacyViewOp("AddFunction", device.type())) {
    return nullptr;
  }
  auto output = std::make_shared<Tensor>(a->Dims(), DataType::kFLOAT32, device);
  auto *out = static_cast<float *>(output->DataPtr());
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  auto launch = [&](const auto *x, const auto *y) {
    // DataPtr includes the storage offset, so a contiguous slice can still
    // require scalar loads. Keep the tail outside the vector transactions.
    const bool vec = count >= 4 && reinterpret_cast<uintptr_t>(out) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(x) % (4 * sizeof(*x)) == 0 &&
                     reinterpret_cast<uintptr_t>(y) % (4 * sizeof(*y)) == 0;
    constexpr size_t block = 256;
    const size_t work = vec ? count / 4 : count;
    const size_t grid = std::min<size_t>(1 + (work - 1) / block, 65535);
    if (vec) {
      MixedResidualAddKernel<4><<<grid, block, 0, stream>>>(out, x, y, count);
    } else {
      MixedResidualAddKernel<1><<<grid, block, 0, stream>>>(out, x, y, count);
    }
  };
  if (a_fp32) {
    launch(static_cast<const float *>(a->DataPtr()),
           static_cast<const nv_bfloat16 *>(b->DataPtr()));
  } else {
    launch(static_cast<const nv_bfloat16 *>(a->DataPtr()),
           static_cast<const float *>(b->DataPtr()));
  }
  CUDA_CHECK(cudaGetLastError());
  feedback.Record("AddFunction", "forward", device.type(),
                  utils::StrideSupportStatus::kDirectStrided,
                  "mixed_residual_add", a->Dims(), a->Strides(),
                  a->StorageOffset());
  return output;
}

template <typename Func>
__global__ void BinaryForwardFloatNoBroadcastVec4Kernel(
    float *__restrict__ output, Func fn, const float *__restrict__ a,
    const float *__restrict__ b, size_t num_elements) {
  const size_t num_vecs = num_elements / 4;
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const auto *a4 = reinterpret_cast<const float4 *>(a);
  const auto *b4 = reinterpret_cast<const float4 *>(b);
  auto *out4 = reinterpret_cast<float4 *>(output);
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < num_vecs; vid += grid_stride) {
    const float4 av = a4[vid];
    const float4 bv = b4[vid];
    out4[vid] = make_float4(fn(av.x, bv.x), fn(av.y, bv.y), fn(av.z, bv.z),
                            fn(av.w, bv.w));
  }
  const size_t tail_start = num_vecs * 4;
  for (size_t idx = tail_start + static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < num_elements; idx += grid_stride) {
    output[idx] = fn(a[idx], b[idx]);
  }
}

template <typename Func>
__global__ void BinaryForwardFloat2DOuterBcastVec4Kernel(
    float *__restrict__ output, Func fn, const float *__restrict__ a,
    const float *__restrict__ b, size_t total_vecs, size_t inner_vecs,
    FastDivmod32 div_inner, bool use_fast) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const auto *a4 = reinterpret_cast<const float4 *>(a);
  const auto *b4 = reinterpret_cast<const float4 *>(b);
  auto *out4 = reinterpret_cast<float4 *>(output);
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += grid_stride) {
    size_t col_vec = 0;
    if (use_fast) {
      uint32_t rem = 0;
      (void)div_inner.Divmod(static_cast<uint32_t>(vid), rem);
      col_vec = rem;
    } else {
      col_vec = vid % inner_vecs;
    }
    const float4 av = a4[vid];
    const float4 bv = b4[col_vec];
    out4[vid] = make_float4(fn(av.x, bv.x), fn(av.y, bv.y), fn(av.z, bv.z),
                            fn(av.w, bv.w));
  }
}

template <typename Func>
__global__ void BinaryForwardFloat2DInnerBcastVec4Kernel(
    float *__restrict__ output, Func fn, const float *__restrict__ a,
    const float *__restrict__ b, size_t total_vecs, size_t inner_vecs,
    int64_t b_rs0, FastDivmod32 div_inner, bool use_fast) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const auto *a4 = reinterpret_cast<const float4 *>(a);
  auto *out4 = reinterpret_cast<float4 *>(output);
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += grid_stride) {
    int64_t row = 0;
    if (use_fast) {
      uint32_t rem = 0;
      row = div_inner.Divmod(static_cast<uint32_t>(vid), rem);
    } else {
      row = static_cast<int64_t>(vid / inner_vecs);
    }
    const float4 av = a4[vid];
    const float bv = b[row * b_rs0];
    out4[vid] =
        make_float4(fn(av.x, bv), fn(av.y, bv), fn(av.z, bv), fn(av.w, bv));
  }
}

template <typename Func>
__global__ void BinaryForwardFloat4DBcast02Vec4Kernel(
    float *__restrict__ output, Func fn, const float *__restrict__ a,
    const float *__restrict__ b, size_t total_vecs, int64_t T, int64_t H,
    int64_t D_vecs, int64_t b_rs1, int64_t b_rs3, FastDivmod32 div_dvecs,
    FastDivmod32 div_h, FastDivmod32 div_t, bool use_fast) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const auto *a4 = reinterpret_cast<const float4 *>(a);
  auto *out4 = reinterpret_cast<float4 *>(output);
  for (size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += grid_stride) {
    int64_t t = 0;
    int64_t d_vec = 0;
    if (use_fast) {
      uint32_t dv_u = 0;
      uint32_t h_u = 0;
      uint32_t t_u = 0;
      const uint32_t bth = div_dvecs.Divmod(static_cast<uint32_t>(vid), dv_u);
      const uint32_t bt = div_h.Divmod(bth, h_u);
      (void)h_u;
      (void)div_t.Divmod(bt, t_u);
      t = t_u;
      d_vec = dv_u;
    } else {
      const int64_t bth = static_cast<int64_t>(vid) / D_vecs;
      d_vec = static_cast<int64_t>(vid) % D_vecs;
      const int64_t bt = bth / H;
      t = bt % T;
    }
    const int64_t b_base = t * b_rs1 + (d_vec * 4) * b_rs3;
    const float b0 = b[b_base];
    const float b1 = b[b_base + b_rs3];
    const float b2 = b[b_base + 2 * b_rs3];
    const float b3 = b[b_base + 3 * b_rs3];
    const float4 av = a4[vid];
    out4[vid] =
        make_float4(fn(av.x, b0), fn(av.y, b1), fn(av.z, b2), fn(av.w, b3));
  }
}

// Read one component of interleaved BF16 pairs, e.g. RoPE even/odd views.
// Widen on load so the broadcast product does not need a dense FP32 input.
__global__ void MulStridedStep2BF16FloatKernel(
    const nv_bfloat16 *__restrict__ a, const float *__restrict__ b,
    float *__restrict__ output, int64_t width, int64_t channel_mask,
    int64_t a_batch, int64_t a_time, int64_t b_time, int64_t b_channel) {
  const int64_t col =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= width) {
    return;
  }
  const int64_t batch = blockIdx.z;
  const int64_t t = blockIdx.y;
  // DataPtr already includes the storage offset. Scalar loads never read
  // a neighboring component outside the view, even at the end of storage.
  const float x = Cast<float>(a[batch * a_batch + t * a_time + 2 * col]);
  const float y = b[t * b_time + (col & channel_mask) * b_channel];
  output[(batch * gridDim.y + t) * width + col] = Mul(x, y);
}

std::shared_ptr<Tensor> TryMulStridedStep2BF16Float(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  if (a->Dtype() != DataType::kBFLOAT16 || b->Dtype() != DataType::kFLOAT32 ||
      !a->GetDevice().IsCUDA() || a->GetDevice() != b->GetDevice()) {
    return nullptr;
  }
  const auto &x = a->Dims();
  const auto &y = b->Dims();
  const auto &sa = a->Strides();
  const auto &sb = b->Strides();
  // [B,T,H,D] * [1,T,1,D]. Only H and D are collapsed. Both outer
  // strides may be padded, and the frequency table may itself be a view.
  if (x.size() != 4 || y.size() != 4 || y[0] != 1 || y[1] != x[1] ||
      y[2] != 1 || y[3] != x[3] || x[0] <= 0 || x[0] > 65535 || x[1] <= 0 ||
      x[1] > 65535 || x[2] <= 0 || x[3] <= 0 ||
      x[2] > std::numeric_limits<int>::max() / x[3] ||
      (x[3] & (x[3] - 1)) != 0 || sa[3] != 2 || sa[2] != 2 * x[3]) {
    return nullptr;
  }
  const auto device = a->GetDevice();
  auto output = std::make_shared<Tensor>(x, DataType::kFLOAT32, device);
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const int64_t width = x[2] * x[3];
  constexpr int kBlock = 256;
  const dim3 grid((width + kBlock - 1) / kBlock, x[1], x[0]);
  MulStridedStep2BF16FloatKernel<<<grid, kBlock, 0, stream>>>(
      static_cast<const nv_bfloat16 *>(a->DataPtr()),
      static_cast<const float *>(b->DataPtr()),
      static_cast<float *>(output->DataPtr()), width, x[3] - 1, sa[0], sa[1],
      sb[1], sb[3]);
  CUDA_CHECK(cudaGetLastError());
  return output;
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

  if (output->NumElements() == 0) {
    return;
  }
  if constexpr (sizeof...(inputs) == 1) {
    // Unary case
    auto input = std::get<0>(std::make_tuple(inputs...));
    if constexpr (std::is_same_v<T, int64_t>) {
      if (!input->IsContiguous()) {
        input = input->Detach()->Contiguous();
      }
      LaunchKernel<T>(
          [&](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
            UnaryForwardContiguousKernel<<<grid, block, 0, cuda_stream>>>(
                output_ptr, func, output->NumElements(), offset, ptrs...);
          },
          output, input);
    } else {
      const auto input_layout = PrepareStridedIndex(input, "UnaryForward");
      if (input_layout.rank == 0) {
        LaunchKernel<T>(
            [&](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
              UnaryForwardContiguousKernel<<<grid, block, 0, cuda_stream>>>(
                  output_ptr, func, output->NumElements(), offset, ptrs...);
            },
            output, input);
      } else {
        LaunchKernel<T>(
            [&](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
              UnaryForwardKernel<<<grid, block, 0, cuda_stream>>>(
                  output_ptr, func, output->NumElements(), offset, ptrs...,
                  input_layout);
            },
            output, input);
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

    // Fast path: no broadcast, contiguous — skip cudaMalloc/Memcpy/CalcOffset.
    // The broadcast kernel also handles reads from non-contiguous inputs.
    if (ShapesEqual(a_dims, out_dims) && ShapesEqual(b_dims, out_dims) &&
        input_a->IsContiguous() && input_b->IsContiguous()) {
      const size_t num_elements = output->NumElements();
      const T *a_ptr = static_cast<const T *>(input_a->DataPtr());
      const T *b_ptr = static_cast<const T *>(input_b->DataPtr());
      if constexpr (std::is_same_v<T, float>) {
        if (num_elements >= 4 &&
            reinterpret_cast<uintptr_t>(output_ptr) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(a_ptr) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(b_ptr) % 16 == 0) {
          const size_t num_vecs = num_elements / 4;
          constexpr size_t kBlock = 256;
          const size_t grid =
              std::min(CEIL_DIV(num_vecs, kBlock), static_cast<size_t>(65535));
          BinaryForwardFloatNoBroadcastVec4Kernel<<<grid, kBlock, 0,
                                                    cuda_stream>>>(
              output_ptr, func, a_ptr, b_ptr, num_elements);
          return;
        }
      }
      dim3 block_dims = ChooseBlockDims(num_elements);
      dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                              static_cast<size_t>(65535)));
      BinaryForwardKernelNoBroadcast<T, T, T>
          <<<grid_dims, block_dims, 0, cuda_stream>>>(output_ptr, func, a_ptr,
                                                      b_ptr, num_elements);
    } else {
      // Broadcast path: pass strides/shapes by value via kernel parameter
      // memory.
      BroadcastMeta meta = MakeBroadcastMeta(a_dims, b_dims, out_dims,
                                             input_a.get(), input_b.get());

      if constexpr (std::is_same_v<T, float>) {
        if (meta.ndim == 2 && meta.a_shape[0] == meta.out_shape[0] &&
            meta.a_shape[1] == meta.out_shape[1] &&
            meta.a_read_strides[1] == 1 &&
            meta.a_read_strides[0] == meta.out_shape[1] &&
            (meta.out_shape[1] % 4) == 0) {
          const float *a_ptr = static_cast<const float *>(input_a->DataPtr());
          const float *b_ptr = static_cast<const float *>(input_b->DataPtr());
          const size_t inner_vecs = static_cast<size_t>(meta.out_shape[1] / 4);
          const size_t total_vecs = output->NumElements() / 4;
          const bool aligned_ao =
              (reinterpret_cast<uintptr_t>(output_ptr) % 16 == 0) &&
              (reinterpret_cast<uintptr_t>(a_ptr) % 16 == 0);
          if (aligned_ao && total_vecs > 0) {
            const bool use_fast =
                total_vecs <= std::numeric_limits<uint32_t>::max() &&
                inner_vecs <= std::numeric_limits<uint32_t>::max();
            FastDivmod32 div_inner;
            if (use_fast) {
              div_inner.Init(static_cast<uint32_t>(inner_vecs));
            }
            constexpr size_t kBlock = 256;
            const size_t grid = std::min(CEIL_DIV(total_vecs, kBlock),
                                         static_cast<size_t>(65535));
            if (meta.b_shape[0] == 1 && meta.b_shape[1] == meta.out_shape[1] &&
                meta.b_read_strides[1] == 1 &&
                reinterpret_cast<uintptr_t>(b_ptr) % 16 == 0) {
              BinaryForwardFloat2DOuterBcastVec4Kernel<<<grid, kBlock, 0,
                                                         cuda_stream>>>(
                  output_ptr, func, a_ptr, b_ptr, total_vecs, inner_vecs,
                  div_inner, use_fast);
              return;
            }
            if (meta.b_shape[0] == meta.out_shape[0] && meta.b_shape[1] == 1) {
              BinaryForwardFloat2DInnerBcastVec4Kernel<<<grid, kBlock, 0,
                                                         cuda_stream>>>(
                  output_ptr, func, a_ptr, b_ptr, total_vecs, inner_vecs,
                  meta.b_read_strides[0], div_inner, use_fast);
              return;
            }
          }
        }
        const bool is_4d_bcast02 =
            meta.ndim == 4 && meta.a_shape[0] == meta.out_shape[0] &&
            meta.a_shape[1] == meta.out_shape[1] &&
            meta.a_shape[2] == meta.out_shape[2] &&
            meta.a_shape[3] == meta.out_shape[3] && meta.b_shape[0] == 1 &&
            meta.b_shape[1] == meta.out_shape[1] && meta.b_shape[2] == 1 &&
            meta.b_shape[3] == meta.out_shape[3];
        const bool is_3d_bcast1 =
            meta.ndim == 3 && meta.a_shape[0] == meta.out_shape[0] &&
            meta.a_shape[1] == meta.out_shape[1] &&
            meta.a_shape[2] == meta.out_shape[2] &&
            meta.b_shape[0] == meta.out_shape[0] && meta.b_shape[1] == 1 &&
            meta.b_shape[2] == meta.out_shape[2];
        if ((is_4d_bcast02 || is_3d_bcast1) && input_a->IsContiguous()) {
          const int t_idx = is_4d_bcast02 ? 1 : 0;
          const int h_idx = is_4d_bcast02 ? 2 : 1;
          const int d_idx = is_4d_bcast02 ? 3 : 2;
          const int64_t dim_t = meta.out_shape[t_idx];
          const int64_t dim_h = meta.out_shape[h_idx];
          const int64_t dim_d = meta.out_shape[d_idx];
          const float *a_ptr = static_cast<const float *>(input_a->DataPtr());
          const float *b_ptr = static_cast<const float *>(input_b->DataPtr());
          if ((dim_d % 4) == 0 &&
              reinterpret_cast<uintptr_t>(output_ptr) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(a_ptr) % 16 == 0) {
            const int64_t d_vecs = dim_d / 4;
            const size_t total_vecs = output->NumElements() / 4;
            if (total_vecs > 0) {
              const bool use_fast =
                  total_vecs <= std::numeric_limits<uint32_t>::max() &&
                  d_vecs <= std::numeric_limits<uint32_t>::max() &&
                  dim_h <= std::numeric_limits<uint32_t>::max() &&
                  dim_t <= std::numeric_limits<uint32_t>::max();
              FastDivmod32 div_dvecs;
              FastDivmod32 div_h;
              FastDivmod32 div_t;
              if (use_fast) {
                div_dvecs.Init(static_cast<uint32_t>(d_vecs));
                div_h.Init(static_cast<uint32_t>(dim_h));
                div_t.Init(static_cast<uint32_t>(dim_t));
              }
              constexpr size_t kBlock = 256;
              const size_t grid = std::min(CEIL_DIV(total_vecs, kBlock),
                                           static_cast<size_t>(65535));
              BinaryForwardFloat4DBcast02Vec4Kernel<<<grid, kBlock, 0,
                                                      cuda_stream>>>(
                  output_ptr, func, a_ptr, b_ptr, total_vecs, dim_t, dim_h,
                  d_vecs, meta.b_read_strides[t_idx],
                  meta.b_read_strides[d_idx], div_dvecs, div_h, div_t,
                  use_fast);
              return;
            }
          }
        }
      }

      LaunchKernel<T>(
          [&](dim3 grid, dim3 block, size_t /*offset*/, const T *a_ptr,
              const T *b_ptr) {
            BinaryForwardKernel<T, T, T><<<grid, block, 0, cuda_stream>>>(
                output_ptr, func, meta, a_ptr, b_ptr, output->NumElements());
          },
          output, inputs...);
    }
  } else {
    static_assert(
        sizeof...(inputs) == 1 || sizeof...(inputs) == 2,
        "LaunchForward currently only supports unary and binary operations.");
  }
}

template <typename T, typename Func>
__global__ void UnaryBackwardContiguousKernel(T *__restrict__ output, Func fn,
                                              size_t num_elements,
                                              size_t offset,
                                              const T *__restrict__ grad_output,
                                              const T *__restrict__ input) {
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;
  if (idx < num_elements) {
    output[idx] = Mul<T>(grad_output[idx], fn(input ? input[idx] : T(0)));
  }
}

// Backward kernel for unary operators
template <typename T, typename Func>
__global__ void UnaryBackwardKernel(T *output, Func fn, size_t num_elements,
                                    size_t offset, const T *grad_output,
                                    StridedIndex grad_layout, const T *input,
                                    StridedIndex input_layout) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;

  if (idx < num_elements) {
    const T grad_val =
        grad_output[grad_layout.Offset(static_cast<int64_t>(idx))];
    const T in_val =
        input ? input[input_layout.Offset(static_cast<int64_t>(idx))] : T(0);
    output[idx] = Mul<T>(grad_val, fn(in_val));
  }
}

enum class BF16Path { TwoPassHist, BlockReduce };

// Lightweight and stable selector for bf16/half execution paths.
inline BF16Path DecideBF16Path(const std::vector<int64_t> &b_shape,
                               size_t b_num_elements) {
  const bool varies_last = (b_shape.back() > 1);
  if (varies_last) {
    if (b_num_elements <= 4096) {
      return BF16Path::TwoPassHist;  // shared histogram two-pass path
    }
  }
  return BF16Path::BlockReduce;  // fallback to block reduction kernel otherwise
}

// Each B element is used exactly once, so gradients can be written directly
// without reduction.
template <typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernelNoBroadcast(
    T *__restrict__ outA, T *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    BroadcastMeta meta, size_t numel, const T *__restrict__ grad_out,
    const T *__restrict__ inA, const T *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    int64_t a_off = 0, b_off = 0, a_read_off = 0, b_read_off = 0;
    CalcBinaryBackwardOffsets(static_cast<int64_t>(idx), meta, a_off, b_off,
                              a_read_off, b_read_off);

    const T a = inA ? inA[a_read_off] : T(0);
    const T b = inB ? inB[b_read_off] : T(0);

    // Gradient for A has a one-to-one mapping, so we write directly.
    outA[a_off] = Mul<T>(grad_out[idx], fn_a(a, b));

    // Gradient for B also maps one-to-one; no atomics or reductions are
    // required.
    outB[b_off] = common::cuda::Cast<T>(Mul<T>(grad_out[idx], fn_b(a, b)));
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
    int64_t a_off = 0, b_off = 0, a_read_off = 0, b_read_off = 0;
    CalcBinaryBackwardOffsets(static_cast<int64_t>(idx), meta, a_off, b_off,
                              a_read_off, b_read_off);
    const int bin = static_cast<int>(b_off);  // assume K fits in a 32-bit int
    const int pbin = bin + (bin >> 5);        // apply padding mapping

    const T a = inA ? inA[a_read_off] : T(0);
    const T b = inB ? inB[b_read_off] : T(0);

    // A is not broadcast, so gradients can be written directly.
    outA[a_off] = Mul<T>(grad_out[idx], fn_a(a, b));

    // Accumulate B's contribution into the shared histogram using float
    // precision.
    const float g =
        common::cuda::Cast<float>(Mul<T>(grad_out[idx], fn_b(a, b)));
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

// Assign each broadcast gradient to one thread (column) or block (row).
// Accumulate in FP32 and round once, independent of block scheduling.
template <typename TA, typename T, typename FuncA, typename FuncB>
__global__ void BinaryBackward2DOuterBcastKernel(
    T *__restrict__ output_a, T *__restrict__ output_b, FuncA fn_a, FuncB fn_b,
    int64_t outer, int64_t inner, int64_t a_rs0, int64_t a_rs1, int64_t b_rs1,
    const T *__restrict__ grad_output, const TA *__restrict__ input_a,
    const T *__restrict__ input_b) {
  const int64_t col =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= inner) {
    return;
  }
  const float b_val =
      input_b ? common::cuda::Cast<float>(input_b[col * b_rs1]) : 0.0f;
  float acc = 0.0f;
  for (int64_t r = 0; r < outer; ++r) {
    const int64_t idx = r * inner + col;
    const float a_val =
        input_a ? common::cuda::Cast<float>(input_a[r * a_rs0 + col * a_rs1])
                : 0.0f;
    const float g = common::cuda::Cast<float>(grad_output[idx]);
    output_a[idx] = common::cuda::Cast<T>(g * fn_a(a_val, b_val));
    acc += g * fn_b(a_val, b_val);
  }
  output_b[col] = common::cuda::Cast<T>(acc);
}

template <int BLOCK_SIZE, typename TA, typename T, typename FuncA,
          typename FuncB>
__global__ void BinaryBackward2DInnerBcastKernel(
    T *__restrict__ output_a, T *__restrict__ output_b, FuncA fn_a, FuncB fn_b,
    int64_t inner, int64_t a_rs0, int64_t a_rs1, int64_t b_rs0,
    const T *__restrict__ grad_output, const TA *__restrict__ input_a,
    const T *__restrict__ input_b) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t row = blockIdx.x;
  const float b_val =
      input_b ? common::cuda::Cast<float>(input_b[row * b_rs0]) : 0.0f;
  const int64_t row_base = row * inner;
  const int64_t a_row_base = row * a_rs0;

  float acc = 0.0f;
  for (int64_t col = threadIdx.x; col < inner; col += BLOCK_SIZE) {
    const int64_t idx = row_base + col;
    const float a_val =
        input_a ? common::cuda::Cast<float>(input_a[a_row_base + col * a_rs1])
                : 0.0f;
    const float g = common::cuda::Cast<float>(grad_output[idx]);
    output_a[idx] = common::cuda::Cast<T>(g * fn_a(a_val, b_val));
    acc += g * fn_b(a_val, b_val);
  }
  const float total = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    output_b[row] = common::cuda::Cast<T>(total);
  }
}

template <typename TA, typename FuncA, typename FuncB>
__global__ void BinaryBackwardFloat4DBcast02Kernel(
    float *__restrict__ output_a, float *__restrict__ output_b, FuncA fn_a,
    FuncB fn_b, int64_t B, int64_t T, int64_t H, int64_t D, int64_t a_rs0,
    int64_t a_rs1, int64_t a_rs2, int64_t a_rs3, int64_t b_rs1, int64_t b_rs3,
    FastDivmod32 div_d, bool use_fast, const float *__restrict__ grad_output,
    const TA *__restrict__ input_a, const float *__restrict__ input_b) {
  const int64_t K = T * D;
  const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= K) {
    return;
  }
  int64_t t = 0;
  int64_t d = 0;
  if (use_fast) {
    uint32_t d_u = 0;
    t = div_d.Divmod(static_cast<uint32_t>(k), d_u);
    d = d_u;
  } else {
    t = k / D;
    d = k % D;
  }
  const float b_val = input_b ? input_b[t * b_rs1 + d * b_rs3] : 0.0f;
  const int64_t td_a_off = t * a_rs1 + d * a_rs3;
  const int64_t hd = H * D;
  const int64_t thd = T * hd;
  float acc = 0.0f;
  for (int64_t b_idx = blockIdx.y; b_idx < B; b_idx += gridDim.y) {
    int64_t idx = b_idx * thd + t * hd + d;
    int64_t a_off = b_idx * a_rs0 + td_a_off;
    for (int64_t h = 0; h < H; ++h) {
      const float a_val =
          input_a ? common::cuda::Cast<float>(input_a[a_off]) : 0.0f;
      const float g = grad_output[idx];
      output_a[idx] = g * fn_a(a_val, b_val);
      acc += g * fn_b(a_val, b_val);
      idx += D;
      a_off += a_rs2;
    }
  }
  if (gridDim.y == 1) {
    output_b[k] = acc;
  } else {
    atomicAdd(&output_b[k], acc);
  }
}

template <typename FuncA, typename FuncB>
__global__ void BinaryBackwardFloat4DBcast02BF16Step2Vec4Kernel(
    float *__restrict__ output_a, float *__restrict__ output_b, FuncA fn_a,
    FuncB fn_b, int64_t B, int64_t T, int64_t H, int64_t D_vecs,
    int64_t a_rs0_u4, int64_t a_rs1_u4, int64_t a_rs2_u4, int64_t a_rs0,
    int64_t a_rs1, int64_t a_rs2, int64_t max_valid_a_off, int64_t b_rs1,
    int64_t b_rs3, int parity, FastDivmod32 div_dvecs, FastDivmod32 div_h,
    bool use_fast_k, bool use_fast_bh, const float *__restrict__ grad_output,
    const nv_bfloat16 *__restrict__ aligned_a,
    const nv_bfloat16 *__restrict__ orig_a, const float *__restrict__ input_b) {
  const int64_t K_vecs = T * D_vecs;
  const int64_t kv =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (kv >= K_vecs) {
    return;
  }
  int64_t t = 0;
  int64_t d_vec = 0;
  if (use_fast_k) {
    uint32_t dv_u = 0;
    t = div_dvecs.Divmod(static_cast<uint32_t>(kv), dv_u);
    d_vec = dv_u;
  } else {
    t = kv / D_vecs;
    d_vec = kv % D_vecs;
  }
  const int64_t b_base = t * b_rs1 + (d_vec * 4) * b_rs3;
  const float b0 = input_b ? input_b[b_base] : 0.0f;
  const float b1 = input_b ? input_b[b_base + b_rs3] : 0.0f;
  const float b2 = input_b ? input_b[b_base + 2 * b_rs3] : 0.0f;
  const float b3 = input_b ? input_b[b_base + 3 * b_rs3] : 0.0f;

  const auto *go4 = reinterpret_cast<const float4 *>(grad_output);
  auto *out_a4 = reinterpret_cast<float4 *>(output_a);
  const auto *a_u4 = reinterpret_cast<const uint4 *>(aligned_a);

  const int64_t hd_vecs = H * D_vecs;
  const int64_t thd_vecs = T * hd_vecs;
  const int64_t td_u4 = t * a_rs1_u4 + d_vec;
  const int64_t td_elem = t * a_rs1 + d_vec * 8;
  const int64_t total_bh = B * H;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  for (int64_t bh = blockIdx.y; bh < total_bh; bh += gridDim.y) {
    int64_t b_idx = 0;
    int64_t h_idx = 0;
    if (use_fast_bh) {
      uint32_t h_u = 0;
      b_idx = div_h.Divmod(static_cast<uint32_t>(bh), h_u);
      h_idx = h_u;
    } else {
      b_idx = bh / H;
      h_idx = bh % H;
    }
    const int64_t vidx =
        b_idx * thd_vecs + t * hd_vecs + h_idx * D_vecs + d_vec;
    const float4 gv = go4[vidx];

    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    if (orig_a) {
      const int64_t elem_off = b_idx * a_rs0 + td_elem + h_idx * a_rs2;
      if (parity == 1 || elem_off + 7 <= max_valid_a_off) {
        const uint4 packed = a_u4[b_idx * a_rs0_u4 + td_u4 + h_idx * a_rs2_u4];
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const nv_bfloat162 *>(&packed.x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const nv_bfloat162 *>(&packed.y));
        const float2 f2 = __bfloat1622float2(
            *reinterpret_cast<const nv_bfloat162 *>(&packed.z));
        const float2 f3 = __bfloat1622float2(
            *reinterpret_cast<const nv_bfloat162 *>(&packed.w));
        if (parity == 0) {
          a0 = f0.x;
          a1 = f1.x;
          a2 = f2.x;
          a3 = f3.x;
        } else {
          a0 = f0.y;
          a1 = f1.y;
          a2 = f2.y;
          a3 = f3.y;
        }
      } else {
        a0 = __bfloat162float(orig_a[elem_off]);
        a1 = __bfloat162float(orig_a[elem_off + 2]);
        a2 = __bfloat162float(orig_a[elem_off + 4]);
        a3 = __bfloat162float(orig_a[elem_off + 6]);
      }
    }

    out_a4[vidx] = make_float4(gv.x * fn_a(a0, b0), gv.y * fn_a(a1, b1),
                               gv.z * fn_a(a2, b2), gv.w * fn_a(a3, b3));
    acc0 += gv.x * fn_b(a0, b0);
    acc1 += gv.y * fn_b(a1, b1);
    acc2 += gv.z * fn_b(a2, b2);
    acc3 += gv.w * fn_b(a3, b3);
  }

  const int64_t out_b_base = kv * 4;
  if (gridDim.y == 1) {
    reinterpret_cast<float4 *>(output_b)[kv] =
        make_float4(acc0, acc1, acc2, acc3);
  } else {
    atomicAdd(&output_b[out_b_base], acc0);
    atomicAdd(&output_b[out_b_base + 1], acc1);
    atomicAdd(&output_b[out_b_base + 2], acc2);
    atomicAdd(&output_b[out_b_base + 3], acc3);
  }
}

template <typename TA, typename FuncA, typename FuncB>
__global__ void BinaryBackwardFloatNoBroadcastMixedKernel(
    float *__restrict__ outA, float *__restrict__ outB, FuncA fn_a, FuncB fn_b,
    BroadcastMeta meta, size_t numel, const float *__restrict__ grad_out,
    const TA *__restrict__ inA, const float *__restrict__ inB) {
  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel; idx += grid_stride) {
    int64_t a_off = 0, b_off = 0, a_read_off = 0, b_read_off = 0;
    CalcBinaryBackwardOffsets(static_cast<int64_t>(idx), meta, a_off, b_off,
                              a_read_off, b_read_off);
    const float a = inA ? common::cuda::Cast<float>(inA[a_read_off]) : 0.0f;
    const float b = inB ? inB[b_read_off] : 0.0f;
    const float g = grad_out[idx];
    outA[a_off] = g * fn_a(a, b);
    outB[b_off] = g * fn_b(a, b);
  }
}

// Backward kernel for binary operators
// TODO(lzm): determining and passing b_is_broadcasted from the caller; optimize
// further
template <typename T, typename TA, typename FuncA, typename FuncB>
__global__ void BinaryBackwardKernel(T *output_a, T *output_b, FuncA fn_a,
                                     FuncB fn_b, BroadcastMeta meta,
                                     size_t num_elements, const T *grad_output,
                                     const TA *input_a, const T *input_b) {
  extern __shared__ char shared_memory[];
  const int tid = threadIdx.x;
  const int lane_id = tid % kLogicalWarpSize;
  const int logical_warp_id = tid / kLogicalWarpSize;

  using WarpReduce = cub::WarpReduce<float, kLogicalWarpSize>;
  auto *temp_storage =
      reinterpret_cast<typename WarpReduce::TempStorage *>(shared_memory);

  size_t idx = blockIdx.x * blockDim.x + tid;
  bool in_bounds = (idx < num_elements);

  int64_t a_offset = 0, b_offset = 0;
  T a_val = T(0), b_val = T(0);
  float grad_val = 0.0f;

  if (in_bounds) {
    int64_t a_read_off = 0, b_read_off = 0;
    CalcBinaryBackwardOffsets(static_cast<int64_t>(idx), meta, a_offset,
                              b_offset, a_read_off, b_read_off);
    a_val = input_a ? common::cuda::Cast<T>(input_a[a_read_off]) : T(0);
    b_val = input_b ? input_b[b_read_off] : T(0);
    output_a[a_offset] = Mul<T>(grad_output[idx], fn_a(a_val, b_val));
    grad_val =
        common::cuda::Cast<float>(Mul<T>(grad_output[idx], fn_b(a_val, b_val)));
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
  const WarpMask match_mask =
      __ballot_sync(full_mask, in_bounds && (b_offset == common_offset));
  const bool warp_uniform = ((match_mask & active_mask) == active_mask);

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

  // Each thread calculates its own a_offset and b_offset
  int64_t a_offset = 0, b_offset = 0;
  float grad_val = 0.0f;
  T a_val = T(0), b_val = T(0);

  if (in_bounds) {
    int64_t a_read_off = 0, b_read_off = 0;
    CalcBinaryBackwardOffsets(static_cast<int64_t>(global_idx), meta, a_offset,
                              b_offset, a_read_off, b_read_off);

    a_val = input_a ? input_a[a_read_off] : T(0);
    b_val = input_b ? input_b[b_read_off] : T(0);

    // Compute gradient contribution for output_a
    output_a[a_offset] = Mul<T>(grad_output[global_idx], fn_a(a_val, b_val));
    // Store gradient contribution for output_b in float for accumulation
    grad_val = common::cuda::Cast<float>(
        Mul<T>(grad_output[global_idx], fn_b(a_val, b_val)));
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
  if (output->NumElements() == 0) {
    return;
  }
  auto device = output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  auto grad_src = grad_output;
  auto input_src = std::get<0>(std::make_tuple(inputs...));

  T *output_ptr = static_cast<T *>(output->DataPtr());

  if constexpr (std::is_same_v<T, int64_t>) {
    if (!grad_src->IsContiguous()) {
      grad_src = grad_src->Detach()->Contiguous();
    }
    if (input_src && !input_src->IsContiguous()) {
      input_src = input_src->Detach()->Contiguous();
    }
    const T *grad_ptr = static_cast<const T *>(grad_src->DataPtr());
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
          UnaryBackwardContiguousKernel<<<grid, block, 0, cuda_stream>>>(
              output_ptr, func, output->NumElements(), offset, grad_ptr,
              ptrs...);
        },
        output, input_src);
  } else {
    const auto grad_layout = PrepareStridedIndex(grad_src, "UnaryBackward");
    const auto input_layout = PrepareStridedIndex(input_src, "UnaryBackward");
    const T *grad_ptr = static_cast<const T *>(grad_src->DataPtr());
    if (grad_layout.rank == 0 && input_layout.rank == 0) {
      LaunchKernel<T>(
          [=](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
            UnaryBackwardContiguousKernel<<<grid, block, 0, cuda_stream>>>(
                output_ptr, func, output->NumElements(), offset, grad_ptr,
                ptrs...);
          },
          output, input_src);
    } else {
      LaunchKernel<T>(
          [=](dim3 grid, dim3 block, size_t offset, auto... ptrs) {
            UnaryBackwardKernel<<<grid, block, 0, cuda_stream>>>(
                output_ptr, func, output->NumElements(), offset, grad_ptr,
                grad_layout, ptrs..., input_layout);
          },
          output, input_src);
    }
  }
}

template <typename TA, typename T, typename FuncA, typename FuncB>
bool TryLaunchBackward2DBroadcast(FuncA fun_a, FuncB fun_b, T *output_a,
                                  T *output_b, const T *grad_output,
                                  const TA *input_a, const T *input_b,
                                  const BroadcastMeta &meta,
                                  cudaStream_t stream) {
  // A single remaining row (e.g. one token assigned to an expert)
  // loses its leading unit dimension when the broadcast axes coalesce.
  if (meta.ndim == 1 && meta.b_shape[0] == 1) {
    constexpr int kBlock = 256;
    BinaryBackward2DInnerBcastKernel<kBlock><<<1, kBlock, 0, stream>>>(
        output_a, output_b, fun_a, fun_b, meta.out_shape[0], 0,
        meta.a_read_strides[0], 0, grad_output, input_a, input_b);
    return true;
  }
  if (meta.ndim != 2) {
    return false;
  }
  const int64_t rows = meta.out_shape[0];
  const int64_t cols = meta.out_shape[1];
  if (meta.b_shape[0] == 1 && meta.b_shape[1] == cols) {
    constexpr int kBlock = 128;
    BinaryBackward2DOuterBcastKernel<<<(cols + kBlock - 1) / kBlock, kBlock, 0,
                                       stream>>>(
        output_a, output_b, fun_a, fun_b, rows, cols, meta.a_read_strides[0],
        meta.a_read_strides[1], meta.b_read_strides[1], grad_output, input_a,
        input_b);
    return true;
  }
  if (meta.b_shape[0] == rows && meta.b_shape[1] == 1 &&
      rows <= std::numeric_limits<int32_t>::max()) {
    constexpr int kBlock = 256;
    BinaryBackward2DInnerBcastKernel<kBlock><<<rows, kBlock, 0, stream>>>(
        output_a, output_b, fun_a, fun_b, cols, meta.a_read_strides[0],
        meta.a_read_strides[1], meta.b_read_strides[0], grad_output, input_a,
        input_b);
    return true;
  }
  return false;
}

template <typename TA, typename FuncA, typename FuncB>
void LaunchBackwardFloatBroadcast(FuncA fun_a, FuncB fun_b, float *output_a_ptr,
                                  float *output_b_ptr,
                                  const float *grad_output_ptr,
                                  const TA *input_a_ptr,
                                  const float *input_b_ptr,
                                  const BroadcastMeta &meta, bool a_matches_out,
                                  size_t num_elements, cudaStream_t stream,
                                  int64_t input_a_storage_offset = 0) {
  if (a_matches_out) {
    if (TryLaunchBackward2DBroadcast(fun_a, fun_b, output_a_ptr, output_b_ptr,
                                     grad_output_ptr, input_a_ptr, input_b_ptr,
                                     meta, stream)) {
      return;
    }
    if (meta.ndim == 4 && meta.b_shape[0] == 1 && meta.b_shape[2] == 1 &&
        meta.b_shape[1] == meta.out_shape[1] &&
        meta.b_shape[3] == meta.out_shape[3]) {
      const int64_t B = meta.out_shape[0];
      const int64_t T = meta.out_shape[1];
      const int64_t H = meta.out_shape[2];
      const int64_t D = meta.out_shape[3];
      if constexpr (std::is_same_v<TA, nv_bfloat16>) {
        const uintptr_t a_addr = reinterpret_cast<uintptr_t>(input_a_ptr);
        const bool even_aligned = !input_a_ptr || (a_addr % 16 == 0);
        const bool odd_aligned =
            input_a_ptr && (a_addr % 16 == 2) && (input_a_storage_offset >= 1);
        if ((D % 4) == 0 && (even_aligned || odd_aligned) &&
            reinterpret_cast<uintptr_t>(output_a_ptr) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(output_b_ptr) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(grad_output_ptr) % 16 == 0 &&
            (!input_a_ptr ||
             (meta.a_read_strides[3] == 2 && meta.a_read_strides[0] >= 0 &&
              meta.a_read_strides[1] >= 0 && meta.a_read_strides[2] >= 0 &&
              (meta.a_read_strides[0] % 8) == 0 &&
              (meta.a_read_strides[1] % 8) == 0 &&
              (meta.a_read_strides[2] % 8) == 0))) {
          const int64_t D_vecs = D / 4;
          const int64_t K_vecs = T * D_vecs;
          const int64_t total_bh = B * H;
          constexpr int kBlock = 64;
          const int grid_x = static_cast<int>((K_vecs + kBlock - 1) / kBlock);
          const int64_t bh_per_cta = (total_bh >= 256) ? 16 : 4;
          const int grid_y = static_cast<int>(std::max<int64_t>(
              1,
              std::min<int64_t>((total_bh + bh_per_cta - 1) / bh_per_cta, 32)));
          const bool use_fast_k =
              K_vecs <= std::numeric_limits<uint32_t>::max() &&
              D_vecs <= std::numeric_limits<uint32_t>::max();
          const bool use_fast_bh =
              total_bh <= std::numeric_limits<uint32_t>::max() &&
              H <= std::numeric_limits<uint32_t>::max();
          FastDivmod32 div_dvecs;
          FastDivmod32 div_h;
          if (use_fast_k) {
            div_dvecs.Init(static_cast<uint32_t>(D_vecs));
          }
          if (use_fast_bh) {
            div_h.Init(static_cast<uint32_t>(H));
          }
          const int parity = (input_a_ptr && odd_aligned) ? 1 : 0;
          const nv_bfloat16 *aligned_a =
              (input_a_ptr && odd_aligned) ? (input_a_ptr - 1) : input_a_ptr;
          const int64_t max_valid_a_off = (B - 1) * meta.a_read_strides[0] +
                                          (T - 1) * meta.a_read_strides[1] +
                                          (H - 1) * meta.a_read_strides[2] +
                                          (D - 1) * 2;
          BinaryBackwardFloat4DBcast02BF16Step2Vec4Kernel<<<
              dim3(grid_x, grid_y), kBlock, 0, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, B, T, H, D_vecs,
              meta.a_read_strides[0] / 8, meta.a_read_strides[1] / 8,
              meta.a_read_strides[2] / 8, meta.a_read_strides[0],
              meta.a_read_strides[1], meta.a_read_strides[2], max_valid_a_off,
              meta.b_read_strides[1], meta.b_read_strides[3], parity, div_dvecs,
              div_h, use_fast_k, use_fast_bh, grad_output_ptr, aligned_a,
              input_a_ptr, input_b_ptr);
          return;
        }
      }
      const int64_t K = T * D;
      constexpr int kBlock = 128;
      const int grid_x = static_cast<int>((K + kBlock - 1) / kBlock);
      const int grid_y = static_cast<int>(std::min<int64_t>(B, 32));
      const bool use_fast = K <= std::numeric_limits<uint32_t>::max() &&
                            D <= std::numeric_limits<uint32_t>::max();
      FastDivmod32 div_d;
      if (use_fast) {
        div_d.Init(static_cast<uint32_t>(D));
      }
      BinaryBackwardFloat4DBcast02Kernel<TA>
          <<<dim3(grid_x, grid_y), kBlock, 0, stream>>>(
              output_a_ptr, output_b_ptr, fun_a, fun_b, B, T, H, D,
              meta.a_read_strides[0], meta.a_read_strides[1],
              meta.a_read_strides[2], meta.a_read_strides[3],
              meta.b_read_strides[1], meta.b_read_strides[3], div_d, use_fast,
              grad_output_ptr, input_a_ptr, input_b_ptr);
      return;
    }
  }

  dim3 block_dims = ChooseBlockDims(num_elements);
  dim3 grid_dims(CEIL_DIV(num_elements, block_dims.x));
  const int block_threads = static_cast<int>(block_dims.x);
  const int num_warps = CEIL_DIV(block_threads, kLogicalWarpSize);
  const size_t smem_size =
      num_warps * sizeof(cub::WarpReduce<float, kLogicalWarpSize>::TempStorage);
  BinaryBackwardKernel<float, TA><<<grid_dims, block_dims, smem_size, stream>>>(
      output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements,
      grad_output_ptr, input_a_ptr, input_b_ptr);
}

template <typename FuncA, typename FuncB>
void LaunchBackwardMixedBF16A(FuncA fun_a, FuncB fun_b,
                              const std::shared_ptr<Tensor> &output_a,
                              const std::shared_ptr<Tensor> &output_b,
                              const std::vector<int64_t> &a_dims,
                              const std::vector<int64_t> &b_dims,
                              const std::shared_ptr<Tensor> &grad_output,
                              const std::shared_ptr<Tensor> &input_a,
                              const std::shared_ptr<Tensor> &input_b) {
  const size_t num_elements = grad_output->NumElements();
  if (num_elements == 0) {
    return;
  }
  auto device = output_a->GetDevice();
  const auto &stream = dynamic_cast<infini_train::core::cuda::CudaStream *>(
                           infini_train::core::GetDeviceGuardImpl(device.type())
                               ->GetStream(device))
                           ->cuda_stream();
  const auto &out_dims = grad_output->Dims();
  BroadcastMeta meta =
      MakeBroadcastMeta(a_dims, b_dims, out_dims, input_a.get(), input_b.get());
  auto *output_a_ptr = static_cast<float *>(output_a->DataPtr());
  auto *output_b_ptr = static_cast<float *>(output_b->DataPtr());
  const auto *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  const auto *input_a_ptr =
      input_a ? static_cast<const nv_bfloat16 *>(input_a->DataPtr()) : nullptr;
  const auto *input_b_ptr =
      input_b ? static_cast<const float *>(input_b->DataPtr()) : nullptr;

  if (ShapesEqual(a_dims, out_dims) &&
      output_b->NumElements() == num_elements) {
    dim3 block_dims = ChooseBlockDims(num_elements);
    dim3 grid_dims(std::min(CEIL_DIV(num_elements, block_dims.x),
                            static_cast<size_t>(65535)));
    BinaryBackwardFloatNoBroadcastMixedKernel<nv_bfloat16>
        <<<grid_dims, block_dims, 0, stream>>>(
            output_a_ptr, output_b_ptr, fun_a, fun_b, meta, num_elements,
            grad_output_ptr, input_a_ptr, input_b_ptr);
    return;
  }

  LaunchBackwardFloatBroadcast<nv_bfloat16>(
      fun_a, fun_b, output_a_ptr, output_b_ptr, grad_output_ptr, input_a_ptr,
      input_b_ptr, meta, ShapesEqual(a_dims, out_dims), num_elements, stream,
      input_a ? input_a->StorageOffset() : 0);
}

// launch binary operator's backward kernel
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
  const T *grad_output_ptr = static_cast<const T *>(grad_output->DataPtr());

  const auto &[input_a, input_b] = std::tie(inputs...);
  const auto &out_dims = grad_output->Dims();
  const size_t num_elements = grad_output->NumElements();
  if (num_elements == 0) {
    return;
  }

  // Fast path: no broadcast, contiguous — skip cudaMalloc/Memcpy/CalcOffset.
  // The vectorized and flat kernels require dense input and gradient storage.
  if (ShapesEqual(a_dims, b_dims) && ShapesEqual(a_dims, out_dims) &&
      grad_output->IsContiguous() && (!input_a || input_a->IsContiguous()) &&
      (!input_b || input_b->IsContiguous())) {
    auto extract_ptrs = [](const auto &...ts) {
      return std::make_tuple(
          static_cast<const T *>(ts ? ts->DataPtr() : nullptr)...);
    };
    auto [input_a_ptr, input_b_ptr] = extract_ptrs(inputs...);

    constexpr int VecSize = kVecSize<T>;
    // Use vectorized kernel if all pointers are 16-byte aligned and numel is
    // large enough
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

  // Broadcast path: pass strides/shapes by value via kernel parameter memory.
  // This avoids the per-call cudaMallocAsync/cudaMemcpyAsync/cudaFreeAsync that
  // previously dominated the host-side jitter floor (especially under LoRA
  // training).
  BroadcastMeta meta =
      MakeBroadcastMeta(a_dims, b_dims, out_dims, input_a.get(), input_b.get());

  if (ShapesEqual(a_dims, out_dims) &&
      output_b->NumElements() == num_elements) {
    // No broadcast: write gradients directly without shared memory or
    // atomics.
    LaunchKernel<T>(
        [=](dim3 grid, dim3 block, size_t /*offset*/, auto... ptrs) {
          BinaryBackwardKernelNoBroadcast<T, FuncA, FuncB>
              <<<grid, block, 0, stream>>>(output_a_ptr, output_b_ptr, fun_a,
                                           fun_b, meta, num_elements,
                                           grad_output_ptr, ptrs...);
        },
        output_a, inputs...);
    return;
  }

  if constexpr (std::is_same_v<T, float>) {
    LaunchBackwardFloatBroadcast<float>(
        fun_a, fun_b, output_a_ptr, output_b_ptr, grad_output_ptr,
        input_a ? static_cast<const float *>(input_a->DataPtr()) : nullptr,
        input_b ? static_cast<const float *>(input_b->DataPtr()) : nullptr,
        meta, ShapesEqual(a_dims, out_dims), num_elements, stream);
  } else if constexpr (std::is_same_v<T, __half> ||
                       std::is_same_v<T, __nv_bfloat16>) {
    if (ShapesEqual(a_dims, out_dims) &&
        TryLaunchBackward2DBroadcast(
            fun_a, fun_b, output_a_ptr, output_b_ptr, grad_output_ptr,
            input_a ? static_cast<const T *>(input_a->DataPtr()) : nullptr,
            input_b ? static_cast<const T *>(input_b->DataPtr()) : nullptr,
            meta, stream)) {
      return;
    }
    // Dynamically choose the most efficient bf16/half strategy based on
    // uncoalesced right-aligned b_shape.
    std::vector<int64_t> b_shape(out_dims.size(), 1);
    std::copy_backward(b_dims.begin(), b_dims.end(), b_shape.end());

    const size_t b_num_elements = output_b->NumElements();
    const int K_linear = static_cast<int>(b_num_elements);

    // Select the execution path.
    const BF16Path path = DecideBF16Path(b_shape, b_num_elements);

    if (path == BF16Path::TwoPassHist) {
      // Small K with variation in the innermost dimension: use two-pass
      // histogram strategy.
      LaunchKernel<T>(
          [=](dim3 /*grid*/, dim3 /*block*/, size_t /*offset*/,
              const T *input_a_ptr, const T *input_b_ptr) {
            BinaryBackwardBhistLaunch<T, FuncA, FuncB>(
                fun_a, fun_b, output_a_ptr, output_b_ptr, grad_output_ptr, meta,
                num_elements, K_linear, input_a_ptr, input_b_ptr, stream);
          },
          output_a, inputs...);

      return;
    }

    // Otherwise fall back to the block-reduction kernel with SoA layout and
    // fast atomics.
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
        output_a, inputs...);
  }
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

  // Currently a and b should have the same data type and only one-way
  // broadcasting from b to a is assumed by default
  CHECK(a->NumElements() >= b->NumElements() &&
        a->NumElements() % b->NumElements() == 0);

  auto a_promoted = a_dtype == promoted_type
                        ? a
                        : std::make_shared<Tensor>(a->To(promoted_type));
  auto b_promoted = b_dtype == promoted_type
                        ? b
                        : std::make_shared<Tensor>(b->To(promoted_type));
  auto output =
      std::make_shared<Tensor>(a->Dims(), promoted_type, a->GetDevice());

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
  const auto a_num_elements = std::accumulate(a_dims.begin(), a_dims.end(), 1,
                                              std::multiplies<int64_t>());
  const auto b_num_elements = std::accumulate(b_dims.begin(), b_dims.end(), 1,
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

  CHECK(a_num_elements >= b_num_elements &&
        a_num_elements % b_num_elements == 0);

  const bool mixed_bf16_a =
      promoted_type == DataType::kFLOAT32 && a_promoted &&
      a_promoted->Dtype() == DataType::kBFLOAT16 &&
      (!b_promoted || b_promoted->Dtype() == DataType::kFLOAT32);

  auto promote_if_needed = [&](std::shared_ptr<Tensor> &t,
                               size_t expected_numel, DataType promoted_type) {
    if (t) {
      CHECK(expected_numel == t->NumElements());
      if (t->Dtype() != promoted_type) {
        t = std::make_shared<Tensor>(t->To(promoted_type));
      }
    }
  };
  if (mixed_bf16_a) {
    CHECK(a_num_elements == a_promoted->NumElements());
  } else {
    promote_if_needed(a_promoted, a_num_elements, promoted_type);
  }
  promote_if_needed(b_promoted, b_num_elements, promoted_type);
  if (dtype != promoted_type) {
    grad_output_promoted =
        std::make_shared<Tensor>(grad_output_promoted->To(promoted_type));
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, promoted_type, device);
  auto grad_b = std::make_shared<Tensor>(b_dims, promoted_type, device);

  // Only zero-initialize tensors that actually receive broadcast-accumulated
  // gradients. When a_dims == grad_output->Dims(), every element of grad_a is
  // overwritten directly without atomics.
  const bool a_needs_zero = !ShapesEqual(a_dims, grad_output->Dims());
  const bool b_needs_zero = !ShapesEqual(b_dims, grad_output->Dims());

  switch (promoted_type) {
    DISPATCH_CASE(WRAP({
                    if (a_needs_zero) {
                      grad_a->Fill(0.0f);
                    }
                    if (b_needs_zero) {
                      grad_b->Fill(0.0f);
                    }
                    if (mixed_bf16_a) {
                      LaunchBackwardMixedBF16A(
                          fn_a, fn_b, grad_a, grad_b, a_dims, b_dims,
                          grad_output_promoted, a_promoted, b_promoted);
                    } else {
                      LaunchBackward<float>(fn_a, fn_b, grad_a, grad_b, a_dims,
                                            b_dims, grad_output_promoted,
                                            a_promoted, b_promoted);
                    }
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP({
                    if (a_needs_zero) {
                      grad_a->Fill(0.0f);
                    }
                    if (b_needs_zero) {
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
  if (auto sum = TryMixedResidualAdd(a, b)) {
    return sum;
  }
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
  if (auto product = TryMulStridedStep2BF16Float(a, b)) {
    return product;
  }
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
