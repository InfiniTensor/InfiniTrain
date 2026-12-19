#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/fast_divmod.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {

constexpr int kMaxStridedCopyDims = 8;
constexpr int kTransposeTile = 8;
constexpr int kTransposeChunkVec = 8;
constexpr int kTransposeSmemNStride = kTransposeChunkVec + 1;
constexpr int kTransposeSmemMStride =
    kTransposeTile * kTransposeSmemNStride + 1;

struct StridedCopyMeta {
  int ndim = 0;
  int64_t dims[kMaxStridedCopyDims] = {};
  int64_t dst_strides[kMaxStridedCopyDims] = {};
  int64_t src_strides[kMaxStridedCopyDims] = {};
};

struct StridedCopyBatchMeta {
  int ndim = 0;
  bool use_fast_div = false;
  int64_t dims[kMaxStridedCopyDims] = {};
  common::cuda::FastDivMod div[kMaxStridedCopyDims] = {};
  int64_t dst_strides[kMaxStridedCopyDims] = {};
  int64_t src_strides[kMaxStridedCopyDims] = {};
};

// General 32x32 (+1 padded) shared-memory tiled transpose for ND strided copies
// where dst has a unit-stride axis d_dst (cols) and src has a distinct
// unit-stride axis d_src (rows). Both loads along d_src and stores along d_dst
// are fully coalesced, while remaining axes are iterated as batch dimensions.
template <typename RawT>
__global__ void StridedCopyTranspose2DKernel(
    RawT *__restrict__ dst, const RawT *__restrict__ src, int64_t batches,
    int64_t rows, int64_t cols, int64_t dst_row_stride, int64_t src_col_stride,
    StridedCopyBatchMeta batch_meta) {
  constexpr int kTile = 32;
  constexpr int kBlockRows = 8;
  __shared__ RawT tile[kTile][kTile + 1];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int64_t c_step = static_cast<int64_t>(gridDim.x) * kTile;
  const int64_t r_step = static_cast<int64_t>(gridDim.y) * kTile;
  const int64_t b_step = static_cast<int64_t>(gridDim.z);

  for (int64_t b = static_cast<int64_t>(blockIdx.z); b < batches; b += b_step) {
    int64_t dst_b_off = 0;
    int64_t src_b_off = 0;
    if (batch_meta.ndim > 0) {
      if (batch_meta.use_fast_div) {
        uint32_t rem = static_cast<uint32_t>(b);
        for (int d = batch_meta.ndim - 1; d > 0; --d) {
          uint32_t q = 0U;
          uint32_t coord = 0U;
          common::cuda::DivMod(batch_meta.div[d], rem, q, coord);
          dst_b_off += static_cast<int64_t>(coord) * batch_meta.dst_strides[d];
          src_b_off += static_cast<int64_t>(coord) * batch_meta.src_strides[d];
          rem = q;
        }
        dst_b_off += static_cast<int64_t>(rem) * batch_meta.dst_strides[0];
        src_b_off += static_cast<int64_t>(rem) * batch_meta.src_strides[0];
      } else {
        int64_t rem = b;
        for (int d = batch_meta.ndim - 1; d >= 0; --d) {
          const int64_t dim = batch_meta.dims[d];
          const int64_t coord = rem % dim;
          rem /= dim;
          dst_b_off += coord * batch_meta.dst_strides[d];
          src_b_off += coord * batch_meta.src_strides[d];
        }
      }
    }
    RawT *dst_b = dst + dst_b_off;
    const RawT *src_b = src + src_b_off;

    for (int64_t r0 = static_cast<int64_t>(blockIdx.y) * kTile; r0 < rows;
         r0 += r_step) {
      const int64_t r_load = r0 + tx;
      for (int64_t c0 = static_cast<int64_t>(blockIdx.x) * kTile; c0 < cols;
           c0 += c_step) {
        if (r_load < rows) {
#pragma unroll
          for (int i = 0; i < kTile; i += kBlockRows) {
            const int64_t c_load = c0 + ty + i;
            if (c_load < cols) {
              tile[tx][ty + i] = src_b[c_load * src_col_stride + r_load];
            }
          }
        }
        __syncthreads();

        const int64_t c_store = c0 + tx;
        if (c_store < cols) {
#pragma unroll
          for (int i = 0; i < kTile; i += kBlockRows) {
            const int64_t r_store = r0 + ty + i;
            if (r_store < rows) {
              dst_b[r_store * dst_row_stride + c_store] = tile[ty + i][tx];
            }
          }
        }
        if (c0 + c_step < cols || r0 + r_step < rows || b + b_step < batches) {
          __syncthreads();
        }
      }
    }
  }
}

__global__ void TransposeMiddle2DVec16Kernel(
    uint4 *__restrict__ dst, const uint4 *__restrict__ src, int64_t B,
    int64_t M, int64_t N, int64_t vec_cols, int64_t dst_b_stride,
    int64_t dst_m_stride, int64_t src_b_stride, int64_t src_n_stride) {
  // Shared-memory 8x8 tile transpose for (B, N, M, D) -> (B, M, N, D) where
  // D is 16-byte aligned (vec_cols uint4s). Strides 9 and 73 in uint4 units
  // are both coprime to 8, eliminating shared-memory bank conflicts on both
  // load and store phases while issuing 1 KB contiguous DRAM bursts.
  __shared__ uint4 tile[kTransposeTile * kTransposeSmemMStride];

  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kTransposeTile;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kTransposeTile;
  const int tid = static_cast<int>(threadIdx.x);

  const int ld = tid & 7;
  const int lm = (tid >> 3) & 7;
  const int ln0 = tid >> 6;
  const int ln1 = ln0 + 4;

  const int sd = tid & 7;
  const int sn = (tid >> 3) & 7;
  const int sm0 = tid >> 6;
  const int sm1 = sm0 + 4;

  const bool m_in_load = (m0 + lm) < M;
  const bool n_in_load0 = (n0 + ln0) < N;
  const bool n_in_load1 = (n0 + ln1) < N;

  const bool n_in_store = (n0 + sn) < N;
  const bool m_in_store0 = (m0 + sm0) < M;
  const bool m_in_store1 = (m0 + sm1) < M;

  for (int64_t b = static_cast<int64_t>(blockIdx.z); b < B;
       b += static_cast<int64_t>(gridDim.z)) {
    const uint4 *src_b = src + b * src_b_stride;
    uint4 *dst_b = dst + b * dst_b_stride;

    for (int64_t d0 = 0; d0 < vec_cols; d0 += kTransposeChunkVec) {
      const int64_t d_load = d0 + ld;
      if (m_in_load && d_load < vec_cols) {
        const int64_t m_off = (m0 + lm) * vec_cols + d_load;
        if (n_in_load0) {
          tile[lm * kTransposeSmemMStride + ln0 * kTransposeSmemNStride + ld] =
              src_b[(n0 + ln0) * src_n_stride + m_off];
        }
        if (n_in_load1) {
          tile[lm * kTransposeSmemMStride + ln1 * kTransposeSmemNStride + ld] =
              src_b[(n0 + ln1) * src_n_stride + m_off];
        }
      }
      __syncthreads();

      const int64_t d_store = d0 + sd;
      if (n_in_store && d_store < vec_cols) {
        const int64_t n_off = (n0 + sn) * vec_cols + d_store;
        if (m_in_store0) {
          dst_b[(m0 + sm0) * dst_m_stride + n_off] =
              tile[sm0 * kTransposeSmemMStride + sn * kTransposeSmemNStride +
                   sd];
        }
        if (m_in_store1) {
          dst_b[(m0 + sm1) * dst_m_stride + n_off] =
              tile[sm1 * kTransposeSmemMStride + sn * kTransposeSmemNStride +
                   sd];
        }
      }
      if (d0 + kTransposeChunkVec < vec_cols ||
          b + static_cast<int64_t>(gridDim.z) < B) {
        __syncthreads();
      }
    }
  }
}

constexpr int kMaxMultiStridedCopy = 4;

struct TransposeMiddleMultiItem {
  uint4 *dst = nullptr;
  const uint4 *src = nullptr;
  int64_t B = 0;
  int64_t dst_b_stride = 0;
  int64_t dst_m_stride = 0;
  int64_t src_b_stride = 0;
  int64_t src_n_stride = 0;
  int64_t z_start = 0;
};

struct TransposeMiddleMultiMeta {
  TransposeMiddleMultiItem items[kMaxMultiStridedCopy];
  int count = 0;
};

__global__ void TransposeMiddle2DVec16MultiKernel(TransposeMiddleMultiMeta meta,
                                                  int64_t total_z, int64_t M,
                                                  int64_t N, int64_t vec_cols) {
  __shared__ uint4 tile[kTransposeTile * kTransposeSmemMStride];

  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kTransposeTile;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kTransposeTile;
  const int tid = static_cast<int>(threadIdx.x);

  const int ld = tid & 7;
  const int lm = (tid >> 3) & 7;
  const int ln0 = tid >> 6;
  const int ln1 = ln0 + 4;

  const int sd = tid & 7;
  const int sn = (tid >> 3) & 7;
  const int sm0 = tid >> 6;
  const int sm1 = sm0 + 4;

  const bool m_in_load = (m0 + lm) < M;
  const bool n_in_load0 = (n0 + ln0) < N;
  const bool n_in_load1 = (n0 + ln1) < N;

  const bool n_in_store = (n0 + sn) < N;
  const bool m_in_store0 = (m0 + sm0) < M;
  const bool m_in_store1 = (m0 + sm1) < M;

  for (int64_t gz = static_cast<int64_t>(blockIdx.z); gz < total_z;
       gz += static_cast<int64_t>(gridDim.z)) {
    int item_idx = 0;
    while (item_idx + 1 < meta.count &&
           gz >= meta.items[item_idx + 1].z_start) {
      ++item_idx;
    }
    const auto &it = meta.items[item_idx];
    const int64_t b = gz - it.z_start;
    const uint4 *__restrict__ src_b = it.src + b * it.src_b_stride;
    uint4 *__restrict__ dst_b = it.dst + b * it.dst_b_stride;

    for (int64_t d0 = 0; d0 < vec_cols; d0 += kTransposeChunkVec) {
      const int64_t d_load = d0 + ld;
      if (m_in_load && d_load < vec_cols) {
        const int64_t m_off = (m0 + lm) * vec_cols + d_load;
        if (n_in_load0) {
          tile[lm * kTransposeSmemMStride + ln0 * kTransposeSmemNStride + ld] =
              src_b[(n0 + ln0) * it.src_n_stride + m_off];
        }
        if (n_in_load1) {
          tile[lm * kTransposeSmemMStride + ln1 * kTransposeSmemNStride + ld] =
              src_b[(n0 + ln1) * it.src_n_stride + m_off];
        }
      }
      __syncthreads();

      const int64_t d_store = d0 + sd;
      if (n_in_store && d_store < vec_cols) {
        const int64_t n_off = (n0 + sn) * vec_cols + d_store;
        if (m_in_store0) {
          dst_b[(m0 + sm0) * it.dst_m_stride + n_off] =
              tile[sm0 * kTransposeSmemMStride + sn * kTransposeSmemNStride +
                   sd];
        }
        if (m_in_store1) {
          dst_b[(m0 + sm1) * it.dst_m_stride + n_off] =
              tile[sm1 * kTransposeSmemMStride + sn * kTransposeSmemNStride +
                   sd];
        }
      }
      if (d0 + kTransposeChunkVec < vec_cols ||
          gz + static_cast<int64_t>(gridDim.z) < total_z) {
        __syncthreads();
      }
    }
  }
}

struct Copy2DVec16MultiItem {
  uint4 *dst = nullptr;
  const uint4 *src = nullptr;
  int64_t vec_cols = 0;
  int64_t dst_row_stride = 0;
  int64_t src_row_stride = 0;
  int64_t col_start = 0;
};

struct Copy2DVec16MultiMeta {
  Copy2DVec16MultiItem items[kMaxMultiStridedCopy];
  int count = 0;
};

__global__ void StridedCopy2DContigLastVec16MultiKernel(
    Copy2DVec16MultiMeta meta, int64_t rows, int64_t total_vec_cols) {
  const int64_t col0 =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t row0 =
      static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  for (int64_t gc = col0; gc < total_vec_cols; gc += col_step) {
    int item_idx = 0;
    while (item_idx + 1 < meta.count &&
           gc >= meta.items[item_idx + 1].col_start) {
      ++item_idx;
    }
    const auto &it = meta.items[item_idx];
    const int64_t c = gc - it.col_start;
    for (int64_t r = row0; r < rows; r += row_step) {
      it.dst[r * it.dst_row_stride + c] = it.src[r * it.src_row_stride + c];
    }
  }
}

bool ComputePeriodicWindow(const Tensor &t, uintptr_t base, size_t period,
                           size_t *rem_out, size_t *span_out) {
  const size_t es = kDataTypeToSize.at(t.Dtype());
  if (period == 0 || es >= period) {
    return false;
  }
  const auto &dims = t.Dims();
  const auto &strides = t.Strides();
  const size_t max_inner = period - 1 - es;
  size_t inner_max = 0;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] <= 1 || strides[i] == 0) {
      continue;
    }
    const size_t stride = static_cast<size_t>(strides[i]);
    if (stride > std::numeric_limits<size_t>::max() / es) {
      return false;
    }
    const size_t s_bytes = stride * es;
    if (s_bytes >= period) {
      if ((s_bytes % period) != 0) {
        return false;
      }
    } else {
      const size_t steps = static_cast<size_t>(dims[i] - 1);
      if (steps > 0 && s_bytes > (max_inner - inner_max) / steps) {
        return false;
      }
      inner_max += steps * s_bytes;
    }
  }
  const uintptr_t lo = reinterpret_cast<uintptr_t>(t.DataPtr());
  *rem_out = static_cast<size_t>(lo - base) % period;
  *span_out = inner_max + es;
  return true;
}

bool IsDisjointWithinPeriod(const Tensor &a, const Tensor &b, uintptr_t base,
                            size_t period) {
  size_t rem_a = 0;
  size_t span_a = 0;
  size_t rem_b = 0;
  size_t span_b = 0;
  if (!ComputePeriodicWindow(a, base, period, &rem_a, &span_a) ||
      !ComputePeriodicWindow(b, base, period, &rem_b, &span_b)) {
    return false;
  }
  const size_t delta =
      (rem_b >= rem_a) ? (rem_b - rem_a) : (period - (rem_a - rem_b));
  return delta >= span_a && span_b <= period - delta;
}

bool TensorSpansOverlap(const Tensor &a, const Tensor &b) {
  const size_t n_a = a.NumElements();
  const size_t n_b = b.NumElements();
  if (n_a == 0 || n_b == 0) {
    return false;
  }
  for (int64_t s : a.Strides()) {
    if (s < 0) {
      return true;
    }
  }
  for (int64_t s : b.Strides()) {
    if (s < 0) {
      return true;
    }
  }
  const size_t es_a = kDataTypeToSize.at(a.Dtype());
  const size_t es_b = kDataTypeToSize.at(b.Dtype());
  const uintptr_t lo_a = reinterpret_cast<uintptr_t>(a.DataPtr());
  const uintptr_t hi_a =
      lo_a + static_cast<size_t>(
                 ComputeMaxElementIndex(a.Dims(), a.Strides(), 0) + 1) *
                 es_a;
  const uintptr_t lo_b = reinterpret_cast<uintptr_t>(b.DataPtr());
  const uintptr_t hi_b =
      lo_b + static_cast<size_t>(
                 ComputeMaxElementIndex(b.Dims(), b.Strides(), 0) + 1) *
                 es_b;
  if (!(lo_a < hi_b && lo_b < hi_a)) {
    return false;
  }
  // Interleaved views sharing a storage (e.g. Split along a non-outer dim)
  // have overlapping bounding boxes yet stay disjoint inside a shared stride
  // period P.
  if (a.GetStorage() && a.GetStorage() == b.GetStorage()) {
    const uintptr_t base = std::min(lo_a, lo_b);
    auto try_periods_of = [&](const Tensor &t, size_t es) {
      const auto &dims = t.Dims();
      const auto &strides = t.Strides();
      for (size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] <= 1 || strides[i] <= 0) {
          continue;
        }
        const size_t stride = static_cast<size_t>(strides[i]);
        if (stride > std::numeric_limits<size_t>::max() / es) {
          continue;
        }
        if (IsDisjointWithinPeriod(a, b, base, stride * es)) {
          return true;
        }
      }
      return false;
    };
    if (try_periods_of(a, es_a) || try_periods_of(b, es_b)) {
      return false;
    }
  }
  return true;
}

template <typename T>
__global__ void StridedCopy2DContigLastKernel(T *__restrict__ dst,
                                              const T *__restrict__ src,
                                              int64_t rows, int64_t cols,
                                              int64_t dst_row_stride,
                                              int64_t src_row_stride) {
  const int64_t row_step = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       r < rows; r += row_step) {
    T *dst_row = dst + r * dst_row_stride;
    const T *src_row = src + r * src_row_stride;
    for (int64_t c =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         c < cols; c += col_step) {
      dst_row[c] = src_row[c];
    }
  }
}

template <typename T>
__global__ void StridedCopyNDContigLastKernel(T *__restrict__ dst,
                                              const T *__restrict__ src,
                                              int64_t outer_rows, int64_t cols,
                                              StridedCopyMeta outer_meta) {
  const int64_t row_stride = static_cast<int64_t>(gridDim.y) * blockDim.y;
  const int64_t col_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t r = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       r < outer_rows; r += row_stride) {
    int64_t rem = r;
    int64_t dst_off = 0;
    int64_t src_off = 0;
    for (int d = outer_meta.ndim - 1; d >= 0; --d) {
      const int64_t dim = outer_meta.dims[d];
      const int64_t coord = rem % dim;
      rem /= dim;
      dst_off += coord * outer_meta.dst_strides[d];
      src_off += coord * outer_meta.src_strides[d];
    }
    T *dst_row = dst + dst_off;
    const T *src_row = src + src_off;
    for (int64_t c =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         c < cols; c += col_stride) {
      dst_row[c] = src_row[c];
    }
  }
}

template <typename T>
__global__ void StridedCopyKernel(T *__restrict__ dst,
                                  const T *__restrict__ src,
                                  int64_t num_elements, StridedCopyMeta meta) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (; idx < num_elements; idx += grid_stride) {
    int64_t rem = idx;
    int64_t dst_off = 0;
    int64_t src_off = 0;
    for (int d = meta.ndim - 1; d >= 0; --d) {
      const int64_t dim = meta.dims[d];
      const int64_t coord = rem % dim;
      rem /= dim;
      dst_off += coord * meta.dst_strides[d];
      src_off += coord * meta.src_strides[d];
    }
    dst[dst_off] = src[src_off];
  }
}

}  // namespace

void CopyStrided(const std::shared_ptr<Tensor> &dst,
                 const std::shared_ptr<Tensor> &src) {
  CHECK(dst->Dtype() == src->Dtype()) << "CopyStrided dtype mismatch";
  CHECK(dst->Dims() == src->Dims()) << "CopyStrided shape mismatch";
  CHECK(dst->GetDevice() == src->GetDevice())
      << "CopyStrided requires matching devices";
  CHECK(!HasInternalOverlap(dst->Dims(), dst->Strides()))
      << "CopyStrided destination tensor has internal memory overlap";

  const int64_t num_elements = static_cast<int64_t>(dst->NumElements());
  if (num_elements == 0) {
    return;
  }
  if (dst->GetStorage()) {
    dst->GetStorage()->BumpVersion();
  }

  auto device = dst->GetDevice();
  core::DeviceGuard guard(device);
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream = impl->GetStream(device);

  if (dst->IsContiguous() && src->IsContiguous()) {
    impl->MemcpyAsync(dst->DataPtr(), src->DataPtr(), dst->SizeInBytes(),
                      core::MemcpyKind::kD2D, stream);
    return;
  }

  const auto coalesced =
      CoalesceDimensions(dst->Dims(), {dst->Strides(), src->Strides()});
  CHECK_LE(static_cast<int>(coalesced.dims.size()), kMaxStridedCopyDims)
      << "CUDA CopyStrided supports at most " << kMaxStridedCopyDims
      << " coalesced dimensions, got " << coalesced.dims.size();

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(stream)
          ->cuda_stream();

  // Fast path: 2D or ND coalesced tensor with unit-stride innermost dimension
  // (covers SliceBackward, 4D Attention Transpose->Contiguous, and other
  // contiguous-last-dim views with 128-bit uint4 vectorization when aligned).
  const int c_ndim = static_cast<int>(coalesced.dims.size());
  if (c_ndim >= 2 && coalesced.strides_list[0][c_ndim - 1] == 1 &&
      coalesced.strides_list[1][c_ndim - 1] == 1) {
    const int64_t cols = coalesced.dims[c_ndim - 1];
    const size_t elem_size = kDataTypeToSize.at(dst->Dtype());
    const size_t row_bytes = static_cast<size_t>(cols) * elem_size;
    const auto dst_addr = reinterpret_cast<uintptr_t>(dst->DataPtr());
    const auto src_addr = reinterpret_cast<uintptr_t>(src->DataPtr());
    bool vec16_ok =
        (row_bytes % 16 == 0) && (dst_addr % 16 == 0) && (src_addr % 16 == 0);
    for (int d = 0; d < c_ndim - 1 && vec16_ok; ++d) {
      if (((static_cast<size_t>(std::abs(coalesced.strides_list[0][d])) *
            elem_size) %
           16) != 0 ||
          ((static_cast<size_t>(std::abs(coalesced.strides_list[1][d])) *
            elem_size) %
           16) != 0) {
        vec16_ok = false;
      }
    }

    auto pick_block = [](int64_t row_len) -> dim3 {
      int tx = 4;
      while (tx < 256 && tx < row_len) {
        tx <<= 1;
      }
      const int ty = 256 / tx;
      return dim3(tx, ty);
    };

    if (c_ndim == 2) {
      const int64_t rows = coalesced.dims[0];
      const int64_t dst_row_stride = coalesced.strides_list[0][0];
      const int64_t src_row_stride = coalesced.strides_list[1][0];
      if (vec16_ok) {
        const int64_t vec_cols = static_cast<int64_t>(row_bytes / 16);
        const int64_t vec_dst_stride =
            (dst_row_stride * static_cast<int64_t>(elem_size)) / 16;
        const int64_t vec_src_stride =
            (src_row_stride * static_cast<int64_t>(elem_size)) / 16;
        const dim3 block = pick_block(vec_cols);
        const int grid_x = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(vec_cols, block.x), 65535));
        const int grid_y =
            static_cast<int>(std::min<int64_t>(CEIL_DIV(rows, block.y), 65535));
        StridedCopy2DContigLastKernel<uint4>
            <<<dim3(grid_x, grid_y), block, 0, cuda_stream>>>(
                static_cast<uint4 *>(dst->DataPtr()),
                static_cast<const uint4 *>(src->DataPtr()), rows, vec_cols,
                vec_dst_stride, vec_src_stride);
        return;
      }
      const dim3 block = pick_block(cols);
      const int grid_x =
          static_cast<int>(std::min<int64_t>(CEIL_DIV(cols, block.x), 65535));
      const int grid_y =
          static_cast<int>(std::min<int64_t>(CEIL_DIV(rows, block.y), 65535));
      core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES,
                                   INFINI_LOGICAL_TYPES>(
          dst->Dtype(),
          [&]<typename T>() {
            StridedCopy2DContigLastKernel<T>
                <<<dim3(grid_x, grid_y), block, 0, cuda_stream>>>(
                    static_cast<T *>(dst->DataPtr()),
                    static_cast<const T *>(src->DataPtr()), rows, cols,
                    dst_row_stride, src_row_stride);
          },
          "CUDA CopyStrided");
      return;
    }

    // Specialized shared-memory 8x8 tile transpose for 3D/4D middle-dim swap
    // (B, N, M, D) -> (B, M, N, D) (covers Attention y->Transpose(1, 2)
    // ->Contiguous() and v ViewBackward 100%).
    if (vec16_ok && (c_ndim == 3 || c_ndim == 4)) {
      const int64_t B = (c_ndim == 4) ? coalesced.dims[0] : 1;
      const int64_t M = coalesced.dims[c_ndim - 3];
      const int64_t N = coalesced.dims[c_ndim - 2];
      const int64_t vec_cols = static_cast<int64_t>(row_bytes / 16);
      const int64_t vec_dst_n_stride = (coalesced.strides_list[0][c_ndim - 2] *
                                        static_cast<int64_t>(elem_size)) /
                                       16;
      const int64_t vec_src_m_stride = (coalesced.strides_list[1][c_ndim - 3] *
                                        static_cast<int64_t>(elem_size)) /
                                       16;
      const int64_t grid_x = CEIL_DIV(N, kTransposeTile);
      const int64_t grid_y = CEIL_DIV(M, kTransposeTile);
      if (vec_dst_n_stride == vec_cols && vec_src_m_stride == vec_cols &&
          grid_x <= 65535 && grid_y <= 65535) {
        const int64_t vec_dst_b_stride =
            (c_ndim == 4) ? (coalesced.strides_list[0][0] *
                             static_cast<int64_t>(elem_size)) /
                                16
                          : 0;
        const int64_t vec_dst_m_stride =
            (coalesced.strides_list[0][c_ndim - 3] *
             static_cast<int64_t>(elem_size)) /
            16;
        const int64_t vec_src_b_stride =
            (c_ndim == 4) ? (coalesced.strides_list[1][0] *
                             static_cast<int64_t>(elem_size)) /
                                16
                          : 0;
        const int64_t vec_src_n_stride =
            (coalesced.strides_list[1][c_ndim - 2] *
             static_cast<int64_t>(elem_size)) /
            16;
        const int grid_z = static_cast<int>(std::min<int64_t>(B, 65535));
        TransposeMiddle2DVec16Kernel<<<dim3(static_cast<int>(grid_x),
                                            static_cast<int>(grid_y), grid_z),
                                       256, 0, cuda_stream>>>(
            static_cast<uint4 *>(dst->DataPtr()),
            static_cast<const uint4 *>(src->DataPtr()), B, M, N, vec_cols,
            vec_dst_b_stride, vec_dst_m_stride, vec_src_b_stride,
            vec_src_n_stride);
        return;
      }
    }

    // ND (3 <= ndim <= 8) contiguous-last-dim fast path with balanced 2D block
    // so narrow innermost dimensions (e.g. D=64 BF16 = 8 uint4s) keep 100%
    // warp occupancy.
    StridedCopyMeta outer_meta;
    outer_meta.ndim = c_ndim - 1;
    int64_t outer_rows = 1;
    for (int d = 0; d < outer_meta.ndim; ++d) {
      outer_meta.dims[d] = coalesced.dims[d];
      outer_rows *= coalesced.dims[d];
    }

    if (vec16_ok) {
      const int64_t vec_cols = static_cast<int64_t>(row_bytes / 16);
      for (int d = 0; d < outer_meta.ndim; ++d) {
        outer_meta.dst_strides[d] =
            (coalesced.strides_list[0][d] * static_cast<int64_t>(elem_size)) /
            16;
        outer_meta.src_strides[d] =
            (coalesced.strides_list[1][d] * static_cast<int64_t>(elem_size)) /
            16;
      }
      const dim3 block = pick_block(vec_cols);
      const int grid_x = static_cast<int>(
          std::min<int64_t>(CEIL_DIV(vec_cols, block.x), 65535));
      const int grid_y = static_cast<int>(
          std::min<int64_t>(CEIL_DIV(outer_rows, block.y), 65535));
      StridedCopyNDContigLastKernel<uint4>
          <<<dim3(grid_x, grid_y), block, 0, cuda_stream>>>(
              static_cast<uint4 *>(dst->DataPtr()),
              static_cast<const uint4 *>(src->DataPtr()), outer_rows, vec_cols,
              outer_meta);
      return;
    }

    for (int d = 0; d < outer_meta.ndim; ++d) {
      outer_meta.dst_strides[d] = coalesced.strides_list[0][d];
      outer_meta.src_strides[d] = coalesced.strides_list[1][d];
    }
    const dim3 block = pick_block(cols);
    const int grid_x =
        static_cast<int>(std::min<int64_t>(CEIL_DIV(cols, block.x), 65535));
    const int grid_y = static_cast<int>(
        std::min<int64_t>(CEIL_DIV(outer_rows, block.y), 65535));
    core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES,
                                 INFINI_LOGICAL_TYPES>(
        dst->Dtype(),
        [&]<typename T>() {
          StridedCopyNDContigLastKernel<T>
              <<<dim3(grid_x, grid_y), block, 0, cuda_stream>>>(
                  static_cast<T *>(dst->DataPtr()),
                  static_cast<const T *>(src->DataPtr()), outer_rows, cols,
                  outer_meta);
        },
        "CUDA CopyStrided");
    return;
  }

  // Fast path: ND tiled 2D transpose when dst and src have distinct unit-stride
  // axes (e.g., attention K gradient (B, H, D, T) -> (B, T, H, D) into a
  // strided QKV slice where src stride-1 is on T and dst stride-1 is on D).
  if (c_ndim >= 2) {
    const size_t elem_size = kDataTypeToSize.at(dst->Dtype());
    const auto dst_addr = reinterpret_cast<uintptr_t>(dst->DataPtr());
    const auto src_addr = reinterpret_cast<uintptr_t>(src->DataPtr());
    if ((elem_size == 1 || elem_size == 2 || elem_size == 4 ||
         elem_size == 8) &&
        (dst_addr % elem_size == 0) && (src_addr % elem_size == 0)) {
      int d_dst = -1;
      for (int d = 0; d < c_ndim; ++d) {
        if (coalesced.strides_list[0][d] == 1 && coalesced.dims[d] > 1 &&
            (d_dst < 0 || coalesced.dims[d] > coalesced.dims[d_dst])) {
          d_dst = d;
        }
      }
      int d_src = -1;
      for (int d = 0; d < c_ndim; ++d) {
        if (d != d_dst && coalesced.strides_list[1][d] == 1 &&
            coalesced.dims[d] > 1 &&
            (d_src < 0 || coalesced.dims[d] > coalesced.dims[d_src])) {
          d_src = d;
        }
      }
      if (d_dst >= 0 && d_src >= 0) {
        const int64_t cols = coalesced.dims[d_dst];
        const int64_t rows = coalesced.dims[d_src];
        const int64_t dst_row_stride = coalesced.strides_list[0][d_src];
        const int64_t src_col_stride = coalesced.strides_list[1][d_dst];
        StridedCopyBatchMeta batch_meta;
        int64_t batches = 1;
        for (int d = 0; d < c_ndim; ++d) {
          if (d == d_dst || d == d_src) {
            continue;
          }
          batch_meta.dims[batch_meta.ndim] = coalesced.dims[d];
          batch_meta.dst_strides[batch_meta.ndim] =
              coalesced.strides_list[0][d];
          batch_meta.src_strides[batch_meta.ndim] =
              coalesced.strides_list[1][d];
          ++batch_meta.ndim;
          batches *= coalesced.dims[d];
        }
        batch_meta.use_fast_div =
            batches <=
            static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
        if (batch_meta.use_fast_div) {
          for (int d = 0; d < batch_meta.ndim; ++d) {
            batch_meta.div[d] = common::cuda::MakeFastDivMod(
                static_cast<uint32_t>(batch_meta.dims[d]));
          }
        }
        constexpr int64_t kTile = 32;
        const dim3 grid(
            static_cast<unsigned int>(
                std::min<int64_t>(CEIL_DIV(cols, kTile), 65535)),
            static_cast<unsigned int>(
                std::min<int64_t>(CEIL_DIV(rows, kTile), 65535)),
            static_cast<unsigned int>(std::min<int64_t>(batches, 65535)));
        const dim3 block(32, 8);
        auto launch = [&]<typename RawT>() {
          StridedCopyTranspose2DKernel<RawT><<<grid, block, 0, cuda_stream>>>(
              static_cast<RawT *>(dst->DataPtr()),
              static_cast<const RawT *>(src->DataPtr()), batches, rows, cols,
              dst_row_stride, src_col_stride, batch_meta);
        };
        if (elem_size == 1) {
          launch.template operator()<uint8_t>();
        } else if (elem_size == 2) {
          launch.template operator()<uint16_t>();
        } else if (elem_size == 4) {
          launch.template operator()<uint32_t>();
        } else {
          launch.template operator()<uint64_t>();
        }
        return;
      }
    }
  }

  StridedCopyMeta meta;
  meta.ndim = static_cast<int>(coalesced.dims.size());
  for (int d = 0; d < meta.ndim; ++d) {
    meta.dims[d] = coalesced.dims[d];
    meta.dst_strides[d] = coalesced.strides_list[0][d];
    meta.src_strides[d] = coalesced.strides_list[1][d];
  }

  constexpr int kThreads = 256;
  const int64_t max_blocks = 65535;
  const int num_blocks = static_cast<int>(
      std::min<int64_t>(CEIL_DIV(num_elements, kThreads), max_blocks));

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      dst->Dtype(),
      [&]<typename T>() {
        StridedCopyKernel<T><<<num_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<T *>(dst->DataPtr()),
            static_cast<const T *>(src->DataPtr()), num_elements, meta);
      },
      "CUDA CopyStrided");
}

void CopyStridedMulti(const std::vector<std::shared_ptr<Tensor>> *dsts,
                      const std::vector<std::shared_ptr<Tensor>> *srcs) {
  if (dsts == nullptr || srcs == nullptr || dsts->empty()) {
    return;
  }
  CHECK_EQ(dsts->size(), srcs->size());
  const size_t count = dsts->size();
  if (count == 1 || count > static_cast<size_t>(kMaxMultiStridedCopy)) {
    for (size_t i = 0; i < count; ++i) {
      CopyStrided((*dsts)[i], (*srcs)[i]);
    }
    return;
  }

  // Fall back to sequential CopyStrided if any destination overlaps another
  // destination or source tensor, or if devices differ.
  const Device device = (*dsts)[0]->GetDevice();
  for (size_t i = 0; i < count; ++i) {
    const auto &d = (*dsts)[i];
    const auto &s = (*srcs)[i];
    CHECK(d->Dtype() == s->Dtype()) << "CopyStridedMulti dtype mismatch";
    CHECK(d->Dims() == s->Dims()) << "CopyStridedMulti shape mismatch";
    CHECK(!HasInternalOverlap(d->Dims(), d->Strides()))
        << "CopyStridedMulti destination has internal memory overlap";
    if (d->GetDevice() != device || s->GetDevice() != device) {
      for (size_t j = 0; j < count; ++j) {
        CopyStrided((*dsts)[j], (*srcs)[j]);
      }
      return;
    }
    for (size_t j = 0; j < count; ++j) {
      if ((j != i && TensorSpansOverlap(*d, *(*dsts)[j])) ||
          TensorSpansOverlap(*d, *(*srcs)[j])) {
        for (size_t k = 0; k < count; ++k) {
          CopyStrided((*dsts)[k], (*srcs)[k]);
        }
        return;
      }
    }
  }

  struct Classified {
    enum class Kind { kOther, kTransposeMid16, kCopy2D16 } kind = Kind::kOther;
    TransposeMiddleMultiItem tm;
    int64_t tm_m = 0;
    int64_t tm_n = 0;
    int64_t tm_vec_cols = 0;
    Copy2DVec16MultiItem c2;
    int64_t c2_rows = 0;
  };
  Classified info[kMaxMultiStridedCopy];
  for (size_t i = 0; i < count; ++i) {
    const auto &d = (*dsts)[i];
    const auto &s = (*srcs)[i];
    if (d->NumElements() == 0 || (d->IsContiguous() && s->IsContiguous())) {
      continue;
    }
    const auto coalesced =
        CoalesceDimensions(d->Dims(), {d->Strides(), s->Strides()});
    const int c_ndim = static_cast<int>(coalesced.dims.size());
    if (c_ndim < 2 || coalesced.strides_list[0][c_ndim - 1] != 1 ||
        coalesced.strides_list[1][c_ndim - 1] != 1) {
      continue;
    }
    const size_t elem_size = kDataTypeToSize.at(d->Dtype());
    const size_t row_bytes =
        static_cast<size_t>(coalesced.dims[c_ndim - 1]) * elem_size;
    const auto dst_addr = reinterpret_cast<uintptr_t>(d->DataPtr());
    const auto src_addr = reinterpret_cast<uintptr_t>(s->DataPtr());
    bool vec16_ok =
        (row_bytes % 16 == 0) && (dst_addr % 16 == 0) && (src_addr % 16 == 0);
    for (int ax = 0; ax < c_ndim - 1 && vec16_ok; ++ax) {
      if (((static_cast<size_t>(std::abs(coalesced.strides_list[0][ax])) *
            elem_size) %
           16) != 0 ||
          ((static_cast<size_t>(std::abs(coalesced.strides_list[1][ax])) *
            elem_size) %
           16) != 0) {
        vec16_ok = false;
      }
    }
    if (!vec16_ok) {
      continue;
    }
    const int64_t vec_cols = static_cast<int64_t>(row_bytes / 16);
    if (c_ndim == 2) {
      info[i].kind = Classified::Kind::kCopy2D16;
      info[i].c2_rows = coalesced.dims[0];
      info[i].c2.dst = static_cast<uint4 *>(d->DataPtr());
      info[i].c2.src = static_cast<const uint4 *>(s->DataPtr());
      info[i].c2.vec_cols = vec_cols;
      info[i].c2.dst_row_stride =
          (coalesced.strides_list[0][0] * static_cast<int64_t>(elem_size)) / 16;
      info[i].c2.src_row_stride =
          (coalesced.strides_list[1][0] * static_cast<int64_t>(elem_size)) / 16;
    } else if (c_ndim == 3 || c_ndim == 4) {
      const int64_t B = (c_ndim == 4) ? coalesced.dims[0] : 1;
      const int64_t M = coalesced.dims[c_ndim - 3];
      const int64_t N = coalesced.dims[c_ndim - 2];
      const int64_t vec_dst_n_stride = (coalesced.strides_list[0][c_ndim - 2] *
                                        static_cast<int64_t>(elem_size)) /
                                       16;
      const int64_t vec_src_m_stride = (coalesced.strides_list[1][c_ndim - 3] *
                                        static_cast<int64_t>(elem_size)) /
                                       16;
      if (vec_dst_n_stride == vec_cols && vec_src_m_stride == vec_cols &&
          CEIL_DIV(N, kTransposeTile) <= 65535 &&
          CEIL_DIV(M, kTransposeTile) <= 65535) {
        info[i].kind = Classified::Kind::kTransposeMid16;
        info[i].tm_m = M;
        info[i].tm_n = N;
        info[i].tm_vec_cols = vec_cols;
        info[i].tm.dst = static_cast<uint4 *>(d->DataPtr());
        info[i].tm.src = static_cast<const uint4 *>(s->DataPtr());
        info[i].tm.B = B;
        info[i].tm.dst_b_stride = (c_ndim == 4)
                                      ? (coalesced.strides_list[0][0] *
                                         static_cast<int64_t>(elem_size)) /
                                            16
                                      : 0;
        info[i].tm.dst_m_stride = (coalesced.strides_list[0][c_ndim - 3] *
                                   static_cast<int64_t>(elem_size)) /
                                  16;
        info[i].tm.src_b_stride = (c_ndim == 4)
                                      ? (coalesced.strides_list[1][0] *
                                         static_cast<int64_t>(elem_size)) /
                                            16
                                      : 0;
        info[i].tm.src_n_stride = (coalesced.strides_list[1][c_ndim - 2] *
                                   static_cast<int64_t>(elem_size)) /
                                  16;
      }
    }
  }

  core::DeviceGuard guard(device);
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();

  bool handled[kMaxMultiStridedCopy] = {};
  for (size_t i = 0; i < count; ++i) {
    if (handled[i]) {
      continue;
    }
    if (info[i].kind == Classified::Kind::kTransposeMid16) {
      TransposeMiddleMultiMeta meta;
      int64_t total_z = 0;
      size_t members[kMaxMultiStridedCopy];
      for (size_t j = i; j < count; ++j) {
        if (!handled[j] && info[j].kind == Classified::Kind::kTransposeMid16 &&
            info[j].tm_m == info[i].tm_m && info[j].tm_n == info[i].tm_n &&
            info[j].tm_vec_cols == info[i].tm_vec_cols) {
          meta.items[meta.count] = info[j].tm;
          meta.items[meta.count].z_start = total_z;
          total_z += info[j].tm.B;
          members[meta.count] = j;
          ++meta.count;
        }
      }
      if (meta.count >= 2) {
        for (int m = 0; m < meta.count; ++m) {
          handled[members[m]] = true;
          if ((*dsts)[members[m]]->GetStorage()) {
            (*dsts)[members[m]]->GetStorage()->BumpVersion();
          }
        }
        const int grid_x =
            static_cast<int>(CEIL_DIV(info[i].tm_n, kTransposeTile));
        const int grid_y =
            static_cast<int>(CEIL_DIV(info[i].tm_m, kTransposeTile));
        const int grid_z = static_cast<int>(std::min<int64_t>(total_z, 65535));
        TransposeMiddle2DVec16MultiKernel<<<dim3(grid_x, grid_y, grid_z), 256,
                                            0, cuda_stream>>>(
            meta, total_z, info[i].tm_m, info[i].tm_n, info[i].tm_vec_cols);
      }
    } else if (info[i].kind == Classified::Kind::kCopy2D16) {
      Copy2DVec16MultiMeta meta;
      int64_t total_cols = 0;
      size_t members[kMaxMultiStridedCopy];
      for (size_t j = i; j < count; ++j) {
        if (!handled[j] && info[j].kind == Classified::Kind::kCopy2D16 &&
            info[j].c2_rows == info[i].c2_rows) {
          meta.items[meta.count] = info[j].c2;
          meta.items[meta.count].col_start = total_cols;
          total_cols += info[j].c2.vec_cols;
          members[meta.count] = j;
          ++meta.count;
        }
      }
      if (meta.count >= 2) {
        for (int m = 0; m < meta.count; ++m) {
          handled[members[m]] = true;
          if ((*dsts)[members[m]]->GetStorage()) {
            (*dsts)[members[m]]->GetStorage()->BumpVersion();
          }
        }
        int tx = 4;
        while (tx < 256 && tx < total_cols) {
          tx <<= 1;
        }
        const int ty = 256 / tx;
        const int grid_x = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(total_cols, tx), 65535));
        const int grid_y = static_cast<int>(
            std::min<int64_t>(CEIL_DIV(info[i].c2_rows, ty), 65535));
        StridedCopy2DContigLastVec16MultiKernel<<<
            dim3(grid_x, grid_y), dim3(tx, ty), 0, cuda_stream>>>(
            meta, info[i].c2_rows, total_cols);
      }
    }
  }

  for (size_t i = 0; i < count; ++i) {
    if (!handled[i]) {
      CopyStrided((*dsts)[i], (*srcs)[i]);
    }
  }
}

std::shared_ptr<Tensor> Contiguous(const std::shared_ptr<Tensor> &input) {
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  CopyStrided(output, input);
  return output;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONTIGUOUS_KERNEL(kernel_name)                    \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONTIGUOUS_KERNEL(Contiguous)
REGISTER_CUDA_CONTIGUOUS_KERNEL(CopyStrided)
REGISTER_CUDA_CONTIGUOUS_KERNEL(CopyStridedMulti)

#undef REGISTER_CUDA_CONTIGUOUS_KERNEL
