#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef USE_CUDNN
#include <cudnn.h>
#endif

#include "glog/logging.h"

#include "infini_train/include/autograd/conv.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/layout_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kBlockSize = 256;
constexpr size_t kMaxIm2ColWorkspaceBytes = 48ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxCudnnWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxCudnnFindWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;

cudaStream_t GetCurrentCudaStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}

// Per-thread, per-device reusable device scratch buffer (avoids per-step
// cudaMalloc/cudaFree overhead while remaining lock-free under multi-thread
// DDP).
struct DeviceWorkspace {
  void *ptr = nullptr;
  size_t capacity = 0;
  int device_index = -1;

  void *Ensure(int dev_idx, size_t bytes) {
    if (bytes == 0) {
      return nullptr;
    }
    if (ptr != nullptr && capacity >= bytes && device_index == dev_idx) {
      return ptr;
    }
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      capacity = 0;
    }
    CUDA_CHECK(cudaSetDevice(dev_idx));
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
    capacity = bytes;
    device_index = dev_idx;
    return ptr;
  }

  ~DeviceWorkspace() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
  }
};

void *GetScratchWorkspace(const Device &device, size_t bytes) {
  thread_local std::unordered_map<int, DeviceWorkspace> workspaces;
  return workspaces[device.index()].Ensure(device.index(), bytes);
}

void *GetAuxWorkspace(const Device &device, size_t bytes) {
  thread_local std::unordered_map<int, DeviceWorkspace> workspaces;
  return workspaces[device.index()].Ensure(device.index(), bytes);
}

template <typename T>
__global__ void PackNCHWToCNHWKernel(const T *__restrict__ src,
                                     T *__restrict__ dst, int64_t cur_b,
                                     int64_t c_stride, int64_t c_g,
                                     int64_t hw) {
  const int64_t total = cur_b * c_g * hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t s = idx % hw;
  const int64_t tmp = idx / hw;
  const int64_t c = tmp % c_g;
  const int64_t b = tmp / c_g;
  dst[c * (cur_b * hw) + b * hw + s] = src[(b * c_stride + c) * hw + s];
}

template <typename T>
__global__ void BatchedIm2ColPackKDimKernel(
    const T *__restrict__ x, T *__restrict__ col, int64_t cur_b, int64_t c_in,
    int64_t c_in_g, int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
    int64_t h_out, int64_t w_out) {
  const int64_t out_hw = h_out * w_out;
  const int64_t k_dim = c_in_g * k_h * k_w;
  const int64_t total = cur_b * k_dim * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t k_total = cur_b * out_hw;
  const int64_t s_all = idx % k_total;
  const int64_t k_idx = idx / k_total;
  const int64_t b = s_all / out_hw;
  const int64_t hw = s_all % out_hw;
  const int64_t oh = hw / w_out;
  const int64_t ow = hw % w_out;

  const int64_t kw = k_idx % k_w;
  const int64_t t1 = k_idx / k_w;
  const int64_t kh = t1 % k_h;
  const int64_t ci = t1 / k_h;

  const int64_t ih = oh * stride_h - pad_h + kh;
  const int64_t iw = ow * stride_w - pad_w + kw;
  if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
    col[idx] = x[((b * c_in + ci) * h_in + ih) * w_in + iw];
  } else {
    col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

// -----------------------------------------------------------------------------
// Shared helper kernels (bias add, bias backward, im2col, col2im, depthwise,
// naive)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void AddBiasNCHWKernel(T *__restrict__ y, const T *__restrict__ bias,
                                  int64_t total, int64_t c_out,
                                  int64_t out_hw) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ch = (idx / out_hw) % c_out;
  const float val =
      common::cuda::Cast<float>(y[idx]) + common::cuda::Cast<float>(bias[ch]);
  y[idx] = common::cuda::Cast<T>(val);
}

template <int BLOCK_SIZE, typename T>
__global__ void Conv2dBackwardBiasKernel(const T *__restrict__ dy,
                                         T *__restrict__ db, int64_t n,
                                         int64_t c_out, int64_t out_hw) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t ch = blockIdx.x;
  const int64_t m = n * out_hw;
  float sum = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += BLOCK_SIZE) {
    const int64_t ni = idx / out_hw;
    const int64_t s = idx % out_hw;
    sum += common::cuda::Cast<float>(dy[(ni * c_out + ch) * out_hw + s]);
  }
  const float total = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    db[ch] = common::cuda::Cast<T>(total);
  }
}

// Batched im2col for chunk of `batch_chunk` samples, group `g`:
// x_base points to sample `n_start`, channel `g * c_in_g` with sample stride
// `c_in * h_in * w_in`. Output `col` has shape [batch_chunk, c_in_g * k_h *
// k_w, h_out * w_out].
template <typename T>
__global__ void BatchedIm2ColKernel(
    const T *__restrict__ x_base, T *__restrict__ col, int64_t batch_chunk,
    int64_t c_in_total, int64_t c_in_g, int64_t h_in, int64_t w_in, int64_t k_h,
    int64_t k_w, int64_t stride_h, int64_t stride_w, int64_t pad_h,
    int64_t pad_w, int64_t h_out, int64_t w_out) {
  const int64_t out_hw = h_out * w_out;
  const int64_t k_dim = c_in_g * k_h * k_w;
  const int64_t total = batch_chunk * k_dim * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t out_pos = idx % out_hw;
  const int64_t tmp1 = idx / out_hw;
  const int64_t k_idx = tmp1 % k_dim;
  const int64_t b = tmp1 / k_dim;

  const int64_t ow = out_pos % w_out;
  const int64_t oh = out_pos / w_out;
  const int64_t kw = k_idx % k_w;
  const int64_t tmp2 = k_idx / k_w;
  const int64_t kh = tmp2 % k_h;
  const int64_t c = tmp2 / k_h;

  const int64_t ih = oh * stride_h - pad_h + kh;
  const int64_t iw = ow * stride_w - pad_w + kw;
  if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
    const int64_t x_off = (b * c_in_total + c) * (h_in * w_in) + ih * w_in + iw;
    col[idx] = x_base[x_off];
  } else {
    col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

// Gather-based batched col2im (zero atomics, works across FP32/BF16/FP16 on all
// sm architectures).
template <typename T>
__global__ void BatchedCol2ImKernel(
    const T *__restrict__ col, T *__restrict__ dx_base, int64_t batch_chunk,
    int64_t c_in_total, int64_t c_in_g, int64_t h_in, int64_t w_in, int64_t k_h,
    int64_t k_w, int64_t stride_h, int64_t stride_w, int64_t pad_h,
    int64_t pad_w, int64_t h_out, int64_t w_out) {
  const int64_t in_hw = h_in * w_in;
  const int64_t total = batch_chunk * c_in_g * in_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t in_pos = idx % in_hw;
  const int64_t tmp = idx / in_hw;
  const int64_t c = tmp % c_in_g;
  const int64_t b = tmp / c_in_g;
  const int64_t iw = in_pos % w_in;
  const int64_t ih = in_pos / w_in;

  const int64_t out_hw = h_out * w_out;
  const int64_t k_dim = c_in_g * k_h * k_w;
  const T *col_b = col + b * (k_dim * out_hw);

  float acc = 0.0f;
  for (int64_t kh = 0; kh < k_h; ++kh) {
    const int64_t h_num = ih + pad_h - kh;
    if (h_num < 0 || (h_num % stride_h) != 0) {
      continue;
    }
    const int64_t oh = h_num / stride_h;
    if (oh < 0 || oh >= h_out) {
      continue;
    }
    for (int64_t kw = 0; kw < k_w; ++kw) {
      const int64_t w_num = iw + pad_w - kw;
      if (w_num < 0 || (w_num % stride_w) != 0) {
        continue;
      }
      const int64_t ow = w_num / stride_w;
      if (ow < 0 || ow >= w_out) {
        continue;
      }
      const int64_t col_row = (c * k_h + kh) * k_w + kw;
      acc +=
          common::cuda::Cast<float>(col_b[col_row * out_hw + oh * w_out + ow]);
    }
  }
  const int64_t dx_off = (b * c_in_total + c) * in_hw + in_pos;
  dx_base[dx_off] = common::cuda::Cast<T>(acc);
}

// -----------------------------------------------------------------------------
// Specialized fast 3x3 Depthwise Conv2d CUDA kernels (groups == c_in == c_out,
// k = 3x3, pad = 1, stride in {1, 2}). Used by both kCudnn and kIm2Col paths
// because cuDNN's generic grouped_direct kernels are significantly slower on
// depthwise 3x3 layers (e.g., MobileNetV2).
// -----------------------------------------------------------------------------

struct ConvFastDivMod {
  uint32_t d = 1;
  uint32_t mul = 0;
  int shift = 0;
  bool is_pow2 = true;

  static ConvFastDivMod Create(uint32_t divisor) {
    ConvFastDivMod fm;
    fm.d = divisor;
    if ((divisor & (divisor - 1U)) == 0U) {
      fm.is_pow2 = true;
      int s = 0;
      uint32_t tmp = divisor;
      while (tmp > 1U) {
        tmp >>= 1U;
        ++s;
      }
      fm.shift = s;
    } else {
      fm.is_pow2 = false;
      int l = 0;
      uint32_t tmp = divisor - 1U;
      while (tmp > 0U) {
        tmp >>= 1U;
        ++l;
      }
      fm.shift = l;
      const uint64_t pow_l = 1ULL << l;
      const uint64_t m =
          ((pow_l << 32U) + static_cast<uint64_t>(divisor) - 1ULL) /
              static_cast<uint64_t>(divisor) -
          (1ULL << 32U);
      fm.mul = static_cast<uint32_t>(m);
    }
    return fm;
  }

  __device__ __forceinline__ void DivMod(uint32_t x, uint32_t &q,
                                         uint32_t &r) const {
    if (is_pow2) {
      q = x >> shift;
      r = x & (d - 1U);
    } else {
      const uint32_t t = __umulhi(mul, x);
      q = (t + ((x - t) >> 1U)) >> (shift - 1);
      r = x - q * d;
    }
  }
};

// 128-bit vectorized NCHW -> CNHW pack (zero 64-bit div; bitshift when vec_hw
// is a power of two). Used heavily by direct 1x1 BF16/FP16 backward weight.
__global__ void PackNCHWToCNHWVecKernel(const uint4 *__restrict__ src,
                                        uint4 *__restrict__ dst, int64_t cur_b,
                                        int64_t c_stride, int64_t vec_hw,
                                        ConvFastDivMod vec_hw_dm) {
  const int64_t c = blockIdx.y;
  const int64_t total_vecs = cur_b * vec_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  int64_t b = 0;
  int64_t v = 0;
  if (total_vecs < (1LL << 31)) {
    uint32_t q = 0;
    uint32_t r = 0;
    vec_hw_dm.DivMod(static_cast<uint32_t>(idx), q, r);
    b = q;
    v = r;
  } else {
    b = idx / vec_hw;
    v = idx % vec_hw;
  }
  dst[(c * cur_b + b) * vec_hw + v] = src[(b * c_stride + c) * vec_hw + v];
}

// Bank-conflict-free SMEM-tiled 128-bit transpose between NCHW [N, C, kV] and
// CNHW [C, N, kV] for kV in {1, 2, 4, 8} (e.g. 4x4 BF16 kV=2, 8x8 BF16 kV=8).
// Both global reads and global writes are 100% coalesced across warps.
template <int kV, bool kPack>
__global__ void __launch_bounds__(kBlockSize)
    TiledPackUnpackVecKernel(const uint4 *__restrict__ src,
                             uint4 *__restrict__ dst, int64_t cur_b,
                             int64_t c_stride, int64_t c_g) {
  constexpr int kTile = (kV <= 2) ? 16 : 8;
  constexpr int kRowStride = kTile * kV + 1;  // % 8 == 1 -> 0 bank conflicts
  constexpr int kTileElems = kTile * kTile * kV;
  __shared__ uint4 s_tile[kTile][kRowStride];

  const int64_t b0 = static_cast<int64_t>(blockIdx.x) * kTile;
  const int64_t c0 = static_cast<int64_t>(blockIdx.y) * kTile;

  if constexpr (kPack) {
    // Phase 1: Coalesced NCHW read along (lc, lv).
#pragma unroll
    for (int i = threadIdx.x; i < kTileElems; i += kBlockSize) {
      const int lv = i & (kV - 1);
      const int lc = (i / kV) & (kTile - 1);
      const int lb = i / (kTile * kV);
      const int64_t b = b0 + lb;
      const int64_t c = c0 + lc;
      if (b < cur_b && c < c_g) {
        s_tile[lb][lc * kV + lv] = src[(b * c_stride + c) * kV + lv];
      }
    }
    __syncthreads();
    // Phase 2: Coalesced CNHW write along (lb, lv).
#pragma unroll
    for (int i = threadIdx.x; i < kTileElems; i += kBlockSize) {
      const int lv = i & (kV - 1);
      const int lb = (i / kV) & (kTile - 1);
      const int lc = i / (kTile * kV);
      const int64_t b = b0 + lb;
      const int64_t c = c0 + lc;
      if (b < cur_b && c < c_g) {
        dst[(c * cur_b + b) * kV + lv] = s_tile[lb][lc * kV + lv];
      }
    }
  } else {
    // Phase 1: Coalesced CNHW read along (lb, lv).
#pragma unroll
    for (int i = threadIdx.x; i < kTileElems; i += kBlockSize) {
      const int lv = i & (kV - 1);
      const int lb = (i / kV) & (kTile - 1);
      const int lc = i / (kTile * kV);
      const int64_t b = b0 + lb;
      const int64_t c = c0 + lc;
      if (b < cur_b && c < c_g) {
        s_tile[lb][lc * kV + lv] = src[(c * cur_b + b) * kV + lv];
      }
    }
    __syncthreads();
    // Phase 2: Coalesced NCHW write along (lc, lv).
#pragma unroll
    for (int i = threadIdx.x; i < kTileElems; i += kBlockSize) {
      const int lv = i & (kV - 1);
      const int lc = (i / kV) & (kTile - 1);
      const int lb = i / (kTile * kV);
      const int64_t b = b0 + lb;
      const int64_t c = c0 + lc;
      if (b < cur_b && c < c_g) {
        dst[(b * c_stride + c) * kV + lv] = s_tile[lb][lc * kV + lv];
      }
    }
  }
}

void LaunchPackNCHWToCNHW(const void *src, void *dst, DataType dtype,
                          int64_t cur_b, int64_t c_stride, int64_t c_g,
                          int64_t hw, cudaStream_t stream) {
  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const size_t row_bytes = static_cast<size_t>(hw) * elem_bytes;
  const bool can_vec = (row_bytes > 0) && ((row_bytes & 15U) == 0U) &&
                       (c_g <= 65535) &&
                       ((reinterpret_cast<uintptr_t>(src) & 15U) == 0U) &&
                       ((reinterpret_cast<uintptr_t>(dst) & 15U) == 0U);
  if (can_vec) {
    const int64_t vec_hw = static_cast<int64_t>(row_bytes >> 4U);
    if (cur_b >= 8 && c_g >= 8) {
      auto launch_tiled = [&]<int kV>() {
        constexpr int kTile = 16;
        const dim3 grid(static_cast<unsigned int>((cur_b + kTile - 1) / kTile),
                        static_cast<unsigned int>((c_g + kTile - 1) / kTile));
        TiledPackUnpackVecKernel<kV, true><<<grid, kBlockSize, 0, stream>>>(
            static_cast<const uint4 *>(src), static_cast<uint4 *>(dst), cur_b,
            c_stride, c_g);
      };
      if (vec_hw == 1) {
        launch_tiled.template operator()<1>();
        return;
      }
      if (vec_hw == 2) {
        launch_tiled.template operator()<2>();
        return;
      }
    }
    const int64_t total_vecs = cur_b * vec_hw;
    const int blocks_x =
        static_cast<int>((total_vecs + kBlockSize - 1) / kBlockSize);
    const dim3 grid(blocks_x, static_cast<unsigned int>(c_g));
    const auto vec_hw_dm =
        ConvFastDivMod::Create(static_cast<uint32_t>(vec_hw));
    PackNCHWToCNHWVecKernel<<<grid, kBlockSize, 0, stream>>>(
        static_cast<const uint4 *>(src), static_cast<uint4 *>(dst), cur_b,
        c_stride, vec_hw, vec_hw_dm);
    return;
  }
  const int blocks =
      static_cast<int>((cur_b * c_g * hw + kBlockSize - 1) / kBlockSize);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        PackNCHWToCNHWKernel<T><<<blocks, kBlockSize, 0, stream>>>(
            static_cast<const T *>(src), static_cast<T *>(dst), cur_b, c_stride,
            c_g, hw);
      },
      "CUDA PackNCHWToCNHW");
}

template <typename T>
__global__ void UnpackCNHWToNCHWKernel(const T *__restrict__ src,
                                       T *__restrict__ dst, int64_t cur_b,
                                       int64_t c_stride, int64_t c_g,
                                       int64_t hw) {
  const int64_t total = cur_b * c_g * hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t s = idx % hw;
  const int64_t tmp = idx / hw;
  const int64_t b = tmp % cur_b;
  const int64_t c = tmp / cur_b;
  dst[(b * c_stride + c) * hw + s] = src[idx];
}

// 128-bit vectorized CNHW -> NCHW unpack (exact inverse of
// PackNCHWToCNHWVecKernel). Used by packed single-GEMM 1x1 convs.
__global__ void UnpackCNHWToNCHWVecKernel(const uint4 *__restrict__ src,
                                          uint4 *__restrict__ dst,
                                          int64_t cur_b, int64_t c_stride,
                                          int64_t vec_hw,
                                          ConvFastDivMod vec_hw_dm) {
  const int64_t c = blockIdx.y;
  const int64_t total_vecs = cur_b * vec_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  int64_t b = 0;
  int64_t v = 0;
  if (total_vecs < (1LL << 31)) {
    uint32_t q = 0;
    uint32_t r = 0;
    vec_hw_dm.DivMod(static_cast<uint32_t>(idx), q, r);
    b = q;
    v = r;
  } else {
    b = idx / vec_hw;
    v = idx % vec_hw;
  }
  dst[(b * c_stride + c) * vec_hw + v] = src[(c * cur_b + b) * vec_hw + v];
}

void LaunchUnpackCNHWToNCHW(const void *src, void *dst, DataType dtype,
                            int64_t cur_b, int64_t c_stride, int64_t c_g,
                            int64_t hw, cudaStream_t stream) {
  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const size_t row_bytes = static_cast<size_t>(hw) * elem_bytes;
  const bool can_vec = (row_bytes > 0) && ((row_bytes & 15U) == 0U) &&
                       (c_g <= 65535) &&
                       ((reinterpret_cast<uintptr_t>(src) & 15U) == 0U) &&
                       ((reinterpret_cast<uintptr_t>(dst) & 15U) == 0U);
  if (can_vec) {
    const int64_t vec_hw = static_cast<int64_t>(row_bytes >> 4U);
    if (cur_b >= 8 && c_g >= 8) {
      auto launch_tiled = [&]<int kV>() {
        constexpr int kTile = 16;
        const dim3 grid(static_cast<unsigned int>((cur_b + kTile - 1) / kTile),
                        static_cast<unsigned int>((c_g + kTile - 1) / kTile));
        TiledPackUnpackVecKernel<kV, false><<<grid, kBlockSize, 0, stream>>>(
            static_cast<const uint4 *>(src), static_cast<uint4 *>(dst), cur_b,
            c_stride, c_g);
      };
      if (vec_hw == 1) {
        launch_tiled.template operator()<1>();
        return;
      }
      if (vec_hw == 2) {
        launch_tiled.template operator()<2>();
        return;
      }
    }
    const int64_t total_vecs = cur_b * vec_hw;
    const int blocks_x =
        static_cast<int>((total_vecs + kBlockSize - 1) / kBlockSize);
    const dim3 grid(blocks_x, static_cast<unsigned int>(c_g));
    const auto vec_hw_dm =
        ConvFastDivMod::Create(static_cast<uint32_t>(vec_hw));
    UnpackCNHWToNCHWVecKernel<<<grid, kBlockSize, 0, stream>>>(
        static_cast<const uint4 *>(src), static_cast<uint4 *>(dst), cur_b,
        c_stride, vec_hw, vec_hw_dm);
    return;
  }
  const int blocks =
      static_cast<int>((cur_b * c_g * hw + kBlockSize - 1) / kBlockSize);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        UnpackCNHWToNCHWKernel<T><<<blocks, kBlockSize, 0, stream>>>(
            static_cast<const T *>(src), static_cast<T *>(dst), cur_b, c_stride,
            c_g, hw);
      },
      "CUDA UnpackCNHWToNCHW");
}

// Single-shot zero-copy dy_pack handoff from Conv2dBackwardInput to the
// immediately following Conv2dBackwardWeight on the exact same grad_output
// tensor and CUDA stream. Stored in AuxWorkspace (0 extra peak VRAM) and
// invalidated on any Forward or AuxWorkspace write.
struct DyPackHandoff {
  std::weak_ptr<Tensor> owner;
  const void *dy_ptr = nullptr;
  void *aux_ptr = nullptr;
  cudaStream_t stream = nullptr;
  int device_idx = -1;
  int64_t n = 0;
  int64_t c_out = 0;
  int64_t out_hw = 0;
  DataType dtype = DataType::kFLOAT32;
  bool valid = false;
};

DyPackHandoff &GetDyPackHandoff() {
  thread_local DyPackHandoff handoff;
  return handoff;
}

void InvalidateDyPackHandoff() {
  auto &h = GetDyPackHandoff();
  h.valid = false;
  h.owner.reset();
  h.dy_ptr = nullptr;
  h.aux_ptr = nullptr;
}

// 128-bit vectorized channel-grouped NCHW bias add (zero per-element div).
__global__ void AddBiasNCHWFloat4Kernel(float *__restrict__ y,
                                        const float *__restrict__ bias,
                                        int64_t n, int64_t c_out,
                                        int64_t out_hw,
                                        ConvFastDivMod vec_hw_dm) {
  const int64_t ch = blockIdx.y;
  const int64_t vec_hw = out_hw >> 2;
  const int64_t total_vecs = n * vec_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  uint32_t ni = 0;
  uint32_t v = 0;
  vec_hw_dm.DivMod(static_cast<uint32_t>(idx), ni, v);
  const float b = bias[ch];
  float4 *ptr = reinterpret_cast<float4 *>(
      y + (static_cast<int64_t>(ni) * c_out + ch) * out_hw +
      (static_cast<int64_t>(v) << 2));
  float4 val = *ptr;
  val.x += b;
  val.y += b;
  val.z += b;
  val.w += b;
  *ptr = val;
}

__global__ void AddBiasNCHWBF16VecKernel(__nv_bfloat16 *__restrict__ y,
                                         const __nv_bfloat16 *__restrict__ bias,
                                         int64_t n, int64_t c_out,
                                         int64_t out_hw,
                                         ConvFastDivMod vec_hw_dm) {
  const int64_t ch = blockIdx.y;
  const int64_t vec_hw = out_hw >> 3;
  const int64_t total_vecs = n * vec_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  uint32_t ni = 0;
  uint32_t v = 0;
  vec_hw_dm.DivMod(static_cast<uint32_t>(idx), ni, v);
  const float b = __bfloat162float(bias[ch]);
  uint4 *ptr = reinterpret_cast<uint4 *>(
      y + (static_cast<int64_t>(ni) * c_out + ch) * out_hw +
      (static_cast<int64_t>(v) << 3));
  uint4 raw = *ptr;
  auto *bf = reinterpret_cast<__nv_bfloat162 *>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(bf[i]);
    bf[i] = __floats2bfloat162_rn(f.x + b, f.y + b);
  }
  *ptr = raw;
}

__global__ void AddBiasNCHWFP16VecKernel(__half *__restrict__ y,
                                         const __half *__restrict__ bias,
                                         int64_t n, int64_t c_out,
                                         int64_t out_hw,
                                         ConvFastDivMod vec_hw_dm) {
  const int64_t ch = blockIdx.y;
  const int64_t vec_hw = out_hw >> 3;
  const int64_t total_vecs = n * vec_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  uint32_t ni = 0;
  uint32_t v = 0;
  vec_hw_dm.DivMod(static_cast<uint32_t>(idx), ni, v);
  const float b = __half2float(bias[ch]);
  uint4 *ptr = reinterpret_cast<uint4 *>(
      y + (static_cast<int64_t>(ni) * c_out + ch) * out_hw +
      (static_cast<int64_t>(v) << 3));
  uint4 raw = *ptr;
  auto *h = reinterpret_cast<__half2 *>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(h[i]);
    h[i] = __floats2half2_rn(f.x + b, f.y + b);
  }
  *ptr = raw;
}

void LaunchAddBiasNCHW(void *y, const void *bias, DataType dtype, int64_t n,
                       int64_t c_out, int64_t out_hw, cudaStream_t stream) {
  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const int64_t vec_elems = static_cast<int64_t>(16 / elem_bytes);
  const bool can_vec =
      (dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16 ||
       dtype == DataType::kFLOAT16) &&
      (out_hw > 0) && ((out_hw % vec_elems) == 0) && (c_out <= 65535) &&
      ((reinterpret_cast<uintptr_t>(y) & 15U) == 0U) &&
      (n * (out_hw / vec_elems) < (1LL << 31));
  if (can_vec) {
    const int64_t vec_hw = out_hw / vec_elems;
    const int64_t total_vecs = n * vec_hw;
    const int blocks_x =
        static_cast<int>((total_vecs + kBlockSize - 1) / kBlockSize);
    const dim3 grid(blocks_x, static_cast<unsigned int>(c_out));
    const auto vec_hw_dm =
        ConvFastDivMod::Create(static_cast<uint32_t>(vec_hw));
    if (dtype == DataType::kFLOAT32) {
      AddBiasNCHWFloat4Kernel<<<grid, kBlockSize, 0, stream>>>(
          static_cast<float *>(y), static_cast<const float *>(bias), n, c_out,
          out_hw, vec_hw_dm);
    } else if (dtype == DataType::kBFLOAT16) {
      AddBiasNCHWBF16VecKernel<<<grid, kBlockSize, 0, stream>>>(
          static_cast<__nv_bfloat16 *>(y),
          static_cast<const __nv_bfloat16 *>(bias), n, c_out, out_hw,
          vec_hw_dm);
    } else {
      AddBiasNCHWFP16VecKernel<<<grid, kBlockSize, 0, stream>>>(
          static_cast<__half *>(y), static_cast<const __half *>(bias), n, c_out,
          out_hw, vec_hw_dm);
    }
    return;
  }
  const int64_t total = n * c_out * out_hw;
  const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        AddBiasNCHWKernel<T><<<blocks, kBlockSize, 0, stream>>>(
            static_cast<T *>(y), static_cast<const T *>(bias), total, c_out,
            out_hw);
      },
      "CUDA Conv2dForward AddBias");
}

// 128-bit / 64-bit vectorized row load/store helpers for FP32, BF16, FP16.
template <typename T>
__device__ __forceinline__ void DwLoadRow8(const T *ptr, float dst[8]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
    const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
  } else if constexpr (std::is_same_v<T, __half>) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
    const auto *h = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      dst[2 * i] = f.x;
      dst[2 * i + 1] = f.y;
    }
  } else {
    const float4 v0 = *reinterpret_cast<const float4 *>(ptr);
    const float4 v1 = *reinterpret_cast<const float4 *>(ptr + 4);
    dst[0] = v0.x;
    dst[1] = v0.y;
    dst[2] = v0.z;
    dst[3] = v0.w;
    dst[4] = v1.x;
    dst[5] = v1.y;
    dst[6] = v1.z;
    dst[7] = v1.w;
  }
}

template <typename T>
__device__ __forceinline__ void DwStoreRow8(T *ptr, const float src[8]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    uint4 raw;
    auto *h = reinterpret_cast<__nv_bfloat162 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[i] = __floats2bfloat162_rn(src[2 * i], src[2 * i + 1]);
    }
    *reinterpret_cast<uint4 *>(ptr) = raw;
  } else if constexpr (std::is_same_v<T, __half>) {
    uint4 raw;
    auto *h = reinterpret_cast<__half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h[i] = __floats2half2_rn(src[2 * i], src[2 * i + 1]);
    }
    *reinterpret_cast<uint4 *>(ptr) = raw;
  } else {
    *reinterpret_cast<float4 *>(ptr) =
        make_float4(src[0], src[1], src[2], src[3]);
    *reinterpret_cast<float4 *>(ptr + 4) =
        make_float4(src[4], src[5], src[6], src[7]);
  }
}

template <typename T>
__device__ __forceinline__ void DwLoadRow4(const T *ptr, float dst[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
    const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&raw);
    const float2 f0 = __bfloat1622float2(h[0]);
    const float2 f1 = __bfloat1622float2(h[1]);
    dst[0] = f0.x;
    dst[1] = f0.y;
    dst[2] = f1.x;
    dst[3] = f1.y;
  } else if constexpr (std::is_same_v<T, __half>) {
    const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
    const auto *h = reinterpret_cast<const __half2 *>(&raw);
    const float2 f0 = __half22float2(h[0]);
    const float2 f1 = __half22float2(h[1]);
    dst[0] = f0.x;
    dst[1] = f0.y;
    dst[2] = f1.x;
    dst[3] = f1.y;
  } else {
    const float4 v = *reinterpret_cast<const float4 *>(ptr);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  }
}

template <typename T>
__device__ __forceinline__ void DwStoreRow4(T *ptr, const float src[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    uint2 raw;
    auto *h = reinterpret_cast<__nv_bfloat162 *>(&raw);
    h[0] = __floats2bfloat162_rn(src[0], src[1]);
    h[1] = __floats2bfloat162_rn(src[2], src[3]);
    *reinterpret_cast<uint2 *>(ptr) = raw;
  } else if constexpr (std::is_same_v<T, __half>) {
    uint2 raw;
    auto *h = reinterpret_cast<__half2 *>(&raw);
    h[0] = __floats2half2_rn(src[0], src[1]);
    h[1] = __floats2half2_rn(src[2], src[3]);
    *reinterpret_cast<uint2 *>(ptr) = raw;
  } else {
    *reinterpret_cast<float4 *>(ptr) =
        make_float4(src[0], src[1], src[2], src[3]);
  }
}

template <int kDim>
__device__ __forceinline__ void DwAccumRowStencil(const float v[kDim], float wa,
                                                  float wb, float wc,
                                                  float acc[kDim]) {
  acc[0] = fmaf(v[0], wb, acc[0]);
  acc[0] = fmaf(v[1], wc, acc[0]);
#pragma unroll
  for (int j = 1; j < kDim - 1; ++j) {
    acc[j] = fmaf(v[j - 1], wa, acc[j]);
    acc[j] = fmaf(v[j], wb, acc[j]);
    acc[j] = fmaf(v[j + 1], wc, acc[j]);
  }
  acc[kDim - 1] = fmaf(v[kDim - 2], wa, acc[kDim - 1]);
  acc[kDim - 1] = fmaf(v[kDim - 1], wb, acc[kDim - 1]);
}

template <int kDim>
__device__ __forceinline__ void DwAccumRowCorr(const float dy[kDim],
                                               const float x_row[kDim],
                                               float &a0, float &a1,
                                               float &a2) {
  a1 = fmaf(dy[0], x_row[0], a1);
  a2 = fmaf(dy[0], x_row[1], a2);
#pragma unroll
  for (int j = 1; j < kDim - 1; ++j) {
    a0 = fmaf(dy[j], x_row[j - 1], a0);
    a1 = fmaf(dy[j], x_row[j], a1);
    a2 = fmaf(dy[j], x_row[j + 1], a2);
  }
  a0 = fmaf(dy[kDim - 1], x_row[kDim - 2], a0);
  a1 = fmaf(dy[kDim - 1], x_row[kDim - 1], a1);
}

// Zero-SMEM warp-shuffle vectorized 3x3 stride=1 pad=1 depthwise kernel for
// exact 8x8 (kDim=8, 32 planes/CTA) and 4x4 (kDim=4, 64 planes/CTA) planes.
// Each thread owns 1 full row (8 or 4 elements) in registers, exchanging
// top/bottom neighbor rows via sub-warp __shfl_up_sync / __shfl_down_sync
// with zero shared memory, zero sync barriers, and 128/64-bit coalesced I/O.
template <typename T, int kDim, bool kRotated>
__global__ void Depthwise3x3SubWarpVecKernel(const T *__restrict__ x,
                                             const T *__restrict__ w,
                                             const T *__restrict__ bias,
                                             T *__restrict__ y,
                                             int64_t total_planes, int64_t c,
                                             ConvFastDivMod c_dm) {
  static_assert(kDim == 4 || kDim == 8, "kDim must be 4 or 8");
  constexpr int kPlanesPerBlock = kBlockSize / kDim;

  const int plane_in_block = threadIdx.x / kDim;
  const int row = threadIdx.x & (kDim - 1);
  const int64_t plane =
      static_cast<int64_t>(blockIdx.x) * kPlanesPerBlock + plane_in_block;
  const bool active = (plane < total_planes);

  float cur[kDim];
  float w0 = 0.0f;
  float w1 = 0.0f;
  float w2 = 0.0f;
  float w3 = 0.0f;
  float w4 = 0.0f;
  float w5 = 0.0f;
  float w6 = 0.0f;
  float w7 = 0.0f;
  float w8 = 0.0f;
  float bias_v = 0.0f;

  if (active) {
    int64_t ch = 0;
    if (plane < (1LL << 31)) {
      uint32_t dummy_n = 0;
      uint32_t r_ch = 0;
      c_dm.DivMod(static_cast<uint32_t>(plane), dummy_n, r_ch);
      ch = r_ch;
    } else {
      ch = plane % c;
    }
    const T *x_row = x + (plane * kDim + row) * kDim;
    if constexpr (kDim == 8) {
      DwLoadRow8<T>(x_row, cur);
    } else {
      DwLoadRow4<T>(x_row, cur);
    }
    const T *w_c = w + ch * 9;
    w0 = common::cuda::Cast<float>(w_c[kRotated ? 8 : 0]);
    w1 = common::cuda::Cast<float>(w_c[kRotated ? 7 : 1]);
    w2 = common::cuda::Cast<float>(w_c[kRotated ? 6 : 2]);
    w3 = common::cuda::Cast<float>(w_c[kRotated ? 5 : 3]);
    w4 = common::cuda::Cast<float>(w_c[kRotated ? 4 : 4]);
    w5 = common::cuda::Cast<float>(w_c[kRotated ? 3 : 5]);
    w6 = common::cuda::Cast<float>(w_c[kRotated ? 2 : 6]);
    w7 = common::cuda::Cast<float>(w_c[kRotated ? 1 : 7]);
    w8 = common::cuda::Cast<float>(w_c[kRotated ? 0 : 8]);
    if (!kRotated && bias != nullptr) {
      bias_v = common::cuda::Cast<float>(bias[ch]);
    }
  } else {
#pragma unroll
    for (int j = 0; j < kDim; ++j) {
      cur[j] = 0.0f;
    }
  }

  float acc[kDim];
#pragma unroll
  for (int j = 0; j < kDim; ++j) {
    acc[j] = bias_v;
  }

  float nbr[kDim];
#pragma unroll
  for (int j = 0; j < kDim; ++j) {
    const float up = __shfl_up_sync(0xffffffffU, cur[j], 1, kDim);
    nbr[j] = (row > 0) ? up : 0.0f;
  }
  DwAccumRowStencil<kDim>(nbr, w0, w1, w2, acc);
  DwAccumRowStencil<kDim>(cur, w3, w4, w5, acc);

#pragma unroll
  for (int j = 0; j < kDim; ++j) {
    const float dn = __shfl_down_sync(0xffffffffU, cur[j], 1, kDim);
    nbr[j] = (row < kDim - 1) ? dn : 0.0f;
  }
  if (!active) {
    return;
  }
  DwAccumRowStencil<kDim>(nbr, w6, w7, w8, acc);

  T *y_row = y + (plane * kDim + row) * kDim;
  if constexpr (kDim == 8) {
    DwStoreRow8<T>(y_row, acc);
  } else {
    DwStoreRow4<T>(y_row, acc);
  }
}

// Vectorized 128-bit SMEM-cached 3x3 stride=1 pad=1 depthwise kernel for exact
// 32x32 (128 threads/CTA = 1 plane/CTA, 0 bank conflicts via kPadW=35) and
// 16x16 (256 threads/CTA = 8 warps = 8 planes/CTA, __syncwarp only).
// Uses a 3-row sliding register window (22 SMEM reads per 8 outputs vs 72).
template <typename T, int kDim, bool kRotated>
__global__ void Depthwise3x3PlaneVecKernel(const T *__restrict__ x,
                                           const T *__restrict__ w,
                                           const T *__restrict__ bias,
                                           T *__restrict__ y,
                                           int64_t total_planes, int64_t c,
                                           ConvFastDivMod c_dm) {
  static_assert(kDim == 16 || kDim == 32, "kDim must be 16 or 32");
  constexpr int kPadH = kDim + 2;
  constexpr int kPadW = (kDim == 32) ? 35 : 19;

  int64_t plane = 0;
  int row = 0;
  int col = 0;
  float *sx = nullptr;

  if constexpr (kDim == 32) {
    __shared__ float sx_buf[kPadH * kPadW];
    sx = sx_buf;
    plane = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    row = tid >> 2;               // 0..31
    col = (tid & 3) << 3;         // 0, 8, 16, 24
    if (tid < kPadW) {
      sx[tid] = 0.0f;
      sx[(kPadH - 1) * kPadW + tid] = 0.0f;
    }
    if (tid < kPadH) {
      sx[tid * kPadW] = 0.0f;
      sx[tid * kPadW + (kDim + 1)] = 0.0f;
    }
  } else {
    constexpr int kNumWarps = kBlockSize / 32;
    __shared__ float sx_all[kNumWarps][kPadH * kPadW];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    plane = static_cast<int64_t>(blockIdx.x) * kNumWarps + warp_id;
    if (plane >= total_planes) {
      return;
    }
    sx = sx_all[warp_id];
    row = lane >> 1;        // 0..15
    col = (lane & 1) << 3;  // 0, 8
    if (lane < kPadW) {
      sx[lane] = 0.0f;
      sx[(kPadH - 1) * kPadW + lane] = 0.0f;
    }
    if (lane < kPadH) {
      sx[lane * kPadW] = 0.0f;
      sx[lane * kPadW + (kDim + 1)] = 0.0f;
    }
  }

  int64_t ch = 0;
  if (plane < (1LL << 31)) {
    uint32_t dummy_n = 0;
    uint32_t r_ch = 0;
    c_dm.DivMod(static_cast<uint32_t>(plane), dummy_n, r_ch);
    ch = r_ch;
  } else {
    ch = plane % c;
  }

  float mid_vals[8];
  const T *x_ptr = x + (plane * kDim + row) * kDim + col;
  DwLoadRow8<T>(x_ptr, mid_vals);
  float *sx_mid = sx + (row + 1) * kPadW + col + 1;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sx_mid[j] = mid_vals[j];
  }

  if constexpr (kDim == 32) {
    __syncthreads();
  } else {
    __syncwarp();
  }

  const T *w_c = w + ch * 9;
  const float w0 = common::cuda::Cast<float>(w_c[kRotated ? 8 : 0]);
  const float w1 = common::cuda::Cast<float>(w_c[kRotated ? 7 : 1]);
  const float w2 = common::cuda::Cast<float>(w_c[kRotated ? 6 : 2]);
  const float w3 = common::cuda::Cast<float>(w_c[kRotated ? 5 : 3]);
  const float w4 = common::cuda::Cast<float>(w_c[kRotated ? 4 : 4]);
  const float w5 = common::cuda::Cast<float>(w_c[kRotated ? 3 : 5]);
  const float w6 = common::cuda::Cast<float>(w_c[kRotated ? 2 : 6]);
  const float w7 = common::cuda::Cast<float>(w_c[kRotated ? 1 : 7]);
  const float w8 = common::cuda::Cast<float>(w_c[kRotated ? 0 : 8]);
  const float bias_v = (!kRotated && bias != nullptr)
                           ? common::cuda::Cast<float>(bias[ch])
                           : 0.0f;

  float acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc[j] = bias_v;
  }

  // Top row: 10 SMEM reads for 8 outputs.
  const float *sx_top = sx + row * kPadW + col;
  float rbuf[10];
#pragma unroll
  for (int j = 0; j < 10; ++j) {
    rbuf[j] = sx_top[j];
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc[j] = fmaf(rbuf[j], w0, acc[j]);
    acc[j] = fmaf(rbuf[j + 1], w1, acc[j]);
    acc[j] = fmaf(rbuf[j + 2], w2, acc[j]);
  }

  // Middle row: reuse `mid_vals[0..7]` in registers + only 2 SMEM reads!
  const float mid_left = sx_mid[-1];
  const float mid_right = sx_mid[8];
  acc[0] = fmaf(mid_left, w3, acc[0]);
  acc[0] = fmaf(mid_vals[0], w4, acc[0]);
  acc[0] = fmaf(mid_vals[1], w5, acc[0]);
#pragma unroll
  for (int j = 1; j < 7; ++j) {
    acc[j] = fmaf(mid_vals[j - 1], w3, acc[j]);
    acc[j] = fmaf(mid_vals[j], w4, acc[j]);
    acc[j] = fmaf(mid_vals[j + 1], w5, acc[j]);
  }
  acc[7] = fmaf(mid_vals[6], w3, acc[7]);
  acc[7] = fmaf(mid_vals[7], w4, acc[7]);
  acc[7] = fmaf(mid_right, w5, acc[7]);

  // Bottom row: 10 SMEM reads for 8 outputs.
  const float *sx_bot = sx + (row + 2) * kPadW + col;
#pragma unroll
  for (int j = 0; j < 10; ++j) {
    rbuf[j] = sx_bot[j];
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc[j] = fmaf(rbuf[j], w6, acc[j]);
    acc[j] = fmaf(rbuf[j + 1], w7, acc[j]);
    acc[j] = fmaf(rbuf[j + 2], w8, acc[j]);
  }

  T *y_ptr = y + (plane * kDim + row) * kDim + col;
  DwStoreRow8<T>(y_ptr, acc);
}

// Zero-SMEM warp-shuffle vectorized 3x3 stride=1 pad=1 Depthwise BackwardWeight
// Stage 1 for exact 8x8 (32 concurrent samples/CTA) and 4x4 (64 concurrent
// samples/CTA). Eliminates all SMEM traffic and barriers in the sample loop.
template <typename T, int kDim>
__global__ void Depthwise3x3BwdWeightSubWarpVecStage1Kernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    float *__restrict__ partial, T *__restrict__ dw, int64_t n, int64_t c) {
  static_assert(kDim == 4 || kDim == 8, "kDim must be 4 or 8");
  constexpr int kNumWarps = kBlockSize / 32;
  constexpr int kSamplesPerBlock = kBlockSize / kDim;

  const int64_t ch = blockIdx.x;
  const int bx = blockIdx.y;
  const int n_blocks = gridDim.y;

  const int64_t n_start = (n * bx) / n_blocks;
  const int64_t n_end = (n * (bx + 1)) / n_blocks;
  const int64_t n_cnt = n_end - n_start;
  const int64_t n_iters = (n_cnt + kSamplesPerBlock - 1) / kSamplesPerBlock;

  const int sample_in_block = threadIdx.x / kDim;
  const int row = threadIdx.x & (kDim - 1);

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int64_t iter = 0; iter < n_iters; ++iter) {
    const int64_t ni = n_start + iter * kSamplesPerBlock + sample_in_block;
    const bool valid = (ni < n_end);
    float x_cur[kDim];
    float dy_cur[kDim];
    if (valid) {
      const int64_t off = ((ni * c + ch) * kDim + row) * kDim;
      if constexpr (kDim == 8) {
        DwLoadRow8<T>(x + off, x_cur);
        DwLoadRow8<T>(dy + off, dy_cur);
      } else {
        DwLoadRow4<T>(x + off, x_cur);
        DwLoadRow4<T>(dy + off, dy_cur);
      }
    } else {
#pragma unroll
      for (int j = 0; j < kDim; ++j) {
        x_cur[j] = 0.0f;
        dy_cur[j] = 0.0f;
      }
    }

    float x_nbr[kDim];
#pragma unroll
    for (int j = 0; j < kDim; ++j) {
      const float up = __shfl_up_sync(0xffffffffU, x_cur[j], 1, kDim);
      x_nbr[j] = (row > 0) ? up : 0.0f;
    }
    DwAccumRowCorr<kDim>(dy_cur, x_nbr, acc[0], acc[1], acc[2]);
    DwAccumRowCorr<kDim>(dy_cur, x_cur, acc[3], acc[4], acc[5]);

#pragma unroll
    for (int j = 0; j < kDim; ++j) {
      const float dn = __shfl_down_sync(0xffffffffU, x_cur[j], 1, kDim);
      x_nbr[j] = (row < kDim - 1) ? dn : 0.0f;
    }
    DwAccumRowCorr<kDim>(dy_cur, x_nbr, acc[6], acc[7], acc[8]);
  }

  __shared__ float s_acc[kNumWarps][9];
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = acc[k];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    if (lane == 0) {
      s_acc[warp_id][k] = v;
    }
  }
  __syncthreads();

  if (threadIdx.x < 9) {
    const int k = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int w_id = 0; w_id < kNumWarps; ++w_id) {
      sum += s_acc[w_id][k];
    }
    if (n_blocks == 1) {
      dw[ch * 9 + k] = common::cuda::Cast<T>(sum);
    } else {
      partial[(ch * n_blocks + bx) * 9 + k] = sum;
    }
  }
}

// Vectorized 128-bit SMEM-cached 3x3 Depthwise BackwardWeight Stage 1 for exact
// 32x32 (128 threads/CTA, 0 bank conflicts via kPadW=35) and 16x16 (256
// threads/CTA = 8 warps processing 8 samples concurrently via __syncwarp).
// Supports both STRIDE=1 and STRIDE=2 with pad=1.
template <typename T, int kDim, int STRIDE>
__global__ void Depthwise3x3BwdWeightPlaneVecStage1Kernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    float *__restrict__ partial, T *__restrict__ dw, int64_t n, int64_t c) {
  static_assert(kDim == 16 || kDim == 32, "kDim must be 16 or 32");
  static_assert(STRIDE == 1 || STRIDE == 2, "STRIDE must be 1 or 2");
  constexpr int kOutDim = kDim / STRIDE;
  constexpr int kPadH = kDim + 2;
  constexpr int kPadW = (kDim == 32) ? 35 : 19;
  constexpr int kThreads = (kDim == 32) ? 128 : 256;
  constexpr int kNumWarps = kThreads / 32;

  const int64_t ch = blockIdx.x;
  const int bx = blockIdx.y;
  const int n_blocks = gridDim.y;

  const int64_t n_start = (n * bx) / n_blocks;
  const int64_t n_end = (n * (bx + 1)) / n_blocks;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (kDim == 32) {
    __shared__ float sx[kPadH * kPadW];
    const int row = tid >> 2;        // 0..31
    const int col = (tid & 3) << 3;  // 0, 8, 16, 24

    if (tid < kPadW) {
      sx[tid] = 0.0f;
      sx[(kPadH - 1) * kPadW + tid] = 0.0f;
    }
    if (tid < kPadH) {
      sx[tid * kPadW] = 0.0f;
      sx[tid * kPadW + (kDim + 1)] = 0.0f;
    }
    __syncthreads();

    for (int64_t ni = n_start; ni < n_end; ++ni) {
      const int64_t plane = ni * c + ch;
      float x_vals[8];
      DwLoadRow8<T>(x + (plane * kDim + row) * kDim + col, x_vals);
      float *sx_mid = sx + (row + 1) * kPadW + col + 1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sx_mid[j] = x_vals[j];
      }
      __syncthreads();

      if constexpr (STRIDE == 1) {
        float dy_vals[8];
        DwLoadRow8<T>(dy + (plane * kDim + row) * kDim + col, dy_vals);

        const float *sx_top = sx + row * kPadW + col;
        float rbuf[10];
#pragma unroll
        for (int j = 0; j < 10; ++j) {
          rbuf[j] = sx_top[j];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[0] = fmaf(dy_vals[j], rbuf[j], acc[0]);
          acc[1] = fmaf(dy_vals[j], rbuf[j + 1], acc[1]);
          acc[2] = fmaf(dy_vals[j], rbuf[j + 2], acc[2]);
        }

        const float mid_left = sx_mid[-1];
        const float mid_right = sx_mid[8];
        acc[3] = fmaf(dy_vals[0], mid_left, acc[3]);
        acc[4] = fmaf(dy_vals[0], x_vals[0], acc[4]);
        acc[5] = fmaf(dy_vals[0], x_vals[1], acc[5]);
#pragma unroll
        for (int j = 1; j < 7; ++j) {
          acc[3] = fmaf(dy_vals[j], x_vals[j - 1], acc[3]);
          acc[4] = fmaf(dy_vals[j], x_vals[j], acc[4]);
          acc[5] = fmaf(dy_vals[j], x_vals[j + 1], acc[5]);
        }
        acc[3] = fmaf(dy_vals[7], x_vals[6], acc[3]);
        acc[4] = fmaf(dy_vals[7], x_vals[7], acc[4]);
        acc[5] = fmaf(dy_vals[7], mid_right, acc[5]);

        const float *sx_bot = sx + (row + 2) * kPadW + col;
#pragma unroll
        for (int j = 0; j < 10; ++j) {
          rbuf[j] = sx_bot[j];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[6] = fmaf(dy_vals[j], rbuf[j], acc[6]);
          acc[7] = fmaf(dy_vals[j], rbuf[j + 1], acc[7]);
          acc[8] = fmaf(dy_vals[j], rbuf[j + 2], acc[8]);
        }
      } else {
        // 32x32 -> 16x16 stride=2: 64 chunks of 4 output pixels (tid < 64).
        if (tid < 64) {
          const int oh = tid >> 2;        // 0..15
          const int ow = (tid & 3) << 2;  // 0, 4, 8, 12
          float dy_vals[4];
          DwLoadRow4<T>(dy + (plane * kOutDim + oh) * kOutDim + ow, dy_vals);
#pragma unroll
          for (int kh = 0; kh < 3; ++kh) {
            const float *sx_r = sx + (oh * 2 + kh) * kPadW + ow * 2;
            float xr[9];
#pragma unroll
            for (int m = 0; m < 9; ++m) {
              xr[m] = sx_r[m];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              acc[kh * 3 + 0] =
                  fmaf(dy_vals[j], xr[2 * j + 0], acc[kh * 3 + 0]);
              acc[kh * 3 + 1] =
                  fmaf(dy_vals[j], xr[2 * j + 1], acc[kh * 3 + 1]);
              acc[kh * 3 + 2] =
                  fmaf(dy_vals[j], xr[2 * j + 2], acc[kh * 3 + 2]);
            }
          }
        }
      }
      __syncthreads();
    }
  } else {
    // kDim == 16: 8 warps process 8 samples concurrently with zero
    // __syncthreads inside the sample loop.
    __shared__ float sx_all[kNumWarps][kPadH * kPadW];
    float *sx = sx_all[warp_id];
    const int row = lane >> 1;        // 0..15
    const int col = (lane & 1) << 3;  // 0, 8

    if (lane < kPadW) {
      sx[lane] = 0.0f;
      sx[(kPadH - 1) * kPadW + lane] = 0.0f;
    }
    if (lane < kPadH) {
      sx[lane * kPadW] = 0.0f;
      sx[lane * kPadW + (kDim + 1)] = 0.0f;
    }
    __syncwarp();

    for (int64_t ni = n_start + warp_id; ni < n_end; ni += kNumWarps) {
      const int64_t plane = ni * c + ch;
      float x_vals[8];
      DwLoadRow8<T>(x + (plane * kDim + row) * kDim + col, x_vals);
      float *sx_mid = sx + (row + 1) * kPadW + col + 1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sx_mid[j] = x_vals[j];
      }
      __syncwarp();

      if constexpr (STRIDE == 1) {
        float dy_vals[8];
        DwLoadRow8<T>(dy + (plane * kDim + row) * kDim + col, dy_vals);

        const float *sx_top = sx + row * kPadW + col;
        float rbuf[10];
#pragma unroll
        for (int j = 0; j < 10; ++j) {
          rbuf[j] = sx_top[j];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[0] = fmaf(dy_vals[j], rbuf[j], acc[0]);
          acc[1] = fmaf(dy_vals[j], rbuf[j + 1], acc[1]);
          acc[2] = fmaf(dy_vals[j], rbuf[j + 2], acc[2]);
        }

        const float mid_left = sx_mid[-1];
        const float mid_right = sx_mid[8];
        acc[3] = fmaf(dy_vals[0], mid_left, acc[3]);
        acc[4] = fmaf(dy_vals[0], x_vals[0], acc[4]);
        acc[5] = fmaf(dy_vals[0], x_vals[1], acc[5]);
#pragma unroll
        for (int j = 1; j < 7; ++j) {
          acc[3] = fmaf(dy_vals[j], x_vals[j - 1], acc[3]);
          acc[4] = fmaf(dy_vals[j], x_vals[j], acc[4]);
          acc[5] = fmaf(dy_vals[j], x_vals[j + 1], acc[5]);
        }
        acc[3] = fmaf(dy_vals[7], x_vals[6], acc[3]);
        acc[4] = fmaf(dy_vals[7], x_vals[7], acc[4]);
        acc[5] = fmaf(dy_vals[7], mid_right, acc[5]);

        const float *sx_bot = sx + (row + 2) * kPadW + col;
#pragma unroll
        for (int j = 0; j < 10; ++j) {
          rbuf[j] = sx_bot[j];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[6] = fmaf(dy_vals[j], rbuf[j], acc[6]);
          acc[7] = fmaf(dy_vals[j], rbuf[j + 1], acc[7]);
          acc[8] = fmaf(dy_vals[j], rbuf[j + 2], acc[8]);
        }
      } else {
        // 16x16 -> 8x8 stride=2: 16 chunks of 4 output pixels (lane < 16).
        if (lane < 16) {
          const int oh = lane >> 1;        // 0..7
          const int ow = (lane & 1) << 2;  // 0, 4
          float dy_vals[4];
          DwLoadRow4<T>(dy + (plane * kOutDim + oh) * kOutDim + ow, dy_vals);
#pragma unroll
          for (int kh = 0; kh < 3; ++kh) {
            const float *sx_r = sx + (oh * 2 + kh) * kPadW + ow * 2;
            float xr[9];
#pragma unroll
            for (int m = 0; m < 9; ++m) {
              xr[m] = sx_r[m];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              acc[kh * 3 + 0] =
                  fmaf(dy_vals[j], xr[2 * j + 0], acc[kh * 3 + 0]);
              acc[kh * 3 + 1] =
                  fmaf(dy_vals[j], xr[2 * j + 1], acc[kh * 3 + 1]);
              acc[kh * 3 + 2] =
                  fmaf(dy_vals[j], xr[2 * j + 2], acc[kh * 3 + 2]);
            }
          }
        }
      }
      __syncwarp();
    }
  }

  __shared__ float s_acc[kNumWarps][9];
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = acc[k];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    if (lane == 0) {
      s_acc[warp_id][k] = v;
    }
  }
  __syncthreads();

  if (tid < 9) {
    float sum = 0.0f;
#pragma unroll
    for (int w_id = 0; w_id < kNumWarps; ++w_id) {
      sum += s_acc[w_id][tid];
    }
    if (n_blocks == 1) {
      dw[ch * 9 + tid] = common::cuda::Cast<T>(sum);
    } else {
      partial[(ch * n_blocks + bx) * 9 + tid] = sum;
    }
  }
}

// Full-plane 3x3 stride=1 depthwise kernel for 16<=h,w<=32 (e.g., 32x32,
// 16x16). Processes an entire plane in 1 CTA (4x fewer CTAs on 32x32, zero
// inter-tile halo redundancy, zero branches in 9-FMA stencil, weights in
// registers).
template <typename T, bool kRotated>
__global__ void Depthwise3x3Plane32Kernel(
    const T *__restrict__ x, const T *__restrict__ w,
    const T *__restrict__ bias, T *__restrict__ y, int64_t c, int64_t h_in,
    int64_t w_in, ConvFastDivMod w_in_dm, ConvFastDivMod c_dm) {
  __shared__ float sx[34 * 34];

  const int64_t plane = blockIdx.x;
  int64_t ch = 0;
  if (plane < (1LL << 31)) {
    uint32_t dummy_n = 0;
    uint32_t r_ch = 0;
    c_dm.DivMod(static_cast<uint32_t>(plane), dummy_n, r_ch);
    ch = r_ch;
  } else {
    ch = plane % c;
  }

  const int p_h = static_cast<int>(h_in) + 2;
  const int p_w = static_cast<int>(w_in) + 2;
  const int in_hw = static_cast<int>(h_in * w_in);
  const int tid = threadIdx.x;

  if (tid < p_w) {
    sx[tid] = 0.0f;
    sx[(p_h - 1) * p_w + tid] = 0.0f;
  }
  if (tid < p_h) {
    sx[tid * p_w] = 0.0f;
    sx[tid * p_w + (p_w - 1)] = 0.0f;
  }

  const T *x_p = x + plane * in_hw;
  for (int pos = tid; pos < in_hw; pos += kBlockSize) {
    uint32_t ih_u = 0;
    uint32_t iw_u = 0;
    w_in_dm.DivMod(static_cast<uint32_t>(pos), ih_u, iw_u);
    sx[(static_cast<int>(ih_u) + 1) * p_w + (static_cast<int>(iw_u) + 1)] =
        common::cuda::Cast<float>(x_p[pos]);
  }
  __syncthreads();

  const T *w_c = w + ch * 9;
  const float w0 = common::cuda::Cast<float>(w_c[kRotated ? 8 : 0]);
  const float w1 = common::cuda::Cast<float>(w_c[kRotated ? 7 : 1]);
  const float w2 = common::cuda::Cast<float>(w_c[kRotated ? 6 : 2]);
  const float w3 = common::cuda::Cast<float>(w_c[kRotated ? 5 : 3]);
  const float w4 = common::cuda::Cast<float>(w_c[kRotated ? 4 : 4]);
  const float w5 = common::cuda::Cast<float>(w_c[kRotated ? 3 : 5]);
  const float w6 = common::cuda::Cast<float>(w_c[kRotated ? 2 : 6]);
  const float w7 = common::cuda::Cast<float>(w_c[kRotated ? 1 : 7]);
  const float w8 = common::cuda::Cast<float>(w_c[kRotated ? 0 : 8]);
  const float bias_v = (!kRotated && bias != nullptr)
                           ? common::cuda::Cast<float>(bias[ch])
                           : 0.0f;

  T *y_p = y + plane * in_hw;
  for (int pos = tid; pos < in_hw; pos += kBlockSize) {
    uint32_t oh_u = 0;
    uint32_t ow_u = 0;
    w_in_dm.DivMod(static_cast<uint32_t>(pos), oh_u, ow_u);
    const int base = static_cast<int>(oh_u) * p_w + static_cast<int>(ow_u);
    float acc = bias_v;
    acc = fmaf(sx[base + 0], w0, acc);
    acc = fmaf(sx[base + 1], w1, acc);
    acc = fmaf(sx[base + 2], w2, acc);
    acc = fmaf(sx[base + p_w + 0], w3, acc);
    acc = fmaf(sx[base + p_w + 1], w4, acc);
    acc = fmaf(sx[base + p_w + 2], w5, acc);
    acc = fmaf(sx[base + 2 * p_w + 0], w6, acc);
    acc = fmaf(sx[base + 2 * p_w + 1], w7, acc);
    acc = fmaf(sx[base + 2 * p_w + 2], w8, acc);
    y_p[pos] = common::cuda::Cast<T>(acc);
  }
}

// Warp-per-plane 3x3 stride=1 depthwise kernel for small spatial planes
// (h_in <= 8 && w_in <= 8, e.g., 8x8 and 4x4). 8 warps/CTA, zero __syncthreads,
// 1x coalesced global load into per-warp smem, zero branches in 9-FMA stencil.
template <typename T, bool kRotated>
__global__ void Depthwise3x3WarpSmallKernel(
    const T *__restrict__ x, const T *__restrict__ w,
    const T *__restrict__ bias, T *__restrict__ y, int64_t total_planes,
    int64_t c, int64_t h_in, int64_t w_in, ConvFastDivMod w_in_dm,
    ConvFastDivMod c_dm) {
  constexpr int kNumWarps = kBlockSize / 32;
  __shared__ float sx_all[kNumWarps][100];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t plane = static_cast<int64_t>(blockIdx.x) * kNumWarps + warp_id;
  if (plane >= total_planes) {
    return;
  }

  int64_t ch = 0;
  if (plane < (1LL << 31)) {
    uint32_t dummy_n = 0;
    uint32_t r_ch = 0;
    c_dm.DivMod(static_cast<uint32_t>(plane), dummy_n, r_ch);
    ch = r_ch;
  } else {
    ch = plane % c;
  }

  float *sx = sx_all[warp_id];
  const int p_h = static_cast<int>(h_in) + 2;
  const int p_w = static_cast<int>(w_in) + 2;
  const int in_hw = static_cast<int>(h_in * w_in);

  if (lane < p_w) {
    sx[lane] = 0.0f;
    sx[(p_h - 1) * p_w + lane] = 0.0f;
  }
  if (lane < p_h) {
    sx[lane * p_w] = 0.0f;
    sx[lane * p_w + (p_w - 1)] = 0.0f;
  }

  const T *x_p = x + plane * in_hw;
  for (int pos = lane; pos < in_hw; pos += 32) {
    uint32_t ih_u = 0;
    uint32_t iw_u = 0;
    w_in_dm.DivMod(static_cast<uint32_t>(pos), ih_u, iw_u);
    sx[(static_cast<int>(ih_u) + 1) * p_w + (static_cast<int>(iw_u) + 1)] =
        common::cuda::Cast<float>(x_p[pos]);
  }
  __syncwarp();

  const T *w_c = w + ch * 9;
  const float w0 = common::cuda::Cast<float>(w_c[kRotated ? 8 : 0]);
  const float w1 = common::cuda::Cast<float>(w_c[kRotated ? 7 : 1]);
  const float w2 = common::cuda::Cast<float>(w_c[kRotated ? 6 : 2]);
  const float w3 = common::cuda::Cast<float>(w_c[kRotated ? 5 : 3]);
  const float w4 = common::cuda::Cast<float>(w_c[kRotated ? 4 : 4]);
  const float w5 = common::cuda::Cast<float>(w_c[kRotated ? 3 : 5]);
  const float w6 = common::cuda::Cast<float>(w_c[kRotated ? 2 : 6]);
  const float w7 = common::cuda::Cast<float>(w_c[kRotated ? 1 : 7]);
  const float w8 = common::cuda::Cast<float>(w_c[kRotated ? 0 : 8]);
  const float bias_v = (!kRotated && bias != nullptr)
                           ? common::cuda::Cast<float>(bias[ch])
                           : 0.0f;

  T *y_p = y + plane * in_hw;
  for (int pos = lane; pos < in_hw; pos += 32) {
    uint32_t oh_u = 0;
    uint32_t ow_u = 0;
    w_in_dm.DivMod(static_cast<uint32_t>(pos), oh_u, ow_u);
    const int base = static_cast<int>(oh_u) * p_w + static_cast<int>(ow_u);
    float acc = bias_v;
    acc = fmaf(sx[base + 0], w0, acc);
    acc = fmaf(sx[base + 1], w1, acc);
    acc = fmaf(sx[base + 2], w2, acc);
    acc = fmaf(sx[base + p_w + 0], w3, acc);
    acc = fmaf(sx[base + p_w + 1], w4, acc);
    acc = fmaf(sx[base + p_w + 2], w5, acc);
    acc = fmaf(sx[base + 2 * p_w + 0], w6, acc);
    acc = fmaf(sx[base + 2 * p_w + 1], w7, acc);
    acc = fmaf(sx[base + 2 * p_w + 2], w8, acc);
    y_p[pos] = common::cuda::Cast<T>(acc);
  }
}

// Shared-memory 16x16 tiled 3x3 depthwise forward (and rotated stride=1 bwd
// input). Grid: (n * c, tiles_h * tiles_w), Block: (16, 16).
template <typename T, int STRIDE, bool kRotated>
__global__ void Depthwise3x3TileKernel(
    const T *__restrict__ x, const T *__restrict__ w,
    const T *__restrict__ bias, T *__restrict__ y, int64_t c, int64_t h_in,
    int64_t w_in, int64_t h_out, int64_t w_out, int tiles_w) {
  constexpr int kTile = 16;
  constexpr int kInDim = (kTile - 1) * STRIDE + 3;  // 18 (s=1) or 33 (s=2)
  __shared__ float smem[kInDim * kInDim];
  __shared__ float sw[9];

  const int64_t plane = blockIdx.x;
  const int64_t ch = plane % c;
  const int tile_y = static_cast<int>(blockIdx.y) / tiles_w;
  const int tile_x = static_cast<int>(blockIdx.y) - tile_y * tiles_w;

  const int oh0 = tile_y * kTile;
  const int ow0 = tile_x * kTile;
  const int ih0 = oh0 * STRIDE - 1;
  const int iw0 = ow0 * STRIDE - 1;
  const int tid = threadIdx.y * kTile + threadIdx.x;

  if (tid < 9) {
    const int w_off = kRotated ? (8 - tid) : tid;
    sw[tid] = common::cuda::Cast<float>(w[ch * 9 + w_off]);
  }

  const T *x_p = x + plane * (h_in * w_in);
  for (int idx = tid; idx < kInDim * kInDim; idx += kTile * kTile) {
    const int sy = idx / kInDim;
    const int sx = idx - sy * kInDim;
    const int ih = ih0 + sy;
    const int iw = iw0 + sx;
    smem[idx] = (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in)
                    ? common::cuda::Cast<float>(x_p[ih * w_in + iw])
                    : 0.0f;
  }
  __syncthreads();

  const int oh = oh0 + threadIdx.y;
  const int ow = ow0 + threadIdx.x;
  if (oh < h_out && ow < w_out) {
    const int sy = threadIdx.y * STRIDE;
    const int sx = threadIdx.x * STRIDE;
    float acc = (!kRotated && bias != nullptr)
                    ? common::cuda::Cast<float>(bias[ch])
                    : 0.0f;
    acc = fmaf(smem[(sy + 0) * kInDim + (sx + 0)], sw[0], acc);
    acc = fmaf(smem[(sy + 0) * kInDim + (sx + 1)], sw[1], acc);
    acc = fmaf(smem[(sy + 0) * kInDim + (sx + 2)], sw[2], acc);
    acc = fmaf(smem[(sy + 1) * kInDim + (sx + 0)], sw[3], acc);
    acc = fmaf(smem[(sy + 1) * kInDim + (sx + 1)], sw[4], acc);
    acc = fmaf(smem[(sy + 1) * kInDim + (sx + 2)], sw[5], acc);
    acc = fmaf(smem[(sy + 2) * kInDim + (sx + 0)], sw[6], acc);
    acc = fmaf(smem[(sy + 2) * kInDim + (sx + 1)], sw[7], acc);
    acc = fmaf(smem[(sy + 2) * kInDim + (sx + 2)], sw[8], acc);
    y[(plane * h_out + oh) * w_out + ow] = common::cuda::Cast<T>(acc);
  }
}

// Fast unrolled 3x3 depthwise forward / rotated stride=1 bwd input for small
// spatial planes (h_out < 16 or w_out < 16, e.g., 8x8 and 4x4) with FastDivMod.
template <typename T, int STRIDE, bool kRotated>
__global__ void Depthwise3x3SmallKernel(
    const T *__restrict__ x, const T *__restrict__ w,
    const T *__restrict__ bias, T *__restrict__ y, int64_t total, int64_t c,
    int64_t h_in, int64_t w_in, int64_t h_out, int64_t w_out,
    ConvFastDivMod w_out_dm, ConvFastDivMod h_out_dm, ConvFastDivMod c_dm) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  int64_t plane = 0;
  int64_t oh = 0;
  int64_t ow = 0;
  int64_t ch = 0;
  if (total < (1LL << 31)) {
    uint32_t tmp1 = 0;
    uint32_t r_ow = 0;
    uint32_t tmp2 = 0;
    uint32_t r_oh = 0;
    uint32_t dummy_n = 0;
    uint32_t r_ch = 0;
    w_out_dm.DivMod(static_cast<uint32_t>(idx), tmp1, r_ow);
    h_out_dm.DivMod(tmp1, tmp2, r_oh);
    c_dm.DivMod(tmp2, dummy_n, r_ch);
    plane = tmp2;
    oh = r_oh;
    ow = r_ow;
    ch = r_ch;
  } else {
    ow = idx % w_out;
    const int64_t tmp1 = idx / w_out;
    oh = tmp1 % h_out;
    plane = tmp1 / h_out;
    ch = plane % c;
  }

  const T *x_p = x + plane * (h_in * w_in);
  const T *w_c = w + ch * 9;
  float acc = (!kRotated && bias != nullptr)
                  ? common::cuda::Cast<float>(bias[ch])
                  : 0.0f;
  const int64_t ih0 = oh * STRIDE - 1;
  const int64_t iw0 = ow * STRIDE - 1;
#pragma unroll
  for (int kh = 0; kh < 3; ++kh) {
    const int64_t ih = ih0 + kh;
    if (ih >= 0 && ih < h_in) {
      const T *x_row = x_p + ih * w_in;
#pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        const int64_t iw = iw0 + kw;
        if (iw >= 0 && iw < w_in) {
          const int w_idx = kRotated ? (8 - (kh * 3 + kw)) : (kh * 3 + kw);
          acc = fmaf(common::cuda::Cast<float>(x_row[iw]),
                     common::cuda::Cast<float>(w_c[w_idx]), acc);
        }
      }
    }
  }
  y[idx] = common::cuda::Cast<T>(acc);
}

// Coalesced 2D reduction across batch dimension for zero-copy strided-batched
// 1x1 Conv2dBackwardWeight: partial [n, w_elems] FP32 -> dw [w_elems] T.
// Grid: ceil(w_elems / 32), Block: (32, 8).
template <typename T>
__global__ void ReduceBatchedWeightGradKernel(const float *__restrict__ partial,
                                              T *__restrict__ dw, int64_t n,
                                              int64_t w_elems) {
  __shared__ float s_buf[8][32];
  const int64_t col = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;
  float acc = 0.0f;
  if (col < w_elems) {
    for (int64_t b = threadIdx.y; b < n; b += 8) {
      acc += partial[b * w_elems + col];
    }
  }
  s_buf[threadIdx.y][threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.y == 0 && col < w_elems) {
    float sum = s_buf[0][threadIdx.x] + s_buf[1][threadIdx.x] +
                s_buf[2][threadIdx.x] + s_buf[3][threadIdx.x] +
                s_buf[4][threadIdx.x] + s_buf[5][threadIdx.x] +
                s_buf[6][threadIdx.x] + s_buf[7][threadIdx.x];
    dw[col] = common::cuda::Cast<T>(sum);
  }
}

// SMEM-cached 3x3 depthwise stride=2, pad=1 backward input kernel for
// 16 < max(h_in, w_in) <= 32 (e.g., 32x32 -> 16x16). Loads dy once into
// 0-padded shared memory sdy[18*18] and w[0..8] into registers (zero global
// re-reads of dy, zero bounds checks in the 4 parity branches).
template <typename T>
__global__ void Depthwise3x3BwdInputStride2Plane32Kernel(
    const T *__restrict__ dy, const T *__restrict__ w, T *__restrict__ dx,
    int64_t c, int64_t h_in, int64_t w_in, int64_t h_out, int64_t w_out,
    ConvFastDivMod w_in_dm, ConvFastDivMod w_out_dm, ConvFastDivMod c_dm) {
  __shared__ float sdy[18 * 18];

  const int64_t plane = blockIdx.x;
  int64_t ch = 0;
  if (plane < (1LL << 31)) {
    uint32_t dummy_n = 0;
    uint32_t r_ch = 0;
    c_dm.DivMod(static_cast<uint32_t>(plane), dummy_n, r_ch);
    ch = r_ch;
  } else {
    ch = plane % c;
  }

  const int ph = static_cast<int>(h_out) + 2;
  const int pw = static_cast<int>(w_out) + 2;
  const int out_hw = static_cast<int>(h_out * w_out);
  const int in_hw = static_cast<int>(h_in * w_in);
  const int tid = threadIdx.x;

  if (tid < pw) {
    sdy[tid] = 0.0f;
    sdy[(ph - 1) * pw + tid] = 0.0f;
  }
  if (tid < ph) {
    sdy[tid * pw] = 0.0f;
    sdy[tid * pw + (pw - 1)] = 0.0f;
  }

  const T *dy_p = dy + plane * out_hw;
  for (int pos = tid; pos < out_hw; pos += kBlockSize) {
    uint32_t oh_u = 0;
    uint32_t ow_u = 0;
    w_out_dm.DivMod(static_cast<uint32_t>(pos), oh_u, ow_u);
    sdy[(static_cast<int>(oh_u) + 1) * pw + (static_cast<int>(ow_u) + 1)] =
        common::cuda::Cast<float>(dy_p[pos]);
  }
  __syncthreads();

  const T *w_c = w + ch * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  T *dx_p = dx + plane * in_hw;
  for (int pos = tid; pos < in_hw; pos += kBlockSize) {
    uint32_t ih_u = 0;
    uint32_t iw_u = 0;
    w_in_dm.DivMod(static_cast<uint32_t>(pos), ih_u, iw_u);
    const int ih = static_cast<int>(ih_u);
    const int iw = static_cast<int>(iw_u);
    float acc = 0.0f;
    if ((ih & 1) == 0) {
      const int r = (ih >> 1) + 1;
      if ((iw & 1) == 0) {
        const int col = (iw >> 1) + 1;
        acc = sdy[r * pw + col] * w4;
      } else {
        const int c2 = ((iw - 1) >> 1) + 1;
        const int c0 = ((iw + 1) >> 1) + 1;
        acc = fmaf(sdy[r * pw + c2], w5, sdy[r * pw + c0] * w3);
      }
    } else {
      const int r2 = ((ih - 1) >> 1) + 1;
      const int r0 = ((ih + 1) >> 1) + 1;
      if ((iw & 1) == 0) {
        const int col = (iw >> 1) + 1;
        acc = fmaf(sdy[r2 * pw + col], w7, sdy[r0 * pw + col] * w1);
      } else {
        const int c2 = ((iw - 1) >> 1) + 1;
        const int c0 = ((iw + 1) >> 1) + 1;
        acc = sdy[r2 * pw + c2] * w8;
        acc = fmaf(sdy[r2 * pw + c0], w6, acc);
        acc = fmaf(sdy[r0 * pw + c2], w2, acc);
        acc = fmaf(sdy[r0 * pw + c0], w0, acc);
      }
    }
    dx_p[pos] = common::cuda::Cast<T>(acc);
  }
}

// Warp-per-plane SMEM-cached 3x3 depthwise stride=2, pad=1 backward input
// kernel for small input planes (h_in <= 16 && w_in <= 16, h_out,w_out <= 8).
template <typename T>
__global__ void Depthwise3x3BwdInputStride2WarpSmallKernel(
    const T *__restrict__ dy, const T *__restrict__ w, T *__restrict__ dx,
    int64_t total_planes, int64_t c, int64_t h_in, int64_t w_in, int64_t h_out,
    int64_t w_out, ConvFastDivMod w_in_dm, ConvFastDivMod w_out_dm,
    ConvFastDivMod c_dm) {
  constexpr int kNumWarps = kBlockSize / 32;
  __shared__ float sdy_all[kNumWarps][100];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t plane = static_cast<int64_t>(blockIdx.x) * kNumWarps + warp_id;
  if (plane >= total_planes) {
    return;
  }

  int64_t ch = 0;
  if (plane < (1LL << 31)) {
    uint32_t dummy_n = 0;
    uint32_t r_ch = 0;
    c_dm.DivMod(static_cast<uint32_t>(plane), dummy_n, r_ch);
    ch = r_ch;
  } else {
    ch = plane % c;
  }

  float *sdy = sdy_all[warp_id];
  const int ph = static_cast<int>(h_out) + 2;
  const int pw = static_cast<int>(w_out) + 2;
  const int out_hw = static_cast<int>(h_out * w_out);
  const int in_hw = static_cast<int>(h_in * w_in);

  if (lane < pw) {
    sdy[lane] = 0.0f;
    sdy[(ph - 1) * pw + lane] = 0.0f;
  }
  if (lane < ph) {
    sdy[lane * pw] = 0.0f;
    sdy[lane * pw + (pw - 1)] = 0.0f;
  }

  const T *dy_p = dy + plane * out_hw;
  for (int pos = lane; pos < out_hw; pos += 32) {
    uint32_t oh_u = 0;
    uint32_t ow_u = 0;
    w_out_dm.DivMod(static_cast<uint32_t>(pos), oh_u, ow_u);
    sdy[(static_cast<int>(oh_u) + 1) * pw + (static_cast<int>(ow_u) + 1)] =
        common::cuda::Cast<float>(dy_p[pos]);
  }
  __syncwarp();

  const T *w_c = w + ch * 9;
  const float w0 = common::cuda::Cast<float>(w_c[0]);
  const float w1 = common::cuda::Cast<float>(w_c[1]);
  const float w2 = common::cuda::Cast<float>(w_c[2]);
  const float w3 = common::cuda::Cast<float>(w_c[3]);
  const float w4 = common::cuda::Cast<float>(w_c[4]);
  const float w5 = common::cuda::Cast<float>(w_c[5]);
  const float w6 = common::cuda::Cast<float>(w_c[6]);
  const float w7 = common::cuda::Cast<float>(w_c[7]);
  const float w8 = common::cuda::Cast<float>(w_c[8]);

  T *dx_p = dx + plane * in_hw;
  for (int pos = lane; pos < in_hw; pos += 32) {
    uint32_t ih_u = 0;
    uint32_t iw_u = 0;
    w_in_dm.DivMod(static_cast<uint32_t>(pos), ih_u, iw_u);
    const int ih = static_cast<int>(ih_u);
    const int iw = static_cast<int>(iw_u);
    float acc = 0.0f;
    if ((ih & 1) == 0) {
      const int r = (ih >> 1) + 1;
      if ((iw & 1) == 0) {
        const int col = (iw >> 1) + 1;
        acc = sdy[r * pw + col] * w4;
      } else {
        const int c2 = ((iw - 1) >> 1) + 1;
        const int c0 = ((iw + 1) >> 1) + 1;
        acc = fmaf(sdy[r * pw + c2], w5, sdy[r * pw + c0] * w3);
      }
    } else {
      const int r2 = ((ih - 1) >> 1) + 1;
      const int r0 = ((ih + 1) >> 1) + 1;
      if ((iw & 1) == 0) {
        const int col = (iw >> 1) + 1;
        acc = fmaf(sdy[r2 * pw + col], w7, sdy[r0 * pw + col] * w1);
      } else {
        const int c2 = ((iw - 1) >> 1) + 1;
        const int c0 = ((iw + 1) >> 1) + 1;
        acc = sdy[r2 * pw + c2] * w8;
        acc = fmaf(sdy[r2 * pw + c0], w6, acc);
        acc = fmaf(sdy[r0 * pw + c2], w2, acc);
        acc = fmaf(sdy[r0 * pw + c0], w0, acc);
      }
    }
    dx_p[pos] = common::cuda::Cast<T>(acc);
  }
}

// Parity-unrolled 3x3 depthwise stride=2, pad=1 backward input kernel.
// Each input pixel touches at most 1, 2, or 4 output pixels (zero modulo ops).
template <typename T>
__global__ void Depthwise3x3BwdInputStride2Kernel(
    const T *__restrict__ dy, const T *__restrict__ w, T *__restrict__ dx,
    int64_t total, int64_t c, int64_t h_in, int64_t w_in, int64_t h_out,
    int64_t w_out, ConvFastDivMod w_in_dm, ConvFastDivMod h_in_dm,
    ConvFastDivMod c_dm) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  int64_t plane = 0;
  int64_t ih = 0;
  int64_t iw = 0;
  int64_t ch = 0;
  if (total < (1LL << 31)) {
    uint32_t tmp1 = 0;
    uint32_t r_iw = 0;
    uint32_t tmp2 = 0;
    uint32_t r_ih = 0;
    uint32_t dummy_n = 0;
    uint32_t r_ch = 0;
    w_in_dm.DivMod(static_cast<uint32_t>(idx), tmp1, r_iw);
    h_in_dm.DivMod(tmp1, tmp2, r_ih);
    c_dm.DivMod(tmp2, dummy_n, r_ch);
    plane = tmp2;
    ih = r_ih;
    iw = r_iw;
    ch = r_ch;
  } else {
    iw = idx % w_in;
    const int64_t tmp1 = idx / w_in;
    ih = tmp1 % h_in;
    plane = tmp1 / h_in;
    ch = plane % c;
  }

  const T *dy_p = dy + plane * (h_out * w_out);
  const T *w_c = w + ch * 9;
  float acc = 0.0f;

  if ((ih & 1) == 0) {
    const int64_t oh = ih >> 1;
    if (oh < h_out) {
      const T *dy_row = dy_p + oh * w_out;
      if ((iw & 1) == 0) {
        const int64_t ow = iw >> 1;
        if (ow < w_out) {
          acc = common::cuda::Cast<float>(dy_row[ow]) *
                common::cuda::Cast<float>(w_c[4]);
        }
      } else {
        const int64_t ow2 = (iw - 1) >> 1;
        if (ow2 < w_out) {
          acc = fmaf(common::cuda::Cast<float>(dy_row[ow2]),
                     common::cuda::Cast<float>(w_c[5]), acc);
        }
        const int64_t ow0 = (iw + 1) >> 1;
        if (ow0 < w_out) {
          acc = fmaf(common::cuda::Cast<float>(dy_row[ow0]),
                     common::cuda::Cast<float>(w_c[3]), acc);
        }
      }
    }
  } else {
    const int64_t oh2 = (ih - 1) >> 1;
    const int64_t oh0 = (ih + 1) >> 1;
    if ((iw & 1) == 0) {
      const int64_t ow = iw >> 1;
      if (ow < w_out) {
        if (oh2 < h_out) {
          acc = fmaf(common::cuda::Cast<float>(dy_p[oh2 * w_out + ow]),
                     common::cuda::Cast<float>(w_c[7]), acc);
        }
        if (oh0 < h_out) {
          acc = fmaf(common::cuda::Cast<float>(dy_p[oh0 * w_out + ow]),
                     common::cuda::Cast<float>(w_c[1]), acc);
        }
      }
    } else {
      const int64_t ow2 = (iw - 1) >> 1;
      const int64_t ow0 = (iw + 1) >> 1;
      if (oh2 < h_out) {
        const T *dy_row = dy_p + oh2 * w_out;
        if (ow2 < w_out) {
          acc = fmaf(common::cuda::Cast<float>(dy_row[ow2]),
                     common::cuda::Cast<float>(w_c[8]), acc);
        }
        if (ow0 < w_out) {
          acc = fmaf(common::cuda::Cast<float>(dy_row[ow0]),
                     common::cuda::Cast<float>(w_c[6]), acc);
        }
      }
      if (oh0 < h_out) {
        const T *dy_row = dy_p + oh0 * w_out;
        if (ow2 < w_out) {
          acc = fmaf(common::cuda::Cast<float>(dy_row[ow2]),
                     common::cuda::Cast<float>(w_c[2]), acc);
        }
        if (ow0 < w_out) {
          acc = fmaf(common::cuda::Cast<float>(dy_row[ow0]),
                     common::cuda::Cast<float>(w_c[0]), acc);
        }
      }
    }
  }
  dx[idx] = common::cuda::Cast<T>(acc);
}

// Shared-memory plane-cached 3x3 Depthwise BackwardWeight Stage 1 for
// h_in, w_in <= 32 (and max(h_in, w_in) > 8). Reads each x element ONCE into
// smem instead of 9x from global memory, zero branches in 9-FMA inner loop.
template <typename T, int STRIDE>
__global__ void Depthwise3x3BwdWeightSmem32Stage1Kernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    float *__restrict__ partial, T *__restrict__ dw, int64_t n, int64_t c,
    int64_t h_in, int64_t w_in, int64_t h_out, int64_t w_out,
    ConvFastDivMod w_in_dm, ConvFastDivMod w_out_dm) {
  constexpr int kNumWarps = kBlockSize / 32;
  __shared__ float sx[34 * 34];

  const int64_t ch = blockIdx.x;
  const int bx = blockIdx.y;
  const int n_blocks = gridDim.y;

  const int64_t n_start = (n * bx) / n_blocks;
  const int64_t n_end = (n * (bx + 1)) / n_blocks;
  const int in_hw = static_cast<int>(h_in * w_in);
  const int out_hw = static_cast<int>(h_out * w_out);
  const int p_h = static_cast<int>(h_in) + 2;
  const int p_w = static_cast<int>(w_in) + 2;
  const int tid = threadIdx.x;

  if (tid < p_w) {
    sx[tid] = 0.0f;
    sx[(p_h - 1) * p_w + tid] = 0.0f;
  }
  if (tid < p_h) {
    sx[tid * p_w] = 0.0f;
    sx[tid * p_w + (p_w - 1)] = 0.0f;
  }
  __syncthreads();

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int64_t ni = n_start; ni < n_end; ++ni) {
    const int64_t plane = ni * c + ch;
    const T *x_p = x + plane * in_hw;
    const T *dy_p = dy + plane * out_hw;

    for (int pos = tid; pos < in_hw; pos += kBlockSize) {
      uint32_t ih_u = 0;
      uint32_t iw_u = 0;
      w_in_dm.DivMod(static_cast<uint32_t>(pos), ih_u, iw_u);
      sx[(static_cast<int>(ih_u) + 1) * p_w + (static_cast<int>(iw_u) + 1)] =
          common::cuda::Cast<float>(x_p[pos]);
    }
    __syncthreads();

    for (int pos = tid; pos < out_hw; pos += kBlockSize) {
      uint32_t oh_u = 0;
      uint32_t ow_u = 0;
      w_out_dm.DivMod(static_cast<uint32_t>(pos), oh_u, ow_u);
      const float dy_v = common::cuda::Cast<float>(dy_p[pos]);
      const int base = static_cast<int>(oh_u) * STRIDE * p_w +
                       static_cast<int>(ow_u) * STRIDE;
      acc[0] = fmaf(dy_v, sx[base + 0], acc[0]);
      acc[1] = fmaf(dy_v, sx[base + 1], acc[1]);
      acc[2] = fmaf(dy_v, sx[base + 2], acc[2]);
      acc[3] = fmaf(dy_v, sx[base + p_w + 0], acc[3]);
      acc[4] = fmaf(dy_v, sx[base + p_w + 1], acc[4]);
      acc[5] = fmaf(dy_v, sx[base + p_w + 2], acc[5]);
      acc[6] = fmaf(dy_v, sx[base + 2 * p_w + 0], acc[6]);
      acc[7] = fmaf(dy_v, sx[base + 2 * p_w + 1], acc[7]);
      acc[8] = fmaf(dy_v, sx[base + 2 * p_w + 2], acc[8]);
    }
    __syncthreads();
  }

  __shared__ float s_acc[kNumWarps][9];
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = acc[k];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    if (lane == 0) {
      s_acc[warp_id][k] = v;
    }
  }
  __syncthreads();

  if (tid < 9) {
    float sum = 0.0f;
#pragma unroll
    for (int w_id = 0; w_id < kNumWarps; ++w_id) {
      sum += s_acc[w_id][tid];
    }
    if (n_blocks == 1) {
      dw[ch * 9 + tid] = common::cuda::Cast<T>(sum);
    } else {
      partial[(ch * n_blocks + bx) * 9 + tid] = sum;
    }
  }
}

// Warp-parallel plane-cached 3x3 Depthwise BackwardWeight Stage 1 for small
// planes (h_in <= 8 && w_in <= 8). 8 warps/CTA process 8 samples concurrently
// with zero __syncthreads inside the sample loop (only __syncwarp).
template <typename T, int STRIDE>
__global__ void Depthwise3x3BwdWeightWarpSmallStage1Kernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    float *__restrict__ partial, T *__restrict__ dw, int64_t n, int64_t c,
    int64_t h_in, int64_t w_in, int64_t h_out, int64_t w_out,
    ConvFastDivMod w_in_dm, ConvFastDivMod w_out_dm) {
  constexpr int kNumWarps = kBlockSize / 32;
  __shared__ float sx_all[kNumWarps][100];

  const int64_t ch = blockIdx.x;
  const int bx = blockIdx.y;
  const int n_blocks = gridDim.y;

  const int64_t n_start = (n * bx) / n_blocks;
  const int64_t n_end = (n * (bx + 1)) / n_blocks;
  const int in_hw = static_cast<int>(h_in * w_in);
  const int out_hw = static_cast<int>(h_out * w_out);
  const int p_h = static_cast<int>(h_in) + 2;
  const int p_w = static_cast<int>(w_in) + 2;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float *sx = sx_all[warp_id];

  if (lane < p_w) {
    sx[lane] = 0.0f;
    sx[(p_h - 1) * p_w + lane] = 0.0f;
  }
  if (lane < p_h) {
    sx[lane * p_w] = 0.0f;
    sx[lane * p_w + (p_w - 1)] = 0.0f;
  }
  __syncwarp();

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int64_t ni = n_start + warp_id; ni < n_end; ni += kNumWarps) {
    const int64_t plane = ni * c + ch;
    const T *x_p = x + plane * in_hw;
    const T *dy_p = dy + plane * out_hw;

    for (int pos = lane; pos < in_hw; pos += 32) {
      uint32_t ih_u = 0;
      uint32_t iw_u = 0;
      w_in_dm.DivMod(static_cast<uint32_t>(pos), ih_u, iw_u);
      sx[(static_cast<int>(ih_u) + 1) * p_w + (static_cast<int>(iw_u) + 1)] =
          common::cuda::Cast<float>(x_p[pos]);
    }
    __syncwarp();

    for (int pos = lane; pos < out_hw; pos += 32) {
      uint32_t oh_u = 0;
      uint32_t ow_u = 0;
      w_out_dm.DivMod(static_cast<uint32_t>(pos), oh_u, ow_u);
      const float dy_v = common::cuda::Cast<float>(dy_p[pos]);
      const int base = static_cast<int>(oh_u) * STRIDE * p_w +
                       static_cast<int>(ow_u) * STRIDE;
      acc[0] = fmaf(dy_v, sx[base + 0], acc[0]);
      acc[1] = fmaf(dy_v, sx[base + 1], acc[1]);
      acc[2] = fmaf(dy_v, sx[base + 2], acc[2]);
      acc[3] = fmaf(dy_v, sx[base + p_w + 0], acc[3]);
      acc[4] = fmaf(dy_v, sx[base + p_w + 1], acc[4]);
      acc[5] = fmaf(dy_v, sx[base + p_w + 2], acc[5]);
      acc[6] = fmaf(dy_v, sx[base + 2 * p_w + 0], acc[6]);
      acc[7] = fmaf(dy_v, sx[base + 2 * p_w + 1], acc[7]);
      acc[8] = fmaf(dy_v, sx[base + 2 * p_w + 2], acc[8]);
    }
    __syncwarp();
  }

  __shared__ float s_acc[kNumWarps][9];
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = acc[k];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    if (lane == 0) {
      s_acc[warp_id][k] = v;
    }
  }
  __syncthreads();

  if (threadIdx.x < 9) {
    const int k = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int w_id = 0; w_id < kNumWarps; ++w_id) {
      sum += s_acc[w_id][k];
    }
    if (n_blocks == 1) {
      dw[ch * 9 + k] = common::cuda::Cast<T>(sum);
    } else {
      partial[(ch * n_blocks + bx) * 9 + k] = sum;
    }
  }
}

// Single-pass Multi-CTA 9-weight 3x3 Depthwise BackwardWeight Stage 1.
// Reads each (dy, x) plane ONCE and accumulates all 9 kernel weights in
// registers. Grid: (c, n_blocks), Block: 256 (8 warps).
template <typename T, int STRIDE>
__global__ void Depthwise3x3BwdWeightStage1Kernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    float *__restrict__ partial, T *__restrict__ dw, int64_t n, int64_t c,
    int64_t h_in, int64_t w_in, int64_t h_out, int64_t w_out,
    ConvFastDivMod w_out_dm, ConvFastDivMod out_hw_dm) {
  constexpr int kNumWarps = kBlockSize / 32;
  const int64_t ch = blockIdx.x;
  const int bx = blockIdx.y;
  const int n_blocks = gridDim.y;

  const int64_t n_start = (n * bx) / n_blocks;
  const int64_t n_end = (n * (bx + 1)) / n_blocks;
  const int64_t n_cnt = n_end - n_start;
  const int64_t in_hw = h_in * w_in;
  const int64_t out_hw = h_out * w_out;

  float acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (out_hw >= 32) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int64_t ni = n_start + warp_id; ni < n_end; ni += kNumWarps) {
      const T *dy_p = dy + (ni * c + ch) * out_hw;
      const T *x_p = x + (ni * c + ch) * in_hw;
      for (int64_t pos = lane; pos < out_hw; pos += 32) {
        uint32_t oh_u = 0;
        uint32_t ow_u = 0;
        w_out_dm.DivMod(static_cast<uint32_t>(pos), oh_u, ow_u);
        const float dy_v = common::cuda::Cast<float>(dy_p[pos]);
        const int64_t ih0 = static_cast<int64_t>(oh_u) * STRIDE - 1;
        const int64_t iw0 = static_cast<int64_t>(ow_u) * STRIDE - 1;
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
          const int64_t ih = ih0 + kh;
          if (ih >= 0 && ih < h_in) {
            const T *x_row = x_p + ih * w_in;
#pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
              const int64_t iw = iw0 + kw;
              if (iw >= 0 && iw < w_in) {
                acc[kh * 3 + kw] =
                    fmaf(dy_v, common::cuda::Cast<float>(x_row[iw]),
                         acc[kh * 3 + kw]);
              }
            }
          }
        }
      }
    }
  } else {
    const int64_t total_m = n_cnt * out_hw;
    for (uint32_t idx = threadIdx.x; idx < static_cast<uint32_t>(total_m);
         idx += kBlockSize) {
      uint32_t ni_rel = 0;
      uint32_t pos = 0;
      uint32_t oh_u = 0;
      uint32_t ow_u = 0;
      out_hw_dm.DivMod(idx, ni_rel, pos);
      w_out_dm.DivMod(pos, oh_u, ow_u);
      const int64_t plane = (n_start + ni_rel) * c + ch;
      const float dy_v = common::cuda::Cast<float>(dy[plane * out_hw + pos]);
      const T *x_p = x + plane * in_hw;
      const int64_t ih0 = static_cast<int64_t>(oh_u) * STRIDE - 1;
      const int64_t iw0 = static_cast<int64_t>(ow_u) * STRIDE - 1;
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
        const int64_t ih = ih0 + kh;
        if (ih >= 0 && ih < h_in) {
          const T *x_row = x_p + ih * w_in;
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            const int64_t iw = iw0 + kw;
            if (iw >= 0 && iw < w_in) {
              acc[kh * 3 + kw] = fmaf(
                  dy_v, common::cuda::Cast<float>(x_row[iw]), acc[kh * 3 + kw]);
            }
          }
        }
      }
    }
  }

  __shared__ float s_acc[kNumWarps][9];
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = acc[k];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    if (lane == 0) {
      s_acc[warp_id][k] = v;
    }
  }
  __syncthreads();

  if (threadIdx.x < 9) {
    const int k = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int w_id = 0; w_id < kNumWarps; ++w_id) {
      sum += s_acc[w_id][k];
    }
    if (n_blocks == 1) {
      dw[ch * 9 + k] = common::cuda::Cast<T>(sum);
    } else {
      partial[(ch * n_blocks + bx) * 9 + k] = sum;
    }
  }
}

template <typename T>
__global__ void Depthwise3x3BwdWeightStage2Kernel(
    const float *__restrict__ partial, T *__restrict__ dw, int n_blocks) {
  const int64_t ch = blockIdx.x;
  const int lane = threadIdx.x;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v =
        (lane < n_blocks) ? partial[(ch * n_blocks + lane) * 9 + k] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    if (lane == 0) {
      dw[ch * 9 + k] = common::cuda::Cast<T>(v);
    }
  }
}

int ChooseDepthwiseNBlocks(int64_t n, int64_t c, int64_t out_hw) {
  if (n <= 1) {
    return 1;
  }
  const int64_t m = n * out_hw;
  if (m < 2048) {
    return 1;
  }
  const int64_t target = (512 + c - 1) / c;
  const int64_t max_by_work = m / 1024;
  const int64_t limit = std::min<int64_t>({n, 32LL, max_by_work});
  if (limit <= 1 || target <= 1) {
    return 1;
  }
  int nb = 1;
  while (nb < target && (nb * 2) <= limit) {
    nb *= 2;
  }
  return nb;
}

// -----------------------------------------------------------------------------
// Dedicated Depthwise Conv2d CUDA kernels (groups == c_in == c_out, zero
// atomics)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void DepthwiseConv2dForwardKernel(
    const T *__restrict__ x, const T *__restrict__ w,
    const T *__restrict__ bias, T *__restrict__ y, int64_t n, int64_t c,
    int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t h_out,
    int64_t w_out) {
  const int64_t out_hw = h_out * w_out;
  const int64_t total = n * c * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t ow = idx % w_out;
  const int64_t tmp1 = idx / w_out;
  const int64_t oh = tmp1 % h_out;
  const int64_t plane = tmp1 / h_out;
  const int64_t ch = plane % c;

  const T *x_p = x + plane * (h_in * w_in);
  const T *w_c = w + ch * (k_h * k_w);
  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[ch]) : 0.0f;

  for (int64_t kh = 0; kh < k_h; ++kh) {
    const int64_t ih = oh * stride_h - pad_h + kh;
    if (ih < 0 || ih >= h_in) {
      continue;
    }
    for (int64_t kw = 0; kw < k_w; ++kw) {
      const int64_t iw = ow * stride_w - pad_w + kw;
      if (iw >= 0 && iw < w_in) {
        acc += common::cuda::Cast<float>(x_p[ih * w_in + iw]) *
               common::cuda::Cast<float>(w_c[kh * k_w + kw]);
      }
    }
  }
  y[idx] = common::cuda::Cast<T>(acc);
}

template <typename T>
__global__ void DepthwiseConv2dBackwardInputKernel(
    const T *__restrict__ dy, const T *__restrict__ w, T *__restrict__ dx,
    int64_t n, int64_t c, int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
    int64_t h_out, int64_t w_out) {
  const int64_t in_hw = h_in * w_in;
  const int64_t total = n * c * in_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t iw = idx % w_in;
  const int64_t tmp1 = idx / w_in;
  const int64_t ih = tmp1 % h_in;
  const int64_t plane = tmp1 / h_in;
  const int64_t ch = plane % c;

  const T *dy_p = dy + plane * (h_out * w_out);
  const T *w_c = w + ch * (k_h * k_w);
  float acc = 0.0f;

  for (int64_t kh = 0; kh < k_h; ++kh) {
    const int64_t h_num = ih + pad_h - kh;
    if (h_num < 0 || (h_num % stride_h) != 0) {
      continue;
    }
    const int64_t oh = h_num / stride_h;
    if (oh < 0 || oh >= h_out) {
      continue;
    }
    for (int64_t kw = 0; kw < k_w; ++kw) {
      const int64_t w_num = iw + pad_w - kw;
      if (w_num < 0 || (w_num % stride_w) != 0) {
        continue;
      }
      const int64_t ow = w_num / stride_w;
      if (ow < 0 || ow >= w_out) {
        continue;
      }
      acc += common::cuda::Cast<float>(dy_p[oh * w_out + ow]) *
             common::cuda::Cast<float>(w_c[kh * k_w + kw]);
    }
  }
  dx[idx] = common::cuda::Cast<T>(acc);
}

template <int BLOCK_SIZE, typename T>
__global__ void DepthwiseConv2dBackwardWeightKernel(
    const T *__restrict__ dy, const T *__restrict__ x, T *__restrict__ dw,
    int64_t n, int64_t c, int64_t h_in, int64_t w_in, int64_t k_h, int64_t k_w,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
    int64_t h_out, int64_t w_out) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t w_idx = blockIdx.x;
  const int64_t kw = w_idx % k_w;
  const int64_t tmp = w_idx / k_w;
  const int64_t kh = tmp % k_h;
  const int64_t ch = tmp / k_h;

  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;
  const int64_t m = n * out_hw;

  float acc = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += BLOCK_SIZE) {
    const int64_t ni = idx / out_hw;
    const int64_t rem = idx % out_hw;
    const int64_t oh = rem / w_out;
    const int64_t ow = rem % w_out;
    const int64_t ih = oh * stride_h - pad_h + kh;
    const int64_t iw = ow * stride_w - pad_w + kw;
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
      const float dy_v =
          common::cuda::Cast<float>(dy[(ni * c + ch) * out_hw + rem]);
      const float x_v =
          common::cuda::Cast<float>(x[(ni * c + ch) * in_hw + ih * w_in + iw]);
      acc += dy_v * x_v;
    }
  }
  const float total = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    dw[w_idx] = common::cuda::Cast<T>(total);
  }
}

// -----------------------------------------------------------------------------
// Naive direct CUDA Conv2d kernels (baseline for ablation benchmarking)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void NaiveConv2dForwardKernel(
    const T *__restrict__ x, const T *__restrict__ w,
    const T *__restrict__ bias, T *__restrict__ y, int64_t n, int64_t c_in,
    int64_t h_in, int64_t w_in, int64_t c_out, int64_t c_in_g, int64_t k_h,
    int64_t k_w, int64_t stride_h, int64_t stride_w, int64_t pad_h,
    int64_t pad_w, int64_t groups, int64_t h_out, int64_t w_out) {
  const int64_t out_hw = h_out * w_out;
  const int64_t total = n * c_out * out_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t ow = idx % w_out;
  const int64_t tmp1 = idx / w_out;
  const int64_t oh = tmp1 % h_out;
  const int64_t tmp2 = tmp1 / h_out;
  const int64_t co = tmp2 % c_out;
  const int64_t ni = tmp2 / c_out;
  const int64_t c_out_g = c_out / groups;
  const int64_t g = co / c_out_g;

  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[co]) : 0.0f;
  const int64_t in_hw = h_in * w_in;
  const T *w_co = w + co * (c_in_g * k_h * k_w);
  for (int64_t ci_l = 0; ci_l < c_in_g; ++ci_l) {
    const T *x_nc = x + (ni * c_in + g * c_in_g + ci_l) * in_hw;
    const T *w_ci = w_co + ci_l * (k_h * k_w);
    for (int64_t kh = 0; kh < k_h; ++kh) {
      const int64_t ih = oh * stride_h - pad_h + kh;
      if (ih < 0 || ih >= h_in) {
        continue;
      }
      for (int64_t kw = 0; kw < k_w; ++kw) {
        const int64_t iw = ow * stride_w - pad_w + kw;
        if (iw >= 0 && iw < w_in) {
          acc += common::cuda::Cast<float>(x_nc[ih * w_in + iw]) *
                 common::cuda::Cast<float>(w_ci[kh * k_w + kw]);
        }
      }
    }
  }
  y[idx] = common::cuda::Cast<T>(acc);
}

template <typename T>
__global__ void NaiveConv2dBackwardInputKernel(
    const T *__restrict__ dy, const T *__restrict__ w, T *__restrict__ dx,
    int64_t n, int64_t c_in, int64_t h_in, int64_t w_in, int64_t c_out,
    int64_t c_in_g, int64_t k_h, int64_t k_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t groups,
    int64_t h_out, int64_t w_out) {
  const int64_t in_hw = h_in * w_in;
  const int64_t total = n * c_in * in_hw;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int64_t iw = idx % w_in;
  const int64_t tmp1 = idx / w_in;
  const int64_t ih = tmp1 % h_in;
  const int64_t tmp2 = tmp1 / h_in;
  const int64_t ci = tmp2 % c_in;
  const int64_t ni = tmp2 / c_in;

  const int64_t g = ci / c_in_g;
  const int64_t ci_l = ci % c_in_g;
  const int64_t c_out_g = c_out / groups;
  const int64_t out_hw = h_out * w_out;

  float acc = 0.0f;
  for (int64_t co_l = 0; co_l < c_out_g; ++co_l) {
    const int64_t co = g * c_out_g + co_l;
    const T *dy_nc = dy + (ni * c_out + co) * out_hw;
    const T *w_ci = w + (co * c_in_g + ci_l) * (k_h * k_w);
    for (int64_t kh = 0; kh < k_h; ++kh) {
      const int64_t h_num = ih + pad_h - kh;
      if (h_num < 0 || (h_num % stride_h) != 0) {
        continue;
      }
      const int64_t oh = h_num / stride_h;
      if (oh < 0 || oh >= h_out) {
        continue;
      }
      for (int64_t kw = 0; kw < k_w; ++kw) {
        const int64_t w_num = iw + pad_w - kw;
        if (w_num < 0 || (w_num % stride_w) != 0) {
          continue;
        }
        const int64_t ow = w_num / stride_w;
        if (ow < 0 || ow >= w_out) {
          continue;
        }
        acc += common::cuda::Cast<float>(dy_nc[oh * w_out + ow]) *
               common::cuda::Cast<float>(w_ci[kh * k_w + kw]);
      }
    }
  }
  dx[idx] = common::cuda::Cast<T>(acc);
}

template <int BLOCK_SIZE, typename T>
__global__ void NaiveConv2dBackwardWeightKernel(
    const T *__restrict__ dy, const T *__restrict__ x, T *__restrict__ dw,
    int64_t n, int64_t c_in, int64_t h_in, int64_t w_in, int64_t c_out,
    int64_t c_in_g, int64_t k_h, int64_t k_w, int64_t stride_h,
    int64_t stride_w, int64_t pad_h, int64_t pad_w, int64_t groups,
    int64_t h_out, int64_t w_out) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t w_idx = blockIdx.x;
  const int64_t kw = w_idx % k_w;
  const int64_t t1 = w_idx / k_w;
  const int64_t kh = t1 % k_h;
  const int64_t t2 = t1 / k_h;
  const int64_t ci_l = t2 % c_in_g;
  const int64_t co = t2 / c_in_g;

  const int64_t c_out_g = c_out / groups;
  const int64_t g = co / c_out_g;
  const int64_t ci = g * c_in_g + ci_l;

  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;
  const int64_t m = n * out_hw;

  float acc = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += BLOCK_SIZE) {
    const int64_t ni = idx / out_hw;
    const int64_t rem = idx % out_hw;
    const int64_t oh = rem / w_out;
    const int64_t ow = rem % w_out;
    const int64_t ih = oh * stride_h - pad_h + kh;
    const int64_t iw = ow * stride_w - pad_w + kw;
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
      const float dy_v =
          common::cuda::Cast<float>(dy[(ni * c_out + co) * out_hw + rem]);
      const float x_v = common::cuda::Cast<float>(
          x[(ni * c_in + ci) * in_hw + ih * w_in + iw]);
      acc += dy_v * x_v;
    }
  }
  const float total = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    dw[w_idx] = common::cuda::Cast<T>(total);
  }
}

#ifdef USE_CUDNN
#define CUDNN_CHECK(call)                                    \
  do {                                                       \
    cudnnStatus_t status__ = (call);                         \
    CHECK_EQ(status__, CUDNN_STATUS_SUCCESS)                 \
        << "cuDNN error: " << cudnnGetErrorString(status__); \
  } while (0)

struct CudnnHandleGuard {
  cudnnHandle_t handle = nullptr;
  int device_index = -1;

  cudnnHandle_t Get(int dev_idx, cudaStream_t stream) {
    if (handle == nullptr || device_index != dev_idx) {
      if (handle != nullptr) {
        cudnnDestroy(handle);
        handle = nullptr;
      }
      CUDA_CHECK(cudaSetDevice(dev_idx));
      CUDNN_CHECK(cudnnCreate(&handle));
      device_index = dev_idx;
    }
    CUDNN_CHECK(cudnnSetStream(handle, stream));
    return handle;
  }

  ~CudnnHandleGuard() {
    if (handle != nullptr) {
      cudnnDestroy(handle);
      handle = nullptr;
    }
  }
};

cudnnHandle_t GetCudnnHandle(const Device &device, cudaStream_t stream) {
  thread_local std::unordered_map<int, CudnnHandleGuard> handles;
  return handles[device.index()].Get(device.index(), stream);
}

cudnnDataType_t ToCudnnDataType(DataType dt) {
  switch (dt) {
    case DataType::kFLOAT32:
      return CUDNN_DATA_FLOAT;
    case DataType::kBFLOAT16:
      return CUDNN_DATA_BFLOAT16;
    case DataType::kFLOAT16:
      return CUDNN_DATA_HALF;
    default:
      LOG(FATAL) << "Unsupported cuDNN DataType: " << static_cast<int>(dt);
      return CUDNN_DATA_FLOAT;
  }
}

struct CudnnConvKey {
  int dev_idx;
  int n, c_in, h_in, w_in;
  int c_out, c_in_g, k_h, k_w;
  int h_out, w_out;
  int stride_h, stride_w, pad_h, pad_w, groups;
  int dtype;

  bool operator==(const CudnnConvKey &o) const = default;
};

struct CudnnConvKeyHash {
  size_t operator()(const CudnnConvKey &k) const noexcept {
    size_t h = std::hash<int>{}(k.dev_idx);
    auto mix = [&](int v) {
      h ^= std::hash<int>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(k.n);
    mix(k.c_in);
    mix(k.h_in);
    mix(k.w_in);
    mix(k.c_out);
    mix(k.c_in_g);
    mix(k.k_h);
    mix(k.k_w);
    mix(k.h_out);
    mix(k.w_out);
    mix(k.stride_h);
    mix(k.stride_w);
    mix(k.pad_h);
    mix(k.pad_w);
    mix(k.groups);
    mix(k.dtype);
    return h;
  }
};

struct CudnnConvPlan {
  cudnnTensorDescriptor_t x_desc = nullptr;
  cudnnTensorDescriptor_t y_desc = nullptr;
  cudnnFilterDescriptor_t w_desc = nullptr;
  cudnnConvolutionDescriptor_t conv_desc = nullptr;

  bool has_fwd = false;
  cudnnConvolutionFwdAlgo_t fwd_algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
  size_t fwd_ws = 0;

  bool has_bwd_data = false;
  cudnnConvolutionBwdDataAlgo_t bwd_data_algo =
      CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
  size_t bwd_data_ws = 0;

  bool has_bwd_filter = false;
  cudnnConvolutionBwdFilterAlgo_t bwd_filter_algo =
      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0;
  size_t bwd_filter_ws = 0;

  CudnnConvPlan() = default;
  CudnnConvPlan(const CudnnConvPlan &) = delete;
  CudnnConvPlan &operator=(const CudnnConvPlan &) = delete;

  ~CudnnConvPlan() {
    if (conv_desc != nullptr) cudnnDestroyConvolutionDescriptor(conv_desc);
    if (w_desc != nullptr) cudnnDestroyFilterDescriptor(w_desc);
    if (y_desc != nullptr) cudnnDestroyTensorDescriptor(y_desc);
    if (x_desc != nullptr) cudnnDestroyTensorDescriptor(x_desc);
  }
};

CudnnConvPlan &GetCudnnConvPlan(const CudnnConvKey &key, DataType dtype) {
  thread_local std::unordered_map<CudnnConvKey, std::unique_ptr<CudnnConvPlan>,
                                  CudnnConvKeyHash>
      cache;
  auto it = cache.find(key);
  if (it != cache.end()) {
    return *it->second;
  }
  auto plan = std::make_unique<CudnnConvPlan>();
  const cudnnDataType_t cdtype = ToCudnnDataType(dtype);
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&plan->x_desc));
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&plan->y_desc));
  CUDNN_CHECK(cudnnCreateFilterDescriptor(&plan->w_desc));
  CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&plan->conv_desc));

  CUDNN_CHECK(cudnnSetTensor4dDescriptor(plan->x_desc, CUDNN_TENSOR_NCHW,
                                         cdtype, key.n, key.c_in, key.h_in,
                                         key.w_in));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(plan->y_desc, CUDNN_TENSOR_NCHW,
                                         cdtype, key.n, key.c_out, key.h_out,
                                         key.w_out));
  CUDNN_CHECK(cudnnSetFilter4dDescriptor(plan->w_desc, cdtype,
                                         CUDNN_TENSOR_NCHW, key.c_out,
                                         key.c_in_g, key.k_h, key.k_w));
  CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
      plan->conv_desc, key.pad_h, key.pad_w, key.stride_h, key.stride_w, 1, 1,
      CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CUDNN_CHECK(cudnnSetConvolutionGroupCount(plan->conv_desc, key.groups));
  CUDNN_CHECK(cudnnSetConvolutionMathType(
      plan->conv_desc, dtype == DataType::kFLOAT32
                           ? CUDNN_FMA_MATH
                           : CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));
  auto *raw = plan.get();
  cache.emplace(key, std::move(plan));
  return *raw;
}
#endif

autograd::Conv2dBackend ResolveBackend() {
  const auto req = autograd::GetDefaultConv2dBackend();
  if (req == autograd::Conv2dBackend::kAuto) {
#ifdef USE_CUDNN
    return autograd::Conv2dBackend::kCudnn;
#else
    return autograd::Conv2dBackend::kIm2Col;
#endif
  }
#ifndef USE_CUDNN
  if (req == autograd::Conv2dBackend::kCudnn) {
    LOG(WARNING)
        << "Conv2dBackend::kCudnn requested but built with USE_CUDNN=OFF; "
           "falling back to kIm2Col.";
    return autograd::Conv2dBackend::kIm2Col;
  }
#endif
  return req;
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t pad_h, int64_t pad_w,
                                      int64_t groups) {
  const auto in_shape = nn::ValidateNCHW(input, "CUDA Conv2dForward");
  const auto &w_dims = weight->Dims();
  const int64_t n = in_shape.n;
  const int64_t c_in = in_shape.c;
  const int64_t h_in = in_shape.h;
  const int64_t w_in = in_shape.w;
  const int64_t c_out = w_dims[0];
  const int64_t c_in_g = w_dims[1];
  const int64_t k_h = w_dims[2];
  const int64_t k_w = w_dims[3];
  const int64_t c_out_g = c_out / groups;

  const int64_t h_out = nn::ComputeConv2dOutputSize(h_in, k_h, stride_h, pad_h);
  const int64_t w_out = nn::ComputeConv2dOutputSize(w_in, k_w, stride_w, pad_w);
  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;

  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  auto w_match = weight->Dtype() == dtype
                     ? weight
                     : std::make_shared<Tensor>(weight->To(dtype));
  std::shared_ptr<Tensor> b_match = nullptr;
  if (bias != nullptr) {
    b_match = bias->Dtype() == dtype
                  ? bias
                  : std::make_shared<Tensor>(bias->To(dtype));
  }

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{n, c_out, h_out, w_out}, dtype, device);

  const auto backend = ResolveBackend();

  if (backend == autograd::Conv2dBackend::kNaive) {
    const int64_t total = n * c_out * out_hw;
    const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          NaiveConv2dForwardKernel<T><<<blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(w_match->DataPtr()),
              b_match ? static_cast<const T *>(b_match->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), n, c_in, h_in, w_in, c_out,
              c_in_g, k_h, k_w, stride_h, stride_w, pad_h, pad_w, groups, h_out,
              w_out);
        },
        "CUDA NaiveConv2dForward");
    return output;
  }

  // Fast specialized 3x3 depthwise forward path (used by both kCudnn and
  // kIm2Col to avoid cuDNN's slow generic grouped_direct_kernel).
  if (groups == c_in && c_out == c_in && k_h == 3 && k_w == 3 && pad_h == 1 &&
      pad_w == 1 && stride_h == stride_w && (stride_h == 1 || stride_h == 2)) {
    const auto x_addr = reinterpret_cast<uintptr_t>(input->DataPtr());
    const auto y_addr = reinterpret_cast<uintptr_t>(output->DataPtr());
    const bool aligned16 = ((x_addr & 15U) == 0U) && ((y_addr & 15U) == 0U);
    const bool aligned8 = ((x_addr & 7U) == 0U) && ((y_addr & 7U) == 0U);
    const bool use_plane32 =
        (stride_h == 1 && h_in >= 16 && h_in <= 32 && w_in >= 16 && w_in <= 32);
    const bool use_warp_small =
        (stride_h == 1 && h_in <= 8 && w_in <= 8 && h_in > 0 && w_in > 0);
    const bool use_tile = (h_out >= 16 && w_out >= 16);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          constexpr bool kIsVecT = std::is_same_v<T, float> ||
                                   std::is_same_v<T, __nv_bfloat16> ||
                                   std::is_same_v<T, __half>;
          if constexpr (kIsVecT) {
            if (stride_h == 1 && h_in == 32 && w_in == 32 && aligned16) {
              const auto c_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
              Depthwise3x3PlaneVecKernel<T, 32, false>
                  <<<static_cast<unsigned int>(n * c_in), 128, 0, stream>>>(
                      static_cast<const T *>(input->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()),
                      b_match ? static_cast<const T *>(b_match->DataPtr())
                              : nullptr,
                      static_cast<T *>(output->DataPtr()), n * c_in, c_in,
                      c_dm);
              return;
            }
            if (stride_h == 1 && h_in == 16 && w_in == 16 && aligned16) {
              const int64_t total_planes = n * c_in;
              const int blocks = static_cast<int>((total_planes + 7) / 8);
              const auto c_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
              Depthwise3x3PlaneVecKernel<T, 16, false>
                  <<<blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(input->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()),
                      b_match ? static_cast<const T *>(b_match->DataPtr())
                              : nullptr,
                      static_cast<T *>(output->DataPtr()), total_planes, c_in,
                      c_dm);
              return;
            }
            if (stride_h == 1 && h_in == 8 && w_in == 8 && aligned16) {
              const int64_t total_planes = n * c_in;
              const int blocks = static_cast<int>((total_planes + 31) / 32);
              const auto c_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
              Depthwise3x3SubWarpVecKernel<T, 8, false>
                  <<<blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(input->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()),
                      b_match ? static_cast<const T *>(b_match->DataPtr())
                              : nullptr,
                      static_cast<T *>(output->DataPtr()), total_planes, c_in,
                      c_dm);
              return;
            }
            const bool aligned4 =
                std::is_same_v<T, float> ? aligned16 : aligned8;
            if (stride_h == 1 && h_in == 4 && w_in == 4 && aligned4) {
              const int64_t total_planes = n * c_in;
              const int blocks = static_cast<int>((total_planes + 63) / 64);
              const auto c_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
              Depthwise3x3SubWarpVecKernel<T, 4, false>
                  <<<blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(input->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()),
                      b_match ? static_cast<const T *>(b_match->DataPtr())
                              : nullptr,
                      static_cast<T *>(output->DataPtr()), total_planes, c_in,
                      c_dm);
              return;
            }
          }
          if (use_plane32) {
            const auto w_in_dm =
                ConvFastDivMod::Create(static_cast<uint32_t>(w_in));
            const auto c_dm = ConvFastDivMod::Create(
                static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
            Depthwise3x3Plane32Kernel<T, false>
                <<<static_cast<unsigned int>(n * c_in), kBlockSize, 0,
                   stream>>>(static_cast<const T *>(input->DataPtr()),
                             static_cast<const T *>(w_match->DataPtr()),
                             b_match
                                 ? static_cast<const T *>(b_match->DataPtr())
                                 : nullptr,
                             static_cast<T *>(output->DataPtr()), c_in, h_in,
                             w_in, w_in_dm, c_dm);
          } else if (use_warp_small) {
            const int64_t total_planes = n * c_in;
            const int blocks = static_cast<int>((total_planes + 7) / 8);
            const auto w_in_dm =
                ConvFastDivMod::Create(static_cast<uint32_t>(w_in));
            const auto c_dm = ConvFastDivMod::Create(
                static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
            Depthwise3x3WarpSmallKernel<T, false>
                <<<blocks, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const T *>(w_match->DataPtr()),
                    b_match ? static_cast<const T *>(b_match->DataPtr())
                            : nullptr,
                    static_cast<T *>(output->DataPtr()), total_planes, c_in,
                    h_in, w_in, w_in_dm, c_dm);
          } else if (use_tile) {
            const int tiles_w = static_cast<int>((w_out + 15) / 16);
            const int tiles_h = static_cast<int>((h_out + 15) / 16);
            const dim3 grid(static_cast<unsigned int>(n * c_in),
                            static_cast<unsigned int>(tiles_w * tiles_h));
            const dim3 block(16, 16);
            if (stride_h == 1) {
              Depthwise3x3TileKernel<T, 1, false><<<grid, block, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(w_match->DataPtr()),
                  b_match ? static_cast<const T *>(b_match->DataPtr())
                          : nullptr,
                  static_cast<T *>(output->DataPtr()), c_in, h_in, w_in, h_out,
                  w_out, tiles_w);
            } else {
              Depthwise3x3TileKernel<T, 2, false><<<grid, block, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(w_match->DataPtr()),
                  b_match ? static_cast<const T *>(b_match->DataPtr())
                          : nullptr,
                  static_cast<T *>(output->DataPtr()), c_in, h_in, w_in, h_out,
                  w_out, tiles_w);
            }
          } else {
            const int64_t total = n * c_in * out_hw;
            const int blocks =
                static_cast<int>((total + kBlockSize - 1) / kBlockSize);
            const auto w_dm = ConvFastDivMod::Create(
                static_cast<uint32_t>(std::max<int64_t>(1, w_out)));
            const auto h_dm = ConvFastDivMod::Create(
                static_cast<uint32_t>(std::max<int64_t>(1, h_out)));
            const auto c_dm = ConvFastDivMod::Create(
                static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
            if (stride_h == 1) {
              Depthwise3x3SmallKernel<T, 1, false>
                  <<<blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(input->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()),
                      b_match ? static_cast<const T *>(b_match->DataPtr())
                              : nullptr,
                      static_cast<T *>(output->DataPtr()), total, c_in, h_in,
                      w_in, h_out, w_out, w_dm, h_dm, c_dm);
            } else {
              Depthwise3x3SmallKernel<T, 2, false>
                  <<<blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(input->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()),
                      b_match ? static_cast<const T *>(b_match->DataPtr())
                              : nullptr,
                      static_cast<T *>(output->DataPtr()), total, c_in, h_in,
                      w_in, h_out, w_out, w_dm, h_dm, c_dm);
            }
          }
        },
        "CUDA Depthwise3x3Forward");
    return output;
  }

#ifdef USE_CUDNN
  const bool use_direct_1x1_lowp =
      (dtype != DataType::kFLOAT32 && groups == 1 && k_h == 1 && k_w == 1 &&
       stride_h == 1 && stride_w == 1 && pad_h == 0 && pad_w == 0);
  if (backend == autograd::Conv2dBackend::kCudnn && !use_direct_1x1_lowp) {
    cudnnHandle_t handle = GetCudnnHandle(device, stream);
    const CudnnConvKey key{
        device.index(),
        static_cast<int>(n),
        static_cast<int>(c_in),
        static_cast<int>(h_in),
        static_cast<int>(w_in),
        static_cast<int>(c_out),
        static_cast<int>(c_in_g),
        static_cast<int>(k_h),
        static_cast<int>(k_w),
        static_cast<int>(h_out),
        static_cast<int>(w_out),
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(groups),
        static_cast<int>(dtype),
    };
    CudnnConvPlan &plan = GetCudnnConvPlan(key, dtype);
    if (!plan.has_fwd) {
      int heur_count = 0;
      cudnnConvolutionFwdAlgoPerf_t heur_results[8];
      CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(
          handle, plan.x_desc, plan.w_desc, plan.conv_desc, plan.y_desc, 8,
          &heur_count, heur_results));
      plan.fwd_algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
      plan.fwd_ws = 0;
      bool picked_heur = false;
      size_t find_ws_bytes = 0;
      for (int i = 0; i < heur_count; ++i) {
        if (heur_results[i].status == CUDNN_STATUS_SUCCESS &&
            heur_results[i].memory <= kMaxCudnnWorkspaceBytes) {
          if (!picked_heur) {
            plan.fwd_algo = heur_results[i].algo;
            plan.fwd_ws = heur_results[i].memory;
            picked_heur = true;
          }
          if (heur_results[i].memory <= kMaxCudnnFindWorkspaceBytes) {
            find_ws_bytes = std::max(find_ws_bytes, heur_results[i].memory);
          }
        }
      }
      void *find_ws = GetScratchWorkspace(device, find_ws_bytes);
      int find_count = 0;
      cudnnConvolutionFwdAlgoPerf_t find_results[8];
      const cudnnStatus_t find_st = cudnnFindConvolutionForwardAlgorithmEx(
          handle, plan.x_desc, input->DataPtr(), plan.w_desc,
          w_match->DataPtr(), plan.conv_desc, plan.y_desc, output->DataPtr(), 8,
          &find_count, find_results, find_ws, find_ws_bytes);
      if (find_st == CUDNN_STATUS_SUCCESS) {
        for (int i = 0; i < find_count; ++i) {
          if (find_results[i].status == CUDNN_STATUS_SUCCESS &&
              find_results[i].memory <= kMaxCudnnWorkspaceBytes) {
            plan.fwd_algo = find_results[i].algo;
            plan.fwd_ws = find_results[i].memory;
            break;
          }
        }
      }
      CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
          handle, plan.x_desc, plan.w_desc, plan.conv_desc, plan.y_desc,
          plan.fwd_algo, &plan.fwd_ws));
      plan.has_fwd = true;
    }
    void *ws = GetScratchWorkspace(device, plan.fwd_ws);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionForward(
        handle, &alpha, plan.x_desc, input->DataPtr(), plan.w_desc,
        w_match->DataPtr(), plan.conv_desc, plan.fwd_algo, ws, plan.fwd_ws,
        &beta, plan.y_desc, output->DataPtr()));

    if (b_match != nullptr) {
      LaunchAddBiasNCHW(output->DataPtr(), b_match->DataPtr(), dtype, n, c_out,
                        out_hw, stream);
    }
    return output;
  }
#endif

  // Custom optimized kIm2Col backend:
  // Path A: Dedicated Depthwise kernel (zero im2col overhead)
  if (groups == c_in && c_out == c_in) {
    const int64_t total = n * c_in * out_hw;
    const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dForwardKernel<T><<<blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(w_match->DataPtr()),
              b_match ? static_cast<const T *>(b_match->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), n, c_in, h_in, w_in, k_h,
              k_w, stride_h, stride_w, pad_h, pad_w, h_out, w_out);
        },
        "CUDA DepthwiseConv2dForward");
    return output;
  }

  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const int64_t k_dim = c_in_g * k_h * k_w;
  const bool is_1x1_direct = (k_h == 1 && k_w == 1 && stride_h == 1 &&
                              stride_w == 1 && pad_h == 0 && pad_w == 0);

  const auto *x_bytes = static_cast<const uint8_t *>(input->DataPtr());
  const auto *w_bytes = static_cast<const uint8_t *>(w_match->DataPtr());
  auto *y_bytes = static_cast<uint8_t *>(output->DataPtr());

  // Path B: Direct 1x1 cuBLAS GEMM (packed single-GEMM when small HW + large C
  // avoids N-way weight reloads and tiny 16x16/32x32 WMMA tiles; zero-copy
  // strided-batched GEMM otherwise).
  if (is_1x1_direct) {
    const size_t x_pack_bytes =
        static_cast<size_t>(n * c_in_g * in_hw) * elem_bytes;
    const size_t y_pack_bytes =
        static_cast<size_t>(n * c_out_g * out_hw) * elem_bytes;
    const size_t w_reload_bytes = static_cast<size_t>(n > 1 ? (n - 1) : 0) *
                                  static_cast<size_t>(c_in_g * c_out_g) *
                                  elem_bytes;
    const size_t pack_unpack_traffic = (x_pack_bytes + y_pack_bytes) * 2;
    const bool use_packed_1x1_fwd =
        (n > 1) && (out_hw <= 64) &&
        (dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16) &&
        (x_pack_bytes <= kMaxCudnnWorkspaceBytes) &&
        (y_pack_bytes <= kMaxCudnnWorkspaceBytes) &&
        (w_reload_bytes * 2 > pack_unpack_traffic);
    if (use_packed_1x1_fwd) {
      InvalidateDyPackHandoff();
      void *x_pack = GetScratchWorkspace(device, x_pack_bytes);
      void *y_pack = GetAuxWorkspace(device, y_pack_bytes);
      const int64_t m_total = n * out_hw;
      for (int64_t g = 0; g < groups; ++g) {
        const void *x_g = x_bytes + (g * c_in_g * in_hw) * elem_bytes;
        const void *w_g = w_bytes + (g * c_out_g * c_in_g) * elem_bytes;
        void *y_g = y_bytes + (g * c_out_g * out_hw) * elem_bytes;
        LaunchPackNCHWToCNHW(x_g, x_pack, dtype, n, c_in, c_in_g, in_hw,
                             stream);
        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(m_total),
                .n = static_cast<int>(c_out_g),
                .k = static_cast<int>(c_in_g),
                .A = x_pack,
                .lda = static_cast<int>(m_total),
                .B = w_g,
                .ldb = static_cast<int>(c_in_g),
                .C = y_pack,
                .ldc = static_cast<int>(m_total),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = 1,
                .stride_a = 0LL,
                .stride_b = 0LL,
                .stride_c = 0LL,
                .input_dtype = dtype,
                .output_dtype = dtype,
            });
        LaunchUnpackCNHWToNCHW(y_pack, y_g, dtype, n, c_out, c_out_g, out_hw,
                               stream);
      }
    } else {
      for (int64_t g = 0; g < groups; ++g) {
        const void *x_g = x_bytes + (g * c_in_g * in_hw) * elem_bytes;
        const void *w_g = w_bytes + (g * c_out_g * c_in_g) * elem_bytes;
        void *y_g = y_bytes + (g * c_out_g * out_hw) * elem_bytes;
        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(out_hw),
                .n = static_cast<int>(c_out_g),
                .k = static_cast<int>(c_in_g),
                .A = x_g,
                .lda = static_cast<int>(out_hw),
                .B = w_g,
                .ldb = static_cast<int>(c_in_g),
                .C = y_g,
                .ldc = static_cast<int>(out_hw),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(n),
                .stride_a = n > 1 ? c_in * in_hw : 0LL,
                .stride_b = 0LL,
                .stride_c = n > 1 ? c_out * out_hw : 0LL,
                .input_dtype = dtype,
                .output_dtype = dtype,
            });
      }
    }
  } else {
    // Path C: Chunked batched im2col + strided-batched cuBLAS GEMM
    const size_t per_sample_col_bytes =
        static_cast<size_t>(k_dim * out_hw) * elem_bytes;
    const int64_t max_chunk = std::max<int64_t>(
        1, static_cast<int64_t>(kMaxIm2ColWorkspaceBytes /
                                std::max<size_t>(1, per_sample_col_bytes)));
    const int64_t chunk_size = std::min<int64_t>(n, max_chunk);
    void *col_ws =
        GetScratchWorkspace(device, chunk_size * per_sample_col_bytes);

    for (int64_t n0 = 0; n0 < n; n0 += chunk_size) {
      const int64_t cur_b = std::min<int64_t>(chunk_size, n - n0);
      for (int64_t g = 0; g < groups; ++g) {
        const void *x_ng =
            x_bytes + ((n0 * c_in + g * c_in_g) * in_hw) * elem_bytes;
        const void *w_g = w_bytes + (g * c_out_g * k_dim) * elem_bytes;
        void *y_ng =
            y_bytes + ((n0 * c_out + g * c_out_g) * out_hw) * elem_bytes;

        const int64_t total_col = cur_b * k_dim * out_hw;
        const int blocks =
            static_cast<int>((total_col + kBlockSize - 1) / kBlockSize);
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              BatchedIm2ColKernel<T><<<blocks, kBlockSize, 0, stream>>>(
                  static_cast<const T *>(x_ng), static_cast<T *>(col_ws), cur_b,
                  c_in, c_in_g, h_in, w_in, k_h, k_w, stride_h, stride_w, pad_h,
                  pad_w, h_out, w_out);
            },
            "CUDA BatchedIm2Col Forward");

        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(out_hw),
                .n = static_cast<int>(c_out_g),
                .k = static_cast<int>(k_dim),
                .A = col_ws,
                .lda = static_cast<int>(out_hw),
                .B = w_g,
                .ldb = static_cast<int>(k_dim),
                .C = y_ng,
                .ldc = static_cast<int>(out_hw),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(cur_b),
                .stride_a = cur_b > 1 ? k_dim * out_hw : 0LL,
                .stride_b = 0LL,
                .stride_c = cur_b > 1 ? c_out * out_hw : 0LL,
                .input_dtype = dtype,
                .output_dtype = dtype,
            });
      }
    }
  }

  if (b_match != nullptr) {
    LaunchAddBiasNCHW(output->DataPtr(), b_match->DataPtr(), dtype, n, c_out,
                      out_hw, stream);
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::vector<int64_t> &input_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  const int64_t n = input_dims[0];
  const int64_t c_in = input_dims[1];
  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];
  const auto &w_dims = weight->Dims();
  const int64_t c_out = w_dims[0];
  const int64_t c_in_g = w_dims[1];
  const int64_t k_h = w_dims[2];
  const int64_t k_w = w_dims[3];
  const int64_t c_out_g = c_out / groups;
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];
  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;

  auto device = grad_output->GetDevice();
  auto dtype = grad_output->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  auto w_match = weight->Dtype() == dtype
                     ? weight
                     : std::make_shared<Tensor>(weight->To(dtype));
  auto grad_input = std::make_shared<Tensor>(input_dims, dtype, device);

  const auto backend = ResolveBackend();

  if (backend == autograd::Conv2dBackend::kNaive) {
    const int64_t total = n * c_in * in_hw;
    const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          NaiveConv2dBackwardInputKernel<T><<<blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(w_match->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), n, c_in, h_in, w_in,
              c_out, c_in_g, k_h, k_w, stride_h, stride_w, pad_h, pad_w, groups,
              h_out, w_out);
        },
        "CUDA NaiveConv2dBackwardInput");
    return grad_input;
  }

  if (groups == c_in && c_out == c_in && k_h == 3 && k_w == 3 && pad_h == 1 &&
      pad_w == 1 && stride_h == stride_w && (stride_h == 1 || stride_h == 2)) {
    const auto dy_addr = reinterpret_cast<uintptr_t>(grad_output->DataPtr());
    const auto dx_addr = reinterpret_cast<uintptr_t>(grad_input->DataPtr());
    const bool aligned16 = ((dy_addr & 15U) == 0U) && ((dx_addr & 15U) == 0U);
    const bool aligned8 = ((dy_addr & 7U) == 0U) && ((dx_addr & 7U) == 0U);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          if (stride_h == 1) {
            constexpr bool kIsVecT = std::is_same_v<T, float> ||
                                     std::is_same_v<T, __nv_bfloat16> ||
                                     std::is_same_v<T, __half>;
            if constexpr (kIsVecT) {
              if (h_in == 32 && w_in == 32 && aligned16) {
                const auto c_dm = ConvFastDivMod::Create(
                    static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
                Depthwise3x3PlaneVecKernel<T, 32, true>
                    <<<static_cast<unsigned int>(n * c_in), 128, 0, stream>>>(
                        static_cast<const T *>(grad_output->DataPtr()),
                        static_cast<const T *>(w_match->DataPtr()), nullptr,
                        static_cast<T *>(grad_input->DataPtr()), n * c_in, c_in,
                        c_dm);
                return;
              }
              if (h_in == 16 && w_in == 16 && aligned16) {
                const int64_t total_planes = n * c_in;
                const int blocks = static_cast<int>((total_planes + 7) / 8);
                const auto c_dm = ConvFastDivMod::Create(
                    static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
                Depthwise3x3PlaneVecKernel<T, 16, true>
                    <<<blocks, kBlockSize, 0, stream>>>(
                        static_cast<const T *>(grad_output->DataPtr()),
                        static_cast<const T *>(w_match->DataPtr()), nullptr,
                        static_cast<T *>(grad_input->DataPtr()), total_planes,
                        c_in, c_dm);
                return;
              }
              if (h_in == 8 && w_in == 8 && aligned16) {
                const int64_t total_planes = n * c_in;
                const int blocks = static_cast<int>((total_planes + 31) / 32);
                const auto c_dm = ConvFastDivMod::Create(
                    static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
                Depthwise3x3SubWarpVecKernel<T, 8, true>
                    <<<blocks, kBlockSize, 0, stream>>>(
                        static_cast<const T *>(grad_output->DataPtr()),
                        static_cast<const T *>(w_match->DataPtr()), nullptr,
                        static_cast<T *>(grad_input->DataPtr()), total_planes,
                        c_in, c_dm);
                return;
              }
              const bool aligned4 =
                  std::is_same_v<T, float> ? aligned16 : aligned8;
              if (h_in == 4 && w_in == 4 && aligned4) {
                const int64_t total_planes = n * c_in;
                const int blocks = static_cast<int>((total_planes + 63) / 64);
                const auto c_dm = ConvFastDivMod::Create(
                    static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
                Depthwise3x3SubWarpVecKernel<T, 4, true>
                    <<<blocks, kBlockSize, 0, stream>>>(
                        static_cast<const T *>(grad_output->DataPtr()),
                        static_cast<const T *>(w_match->DataPtr()), nullptr,
                        static_cast<T *>(grad_input->DataPtr()), total_planes,
                        c_in, c_dm);
                return;
              }
            }
            if (h_in >= 16 && h_in <= 32 && w_in >= 16 && w_in <= 32) {
              const auto w_in_dm =
                  ConvFastDivMod::Create(static_cast<uint32_t>(w_in));
              const auto c_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
              Depthwise3x3Plane32Kernel<T, true>
                  <<<static_cast<unsigned int>(n * c_in), kBlockSize, 0,
                     stream>>>(static_cast<const T *>(grad_output->DataPtr()),
                               static_cast<const T *>(w_match->DataPtr()),
                               nullptr, static_cast<T *>(grad_input->DataPtr()),
                               c_in, h_out, w_out, w_in_dm, c_dm);
            } else if (h_in <= 8 && w_in <= 8 && h_in > 0 && w_in > 0) {
              const int64_t total_planes = n * c_in;
              const int blocks = static_cast<int>((total_planes + 7) / 8);
              const auto w_in_dm =
                  ConvFastDivMod::Create(static_cast<uint32_t>(w_in));
              const auto c_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
              Depthwise3x3WarpSmallKernel<T, true>
                  <<<blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(grad_output->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()), nullptr,
                      static_cast<T *>(grad_input->DataPtr()), total_planes,
                      c_in, h_out, w_out, w_in_dm, c_dm);
            } else if (h_in >= 16 && w_in >= 16) {
              const int tiles_w = static_cast<int>((w_in + 15) / 16);
              const int tiles_h = static_cast<int>((h_in + 15) / 16);
              const dim3 grid(static_cast<unsigned int>(n * c_in),
                              static_cast<unsigned int>(tiles_w * tiles_h));
              const dim3 block(16, 16);
              Depthwise3x3TileKernel<T, 1, true><<<grid, block, 0, stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const T *>(w_match->DataPtr()), nullptr,
                  static_cast<T *>(grad_input->DataPtr()), c_in, h_out, w_out,
                  h_in, w_in, tiles_w);
            } else {
              const int64_t total = n * c_in * in_hw;
              const int blocks =
                  static_cast<int>((total + kBlockSize - 1) / kBlockSize);
              const auto w_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, w_in)));
              const auto h_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, h_in)));
              const auto c_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
              Depthwise3x3SmallKernel<T, 1, true>
                  <<<blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(grad_output->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()), nullptr,
                      static_cast<T *>(grad_input->DataPtr()), total, c_in,
                      h_out, w_out, h_in, w_in, w_dm, h_dm, c_dm);
            }
          } else {
            const auto w_in_dm = ConvFastDivMod::Create(
                static_cast<uint32_t>(std::max<int64_t>(1, w_in)));
            const auto w_out_dm = ConvFastDivMod::Create(
                static_cast<uint32_t>(std::max<int64_t>(1, w_out)));
            const auto c_dm = ConvFastDivMod::Create(
                static_cast<uint32_t>(std::max<int64_t>(1, c_in)));
            if (h_in <= 16 && w_in <= 16 && h_out <= 8 && w_out <= 8 &&
                h_in > 0 && w_in > 0 && h_out > 0 && w_out > 0) {
              const int64_t total_planes = n * c_in;
              const int blocks = static_cast<int>((total_planes + 7) / 8);
              Depthwise3x3BwdInputStride2WarpSmallKernel<T>
                  <<<blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(grad_output->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()),
                      static_cast<T *>(grad_input->DataPtr()), total_planes,
                      c_in, h_in, w_in, h_out, w_out, w_in_dm, w_out_dm, c_dm);
            } else if (h_in <= 32 && w_in <= 32 && h_out <= 16 && w_out <= 16 &&
                       h_in > 0 && w_in > 0 && h_out > 0 && w_out > 0) {
              Depthwise3x3BwdInputStride2Plane32Kernel<T>
                  <<<static_cast<unsigned int>(n * c_in), kBlockSize, 0,
                     stream>>>(static_cast<const T *>(grad_output->DataPtr()),
                               static_cast<const T *>(w_match->DataPtr()),
                               static_cast<T *>(grad_input->DataPtr()), c_in,
                               h_in, w_in, h_out, w_out, w_in_dm, w_out_dm,
                               c_dm);
            } else {
              const int64_t total = n * c_in * in_hw;
              const int blocks =
                  static_cast<int>((total + kBlockSize - 1) / kBlockSize);
              const auto h_dm = ConvFastDivMod::Create(
                  static_cast<uint32_t>(std::max<int64_t>(1, h_in)));
              Depthwise3x3BwdInputStride2Kernel<T>
                  <<<blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(grad_output->DataPtr()),
                      static_cast<const T *>(w_match->DataPtr()),
                      static_cast<T *>(grad_input->DataPtr()), total, c_in,
                      h_in, w_in, h_out, w_out, w_in_dm, h_dm, c_dm);
            }
          }
        },
        "CUDA Depthwise3x3BackwardInput");
    return grad_input;
  }

#ifdef USE_CUDNN
  const bool use_direct_1x1_lowp =
      (dtype != DataType::kFLOAT32 && groups == 1 && k_h == 1 && k_w == 1 &&
       stride_h == 1 && stride_w == 1 && pad_h == 0 && pad_w == 0);
  if (backend == autograd::Conv2dBackend::kCudnn && !use_direct_1x1_lowp) {
    cudnnHandle_t handle = GetCudnnHandle(device, stream);
    const CudnnConvKey key{
        device.index(),
        static_cast<int>(n),
        static_cast<int>(c_in),
        static_cast<int>(h_in),
        static_cast<int>(w_in),
        static_cast<int>(c_out),
        static_cast<int>(c_in_g),
        static_cast<int>(k_h),
        static_cast<int>(k_w),
        static_cast<int>(h_out),
        static_cast<int>(w_out),
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(groups),
        static_cast<int>(dtype),
    };
    CudnnConvPlan &plan = GetCudnnConvPlan(key, dtype);
    if (!plan.has_bwd_data) {
      int heur_count = 0;
      cudnnConvolutionBwdDataAlgoPerf_t heur_results[8];
      CUDNN_CHECK(cudnnGetConvolutionBackwardDataAlgorithm_v7(
          handle, plan.w_desc, plan.y_desc, plan.conv_desc, plan.x_desc, 8,
          &heur_count, heur_results));
      plan.bwd_data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
      plan.bwd_data_ws = 0;
      bool picked_heur = false;
      size_t find_ws_bytes = 0;
      for (int i = 0; i < heur_count; ++i) {
        if (heur_results[i].status == CUDNN_STATUS_SUCCESS &&
            heur_results[i].memory <= kMaxCudnnWorkspaceBytes) {
          if (!picked_heur) {
            plan.bwd_data_algo = heur_results[i].algo;
            plan.bwd_data_ws = heur_results[i].memory;
            picked_heur = true;
          }
          if (heur_results[i].memory <= kMaxCudnnFindWorkspaceBytes) {
            find_ws_bytes = std::max(find_ws_bytes, heur_results[i].memory);
          }
        }
      }
      void *find_ws = GetScratchWorkspace(device, find_ws_bytes);
      int find_count = 0;
      cudnnConvolutionBwdDataAlgoPerf_t find_results[8];
      const cudnnStatus_t find_st = cudnnFindConvolutionBackwardDataAlgorithmEx(
          handle, plan.w_desc, w_match->DataPtr(), plan.y_desc,
          grad_output->DataPtr(), plan.conv_desc, plan.x_desc,
          grad_input->DataPtr(), 8, &find_count, find_results, find_ws,
          find_ws_bytes);
      if (find_st == CUDNN_STATUS_SUCCESS) {
        for (int i = 0; i < find_count; ++i) {
          if (find_results[i].status == CUDNN_STATUS_SUCCESS &&
              find_results[i].memory <= kMaxCudnnWorkspaceBytes) {
            plan.bwd_data_algo = find_results[i].algo;
            plan.bwd_data_ws = find_results[i].memory;
            break;
          }
        }
      }
      CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
          handle, plan.w_desc, plan.y_desc, plan.conv_desc, plan.x_desc,
          plan.bwd_data_algo, &plan.bwd_data_ws));
      plan.has_bwd_data = true;
    }
    void *ws = GetScratchWorkspace(device, plan.bwd_data_ws);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionBackwardData(
        handle, &alpha, plan.w_desc, w_match->DataPtr(), plan.y_desc,
        grad_output->DataPtr(), plan.conv_desc, plan.bwd_data_algo, ws,
        plan.bwd_data_ws, &beta, plan.x_desc, grad_input->DataPtr()));
    return grad_input;
  }
#endif

  if (groups == c_in && c_out == c_in) {
    const int64_t total = n * c_in * in_hw;
    const int blocks = static_cast<int>((total + kBlockSize - 1) / kBlockSize);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dBackwardInputKernel<T>
              <<<blocks, kBlockSize, 0, stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const T *>(w_match->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), n, c_in, h_in, w_in,
                  k_h, k_w, stride_h, stride_w, pad_h, pad_w, h_out, w_out);
        },
        "CUDA DepthwiseConv2dBackwardInput");
    return grad_input;
  }

  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const int64_t k_dim = c_in_g * k_h * k_w;
  const bool is_1x1_direct = (k_h == 1 && k_w == 1 && stride_h == 1 &&
                              stride_w == 1 && pad_h == 0 && pad_w == 0);

  const auto *dy_bytes = static_cast<const uint8_t *>(grad_output->DataPtr());
  const auto *w_bytes = static_cast<const uint8_t *>(w_match->DataPtr());
  auto *dx_bytes = static_cast<uint8_t *>(grad_input->DataPtr());

  if (is_1x1_direct) {
    const size_t dy_pack_bytes =
        static_cast<size_t>(n * c_out_g * out_hw) * elem_bytes;
    const size_t dx_pack_bytes =
        static_cast<size_t>(n * c_in_g * in_hw) * elem_bytes;
    const size_t w_reload_bytes = static_cast<size_t>(n > 1 ? (n - 1) : 0) *
                                  static_cast<size_t>(c_in_g * c_out_g) *
                                  elem_bytes;
    const size_t pack_unpack_traffic = (dy_pack_bytes + dx_pack_bytes) * 2;
    const bool use_packed_1x1_bwd =
        (n > 1) && (in_hw <= 64) &&
        (dtype == DataType::kBFLOAT16 || dtype == DataType::kFLOAT16) &&
        (dy_pack_bytes <= kMaxCudnnWorkspaceBytes) &&
        (dx_pack_bytes <= kMaxCudnnWorkspaceBytes) &&
        (w_reload_bytes * 2 > pack_unpack_traffic);
    if (use_packed_1x1_bwd) {
      InvalidateDyPackHandoff();
      // Place dy_pack in AuxWorkspace and dx_pack in ScratchWorkspace so the
      // immediately following Conv2dBackwardWeight can reuse dy_pack zero-copy.
      void *dy_pack = GetAuxWorkspace(device, dy_pack_bytes);
      void *dx_pack = GetScratchWorkspace(device, dx_pack_bytes);
      const int64_t m_total = n * in_hw;
      for (int64_t g = 0; g < groups; ++g) {
        const void *dy_g = dy_bytes + (g * c_out_g * out_hw) * elem_bytes;
        const void *w_g = w_bytes + (g * c_out_g * c_in_g) * elem_bytes;
        void *dx_g = dx_bytes + (g * c_in_g * in_hw) * elem_bytes;
        LaunchPackNCHWToCNHW(dy_g, dy_pack, dtype, n, c_out, c_out_g, out_hw,
                             stream);
        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kTranspose,
                .m = static_cast<int>(m_total),
                .n = static_cast<int>(c_in_g),
                .k = static_cast<int>(c_out_g),
                .A = dy_pack,
                .lda = static_cast<int>(m_total),
                .B = w_g,
                .ldb = static_cast<int>(c_in_g),
                .C = dx_pack,
                .ldc = static_cast<int>(m_total),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = 1,
                .stride_a = 0LL,
                .stride_b = 0LL,
                .stride_c = 0LL,
                .input_dtype = dtype,
                .output_dtype = dtype,
            });
        LaunchUnpackCNHWToNCHW(dx_pack, dx_g, dtype, n, c_in, c_in_g, in_hw,
                               stream);
      }
      if (groups == 1) {
        auto &h = GetDyPackHandoff();
        h.owner = grad_output;
        h.dy_ptr = grad_output->DataPtr();
        h.aux_ptr = dy_pack;
        h.stream = stream;
        h.device_idx = device.index();
        h.n = n;
        h.c_out = c_out;
        h.out_hw = out_hw;
        h.dtype = dtype;
        h.valid = true;
      }
      return grad_input;
    }

    for (int64_t g = 0; g < groups; ++g) {
      const void *dy_g = dy_bytes + (g * c_out_g * out_hw) * elem_bytes;
      const void *w_g = w_bytes + (g * c_out_g * c_in_g) * elem_bytes;
      void *dx_g = dx_bytes + (g * c_in_g * in_hw) * elem_bytes;
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kTranspose,
              .m = static_cast<int>(in_hw),
              .n = static_cast<int>(c_in_g),
              .k = static_cast<int>(c_out_g),
              .A = dy_g,
              .lda = static_cast<int>(out_hw),
              .B = w_g,
              .ldb = static_cast<int>(c_in_g),
              .C = dx_g,
              .ldc = static_cast<int>(in_hw),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(n),
              .stride_a = n > 1 ? c_out * out_hw : 0LL,
              .stride_b = 0LL,
              .stride_c = n > 1 ? c_in * in_hw : 0LL,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });
    }
    return grad_input;
  }

  const size_t per_sample_col_bytes =
      static_cast<size_t>(k_dim * out_hw) * elem_bytes;
  const int64_t max_chunk = std::max<int64_t>(
      1, static_cast<int64_t>(kMaxIm2ColWorkspaceBytes /
                              std::max<size_t>(1, per_sample_col_bytes)));
  const int64_t chunk_size = std::min<int64_t>(n, max_chunk);
  void *col_ws = GetScratchWorkspace(device, chunk_size * per_sample_col_bytes);

  for (int64_t n0 = 0; n0 < n; n0 += chunk_size) {
    const int64_t cur_b = std::min<int64_t>(chunk_size, n - n0);
    for (int64_t g = 0; g < groups; ++g) {
      const void *dy_ng =
          dy_bytes + ((n0 * c_out + g * c_out_g) * out_hw) * elem_bytes;
      const void *w_g = w_bytes + (g * c_out_g * k_dim) * elem_bytes;
      void *dx_ng = dx_bytes + ((n0 * c_in + g * c_in_g) * in_hw) * elem_bytes;

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kTranspose,
              .m = static_cast<int>(out_hw),
              .n = static_cast<int>(k_dim),
              .k = static_cast<int>(c_out_g),
              .A = dy_ng,
              .lda = static_cast<int>(out_hw),
              .B = w_g,
              .ldb = static_cast<int>(k_dim),
              .C = col_ws,
              .ldc = static_cast<int>(out_hw),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(cur_b),
              .stride_a = cur_b > 1 ? c_out * out_hw : 0LL,
              .stride_b = 0LL,
              .stride_c = cur_b > 1 ? k_dim * out_hw : 0LL,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });

      const int64_t total_in = cur_b * c_in_g * in_hw;
      const int blocks =
          static_cast<int>((total_in + kBlockSize - 1) / kBlockSize);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            BatchedCol2ImKernel<T><<<blocks, kBlockSize, 0, stream>>>(
                static_cast<const T *>(col_ws), static_cast<T *>(dx_ng), cur_b,
                c_in, c_in_g, h_in, w_in, k_h, k_w, stride_h, stride_w, pad_h,
                pad_w, h_out, w_out);
          },
          "CUDA BatchedCol2Im BackwardInput");
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  const auto in_shape = nn::ValidateNCHW(input, "CUDA Conv2dBackwardWeight");
  const int64_t n = in_shape.n;
  const int64_t c_in = in_shape.c;
  const int64_t h_in = in_shape.h;
  const int64_t w_in = in_shape.w;
  const int64_t c_out = weight_dims[0];
  const int64_t c_in_g = weight_dims[1];
  const int64_t k_h = weight_dims[2];
  const int64_t k_w = weight_dims[3];
  const int64_t c_out_g = c_out / groups;
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];
  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;

  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  auto dy_match = grad_output->Dtype() == dtype
                      ? grad_output
                      : std::make_shared<Tensor>(grad_output->To(dtype));
  auto grad_weight = std::make_shared<Tensor>(weight_dims, dtype, device);

  const auto backend = ResolveBackend();

  if (backend == autograd::Conv2dBackend::kNaive) {
    const int64_t total_w = c_out * c_in_g * k_h * k_w;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          NaiveConv2dBackwardWeightKernel<kBlockSize, T>
              <<<static_cast<int>(total_w), kBlockSize, 0, stream>>>(
                  static_cast<const T *>(dy_match->DataPtr()),
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in, w_in,
                  c_out, c_in_g, k_h, k_w, stride_h, stride_w, pad_h, pad_w,
                  groups, h_out, w_out);
        },
        "CUDA NaiveConv2dBackwardWeight");
    return grad_weight;
  }

  if (groups == c_in && c_out == c_in && k_h == 3 && k_w == 3 && pad_h == 1 &&
      pad_w == 1 && stride_h == stride_w && (stride_h == 1 || stride_h == 2)) {
    const int n_blocks = ChooseDepthwiseNBlocks(n, c_in, out_hw);
    if (n_blocks > 1) {
      InvalidateDyPackHandoff();
    }
    float *partial =
        n_blocks > 1 ? static_cast<float *>(GetAuxWorkspace(
                           device, static_cast<size_t>(c_in * n_blocks * 9) *
                                       sizeof(float)))
                     : nullptr;
    const auto w_in_dm = ConvFastDivMod::Create(
        static_cast<uint32_t>(std::max<int64_t>(1, w_in)));
    const auto w_dm = ConvFastDivMod::Create(
        static_cast<uint32_t>(std::max<int64_t>(1, w_out)));
    const auto hw_dm = ConvFastDivMod::Create(
        static_cast<uint32_t>(std::max<int64_t>(1, out_hw)));
    const auto dy_addr = reinterpret_cast<uintptr_t>(dy_match->DataPtr());
    const auto x_addr = reinterpret_cast<uintptr_t>(input->DataPtr());
    const bool aligned16 = ((dy_addr & 15U) == 0U) && ((x_addr & 15U) == 0U);
    const bool aligned8 = ((dy_addr & 7U) == 0U) && ((x_addr & 7U) == 0U);
    const bool use_warp_small =
        (h_in <= 8 && w_in <= 8 && h_in > 0 && w_in > 0);
    const bool use_smem32 =
        (!use_warp_small && h_in <= 32 && w_in <= 32 && h_in > 0 && w_in > 0);
    const dim3 grid(static_cast<unsigned int>(c_in), n_blocks);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          constexpr bool kIsVecT = std::is_same_v<T, float> ||
                                   std::is_same_v<T, __nv_bfloat16> ||
                                   std::is_same_v<T, __half>;
          bool dispatched = false;
          if constexpr (kIsVecT) {
            const bool aligned4 =
                std::is_same_v<T, float> ? aligned16 : aligned8;
            if (stride_h == 1 && h_in == 8 && w_in == 8 && aligned16) {
              Depthwise3x3BwdWeightSubWarpVecStage1Kernel<T, 8>
                  <<<grid, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(dy_match->DataPtr()),
                      static_cast<const T *>(input->DataPtr()), partial,
                      static_cast<T *>(grad_weight->DataPtr()), n, c_in);
              dispatched = true;
            } else if (stride_h == 1 && h_in == 4 && w_in == 4 && aligned4) {
              Depthwise3x3BwdWeightSubWarpVecStage1Kernel<T, 4>
                  <<<grid, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(dy_match->DataPtr()),
                      static_cast<const T *>(input->DataPtr()), partial,
                      static_cast<T *>(grad_weight->DataPtr()), n, c_in);
              dispatched = true;
            } else if (h_in == 32 && w_in == 32 && aligned16 &&
                       ((stride_h == 1 && h_out == 32 && w_out == 32) ||
                        (stride_h == 2 && h_out == 16 && w_out == 16))) {
              if (stride_h == 1) {
                Depthwise3x3BwdWeightPlaneVecStage1Kernel<T, 32, 1>
                    <<<grid, 128, 0, stream>>>(
                        static_cast<const T *>(dy_match->DataPtr()),
                        static_cast<const T *>(input->DataPtr()), partial,
                        static_cast<T *>(grad_weight->DataPtr()), n, c_in);
              } else {
                Depthwise3x3BwdWeightPlaneVecStage1Kernel<T, 32, 2>
                    <<<grid, 128, 0, stream>>>(
                        static_cast<const T *>(dy_match->DataPtr()),
                        static_cast<const T *>(input->DataPtr()), partial,
                        static_cast<T *>(grad_weight->DataPtr()), n, c_in);
              }
              dispatched = true;
            } else if (h_in == 16 && w_in == 16 && aligned16 &&
                       ((stride_h == 1 && h_out == 16 && w_out == 16) ||
                        (stride_h == 2 && h_out == 8 && w_out == 8))) {
              if (stride_h == 1) {
                Depthwise3x3BwdWeightPlaneVecStage1Kernel<T, 16, 1>
                    <<<grid, kBlockSize, 0, stream>>>(
                        static_cast<const T *>(dy_match->DataPtr()),
                        static_cast<const T *>(input->DataPtr()), partial,
                        static_cast<T *>(grad_weight->DataPtr()), n, c_in);
              } else {
                Depthwise3x3BwdWeightPlaneVecStage1Kernel<T, 16, 2>
                    <<<grid, kBlockSize, 0, stream>>>(
                        static_cast<const T *>(dy_match->DataPtr()),
                        static_cast<const T *>(input->DataPtr()), partial,
                        static_cast<T *>(grad_weight->DataPtr()), n, c_in);
              }
              dispatched = true;
            }
          }
          if (dispatched) {
            // Handled by vectorized specialized Stage 1 kernel above.
          } else if (use_warp_small) {
            if (stride_h == 1) {
              Depthwise3x3BwdWeightWarpSmallStage1Kernel<T, 1>
                  <<<grid, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(dy_match->DataPtr()),
                      static_cast<const T *>(input->DataPtr()), partial,
                      static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in,
                      w_in, h_out, w_out, w_in_dm, w_dm);
            } else {
              Depthwise3x3BwdWeightWarpSmallStage1Kernel<T, 2>
                  <<<grid, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(dy_match->DataPtr()),
                      static_cast<const T *>(input->DataPtr()), partial,
                      static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in,
                      w_in, h_out, w_out, w_in_dm, w_dm);
            }
          } else if (use_smem32) {
            if (stride_h == 1) {
              Depthwise3x3BwdWeightSmem32Stage1Kernel<T, 1>
                  <<<grid, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(dy_match->DataPtr()),
                      static_cast<const T *>(input->DataPtr()), partial,
                      static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in,
                      w_in, h_out, w_out, w_in_dm, w_dm);
            } else {
              Depthwise3x3BwdWeightSmem32Stage1Kernel<T, 2>
                  <<<grid, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(dy_match->DataPtr()),
                      static_cast<const T *>(input->DataPtr()), partial,
                      static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in,
                      w_in, h_out, w_out, w_in_dm, w_dm);
            }
          } else if (stride_h == 1) {
            Depthwise3x3BwdWeightStage1Kernel<T, 1>
                <<<grid, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(dy_match->DataPtr()),
                    static_cast<const T *>(input->DataPtr()), partial,
                    static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in,
                    w_in, h_out, w_out, w_dm, hw_dm);
          } else {
            Depthwise3x3BwdWeightStage1Kernel<T, 2>
                <<<grid, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(dy_match->DataPtr()),
                    static_cast<const T *>(input->DataPtr()), partial,
                    static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in,
                    w_in, h_out, w_out, w_dm, hw_dm);
          }
          if (n_blocks > 1) {
            Depthwise3x3BwdWeightStage2Kernel<T>
                <<<static_cast<unsigned int>(c_in), 32, 0, stream>>>(
                    partial, static_cast<T *>(grad_weight->DataPtr()),
                    n_blocks);
          }
        },
        "CUDA Depthwise3x3BackwardWeight");
    return grad_weight;
  }

#ifdef USE_CUDNN
  const bool use_direct_1x1_lowp =
      (dtype != DataType::kFLOAT32 && groups == 1 && k_h == 1 && k_w == 1 &&
       stride_h == 1 && stride_w == 1 && pad_h == 0 && pad_w == 0);
  if (backend == autograd::Conv2dBackend::kCudnn && !use_direct_1x1_lowp) {
    cudnnHandle_t handle = GetCudnnHandle(device, stream);
    const CudnnConvKey key{
        device.index(),
        static_cast<int>(n),
        static_cast<int>(c_in),
        static_cast<int>(h_in),
        static_cast<int>(w_in),
        static_cast<int>(c_out),
        static_cast<int>(c_in_g),
        static_cast<int>(k_h),
        static_cast<int>(k_w),
        static_cast<int>(h_out),
        static_cast<int>(w_out),
        static_cast<int>(stride_h),
        static_cast<int>(stride_w),
        static_cast<int>(pad_h),
        static_cast<int>(pad_w),
        static_cast<int>(groups),
        static_cast<int>(dtype),
    };
    CudnnConvPlan &plan = GetCudnnConvPlan(key, dtype);
    if (!plan.has_bwd_filter) {
      int heur_count = 0;
      cudnnConvolutionBwdFilterAlgoPerf_t heur_results[8];
      CUDNN_CHECK(cudnnGetConvolutionBackwardFilterAlgorithm_v7(
          handle, plan.x_desc, plan.y_desc, plan.conv_desc, plan.w_desc, 8,
          &heur_count, heur_results));
      plan.bwd_filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0;
      plan.bwd_filter_ws = 0;
      bool picked_heur = false;
      size_t find_ws_bytes = 0;
      for (int i = 0; i < heur_count; ++i) {
        if (heur_results[i].status == CUDNN_STATUS_SUCCESS &&
            heur_results[i].memory <= kMaxCudnnWorkspaceBytes) {
          if (!picked_heur) {
            plan.bwd_filter_algo = heur_results[i].algo;
            plan.bwd_filter_ws = heur_results[i].memory;
            picked_heur = true;
          }
          if (heur_results[i].memory <= kMaxCudnnFindWorkspaceBytes) {
            find_ws_bytes = std::max(find_ws_bytes, heur_results[i].memory);
          }
        }
      }
      void *find_ws = GetScratchWorkspace(device, find_ws_bytes);
      int find_count = 0;
      cudnnConvolutionBwdFilterAlgoPerf_t find_results[8];
      const cudnnStatus_t find_st =
          cudnnFindConvolutionBackwardFilterAlgorithmEx(
              handle, plan.x_desc, input->DataPtr(), plan.y_desc,
              dy_match->DataPtr(), plan.conv_desc, plan.w_desc,
              grad_weight->DataPtr(), 8, &find_count, find_results, find_ws,
              find_ws_bytes);
      if (find_st == CUDNN_STATUS_SUCCESS) {
        for (int i = 0; i < find_count; ++i) {
          if (find_results[i].status == CUDNN_STATUS_SUCCESS &&
              find_results[i].memory <= kMaxCudnnWorkspaceBytes) {
            plan.bwd_filter_algo = find_results[i].algo;
            plan.bwd_filter_ws = find_results[i].memory;
            break;
          }
        }
      }
      CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
          handle, plan.x_desc, plan.y_desc, plan.conv_desc, plan.w_desc,
          plan.bwd_filter_algo, &plan.bwd_filter_ws));
      plan.has_bwd_filter = true;
    }
    void *ws = GetScratchWorkspace(device, plan.bwd_filter_ws);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionBackwardFilter(
        handle, &alpha, plan.x_desc, input->DataPtr(), plan.y_desc,
        dy_match->DataPtr(), plan.conv_desc, plan.bwd_filter_algo, ws,
        plan.bwd_filter_ws, &beta, plan.w_desc, grad_weight->DataPtr()));
    return grad_weight;
  }
#endif

  if (groups == c_in && c_out == c_in) {
    const int64_t total_w = c_in * k_h * k_w;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dBackwardWeightKernel<kBlockSize, T>
              <<<static_cast<int>(total_w), kBlockSize, 0, stream>>>(
                  static_cast<const T *>(dy_match->DataPtr()),
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()), n, c_in, h_in, w_in,
                  k_h, k_w, stride_h, stride_w, pad_h, pad_w, h_out, w_out);
        },
        "CUDA DepthwiseConv2dBackwardWeight");
    return grad_weight;
  }

  const size_t elem_bytes = kDataTypeToSize.at(dtype);
  const int64_t k_dim = c_in_g * k_h * k_w;
  const bool is_1x1_direct = (k_h == 1 && k_w == 1 && stride_h == 1 &&
                              stride_w == 1 && pad_h == 0 && pad_w == 0);

  const auto *x_bytes = static_cast<const uint8_t *>(input->DataPtr());
  const auto *dy_bytes = static_cast<const uint8_t *>(dy_match->DataPtr());
  auto *dw_bytes = static_cast<uint8_t *>(grad_weight->DataPtr());

  if (is_1x1_direct) {
    const size_t x_pack_bytes =
        static_cast<size_t>(n * c_in_g * in_hw) * elem_bytes;
    const size_t dy_pack_bytes =
        static_cast<size_t>(n * c_out_g * out_hw) * elem_bytes;
    const int64_t w_elems = c_out_g * c_in_g;
    const size_t partial_bytes =
        static_cast<size_t>(n) * static_cast<size_t>(w_elems) * sizeof(float);
    const size_t pack_traffic = (x_pack_bytes + dy_pack_bytes) * 2;
    const bool use_strided_bwd_w =
        (n > 1) && (out_hw >= 64) &&
        (dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16 ||
         dtype == DataType::kFLOAT16) &&
        (partial_bytes <= kMaxCudnnWorkspaceBytes) &&
        (partial_bytes * 2 < pack_traffic);
    if (use_strided_bwd_w) {
      float *partials =
          static_cast<float *>(GetScratchWorkspace(device, partial_bytes));
      const int red_blocks = static_cast<int>((w_elems + 31) / 32);
      const dim3 red_block(32, 8);
      for (int64_t g = 0; g < groups; ++g) {
        const void *x_g = x_bytes + (g * c_in_g * in_hw) * elem_bytes;
        const void *dy_g = dy_bytes + (g * c_out_g * out_hw) * elem_bytes;
        void *dw_g = dw_bytes + (g * w_elems) * elem_bytes;
        Dispatcher::Instance().Call<void>(
            {device.type(), "Gemm"}, device,
            GemmParams{
                .trans_a = GemmTranspose::kTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(c_in_g),
                .n = static_cast<int>(c_out_g),
                .k = static_cast<int>(out_hw),
                .A = x_g,
                .lda = static_cast<int>(in_hw),
                .B = dy_g,
                .ldb = static_cast<int>(out_hw),
                .C = partials,
                .ldc = static_cast<int>(c_in_g),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(n),
                .stride_a = c_in * in_hw,
                .stride_b = c_out * out_hw,
                .stride_c = w_elems,
                .input_dtype = dtype,
                .output_dtype = DataType::kFLOAT32,
            });
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              ReduceBatchedWeightGradKernel<T>
                  <<<red_blocks, red_block, 0, stream>>>(
                      partials, static_cast<T *>(dw_g), n, w_elems);
            },
            "CUDA Conv2dBackwardWeight 1x1 Reduce");
      }
      return grad_weight;
    }

    void *x_pack = GetScratchWorkspace(device, x_pack_bytes);
    void *dy_pack = GetAuxWorkspace(device, dy_pack_bytes);
    auto &handoff = GetDyPackHandoff();
    const bool reuse_dy_pack =
        (groups == 1) && handoff.valid &&
        (handoff.owner.lock().get() == dy_match.get()) &&
        (handoff.dy_ptr == dy_match->DataPtr()) &&
        (handoff.aux_ptr == dy_pack) && (handoff.stream == stream) &&
        (handoff.device_idx == device.index()) && (handoff.n == n) &&
        (handoff.c_out == c_out) && (handoff.out_hw == out_hw) &&
        (handoff.dtype == dtype);
    InvalidateDyPackHandoff();
    for (int64_t g = 0; g < groups; ++g) {
      const void *x_g = x_bytes + (g * c_in_g * in_hw) * elem_bytes;
      const void *dy_g = dy_bytes + (g * c_out_g * out_hw) * elem_bytes;
      void *dw_g = dw_bytes + (g * c_out_g * c_in_g) * elem_bytes;
      LaunchPackNCHWToCNHW(x_g, x_pack, dtype, n, c_in, c_in_g, in_hw, stream);
      if (!reuse_dy_pack) {
        LaunchPackNCHWToCNHW(dy_g, dy_pack, dtype, n, c_out, c_out_g, out_hw,
                             stream);
      }
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(c_in_g),
              .n = static_cast<int>(c_out_g),
              .k = static_cast<int>(n * out_hw),
              .A = x_pack,
              .lda = static_cast<int>(n * out_hw),
              .B = dy_pack,
              .ldb = static_cast<int>(n * out_hw),
              .C = dw_g,
              .ldc = static_cast<int>(c_in_g),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = 1,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });
    }
    return grad_weight;
  }

  const size_t per_sample_col_bytes =
      static_cast<size_t>(k_dim * out_hw) * elem_bytes;
  const int64_t max_chunk = std::max<int64_t>(
      1, static_cast<int64_t>(kMaxIm2ColWorkspaceBytes /
                              std::max<size_t>(1, per_sample_col_bytes)));
  const int64_t chunk_size = std::min<int64_t>(n, max_chunk);
  void *col_ws = GetScratchWorkspace(device, chunk_size * per_sample_col_bytes);
  void *dy_ws = GetAuxWorkspace(
      device, static_cast<size_t>(chunk_size * c_out_g * out_hw) * elem_bytes);

  for (int64_t n0 = 0; n0 < n; n0 += chunk_size) {
    const int64_t cur_b = std::min<int64_t>(chunk_size, n - n0);
    const float beta = (n0 == 0) ? 0.0f : 1.0f;
    const int64_t k_total = cur_b * out_hw;
    for (int64_t g = 0; g < groups; ++g) {
      const void *x_ng =
          x_bytes + ((n0 * c_in + g * c_in_g) * in_hw) * elem_bytes;
      const void *dy_ng =
          dy_bytes + ((n0 * c_out + g * c_out_g) * out_hw) * elem_bytes;
      void *dw_g = dw_bytes + (g * c_out_g * k_dim) * elem_bytes;

      const int64_t total_col = cur_b * k_dim * out_hw;
      const int col_blocks =
          static_cast<int>((total_col + kBlockSize - 1) / kBlockSize);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            BatchedIm2ColPackKDimKernel<T>
                <<<col_blocks, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(x_ng), static_cast<T *>(col_ws),
                    cur_b, c_in, c_in_g, h_in, w_in, k_h, k_w, stride_h,
                    stride_w, pad_h, pad_w, h_out, w_out);
          },
          "CUDA BatchedIm2ColPack BackwardWeight");
      LaunchPackNCHWToCNHW(dy_ng, dy_ws, dtype, cur_b, c_out, c_out_g, out_hw,
                           stream);

      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          GemmParams{
              .trans_a = GemmTranspose::kTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(k_dim),
              .n = static_cast<int>(c_out_g),
              .k = static_cast<int>(k_total),
              .A = col_ws,
              .lda = static_cast<int>(k_total),
              .B = dy_ws,
              .ldb = static_cast<int>(k_total),
              .C = dw_g,
              .ldc = static_cast<int>(k_dim),
              .alpha = 1.0f,
              .beta = beta,
              .batch_count = 1,
              .input_dtype = dtype,
              .output_dtype = dtype,
          });
    }
  }
  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  const auto shape = nn::ValidateNCHW(grad_output, "CUDA Conv2dBackwardBias");
  auto device = grad_output->GetDevice();
  auto dtype = grad_output->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{shape.c}, dtype, device);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        Conv2dBackwardBiasKernel<kBlockSize, T>
            <<<static_cast<int>(shape.c), kBlockSize, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_bias->DataPtr()), shape.n, shape.c,
                shape.h * shape.w);
      },
      "CUDA Conv2dBackwardBias");
  return grad_bias;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV2D_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CUDA_CONV2D_KERNEL
