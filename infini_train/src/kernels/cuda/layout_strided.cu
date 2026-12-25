#include <algorithm>
#include <cstdint>

#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/strided_kernel.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::layout {
namespace {
cudaStream_t StreamFor(Device device) {
  auto *stream = core::GetDeviceGuardImpl(device.type())->GetStream(device);
  return dynamic_cast<core::cuda::CudaStream *>(stream)->cuda_stream();
}
template <class Index>
__device__ void DecodeOffsets(Index i, const IndexMap &map, int64_t &a,
                              int64_t &b) {
  a = b = 0;
#pragma unroll 1
  for (int d = map.rank - 1; d > 0; --d) {
    const auto extent = static_cast<Index>(map.size[d]);
    auto pos = i % extent;
    i /= extent;
    a += pos * map.left[d];
    b += pos * map.right[d];
  }
  if (map.rank) {
    a += i * map.left[0];
    b += i * map.right[0];
  }
}
__device__ void Offsets(int64_t i, const IndexMap &map, int64_t &a,
                        int64_t &b) {
  if (map.count <= UINT32_MAX)
    DecodeOffsets(static_cast<uint32_t>(i), map, a, b);
  else
    DecodeOffsets(i, map, a, b);
}
int Blocks(int64_t n) {
  return static_cast<int>(std::min<int64_t>(1 + (n - 1) / 256, 65535));
}
__global__ void AttentionMaskEqualsZeroKernel(int64_t t, int64_t row_stride,
                                              int64_t col_stride,
                                              const float *src, float *dst) {
#pragma unroll 1
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < t * t;
       i += int64_t(gridDim.x) * blockDim.x) {
    dst[i] =
        src[(i / t) * row_stride + (i % t) * col_stride] == 0.f ? 1.f : 0.f;
  }
}
void AttentionMaskEqualsZero(Device device, int64_t t, int64_t row_stride,
                             int64_t col_stride, const float *src, float *dst) {
  AttentionMaskEqualsZeroKernel<<<Blocks(t * t), 256, 0, StreamFor(device)>>>(
      t, row_stride, col_stride, src, dst);
  CUDA_CHECK(cudaGetLastError());
}

// Bases are offset-adjusted device pointers. The table contains addresses only.
struct BatchAddresses {
  int64_t batch_stride[3], head_stride[3];
  uintptr_t start[3];
};
__global__ void MatrixBatchPointers(BatchAddresses bases, int64_t heads,
                                    int count, uintptr_t *pointers) {
#pragma unroll 1
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x) {
    for (int j = 0; j < 3; ++j)
      pointers[int64_t(j) * count + i] = bases.start[j] +
                                         (i / heads) * bases.batch_stride[j] +
                                         (i % heads) * bases.head_stride[j];
  }
}
void HeadBatchGemm(Device device, kernels::GemmParams p, int64_t heads,
                   const int64_t *batch_strides, const int64_t *head_strides) {
  const auto in = kDataTypeToSize.at(p.input_dtype),
             out = kDataTypeToSize.at(p.output_dtype);
  BatchAddresses bases{
      {batch_strides[0] * int64_t(in), batch_strides[1] * int64_t(in),
       batch_strides[2] * int64_t(out)},
      {head_strides[0] * int64_t(in), head_strides[1] * int64_t(in),
       head_strides[2] * int64_t(out)},
      {reinterpret_cast<uintptr_t>(p.A), reinterpret_cast<uintptr_t>(p.B),
       reinterpret_cast<uintptr_t>(p.C)}};
  Tensor table({3LL * p.batch_count}, DataType::kUINT64, device);
  auto *ptr = static_cast<uintptr_t *>(table.DataPtr());
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto blas =
      dynamic_cast<core::cuda::CudaBlasHandle *>(impl->GetBlasHandle(device))
          ->cublas_handle();
  MatrixBatchPointers<<<std::min<int64_t>((int64_t(p.batch_count) + 255) / 256,
                                          65535),
                        256, 0, StreamFor(device)>>>(bases, heads,
                                                     p.batch_count, ptr);
  CUDA_CHECK(cudaGetLastError());
  auto t = [](auto flag) {
    return flag == kernels::GemmTranspose::kTranspose ? CUBLAS_OP_T
                                                      : CUBLAS_OP_N;
  };
  auto dt = [](auto d) {
    return d == DataType::kBFLOAT16 ? CUDA_R_16BF : CUDA_R_32F;
  };
  CUBLAS_CHECK(cublasGemmBatchedEx(
      blas, t(p.trans_a), t(p.trans_b), p.m, p.n, p.k, &p.alpha,
      reinterpret_cast<const void *const *>(ptr), dt(p.input_dtype), p.lda,
      reinterpret_cast<const void *const *>(ptr + p.batch_count),
      dt(p.input_dtype), p.ldb, &p.beta,
      reinterpret_cast<void *const *>(ptr + 2LL * p.batch_count),
      dt(p.output_dtype), p.ldc, p.batch_count, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT));
}

template <class T>
__global__ void LayoutPointwiseKernel(IndexMap map, Pointwise op, const T *a,
                                      const T *b, T *dst) {
  namespace math = infini_train::common::cuda;
#pragma unroll 1
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < map.count; i += int64_t(gridDim.x) * blockDim.x) {
    int64_t x, y;
    Offsets(i, map, x, y);
    switch (op) {
      case Pointwise::kAdd:
        dst[i] = math::Add(a[x], b[y]);
        break;
      case Pointwise::kSub:
        dst[i] = math::Sub(a[x], b[y]);
        break;
      case Pointwise::kMul:
        dst[i] = math::Mul(a[x], b[y]);
        break;
      case Pointwise::kDiv:
        dst[i] = math::Div(a[x], b[y]);
        break;
      case Pointwise::kNeg:
        dst[i] = math::Neg(a[x]);
        break;
    }
  }
}
void PointwiseStrided(Device device, DataType dtype, IndexMap map, Pointwise op,
                      const void *a, const void *b, void *dst) {
  if (!map.count) return;
  const auto stream = StreamFor(device);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<class T>() {
        LayoutPointwiseKernel<<<Blocks(map.count), 256, 0, stream>>>(
            map, op, static_cast<const T *>(a), static_cast<const T *>(b),
            static_cast<T *>(dst));
      },
      "strided pointwise");
  CUDA_CHECK(cudaGetLastError());
}
template <class Dst, class Src>
__global__ void LayoutCastKernel(IndexMap map, const Src *src, Dst *dst) {
#pragma unroll 1
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < map.count; i += int64_t(gridDim.x) * blockDim.x) {
    int64_t from, unused;
    Offsets(i, map, from, unused);
    dst[i] = common::cuda::Cast<Dst>(src[from]);
  }
}
void CastStrided(Device device, DataType in, DataType out, IndexMap map,
                 const void *src, void *dst) {
  if (!map.count) return;
  const auto stream = StreamFor(device);
  using Types = DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>;
  core::cuda::DispatchCudaFunc<Types, Types>(
      {out, in},
      [=]<class D, class S>() {
        LayoutCastKernel<<<Blocks(map.count), 256, 0, stream>>>(
            map, static_cast<const S *>(src), static_cast<D *>(dst));
      },
      "strided cast");
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace
REGISTER_KERNEL(Device::DeviceType::kCUDA, AttentionMaskEqualsZero,
                AttentionMaskEqualsZero)
REGISTER_KERNEL(Device::DeviceType::kCUDA, HeadBatchGemm, HeadBatchGemm)
REGISTER_KERNEL(Device::DeviceType::kCUDA, CastStrided, CastStrided)

REGISTER_KERNEL(Device::DeviceType::kCUDA, PointwiseStrided, PointwiseStrided)
}  // namespace infini_train::layout
