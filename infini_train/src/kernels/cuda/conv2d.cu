#include "infini_train/src/kernels/common/conv2d.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
constexpr int kThreads = 256;

int Blocks(int64_t n) {
  return static_cast<int>(
      std::min<int64_t>((n + kThreads - 1) / kThreads, 65535));
}

cudaStream_t Stream(Device device) {
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *stream =
      dynamic_cast<core::cuda::CudaStream *>(impl->GetStream(device));
  CHECK(stream);
  return stream->cuda_stream();
}

cublasHandle_t Handle(Device device) {
  auto *impl = core::GetDeviceGuardImpl(device.type());
  auto *handle =
      dynamic_cast<core::cuda::CudaBlasHandle *>(impl->GetBlasHandle(device));
  CHECK(handle);
  return handle->cublas_handle();
}

int BlasInt(int64_t value) {
  CHECK_GT(value, 0);
  CHECK_LE(value, std::numeric_limits<int>::max());
  return static_cast<int>(value);
}

// Matrices are stored as row-major [channels, batch * spatial]. cuBLAS sees
// their transposes. Pedantic FP32 avoids TF32 even if the handle's math mode
// was modified by another operation.
void Gemm(cublasHandle_t handle, cublasOperation_t ta, cublasOperation_t tb,
          int m, int n, int k, const float *a, int lda, const float *b, int ldb,
          float *c, int ldc) {
  constexpr float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasGemmEx(handle, ta, tb, m, n, k, &alpha, a, CUDA_R_32F, lda,
                            b, CUDA_R_32F, ldb, &beta, c, CUDA_R_32F, ldc,
                            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}

void BatchedGemm(cublasHandle_t handle, cublasOperation_t tb, int m, int n,
                 int k, const float *a, int lda, int64_t stride_a,
                 const float *b, int ldb, float *c, int ldc, int64_t stride_c,
                 int batch) {
  constexpr float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_N, tb, m, n, k, &alpha, a, CUDA_R_32F, lda, stride_a, b,
      CUDA_R_32F, ldb, 0, &beta, c, CUDA_R_32F, ldc, stride_c, batch,
      CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}

// 前向按 [N, K, 空间] 存放每张图的矩阵。权重反向按 [K, N, 空间] 归约。
template <bool kImageMajor = false>
__global__ void Im2ColKernel(const float *x, float *col, Conv2dGeometry g,
                             int64_t group) {
  const int64_t count = g.n * g.k * g.spatial;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t plane = i / g.spatial, p = i % g.spatial;
    const int64_t n = kImageMajor ? plane / g.k : plane % g.n;
    const int64_t row = kImageMajor ? plane % g.k : plane / g.n;
    const int64_t ic = row / (g.kh * g.kw);
    const int64_t ky = (row / g.kw) % g.kh, kx = row % g.kw;
    const int64_t iy = (p / g.ow) * g.stride - g.padding + ky;
    const int64_t ix = (p % g.ow) * g.stride - g.padding + kx;
    col[i] =
        iy >= 0 && iy < g.h && ix >= 0 && ix < g.w
            ? x[((n * g.ci + group * g.ci_group + ic) * g.h + iy) * g.w + ix]
            : 0.0f;
  }
}

__global__ void PackGradKernel(const float *dy, float *packed, Conv2dGeometry g,
                               int64_t group) {
  const int64_t length = g.n * g.spatial;
  const int64_t count = g.co_group * length;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t oc = i / length, pos = i % length;
    const int64_t n = pos / g.spatial, p = pos % g.spatial;
    packed[i] = dy[(n * g.co + group * g.co_group + oc) * g.spatial + p];
  }
}

__global__ void AddBiasKernel(float *y, const float *bias, Conv2dGeometry g) {
  const int64_t count = g.n * g.co * g.spatial;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x)
    y[i] += bias[(i / g.spatial) % g.co];
}

// Gather contributions for each input element, avoiding racing atomics.
__global__ void Col2ImKernel(const float *col, float *dx, Conv2dGeometry g,
                             int64_t group) {
  const int64_t length = g.n * g.spatial;
  const int64_t count = g.n * g.ci_group * g.input_spatial;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t p = i % g.input_spatial, nc = i / g.input_spatial;
    const int64_t n = nc / g.ci_group, ic = nc % g.ci_group;
    const int64_t iy = p / g.w, ix = p % g.w;
    float sum = 0.0f;
    for (int64_t ky = 0; ky < g.kh; ++ky) {
      const int64_t yy = iy + g.padding - ky;
      if (yy < 0 || yy % g.stride != 0) continue;
      const int64_t oy = yy / g.stride;
      if (oy >= g.oh) continue;
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        const int64_t xx = ix + g.padding - kx;
        if (xx < 0 || xx % g.stride != 0) continue;
        const int64_t ox = xx / g.stride;
        if (ox < g.ow) {
          const int64_t row = (ic * g.kh + ky) * g.kw + kx;
          sum += col[row * length + n * g.spatial + oy * g.ow + ox];
        }
      }
    }
    dx[(n * g.ci + group * g.ci_group + ic) * g.input_spatial + p] = sum;
  }
}

__global__ void DepthForwardKernel(const float *x, const float *w,
                                   const float *bias, float *y,
                                   Conv2dGeometry g) {
  const int64_t count = g.n * g.co * g.spatial;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t p = i % g.spatial, nc = i / g.spatial;
    const int64_t n = nc / g.co, oc = nc % g.co;
    const int64_t oy = p / g.ow, ox = p % g.ow;
    const float *xi = x + (n * g.ci + oc / g.co_group) * g.input_spatial;
    const float *wi = w + oc * g.kh * g.kw;
    float sum = bias ? bias[oc] : 0.0f;
    for (int64_t ky = 0; ky < g.kh; ++ky) {
      const int64_t iy = oy * g.stride - g.padding + ky;
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        const int64_t ix = ox * g.stride - g.padding + kx;
        if (iy >= 0 && iy < g.h && ix >= 0 && ix < g.w)
          sum += xi[iy * g.w + ix] * wi[ky * g.kw + kx];
      }
    }
    y[i] = sum;
  }
}

__global__ void DepthInputKernel(const float *w, const float *dy, float *dx,
                                 Conv2dGeometry g) {
  const int64_t count = g.n * g.ci * g.input_spatial;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t p = i % g.input_spatial, nc = i / g.input_spatial;
    const int64_t n = nc / g.ci, ic = nc % g.ci;
    const int64_t iy = p / g.w, ix = p % g.w;
    float sum = 0.0f;
    for (int64_t m = 0; m < g.co_group; ++m) {
      const int64_t oc = ic * g.co_group + m;
      for (int64_t ky = 0; ky < g.kh; ++ky) {
        const int64_t yy = iy + g.padding - ky;
        if (yy < 0 || yy % g.stride != 0 || yy / g.stride >= g.oh) continue;
        for (int64_t kx = 0; kx < g.kw; ++kx) {
          const int64_t xx = ix + g.padding - kx;
          if (xx < 0 || xx % g.stride != 0 || xx / g.stride >= g.ow) continue;
          sum += w[(oc * g.kh + ky) * g.kw + kx] *
                 dy[(n * g.co + oc) * g.spatial + (yy / g.stride) * g.ow +
                    xx / g.stride];
        }
      }
    }
    dx[i] = sum;
  }
}

__global__ void DepthWeightKernel(const float *x, const float *dy, float *dw,
                                  Conv2dGeometry g) {
  using Reduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename Reduce::TempStorage storage;
  const int64_t wi = blockIdx.x;
  const int64_t oc = wi / (g.kh * g.kw), ky = (wi / g.kw) % g.kh,
                kx = wi % g.kw;
  float sum = 0.0f;
  for (int64_t pos = threadIdx.x; pos < g.n * g.spatial; pos += blockDim.x) {
    const int64_t n = pos / g.spatial, p = pos % g.spatial;
    const int64_t iy = (p / g.ow) * g.stride - g.padding + ky;
    const int64_t ix = (p % g.ow) * g.stride - g.padding + kx;
    if (iy >= 0 && iy < g.h && ix >= 0 && ix < g.w)
      sum += x[((n * g.ci + oc / g.co_group) * g.h + iy) * g.w + ix] *
             dy[(n * g.co + oc) * g.spatial + p];
  }
  sum = Reduce(storage).Sum(sum);
  if (threadIdx.x == 0) dw[wi] = sum;
}

__global__ void BiasGradKernel(const float *dy, float *db, int64_t n,
                               int64_t co, int64_t spatial) {
  using Reduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename Reduce::TempStorage storage;
  const int64_t oc = blockIdx.x;
  float sum = 0.0f;
  for (int64_t pos = threadIdx.x; pos < n * spatial; pos += blockDim.x)
    sum += dy[((pos / spatial) * co + oc) * spatial + pos % spatial];
  sum = Reduce(storage).Sum(sum);
  if (threadIdx.x == 0) db[oc] = sum;
}

std::shared_ptr<Tensor> Workspace(int64_t a, int64_t b, Device device) {
  return std::make_shared<Tensor>(std::vector<int64_t>{a, b},
                                  DataType::kFLOAT32, device);
}
}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride, int64_t padding,
                                      int64_t groups) {
  const Conv2dGeometry g(input->Dims(), weight->Dims(), stride, padding,
                         groups);
  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  const auto stream = Stream(device);
  auto out =
      std::make_shared<Tensor>(g.OutputDims(), DataType::kFLOAT32, device);
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *b = bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  auto *y = static_cast<float *>(out->DataPtr());
  if (g.depthwise) {
    DepthForwardKernel<<<Blocks(g.n * g.co * g.spatial), kThreads, 0, stream>>>(
        x, w, b, y, g);
  } else {
    const int p = BlasInt(g.spatial), o = BlasInt(g.co_group), k = BlasInt(g.k),
              batch = BlasInt(g.n);
    const int64_t columns_per_image = g.k * g.spatial;
    auto col =
        g.pointwise ? nullptr : Workspace(g.n, columns_per_image, device);
    const int64_t input_stride =
        col ? columns_per_image : g.ci * g.input_spatial;
    auto handle = Handle(device);
    for (int64_t group = 0; group < g.groups; ++group) {
      const float *matrix = x + group * g.ci_group * g.input_spatial;
      if (col) {
        auto *buffer = static_cast<float *>(col->DataPtr());
        Im2ColKernel<true>
            <<<Blocks(g.n * columns_per_image), kThreads, 0, stream>>>(
                x, buffer, g, group);
        matrix = buffer;
      }
      BatchedGemm(handle, CUBLAS_OP_N, p, o, k, matrix, p, input_stride,
                  w + group * g.co_group * g.k, k,
                  y + group * g.co_group * g.spatial, p, g.co * g.spatial,
                  batch);
    }
    if (b)
      AddBiasKernel<<<Blocks(g.n * g.co * g.spatial), kThreads, 0, stream>>>(
          y, b, g);
  }
  CUDA_CHECK(cudaGetLastError());
  return out;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight, const std::shared_ptr<Tensor> &grad,
    const std::vector<int64_t> &input_dims, int64_t stride, int64_t padding,
    int64_t groups) {
  const Conv2dGeometry g(input_dims, weight->Dims(), stride, padding, groups);
  const auto device = grad->GetDevice();
  core::DeviceGuard guard(device);
  const auto stream = Stream(device);
  auto out = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, device);
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *dy = static_cast<const float *>(grad->DataPtr());
  auto *dx = static_cast<float *>(out->DataPtr());
  if (g.depthwise) {
    DepthInputKernel<<<Blocks(g.n * g.ci * g.input_spatial), kThreads, 0,
                       stream>>>(w, dy, dx, g);
  } else if (g.pointwise) {
    const int p = BlasInt(g.spatial), o = BlasInt(g.co_group), k = BlasInt(g.k),
              batch = BlasInt(g.n);
    auto handle = Handle(device);
    for (int64_t group = 0; group < g.groups; ++group)
      BatchedGemm(
          handle, CUBLAS_OP_T, p, k, o, dy + group * g.co_group * g.spatial, p,
          g.co * g.spatial, w + group * g.co_group * g.k, k,
          dx + group * g.ci_group * g.spatial, p, g.ci * g.spatial, batch);
  } else {
    const int length = BlasInt(g.n * g.spatial), o = BlasInt(g.co_group),
              k = BlasInt(g.k);
    auto col = Workspace(g.k, length, device);
    auto packed = Workspace(g.co_group, length, device);
    auto *c = static_cast<float *>(col->DataPtr());
    auto *z = static_cast<float *>(packed->DataPtr());
    auto handle = Handle(device);
    for (int64_t group = 0; group < g.groups; ++group) {
      PackGradKernel<<<Blocks(g.co_group * length), kThreads, 0, stream>>>(
          dy, z, g, group);
      Gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, length, k, o, z, length,
           w + group * g.co_group * g.k, k, c, length);
      Col2ImKernel<<<Blocks(g.n * g.ci_group * g.input_spatial), kThreads, 0,
                     stream>>>(c, dx, g, group);
    }
  }
  CUDA_CHECK(cudaGetLastError());
  return out;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &grad,
    const std::vector<int64_t> &weight_dims, int64_t stride, int64_t padding,
    int64_t groups) {
  const Conv2dGeometry g(input->Dims(), weight_dims, stride, padding, groups);
  const auto device = grad->GetDevice();
  core::DeviceGuard guard(device);
  const auto stream = Stream(device);
  auto out = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32, device);
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *dy = static_cast<const float *>(grad->DataPtr());
  auto *dw = static_cast<float *>(out->DataPtr());
  if (g.depthwise) {
    DepthWeightKernel<<<BlasInt(g.co * g.kh * g.kw), kThreads, 0, stream>>>(
        x, dy, dw, g);
  } else {
    const int length = BlasInt(g.n * g.spatial), o = BlasInt(g.co_group),
              k = BlasInt(g.k);
    auto col = Workspace(g.k, length, device);
    auto packed = Workspace(g.co_group, length, device);
    auto *c = static_cast<float *>(col->DataPtr());
    auto *z = static_cast<float *>(packed->DataPtr());
    auto handle = Handle(device);
    for (int64_t group = 0; group < g.groups; ++group) {
      Im2ColKernel<<<Blocks(g.k * length), kThreads, 0, stream>>>(x, c, g,
                                                                  group);
      PackGradKernel<<<Blocks(g.co_group * length), kThreads, 0, stream>>>(
          dy, z, g, group);
      Gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, k, o, length, c, length, z, length,
           dw + group * g.co_group * g.k, k);
    }
  }
  CUDA_CHECK(cudaGetLastError());
  return out;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad) {
  const auto &d = grad->Dims();
  const auto device = grad->GetDevice();
  core::DeviceGuard guard(device);
  auto out = std::make_shared<Tensor>(std::vector<int64_t>{d[1]},
                                      DataType::kFLOAT32, device);
  BiasGradKernel<<<BlasInt(d[1]), kThreads, 0, Stream(device)>>>(
      static_cast<const float *>(grad->DataPtr()),
      static_cast<float *>(out->DataPtr()), d[0], d[1], d[2] * d[3]);
  CUDA_CHECK(cudaGetLastError());
  return out;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV2D_KERNEL(name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, name, \
                  infini_train::kernels::cuda::name)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackwardBias)
#undef REGISTER_CUDA_CONV2D_KERNEL
