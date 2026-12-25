#include "infini_train/src/kernels/common/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/kernels/common/vision_spatial.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {
using namespace vision;
constexpr int kThreads = 256;

cudaStream_t Stream(Device device) {
  return static_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

int Blocks(int64_t elements) {
  return static_cast<int>(
      std::min<int64_t>(65535, (elements + kThreads - 1) / kThreads));
}

template <class F>
__global__ void Each(int64_t count, F function) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    function(i);
}

template <class F>
void Launch(int64_t count, cudaStream_t stream, F function) {
  if (!count) return;
  Each<<<Blocks(count), kThreads, 0, stream>>>(count, function);
  CUDA_CHECK(cudaGetLastError());
}

__device__ double BlockSum(double value, double *scratch) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int offset = kThreads / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset)
      scratch[threadIdx.x] += scratch[threadIdx.x + offset];
    __syncthreads();
  }
  const double result = scratch[0];
  __syncthreads();
  return result;
}

void VisionActivation(Device device, ActivationArgs a) {
  Launch(a.count, Stream(device),
         [=] __device__(int64_t i) { Activate(a, i); });
}

void VisionPoolForward(Device device, PoolArgs a) {
  Launch(a.planes * a.oh * a.ow, Stream(device),
         [=] __device__(int64_t i) { PoolForwardAt(a, i); });
}
void VisionPoolBackward(Device device, PoolArgs a) {
  Launch(a.planes * a.h * a.w, Stream(device),
         [=] __device__(int64_t i) { PoolBackwardAt(a, i); });
}

// Each block owns a channel, so statistics and parameter gradients have a
// fixed summation order and never race against another block.
__global__ void NormForward(BatchNormArgs a) {
  __shared__ double scratch[kThreads];
  const int64_t c = blockIdx.x, m = a.n * a.spatial;
  double mean = a.running_mean[c], var = a.running_var[c];
  if (a.training) {
    double part = 0;
    for (int64_t j = threadIdx.x; j < m; j += blockDim.x) {
      const int64_t i = (j / a.spatial * a.c + c) * a.spatial + j % a.spatial;
      part += a.x[i];
    }
    mean = BlockSum(part, scratch) / m;
    part = 0;
    for (int64_t j = threadIdx.x; j < m; j += blockDim.x) {
      const int64_t i = (j / a.spatial * a.c + c) * a.spatial + j % a.spatial;
      const double delta = a.x[i] - mean;
      part += delta * delta;
    }
    const double centered = BlockSum(part, scratch);
    var = centered / m;
    if (threadIdx.x == 0) {
      a.running_mean[c] =
          (1 - a.momentum) * a.running_mean[c] + a.momentum * mean;
      a.running_var[c] =
          (1 - a.momentum) * a.running_var[c] + a.momentum * centered / (m - 1);
      if (c == 0) ++*a.batches;
    }
  }
  const float invstd = static_cast<float>(1.0 / sqrt(var + a.eps));
  if (threadIdx.x == 0) {
    a.mean[c] = static_cast<float>(mean);
    a.invstd[c] = invstd;
  }
  for (int64_t j = threadIdx.x; j < m; j += blockDim.x) {
    const int64_t i = (j / a.spatial * a.c + c) * a.spatial + j % a.spatial;
    a.y[i] = ((a.x[i] - static_cast<float>(mean)) * invstd) * a.weight[c] +
             a.bias[c];
  }
}

__global__ void NormBackward(BatchNormArgs a) {
  __shared__ double scratch[kThreads];
  const int64_t c = blockIdx.x, m = a.n * a.spatial;
  double db_part = 0, dw_part = 0;
  for (int64_t j = threadIdx.x; j < m; j += blockDim.x) {
    const int64_t i = (j / a.spatial * a.c + c) * a.spatial + j % a.spatial;
    const float normalized = (a.x[i] - a.mean[c]) * a.invstd[c];
    db_part += a.dy[i];
    dw_part += static_cast<double>(a.dy[i]) * normalized;
  }
  const double db = BlockSum(db_part, scratch);
  const double dw = BlockSum(dw_part, scratch);
  if (threadIdx.x == 0) {
    if (a.dw) a.dw[c] = static_cast<float>(dw);
    if (a.db) a.db[c] = static_cast<float>(db);
  }
  if (a.dx) {
    for (int64_t j = threadIdx.x; j < m; j += blockDim.x) {
      const int64_t i = (j / a.spatial * a.c + c) * a.spatial + j % a.spatial;
      const float normalized = (a.x[i] - a.mean[c]) * a.invstd[c];
      const double correction = a.training ? (db + normalized * dw) / m : 0;
      a.dx[i] = a.weight[c] * a.invstd[c] * (a.dy[i] - correction);
    }
  }
}
void BatchNorm2dForward(Device device, BatchNormArgs a) {
  NormForward<<<a.c, kThreads, 0, Stream(device)>>>(a);
  CUDA_CHECK(cudaGetLastError());
}
void BatchNorm2dBackward(Device device, BatchNormArgs a) {
  NormBackward<<<a.c, kThreads, 0, Stream(device)>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

__device__ float DepthwiseOutput(const ConvArgs &a, int64_t i) {
  const auto &s = a.shape;
  const int64_t ox = i % s.ow, oy = (i / s.ow) % s.oh;
  const int64_t c = (i / (s.oh * s.ow)) % s.cout,
                n = i / (s.cout * s.oh * s.ow);
  const int64_t in_channel = c / (s.cout / s.cin);
  float sum = a.bias ? a.bias[c] : 0;
  for (int64_t ky = 0; ky < s.k; ++ky) {
    const int64_t y = oy * s.stride - s.pad + ky;
    if (y < 0 || y >= s.h) continue;
    for (int64_t kx = 0; kx < s.k; ++kx) {
      const int64_t x = ox * s.stride - s.pad + kx;
      if (x >= 0 && x < s.w) {
        sum += a.x[((n * s.cin + in_channel) * s.h + y) * s.w + x] *
               a.weight[(c * s.k + ky) * s.k + kx];
      }
    }
  }
  return sum;
}

__device__ float DepthwiseInputGrad(const ConvArgs &a, int64_t i) {
  const auto &s = a.shape;
  const int64_t x = i % s.w, y = (i / s.w) % s.h;
  const int64_t c = (i / (s.h * s.w)) % s.cin, n = i / (s.cin * s.h * s.w);
  const int64_t multiplier = s.cout / s.cin;
  float sum = 0;
  for (int64_t oc = c * multiplier; oc < (c + 1) * multiplier; ++oc) {
    for (int64_t ky = 0; ky < s.k; ++ky) {
      const int64_t ry = y + s.pad - ky;
      if (ry < 0 || ry % s.stride || ry / s.stride >= s.oh) continue;
      for (int64_t kx = 0; kx < s.k; ++kx) {
        const int64_t rx = x + s.pad - kx;
        if (rx < 0 || rx % s.stride || rx / s.stride >= s.ow) continue;
        sum += a.dy[((n * s.cout + oc) * s.oh + ry / s.stride) * s.ow +
                    rx / s.stride] *
               a.weight[(oc * s.k + ky) * s.k + kx];
      }
    }
  }
  return sum;
}

__global__ void DepthwiseWeightGrad(ConvArgs a) {
  __shared__ double scratch[kThreads];
  const auto &s = a.shape;
  const int64_t coeff = blockIdx.x, kx = coeff % s.k, ky = (coeff / s.k) % s.k;
  const int64_t oc = coeff / (s.k * s.k), ic = oc / (s.cout / s.cin);
  const int64_t out_hw = s.oh * s.ow;
  double sum = 0;
  for (int64_t j = threadIdx.x; j < s.n * out_hw; j += blockDim.x) {
    const int64_t p = j % out_hw, n = j / out_hw;
    const int64_t y = p / s.ow * s.stride + ky - s.pad,
                  x = p % s.ow * s.stride + kx - s.pad;
    if (y >= 0 && y < s.h && x >= 0 && x < s.w) {
      sum += static_cast<double>(a.dy[(n * s.cout + oc) * out_hw + p]) *
             a.x[((n * s.cin + ic) * s.h + y) * s.w + x];
    }
  }
  sum = BlockSum(sum, scratch);
  if (threadIdx.x == 0) a.dw[coeff] = static_cast<float>(sum);
}

__global__ void BiasGrad(ConvArgs a) {
  __shared__ double scratch[kThreads];
  const auto &s = a.shape;
  const int64_t c = blockIdx.x, hw = s.oh * s.ow;
  double sum = 0;
  for (int64_t j = threadIdx.x; j < s.n * hw; j += blockDim.x) {
    sum += a.dy[(j / hw * s.cout + c) * hw + j % hw];
  }
  sum = BlockSum(sum, scratch);
  if (threadIdx.x == 0) a.db[c] = static_cast<float>(sum);
}

void GatherColumns(cudaStream_t stream, ConvShape s, const float *image,
                   float *cols, int64_t batch) {
  const int64_t rows = s.cin / s.groups * s.k * s.k, hw = s.oh * s.ow;
  Launch(batch * rows * hw, stream, [=] __device__(int64_t i) {
    const int64_t row = i / hw % rows, sample = i / (rows * hw);
    const int64_t p = i % hw, ky = (row / s.k) % s.k, kx = row % s.k;
    const int64_t y = p / s.ow * s.stride + ky - s.pad,
                  x = p % s.ow * s.stride + kx - s.pad;
    cols[i] =
        y >= 0 && y < s.h && x >= 0 && x < s.w
            ? image[((sample * s.cin + row / (s.k * s.k)) * s.h + y) * s.w + x]
            : 0;
  });
}

void FoldColumns(cudaStream_t stream, ConvShape s, const float *cols,
                 float *image, int64_t batch) {
  const int64_t cin = s.cin / s.groups, hw = s.oh * s.ow;
  Launch(batch * cin * s.h * s.w, stream, [=] __device__(int64_t i) {
    const int64_t x = i % s.w, y = (i / s.w) % s.h;
    const int64_t c = (i / (s.h * s.w)) % cin, n = i / (cin * s.h * s.w);
    float sum = 0;
    for (int64_t ky = 0; ky < s.k; ++ky) {
      const int64_t ry = y + s.pad - ky;
      if (ry < 0 || ry % s.stride || ry / s.stride >= s.oh) continue;
      for (int64_t kx = 0; kx < s.k; ++kx) {
        const int64_t rx = x + s.pad - kx;
        if (rx < 0 || rx % s.stride || rx / s.stride >= s.ow) continue;
        sum += cols[(((n * cin + c) * s.k + ky) * s.k + kx) * hw +
                    ry / s.stride * s.ow + rx / s.stride];
      }
    }
    image[((n * s.cin + c) * s.h + y) * s.w + x] = sum;
  });
}

void Multiply(Device device, GemmTranspose ta, GemmTranspose tb, int m, int n,
              int k, const float *a, int lda, int64_t sa, const float *b,
              int ldb, int64_t sb, float *c, int ldc, int64_t sc, int batch) {
  GemmParams p{};
  p.trans_a = ta;
  p.trans_b = tb;
  p.m = m;
  p.n = n;
  p.k = k;
  p.A = a;
  p.lda = lda;
  p.B = b;
  p.ldb = ldb;
  p.C = c;
  p.ldc = ldc;
  p.batch_count = batch;
  if (batch > 1) {
    p.stride_a = sa;
    p.stride_b = sb;
    p.stride_c = sc;
  }
  p.input_dtype = DataType::kFLOAT32;
  p.output_dtype = DataType::kFLOAT32;
  Gemm(device, p);
}

void GeneralConv(Device device, ConvArgs a, bool backward) {
  const auto &s = a.shape;
  const auto stream = Stream(device);
  const int64_t cin = s.cin / s.groups, cout = s.cout / s.groups;
  const int64_t rows = cin * s.k * s.k, hw = s.oh * s.ow,
                in_stride = s.cin * s.h * s.w;
  const int64_t out_stride = s.cout * hw, weight_size = cout * rows;
  const bool pointwise = s.k == 1 && s.stride == 1 && s.pad == 0;
  constexpr int64_t budget = (16 * 1024 * 1024) / sizeof(float);
  const int64_t scratch_per_image =
      (pointwise ? 0 : rows * hw) + (a.dw ? weight_size : 0);
  const int64_t chunk = std::min(
      s.n,
      std::max<int64_t>(1, budget / std::max<int64_t>(1, scratch_per_image)));
  std::unique_ptr<Tensor> column_storage, grad_storage;
  float *columns = nullptr, *per_image_dw = nullptr;
  if (!pointwise) {
    column_storage = std::make_unique<Tensor>(
        std::vector<int64_t>{chunk, rows, hw}, DataType::kFLOAT32, device);
    columns = static_cast<float *>(column_storage->DataPtr());
  }
  if (a.dw) {
    grad_storage = std::make_unique<Tensor>(
        std::vector<int64_t>{chunk, cout, rows}, DataType::kFLOAT32, device);
    per_image_dw = static_cast<float *>(grad_storage->DataPtr());
  }
  const auto normal = GemmTranspose::kNoTranspose,
             trans = GemmTranspose::kTranspose;
  const int64_t col_stride = pointwise ? in_stride : rows * hw;
  for (int64_t group = 0; group < s.groups; ++group) {
    const float *weight = a.weight + group * weight_size;
    for (int64_t first = 0; first < s.n; first += chunk) {
      const int64_t batch = std::min(chunk, s.n - first);
      const int64_t in_offset = first * in_stride + group * cin * s.h * s.w;
      const int64_t out_offset = first * out_stride + group * cout * hw;
      const float *x = a.x + in_offset, *col = pointwise ? x : columns;
      if (!pointwise && (!backward || a.dw))
        GatherColumns(stream, s, x, columns, batch);
      if (!backward) {
        Multiply(device, normal, normal, hw, cout, rows, col, hw, col_stride,
                 weight, rows, 0, a.y + out_offset, hw, out_stride, batch);
        continue;
      }
      const float *dy = a.dy + out_offset;
      if (a.dw) {
        // Each image writes its own matrix, then all images reduce in a fixed
        // order.
        Multiply(device, trans, normal, rows, cout, hw, col, hw, col_stride, dy,
                 hw, out_stride, per_image_dw, rows, weight_size, batch);
        float *dw = a.dw + group * weight_size;
        Launch(weight_size, stream, [=] __device__(int64_t i) {
          double sum = first == 0 ? 0 : dw[i];
          for (int64_t j = 0; j < batch; ++j)
            sum += per_image_dw[j * weight_size + i];
          dw[i] = static_cast<float>(sum);
        });
      }
      if (a.dx) {
        float *dx = a.dx + in_offset;
        Multiply(device, normal, trans, hw, rows, cout, dy, hw, out_stride,
                 weight, rows, 0, pointwise ? dx : columns, hw, col_stride,
                 batch);
        if (!pointwise) FoldColumns(stream, s, columns, dx, batch);
      }
    }
  }
  if (!backward && a.bias) {
    Launch(s.n * out_stride, stream,
           [=] __device__(int64_t i) { a.y[i] += a.bias[i / hw % s.cout]; });
  }
}

void Conv2dForward(Device device, ConvArgs a) {
  const auto &s = a.shape;
  if (s.groups == s.cin) {
    Launch(s.n * s.cout * s.oh * s.ow, Stream(device),
           [=] __device__(int64_t i) { a.y[i] = DepthwiseOutput(a, i); });
  } else {
    GeneralConv(device, a, false);
  }
}

void Conv2dBackward(Device device, ConvArgs a) {
  const auto &s = a.shape;
  const auto stream = Stream(device);
  if (s.groups == s.cin) {
    if (a.dx)
      Launch(s.n * s.cin * s.h * s.w, stream,
             [=] __device__(int64_t i) { a.dx[i] = DepthwiseInputGrad(a, i); });
    if (a.dw) {
      DepthwiseWeightGrad<<<s.cout * s.k * s.k, kThreads, 0, stream>>>(a);
      CUDA_CHECK(cudaGetLastError());
    }
  } else if (a.dx || a.dw) {
    GeneralConv(device, a, true);
  }
  if (a.db) {
    BiasGrad<<<s.cout, kThreads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
  }
}
}  // namespace
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_VISION(name)                               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, name, \
                  infini_train::kernels::cuda::name)
REGISTER_CUDA_VISION(Conv2dForward)
REGISTER_CUDA_VISION(Conv2dBackward)
REGISTER_CUDA_VISION(BatchNorm2dForward)
REGISTER_CUDA_VISION(BatchNorm2dBackward)
REGISTER_CUDA_VISION(VisionActivation)
REGISTER_CUDA_VISION(VisionPoolForward)
REGISTER_CUDA_VISION(VisionPoolBackward)
#undef REGISTER_CUDA_VISION
