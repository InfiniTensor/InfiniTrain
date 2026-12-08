#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <cub/block/block_reduce.cuh>
#ifdef USE_CUDNN
#include <cudnn.h>
#endif

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#ifdef USE_CUDNN
#include "infini_train/src/core/runtime/cuda/cuda_dnn_handle.h"
#endif
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

using TensorPtr = std::shared_ptr<Tensor>;
using Dims = std::vector<int64_t>;

constexpr int kReduceBlockSize = 256;
constexpr int64_t kMaxBlocksPerChannel = 32;
constexpr size_t kMaxIm2ColWorkspaceBytes = 64ULL * 1024ULL * 1024ULL;
#ifdef USE_CUDNN
constexpr size_t kMaxCudnnWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;
#endif

enum class ConvBackend {
  kCudnn,
  kGemm,
  kDirect,
};

struct Geometry {
  int64_t n;
  int64_t ci;
  int64_t co;
  int64_t h;
  int64_t w;
  int64_t oh;
  int64_t ow;
  int64_t kh;
  int64_t kw;
  int64_t sh;
  int64_t sw;
  int64_t ph;
  int64_t pw;
  int64_t groups;
  int64_t ig;
  int64_t og;
};

cudaStream_t GetCudaStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

ConvBackend ResolveConvBackend() {
  const char *env = std::getenv("INFINI_CONV_BACKEND");
  if (env == nullptr || env[0] == '\0') {
#ifdef USE_CUDNN
    return ConvBackend::kCudnn;
#else
    return ConvBackend::kGemm;
#endif
  }

  std::string value(env);
  for (char &ch : value) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }

  if (value == "cudnn") {
#ifdef USE_CUDNN
    return ConvBackend::kCudnn;
#else
    LOG(FATAL)
        << "INFINI_CONV_BACKEND=cudnn requested, but InfiniTrain was built "
           "with USE_CUDNN=OFF. Rebuild with -DUSE_CUDNN=ON or set "
           "INFINI_CONV_BACKEND=gemm|direct.";
#endif
  }
  if (value == "gemm") {
    return ConvBackend::kGemm;
  }
  if (value == "direct") {
    return ConvBackend::kDirect;
  }
  LOG(FATAL) << "Invalid INFINI_CONV_BACKEND='" << value
             << "'. Expected one of: cudnn, gemm, direct.";
  return ConvBackend::kGemm;  // unreachable
}

void CheckTensor4D(const TensorPtr &tensor, Device device, DataType dtype) {
  DCHECK(tensor != nullptr);
  DCHECK(tensor->GetDevice() == device);
  DCHECK(device.IsCUDA());
  DCHECK(tensor->IsContiguous());
  DCHECK_EQ(tensor->Dims().size(), 4);
  CHECK(tensor->Dtype() == dtype);
  for (int64_t d : tensor->Dims()) {
    CHECK_GT(d, 0);
  }
}

Geometry ParseGeometry(const TensorPtr &x, const TensorPtr &w,
                       const Dims &stride, const Dims &pad, int64_t groups) {
  DCHECK(x != nullptr && w != nullptr);
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  CheckTensor4D(x, device, dtype);
  CheckTensor4D(w, device, dtype);
  CHECK_EQ(stride.size(), 2);
  CHECK_EQ(pad.size(), 2);
  const auto &a = x->Dims();
  const auto &b = w->Dims();
  CHECK_GT(groups, 0);
  CHECK_EQ(a[1] % groups, 0);
  CHECK_EQ(b[0] % groups, 0);
  CHECK_EQ(b[1], a[1] / groups);
  for (int i = 0; i < 2; ++i) {
    CHECK_GT(stride[i], 0);
    CHECK_GE(pad[i], 0);
    CHECK_GE(a[i + 2] + 2 * pad[i], b[i + 2]);
  }
  return {a[0],
          a[1],
          b[0],
          a[2],
          a[3],
          (a[2] + 2 * pad[0] - b[2]) / stride[0] + 1,
          (a[3] + 2 * pad[1] - b[3]) / stride[1] + 1,
          b[2],
          b[3],
          stride[0],
          stride[1],
          pad[0],
          pad[1],
          groups,
          b[1],
          b[0] / groups};
}

Dims OutputDims(const Geometry &g) { return {g.n, g.co, g.oh, g.ow}; }

bool IsPointwise1x1(const Geometry &g) {
  return g.kh == 1 && g.kw == 1 && g.sh == 1 && g.sw == 1 && g.ph == 0 &&
         g.pw == 0 && g.groups == 1;
}

bool IsDepthwise(const Geometry &g) {
  return g.groups == g.ci && g.co == g.ci && g.groups > 1;
}

int64_t ChooseBlocksPerChannel(int64_t channels, int64_t spatial_count) {
  if (spatial_count < 4096 || channels >= 256) {
    return 1;
  }
  const int64_t work_blocks =
      (spatial_count + kReduceBlockSize * 4 - 1) / (kReduceBlockSize * 4);
  const int64_t max_for_grid = std::max<int64_t>(1, 4096 / channels);
  return std::min<int64_t>({kMaxBlocksPerChannel, work_blocks, max_for_grid});
}

// Row-major GEMM wrapper over framework column-major kernels::cuda::Gemm:
//   out[m, n] = alpha * op(lhs)[m, k] * op(rhs)[k, n] + beta * out[m, n]
void RowMajorGemm(Device device, bool trans_lhs, bool trans_rhs, int m, int n,
                  int k, const void *lhs, int ld_lhs, const void *rhs,
                  int ld_rhs, void *out, int ld_out, float alpha, float beta,
                  int batch_count, long long stride_lhs, long long stride_rhs,
                  long long stride_out, DataType dtype) {
  GemmParams p{};
  p.trans_a =
      trans_rhs ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose;
  p.trans_b =
      trans_lhs ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose;
  p.m = n;
  p.n = m;
  p.k = k;
  p.A = rhs;
  p.lda = ld_rhs;
  p.B = lhs;
  p.ldb = ld_lhs;
  p.C = out;
  p.ldc = ld_out;
  p.alpha = alpha;
  p.beta = beta;
  p.batch_count = batch_count;
  p.stride_a = batch_count > 1 ? stride_rhs : 0;
  p.stride_b = batch_count > 1 ? stride_lhs : 0;
  p.stride_c = batch_count > 1 ? stride_out : 0;
  p.input_dtype = dtype;
  p.output_dtype = dtype;
  kernels::cuda::Gemm(device, p);
}

__device__ __forceinline__ bool Inside(int64_t idx, int64_t limit) {
  return idx >= 0 && idx < limit;
}

// -----------------------------------------------------------------------------
// Shared helper kernels (bias add, NCHW <-> [C, B*HW] pack/unpack, bias grad)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void AddBiasKernel(T *__restrict__ y, const T *__restrict__ bias,
                              int64_t co, int64_t hw_out, int64_t total) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t c = (idx / hw_out) % co;
  y[idx] = common::cuda::Cast<T>(common::cuda::Cast<float>(y[idx]) +
                                 common::cuda::Cast<float>(bias[c]));
}

// Pack [B, C, HW] -> [C, B * HW]
template <typename T>
__global__ void PackNCHWToCBHWKernel(const T *__restrict__ src,
                                     T *__restrict__ dst, int64_t chunk_b,
                                     int64_t channels, int64_t hw,
                                     int64_t total) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t s = chunk_b * hw;
  const int64_t col = idx % s;
  const int64_t c = idx / s;
  const int64_t b = col / hw;
  const int64_t p = col % hw;
  dst[idx] = src[(b * channels + c) * hw + p];
}

// Unpack [C, B * HW] -> [B, C, HW], optionally adding bias[C]
template <typename T>
__global__ void UnpackCBHWToNCHWKernel(const T *__restrict__ src,
                                       const T *__restrict__ bias,
                                       T *__restrict__ dst, int64_t chunk_b,
                                       int64_t channels, int64_t hw,
                                       int64_t total) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t p = idx % hw;
  const int64_t tmp = idx / hw;
  const int64_t c = tmp % channels;
  const int64_t b = tmp / channels;
  const int64_t s = chunk_b * hw;
  float val = common::cuda::Cast<float>(src[c * s + b * hw + p]);
  if (bias != nullptr) {
    val += common::cuda::Cast<float>(bias[c]);
  }
  dst[idx] = common::cuda::Cast<T>(val);
}

template <int kBlockSize, typename T>
__global__ void Conv2dBackwardBiasSingleKernel(const T *__restrict__ dy,
                                               T *__restrict__ db, int64_t co,
                                               int64_t hw_out,
                                               int64_t spatial_total) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = blockIdx.x;
  double sum = 0.0;
  for (int64_t i = threadIdx.x; i < spatial_total; i += kBlockSize) {
    const int64_t n = i / hw_out;
    const int64_t p = i % hw_out;
    sum += common::cuda::Cast<double>(dy[(n * co + c) * hw_out + p]);
  }
  const double reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    db[c] = common::cuda::Cast<T>(reduced);
  }
}

template <int kBlockSize, typename T>
__global__ void Conv2dBackwardBiasPartialKernel(const T *__restrict__ dy,
                                                double *__restrict__ partials,
                                                int64_t co, int64_t hw_out,
                                                int64_t spatial_total,
                                                int64_t blocks_per_channel) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t bx = blockIdx.x;
  const int64_t c = blockIdx.y;
  const int64_t chunk =
      (spatial_total + blocks_per_channel - 1) / blocks_per_channel;
  const int64_t start = bx * chunk;
  const int64_t end =
      start + chunk < spatial_total ? start + chunk : spatial_total;

  double sum = 0.0;
  for (int64_t i = start + threadIdx.x; i < end; i += kBlockSize) {
    const int64_t n = i / hw_out;
    const int64_t p = i % hw_out;
    sum += common::cuda::Cast<double>(dy[(n * co + c) * hw_out + p]);
  }
  const double reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    partials[c * blocks_per_channel + bx] = reduced;
  }
}

template <typename T>
__global__ void Conv2dBackwardBiasFinalizeKernel(
    const double *__restrict__ partials, T *__restrict__ db, int64_t co,
    int64_t blocks_per_channel) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= co) {
    return;
  }
  double sum = 0.0;
  for (int64_t bx = 0; bx < blocks_per_channel; ++bx) {
    sum += partials[c * blocks_per_channel + bx];
  }
  db[c] = common::cuda::Cast<T>(sum);
}

TensorPtr Conv2dBackwardBiasReduce(const TensorPtr &dy) {
  const auto device = dy->GetDevice();
  const auto dtype = dy->Dtype();
  const auto &dims = dy->Dims();
  const int64_t n = dims[0];
  const int64_t co = dims[1];
  const int64_t hw_out = dims[2] * dims[3];
  const int64_t spatial_total = n * hw_out;

  const cudaStream_t stream = GetCudaStream(device);
  auto db = std::make_shared<Tensor>(Dims{co}, dtype, device);
  const int64_t blocks_per_channel = ChooseBlocksPerChannel(co, spatial_total);
  TensorPtr partials;
  if (blocks_per_channel > 1) {
    partials = std::make_shared<Tensor>(Dims{co, blocks_per_channel},
                                        DataType::kFLOAT64, device);
  }

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        const auto *dy_ptr = static_cast<const T *>(dy->DataPtr());
        auto *db_ptr = static_cast<T *>(db->DataPtr());
        if (blocks_per_channel == 1) {
          Conv2dBackwardBiasSingleKernel<kReduceBlockSize, T>
              <<<static_cast<unsigned int>(co), kReduceBlockSize, 0, stream>>>(
                  dy_ptr, db_ptr, co, hw_out, spatial_total);
          CUDA_CHECK(cudaGetLastError());
        } else {
          auto *partials_ptr = static_cast<double *>(partials->DataPtr());
          const dim3 grid(static_cast<unsigned int>(blocks_per_channel),
                          static_cast<unsigned int>(co));
          Conv2dBackwardBiasPartialKernel<kReduceBlockSize, T>
              <<<grid, kReduceBlockSize, 0, stream>>>(dy_ptr, partials_ptr, co,
                                                      hw_out, spatial_total,
                                                      blocks_per_channel);
          CUDA_CHECK(cudaGetLastError());

          const size_t fin_threads =
              common::cuda::ChooseBlockSize(static_cast<size_t>(co));
          const size_t fin_blocks =
              (static_cast<size_t>(co) + fin_threads - 1) / fin_threads;
          Conv2dBackwardBiasFinalizeKernel<T>
              <<<fin_blocks, fin_threads, 0, stream>>>(partials_ptr, db_ptr, co,
                                                       blocks_per_channel);
          CUDA_CHECK(cudaGetLastError());
        }
      },
      "CUDA Conv2dBackwardBias");
  return db;
}

// -----------------------------------------------------------------------------
// Route C: Direct reference CUDA kernels (no workspace)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void DirectForwardKernel(Geometry g, const T *__restrict__ x,
                                    const T *__restrict__ w,
                                    const T *__restrict__ bias,
                                    T *__restrict__ y, int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int64_t ox = idx % g.ow;
  const int64_t oy = (idx / g.ow) % g.oh;
  const int64_t o = (idx / (g.oh * g.ow)) % g.co;
  const int64_t n = idx / (g.oh * g.ow * g.co);
  const int64_t first = (o / g.og) * g.ig;
  float sum = 0.0f;
  for (int64_t c = 0; c < g.ig; ++c) {
    for (int64_t ky = 0; ky < g.kh; ++ky) {
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        const int64_t iy = oy * g.sh - g.ph + ky;
        const int64_t ix = ox * g.sw - g.pw + kx;
        if (Inside(iy, g.h) && Inside(ix, g.w)) {
          const float xv = common::cuda::Cast<float>(
              x[((n * g.ci + first + c) * g.h + iy) * g.w + ix]);
          const float wv = common::cuda::Cast<float>(
              w[((o * g.ig + c) * g.kh + ky) * g.kw + kx]);
          sum = fmaf(xv, wv, sum);
        }
      }
    }
  }
  if (bias != nullptr) {
    sum += common::cuda::Cast<float>(bias[o]);
  }
  y[idx] = common::cuda::Cast<T>(sum);
}

template <typename T>
__global__ void DirectInputGradKernel(Geometry g, const T *__restrict__ dy,
                                      const T *__restrict__ w,
                                      T *__restrict__ dx, int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int64_t ix = idx % g.w;
  const int64_t iy = (idx / g.w) % g.h;
  const int64_t c = (idx / (g.h * g.w)) % g.ci;
  const int64_t n = idx / (g.h * g.w * g.ci);
  const int64_t first = (c / g.ig) * g.og;
  const int64_t c_local = c % g.ig;
  float sum = 0.0f;
  for (int64_t o = first; o < first + g.og; ++o) {
    for (int64_t ky = 0; ky < g.kh; ++ky) {
      const int64_t yy = iy + g.ph - ky;
      if (yy < 0 || yy % g.sh != 0) {
        continue;
      }
      const int64_t oy = yy / g.sh;
      if (!Inside(oy, g.oh)) {
        continue;
      }
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        const int64_t xx = ix + g.pw - kx;
        if (xx < 0 || xx % g.sw != 0) {
          continue;
        }
        const int64_t ox = xx / g.sw;
        if (Inside(ox, g.ow)) {
          const float dyv = common::cuda::Cast<float>(
              dy[((n * g.co + o) * g.oh + oy) * g.ow + ox]);
          const float wv = common::cuda::Cast<float>(
              w[((o * g.ig + c_local) * g.kh + ky) * g.kw + kx]);
          sum = fmaf(dyv, wv, sum);
        }
      }
    }
  }
  dx[idx] = common::cuda::Cast<T>(sum);
}

template <int kBlockSize, typename T>
__global__ void DirectWeightGradKernel(Geometry g, const T *__restrict__ dy,
                                       const T *__restrict__ x,
                                       T *__restrict__ dw) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t i = blockIdx.x;
  const int64_t kx = i % g.kw;
  const int64_t ky = (i / g.kw) % g.kh;
  const int64_t o = i / (g.kw * g.kh * g.ig);
  const int64_t c = (o / g.og) * g.ig + (i / (g.kw * g.kh)) % g.ig;
  const int64_t spatial_total = g.n * g.oh * g.ow;

  double sum = 0.0;
  for (int64_t j = threadIdx.x; j < spatial_total; j += kBlockSize) {
    const int64_t ox = j % g.ow;
    const int64_t oy = (j / g.ow) % g.oh;
    const int64_t n = j / (g.oh * g.ow);
    const int64_t iy = oy * g.sh - g.ph + ky;
    const int64_t ix = ox * g.sw - g.pw + kx;
    if (Inside(iy, g.h) && Inside(ix, g.w)) {
      const double xv =
          common::cuda::Cast<double>(x[((n * g.ci + c) * g.h + iy) * g.w + ix]);
      const double dyv = common::cuda::Cast<double>(
          dy[((n * g.co + o) * g.oh + oy) * g.ow + ox]);
      sum += xv * dyv;
    }
  }
  const double reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    dw[i] = common::cuda::Cast<T>(reduced);
  }
}

// -----------------------------------------------------------------------------
// Route A: High-performance GEMM + im2col/col2im + Depthwise specialization
// -----------------------------------------------------------------------------

// Im2Col for a chunk of `chunk_b` samples starting at sample offset `x_chunk`:
// Output layout: col[groups, ig * kh * kw, chunk_b * oh * ow]
template <typename T>
__global__ void Im2ColChunkKernel(Geometry g, const T *__restrict__ x_chunk,
                                  T *__restrict__ col, int64_t chunk_b,
                                  int64_t total_col_elements) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_col_elements) {
    return;
  }
  const int64_t hw_out = g.oh * g.ow;
  const int64_t s = chunk_b * hw_out;
  const int64_t col_idx = idx % s;
  const int64_t row_idx = idx / s;

  const int64_t ox = col_idx % g.ow;
  const int64_t oy = (col_idx / g.ow) % g.oh;
  const int64_t b = col_idx / hw_out;

  const int64_t kx = row_idx % g.kw;
  const int64_t ky = (row_idx / g.kw) % g.kh;
  const int64_t c = row_idx / (g.kh * g.kw);  // in [0, ci)

  const int64_t iy = oy * g.sh - g.ph + ky;
  const int64_t ix = ox * g.sw - g.pw + kx;
  if (Inside(iy, g.h) && Inside(ix, g.w)) {
    col[idx] = x_chunk[((b * g.ci + c) * g.h + iy) * g.w + ix];
  } else {
    col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

// Gather-based Col2Im for a chunk of `chunk_b` samples (zero atomics,
// coalesced writes to dx_chunk).
template <typename T>
__global__ void Col2ImChunkKernel(Geometry g, const T *__restrict__ col,
                                  T *__restrict__ dx_chunk, int64_t chunk_b,
                                  int64_t total_in_elements) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_in_elements) {
    return;
  }
  const int64_t ix = idx % g.w;
  const int64_t iy = (idx / g.w) % g.h;
  const int64_t tmp = idx / (g.h * g.w);
  const int64_t c = tmp % g.ci;
  const int64_t b = tmp / g.ci;

  const int64_t hw_out = g.oh * g.ow;
  const int64_t s = chunk_b * hw_out;
  const int64_t b_offset = b * hw_out;
  const int64_t c_row_base = c * g.kh * g.kw;

  float sum = 0.0f;
  for (int64_t ky = 0; ky < g.kh; ++ky) {
    const int64_t yy = iy + g.ph - ky;
    if (yy < 0 || yy % g.sh != 0) {
      continue;
    }
    const int64_t oy = yy / g.sh;
    if (!Inside(oy, g.oh)) {
      continue;
    }
    for (int64_t kx = 0; kx < g.kw; ++kx) {
      const int64_t xx = ix + g.pw - kx;
      if (xx < 0 || xx % g.sw != 0) {
        continue;
      }
      const int64_t ox = xx / g.sw;
      if (Inside(ox, g.ow)) {
        const int64_t row = c_row_base + ky * g.kw + kx;
        const int64_t col_pos = b_offset + oy * g.ow + ox;
        sum += common::cuda::Cast<float>(col[row * s + col_pos]);
      }
    }
  }
  dx_chunk[idx] = common::cuda::Cast<T>(sum);
}

// Depthwise forward: groups == ci == co
template <typename T, int kFixedKernel>
__global__ void DepthwiseForwardKernel(Geometry g, const T *__restrict__ x,
                                       const T *__restrict__ w,
                                       const T *__restrict__ bias,
                                       T *__restrict__ y, int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int64_t ox = idx % g.ow;
  const int64_t oy = (idx / g.ow) % g.oh;
  const int64_t tmp = idx / (g.oh * g.ow);
  const int64_t c = tmp % g.co;
  const int64_t n = tmp / g.co;

  const int64_t x_base = (n * g.ci + c) * g.h * g.w;
  const int64_t w_base = c * g.kh * g.kw;
  const int64_t iy_base = oy * g.sh - g.ph;
  const int64_t ix_base = ox * g.sw - g.pw;

  float sum = 0.0f;
  if constexpr (kFixedKernel > 0) {
#pragma unroll
    for (int ky = 0; ky < kFixedKernel; ++ky) {
      const int64_t iy = iy_base + ky;
      if (Inside(iy, g.h)) {
#pragma unroll
        for (int kx = 0; kx < kFixedKernel; ++kx) {
          const int64_t ix = ix_base + kx;
          if (Inside(ix, g.w)) {
            const float xv =
                common::cuda::Cast<float>(x[x_base + iy * g.w + ix]);
            const float wv =
                common::cuda::Cast<float>(w[w_base + ky * kFixedKernel + kx]);
            sum = fmaf(xv, wv, sum);
          }
        }
      }
    }
  } else {
    for (int64_t ky = 0; ky < g.kh; ++ky) {
      const int64_t iy = iy_base + ky;
      if (!Inside(iy, g.h)) {
        continue;
      }
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        const int64_t ix = ix_base + kx;
        if (Inside(ix, g.w)) {
          const float xv = common::cuda::Cast<float>(x[x_base + iy * g.w + ix]);
          const float wv =
              common::cuda::Cast<float>(w[w_base + ky * g.kw + kx]);
          sum = fmaf(xv, wv, sum);
        }
      }
    }
  }
  if (bias != nullptr) {
    sum += common::cuda::Cast<float>(bias[c]);
  }
  y[idx] = common::cuda::Cast<T>(sum);
}

// Depthwise backward input: groups == ci == co
template <typename T, int kFixedKernel>
__global__ void DepthwiseInputGradKernel(Geometry g, const T *__restrict__ dy,
                                         const T *__restrict__ w,
                                         T *__restrict__ dx, int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int64_t ix = idx % g.w;
  const int64_t iy = (idx / g.w) % g.h;
  const int64_t tmp = idx / (g.h * g.w);
  const int64_t c = tmp % g.ci;
  const int64_t n = tmp / g.ci;

  const int64_t dy_base = (n * g.co + c) * g.oh * g.ow;
  const int64_t w_base = c * g.kh * g.kw;

  float sum = 0.0f;
  if constexpr (kFixedKernel > 0) {
#pragma unroll
    for (int ky = 0; ky < kFixedKernel; ++ky) {
      const int64_t yy = iy + g.ph - ky;
      if (yy >= 0 && yy % g.sh == 0) {
        const int64_t oy = yy / g.sh;
        if (Inside(oy, g.oh)) {
#pragma unroll
          for (int kx = 0; kx < kFixedKernel; ++kx) {
            const int64_t xx = ix + g.pw - kx;
            if (xx >= 0 && xx % g.sw == 0) {
              const int64_t ox = xx / g.sw;
              if (Inside(ox, g.ow)) {
                const float dyv =
                    common::cuda::Cast<float>(dy[dy_base + oy * g.ow + ox]);
                const float wv = common::cuda::Cast<float>(
                    w[w_base + ky * kFixedKernel + kx]);
                sum = fmaf(dyv, wv, sum);
              }
            }
          }
        }
      }
    }
  } else {
    for (int64_t ky = 0; ky < g.kh; ++ky) {
      const int64_t yy = iy + g.ph - ky;
      if (yy < 0 || yy % g.sh != 0) {
        continue;
      }
      const int64_t oy = yy / g.sh;
      if (!Inside(oy, g.oh)) {
        continue;
      }
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        const int64_t xx = ix + g.pw - kx;
        if (xx < 0 || xx % g.sw != 0) {
          continue;
        }
        const int64_t ox = xx / g.sw;
        if (Inside(ox, g.ow)) {
          const float dyv =
              common::cuda::Cast<float>(dy[dy_base + oy * g.ow + ox]);
          const float wv =
              common::cuda::Cast<float>(w[w_base + ky * g.kw + kx]);
          sum = fmaf(dyv, wv, sum);
        }
      }
    }
  }
  dx[idx] = common::cuda::Cast<T>(sum);
}

// Depthwise backward weight: 1 block per weight element (or split across
// spatial dimension when weight count is small).
template <int kBlockSize, typename T>
__global__ void DepthwiseWeightGradSingleKernel(Geometry g,
                                                const T *__restrict__ dy,
                                                const T *__restrict__ x,
                                                T *__restrict__ dw) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t w_idx = blockIdx.x;
  const int64_t kx = w_idx % g.kw;
  const int64_t ky = (w_idx / g.kw) % g.kh;
  const int64_t c = w_idx / (g.kh * g.kw);
  const int64_t hw_out = g.oh * g.ow;
  const int64_t spatial_total = g.n * hw_out;

  double sum = 0.0;
  for (int64_t j = threadIdx.x; j < spatial_total; j += kBlockSize) {
    const int64_t n = j / hw_out;
    const int64_t rem = j % hw_out;
    const int64_t oy = rem / g.ow;
    const int64_t ox = rem % g.ow;
    const int64_t iy = oy * g.sh - g.ph + ky;
    const int64_t ix = ox * g.sw - g.pw + kx;
    if (Inside(iy, g.h) && Inside(ix, g.w)) {
      const double xv =
          common::cuda::Cast<double>(x[((n * g.ci + c) * g.h + iy) * g.w + ix]);
      const double dyv =
          common::cuda::Cast<double>(dy[(n * g.co + c) * hw_out + rem]);
      sum += xv * dyv;
    }
  }
  const double reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    dw[w_idx] = common::cuda::Cast<T>(reduced);
  }
}

template <int kBlockSize, typename T>
__global__ void DepthwiseWeightGradPartialKernel(Geometry g,
                                                 const T *__restrict__ dy,
                                                 const T *__restrict__ x,
                                                 double *__restrict__ partials,
                                                 int64_t blocks_per_weight) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t bx = blockIdx.x;
  const int64_t w_idx = blockIdx.y;
  const int64_t kx = w_idx % g.kw;
  const int64_t ky = (w_idx / g.kw) % g.kh;
  const int64_t c = w_idx / (g.kh * g.kw);
  const int64_t hw_out = g.oh * g.ow;
  const int64_t spatial_total = g.n * hw_out;
  const int64_t chunk =
      (spatial_total + blocks_per_weight - 1) / blocks_per_weight;
  const int64_t start = bx * chunk;
  const int64_t end =
      start + chunk < spatial_total ? start + chunk : spatial_total;

  double sum = 0.0;
  for (int64_t j = start + threadIdx.x; j < end; j += kBlockSize) {
    const int64_t n = j / hw_out;
    const int64_t rem = j % hw_out;
    const int64_t oy = rem / g.ow;
    const int64_t ox = rem % g.ow;
    const int64_t iy = oy * g.sh - g.ph + ky;
    const int64_t ix = ox * g.sw - g.pw + kx;
    if (Inside(iy, g.h) && Inside(ix, g.w)) {
      const double xv =
          common::cuda::Cast<double>(x[((n * g.ci + c) * g.h + iy) * g.w + ix]);
      const double dyv =
          common::cuda::Cast<double>(dy[(n * g.co + c) * hw_out + rem]);
      sum += xv * dyv;
    }
  }
  const double reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    partials[w_idx * blocks_per_weight + bx] = reduced;
  }
}

template <typename T>
__global__ void DepthwiseWeightGradFinalizeKernel(
    const double *__restrict__ partials, T *__restrict__ dw,
    int64_t num_weights, int64_t blocks_per_weight) {
  const int64_t w_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (w_idx >= num_weights) {
    return;
  }
  double sum = 0.0;
  for (int64_t bx = 0; bx < blocks_per_weight; ++bx) {
    sum += partials[w_idx * blocks_per_weight + bx];
  }
  dw[w_idx] = common::cuda::Cast<T>(sum);
}

int64_t ComputeBatchChunkSize(int64_t n, size_t bytes_per_sample) {
  if (bytes_per_sample == 0) {
    return n;
  }
  const int64_t max_chunk = std::max<int64_t>(
      1, static_cast<int64_t>(kMaxIm2ColWorkspaceBytes / bytes_per_sample));
  return std::min(n, max_chunk);
}

TensorPtr Conv2dForwardGemm(const Geometry &g, const TensorPtr &x,
                            const TensorPtr &w, const TensorPtr &b) {
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  const size_t elem_size = kDataTypeToSize.at(dtype);
  const cudaStream_t stream = GetCudaStream(device);
  auto y = std::make_shared<Tensor>(OutputDims(g), dtype, device);

  // 1) Depthwise specialization
  if (IsDepthwise(g)) {
    const int64_t count = y->NumElements();
    const size_t threads =
        common::cuda::ChooseBlockSize(static_cast<size_t>(count));
    const size_t blocks = (static_cast<size_t>(count) + threads - 1) / threads;
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          const auto *x_ptr = static_cast<const T *>(x->DataPtr());
          const auto *w_ptr = static_cast<const T *>(w->DataPtr());
          const auto *b_ptr =
              b ? static_cast<const T *>(b->DataPtr()) : nullptr;
          auto *y_ptr = static_cast<T *>(y->DataPtr());
          if (g.kh == 3 && g.kw == 3) {
            DepthwiseForwardKernel<T, 3><<<blocks, threads, 0, stream>>>(
                g, x_ptr, w_ptr, b_ptr, y_ptr, count);
          } else {
            DepthwiseForwardKernel<T, 0><<<blocks, threads, 0, stream>>>(
                g, x_ptr, w_ptr, b_ptr, y_ptr, count);
          }
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Conv2dForward(depthwise)");
    return y;
  }

  const int64_t hw_out = g.oh * g.ow;

  // 2) 1x1 pointwise zero-copy strided-batched GEMM
  if (IsPointwise1x1(g)) {
    RowMajorGemm(device, false, false, static_cast<int>(g.co),
                 static_cast<int>(hw_out), static_cast<int>(g.ci), w->DataPtr(),
                 static_cast<int>(g.ci), x->DataPtr(), static_cast<int>(hw_out),
                 y->DataPtr(), static_cast<int>(hw_out), 1.0f, 0.0f,
                 static_cast<int>(g.n), 0LL,
                 static_cast<long long>(g.ci * hw_out),
                 static_cast<long long>(g.co * hw_out), dtype);
    if (b != nullptr) {
      const int64_t total = y->NumElements();
      const size_t threads =
          common::cuda::ChooseBlockSize(static_cast<size_t>(total));
      const size_t blocks =
          (static_cast<size_t>(total) + threads - 1) / threads;
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            AddBiasKernel<T><<<blocks, threads, 0, stream>>>(
                static_cast<T *>(y->DataPtr()),
                static_cast<const T *>(b->DataPtr()), g.co, hw_out, total);
            CUDA_CHECK(cudaGetLastError());
          },
          "CUDA Conv2dForward(1x1 add_bias)");
    }
    return y;
  }

  // 3) General & grouped conv: batch-chunked im2col + strided-batched GEMM
  const int64_t k_g = g.ig * g.kh * g.kw;
  const size_t col_bytes_per_sample =
      static_cast<size_t>(g.ci * g.kh * g.kw * hw_out) * elem_size;
  const size_t y_bytes_per_sample =
      static_cast<size_t>(g.co * hw_out) * elem_size;
  const int64_t chunk_cap =
      ComputeBatchChunkSize(g.n, col_bytes_per_sample + y_bytes_per_sample);

  auto col = std::make_shared<Tensor>(Dims{g.groups, k_g, chunk_cap * hw_out},
                                      dtype, device);
  TensorPtr y_packed;
  if (chunk_cap > 1) {
    y_packed =
        std::make_shared<Tensor>(Dims{g.co, chunk_cap * hw_out}, dtype, device);
  }

  const auto *x_base = static_cast<const char *>(x->DataPtr());
  auto *y_base = static_cast<char *>(y->DataPtr());
  const size_t x_sample_bytes =
      static_cast<size_t>(g.ci * g.h * g.w) * elem_size;
  const size_t y_sample_bytes = static_cast<size_t>(g.co * hw_out) * elem_size;

  for (int64_t b_start = 0; b_start < g.n; b_start += chunk_cap) {
    const int64_t chunk_b = std::min(chunk_cap, g.n - b_start);
    const int64_t s = chunk_b * hw_out;
    const int64_t total_col = g.ci * g.kh * g.kw * s;
    const void *x_chunk_ptr =
        x_base + static_cast<size_t>(b_start) * x_sample_bytes;
    void *y_chunk_ptr = y_base + static_cast<size_t>(b_start) * y_sample_bytes;
    void *y_gemm_ptr = chunk_b > 1 ? y_packed->DataPtr() : y_chunk_ptr;

    const size_t col_threads =
        common::cuda::ChooseBlockSize(static_cast<size_t>(total_col));
    const size_t col_blocks =
        (static_cast<size_t>(total_col) + col_threads - 1) / col_threads;
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          Im2ColChunkKernel<T><<<col_blocks, col_threads, 0, stream>>>(
              g, static_cast<const T *>(x_chunk_ptr),
              static_cast<T *>(col->DataPtr()), chunk_b, total_col);
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Conv2dForward(im2col)");

    RowMajorGemm(device, false, false, static_cast<int>(g.og),
                 static_cast<int>(s), static_cast<int>(k_g), w->DataPtr(),
                 static_cast<int>(k_g), col->DataPtr(), static_cast<int>(s),
                 y_gemm_ptr, static_cast<int>(s), 1.0f, 0.0f,
                 static_cast<int>(g.groups), static_cast<long long>(g.og * k_g),
                 static_cast<long long>(k_g * s),
                 static_cast<long long>(g.og * s), dtype);

    const int64_t chunk_y_elems = chunk_b * g.co * hw_out;
    if (chunk_b > 1) {
      const size_t unpack_threads =
          common::cuda::ChooseBlockSize(static_cast<size_t>(chunk_y_elems));
      const size_t unpack_blocks =
          (static_cast<size_t>(chunk_y_elems) + unpack_threads - 1) /
          unpack_threads;
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            UnpackCBHWToNCHWKernel<T>
                <<<unpack_blocks, unpack_threads, 0, stream>>>(
                    static_cast<const T *>(y_packed->DataPtr()),
                    b ? static_cast<const T *>(b->DataPtr()) : nullptr,
                    static_cast<T *>(y_chunk_ptr), chunk_b, g.co, hw_out,
                    chunk_y_elems);
            CUDA_CHECK(cudaGetLastError());
          },
          "CUDA Conv2dForward(unpack)");
    } else if (b != nullptr) {
      const size_t bias_threads =
          common::cuda::ChooseBlockSize(static_cast<size_t>(chunk_y_elems));
      const size_t bias_blocks =
          (static_cast<size_t>(chunk_y_elems) + bias_threads - 1) /
          bias_threads;
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            AddBiasKernel<T><<<bias_blocks, bias_threads, 0, stream>>>(
                static_cast<T *>(y_chunk_ptr),
                static_cast<const T *>(b->DataPtr()), g.co, hw_out,
                chunk_y_elems);
            CUDA_CHECK(cudaGetLastError());
          },
          "CUDA Conv2dForward(add_bias)");
    }
  }
  return y;
}

TensorPtr Conv2dBackwardInputGemm(const Geometry &g, const TensorPtr &dy,
                                  const TensorPtr &w, const TensorPtr &x) {
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  const size_t elem_size = kDataTypeToSize.at(dtype);
  const cudaStream_t stream = GetCudaStream(device);
  auto dx = std::make_shared<Tensor>(x->Dims(), dtype, device);

  // 1) Depthwise specialization
  if (IsDepthwise(g)) {
    const int64_t count = dx->NumElements();
    const size_t threads =
        common::cuda::ChooseBlockSize(static_cast<size_t>(count));
    const size_t blocks = (static_cast<size_t>(count) + threads - 1) / threads;
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          const auto *dy_ptr = static_cast<const T *>(dy->DataPtr());
          const auto *w_ptr = static_cast<const T *>(w->DataPtr());
          auto *dx_ptr = static_cast<T *>(dx->DataPtr());
          if (g.kh == 3 && g.kw == 3) {
            DepthwiseInputGradKernel<T, 3><<<blocks, threads, 0, stream>>>(
                g, dy_ptr, w_ptr, dx_ptr, count);
          } else {
            DepthwiseInputGradKernel<T, 0><<<blocks, threads, 0, stream>>>(
                g, dy_ptr, w_ptr, dx_ptr, count);
          }
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Conv2dBackwardInput(depthwise)");
    return dx;
  }

  const int64_t hw_out = g.oh * g.ow;

  // 2) 1x1 pointwise zero-copy strided-batched GEMM
  if (IsPointwise1x1(g)) {
    RowMajorGemm(device, true, false, static_cast<int>(g.ci),
                 static_cast<int>(hw_out), static_cast<int>(g.co), w->DataPtr(),
                 static_cast<int>(g.ci), dy->DataPtr(),
                 static_cast<int>(hw_out), dx->DataPtr(),
                 static_cast<int>(hw_out), 1.0f, 0.0f, static_cast<int>(g.n),
                 0LL, static_cast<long long>(g.co * hw_out),
                 static_cast<long long>(g.ci * hw_out), dtype);
    return dx;
  }

  // 3) General & grouped conv: batch-chunked GEMM + gather col2im
  const int64_t k_g = g.ig * g.kh * g.kw;
  const size_t col_bytes_per_sample =
      static_cast<size_t>(g.ci * g.kh * g.kw * hw_out) * elem_size;
  const size_t dy_bytes_per_sample =
      static_cast<size_t>(g.co * hw_out) * elem_size;
  const int64_t chunk_cap =
      ComputeBatchChunkSize(g.n, col_bytes_per_sample + dy_bytes_per_sample);

  auto col = std::make_shared<Tensor>(Dims{g.groups, k_g, chunk_cap * hw_out},
                                      dtype, device);
  TensorPtr dy_packed;
  if (chunk_cap > 1) {
    dy_packed =
        std::make_shared<Tensor>(Dims{g.co, chunk_cap * hw_out}, dtype, device);
  }

  const auto *dy_base = static_cast<const char *>(dy->DataPtr());
  auto *dx_base = static_cast<char *>(dx->DataPtr());
  const size_t dy_sample_bytes = static_cast<size_t>(g.co * hw_out) * elem_size;
  const size_t dx_sample_bytes =
      static_cast<size_t>(g.ci * g.h * g.w) * elem_size;

  for (int64_t b_start = 0; b_start < g.n; b_start += chunk_cap) {
    const int64_t chunk_b = std::min(chunk_cap, g.n - b_start);
    const int64_t s = chunk_b * hw_out;
    const void *dy_chunk_ptr =
        dy_base + static_cast<size_t>(b_start) * dy_sample_bytes;
    void *dx_chunk_ptr =
        dx_base + static_cast<size_t>(b_start) * dx_sample_bytes;
    const void *dy_gemm_ptr = dy_chunk_ptr;

    if (chunk_b > 1) {
      const int64_t dy_elems = chunk_b * g.co * hw_out;
      const size_t pack_threads =
          common::cuda::ChooseBlockSize(static_cast<size_t>(dy_elems));
      const size_t pack_blocks =
          (static_cast<size_t>(dy_elems) + pack_threads - 1) / pack_threads;
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            PackNCHWToCBHWKernel<T><<<pack_blocks, pack_threads, 0, stream>>>(
                static_cast<const T *>(dy_chunk_ptr),
                static_cast<T *>(dy_packed->DataPtr()), chunk_b, g.co, hw_out,
                dy_elems);
            CUDA_CHECK(cudaGetLastError());
          },
          "CUDA Conv2dBackwardInput(pack_dy)");
      dy_gemm_ptr = dy_packed->DataPtr();
    }

    RowMajorGemm(device, true, false, static_cast<int>(k_g),
                 static_cast<int>(s), static_cast<int>(g.og), w->DataPtr(),
                 static_cast<int>(k_g), dy_gemm_ptr, static_cast<int>(s),
                 col->DataPtr(), static_cast<int>(s), 1.0f, 0.0f,
                 static_cast<int>(g.groups), static_cast<long long>(g.og * k_g),
                 static_cast<long long>(g.og * s),
                 static_cast<long long>(k_g * s), dtype);

    const int64_t total_in = chunk_b * g.ci * g.h * g.w;
    const size_t c2i_threads =
        common::cuda::ChooseBlockSize(static_cast<size_t>(total_in));
    const size_t c2i_blocks =
        (static_cast<size_t>(total_in) + c2i_threads - 1) / c2i_threads;
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          Col2ImChunkKernel<T><<<c2i_blocks, c2i_threads, 0, stream>>>(
              g, static_cast<const T *>(col->DataPtr()),
              static_cast<T *>(dx_chunk_ptr), chunk_b, total_in);
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Conv2dBackwardInput(col2im)");
  }
  return dx;
}

TensorPtr Conv2dBackwardWeightGemm(const Geometry &g, const TensorPtr &dy,
                                   const TensorPtr &x, const TensorPtr &w) {
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  const size_t elem_size = kDataTypeToSize.at(dtype);
  const cudaStream_t stream = GetCudaStream(device);
  auto dw = std::make_shared<Tensor>(w->Dims(), dtype, device);

  // 1) Depthwise specialization
  if (IsDepthwise(g)) {
    const int64_t num_weights = dw->NumElements();
    const int64_t spatial_total = g.n * g.oh * g.ow;
    const int64_t blocks_per_weight =
        ChooseBlocksPerChannel(num_weights, spatial_total);
    TensorPtr partials;
    if (blocks_per_weight > 1) {
      partials = std::make_shared<Tensor>(Dims{num_weights, blocks_per_weight},
                                          DataType::kFLOAT64, device);
    }
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          const auto *dy_ptr = static_cast<const T *>(dy->DataPtr());
          const auto *x_ptr = static_cast<const T *>(x->DataPtr());
          auto *dw_ptr = static_cast<T *>(dw->DataPtr());
          if (blocks_per_weight == 1) {
            DepthwiseWeightGradSingleKernel<kReduceBlockSize, T>
                <<<static_cast<unsigned int>(num_weights), kReduceBlockSize, 0,
                   stream>>>(g, dy_ptr, x_ptr, dw_ptr);
            CUDA_CHECK(cudaGetLastError());
          } else {
            auto *partials_ptr = static_cast<double *>(partials->DataPtr());
            const dim3 grid(static_cast<unsigned int>(blocks_per_weight),
                            static_cast<unsigned int>(num_weights));
            DepthwiseWeightGradPartialKernel<kReduceBlockSize, T>
                <<<grid, kReduceBlockSize, 0, stream>>>(
                    g, dy_ptr, x_ptr, partials_ptr, blocks_per_weight);
            CUDA_CHECK(cudaGetLastError());

            const size_t fin_threads =
                common::cuda::ChooseBlockSize(static_cast<size_t>(num_weights));
            const size_t fin_blocks =
                (static_cast<size_t>(num_weights) + fin_threads - 1) /
                fin_threads;
            DepthwiseWeightGradFinalizeKernel<T>
                <<<fin_blocks, fin_threads, 0, stream>>>(
                    partials_ptr, dw_ptr, num_weights, blocks_per_weight);
            CUDA_CHECK(cudaGetLastError());
          }
        },
        "CUDA Conv2dBackwardWeight(depthwise)");
    return dw;
  }

  const int64_t hw_out = g.oh * g.ow;

  // 2) 1x1 pointwise: zero-copy when N==1, or packed large GEMM per batch chunk
  if (IsPointwise1x1(g)) {
    if (g.n == 1) {
      RowMajorGemm(device, false, true, static_cast<int>(g.co),
                   static_cast<int>(g.ci), static_cast<int>(hw_out),
                   dy->DataPtr(), static_cast<int>(hw_out), x->DataPtr(),
                   static_cast<int>(hw_out), dw->DataPtr(),
                   static_cast<int>(g.ci), 1.0f, 0.0f, 1, 0LL, 0LL, 0LL, dtype);
      return dw;
    }

    const size_t bytes_per_sample =
        static_cast<size_t>((g.ci + g.co) * hw_out) * elem_size;
    const int64_t chunk_cap = ComputeBatchChunkSize(g.n, bytes_per_sample);
    auto x_packed =
        std::make_shared<Tensor>(Dims{g.ci, chunk_cap * hw_out}, dtype, device);
    auto dy_packed =
        std::make_shared<Tensor>(Dims{g.co, chunk_cap * hw_out}, dtype, device);

    const auto *x_base = static_cast<const char *>(x->DataPtr());
    const auto *dy_base = static_cast<const char *>(dy->DataPtr());
    const size_t x_sample_bytes =
        static_cast<size_t>(g.ci * hw_out) * elem_size;
    const size_t dy_sample_bytes =
        static_cast<size_t>(g.co * hw_out) * elem_size;

    for (int64_t b_start = 0; b_start < g.n; b_start += chunk_cap) {
      const int64_t chunk_b = std::min(chunk_cap, g.n - b_start);
      const int64_t s = chunk_b * hw_out;
      const void *x_chunk_ptr =
          x_base + static_cast<size_t>(b_start) * x_sample_bytes;
      const void *dy_chunk_ptr =
          dy_base + static_cast<size_t>(b_start) * dy_sample_bytes;

      const void *x_gemm_ptr = x_chunk_ptr;
      const void *dy_gemm_ptr = dy_chunk_ptr;
      if (chunk_b > 1) {
        const int64_t x_elems = chunk_b * g.ci * hw_out;
        const int64_t dy_elems = chunk_b * g.co * hw_out;
        const size_t x_threads =
            common::cuda::ChooseBlockSize(static_cast<size_t>(x_elems));
        const size_t x_blocks =
            (static_cast<size_t>(x_elems) + x_threads - 1) / x_threads;
        const size_t dy_threads =
            common::cuda::ChooseBlockSize(static_cast<size_t>(dy_elems));
        const size_t dy_blocks =
            (static_cast<size_t>(dy_elems) + dy_threads - 1) / dy_threads;
        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            dtype,
            [=]<typename T>() {
              PackNCHWToCBHWKernel<T><<<x_blocks, x_threads, 0, stream>>>(
                  static_cast<const T *>(x_chunk_ptr),
                  static_cast<T *>(x_packed->DataPtr()), chunk_b, g.ci, hw_out,
                  x_elems);
              CUDA_CHECK(cudaGetLastError());
              PackNCHWToCBHWKernel<T><<<dy_blocks, dy_threads, 0, stream>>>(
                  static_cast<const T *>(dy_chunk_ptr),
                  static_cast<T *>(dy_packed->DataPtr()), chunk_b, g.co, hw_out,
                  dy_elems);
              CUDA_CHECK(cudaGetLastError());
            },
            "CUDA Conv2dBackwardWeight(1x1 pack)");
        x_gemm_ptr = x_packed->DataPtr();
        dy_gemm_ptr = dy_packed->DataPtr();
      }

      RowMajorGemm(device, false, true, static_cast<int>(g.co),
                   static_cast<int>(g.ci), static_cast<int>(s), dy_gemm_ptr,
                   static_cast<int>(s), x_gemm_ptr, static_cast<int>(s),
                   dw->DataPtr(), static_cast<int>(g.ci), 1.0f,
                   b_start == 0 ? 0.0f : 1.0f, 1, 0LL, 0LL, 0LL, dtype);
    }
    return dw;
  }

  // 3) General & grouped conv: batch-chunked im2col + strided-batched GEMM
  const int64_t k_g = g.ig * g.kh * g.kw;
  const size_t col_bytes_per_sample =
      static_cast<size_t>(g.ci * g.kh * g.kw * hw_out) * elem_size;
  const size_t dy_bytes_per_sample =
      static_cast<size_t>(g.co * hw_out) * elem_size;
  const int64_t chunk_cap =
      ComputeBatchChunkSize(g.n, col_bytes_per_sample + dy_bytes_per_sample);

  auto col = std::make_shared<Tensor>(Dims{g.groups, k_g, chunk_cap * hw_out},
                                      dtype, device);
  TensorPtr dy_packed;
  if (chunk_cap > 1) {
    dy_packed =
        std::make_shared<Tensor>(Dims{g.co, chunk_cap * hw_out}, dtype, device);
  }

  const auto *x_base = static_cast<const char *>(x->DataPtr());
  const auto *dy_base = static_cast<const char *>(dy->DataPtr());
  const size_t x_sample_bytes =
      static_cast<size_t>(g.ci * g.h * g.w) * elem_size;
  const size_t dy_sample_bytes = static_cast<size_t>(g.co * hw_out) * elem_size;

  for (int64_t b_start = 0; b_start < g.n; b_start += chunk_cap) {
    const int64_t chunk_b = std::min(chunk_cap, g.n - b_start);
    const int64_t s = chunk_b * hw_out;
    const int64_t total_col = g.ci * g.kh * g.kw * s;
    const void *x_chunk_ptr =
        x_base + static_cast<size_t>(b_start) * x_sample_bytes;
    const void *dy_chunk_ptr =
        dy_base + static_cast<size_t>(b_start) * dy_sample_bytes;

    const size_t col_threads =
        common::cuda::ChooseBlockSize(static_cast<size_t>(total_col));
    const size_t col_blocks =
        (static_cast<size_t>(total_col) + col_threads - 1) / col_threads;
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          Im2ColChunkKernel<T><<<col_blocks, col_threads, 0, stream>>>(
              g, static_cast<const T *>(x_chunk_ptr),
              static_cast<T *>(col->DataPtr()), chunk_b, total_col);
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Conv2dBackwardWeight(im2col)");

    const void *dy_gemm_ptr = dy_chunk_ptr;
    if (chunk_b > 1) {
      const int64_t dy_elems = chunk_b * g.co * hw_out;
      const size_t pack_threads =
          common::cuda::ChooseBlockSize(static_cast<size_t>(dy_elems));
      const size_t pack_blocks =
          (static_cast<size_t>(dy_elems) + pack_threads - 1) / pack_threads;
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            PackNCHWToCBHWKernel<T><<<pack_blocks, pack_threads, 0, stream>>>(
                static_cast<const T *>(dy_chunk_ptr),
                static_cast<T *>(dy_packed->DataPtr()), chunk_b, g.co, hw_out,
                dy_elems);
            CUDA_CHECK(cudaGetLastError());
          },
          "CUDA Conv2dBackwardWeight(pack_dy)");
      dy_gemm_ptr = dy_packed->DataPtr();
    }

    RowMajorGemm(
        device, false, true, static_cast<int>(g.og), static_cast<int>(k_g),
        static_cast<int>(s), dy_gemm_ptr, static_cast<int>(s), col->DataPtr(),
        static_cast<int>(s), dw->DataPtr(), static_cast<int>(k_g), 1.0f,
        b_start == 0 ? 0.0f : 1.0f, static_cast<int>(g.groups),
        static_cast<long long>(g.og * s), static_cast<long long>(k_g * s),
        static_cast<long long>(g.og * k_g), dtype);
  }
  return dw;
}

// -----------------------------------------------------------------------------
// Route B: Optional cuDNN backend (compiled only when USE_CUDNN=ON)
// -----------------------------------------------------------------------------

#ifdef USE_CUDNN

cudnnHandle_t GetCudnnHandle(Device device) {
  return dynamic_cast<core::cuda::CudaDnnHandle *>(
             core::GetDeviceGuardImpl(device.type())->GetDnnHandle(device))
      ->cudnn_handle();
}

cudnnDataType_t ToCudnnDataType(DataType dtype) {
  switch (dtype) {
    case DataType::kFLOAT32:
      return CUDNN_DATA_FLOAT;
    case DataType::kFLOAT16:
      return CUDNN_DATA_HALF;
    case DataType::kBFLOAT16:
      return CUDNN_DATA_BFLOAT16;
    default:
      LOG(FATAL) << "cuDNN Conv2d: unsupported DataType "
                 << static_cast<int>(dtype);
      return CUDNN_DATA_FLOAT;
  }
}

class TensorDesc {
 public:
  TensorDesc(cudnnDataType_t dtype, int n, int c, int h, int w) {
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&desc_));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(desc_, CUDNN_TENSOR_NCHW, dtype, n,
                                           c, h, w));
  }
  ~TensorDesc() {
    if (desc_ != nullptr) {
      cudnnDestroyTensorDescriptor(desc_);
    }
  }
  TensorDesc(const TensorDesc &) = delete;
  TensorDesc &operator=(const TensorDesc &) = delete;
  cudnnTensorDescriptor_t get() const { return desc_; }

 private:
  cudnnTensorDescriptor_t desc_ = nullptr;
};

class FilterDesc {
 public:
  FilterDesc(cudnnDataType_t dtype, int co, int ig, int kh, int kw) {
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&desc_));
    CUDNN_CHECK(cudnnSetFilter4dDescriptor(desc_, dtype, CUDNN_TENSOR_NCHW, co,
                                           ig, kh, kw));
  }
  ~FilterDesc() {
    if (desc_ != nullptr) {
      cudnnDestroyFilterDescriptor(desc_);
    }
  }
  FilterDesc(const FilterDesc &) = delete;
  FilterDesc &operator=(const FilterDesc &) = delete;
  cudnnFilterDescriptor_t get() const { return desc_; }

 private:
  cudnnFilterDescriptor_t desc_ = nullptr;
};

class ConvDesc {
 public:
  ConvDesc(const Geometry &g, DataType dtype) {
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&desc_));
    CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
        desc_, static_cast<int>(g.ph), static_cast<int>(g.pw),
        static_cast<int>(g.sh), static_cast<int>(g.sw), 1, 1,
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CUDNN_CHECK(
        cudnnSetConvolutionGroupCount(desc_, static_cast<int>(g.groups)));
    // Use strict IEEE FP32 FMA for FP32 (avoid TF32 rounding drift); allow
    // Tensor Cores for FP16/BF16.
    const cudnnMathType_t math_type =
        (dtype == DataType::kFLOAT32) ? CUDNN_FMA_MATH : CUDNN_TENSOR_OP_MATH;
    CUDNN_CHECK(cudnnSetConvolutionMathType(desc_, math_type));
  }
  ~ConvDesc() {
    if (desc_ != nullptr) {
      cudnnDestroyConvolutionDescriptor(desc_);
    }
  }
  ConvDesc(const ConvDesc &) = delete;
  ConvDesc &operator=(const ConvDesc &) = delete;
  cudnnConvolutionDescriptor_t get() const { return desc_; }

 private:
  cudnnConvolutionDescriptor_t desc_ = nullptr;
};

struct CudnnAlgoKey {
  int device_idx;
  int64_t n;
  int64_t ci;
  int64_t co;
  int64_t h;
  int64_t w;
  int64_t kh;
  int64_t kw;
  int64_t sh;
  int64_t sw;
  int64_t ph;
  int64_t pw;
  int64_t groups;
  int dtype;

  bool operator==(const CudnnAlgoKey &other) const = default;
};

struct CudnnAlgoKeyHash {
  size_t operator()(const CudnnAlgoKey &k) const noexcept {
    size_t h = 0;
    auto combine = [&h](int64_t v) {
      h ^=
          std::hash<int64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    combine(k.device_idx);
    combine(k.n);
    combine(k.ci);
    combine(k.co);
    combine(k.h);
    combine(k.w);
    combine(k.kh);
    combine(k.kw);
    combine(k.sh);
    combine(k.sw);
    combine(k.ph);
    combine(k.pw);
    combine(k.groups);
    combine(k.dtype);
    return h;
  }
};

CudnnAlgoKey MakeAlgoKey(Device device, const Geometry &g, DataType dtype) {
  return {device.index(),
          g.n,
          g.ci,
          g.co,
          g.h,
          g.w,
          g.kh,
          g.kw,
          g.sh,
          g.sw,
          g.ph,
          g.pw,
          g.groups,
          static_cast<int>(dtype)};
}

template <typename AlgoT>
struct CachedAlgo {
  AlgoT algo;
  size_t workspace_bytes;
};

TensorPtr AllocateWorkspace(Device device, size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  return std::make_shared<Tensor>(Dims{static_cast<int64_t>(bytes)},
                                  DataType::kUINT8, device);
}

TensorPtr Conv2dForwardCudnn(const Geometry &g, const TensorPtr &x,
                             const TensorPtr &w, const TensorPtr &b) {
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  const cudnnDataType_t cudnn_dtype = ToCudnnDataType(dtype);
  const cudnnHandle_t handle = GetCudnnHandle(device);

  auto y = std::make_shared<Tensor>(OutputDims(g), dtype, device);
  TensorDesc x_desc(cudnn_dtype, static_cast<int>(g.n), static_cast<int>(g.ci),
                    static_cast<int>(g.h), static_cast<int>(g.w));
  FilterDesc w_desc(cudnn_dtype, static_cast<int>(g.co), static_cast<int>(g.ig),
                    static_cast<int>(g.kh), static_cast<int>(g.kw));
  TensorDesc y_desc(cudnn_dtype, static_cast<int>(g.n), static_cast<int>(g.co),
                    static_cast<int>(g.oh), static_cast<int>(g.ow));
  ConvDesc conv_desc(g, dtype);

  static std::mutex cache_mutex;
  static std::unordered_map<CudnnAlgoKey, CachedAlgo<cudnnConvolutionFwdAlgo_t>,
                            CudnnAlgoKeyHash>
      algo_cache;

  const CudnnAlgoKey key = MakeAlgoKey(device, g, dtype);
  CachedAlgo<cudnnConvolutionFwdAlgo_t> cached{};
  bool found = false;
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = algo_cache.find(key);
    if (it != algo_cache.end()) {
      cached = it->second;
      found = true;
    }
  }
  if (!found) {
    constexpr int kMaxAlgos = 8;
    std::array<cudnnConvolutionFwdAlgoPerf_t, kMaxAlgos> perfs{};
    int returned = 0;
    CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(
        handle, x_desc.get(), w_desc.get(), conv_desc.get(), y_desc.get(),
        kMaxAlgos, &returned, perfs.data()));
    CHECK_GT(returned, 0) << "cuDNN returned no forward convolution algorithm";
    bool selected = false;
    for (int i = 0; i < returned; ++i) {
      if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
          perfs[i].memory <= kMaxCudnnWorkspaceBytes) {
        cached.algo = perfs[i].algo;
        selected = true;
        break;
      }
    }
    if (!selected) {
      for (int i = 0; i < returned; ++i) {
        if (perfs[i].status == CUDNN_STATUS_SUCCESS) {
          cached.algo = perfs[i].algo;
          selected = true;
          break;
        }
      }
    }
    CHECK(selected) << "cuDNN found no valid forward convolution algorithm";
    CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
        handle, x_desc.get(), w_desc.get(), conv_desc.get(), y_desc.get(),
        cached.algo, &cached.workspace_bytes));
    std::lock_guard<std::mutex> lock(cache_mutex);
    algo_cache[key] = cached;
  }

  TensorPtr workspace = AllocateWorkspace(device, cached.workspace_bytes);
  void *workspace_ptr = workspace ? workspace->DataPtr() : nullptr;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionForward(
      handle, &alpha, x_desc.get(), x->DataPtr(), w_desc.get(), w->DataPtr(),
      conv_desc.get(), cached.algo, workspace_ptr, cached.workspace_bytes,
      &beta, y_desc.get(), y->DataPtr()));

  if (b != nullptr) {
    TensorDesc b_desc(cudnn_dtype, 1, static_cast<int>(g.co), 1, 1);
    const float beta_add = 1.0f;
    CUDNN_CHECK(cudnnAddTensor(handle, &alpha, b_desc.get(), b->DataPtr(),
                               &beta_add, y_desc.get(), y->DataPtr()));
  }
  return y;
}

TensorPtr Conv2dBackwardInputCudnn(const Geometry &g, const TensorPtr &dy,
                                   const TensorPtr &w, const TensorPtr &x) {
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  const cudnnDataType_t cudnn_dtype = ToCudnnDataType(dtype);
  const cudnnHandle_t handle = GetCudnnHandle(device);

  auto dx = std::make_shared<Tensor>(x->Dims(), dtype, device);
  FilterDesc w_desc(cudnn_dtype, static_cast<int>(g.co), static_cast<int>(g.ig),
                    static_cast<int>(g.kh), static_cast<int>(g.kw));
  TensorDesc dy_desc(cudnn_dtype, static_cast<int>(g.n), static_cast<int>(g.co),
                     static_cast<int>(g.oh), static_cast<int>(g.ow));
  TensorDesc dx_desc(cudnn_dtype, static_cast<int>(g.n), static_cast<int>(g.ci),
                     static_cast<int>(g.h), static_cast<int>(g.w));
  ConvDesc conv_desc(g, dtype);

  static std::mutex cache_mutex;
  static std::unordered_map<
      CudnnAlgoKey, CachedAlgo<cudnnConvolutionBwdDataAlgo_t>, CudnnAlgoKeyHash>
      algo_cache;

  const CudnnAlgoKey key = MakeAlgoKey(device, g, dtype);
  CachedAlgo<cudnnConvolutionBwdDataAlgo_t> cached{};
  bool found = false;
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = algo_cache.find(key);
    if (it != algo_cache.end()) {
      cached = it->second;
      found = true;
    }
  }
  if (!found) {
    constexpr int kMaxAlgos = 8;
    std::array<cudnnConvolutionBwdDataAlgoPerf_t, kMaxAlgos> perfs{};
    int returned = 0;
    CUDNN_CHECK(cudnnGetConvolutionBackwardDataAlgorithm_v7(
        handle, w_desc.get(), dy_desc.get(), conv_desc.get(), dx_desc.get(),
        kMaxAlgos, &returned, perfs.data()));
    CHECK_GT(returned, 0)
        << "cuDNN returned no backward-data convolution algorithm";
    bool selected = false;
    for (int i = 0; i < returned; ++i) {
      if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
          perfs[i].memory <= kMaxCudnnWorkspaceBytes) {
        cached.algo = perfs[i].algo;
        selected = true;
        break;
      }
    }
    if (!selected) {
      for (int i = 0; i < returned; ++i) {
        if (perfs[i].status == CUDNN_STATUS_SUCCESS) {
          cached.algo = perfs[i].algo;
          selected = true;
          break;
        }
      }
    }
    CHECK(selected)
        << "cuDNN found no valid backward-data convolution algorithm";
    CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
        handle, w_desc.get(), dy_desc.get(), conv_desc.get(), dx_desc.get(),
        cached.algo, &cached.workspace_bytes));
    std::lock_guard<std::mutex> lock(cache_mutex);
    algo_cache[key] = cached;
  }

  TensorPtr workspace = AllocateWorkspace(device, cached.workspace_bytes);
  void *workspace_ptr = workspace ? workspace->DataPtr() : nullptr;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionBackwardData(
      handle, &alpha, w_desc.get(), w->DataPtr(), dy_desc.get(), dy->DataPtr(),
      conv_desc.get(), cached.algo, workspace_ptr, cached.workspace_bytes,
      &beta, dx_desc.get(), dx->DataPtr()));
  return dx;
}

TensorPtr Conv2dBackwardWeightCudnn(const Geometry &g, const TensorPtr &dy,
                                    const TensorPtr &x, const TensorPtr &w) {
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  const cudnnDataType_t cudnn_dtype = ToCudnnDataType(dtype);
  const cudnnHandle_t handle = GetCudnnHandle(device);

  auto dw = std::make_shared<Tensor>(w->Dims(), dtype, device);
  TensorDesc x_desc(cudnn_dtype, static_cast<int>(g.n), static_cast<int>(g.ci),
                    static_cast<int>(g.h), static_cast<int>(g.w));
  TensorDesc dy_desc(cudnn_dtype, static_cast<int>(g.n), static_cast<int>(g.co),
                     static_cast<int>(g.oh), static_cast<int>(g.ow));
  FilterDesc dw_desc(cudnn_dtype, static_cast<int>(g.co),
                     static_cast<int>(g.ig), static_cast<int>(g.kh),
                     static_cast<int>(g.kw));
  ConvDesc conv_desc(g, dtype);

  static std::mutex cache_mutex;
  static std::unordered_map<CudnnAlgoKey,
                            CachedAlgo<cudnnConvolutionBwdFilterAlgo_t>,
                            CudnnAlgoKeyHash>
      algo_cache;

  const CudnnAlgoKey key = MakeAlgoKey(device, g, dtype);
  CachedAlgo<cudnnConvolutionBwdFilterAlgo_t> cached{};
  bool found = false;
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = algo_cache.find(key);
    if (it != algo_cache.end()) {
      cached = it->second;
      found = true;
    }
  }
  if (!found) {
    constexpr int kMaxAlgos = 8;
    std::array<cudnnConvolutionBwdFilterAlgoPerf_t, kMaxAlgos> perfs{};
    int returned = 0;
    CUDNN_CHECK(cudnnGetConvolutionBackwardFilterAlgorithm_v7(
        handle, x_desc.get(), dy_desc.get(), conv_desc.get(), dw_desc.get(),
        kMaxAlgos, &returned, perfs.data()));
    CHECK_GT(returned, 0)
        << "cuDNN returned no backward-filter convolution algorithm";
    bool selected = false;
    for (int i = 0; i < returned; ++i) {
      if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
          perfs[i].memory <= kMaxCudnnWorkspaceBytes) {
        cached.algo = perfs[i].algo;
        selected = true;
        break;
      }
    }
    if (!selected) {
      for (int i = 0; i < returned; ++i) {
        if (perfs[i].status == CUDNN_STATUS_SUCCESS) {
          cached.algo = perfs[i].algo;
          selected = true;
          break;
        }
      }
    }
    CHECK(selected)
        << "cuDNN found no valid backward-filter convolution algorithm";
    CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
        handle, x_desc.get(), dy_desc.get(), conv_desc.get(), dw_desc.get(),
        cached.algo, &cached.workspace_bytes));
    std::lock_guard<std::mutex> lock(cache_mutex);
    algo_cache[key] = cached;
  }

  TensorPtr workspace = AllocateWorkspace(device, cached.workspace_bytes);
  void *workspace_ptr = workspace ? workspace->DataPtr() : nullptr;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionBackwardFilter(
      handle, &alpha, x_desc.get(), x->DataPtr(), dy_desc.get(), dy->DataPtr(),
      conv_desc.get(), cached.algo, workspace_ptr, cached.workspace_bytes,
      &beta, dw_desc.get(), dw->DataPtr()));
  return dw;
}

TensorPtr Conv2dBackwardBiasCudnn(const TensorPtr &dy) {
  const auto device = dy->GetDevice();
  const auto dtype = dy->Dtype();
  const auto &dims = dy->Dims();
  const cudnnDataType_t cudnn_dtype = ToCudnnDataType(dtype);
  const cudnnHandle_t handle = GetCudnnHandle(device);

  auto db = std::make_shared<Tensor>(Dims{dims[1]}, dtype, device);
  TensorDesc dy_desc(cudnn_dtype, static_cast<int>(dims[0]),
                     static_cast<int>(dims[1]), static_cast<int>(dims[2]),
                     static_cast<int>(dims[3]));
  TensorDesc db_desc(cudnn_dtype, 1, static_cast<int>(dims[1]), 1, 1);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionBackwardBias(handle, &alpha, dy_desc.get(),
                                           dy->DataPtr(), &beta, db_desc.get(),
                                           db->DataPtr()));
  return db;
}

#endif  // USE_CUDNN

}  // namespace

TensorPtr Conv2dForward(const TensorPtr &x, const TensorPtr &w,
                        const TensorPtr &b, const Dims &stride, const Dims &pad,
                        int64_t groups) {
  const Geometry g = ParseGeometry(x, w, stride, pad, groups);
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  if (b != nullptr) {
    DCHECK(b->GetDevice() == device);
    DCHECK(b->IsContiguous());
    CHECK(b->Dtype() == dtype);
    CHECK_EQ(b->Dims().size(), 1);
    CHECK_EQ(b->Dims()[0], g.co);
  }
  core::DeviceGuard guard(device);
  const ConvBackend backend = ResolveConvBackend();

  if (backend == ConvBackend::kCudnn) {
#ifdef USE_CUDNN
    return Conv2dForwardCudnn(g, x, w, b);
#endif
  }
  if (backend == ConvBackend::kGemm) {
    return Conv2dForwardGemm(g, x, w, b);
  }

  auto y = std::make_shared<Tensor>(OutputDims(g), dtype, device);
  const int64_t count = y->NumElements();
  const size_t threads =
      common::cuda::ChooseBlockSize(static_cast<size_t>(count));
  const size_t blocks = (static_cast<size_t>(count) + threads - 1) / threads;
  const cudaStream_t stream = GetCudaStream(device);

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        DirectForwardKernel<T><<<blocks, threads, 0, stream>>>(
            g, static_cast<const T *>(x->DataPtr()),
            static_cast<const T *>(w->DataPtr()),
            b ? static_cast<const T *>(b->DataPtr()) : nullptr,
            static_cast<T *>(y->DataPtr()), count);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA Conv2dForward(direct)");
  return y;
}

TensorPtr Conv2dBackwardInput(const TensorPtr &dy, const TensorPtr &w,
                              const TensorPtr &x, const Dims &stride,
                              const Dims &pad, int64_t groups) {
  const Geometry g = ParseGeometry(x, w, stride, pad, groups);
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  CheckTensor4D(dy, device, dtype);
  CHECK(dy->Dims() == OutputDims(g));

  core::DeviceGuard guard(device);
  const ConvBackend backend = ResolveConvBackend();

  if (backend == ConvBackend::kCudnn) {
#ifdef USE_CUDNN
    return Conv2dBackwardInputCudnn(g, dy, w, x);
#endif
  }
  if (backend == ConvBackend::kGemm) {
    return Conv2dBackwardInputGemm(g, dy, w, x);
  }

  auto dx = std::make_shared<Tensor>(x->Dims(), dtype, device);
  const int64_t count = dx->NumElements();
  const size_t threads =
      common::cuda::ChooseBlockSize(static_cast<size_t>(count));
  const size_t blocks = (static_cast<size_t>(count) + threads - 1) / threads;
  const cudaStream_t stream = GetCudaStream(device);

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        DirectInputGradKernel<T><<<blocks, threads, 0, stream>>>(
            g, static_cast<const T *>(dy->DataPtr()),
            static_cast<const T *>(w->DataPtr()),
            static_cast<T *>(dx->DataPtr()), count);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA Conv2dBackwardInput(direct)");
  return dx;
}

TensorPtr Conv2dBackwardWeight(const TensorPtr &dy, const TensorPtr &x,
                               const TensorPtr &w, const Dims &stride,
                               const Dims &pad, int64_t groups) {
  const Geometry g = ParseGeometry(x, w, stride, pad, groups);
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  CheckTensor4D(dy, device, dtype);
  CHECK(dy->Dims() == OutputDims(g));

  core::DeviceGuard guard(device);
  const ConvBackend backend = ResolveConvBackend();

  if (backend == ConvBackend::kCudnn) {
#ifdef USE_CUDNN
    return Conv2dBackwardWeightCudnn(g, dy, x, w);
#endif
  }
  if (backend == ConvBackend::kGemm) {
    return Conv2dBackwardWeightGemm(g, dy, x, w);
  }

  auto dw = std::make_shared<Tensor>(w->Dims(), dtype, device);
  const int64_t num_weights = dw->NumElements();
  const cudaStream_t stream = GetCudaStream(device);

  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                               DataType::kBFLOAT16>(
      dtype,
      [=]<typename T>() {
        DirectWeightGradKernel<kReduceBlockSize, T>
            <<<static_cast<unsigned int>(num_weights), kReduceBlockSize, 0,
               stream>>>(g, static_cast<const T *>(dy->DataPtr()),
                         static_cast<const T *>(x->DataPtr()),
                         static_cast<T *>(dw->DataPtr()));
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA Conv2dBackwardWeight(direct)");
  return dw;
}

TensorPtr Conv2dBackwardBias(const TensorPtr &dy) {
  DCHECK(dy != nullptr);
  const auto device = dy->GetDevice();
  const auto dtype = dy->Dtype();
  CheckTensor4D(dy, device, dtype);

  core::DeviceGuard guard(device);
  const ConvBackend backend = ResolveConvBackend();
  if (backend == ConvBackend::kCudnn) {
#ifdef USE_CUDNN
    return Conv2dBackwardBiasCudnn(dy);
#endif
  }
  return Conv2dBackwardBiasReduce(dy);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV_KERNEL(Conv2dBackwardInput)
REGISTER_CUDA_CONV_KERNEL(Conv2dBackwardWeight)
REGISTER_CUDA_CONV_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CUDA_CONV_KERNEL
