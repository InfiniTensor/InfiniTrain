#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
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
constexpr int64_t kMaxGridY = 65535;
constexpr size_t kMaxIm2ColWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;
#ifdef USE_CUDNN
constexpr int kMaxCudnnDevices = 8;
constexpr size_t kMaxCudnnWorkspaceBytes = 256ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxCudnnFindWorkspaceBytes = 128ULL * 1024ULL * 1024ULL;
constexpr int64_t kMinBatchForCudnnFind = 64;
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

  if (std::strcmp(env, "cudnn") == 0) {
#ifdef USE_CUDNN
    return ConvBackend::kCudnn;
#else
    LOG(FATAL)
        << "INFINI_CONV_BACKEND=cudnn requested, but InfiniTrain was built "
           "with USE_CUDNN=OFF. Rebuild with -DUSE_CUDNN=ON or set "
           "INFINI_CONV_BACKEND=gemm|direct.";
#endif
  }
  if (std::strcmp(env, "gemm") == 0) {
    return ConvBackend::kGemm;
  }
  if (std::strcmp(env, "direct") == 0) {
    return ConvBackend::kDirect;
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

// Pack [B, C, HW] -> [C, B * HW] (2D grid over (B*HW, C), 32-bit inner math)
template <typename T>
__global__ void PackNCHWToCBHW2DKernel(const T *__restrict__ src,
                                       T *__restrict__ dst, int chunk_b,
                                       int channels, int hw) {
  const int s = chunk_b * hw;
  const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= s) {
    return;
  }
  const int c = static_cast<int>(blockIdx.y);
  const int b = col / hw;
  const int p = col - b * hw;
  dst[static_cast<int64_t>(c) * s + col] =
      src[(static_cast<int64_t>(b) * channels + c) * hw + p];
}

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

// Unpack [C, B * HW] -> [B, C, HW], optionally adding bias[C] (2D grid)
template <typename T>
__global__ void UnpackCBHWToNCHW2DKernel(const T *__restrict__ src,
                                         const T *__restrict__ bias,
                                         T *__restrict__ dst, int chunk_b,
                                         int channels, int hw) {
  const int s = chunk_b * hw;
  const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= s) {
    return;
  }
  const int c = static_cast<int>(blockIdx.y);
  const int b = col / hw;
  const int p = col - b * hw;
  float val = common::cuda::Cast<float>(src[static_cast<int64_t>(c) * s + col]);
  if (bias != nullptr) {
    val += common::cuda::Cast<float>(bias[c]);
  }
  dst[(static_cast<int64_t>(b) * channels + c) * hw + p] =
      common::cuda::Cast<T>(val);
}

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

// 2D Im2Col for a chunk of `chunk_b` samples:
// blockIdx.y = row_idx in [0, ci * kh * kw), blockIdx.x*blockDim.x+threadIdx.x
// = col_idx in [0, chunk_b * oh * ow). All coordinates stay in 32-bit int.
template <typename T>
__global__ void Im2ColChunk2DKernel(const T *__restrict__ x_chunk,
                                    T *__restrict__ col, int chunk_b, int ci,
                                    int h, int w, int oh, int ow, int kh,
                                    int kw, int sh, int sw, int ph, int pw) {
  const int hw_out = oh * ow;
  const int s = chunk_b * hw_out;
  const int col_idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col_idx >= s) {
    return;
  }
  const int row_idx = static_cast<int>(blockIdx.y);
  const int kh_kw = kh * kw;
  const int c = row_idx / kh_kw;
  const int k_rem = row_idx - c * kh_kw;
  const int ky = k_rem / kw;
  const int kx = k_rem - ky * kw;

  const int b = col_idx / hw_out;
  const int sp = col_idx - b * hw_out;
  const int oy = sp / ow;
  const int ox = sp - oy * ow;

  const int iy = oy * sh - ph + ky;
  const int ix = ox * sw - pw + kx;
  const int64_t dst_idx = static_cast<int64_t>(row_idx) * s + col_idx;
  if (iy >= 0 && iy < h && ix >= 0 && ix < w) {
    col[dst_idx] =
        x_chunk[((static_cast<int64_t>(b) * ci + c) * h + iy) * w + ix];
  } else {
    col[dst_idx] = common::cuda::Cast<T>(0.0f);
  }
}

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

// Fast 32-bit gather-based Col2Im with compile-time stride-1 specialization.
template <typename T, bool kStride1>
__global__ void Col2ImChunkFastKernel(const T *__restrict__ col,
                                      T *__restrict__ dx_chunk, int chunk_b,
                                      int ci, int h, int w, int oh, int ow,
                                      int kh, int kw, int sh, int sw, int ph,
                                      int pw, int total_in_elements) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_in_elements) {
    return;
  }
  const int hw = h * w;
  const int tmp = idx / hw;
  const int rem = idx - tmp * hw;
  const int iy = rem / w;
  const int ix = rem - iy * w;
  const int b = tmp / ci;
  const int c = tmp - b * ci;

  const int hw_out = oh * ow;
  const int64_t s = static_cast<int64_t>(chunk_b) * hw_out;
  const int64_t b_offset = static_cast<int64_t>(b) * hw_out;
  const int64_t c_row_base = static_cast<int64_t>(c) * kh * kw;

  float sum = 0.0f;
  for (int ky = 0; ky < kh; ++ky) {
    const int yy = iy + ph - ky;
    int oy;
    if constexpr (kStride1) {
      oy = yy;
      if (oy < 0 || oy >= oh) {
        continue;
      }
    } else {
      if (yy < 0 || yy % sh != 0) {
        continue;
      }
      oy = yy / sh;
      if (oy >= oh) {
        continue;
      }
    }
    const int64_t oy_base = b_offset + static_cast<int64_t>(oy) * ow;
    const int64_t row_ky = c_row_base + static_cast<int64_t>(ky) * kw;
    for (int kx = 0; kx < kw; ++kx) {
      const int xx = ix + pw - kx;
      int ox;
      if constexpr (kStride1) {
        ox = xx;
        if (ox < 0 || ox >= ow) {
          continue;
        }
      } else {
        if (xx < 0 || xx % sw != 0) {
          continue;
        }
        ox = xx / sw;
        if (ox >= ow) {
          continue;
        }
      }
      sum += common::cuda::Cast<float>(col[(row_ky + kx) * s + oy_base + ox]);
    }
  }
  dx_chunk[idx] = common::cuda::Cast<T>(sum);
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

// Depthwise forward: groups == ci == co (32-bit coordinate math)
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
  const int ow = static_cast<int>(g.ow);
  const int oh = static_cast<int>(g.oh);
  const int h = static_cast<int>(g.h);
  const int width = static_cast<int>(g.w);
  const int co = static_cast<int>(g.co);
  const int hw_out = oh * ow;
  const int64_t tmp = idx / hw_out;
  const int rem = static_cast<int>(idx - tmp * hw_out);
  const int oy = rem / ow;
  const int ox = rem - oy * ow;
  const int n = static_cast<int>(tmp / co);
  const int c = static_cast<int>(tmp - static_cast<int64_t>(n) * co);

  const int64_t x_base =
      (static_cast<int64_t>(n) * static_cast<int>(g.ci) + c) * h * width;
  const int64_t w_base = static_cast<int64_t>(c) * g.kh * g.kw;
  const int iy_base = oy * static_cast<int>(g.sh) - static_cast<int>(g.ph);
  const int ix_base = ox * static_cast<int>(g.sw) - static_cast<int>(g.pw);

  float sum = 0.0f;
  if constexpr (kFixedKernel > 0) {
#pragma unroll
    for (int ky = 0; ky < kFixedKernel; ++ky) {
      const int iy = iy_base + ky;
      if (iy >= 0 && iy < h) {
        const int64_t row_off = x_base + static_cast<int64_t>(iy) * width;
#pragma unroll
        for (int kx = 0; kx < kFixedKernel; ++kx) {
          const int ix = ix_base + kx;
          if (ix >= 0 && ix < width) {
            const float xv = common::cuda::Cast<float>(x[row_off + ix]);
            const float wv =
                common::cuda::Cast<float>(w[w_base + ky * kFixedKernel + kx]);
            sum = fmaf(xv, wv, sum);
          }
        }
      }
    }
  } else {
    const int kh = static_cast<int>(g.kh);
    const int kw = static_cast<int>(g.kw);
    for (int ky = 0; ky < kh; ++ky) {
      const int iy = iy_base + ky;
      if (iy < 0 || iy >= h) {
        continue;
      }
      const int64_t row_off = x_base + static_cast<int64_t>(iy) * width;
      for (int kx = 0; kx < kw; ++kx) {
        const int ix = ix_base + kx;
        if (ix >= 0 && ix < width) {
          const float xv = common::cuda::Cast<float>(x[row_off + ix]);
          const float wv = common::cuda::Cast<float>(w[w_base + ky * kw + kx]);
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

// Depthwise backward input: groups == ci == co (32-bit math + stride-1/2 fast
// paths)
template <typename T, int kFixedKernel, int kFixedStride>
__global__ void DepthwiseInputGradKernel(Geometry g, const T *__restrict__ dy,
                                         const T *__restrict__ w,
                                         T *__restrict__ dx, int64_t count) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const int h = static_cast<int>(g.h);
  const int width = static_cast<int>(g.w);
  const int oh = static_cast<int>(g.oh);
  const int ow = static_cast<int>(g.ow);
  const int ci = static_cast<int>(g.ci);
  const int hw = h * width;
  const int64_t tmp = idx / hw;
  const int rem = static_cast<int>(idx - tmp * hw);
  const int iy = rem / width;
  const int ix = rem - iy * width;
  const int n = static_cast<int>(tmp / ci);
  const int c = static_cast<int>(tmp - static_cast<int64_t>(n) * ci);

  const int64_t dy_base =
      (static_cast<int64_t>(n) * static_cast<int>(g.co) + c) * oh * ow;
  const int64_t w_base = static_cast<int64_t>(c) * g.kh * g.kw;
  const int ph = static_cast<int>(g.ph);
  const int pw = static_cast<int>(g.pw);
  const int sh = kFixedStride > 0 ? kFixedStride : static_cast<int>(g.sh);
  const int sw = kFixedStride > 0 ? kFixedStride : static_cast<int>(g.sw);

  float sum = 0.0f;
  if constexpr (kFixedKernel > 0) {
#pragma unroll
    for (int ky = 0; ky < kFixedKernel; ++ky) {
      const int yy = iy + ph - ky;
      bool y_ok = false;
      int oy = 0;
      if constexpr (kFixedStride == 1) {
        oy = yy;
        y_ok = (oy >= 0 && oy < oh);
      } else if constexpr (kFixedStride == 2) {
        y_ok = (yy >= 0 && ((yy & 1) == 0));
        oy = yy >> 1;
        y_ok = y_ok && (oy < oh);
      } else {
        y_ok = (yy >= 0 && (yy % sh == 0));
        if (y_ok) {
          oy = yy / sh;
          y_ok = (oy < oh);
        }
      }
      if (y_ok) {
        const int64_t dy_row = dy_base + static_cast<int64_t>(oy) * ow;
#pragma unroll
        for (int kx = 0; kx < kFixedKernel; ++kx) {
          const int xx = ix + pw - kx;
          bool x_ok = false;
          int ox = 0;
          if constexpr (kFixedStride == 1) {
            ox = xx;
            x_ok = (ox >= 0 && ox < ow);
          } else if constexpr (kFixedStride == 2) {
            x_ok = (xx >= 0 && ((xx & 1) == 0));
            ox = xx >> 1;
            x_ok = x_ok && (ox < ow);
          } else {
            x_ok = (xx >= 0 && (xx % sw == 0));
            if (x_ok) {
              ox = xx / sw;
              x_ok = (ox < ow);
            }
          }
          if (x_ok) {
            const float dyv = common::cuda::Cast<float>(dy[dy_row + ox]);
            const float wv =
                common::cuda::Cast<float>(w[w_base + ky * kFixedKernel + kx]);
            sum = fmaf(dyv, wv, sum);
          }
        }
      }
    }
  } else {
    const int kh = static_cast<int>(g.kh);
    const int kw = static_cast<int>(g.kw);
    for (int ky = 0; ky < kh; ++ky) {
      const int yy = iy + ph - ky;
      if (yy < 0 || yy % sh != 0) {
        continue;
      }
      const int oy = yy / sh;
      if (oy >= oh) {
        continue;
      }
      const int64_t dy_row = dy_base + static_cast<int64_t>(oy) * ow;
      for (int kx = 0; kx < kw; ++kx) {
        const int xx = ix + pw - kx;
        if (xx < 0 || xx % sw != 0) {
          continue;
        }
        const int ox = xx / sw;
        if (ox < ow) {
          const float dyv = common::cuda::Cast<float>(dy[dy_row + ox]);
          const float wv = common::cuda::Cast<float>(w[w_base + ky * kw + kx]);
          sum = fmaf(dyv, wv, sum);
        }
      }
    }
  }
  dx[idx] = common::cuda::Cast<T>(sum);
}

int ComputeTxBitsConv(int64_t width_items) {
  int bits = 0;
  while (bits < 8 && (1LL << (bits + 1)) <= width_items) {
    ++bits;
  }
  return bits;
}

// Depthwise backward weight: FP32 inner-loop FMA with per-sample FP64
// accumulation and (tx, ty) bitshift layout (zero inner-loop FP64 and zero
// 64-bit integer divisions).
template <int kBlockSize, bool kPartial, typename T>
__global__ void DepthwiseWeightGradKernel(Geometry g, const T *__restrict__ dy,
                                          const T *__restrict__ x,
                                          double *__restrict__ partials,
                                          T *__restrict__ dw,
                                          int64_t blocks_per_weight,
                                          int tx_bits) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t bx = kPartial ? static_cast<int64_t>(blockIdx.x) : 0;
  const int64_t w_idx = kPartial ? static_cast<int64_t>(blockIdx.y)
                                 : static_cast<int64_t>(blockIdx.x);
  const int kw = static_cast<int>(g.kw);
  const int kh = static_cast<int>(g.kh);
  const int kh_kw = kh * kw;
  const int c = static_cast<int>(w_idx / kh_kw);
  const int k_rem = static_cast<int>(w_idx - static_cast<int64_t>(c) * kh_kw);
  const int ky = k_rem / kw;
  const int kx = k_rem - ky * kw;

  const int oh = static_cast<int>(g.oh);
  const int ow = static_cast<int>(g.ow);
  const int h = static_cast<int>(g.h);
  const int width = static_cast<int>(g.w);
  const int hw_out = oh * ow;
  const int hw_in = h * width;
  const int sh = static_cast<int>(g.sh);
  const int sw = static_cast<int>(g.sw);
  const int ph = static_cast<int>(g.ph);
  const int pw = static_cast<int>(g.pw);
  const int64_t batch = g.n;
  const int64_t n_chunk =
      kPartial ? (batch + blocks_per_weight - 1) / blocks_per_weight : batch;
  const int64_t n_start = bx * n_chunk;
  const int64_t n_end = n_start + n_chunk < batch ? n_start + n_chunk : batch;

  const int step_x = 1 << tx_bits;
  const int tx_mask = step_x - 1;
  const int step_y = kBlockSize >> tx_bits;
  const int tx = static_cast<int>(threadIdx.x) & tx_mask;
  const int ty = static_cast<int>(threadIdx.x) >> tx_bits;

  const int64_t x_n_stride = static_cast<int64_t>(g.ci) * hw_in;
  const int64_t x_c_off = static_cast<int64_t>(c) * hw_in;
  const int64_t dy_n_stride = static_cast<int64_t>(g.co) * hw_out;
  const int64_t dy_c_off = static_cast<int64_t>(c) * hw_out;

  double sum_d = 0.0;
  for (int64_t n = n_start + ty; n < n_end; n += step_y) {
    const T *x_plane = x + n * x_n_stride + x_c_off;
    const T *dy_plane = dy + n * dy_n_stride + dy_c_off;
    float row_sum = 0.0f;
    for (int sp = tx; sp < hw_out; sp += step_x) {
      const int oy = sp / ow;
      const int ox = sp - oy * ow;
      const int iy = oy * sh - ph + ky;
      const int ix = ox * sw - pw + kx;
      if (iy >= 0 && iy < h && ix >= 0 && ix < width) {
        const float xv = common::cuda::Cast<float>(x_plane[iy * width + ix]);
        const float dyv = common::cuda::Cast<float>(dy_plane[sp]);
        row_sum = fmaf(xv, dyv, row_sum);
      }
    }
    sum_d += static_cast<double>(row_sum);
  }
  const double reduced = BlockReduce(temp_storage).Sum(sum_d);
  if (threadIdx.x == 0) {
    if constexpr (kPartial) {
      partials[w_idx * blocks_per_weight + bx] = reduced;
    } else {
      dw[w_idx] = common::cuda::Cast<T>(reduced);
    }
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

    const int64_t num_col_rows = g.ci * g.kh * g.kw;
    const bool use_im2col_2d = num_col_rows <= kMaxGridY &&
                               s <= std::numeric_limits<int>::max() &&
                               g.h <= std::numeric_limits<int>::max() &&
                               g.w <= std::numeric_limits<int>::max();
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          if (use_im2col_2d) {
            const size_t col_threads =
                common::cuda::ChooseBlockSize(static_cast<size_t>(s));
            const size_t col_blocks_x =
                (static_cast<size_t>(s) + col_threads - 1) / col_threads;
            const dim3 col_grid(static_cast<unsigned int>(col_blocks_x),
                                static_cast<unsigned int>(num_col_rows));
            Im2ColChunk2DKernel<T><<<col_grid, col_threads, 0, stream>>>(
                static_cast<const T *>(x_chunk_ptr),
                static_cast<T *>(col->DataPtr()), static_cast<int>(chunk_b),
                static_cast<int>(g.ci), static_cast<int>(g.h),
                static_cast<int>(g.w), static_cast<int>(g.oh),
                static_cast<int>(g.ow), static_cast<int>(g.kh),
                static_cast<int>(g.kw), static_cast<int>(g.sh),
                static_cast<int>(g.sw), static_cast<int>(g.ph),
                static_cast<int>(g.pw));
          } else {
            const size_t col_threads =
                common::cuda::ChooseBlockSize(static_cast<size_t>(total_col));
            const size_t col_blocks =
                (static_cast<size_t>(total_col) + col_threads - 1) /
                col_threads;
            Im2ColChunkKernel<T><<<col_blocks, col_threads, 0, stream>>>(
                g, static_cast<const T *>(x_chunk_ptr),
                static_cast<T *>(col->DataPtr()), chunk_b, total_col);
          }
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
      const bool use_unpack_2d =
          g.co <= kMaxGridY && s <= std::numeric_limits<int>::max();
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            if (use_unpack_2d) {
              const size_t unpack_threads =
                  common::cuda::ChooseBlockSize(static_cast<size_t>(s));
              const size_t unpack_blocks_x =
                  (static_cast<size_t>(s) + unpack_threads - 1) /
                  unpack_threads;
              const dim3 unpack_grid(static_cast<unsigned int>(unpack_blocks_x),
                                     static_cast<unsigned int>(g.co));
              UnpackCBHWToNCHW2DKernel<T>
                  <<<unpack_grid, unpack_threads, 0, stream>>>(
                      static_cast<const T *>(y_packed->DataPtr()),
                      b ? static_cast<const T *>(b->DataPtr()) : nullptr,
                      static_cast<T *>(y_chunk_ptr), static_cast<int>(chunk_b),
                      static_cast<int>(g.co), static_cast<int>(hw_out));
            } else {
              const size_t unpack_threads = common::cuda::ChooseBlockSize(
                  static_cast<size_t>(chunk_y_elems));
              const size_t unpack_blocks =
                  (static_cast<size_t>(chunk_y_elems) + unpack_threads - 1) /
                  unpack_threads;
              UnpackCBHWToNCHWKernel<T>
                  <<<unpack_blocks, unpack_threads, 0, stream>>>(
                      static_cast<const T *>(y_packed->DataPtr()),
                      b ? static_cast<const T *>(b->DataPtr()) : nullptr,
                      static_cast<T *>(y_chunk_ptr), chunk_b, g.co, hw_out,
                      chunk_y_elems);
            }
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
            if (g.sh == 1 && g.sw == 1) {
              DepthwiseInputGradKernel<T, 3, 1><<<blocks, threads, 0, stream>>>(
                  g, dy_ptr, w_ptr, dx_ptr, count);
            } else if (g.sh == 2 && g.sw == 2) {
              DepthwiseInputGradKernel<T, 3, 2><<<blocks, threads, 0, stream>>>(
                  g, dy_ptr, w_ptr, dx_ptr, count);
            } else {
              DepthwiseInputGradKernel<T, 3, 0><<<blocks, threads, 0, stream>>>(
                  g, dy_ptr, w_ptr, dx_ptr, count);
            }
          } else {
            DepthwiseInputGradKernel<T, 0, 0><<<blocks, threads, 0, stream>>>(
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
      const bool use_pack_2d =
          g.co <= kMaxGridY && s <= std::numeric_limits<int>::max();
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            if (use_pack_2d) {
              const size_t pack_threads =
                  common::cuda::ChooseBlockSize(static_cast<size_t>(s));
              const size_t pack_blocks_x =
                  (static_cast<size_t>(s) + pack_threads - 1) / pack_threads;
              const dim3 pack_grid(static_cast<unsigned int>(pack_blocks_x),
                                   static_cast<unsigned int>(g.co));
              PackNCHWToCBHW2DKernel<T><<<pack_grid, pack_threads, 0, stream>>>(
                  static_cast<const T *>(dy_chunk_ptr),
                  static_cast<T *>(dy_packed->DataPtr()),
                  static_cast<int>(chunk_b), static_cast<int>(g.co),
                  static_cast<int>(hw_out));
            } else {
              const size_t pack_threads =
                  common::cuda::ChooseBlockSize(static_cast<size_t>(dy_elems));
              const size_t pack_blocks =
                  (static_cast<size_t>(dy_elems) + pack_threads - 1) /
                  pack_threads;
              PackNCHWToCBHWKernel<T><<<pack_blocks, pack_threads, 0, stream>>>(
                  static_cast<const T *>(dy_chunk_ptr),
                  static_cast<T *>(dy_packed->DataPtr()), chunk_b, g.co, hw_out,
                  dy_elems);
            }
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
    const bool use_c2i_fast = total_in <= std::numeric_limits<int>::max();
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          if (use_c2i_fast) {
            if (g.sh == 1 && g.sw == 1) {
              Col2ImChunkFastKernel<T, true>
                  <<<c2i_blocks, c2i_threads, 0, stream>>>(
                      static_cast<const T *>(col->DataPtr()),
                      static_cast<T *>(dx_chunk_ptr), static_cast<int>(chunk_b),
                      static_cast<int>(g.ci), static_cast<int>(g.h),
                      static_cast<int>(g.w), static_cast<int>(g.oh),
                      static_cast<int>(g.ow), static_cast<int>(g.kh),
                      static_cast<int>(g.kw), static_cast<int>(g.sh),
                      static_cast<int>(g.sw), static_cast<int>(g.ph),
                      static_cast<int>(g.pw), static_cast<int>(total_in));
            } else {
              Col2ImChunkFastKernel<T, false>
                  <<<c2i_blocks, c2i_threads, 0, stream>>>(
                      static_cast<const T *>(col->DataPtr()),
                      static_cast<T *>(dx_chunk_ptr), static_cast<int>(chunk_b),
                      static_cast<int>(g.ci), static_cast<int>(g.h),
                      static_cast<int>(g.w), static_cast<int>(g.oh),
                      static_cast<int>(g.ow), static_cast<int>(g.kh),
                      static_cast<int>(g.kw), static_cast<int>(g.sh),
                      static_cast<int>(g.sw), static_cast<int>(g.ph),
                      static_cast<int>(g.pw), static_cast<int>(total_in));
            }
          } else {
            Col2ImChunkKernel<T><<<c2i_blocks, c2i_threads, 0, stream>>>(
                g, static_cast<const T *>(col->DataPtr()),
                static_cast<T *>(dx_chunk_ptr), chunk_b, total_in);
          }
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
    const int64_t hw_dw = g.oh * g.ow;
    const int64_t spatial_total = g.n * hw_dw;
    int64_t blocks_per_weight =
        ChooseBlocksPerChannel(num_weights, spatial_total);
    if (num_weights > kMaxGridY) {
      blocks_per_weight = 1;
    } else {
      blocks_per_weight = std::min(blocks_per_weight, g.n);
    }
    const int tx_bits = ComputeTxBitsConv(hw_dw);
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
            DepthwiseWeightGradKernel<kReduceBlockSize, false, T>
                <<<static_cast<unsigned int>(num_weights), kReduceBlockSize, 0,
                   stream>>>(g, dy_ptr, x_ptr, nullptr, dw_ptr, 1, tx_bits);
            CUDA_CHECK(cudaGetLastError());
          } else {
            auto *partials_ptr = static_cast<double *>(partials->DataPtr());
            const dim3 grid(static_cast<unsigned int>(blocks_per_weight),
                            static_cast<unsigned int>(num_weights));
            DepthwiseWeightGradKernel<kReduceBlockSize, true, T>
                <<<grid, kReduceBlockSize, 0, stream>>>(
                    g, dy_ptr, x_ptr, partials_ptr, nullptr, blocks_per_weight,
                    tx_bits);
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
        const bool use_x_2d =
            g.ci <= kMaxGridY && s <= std::numeric_limits<int>::max();
        const bool use_dy_2d =
            g.co <= kMaxGridY && s <= std::numeric_limits<int>::max();
        core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                     DataType::kBFLOAT16>(
            dtype,
            [=]<typename T>() {
              if (use_x_2d) {
                const size_t x_threads =
                    common::cuda::ChooseBlockSize(static_cast<size_t>(s));
                const size_t x_blocks_x =
                    (static_cast<size_t>(s) + x_threads - 1) / x_threads;
                const dim3 x_grid(static_cast<unsigned int>(x_blocks_x),
                                  static_cast<unsigned int>(g.ci));
                PackNCHWToCBHW2DKernel<T><<<x_grid, x_threads, 0, stream>>>(
                    static_cast<const T *>(x_chunk_ptr),
                    static_cast<T *>(x_packed->DataPtr()),
                    static_cast<int>(chunk_b), static_cast<int>(g.ci),
                    static_cast<int>(hw_out));
              } else {
                const size_t x_threads =
                    common::cuda::ChooseBlockSize(static_cast<size_t>(x_elems));
                const size_t x_blocks =
                    (static_cast<size_t>(x_elems) + x_threads - 1) / x_threads;
                PackNCHWToCBHWKernel<T><<<x_blocks, x_threads, 0, stream>>>(
                    static_cast<const T *>(x_chunk_ptr),
                    static_cast<T *>(x_packed->DataPtr()), chunk_b, g.ci,
                    hw_out, x_elems);
              }
              CUDA_CHECK(cudaGetLastError());
              if (use_dy_2d) {
                const size_t dy_threads =
                    common::cuda::ChooseBlockSize(static_cast<size_t>(s));
                const size_t dy_blocks_x =
                    (static_cast<size_t>(s) + dy_threads - 1) / dy_threads;
                const dim3 dy_grid(static_cast<unsigned int>(dy_blocks_x),
                                   static_cast<unsigned int>(g.co));
                PackNCHWToCBHW2DKernel<T><<<dy_grid, dy_threads, 0, stream>>>(
                    static_cast<const T *>(dy_chunk_ptr),
                    static_cast<T *>(dy_packed->DataPtr()),
                    static_cast<int>(chunk_b), static_cast<int>(g.co),
                    static_cast<int>(hw_out));
              } else {
                const size_t dy_threads = common::cuda::ChooseBlockSize(
                    static_cast<size_t>(dy_elems));
                const size_t dy_blocks =
                    (static_cast<size_t>(dy_elems) + dy_threads - 1) /
                    dy_threads;
                PackNCHWToCBHWKernel<T><<<dy_blocks, dy_threads, 0, stream>>>(
                    static_cast<const T *>(dy_chunk_ptr),
                    static_cast<T *>(dy_packed->DataPtr()), chunk_b, g.co,
                    hw_out, dy_elems);
              }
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

    const int64_t num_col_rows = g.ci * g.kh * g.kw;
    const bool use_im2col_2d = num_col_rows <= kMaxGridY &&
                               s <= std::numeric_limits<int>::max() &&
                               g.h <= std::numeric_limits<int>::max() &&
                               g.w <= std::numeric_limits<int>::max();
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                 DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          if (use_im2col_2d) {
            const size_t col_threads =
                common::cuda::ChooseBlockSize(static_cast<size_t>(s));
            const size_t col_blocks_x =
                (static_cast<size_t>(s) + col_threads - 1) / col_threads;
            const dim3 col_grid(static_cast<unsigned int>(col_blocks_x),
                                static_cast<unsigned int>(num_col_rows));
            Im2ColChunk2DKernel<T><<<col_grid, col_threads, 0, stream>>>(
                static_cast<const T *>(x_chunk_ptr),
                static_cast<T *>(col->DataPtr()), static_cast<int>(chunk_b),
                static_cast<int>(g.ci), static_cast<int>(g.h),
                static_cast<int>(g.w), static_cast<int>(g.oh),
                static_cast<int>(g.ow), static_cast<int>(g.kh),
                static_cast<int>(g.kw), static_cast<int>(g.sh),
                static_cast<int>(g.sw), static_cast<int>(g.ph),
                static_cast<int>(g.pw));
          } else {
            const size_t col_threads =
                common::cuda::ChooseBlockSize(static_cast<size_t>(total_col));
            const size_t col_blocks =
                (static_cast<size_t>(total_col) + col_threads - 1) /
                col_threads;
            Im2ColChunkKernel<T><<<col_blocks, col_threads, 0, stream>>>(
                g, static_cast<const T *>(x_chunk_ptr),
                static_cast<T *>(col->DataPtr()), chunk_b, total_col);
          }
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA Conv2dBackwardWeight(im2col)");

    const void *dy_gemm_ptr = dy_chunk_ptr;
    if (chunk_b > 1) {
      const int64_t dy_elems = chunk_b * g.co * hw_out;
      const bool use_pack_2d =
          g.co <= kMaxGridY && s <= std::numeric_limits<int>::max();
      core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kFLOAT16,
                                   DataType::kBFLOAT16>(
          dtype,
          [=]<typename T>() {
            if (use_pack_2d) {
              const size_t pack_threads =
                  common::cuda::ChooseBlockSize(static_cast<size_t>(s));
              const size_t pack_blocks_x =
                  (static_cast<size_t>(s) + pack_threads - 1) / pack_threads;
              const dim3 pack_grid(static_cast<unsigned int>(pack_blocks_x),
                                   static_cast<unsigned int>(g.co));
              PackNCHWToCBHW2DKernel<T><<<pack_grid, pack_threads, 0, stream>>>(
                  static_cast<const T *>(dy_chunk_ptr),
                  static_cast<T *>(dy_packed->DataPtr()),
                  static_cast<int>(chunk_b), static_cast<int>(g.co),
                  static_cast<int>(hw_out));
            } else {
              const size_t pack_threads =
                  common::cuda::ChooseBlockSize(static_cast<size_t>(dy_elems));
              const size_t pack_blocks =
                  (static_cast<size_t>(dy_elems) + pack_threads - 1) /
                  pack_threads;
              PackNCHWToCBHWKernel<T><<<pack_blocks, pack_threads, 0, stream>>>(
                  static_cast<const T *>(dy_chunk_ptr),
                  static_cast<T *>(dy_packed->DataPtr()), chunk_b, g.co, hw_out,
                  dy_elems);
            }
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

struct CudnnAlgoKey {
  int arch_key;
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
    combine(k.arch_key);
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

int GetDeviceArchKey(Device device) {
  static std::array<int, kMaxCudnnDevices> cached_arch{};
  const int idx = device.index();
  if (idx >= 0 && idx < kMaxCudnnDevices &&
      cached_arch[static_cast<size_t>(idx)] != 0) {
    return cached_arch[static_cast<size_t>(idx)];
  }
  int major = 0;
  int minor = 0;
  CUDA_CHECK(
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, idx));
  CUDA_CHECK(
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, idx));
  const int key = major * 100 + minor;
  if (idx >= 0 && idx < kMaxCudnnDevices) {
    cached_arch[static_cast<size_t>(idx)] = key;
  }
  return key;
}

CudnnAlgoKey MakeAlgoKey(Device device, const Geometry &g, DataType dtype) {
  return {GetDeviceArchKey(device),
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

bool ShouldRunCudnnFind(const Geometry &g) {
  // Run timing-based FindEx for training-sized dense convs (both 3x3 spatial
  // and 1x1 pointwise), cached across homogeneous GPUs via SharedAlgoCache.
  // Depthwise/grouped convs already select optimal kernels via v7 heuristics.
  return g.n >= kMinBatchForCudnnFind && g.groups == 1;
}

template <typename AlgoT>
struct CachedAlgo {
  AlgoT algo;
  size_t workspace_bytes;
};

// Thread-local per-device cuDNN scratchpad: reuses descriptors, workspace
// buffer, and algorithm caches without global mutex contention across DDP
// worker threads.
struct CudnnDeviceContext {
  bool initialized = false;
  cudnnTensorDescriptor_t a_desc = nullptr;
  cudnnTensorDescriptor_t b_desc = nullptr;
  cudnnTensorDescriptor_t bias_desc = nullptr;
  cudnnFilterDescriptor_t filter_desc = nullptr;
  cudnnConvolutionDescriptor_t conv_desc = nullptr;
  std::unique_ptr<Tensor> workspace;
  size_t workspace_bytes = 0;
  std::unordered_map<CudnnAlgoKey, CachedAlgo<cudnnConvolutionFwdAlgo_t>,
                     CudnnAlgoKeyHash>
      fwd_cache;
  std::unordered_map<CudnnAlgoKey, CachedAlgo<cudnnConvolutionBwdDataAlgo_t>,
                     CudnnAlgoKeyHash>
      bwd_data_cache;
  std::unordered_map<CudnnAlgoKey, CachedAlgo<cudnnConvolutionBwdFilterAlgo_t>,
                     CudnnAlgoKeyHash>
      bwd_filter_cache;

  void EnsureInitialized() {
    if (initialized) {
      return;
    }
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&a_desc));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&b_desc));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&bias_desc));
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&filter_desc));
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc));
    initialized = true;
  }

  void *EnsureWorkspace(Device device, size_t bytes) {
    if (bytes == 0) {
      return nullptr;
    }
    if (!workspace || workspace_bytes < bytes) {
      workspace = std::make_unique<Tensor>(Dims{static_cast<int64_t>(bytes)},
                                           DataType::kUINT8, device);
      workspace_bytes = bytes;
    }
    return workspace->DataPtr();
  }

  ~CudnnDeviceContext() {
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
      // Avoid calling into torn-down CUDA/cuDNN runtime at process exit.
      (void)workspace.release();
      return;
    }
    workspace.reset();
    if (initialized) {
      cudnnDestroyTensorDescriptor(a_desc);
      cudnnDestroyTensorDescriptor(b_desc);
      cudnnDestroyTensorDescriptor(bias_desc);
      cudnnDestroyFilterDescriptor(filter_desc);
      cudnnDestroyConvolutionDescriptor(conv_desc);
    }
  }
};

CudnnDeviceContext &GetCudnnContext(Device device) {
  static thread_local std::array<CudnnDeviceContext, kMaxCudnnDevices> contexts;
  const int idx = device.index();
  CHECK_GE(idx, 0);
  CHECK_LT(idx, kMaxCudnnDevices);
  auto &ctx = contexts[static_cast<size_t>(idx)];
  ctx.EnsureInitialized();
  return ctx;
}

void ConfigureConvDesc(cudnnConvolutionDescriptor_t conv_desc,
                       const Geometry &g, DataType dtype) {
  CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
      conv_desc, static_cast<int>(g.ph), static_cast<int>(g.pw),
      static_cast<int>(g.sh), static_cast<int>(g.sw), 1, 1,
      CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
  CUDNN_CHECK(
      cudnnSetConvolutionGroupCount(conv_desc, static_cast<int>(g.groups)));
  // Use strict IEEE FP32 FMA for FP32 (avoid TF32 rounding drift); allow
  // Tensor Cores for FP16/BF16.
  const cudnnMathType_t math_type =
      (dtype == DataType::kFLOAT32) ? CUDNN_FMA_MATH : CUDNN_TENSOR_OP_MATH;
  CUDNN_CHECK(cudnnSetConvolutionMathType(conv_desc, math_type));
}

template <typename PerfT>
bool IsAcceptablePerf(const PerfT &perf, DataType dtype, size_t max_ws_bytes) {
  if (perf.status != CUDNN_STATUS_SUCCESS || perf.memory > max_ws_bytes) {
    return false;
  }
  if (dtype == DataType::kFLOAT32 && perf.mathType != CUDNN_FMA_MATH) {
    return false;
  }
  return true;
}

template <typename AlgoT>
struct SharedAlgoCache {
  std::mutex mutex;
  std::unordered_map<CudnnAlgoKey, CachedAlgo<AlgoT>, CudnnAlgoKeyHash> map;

  bool Lookup(const CudnnAlgoKey &key, CachedAlgo<AlgoT> *out) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = map.find(key);
    if (it == map.end()) {
      return false;
    }
    *out = it->second;
    return true;
  }

  CachedAlgo<AlgoT> InsertOrGet(const CudnnAlgoKey &key,
                                const CachedAlgo<AlgoT> &value) {
    std::lock_guard<std::mutex> lock(mutex);
    auto [it, inserted] = map.emplace(key, value);
    return it->second;
  }
};

TensorPtr Conv2dForwardCudnn(const Geometry &g, const TensorPtr &x,
                             const TensorPtr &w, const TensorPtr &b) {
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  const cudnnDataType_t cudnn_dtype = ToCudnnDataType(dtype);
  const cudnnHandle_t handle = GetCudnnHandle(device);
  auto &ctx = GetCudnnContext(device);

  auto y = std::make_shared<Tensor>(OutputDims(g), dtype, device);
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      ctx.a_desc, CUDNN_TENSOR_NCHW, cudnn_dtype, static_cast<int>(g.n),
      static_cast<int>(g.ci), static_cast<int>(g.h), static_cast<int>(g.w)));
  CUDNN_CHECK(cudnnSetFilter4dDescriptor(
      ctx.filter_desc, cudnn_dtype, CUDNN_TENSOR_NCHW, static_cast<int>(g.co),
      static_cast<int>(g.ig), static_cast<int>(g.kh), static_cast<int>(g.kw)));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      ctx.b_desc, CUDNN_TENSOR_NCHW, cudnn_dtype, static_cast<int>(g.n),
      static_cast<int>(g.co), static_cast<int>(g.oh), static_cast<int>(g.ow)));
  ConfigureConvDesc(ctx.conv_desc, g, dtype);

  static SharedAlgoCache<cudnnConvolutionFwdAlgo_t> shared_cache;
  const CudnnAlgoKey key = MakeAlgoKey(device, g, dtype);
  CachedAlgo<cudnnConvolutionFwdAlgo_t> cached{};
  auto it = ctx.fwd_cache.find(key);
  if (it != ctx.fwd_cache.end()) {
    cached = it->second;
  } else if (shared_cache.Lookup(key, &cached)) {
    ctx.fwd_cache.emplace(key, cached);
  } else {
    constexpr int kMaxAlgos = 8;
    std::array<cudnnConvolutionFwdAlgoPerf_t, kMaxAlgos> perfs{};
    int returned = 0;
    CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(
        handle, ctx.a_desc, ctx.filter_desc, ctx.conv_desc, ctx.b_desc,
        kMaxAlgos, &returned, perfs.data()));
    CHECK_GT(returned, 0) << "cuDNN returned no forward convolution algorithm";

    bool selected = false;
    size_t max_candidate_ws = 0;
    for (int i = 0; i < returned; ++i) {
      if (IsAcceptablePerf(perfs[i], dtype, kMaxCudnnWorkspaceBytes)) {
        if (!selected) {
          cached.algo = perfs[i].algo;
          selected = true;
        }
        if (perfs[i].memory <= kMaxCudnnFindWorkspaceBytes) {
          max_candidate_ws = std::max(max_candidate_ws, perfs[i].memory);
        }
      }
    }
    if (!selected) {
      for (int i = 0; i < returned; ++i) {
        if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
            (dtype != DataType::kFLOAT32 ||
             perfs[i].mathType == CUDNN_FMA_MATH)) {
          cached.algo = perfs[i].algo;
          selected = true;
          break;
        }
      }
    }
    CHECK(selected) << "cuDNN found no valid forward convolution algorithm";

    if (ShouldRunCudnnFind(g)) {
      void *find_ws = ctx.EnsureWorkspace(device, max_candidate_ws);
      std::array<cudnnConvolutionFwdAlgoPerf_t, kMaxAlgos> find_perfs{};
      int find_returned = 0;
      const cudnnStatus_t st = cudnnFindConvolutionForwardAlgorithmEx(
          handle, ctx.a_desc, x->DataPtr(), ctx.filter_desc, w->DataPtr(),
          ctx.conv_desc, ctx.b_desc, y->DataPtr(), kMaxAlgos, &find_returned,
          find_perfs.data(), find_ws, max_candidate_ws);
      if (st == CUDNN_STATUS_SUCCESS && find_returned > 0) {
        float best_time = std::numeric_limits<float>::infinity();
        for (int i = 0; i < find_returned; ++i) {
          if (IsAcceptablePerf(find_perfs[i], dtype, kMaxCudnnWorkspaceBytes) &&
              find_perfs[i].time >= 0.0f && find_perfs[i].time < best_time) {
            best_time = find_perfs[i].time;
            cached.algo = find_perfs[i].algo;
          }
        }
      }
    }

    CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
        handle, ctx.a_desc, ctx.filter_desc, ctx.conv_desc, ctx.b_desc,
        cached.algo, &cached.workspace_bytes));
    cached = shared_cache.InsertOrGet(key, cached);
    ctx.fwd_cache.emplace(key, cached);
  }

  void *workspace_ptr = ctx.EnsureWorkspace(device, cached.workspace_bytes);

  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionForward(
      handle, &alpha, ctx.a_desc, x->DataPtr(), ctx.filter_desc, w->DataPtr(),
      ctx.conv_desc, cached.algo, workspace_ptr, cached.workspace_bytes, &beta,
      ctx.b_desc, y->DataPtr()));

  if (b != nullptr) {
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(ctx.bias_desc, CUDNN_TENSOR_NCHW,
                                           cudnn_dtype, 1,
                                           static_cast<int>(g.co), 1, 1));
    const float beta_add = 1.0f;
    CUDNN_CHECK(cudnnAddTensor(handle, &alpha, ctx.bias_desc, b->DataPtr(),
                               &beta_add, ctx.b_desc, y->DataPtr()));
  }
  return y;
}

TensorPtr Conv2dBackwardInputCudnn(const Geometry &g, const TensorPtr &dy,
                                   const TensorPtr &w, const TensorPtr &x) {
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  const cudnnDataType_t cudnn_dtype = ToCudnnDataType(dtype);
  const cudnnHandle_t handle = GetCudnnHandle(device);
  auto &ctx = GetCudnnContext(device);

  auto dx = std::make_shared<Tensor>(x->Dims(), dtype, device);
  CUDNN_CHECK(cudnnSetFilter4dDescriptor(
      ctx.filter_desc, cudnn_dtype, CUDNN_TENSOR_NCHW, static_cast<int>(g.co),
      static_cast<int>(g.ig), static_cast<int>(g.kh), static_cast<int>(g.kw)));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      ctx.a_desc, CUDNN_TENSOR_NCHW, cudnn_dtype, static_cast<int>(g.n),
      static_cast<int>(g.co), static_cast<int>(g.oh), static_cast<int>(g.ow)));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      ctx.b_desc, CUDNN_TENSOR_NCHW, cudnn_dtype, static_cast<int>(g.n),
      static_cast<int>(g.ci), static_cast<int>(g.h), static_cast<int>(g.w)));
  ConfigureConvDesc(ctx.conv_desc, g, dtype);

  static SharedAlgoCache<cudnnConvolutionBwdDataAlgo_t> shared_cache;
  const CudnnAlgoKey key = MakeAlgoKey(device, g, dtype);
  CachedAlgo<cudnnConvolutionBwdDataAlgo_t> cached{};
  auto it = ctx.bwd_data_cache.find(key);
  if (it != ctx.bwd_data_cache.end()) {
    cached = it->second;
  } else if (shared_cache.Lookup(key, &cached)) {
    ctx.bwd_data_cache.emplace(key, cached);
  } else {
    constexpr int kMaxAlgos = 8;
    std::array<cudnnConvolutionBwdDataAlgoPerf_t, kMaxAlgos> perfs{};
    int returned = 0;
    CUDNN_CHECK(cudnnGetConvolutionBackwardDataAlgorithm_v7(
        handle, ctx.filter_desc, ctx.a_desc, ctx.conv_desc, ctx.b_desc,
        kMaxAlgos, &returned, perfs.data()));
    CHECK_GT(returned, 0)
        << "cuDNN returned no backward-data convolution algorithm";

    bool selected = false;
    size_t max_candidate_ws = 0;
    for (int i = 0; i < returned; ++i) {
      if (IsAcceptablePerf(perfs[i], dtype, kMaxCudnnWorkspaceBytes)) {
        if (!selected) {
          cached.algo = perfs[i].algo;
          selected = true;
        }
        if (perfs[i].memory <= kMaxCudnnFindWorkspaceBytes) {
          max_candidate_ws = std::max(max_candidate_ws, perfs[i].memory);
        }
      }
    }
    if (!selected) {
      for (int i = 0; i < returned; ++i) {
        if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
            (dtype != DataType::kFLOAT32 ||
             perfs[i].mathType == CUDNN_FMA_MATH)) {
          cached.algo = perfs[i].algo;
          selected = true;
          break;
        }
      }
    }
    CHECK(selected)
        << "cuDNN found no valid backward-data convolution algorithm";

    if (ShouldRunCudnnFind(g)) {
      void *find_ws = ctx.EnsureWorkspace(device, max_candidate_ws);
      std::array<cudnnConvolutionBwdDataAlgoPerf_t, kMaxAlgos> find_perfs{};
      int find_returned = 0;
      const cudnnStatus_t st = cudnnFindConvolutionBackwardDataAlgorithmEx(
          handle, ctx.filter_desc, w->DataPtr(), ctx.a_desc, dy->DataPtr(),
          ctx.conv_desc, ctx.b_desc, dx->DataPtr(), kMaxAlgos, &find_returned,
          find_perfs.data(), find_ws, max_candidate_ws);
      if (st == CUDNN_STATUS_SUCCESS && find_returned > 0) {
        float best_time = std::numeric_limits<float>::infinity();
        for (int i = 0; i < find_returned; ++i) {
          if (IsAcceptablePerf(find_perfs[i], dtype, kMaxCudnnWorkspaceBytes) &&
              find_perfs[i].time >= 0.0f && find_perfs[i].time < best_time) {
            best_time = find_perfs[i].time;
            cached.algo = find_perfs[i].algo;
          }
        }
      }
    }

    CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
        handle, ctx.filter_desc, ctx.a_desc, ctx.conv_desc, ctx.b_desc,
        cached.algo, &cached.workspace_bytes));
    cached = shared_cache.InsertOrGet(key, cached);
    ctx.bwd_data_cache.emplace(key, cached);
  }

  void *workspace_ptr = ctx.EnsureWorkspace(device, cached.workspace_bytes);

  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionBackwardData(
      handle, &alpha, ctx.filter_desc, w->DataPtr(), ctx.a_desc, dy->DataPtr(),
      ctx.conv_desc, cached.algo, workspace_ptr, cached.workspace_bytes, &beta,
      ctx.b_desc, dx->DataPtr()));
  return dx;
}

TensorPtr Conv2dBackwardWeightCudnn(const Geometry &g, const TensorPtr &dy,
                                    const TensorPtr &x, const TensorPtr &w) {
  const auto device = x->GetDevice();
  const auto dtype = x->Dtype();
  const cudnnDataType_t cudnn_dtype = ToCudnnDataType(dtype);
  const cudnnHandle_t handle = GetCudnnHandle(device);
  auto &ctx = GetCudnnContext(device);

  auto dw = std::make_shared<Tensor>(w->Dims(), dtype, device);
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      ctx.a_desc, CUDNN_TENSOR_NCHW, cudnn_dtype, static_cast<int>(g.n),
      static_cast<int>(g.ci), static_cast<int>(g.h), static_cast<int>(g.w)));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      ctx.b_desc, CUDNN_TENSOR_NCHW, cudnn_dtype, static_cast<int>(g.n),
      static_cast<int>(g.co), static_cast<int>(g.oh), static_cast<int>(g.ow)));
  CUDNN_CHECK(cudnnSetFilter4dDescriptor(
      ctx.filter_desc, cudnn_dtype, CUDNN_TENSOR_NCHW, static_cast<int>(g.co),
      static_cast<int>(g.ig), static_cast<int>(g.kh), static_cast<int>(g.kw)));
  ConfigureConvDesc(ctx.conv_desc, g, dtype);

  static SharedAlgoCache<cudnnConvolutionBwdFilterAlgo_t> shared_cache;
  const CudnnAlgoKey key = MakeAlgoKey(device, g, dtype);
  CachedAlgo<cudnnConvolutionBwdFilterAlgo_t> cached{};
  auto it = ctx.bwd_filter_cache.find(key);
  if (it != ctx.bwd_filter_cache.end()) {
    cached = it->second;
  } else if (shared_cache.Lookup(key, &cached)) {
    ctx.bwd_filter_cache.emplace(key, cached);
  } else {
    constexpr int kMaxAlgos = 8;
    std::array<cudnnConvolutionBwdFilterAlgoPerf_t, kMaxAlgos> perfs{};
    int returned = 0;
    CUDNN_CHECK(cudnnGetConvolutionBackwardFilterAlgorithm_v7(
        handle, ctx.a_desc, ctx.b_desc, ctx.conv_desc, ctx.filter_desc,
        kMaxAlgos, &returned, perfs.data()));
    CHECK_GT(returned, 0)
        << "cuDNN returned no backward-filter convolution algorithm";

    bool selected = false;
    size_t max_candidate_ws = 0;
    for (int i = 0; i < returned; ++i) {
      if (IsAcceptablePerf(perfs[i], dtype, kMaxCudnnWorkspaceBytes)) {
        if (!selected) {
          cached.algo = perfs[i].algo;
          selected = true;
        }
        if (perfs[i].memory <= kMaxCudnnFindWorkspaceBytes) {
          max_candidate_ws = std::max(max_candidate_ws, perfs[i].memory);
        }
      }
    }
    if (!selected) {
      for (int i = 0; i < returned; ++i) {
        if (perfs[i].status == CUDNN_STATUS_SUCCESS &&
            (dtype != DataType::kFLOAT32 ||
             perfs[i].mathType == CUDNN_FMA_MATH)) {
          cached.algo = perfs[i].algo;
          selected = true;
          break;
        }
      }
    }
    CHECK(selected)
        << "cuDNN found no valid backward-filter convolution algorithm";

    if (ShouldRunCudnnFind(g)) {
      void *find_ws = ctx.EnsureWorkspace(device, max_candidate_ws);
      std::array<cudnnConvolutionBwdFilterAlgoPerf_t, kMaxAlgos> find_perfs{};
      int find_returned = 0;
      const cudnnStatus_t st = cudnnFindConvolutionBackwardFilterAlgorithmEx(
          handle, ctx.a_desc, x->DataPtr(), ctx.b_desc, dy->DataPtr(),
          ctx.conv_desc, ctx.filter_desc, dw->DataPtr(), kMaxAlgos,
          &find_returned, find_perfs.data(), find_ws, max_candidate_ws);
      if (st == CUDNN_STATUS_SUCCESS && find_returned > 0) {
        float best_time = std::numeric_limits<float>::infinity();
        for (int i = 0; i < find_returned; ++i) {
          if (IsAcceptablePerf(find_perfs[i], dtype, kMaxCudnnWorkspaceBytes) &&
              find_perfs[i].time >= 0.0f && find_perfs[i].time < best_time) {
            best_time = find_perfs[i].time;
            cached.algo = find_perfs[i].algo;
          }
        }
      }
    }

    CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
        handle, ctx.a_desc, ctx.b_desc, ctx.conv_desc, ctx.filter_desc,
        cached.algo, &cached.workspace_bytes));
    cached = shared_cache.InsertOrGet(key, cached);
    ctx.bwd_filter_cache.emplace(key, cached);
  }

  void *workspace_ptr = ctx.EnsureWorkspace(device, cached.workspace_bytes);

  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionBackwardFilter(
      handle, &alpha, ctx.a_desc, x->DataPtr(), ctx.b_desc, dy->DataPtr(),
      ctx.conv_desc, cached.algo, workspace_ptr, cached.workspace_bytes, &beta,
      ctx.filter_desc, dw->DataPtr()));
  return dw;
}

TensorPtr Conv2dBackwardBiasCudnn(const TensorPtr &dy) {
  const auto device = dy->GetDevice();
  const auto dtype = dy->Dtype();
  const auto &dims = dy->Dims();
  const cudnnDataType_t cudnn_dtype = ToCudnnDataType(dtype);
  const cudnnHandle_t handle = GetCudnnHandle(device);
  auto &ctx = GetCudnnContext(device);

  auto db = std::make_shared<Tensor>(Dims{dims[1]}, dtype, device);
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      ctx.a_desc, CUDNN_TENSOR_NCHW, cudnn_dtype, static_cast<int>(dims[0]),
      static_cast<int>(dims[1]), static_cast<int>(dims[2]),
      static_cast<int>(dims[3])));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(ctx.bias_desc, CUDNN_TENSOR_NCHW,
                                         cudnn_dtype, 1,
                                         static_cast<int>(dims[1]), 1, 1));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUDNN_CHECK(cudnnConvolutionBackwardBias(handle, &alpha, ctx.a_desc,
                                           dy->DataPtr(), &beta, ctx.bias_desc,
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
