// CUDA kernel for Conv2d: im2col + cuBLAS GEMM on the main path
// (PyTorch/cuDNN decomposition, independently implemented), with the
// original direct convolution kept as a grouped/depthwise fallback.
//
// All buffers are FP32 row-major. cuBLAS is column-major, so a row-major
// (R, C) buffer is viewed as a column-major (C, R) matrix with ld = C.
//   col:     (groups, M, K),       M = N*Hout*Wout, K = Cin_pg*kH*kW
//   out_col: (groups, M, Cout_pg), Cout_pg = Cout/groups
// Per group g (row-major algebra, cf. kernels/cpu/conv2d.cc):
//   forward:  out_col_g (M,Cout_pg) = col_g (M,K) * w_g^T (K,Cout_pg)
//   d_input:  col_grad_g (M,K) = out_col_g (M,Cout_pg) * w_g (Cout_pg,K)
//   d_weight: gw_g (Cout_pg,K) = out_col_g^T (Cout_pg,M) * col_g (M,K)
// d_input scatters col_grad back via col2im. No temporary needs zeroing:
// cuBLAS beta=0 fully overwrites, scatter/col2im assign (never accumulate).
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

static cudaStream_t GetStream(const Device &device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

namespace {

constexpr int kThreads = 256;
// Cap temporary col/out_col allocations (~1 GiB of FP32 each).
constexpr int64_t kMaxColElements = int64_t{1} << 28;

// Shape bundle shared by host code and device kernels (plain POD).
struct ConvGeom {
  int N = 0, C_in = 0, H = 0, W = 0;
  int C_out = 0, kH = 0, kW = 0;
  int H_out = 0, W_out = 0;
  int stride = 0, padding = 0, groups = 0;
  int cin_pg = 0, cout_pg = 0;
  int K = 0;  // cin_pg * kH * kW
  int P = 0;  // H_out * W_out
  int M = 0;  // N * P
  bool use_gemm = false;
};

ConvGeom MakeGeom(int64_t N, int64_t C_in, int64_t H, int64_t W, int64_t C_out,
                  int64_t kH, int64_t kW, int64_t H_out, int64_t W_out,
                  int64_t stride, int64_t padding, int64_t groups) {
  ConvGeom g;
  g.N = static_cast<int>(N);
  g.C_in = static_cast<int>(C_in);
  g.H = static_cast<int>(H);
  g.W = static_cast<int>(W);
  g.C_out = static_cast<int>(C_out);
  g.kH = static_cast<int>(kH);
  g.kW = static_cast<int>(kW);
  g.H_out = static_cast<int>(H_out);
  g.W_out = static_cast<int>(W_out);
  g.stride = static_cast<int>(stride);
  g.padding = static_cast<int>(padding);
  g.groups = static_cast<int>(groups);
  if (groups <= 0 || C_in % groups != 0 || C_out % groups != 0) {
    return g;  // direct fallback; module-level CHECKs guarantee this is unused
  }
  g.cin_pg = static_cast<int>(C_in / groups);
  g.cout_pg = static_cast<int>(C_out / groups);
  g.K = g.cin_pg * g.kH * g.kW;
  g.P = g.H_out * g.W_out;
  g.M = g.N * g.P;
  const int64_t col_elements = static_cast<int64_t>(groups) * g.M * g.K;
  const int64_t out_elements = static_cast<int64_t>(groups) * g.M * g.cout_pg;
  g.use_gemm = groups == 1 && g.K > 0 && g.M > 0 && g.cout_pg > 0 &&
               g.H_out > 0 && g.W_out > 0 && g.stride > 0 &&
               col_elements <= kMaxColElements &&
               out_elements <= kMaxColElements;
  return g;
}

int GridSize(int64_t total) {
  return static_cast<int>((total + kThreads - 1) / kThreads);
}

// Gemm() in common/gemm.cu takes (Device, GemmParams) by value; the
// dispatcher sets cuBLAS's stream to GetStream(device) on every handle fetch.
void CallGemm(const Device &device, GemmParams p) {
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
}

// col[g, m, kk] = input[n, g*cin_pg+cic, oh*s-p+kh, ow*s-p+kw], else 0.
// Grid: x = (K/threads blocks) * M, y = group; one thread per col element.
__global__ void Im2ColKernel(const float *__restrict__ input,
                             float *__restrict__ col, ConvGeom g) {
  const int kk_blocks = (g.K + kThreads - 1) / kThreads;
  const int m = blockIdx.x / kk_blocks;
  const int kk = (blockIdx.x % kk_blocks) * kThreads + threadIdx.x;
  if (m >= g.M || kk >= g.K) return;
  const int group = blockIdx.y;

  const int kw = kk % g.kW;
  const int kh_cic = kk / g.kW;
  const int kh = kh_cic % g.kH;
  const int cic = kh_cic / g.kH;
  const int ow = m % g.W_out;
  const int oh_n = m / g.W_out;
  const int oh = oh_n % g.H_out;
  const int n = oh_n / g.H_out;

  const int c = group * g.cin_pg + cic;
  const int ih = oh * g.stride - g.padding + kh;
  const int iw = ow * g.stride - g.padding + kw;
  float v = 0.0f;
  if (ih >= 0 && ih < g.H && iw >= 0 && iw < g.W) {
    const int64_t off =
        ((static_cast<int64_t>(n) * g.C_in + c) * g.H + ih) * g.W + iw;
    v = input[off];
  }
  col[(static_cast<int64_t>(group) * g.M + m) * g.K + kk] = v;
}

// out_col[g, m, oc] = grad_output[n, g*cout_pg+oc, p], m = n*P + p.
__global__ void GatherColsKernel(const float *__restrict__ grad_output,
                                 float *__restrict__ out_col, ConvGeom g) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t total = static_cast<int64_t>(g.groups) * g.M * g.cout_pg;
  if (idx >= total) return;
  const int oc = static_cast<int>(idx % g.cout_pg);
  const int64_t gm = idx / g.cout_pg;
  const int m = static_cast<int>(gm % g.M);
  const int group = static_cast<int>(gm / g.M);
  const int n = m / g.P;
  const int pp = m % g.P;
  const int64_t src =
      (static_cast<int64_t>(n) * g.C_out + group * g.cout_pg + oc) * g.P + pp;
  out_col[idx] = grad_output[src];
}

// output[n, c_out, p] = out_col[g, m, oc] + bias[c_out].
// Bias is added here instead of cuBLAS beta=1 (as in linear.cu) because the
// NCHW output layout is not a valid column-major C for the GEMM.
__global__ void ScatterColsKernel(const float *__restrict__ out_col,
                                  const float *__restrict__ bias,
                                  float *__restrict__ output, ConvGeom g) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t total = static_cast<int64_t>(g.N) * g.C_out * g.P;
  if (idx >= total) return;
  const int pp = static_cast<int>(idx % g.P);
  const int64_t nc = idx / g.P;
  const int c_out = static_cast<int>(nc % g.C_out);
  const int n = static_cast<int>(nc / g.C_out);
  const int group = c_out / g.cout_pg;
  const int oc = c_out % g.cout_pg;
  const int m = n * g.P + pp;
  const int64_t src = (static_cast<int64_t>(group) * g.M + m) * g.cout_pg + oc;
  output[idx] = out_col[src] + (bias ? bias[c_out] : 0.0f);
}

// col2im: one thread per grad_input element, summing the kH*kW col_grad
// entries that map to it. Assignment (not atomic add) is safe: disjoint
// (n, c) pairs never collide and groups own disjoint input channels.
__global__ void Col2ImKernel(const float *__restrict__ col_grad,
                             float *__restrict__ grad_input, ConvGeom g) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t total = static_cast<int64_t>(g.N) * g.C_in * g.H * g.W;
  if (idx >= total) return;
  const int w_in = static_cast<int>(idx % g.W);
  int64_t t = idx / g.W;
  const int h_in = static_cast<int>(t % g.H);
  t /= g.H;
  const int c_in = static_cast<int>(t % g.C_in);
  const int n = static_cast<int>(t / g.C_in);
  const int group = c_in / g.cin_pg;
  const int cic = c_in % g.cin_pg;

  float sum = 0.0f;
  for (int kh = 0; kh < g.kH; ++kh) {
    const int hb = h_in + g.padding - kh;
    if (hb < 0 || hb % g.stride != 0) continue;
    const int oh = hb / g.stride;
    if (oh < 0 || oh >= g.H_out) continue;
    for (int kw = 0; kw < g.kW; ++kw) {
      const int wb = w_in + g.padding - kw;
      if (wb < 0 || wb % g.stride != 0) continue;
      const int ow = wb / g.stride;
      if (ow < 0 || ow >= g.W_out) continue;
      const int kk = (cic * g.kH + kh) * g.kW + kw;
      const int m = (n * g.H_out + oh) * g.W_out + ow;
      sum += col_grad[(static_cast<int64_t>(group) * g.M + m) * g.K + kk];
    }
  }
  grad_input[idx] = sum;
}

}  // namespace

// ---------------------------------------------------------------------------
// Direct convolution fallback (unchanged): used for groups != 1
// (depthwise / grouped) and any shape rejected by MakeGeom.
// ---------------------------------------------------------------------------
__global__ void Conv2dForwardKernel(const float *input, const float *weight,
                                    const float *bias, float *output, int N,
                                    int C_in, int H, int W, int C_out, int kH,
                                    int kW, int H_out, int W_out, int stride,
                                    int padding, int groups) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * C_out * H_out * W_out;
  if (idx >= total) return;

  int w_out = idx % W_out;
  int h_out = (idx / W_out) % H_out;
  int c_out = (idx / (H_out * W_out)) % C_out;
  int n = idx / (C_out * H_out * W_out);

  int g_size = C_in / groups;    // C_in per group
  int og_size = C_out / groups;  // C_out per group
  int g_id = c_out / og_size;    // which group
  int c_base = g_id * g_size;    // input channel offset

  float sum = bias ? bias[c_out] : 0.0f;
  for (int c = 0; c < g_size; ++c) {
    for (int kh = 0; kh < kH; ++kh) {
      for (int kw = 0; kw < kW; ++kw) {
        int h_in = h_out * stride + kh - padding;
        int w_in = w_out * stride + kw - padding;
        if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
          float val = input[((n * C_in + c_base + c) * H + h_in) * W + w_in];
          float wgt = weight[((c_out * g_size + c) * kH + kh) * kW + kw];
          sum += val * wgt;
        }
      }
    }
  }
  output[((n * C_out + c_out) * H_out + h_out) * W_out + w_out] = sum;
}

__global__ void Conv2dBackwardInputKernel(const float *weight,
                                          const float *grad_output,
                                          float *grad_input, int N, int C_in,
                                          int H, int W, int C_out, int kH,
                                          int kW, int H_out, int W_out,
                                          int stride, int padding, int groups) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * C_in * H * W;
  if (idx >= total) return;

  int w_in = idx % W;
  int h_in = (idx / W) % H;
  int c_in = (idx / (H * W)) % C_in;
  int n = idx / (C_in * H * W);

  int g_size = C_in / groups;
  int og_size = C_out / groups;
  int g_id = c_in / g_size;
  int c_out_start = g_id * og_size;
  int c_in_local = c_in % g_size;

  float sum = 0.0f;
  for (int c_out = c_out_start; c_out < c_out_start + og_size; ++c_out) {
    for (int kh = 0; kh < kH; ++kh) {
      int h_base = h_in + padding - kh;
      if (h_base < 0 || h_base % stride != 0) continue;
      int h_out = h_base / stride;
      if (h_out < 0 || h_out >= H_out) continue;
      for (int kw = 0; kw < kW; ++kw) {
        int w_base = w_in + padding - kw;
        if (w_base < 0 || w_base % stride != 0) continue;
        int w_out = w_base / stride;
        if (w_out < 0 || w_out >= W_out) continue;
        float go =
            grad_output[((n * C_out + c_out) * H_out + h_out) * W_out + w_out];
        float wgt = weight[((c_out * g_size + c_in_local) * kH + kh) * kW + kw];
        sum += go * wgt;
      }
    }
  }
  grad_input[idx] = sum;
}

__global__ void Conv2dBackwardWeightKernel(
    const float *input, const float *grad_output, float *grad_weight, int N,
    int C_in, int H, int W, int C_out, int kH, int kW, int H_out, int W_out,
    int stride, int padding, int groups) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = C_out * (C_in / groups) * kH * kW;
  if (idx >= total) return;

  int kw = idx % kW;
  int kh = (idx / kW) % kH;
  int c_local = (idx / (kH * kW)) % (C_in / groups);
  int c_out = idx / ((C_in / groups) * kH * kW);

  int g_size = C_in / groups;
  int og_size = C_out / groups;
  int g_id = c_out / og_size;
  int c_in = g_id * g_size + c_local;

  float sum = 0.0f;
  for (int n = 0; n < N; ++n) {
    for (int h_out = 0; h_out < H_out; ++h_out) {
      for (int w_out = 0; w_out < W_out; ++w_out) {
        int h_in = h_out * stride + kh - padding;
        int w_in = w_out * stride + kw - padding;
        if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
          float go = grad_output[((n * C_out + c_out) * H_out + h_out) * W_out +
                                 w_out];
          float inp = input[((n * C_in + c_in) * H + h_in) * W + w_in];
          sum += go * inp;
        }
      }
    }
  }
  grad_weight[idx] = sum;
}

// ---------------------------------------------------------------------------
// Forward: im2col -> GEMM -> scatter (bias added in scatter).
// Column-major mapping: C = out_col^T (Cout_pg, M), A = w_g viewed as
// (K, Cout_pg) with op=T, B = col viewed as (K, M) with op=N.
// ---------------------------------------------------------------------------
std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      int64_t stride, int64_t padding,
                                      int64_t groups,
                                      const std::shared_ptr<Tensor> &bias) {
  const auto &idims = input->Dims();
  const auto &wdims = weight->Dims();
  const int64_t N = idims[0], C_in = idims[1], H = idims[2], W = idims[3];
  const int64_t C_out = wdims[0], kH = wdims[2], kW = wdims[3];
  const int64_t H_out = (H + 2 * padding - kH) / stride + 1;
  const int64_t W_out = (W + 2 * padding - kW) / stride + 1;
  const ConvGeom g = MakeGeom(N, C_in, H, W, C_out, kH, kW, H_out, W_out,
                              stride, padding, groups);
  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_out, H_out, W_out}, DataType::kFLOAT32, device);
  auto stream = GetStream(device);

  if (!g.use_gemm) {
    const int total = g.N * g.C_out * g.P;
    Conv2dForwardKernel<<<GridSize(total), kThreads, 0, stream>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(weight->DataPtr()),
        bias ? static_cast<const float *>(bias->DataPtr()) : nullptr,
        static_cast<float *>(output->DataPtr()), g.N, g.C_in, g.H, g.W, g.C_out,
        g.kH, g.kW, g.H_out, g.W_out, g.stride, g.padding, g.groups);
    CUDA_CHECK(cudaGetLastError());
    return output;
  }

  const std::vector<int64_t> col_dims{static_cast<int64_t>(g.groups), g.M, g.K};
  const std::vector<int64_t> out_dims{static_cast<int64_t>(g.groups), g.M,
                                      g.cout_pg};
  auto col = std::make_shared<Tensor>(col_dims, DataType::kFLOAT32, device);
  auto out_col = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32, device);

  const int kk_blocks = (g.K + kThreads - 1) / kThreads;
  dim3 im2col_grid(static_cast<int>(static_cast<int64_t>(kk_blocks) * g.M),
                   g.groups);
  Im2ColKernel<<<im2col_grid, kThreads, 0, stream>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(col->DataPtr()), g);
  CUDA_CHECK(cudaGetLastError());

  CallGemm(
      device,
      GemmParams{
          .trans_a = GemmTranspose::kTranspose,
          .trans_b = GemmTranspose::kNoTranspose,
          .m = g.cout_pg,
          .n = g.M,
          .k = g.K,
          .A = weight->DataPtr(),
          .lda = g.K,
          .B = col->DataPtr(),
          .ldb = g.K,
          .C = out_col->DataPtr(),
          .ldc = g.cout_pg,
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = g.groups,
          .stride_a =
              g.groups > 1 ? static_cast<long long>(g.cout_pg) * g.K : 0LL,
          .stride_b = g.groups > 1 ? static_cast<long long>(g.M) * g.K : 0LL,
          .stride_c =
              g.groups > 1 ? static_cast<long long>(g.M) * g.cout_pg : 0LL,
          .input_dtype = DataType::kFLOAT32,
          .output_dtype = DataType::kFLOAT32,
      });

  const int64_t out_elems = static_cast<int64_t>(g.N) * g.C_out * g.P;
  ScatterColsKernel<<<GridSize(out_elems), kThreads, 0, stream>>>(
      static_cast<const float *>(out_col->DataPtr()),
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr,
      static_cast<float *>(output->DataPtr()), g);
  CUDA_CHECK(cudaGetLastError());
  return output;
}

// ---------------------------------------------------------------------------
// BackwardInput: gather grad_output -> GEMM -> col2im.
// C = col_grad^T (K, M), A = w_g viewed as (K, Cout_pg), B = out_col
// viewed as (Cout_pg, M); both op=N.
// ---------------------------------------------------------------------------
std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, int64_t stride, int64_t padding,
    int64_t groups, const std::vector<int64_t> &input_dims) {
  const int64_t N = input_dims[0], C_in = input_dims[1];
  const int64_t H = input_dims[2], W = input_dims[3];
  const auto &wdims = weight->Dims();
  const int64_t C_out = wdims[0], kH = wdims[2], kW = wdims[3];
  const auto &odims = grad_output->Dims();
  const int64_t H_out = odims[2], W_out = odims[3];
  const ConvGeom g = MakeGeom(N, C_in, H, W, C_out, kH, kW, H_out, W_out,
                              stride, padding, groups);
  auto device = grad_output->GetDevice();
  auto grad_input =
      std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, device);
  auto stream = GetStream(device);

  if (!g.use_gemm) {
    const int total = g.N * g.C_in * g.H * g.W;
    Conv2dBackwardInputKernel<<<GridSize(total), kThreads, 0, stream>>>(
        static_cast<const float *>(weight->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(grad_input->DataPtr()), g.N, g.C_in, g.H, g.W,
        g.C_out, g.kH, g.kW, g.H_out, g.W_out, g.stride, g.padding, g.groups);
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
  }

  const std::vector<int64_t> col_dims{static_cast<int64_t>(g.groups), g.M, g.K};
  const std::vector<int64_t> out_dims{static_cast<int64_t>(g.groups), g.M,
                                      g.cout_pg};
  auto out_col = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32, device);
  auto col_grad =
      std::make_shared<Tensor>(col_dims, DataType::kFLOAT32, device);

  const int64_t gather_elems = static_cast<int64_t>(g.groups) * g.M * g.cout_pg;
  GatherColsKernel<<<GridSize(gather_elems), kThreads, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(out_col->DataPtr()), g);
  CUDA_CHECK(cudaGetLastError());

  CallGemm(
      device,
      GemmParams{
          .trans_a = GemmTranspose::kNoTranspose,
          .trans_b = GemmTranspose::kNoTranspose,
          .m = g.K,
          .n = g.M,
          .k = g.cout_pg,
          .A = weight->DataPtr(),
          .lda = g.K,
          .B = out_col->DataPtr(),
          .ldb = g.cout_pg,
          .C = col_grad->DataPtr(),
          .ldc = g.K,
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = g.groups,
          .stride_a =
              g.groups > 1 ? static_cast<long long>(g.cout_pg) * g.K : 0LL,
          .stride_b =
              g.groups > 1 ? static_cast<long long>(g.M) * g.cout_pg : 0LL,
          .stride_c = g.groups > 1 ? static_cast<long long>(g.M) * g.K : 0LL,
          .input_dtype = DataType::kFLOAT32,
          .output_dtype = DataType::kFLOAT32,
      });

  const int64_t gi_elems = static_cast<int64_t>(g.N) * g.C_in * g.H * g.W;
  Col2ImKernel<<<GridSize(gi_elems), kThreads, 0, stream>>>(
      static_cast<const float *>(col_grad->DataPtr()),
      static_cast<float *>(grad_input->DataPtr()), g);
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

// ---------------------------------------------------------------------------
// BackwardWeight: im2col + gather -> single GEMM with k = M.
// This replaces the low-parallelism scalar loop (Cout*K threads, each
// iterating N*Hout*Wout) with a full FP32 GEMM.
// C = gw^T (K, Cout_pg), A = col viewed as (K, M), B = out_col viewed as
// (Cout_pg, M) with op=T.
// ---------------------------------------------------------------------------
std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, int64_t stride, int64_t padding,
    int64_t groups, const std::vector<int64_t> &weight_dims) {
  const auto &idims = input->Dims();
  const int64_t N = idims[0], C_in = idims[1], H = idims[2], W = idims[3];
  const int64_t C_out = weight_dims[0], kH = weight_dims[2];
  const int64_t kW = weight_dims[3];
  const auto &odims = grad_output->Dims();
  const int64_t H_out = odims[2], W_out = odims[3];
  const ConvGeom g = MakeGeom(N, C_in, H, W, C_out, kH, kW, H_out, W_out,
                              stride, padding, groups);
  auto device = grad_output->GetDevice();
  auto grad_weight =
      std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32, device);
  auto stream = GetStream(device);

  if (!g.use_gemm) {
    const int total = g.C_out * g.cin_pg * g.kH * g.kW;
    Conv2dBackwardWeightKernel<<<GridSize(total), kThreads, 0, stream>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(grad_weight->DataPtr()), g.N, g.C_in, g.H, g.W,
        g.C_out, g.kH, g.kW, g.H_out, g.W_out, g.stride, g.padding, g.groups);
    CUDA_CHECK(cudaGetLastError());
    return grad_weight;
  }

  const std::vector<int64_t> col_dims{static_cast<int64_t>(g.groups), g.M, g.K};
  const std::vector<int64_t> out_dims{static_cast<int64_t>(g.groups), g.M,
                                      g.cout_pg};
  auto col = std::make_shared<Tensor>(col_dims, DataType::kFLOAT32, device);
  auto out_col = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32, device);

  const int kk_blocks = (g.K + kThreads - 1) / kThreads;
  dim3 im2col_grid(static_cast<int>(static_cast<int64_t>(kk_blocks) * g.M),
                   g.groups);
  Im2ColKernel<<<im2col_grid, kThreads, 0, stream>>>(
      static_cast<const float *>(input->DataPtr()),
      static_cast<float *>(col->DataPtr()), g);
  CUDA_CHECK(cudaGetLastError());

  const int64_t gather_elems = static_cast<int64_t>(g.groups) * g.M * g.cout_pg;
  GatherColsKernel<<<GridSize(gather_elems), kThreads, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(out_col->DataPtr()), g);
  CUDA_CHECK(cudaGetLastError());

  CallGemm(
      device,
      GemmParams{
          .trans_a = GemmTranspose::kNoTranspose,
          .trans_b = GemmTranspose::kTranspose,
          .m = g.K,
          .n = g.cout_pg,
          .k = g.M,
          .A = col->DataPtr(),
          .lda = g.K,
          .B = out_col->DataPtr(),
          .ldb = g.cout_pg,
          .C = grad_weight->DataPtr(),
          .ldc = g.K,
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = g.groups,
          .stride_a = g.groups > 1 ? static_cast<long long>(g.M) * g.K : 0LL,
          .stride_b =
              g.groups > 1 ? static_cast<long long>(g.M) * g.cout_pg : 0LL,
          .stride_c =
              g.groups > 1 ? static_cast<long long>(g.cout_pg) * g.K : 0LL,
          .input_dtype = DataType::kFLOAT32,
          .output_dtype = DataType::kFLOAT32,
      });
  return grad_weight;
}

// ---------------------------------------------------------------------------
// BackwardBias: unchanged reduction, not a bottleneck.
// ---------------------------------------------------------------------------
__global__ void Conv2dBackwardBiasKernel(const float *grad_output,
                                         float *grad_bias, int N, int C_out,
                                         int H_out, int W_out) {
  int c_out = blockIdx.x;
  if (c_out >= C_out) return;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < N * H_out * W_out; i += blockDim.x) {
    int n = i / (H_out * W_out);
    int hw = i % (H_out * W_out);
    sum += grad_output[((n * C_out + c_out) * H_out * W_out) + hw];
  }
  __shared__ float ssum[256];
  ssum[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) grad_bias[c_out] = ssum[0];
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_channels) {
  const auto &odims = grad_output->Dims();
  int N = odims[0], H_out = odims[2], W_out = odims[3];

  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_channels},
                               DataType::kFLOAT32, grad_output->GetDevice());

  auto stream = GetStream(grad_output->GetDevice());
  int threads = 256;
  Conv2dBackwardBiasKernel<<<out_channels, threads, 0, stream>>>(
      static_cast<const float *>(grad_output->DataPtr()),
      static_cast<float *>(grad_bias->DataPtr()), N, out_channels, H_out,
      W_out);
  CUDA_CHECK(cudaGetLastError());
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
